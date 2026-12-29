"""Explicit config-file post-training specifications, budget pricing, admission control, and 717M c8 contracts.

Single source of truth for schema-validated post-training configuration files (campaign, data build,
SFT, preference, RL, and evaluation), published Modal GPU pricing, per-phase and campaign admission
checks, explicit per-job cost projections, phase-scoped checkpoint lineage hashes, and `717M c8`
parent & `long_extension` contracts.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from aro.spec_parsing import parse_bool, parse_choice, reject_unknown_keys
from aro.train.distributed import parse_modal_gpu_count
from aro.train.scaling_runner import ScalingJobSpec, check_cost_admission
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    SCHEDULE_717M_SPECS,
    V5_READER_UPDATE_TOKENS,
    build_717m_aro_cfg,
    make_717m_phase_spec,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

type PostTrainStage = Literal["rl_pilot", "calibrate", "long_extension", "sft", "pref", "rl", "eval", "all"]
type LongExtensionMode = Literal["off", "run", "reuse"]
type PrefMethod = Literal["simpo", "dpo", "dpo-mean", "off"]
type EvalPanelKind = Literal["dev", "locked"]
type EvalAfterMode = Literal["off", "dev", "locked"]
type SftFp8Mode = Literal["safe", "off"]
type CalibrateForMode = Literal["all", "sft", "pref", "rl", "eval"]
type BudgetPhase = Literal["sft", "pref", "rl", "long_extension", "eval", "calibration"]
type ScheduledJobKind = Literal["rl_pilot", "calibrate", "long_extension", "sft", "pref", "rl", "eval", "eval_locked"]
type RequiredMilestone = Literal["21b", "long_extension"]

POSTTRAIN_STAGES: tuple[PostTrainStage, ...] = (
    "rl_pilot",
    "calibrate",
    "long_extension",
    "sft",
    "pref",
    "rl",
    "eval",
    "all",
)
LONG_EXTENSION_MODES: tuple[LongExtensionMode, ...] = ("off", "run", "reuse")
PREF_METHODS: tuple[PrefMethod, ...] = ("simpo", "dpo", "dpo-mean", "off")
EVAL_PANEL_KINDS: tuple[EvalPanelKind, ...] = ("dev", "locked")
EVAL_AFTER_MODES: tuple[EvalAfterMode, ...] = ("off", "dev", "locked")
SFT_FP8_MODES: tuple[SftFp8Mode, ...] = ("safe", "off")
CALIBRATE_FOR_MODES: tuple[CalibrateForMode, ...] = ("all", "sft", "pref", "rl", "eval")
REQUIRED_MILESTONES: tuple[RequiredMilestone, ...] = ("21b", "long_extension")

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

DEFAULT_CAMPAIGN_CONFIG_PATH = Path("configs/posttrain/campaign_v8.json")
DEFAULT_DATA_CONFIG_PATH = Path("configs/posttrain/data_v8.json")


def normalize_budget_phase(phase: str) -> BudgetPhase:
    """Normalize a stage or job identifier to its canonical budget phase key."""
    if phase in {"calibrate", "calibration"}:
        return "calibration"
    if phase in {"eval", "eval_locked"}:
        return "eval"
    if phase == "long_extension":
        return "long_extension"
    if phase == "sft":
        return "sft"
    if phase == "pref":
        return "pref"
    if phase in {"rl", "rl_pilot"}:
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
CUDA_MICROBATCH_TOKENS = 16_384
CUDA_LONG_MICROBATCH_TOKENS = 8_192
# The targeted recipe interleaves 30 short contrasts and two variable-length retention pairs.
TARGETED_SIMPO_BATCHES = ((30, 384), (2, 2048))
B01_SFT_PROBE_SHA256 = "d362257faa925b354d071d34f9c9e9d344c52f95b95c863320557dc4af333ff0"
DEFAULT_SFT_SCORED_DENSITY = 0.5
DEFAULT_PREF_BATCH_PAIRS = 32
DEFAULT_PREF_SLOT_POSITIONS = 2_048
DEFAULT_RL_PROMPTS_PER_BATCH = 16
DEFAULT_RL_MINIBATCHES_PER_ROLLOUT = 2
RL_RECIPE_VERSION = "v9"
DEFAULT_LONG_EXT_TOKENS = 524_288_000
DEFAULT_LONG_EXT_GLOBAL_BATCH = 131_072
DEFAULT_EVAL_MAX_NEW_TOKENS = 1_024
DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES = 128
DEFAULT_SHUTDOWN_MARGIN_SECONDS = 30.0
DEFAULT_RL_ACTION_TOK_PER_S = 1_200.0


def nominal_sft_steps_for_scored_tokens(scored_tokens: int, batch_positions: int) -> int:
    """Return nominal initial SFT step estimate for `scored_tokens` before exact build manifest lookup."""
    if scored_tokens < 0:
        raise ValueError(f"sft_scored_tokens must be non-negative, got {scored_tokens}")
    if batch_positions <= 0:
        raise ValueError(f"sft_batch_positions must be positive, got {batch_positions}")
    if scored_tokens == 0:
        return 0
    return math.ceil(float(scored_tokens) / (float(batch_positions) * DEFAULT_SFT_SCORED_DENSITY))


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise TypeError(f"{label} at {path} must be a JSON object")
    return {str(k): v for k, v in cast("dict[object, object]", raw).items()}


def _load_schema_object(
    path: Path, label: str, known_keys: tuple[str, ...], *, optional: tuple[str, ...] = (),
) -> dict[str, object]:
    raw = _load_json_object(path, label)
    reject_unknown_keys(label, raw, (*known_keys, *optional))
    missing = [k for k in known_keys if k not in raw]
    if missing:
        raise ValueError(f"Missing required {label} keys: {missing}")
    return raw


def _require_int(raw: Mapping[str, object], key: str, label: str) -> int:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{label}.{key} must be an integer, got {val!r}")
    return val


def _optional_int(raw: Mapping[str, object], key: str, label: str) -> int | None:
    val = raw.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{label}.{key} must be an integer or null, got {val!r}")
    return val


def _require_float(raw: Mapping[str, object], key: str, label: str) -> float:
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{label}.{key} must be a number, got {val!r}")
    return float(val)


def _optional_float(raw: Mapping[str, object], key: str, label: str) -> float | None:
    val = raw.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{label}.{key} must be a number or null, got {val!r}")
    return float(val)


def _require_str(raw: Mapping[str, object], key: str, label: str) -> str:
    val = raw[key]
    if not isinstance(val, str):
        raise TypeError(f"{label}.{key} must be a string, got {val!r}")
    return val


def _optional_str(raw: Mapping[str, object], key: str, label: str) -> str | None:
    val = raw.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise TypeError(f"{label}.{key} must be a string or null, got {val!r}")
    return val


def _parse_float_map(raw: object, label: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise TypeError(f"{label} must be a mapping of string -> float")
    out: dict[str, float] = {}
    for k, v in cast("dict[object, object]", raw).items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{label}[{k!r}] must be a numeric share, got {v!r}")
        out[k] = float(v)
    return out


@dataclass(frozen=True, slots=True)
class PostTrainDataConfig:
    """Explicit schema-validated configuration for post-training data builds (`data.json`)."""

    sft_scored_tokens: int
    pref_pairs: int
    max_seq_len: int
    include_long_buckets: bool
    batch_positions: int
    world_size: int
    local_seed_offset: int
    tokenizer_relpath: str
    firewall_relpath: str
    share_tolerance: float
    max_local_scored_share: float
    max_local_record_share: float
    max_local_code_examples: int
    opencodeinstruct_concise_share: float
    min_concise_python_share: float
    min_closed_tool_loop_share: float
    min_local_pref_share: float
    domain_shares: dict[str, float]
    hf_source_shares: dict[str, dict[str, float]]
    magicoder_python_share: float
    magicoder_non_python_share: float
    local_shares: dict[str, float]
    local_python_tool_share: float
    targeted_preferences: bool = False
    targeted_preference_version: int | None = None
    preference_parent_build_id: str | None = None
    preference_parent_manifest_sha256: str | None = None
    require_tested_imported_code: bool = False
    capability_panel_sha256: dict[str, str] = field(default_factory=dict)
    curated_sft_sha256: dict[str, str] = field(default_factory=dict)
    coherent_if: bool = False
    excluded_sft_prompts: tuple[str, ...] = ()

    def __post_init__(self) -> None:  # noqa: PLR0912
        """Validate all data-build sizes, buckets, caps, and domain/source share invariants."""
        if not self.targeted_preferences and self.sft_scored_tokens <= 0:
            raise ValueError(f"sft_scored_tokens must be positive, got {self.sft_scored_tokens}")
        if self.targeted_preferences and self.pref_pairs != 2048:
            raise ValueError("Targeted preferences require exactly 2048 pairs")
        if self.targeted_preference_version != (3 if self.targeted_preferences else None):
            raise ValueError("Targeted preferences require targeted_preference_version 3 and a fresh build")
        self._validate_preference_parent()
        if self.excluded_sft_prompts and (
            self.pref_pairs
            or any(not _is_hex_sha256(fp) for fp in self.excluded_sft_prompts)
            or tuple(sorted(set(self.excluded_sft_prompts))) != self.excluded_sft_prompts
        ):
            raise ValueError("SFT prompt exclusions require unique sorted SHA-256 fingerprints and an SFT-only build")
        if self.curated_sft_sha256:
            expected = {name for group in self.hf_source_shares.values() for name, share in group.items() if share > 0}
            if set(self.curated_sft_sha256) != expected or any(
                not _is_hex_sha256(digest) or Path(name).name != name or name in {"", ".", ".."}
                for name, digest in self.curated_sft_sha256.items()
            ):
                raise ValueError("Pin one valid curated input digest per active SFT source")
            if self.pref_pairs or not self.require_tested_imported_code:
                raise ValueError("Curated imports require an SFT-only release with verified code")
        if self.capability_panel_sha256 and (
            set(self.capability_panel_sha256) != {"dev_capability.jsonl", "final_capability.jsonl"}
            or not all(_is_hex_sha256(v) for v in self.capability_panel_sha256.values())
            or len(set(self.capability_panel_sha256.values())) != 2
        ):
            raise ValueError("Pin the distinct dev and final capability panels by SHA-256")
        if self.pref_pairs < 0:
            raise ValueError(f"pref_pairs must be non-negative, got {self.pref_pairs}")
        if self.max_seq_len not in {2048, 4096, 8192}:
            raise ValueError(f"max_seq_len must be 2048, 4096, or 8192; got {self.max_seq_len}")
        if self.batch_positions <= 0 or self.batch_positions % self.max_seq_len != 0:
            raise ValueError("batch_positions must be a positive multiple of max_seq_len")
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if self.max_local_code_examples < 0:
            raise ValueError(f"max_local_code_examples must be >= 0, got {self.max_local_code_examples}")
        for name, val in (
            ("share_tolerance", self.share_tolerance),
            ("max_local_scored_share", self.max_local_scored_share),
            ("max_local_record_share", self.max_local_record_share),
            ("opencodeinstruct_concise_share", self.opencodeinstruct_concise_share),
            ("min_concise_python_share", self.min_concise_python_share),
            ("min_closed_tool_loop_share", self.min_closed_tool_loop_share),
            ("min_local_pref_share", self.min_local_pref_share),
            ("magicoder_python_share", self.magicoder_python_share),
            ("magicoder_non_python_share", self.magicoder_non_python_share),
            ("local_python_tool_share", self.local_python_tool_share),
        ):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {val!r}")
        if not self.domain_shares:
            raise ValueError("domain_shares must be non-empty")
        for dom, share in self.domain_shares.items():
            if not math.isfinite(share) or share <= 0.0:
                raise ValueError(f"domain_shares[{dom!r}] must be finite and positive, got {share!r}")
        dom_sum = sum(self.domain_shares.values())
        if abs(dom_sum - 1.0) > 1e-3:
            raise ValueError(f"domain_shares must sum to 1.0 (±1e-3), got {dom_sum:.6f}")
        for dom in self.domain_shares:
            if dom not in self.hf_source_shares:
                raise ValueError(f"hf_source_shares missing domain {dom!r}")
            for src, w in self.hf_source_shares[dom].items():
                if not math.isfinite(w) or w < 0.0:
                    raise ValueError(f"hf_source_shares[{dom!r}][{src!r}] must be non-negative, got {w!r}")
        for dom, w in self.local_shares.items():
            if dom not in self.domain_shares:
                raise ValueError(f"local_shares references unknown domain {dom!r}")
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"local_shares[{dom!r}] must be non-negative, got {w!r}")
        if self.local_python_tool_share > self.local_shares.get("tools", 0.0) + 1e-9:
            raise ValueError("local_python_tool_share cannot exceed local_shares['tools']")
        if self.require_tested_imported_code:
            for source, share in self.hf_source_shares.get("code", {}).items():
                if share > 0 and source != "opencodeinstruct":
                    raise ValueError(f"No executable test contract for imported code source {source!r}")

    @property
    def required_domains(self) -> tuple[str, ...]:
        """Ordered domain names required in every production build."""
        return tuple(self.domain_shares.keys())

    @property
    def use_long_buckets(self) -> bool:
        """Whether 4096/8192 long-context buckets are required."""
        return self.include_long_buckets or self.max_seq_len >= 4096

    def _validate_preference_parent(self) -> None:
        build = self.preference_parent_build_id
        sha = self.preference_parent_manifest_sha256
        if self.targeted_preferences:
            if self.sft_scored_tokens != 0:
                raise ValueError("Targeted preference releases reuse the pinned SFT build and require zero SFT tokens")
            if not build or Path(build).name != build or build == ".." or not sha or not _is_hex_sha256(sha):
                raise ValueError("Targeted preferences require a pinned SFT parent build ID and manifest SHA-256")
        elif build is not None or sha is not None:
            raise ValueError("SFT parent exclusions apply only to targeted preferences")

    @property
    def nominal_sft_positions(self) -> int:
        """Nominal packed SFT positions implied by `sft_scored_tokens` and `batch_positions`."""
        return nominal_sft_steps_for_scored_tokens(self.sft_scored_tokens, self.batch_positions) * self.batch_positions

    def to_dict(self) -> dict[str, object]:
        """Serialize into a JSON-compatible dictionary."""
        payload = asdict(self)
        if not self.require_tested_imported_code:
            del payload["require_tested_imported_code"]
        if not self.capability_panel_sha256:
            del payload["capability_panel_sha256"]
        if not self.curated_sft_sha256:
            del payload["curated_sft_sha256"]
        if not self.coherent_if:
            del payload["coherent_if"]
        if self.excluded_sft_prompts:
            payload["excluded_sft_prompts"] = list(self.excluded_sft_prompts)
        else:
            del payload["excluded_sft_prompts"]
        if not self.targeted_preferences:
            del payload["targeted_preferences"]  # Preserve historical data configuration hashes.
            del payload["targeted_preference_version"]
            del payload["preference_parent_build_id"]
            del payload["preference_parent_manifest_sha256"]
        return payload

    def canonical_sha256(self) -> str:
        """Return a stable SHA-256 over all data build settings for fail-closed reuse validation."""
        settings = self.to_dict()
        if self.require_tested_imported_code:
            # Later sources absorb same-domain shortfalls. Preserve legacy recipe hashes.
            settings["hf_source_order"] = [
                name for sources in self.hf_source_shares.values() for name, share in sources.items() if share > 0
            ]
        blob = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> PostTrainDataConfig:
        """Parse and validate a `PostTrainDataConfig` from a JSON object (rejecting unknown keys)."""
        known = (
            "sft_scored_tokens",
            "pref_pairs",
            "max_seq_len",
            "include_long_buckets",
            "batch_positions",
            "world_size",
            "local_seed_offset",
            "tokenizer_relpath",
            "firewall_relpath",
            "share_tolerance",
            "max_local_scored_share",
            "max_local_record_share",
            "max_local_code_examples",
            "opencodeinstruct_concise_share",
            "min_concise_python_share",
            "min_closed_tool_loop_share",
            "min_local_pref_share",
            "domain_shares",
            "hf_source_shares",
            "magicoder_python_share",
            "magicoder_non_python_share",
            "local_shares",
            "local_python_tool_share",
        )
        optional = (
            "require_tested_imported_code",
            "capability_panel_sha256",
            "curated_sft_sha256",
            "coherent_if",
            "excluded_sft_prompts",
            "targeted_preferences", "targeted_preference_version",
            "preference_parent_build_id", "preference_parent_manifest_sha256",
        )
        reject_unknown_keys("PostTrainDataConfig", raw, (*known, *optional))
        missing = [k for k in known if k not in raw]
        if missing:
            raise ValueError(f"Missing required PostTrainDataConfig keys: {missing}")
        panels = raw.get("capability_panel_sha256", {})
        if not isinstance(panels, dict):
            raise TypeError("PostTrainDataConfig.capability_panel_sha256 must be a mapping")
        pins = cast("dict[str, object]", panels)
        curated = raw.get("curated_sft_sha256", {})
        if not isinstance(curated, dict):
            raise TypeError("PostTrainDataConfig.curated_sft_sha256 must be a mapping")
        lock = cast("dict[str, object]", curated)
        exclusions = raw.get("excluded_sft_prompts", [])
        if not isinstance(exclusions, list) or not all(isinstance(fp, str) for fp in cast("list[object]", exclusions)):
            raise TypeError("PostTrainDataConfig.excluded_sft_prompts must be a list of strings")
        hf_raw = raw["hf_source_shares"]
        if not isinstance(hf_raw, dict):
            raise TypeError("PostTrainDataConfig.hf_source_shares must be a mapping")
        hf_shares: dict[str, dict[str, float]] = {}
        for dom, src_map in cast("dict[object, object]", hf_raw).items():
            if not isinstance(dom, str):
                raise TypeError(f"hf_source_shares domain key must be str, got {dom!r}")
            hf_shares[dom] = _parse_float_map(src_map, f"PostTrainDataConfig.hf_source_shares[{dom!r}]")
        return cls(
            sft_scored_tokens=_require_int(raw, "sft_scored_tokens", "PostTrainDataConfig"),
            pref_pairs=_require_int(raw, "pref_pairs", "PostTrainDataConfig"),
            capability_panel_sha256={k: _require_str(pins, k, "capability_panel_sha256") for k in pins},
            curated_sft_sha256={k: _require_str(lock, k, "curated_sft_sha256") for k in lock},
            excluded_sft_prompts=tuple(cast("list[str]", exclusions)),
            coherent_if=parse_bool("PostTrainDataConfig.coherent_if", raw.get("coherent_if", False)),
            require_tested_imported_code=parse_bool(
                "PostTrainDataConfig.require_tested_imported_code", raw.get("require_tested_imported_code", False)
            ),
            targeted_preferences=parse_bool("PostTrainDataConfig.targeted_preferences", raw.get("targeted_preferences", False)),
            targeted_preference_version=(
                _require_int(raw, "targeted_preference_version", "PostTrainDataConfig")
                if "targeted_preference_version" in raw else None
            ),
            preference_parent_build_id=(
                _require_str(raw, "preference_parent_build_id", "PostTrainDataConfig")
                if "preference_parent_build_id" in raw else None
            ),
            preference_parent_manifest_sha256=(
                _require_str(raw, "preference_parent_manifest_sha256", "PostTrainDataConfig")
                if "preference_parent_manifest_sha256" in raw else None
            ),
            max_seq_len=_require_int(raw, "max_seq_len", "PostTrainDataConfig"),
            include_long_buckets=parse_bool("PostTrainDataConfig.include_long_buckets", raw["include_long_buckets"]),
            batch_positions=_require_int(raw, "batch_positions", "PostTrainDataConfig"),
            world_size=_require_int(raw, "world_size", "PostTrainDataConfig"),
            local_seed_offset=_require_int(raw, "local_seed_offset", "PostTrainDataConfig"),
            tokenizer_relpath=_require_str(raw, "tokenizer_relpath", "PostTrainDataConfig"),
            firewall_relpath=_require_str(raw, "firewall_relpath", "PostTrainDataConfig"),
            share_tolerance=_require_float(raw, "share_tolerance", "PostTrainDataConfig"),
            max_local_scored_share=_require_float(raw, "max_local_scored_share", "PostTrainDataConfig"),
            max_local_record_share=_require_float(raw, "max_local_record_share", "PostTrainDataConfig"),
            max_local_code_examples=_require_int(raw, "max_local_code_examples", "PostTrainDataConfig"),
            opencodeinstruct_concise_share=_require_float(
                raw, "opencodeinstruct_concise_share", "PostTrainDataConfig"
            ),
            min_concise_python_share=_require_float(raw, "min_concise_python_share", "PostTrainDataConfig"),
            min_closed_tool_loop_share=_require_float(raw, "min_closed_tool_loop_share", "PostTrainDataConfig"),
            min_local_pref_share=_require_float(raw, "min_local_pref_share", "PostTrainDataConfig"),
            domain_shares=_parse_float_map(raw["domain_shares"], "PostTrainDataConfig.domain_shares"),
            hf_source_shares=hf_shares,
            magicoder_python_share=_require_float(raw, "magicoder_python_share", "PostTrainDataConfig"),
            magicoder_non_python_share=_require_float(raw, "magicoder_non_python_share", "PostTrainDataConfig"),
            local_shares=_parse_float_map(raw["local_shares"], "PostTrainDataConfig.local_shares"),
            local_python_tool_share=_require_float(raw, "local_python_tool_share", "PostTrainDataConfig"),
        )


def load_data_config(path: Path) -> PostTrainDataConfig:
    """Load and validate a `PostTrainDataConfig` JSON file."""
    return PostTrainDataConfig.from_dict(_load_json_object(path, "PostTrainDataConfig"))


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

    def for_phase(self, phase: BudgetPhase) -> float | None:
        """Return the configured USD ceiling for `phase` (or `None` if unset)."""
        return cast("float | None", getattr(self, phase))

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> PhaseBudgets:
        """Parse per-phase ceilings from JSON (rejecting unknown keys)."""
        reject_unknown_keys("PhaseBudgets", raw, PHASE_BUDGET_FIELDS)
        return cls(
            sft=_optional_float(raw, "sft", "PhaseBudgets"),
            pref=_optional_float(raw, "pref", "PhaseBudgets"),
            rl=_optional_float(raw, "rl", "PhaseBudgets"),
            long_extension=_optional_float(raw, "long_extension", "PhaseBudgets"),
            eval=_optional_float(raw, "eval", "PhaseBudgets"),
            calibration=_optional_float(raw, "calibration", "PhaseBudgets"),
        )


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


@dataclass(frozen=True, slots=True)
class ScheduledJob:
    """One explicit job in a post-training plan, shared by cost admission and orchestration."""

    kind: ScheduledJobKind
    phase: BudgetPhase
    eval_stage: str | None = None


@dataclass(frozen=True, slots=True)
class PostTrainSpec:
    """Resolved, validated specification for a complete or single-stage post-training run."""

    stage: PostTrainStage = "all"
    gpu: str = "H100:4"
    max_seq_len: int = 2048
    long_extension: LongExtensionMode = "off"
    extension_resume: str | None = None
    extra_pretrain_tokens: int = 0
    sft_batch_positions: int = DEFAULT_SFT_BATCH_POSITIONS
    sft_steps: int = 2_048
    sft_scored_tokens: int | None = 67_108_864
    sft_fp8: SftFp8Mode = "off"
    sft_probe_sha256: str = B01_SFT_PROBE_SHA256
    long_sft_fraction: float = 0.0
    pref_method: PrefMethod = "simpo"
    targeted_preferences: bool = False
    pref_pairs: int = 2_048
    pref_batch_pairs: int = DEFAULT_PREF_BATCH_PAIRS
    pref_slot_positions: int = DEFAULT_PREF_SLOT_POSITIONS
    pilot_batches: int = 14
    pilot_min_mixed_frac: float = 0.25
    rl_prompts: int = 512
    group_size: int = 4
    rl_prompts_per_batch: int = DEFAULT_RL_PROMPTS_PER_BATCH
    rl_mean_gen_tokens: int = 256
    rl_max_new_tokens: int = 1_024
    rl_kl_coeff: float = 0.0
    default_rl_action_tok_per_s: float = DEFAULT_RL_ACTION_TOK_PER_S
    sft_lr: float = 2.0e-5
    pref_lr: float = 3.0e-6
    rl_lr: float = 3.0e-6
    emb_lr_scale: float = 1.0
    radial_lr_scale: float = 1.0
    res_alpha_lr_scale: float = 1.0
    role_pairs_lr_scale: float = 1.0
    cpu_build_hours: float = 0.50
    extra_cpu_sandbox_usd: float = 2.00
    budget_ceiling_usd: float = 100.0
    phase_budgets: PhaseBudgets = field(default_factory=PhaseBudgets)
    dev_eval_cases_per_domain: int = 32
    eval_panel: EvalPanelKind = "dev"
    eval_max_new_tokens: int = DEFAULT_EVAL_MAX_NEW_TOKENS
    eval_after: EvalAfterMode = "off"
    eval_public_examples: int | None = None
    eval_reference_checkpoint: str | None = None
    eval_reference_sha256: str | None = None
    eval_reference_report_path: str | None = None
    calibrate_for: CalibrateForMode = "all"
    seed: int = 42
    build_id: str = "pt_cd2_v4"
    release_manifest_sha256: str | None = None
    tested_code_config_sha256: str | None = None
    parent_path: str | None = None
    parent_sha256: str | None = None
    resume_from: str | None = None

    @property
    def world_size(self) -> int:
        """Number of GPUs parsed from `self.gpu`."""
        return parse_modal_gpu_count(self.gpu)

    @property
    def sft_packed_positions(self) -> int:
        """Total SFT packed positions (`sft_steps * sft_batch_positions`)."""
        return self.sft_steps * self.sft_batch_positions

    @property
    def pref_steps(self) -> int:
        """Total preference optimizer steps."""
        if self.pref_method == "off":
            return 0
        return self.pref_pairs // self.pref_batch_pairs

    @property
    def compact_simpo(self) -> bool:
        """Use two fixed shapes for the single-rank targeted recipe."""
        return (
            self.targeted_preferences and self.pref_method == "simpo" and self.world_size == 1
            and self.pref_batch_pairs == 32 and self.pref_slot_positions == 2048
        )

    @property
    def pref_positions(self) -> int:
        """Positions processed by the backbone after removing unused padding."""
        if self.compact_simpo:
            return self.pref_steps * sum(n * width for n, width in TARGETED_SIMPO_BATCHES)
        return self.pref_pairs * self.pref_slot_positions

    @property
    def dev_public_examples(self) -> int:
        """Public examples per dev task, with zero selecting the full task."""
        return DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES if self.eval_public_examples is None else self.eval_public_examples

    @property
    def rl_rollouts(self) -> int:
        """Total RL sampled completions (`rl_prompts * group_size`)."""
        return self.rl_prompts * self.group_size

    @property
    def rl_rollout_batches(self) -> int:
        """Number of RL rollout batches (`rl_prompts // rl_prompts_per_batch`)."""
        return self.rl_prompts // self.rl_prompts_per_batch

    @property
    def rl_steps(self) -> int:
        """Total RL optimizer updates (`2 * rl_rollout_batches`)."""
        return self.rl_rollout_batches * DEFAULT_RL_MINIBATCHES_PER_ROLLOUT

    def _validate_extension_and_sft(self) -> None:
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
        if self.sft_steps < 0:
            raise ValueError(f"sft_steps must be non-negative, got {self.sft_steps}")
        if self.sft_scored_tokens is not None and self.sft_scored_tokens < 0:
            raise ValueError(f"sft_scored_tokens must be non-negative, got {self.sft_scored_tokens}")
        if not 0.0 <= self.long_sft_fraction <= 1.0:
            raise ValueError("long_sft_fraction must lie in [0, 1]")

    def _validate_pref(self) -> None:
        if not 0 < self.pref_slot_positions <= self.max_seq_len:
            raise ValueError("pref_slot_positions must be positive and fit max_seq_len")
        if self.pref_method == "off":
            if self.pref_pairs != 0:
                raise ValueError("pref_method='off' requires pref_pairs=0")
            return
        if self.pref_batch_pairs <= 0 or self.pref_batch_pairs % self.world_size != 0:
            raise ValueError("pref_batch_pairs must be a positive multiple of world_size")
        if self.pref_pairs < 0 or self.pref_pairs % self.pref_batch_pairs != 0:
            raise ValueError("pref_pairs must be divisible by pref_batch_pairs")

    def _validate_rl(self) -> None:
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for relative advantages, got {self.group_size}")
        min_div = DEFAULT_RL_MINIBATCHES_PER_ROLLOUT * self.world_size
        if self.pilot_batches <= 0:
            raise ValueError("pilot_batches must be positive")
        if not 0 <= self.pilot_min_mixed_frac <= 1:
            raise ValueError("pilot_min_mixed_frac must lie in [0, 1]")
        if self.rl_prompts_per_batch <= 0 or self.rl_prompts_per_batch % min_div != 0:
            raise ValueError(
                f"rl_prompts_per_batch={self.rl_prompts_per_batch} must be a positive multiple of "
                + f"2 * world_size ({min_div}) for balanced two-minibatch RL sharding"
            )
        if self.rl_prompts < 0 or self.rl_prompts % self.rl_prompts_per_batch != 0:
            raise ValueError("rl_prompts must be divisible by rl_prompts_per_batch")
        if not math.isfinite(self.default_rl_action_tok_per_s) or self.default_rl_action_tok_per_s <= 0.0:
            raise ValueError("default_rl_action_tok_per_s must be finite and positive")

    def _validate_eval(self) -> None:
        if self.eval_max_new_tokens <= 0 or self.eval_max_new_tokens > self.max_seq_len - 256:
            raise ValueError(
                f"eval_max_new_tokens={self.eval_max_new_tokens} must lie in [1, {self.max_seq_len - 256}]"
            )
        if self.dev_eval_cases_per_domain <= 0:
            raise ValueError(f"dev_eval_cases_per_domain must be positive, got {self.dev_eval_cases_per_domain}")
        if self.eval_public_examples is not None and self.eval_public_examples < 0:
            raise ValueError(f"eval_public_examples must be non-negative, got {self.eval_public_examples}")
        if self.stage in {"calibrate", "eval", "rl_pilot"} and self.eval_after != "off":
            raise ValueError(f"eval_after={self.eval_after!r} cannot be combined with stage={self.stage!r}")
        if self.eval_reference_sha256 is not None and not _is_hex_sha256(self.eval_reference_sha256):
            raise ValueError(
                f"eval_reference_sha256 must be 64 lowercase hex chars, got {self.eval_reference_sha256!r}"
            )
        if self.eval_reference_checkpoint is not None and self.eval_reference_sha256 is None:
            raise ValueError("eval_reference_checkpoint requires explicit eval_reference_sha256")
        if self.eval_reference_report_path is not None and self.eval_reference_sha256 is None:
            raise ValueError("eval_reference_report_path requires explicit eval_reference_sha256")

    def __post_init__(self) -> None:
        """Validate all post-training stage counts, divisibility, and budget invariants."""
        _ = gpu_hourly_rate_usd(self.gpu)
        _ = self.world_size
        self._validate_extension_and_sft()
        self._validate_pref()
        self._validate_rl()
        self._validate_eval()
        if self.rl_max_new_tokens <= 0 or self.rl_mean_gen_tokens <= 0:
            raise ValueError("RL generation token budgets must be positive")
        if self.rl_max_new_tokens > self.max_seq_len - 256:
            raise ValueError(
                f"rl_max_new_tokens={self.rl_max_new_tokens} exceeds max_seq_len - 256 ({self.max_seq_len - 256})"
            )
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
        if self.release_manifest_sha256 is not None and not _is_hex_sha256(self.release_manifest_sha256):
            raise ValueError("release_manifest_sha256 must be 64 lowercase hex chars")

    def canonical_sha256(self) -> str:
        """Return a stable SHA-256 over the campaign plan (excluding routing and spending ceilings)."""
        d = asdict(self)
        d["sft_execution"] = sft_execution_policy(self.sft_fp8)
        if self.release_manifest_sha256 is None:
            del d["release_manifest_sha256"]
        if self.tested_code_config_sha256 is None:
            del d["tested_code_config_sha256"]
        if not self.targeted_preferences:
            del d["targeted_preferences"]
        if self.stage != "rl_pilot":
            del d["pilot_batches"], d["pilot_min_mixed_frac"]
        else:
            d["rl_recipe_version"] = RL_RECIPE_VERSION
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

    def phase_canonical_sha256(self, phase: str, *, effective_parent_sha: str | None = None) -> str:  # noqa: PLR0912
        """Return a phase-scoped SHA-256 excluding spending ceilings, eval sizes, and unrelated stages."""
        norm = normalize_budget_phase(phase)
        eff_parent_sha = self.parent_sha256 if effective_parent_sha is None else effective_parent_sha
        payload: dict[str, object] = {
            "phase": norm,
            "world_size": self.world_size,
            "max_seq_len": self.max_seq_len,
            "long_extension": self.long_extension,
            "seed": self.seed,
            "build_id": self.build_id,
            "parent_path": self.parent_path,
            "parent_sha256": eff_parent_sha,
        }
        if self.release_manifest_sha256 is not None:
            payload["release_manifest_sha256"] = self.release_manifest_sha256
        if norm in {"sft", "calibration"}:
            payload["sft_execution"] = sft_execution_policy(self.sft_fp8)
            payload["sft_probe_sha256"] = self.sft_probe_sha256
        if norm in {"sft", "calibration"} and self.tested_code_config_sha256 is not None:
            payload["tested_code_config_sha256"] = self.tested_code_config_sha256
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
            if self.targeted_preferences:
                payload["targeted_preferences"] = True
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
                    "rl_recipe_version": RL_RECIPE_VERSION,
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
                    "eval_reference_checkpoint": self.eval_reference_checkpoint,
                    "eval_reference_sha256": self.eval_reference_sha256,
                    "eval_reference_report_path": self.eval_reference_report_path,
                }
            )
        elif norm == "calibration":
            if self.build_id.startswith("pt_cd2_v9"):
                payload["calibrate_for"] = self.calibrate_for
            if self.pref_pairs:
                payload["pref_slot_positions"] = self.pref_slot_positions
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
        if norm in {"pref", "calibration"} and self.pref_method == "simpo" and self.pref_pairs:
            payload["simpo_readout"] = "scored_positions_v1"
            if self.compact_simpo:
                payload["simpo_batches"] = TARGETED_SIMPO_BATCHES
                payload["simpo_execution"] = sft_execution_policy(self.sft_fp8)
                payload["sft_probe_sha256"] = self.sft_probe_sha256
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class LoadedPostTrainConfig:
    """Complete resolved post-training configuration loaded from `campaign.json` and its aspect configs."""

    spec: PostTrainSpec
    data_config: PostTrainDataConfig
    run_name: str
    expected_corpus_manifest_hash: str | None
    tokenizer_relpath: str
    required_milestone: RequiredMilestone | None


def load_posttrain_config(campaign_path: Path) -> LoadedPostTrainConfig:  # noqa: PLR0914
    """Load and validate `campaign.json` and its linked aspect config files (`data`/`sft`/`pref`/`rl`/`eval`)."""
    base_dir = campaign_path.parent
    camp = _load_schema_object(
        campaign_path,
        "PostTrainCampaignConfig",
        (
            "run_name",
            "build_id",
            "stage",
            "gpu",
            "max_seq_len",
            "seed",
            "parent_path",
            "parent_sha256",
            "expected_corpus_manifest_hash",
            "tokenizer_relpath",
            "required_milestone",
            "long_extension",
            "extension_resume",
            "extra_pretrain_tokens",
            "emb_lr_scale",
            "radial_lr_scale",
            "res_alpha_lr_scale",
            "role_pairs_lr_scale",
            "cpu_build_hours",
            "extra_cpu_sandbox_usd",
            "budget_ceiling_usd",
            "phase_budgets",
            "data_config",
            "sft_config",
            "pref_config",
            "rl_config",
            "eval_config",
        ),
        optional=("release_manifest_sha256",),
    )

    def _aspect_path(key: str) -> Path:
        raw_p = Path(_require_str(camp, key, "PostTrainCampaignConfig"))
        return raw_p if raw_p.is_absolute() else base_dir / raw_p

    data_cfg = load_data_config(_aspect_path("data_config"))
    sft_raw = _load_schema_object(
        _aspect_path("sft_config"),
        "SftConfig",
        ("scored_tokens", "steps", "batch_positions", "fp8", "long_sft_fraction", "lr"),
    )
    sft_batch = _require_int(sft_raw, "batch_positions", "SftConfig")
    sft_scored = _optional_int(sft_raw, "scored_tokens", "SftConfig")
    sft_steps_raw = _optional_int(sft_raw, "steps", "SftConfig")
    if sft_scored is not None and sft_steps_raw is not None:
        raise ValueError("SftConfig must set either scored_tokens or steps, not both")
    if sft_steps_raw is not None:
        sft_steps = sft_steps_raw
    elif sft_scored is not None:
        sft_steps = nominal_sft_steps_for_scored_tokens(sft_scored, sft_batch)
    else:
        raise ValueError("SftConfig must set scored_tokens or steps")

    pref_raw = _load_schema_object(
        _aspect_path("pref_config"),
        "PrefConfig",
        ("method", "pairs", "batch_pairs", "slot_positions", "lr"),
    )
    rl_raw = _load_schema_object(
        _aspect_path("rl_config"),
        "RlConfig",
        (
            "prompts",
            "group_size",
            "prompts_per_batch",
            "mean_gen_tokens",
            "max_new_tokens",
            "kl_coeff",
            "lr",
            "default_action_tok_per_s",
            "pilot_batches",
            "pilot_min_mixed_frac",
        ),
    )
    eval_raw = _load_schema_object(
        _aspect_path("eval_config"),
        "EvalConfig",
        (
            "panel",
            "eval_after",
            "dev_cases_per_domain",
            "max_new_tokens",
            "public_examples",
            "calibrate_for",
            "reference_checkpoint",
            "reference_sha256",
            "reference_report_path",
        ),
    )

    pb_raw = camp["phase_budgets"]
    if not isinstance(pb_raw, dict):
        raise TypeError("PostTrainCampaignConfig.phase_budgets must be a JSON object")
    phase_budgets = PhaseBudgets.from_dict(cast("Mapping[str, object]", pb_raw))
    parent_sha_raw = _optional_str(camp, "parent_sha256", "PostTrainCampaignConfig")
    eval_ref_sha_raw = _optional_str(eval_raw, "reference_sha256", "EvalConfig")
    milestone_raw = _optional_str(camp, "required_milestone", "PostTrainCampaignConfig")
    milestone: RequiredMilestone | None = None
    if milestone_raw is not None:
        parsed_milestone: RequiredMilestone = parse_choice(
            "PostTrainCampaignConfig.required_milestone", milestone_raw, REQUIRED_MILESTONES
        )
        milestone = parsed_milestone
    spec = PostTrainSpec(
        tested_code_config_sha256=data_cfg.canonical_sha256() if data_cfg.require_tested_imported_code else None,
        stage=parse_choice("PostTrainCampaignConfig.stage", camp["stage"], POSTTRAIN_STAGES),
        gpu=_require_str(camp, "gpu", "PostTrainCampaignConfig"),
        max_seq_len=_require_int(camp, "max_seq_len", "PostTrainCampaignConfig"),
        long_extension=parse_choice(
            "PostTrainCampaignConfig.long_extension", camp["long_extension"], LONG_EXTENSION_MODES
        ),
        extension_resume=_optional_str(camp, "extension_resume", "PostTrainCampaignConfig"),
        extra_pretrain_tokens=_require_int(camp, "extra_pretrain_tokens", "PostTrainCampaignConfig"),
        sft_batch_positions=sft_batch,
        sft_steps=0 if data_cfg.targeted_preferences else sft_steps,
        sft_scored_tokens=0 if data_cfg.targeted_preferences else sft_scored,
        sft_fp8=parse_choice("SftConfig.fp8", sft_raw["fp8"], SFT_FP8_MODES),
        long_sft_fraction=_require_float(sft_raw, "long_sft_fraction", "SftConfig"),
        pref_method=parse_choice("PrefConfig.method", pref_raw["method"], PREF_METHODS),
        targeted_preferences=data_cfg.targeted_preferences,
        pref_pairs=_require_int(pref_raw, "pairs", "PrefConfig"),
        pref_batch_pairs=_require_int(pref_raw, "batch_pairs", "PrefConfig"),
        pref_slot_positions=_require_int(pref_raw, "slot_positions", "PrefConfig"),
        pilot_batches=_require_int(rl_raw, "pilot_batches", "RlConfig"),
        pilot_min_mixed_frac=_require_float(rl_raw, "pilot_min_mixed_frac", "RlConfig"),
        rl_prompts=_require_int(rl_raw, "prompts", "RlConfig"),
        group_size=_require_int(rl_raw, "group_size", "RlConfig"),
        rl_prompts_per_batch=_require_int(rl_raw, "prompts_per_batch", "RlConfig"),
        rl_mean_gen_tokens=_require_int(rl_raw, "mean_gen_tokens", "RlConfig"),
        rl_max_new_tokens=_require_int(rl_raw, "max_new_tokens", "RlConfig"),
        rl_kl_coeff=_require_float(rl_raw, "kl_coeff", "RlConfig"),
        default_rl_action_tok_per_s=_require_float(rl_raw, "default_action_tok_per_s", "RlConfig"),
        sft_lr=_require_float(sft_raw, "lr", "SftConfig"),
        pref_lr=_require_float(pref_raw, "lr", "PrefConfig"),
        rl_lr=_require_float(rl_raw, "lr", "RlConfig"),
        emb_lr_scale=_require_float(camp, "emb_lr_scale", "PostTrainCampaignConfig"),
        radial_lr_scale=_require_float(camp, "radial_lr_scale", "PostTrainCampaignConfig"),
        res_alpha_lr_scale=_require_float(camp, "res_alpha_lr_scale", "PostTrainCampaignConfig"),
        role_pairs_lr_scale=_require_float(camp, "role_pairs_lr_scale", "PostTrainCampaignConfig"),
        cpu_build_hours=_require_float(camp, "cpu_build_hours", "PostTrainCampaignConfig"),
        extra_cpu_sandbox_usd=_require_float(camp, "extra_cpu_sandbox_usd", "PostTrainCampaignConfig"),
        budget_ceiling_usd=_require_float(camp, "budget_ceiling_usd", "PostTrainCampaignConfig"),
        phase_budgets=phase_budgets,
        dev_eval_cases_per_domain=_require_int(eval_raw, "dev_cases_per_domain", "EvalConfig"),
        eval_panel=parse_choice("EvalConfig.panel", eval_raw["panel"], EVAL_PANEL_KINDS),
        eval_max_new_tokens=_require_int(eval_raw, "max_new_tokens", "EvalConfig"),
        eval_after=parse_choice("EvalConfig.eval_after", eval_raw["eval_after"], EVAL_AFTER_MODES),
        eval_public_examples=_optional_int(eval_raw, "public_examples", "EvalConfig"),
        eval_reference_checkpoint=_optional_str(eval_raw, "reference_checkpoint", "EvalConfig"),
        eval_reference_sha256=None if eval_ref_sha_raw is None else eval_ref_sha_raw.lower(),
        eval_reference_report_path=_optional_str(eval_raw, "reference_report_path", "EvalConfig"),
        calibrate_for=parse_choice("EvalConfig.calibrate_for", eval_raw["calibrate_for"], CALIBRATE_FOR_MODES),
        seed=_require_int(camp, "seed", "PostTrainCampaignConfig"),
        build_id=_require_str(camp, "build_id", "PostTrainCampaignConfig"),
        release_manifest_sha256=_optional_str(camp, "release_manifest_sha256", "PostTrainCampaignConfig"),
        parent_path=_optional_str(camp, "parent_path", "PostTrainCampaignConfig"),
        parent_sha256=None if parent_sha_raw is None else parent_sha_raw.lower(),
    )
    return LoadedPostTrainConfig(
        spec=spec,
        data_config=data_cfg,
        run_name=_require_str(camp, "run_name", "PostTrainCampaignConfig"),
        expected_corpus_manifest_hash=_optional_str(
            camp, "expected_corpus_manifest_hash", "PostTrainCampaignConfig"
        ),
        tokenizer_relpath=_require_str(camp, "tokenizer_relpath", "PostTrainCampaignConfig"),
        required_milestone=milestone,
    )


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
    phase_usd: dict[BudgetPhase, float] = field(default_factory=dict)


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

    def phase_spent(self, phase: BudgetPhase) -> float:
        """Return actual spend committed to `phase`."""
        return self.spent_by_phase.get(phase, 0.0)

    def phase_running(self, phase: BudgetPhase) -> float:
        """Return authorized in-flight liability currently reserved for `phase`."""
        return self.running_by_phase.get(phase, 0.0)

    def add_running(self, phase: BudgetPhase, delta: float) -> BudgetLedger:
        """Return a new ledger with `delta` USD reserved as in-flight liability for `phase`."""
        if not math.isfinite(delta) or delta < 0.0:
            raise ValueError(f"add_running delta must be finite and non-negative, got {delta!r}")
        next_running = dict(self.running_by_phase)
        next_running[phase] = next_running.get(phase, 0.0) + delta
        return BudgetLedger(
            spent_usd=self.spent_usd,
            running_usd=self.running_usd + delta,
            build_receipt_usd=self.build_receipt_usd,
            spent_by_phase=self.spent_by_phase,
            running_by_phase=next_running,
        )

    def commit_spend(self, phase: BudgetPhase, spend: float, release_running: float = 0.0) -> BudgetLedger:
        """Return a new ledger recording `spend` for `phase` and releasing `release_running`."""
        if not math.isfinite(spend) or spend < 0.0:
            raise ValueError(f"commit_spend spend must be finite and non-negative, got {spend!r}")
        if not math.isfinite(release_running) or release_running < 0.0:
            raise ValueError(
                f"commit_spend release_running must be finite and non-negative, got {release_running!r}"
            )
        next_spent = dict(self.spent_by_phase)
        next_spent[phase] = next_spent.get(phase, 0.0) + spend
        next_running = dict(self.running_by_phase)
        rem_phase = max(0.0, next_running.get(phase, 0.0) - release_running)
        if rem_phase > 0.0:
            next_running[phase] = rem_phase
        else:
            _ = next_running.pop(phase, None)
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
    """Cost admission verdict with per-phase projections and optional affordable fallback."""

    admitted: bool
    estimate: CostEstimate
    projected_total_usd: float
    reason: str
    suggested_spec: PostTrainSpec | None = None
    phase_projected_usd: dict[BudgetPhase, float] = field(default_factory=dict)


def _is_hex_sha256(val: str) -> bool:
    return len(val) == 64 and all(ch in "0123456789abcdef" for ch in val)


def default_rates_for_spec(plan: PostTrainSpec) -> ThroughputRates:
    """Return baseline per-GPU throughput rates and GPU hourly rate for `plan`."""
    return ThroughputRates(
        rl_action_tok_per_s=plan.default_rl_action_tok_per_s,
        gpu_usd_per_hour=gpu_hourly_rate_usd(plan.gpu),
    )


def planned_jobs(  # noqa: PLR0912
    plan: PostTrainSpec,
    *,
    include_calibrate: bool = False,
) -> tuple[ScheduledJob, ...]:
    """Return the exact ordered jobs selected by `plan`, skipping disabled and zero-sized phases."""
    jobs: list[ScheduledJob] = []
    if plan.stage == "rl_pilot":
        return (ScheduledJob("rl_pilot", "rl"),)
    if plan.stage == "calibrate":
        return (ScheduledJob("calibrate", "calibration"),)
    if plan.stage == "eval":
        kind: ScheduledJobKind = "eval_locked" if plan.eval_panel == "locked" else "eval"
        return (ScheduledJob(kind, "eval"),)

    if plan.stage == "all":
        if plan.long_extension == "run":
            jobs.extend(
                (ScheduledJob("long_extension", "long_extension"), ScheduledJob("eval", "eval", eval_stage="long_extension"))
            )
        if include_calibrate:
            jobs.append(ScheduledJob("calibrate", "calibration"))
        has_posttrain_stage = False
        if plan.sft_steps > 0:
            jobs.extend((ScheduledJob("sft", "sft"), ScheduledJob("eval", "eval", eval_stage="sft")))
            has_posttrain_stage = True
        if plan.pref_steps > 0:
            jobs.extend((ScheduledJob("pref", "pref"), ScheduledJob("eval", "eval", eval_stage="pref")))
            has_posttrain_stage = True
        if plan.rl_rollout_batches > 0:
            jobs.extend((ScheduledJob("rl", "rl"), ScheduledJob("eval", "eval", eval_stage="rl")))
            has_posttrain_stage = True
        if plan.eval_panel == "locked" and has_posttrain_stage:
            jobs.append(ScheduledJob("eval_locked", "eval"))
        return tuple(jobs)

    if plan.stage == "long_extension":
        jobs.append(ScheduledJob("long_extension", "long_extension"))
    elif plan.stage == "sft" and plan.sft_steps > 0:
        jobs.append(ScheduledJob("sft", "sft"))
    elif plan.stage == "pref" and plan.pref_steps > 0:
        jobs.append(ScheduledJob("pref", "pref"))
    elif plan.stage == "rl" and plan.rl_rollout_batches > 0:
        jobs.append(ScheduledJob("rl", "rl"))

    if jobs and plan.eval_after != "off":
        eval_kind: ScheduledJobKind = "eval_locked" if plan.eval_after == "locked" else "eval"
        jobs.append(ScheduledJob(eval_kind, "eval", eval_stage=plan.stage))
    return tuple(jobs)


def sft_execution_policy(fp8: str) -> str:
    """Bind calibration, compilation and optimizer resumes to the same selected-action Hopper path."""
    if fp8 not in SFT_FP8_MODES:
        raise ValueError(f"Unsupported SFT FP8 mode {fp8!r}")
    return (
        f"hopper-bf16-fp8{fp8}-mb{CUDA_MICROBATCH_TOKENS}-long{CUDA_LONG_MICROBATCH_TOKENS}"
        "-selected-gap2-adamw-v4"
    )


def calibration_probes_for_mode(
    calibrate_for: CalibrateForMode,
    *,
    has_pref: bool,
    has_rl: bool,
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


EVAL_BASELINE_CACHE_VERSION = "eod_chat_v8_pinned_retention"


def eval_baseline_cache_version(eval_stage: str) -> str:
    """Keep pre-graph RL scores out of both the cost estimate and the paired evaluation."""
    return EVAL_BASELINE_CACHE_VERSION + ("_rl_graph_v1" if eval_stage == "rl" else "")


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
            "prompt_format": eval_baseline_cache_version(eval_stage),
            **({"preference_panel": 2} if eval_stage == "pref" else {}),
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
        has_pref=plan.pref_pairs > 0,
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
    preference_generation: bool,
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
        eff_pub = plan.dev_public_examples
        pub_h = (0.15 if eff_pub == 0 else 0.05 * (float(eff_pub) / float(DEFAULT_DEV_PUBLIC_EVAL_EXAMPLES))) * seq_mult
        sandbox_usd = DEV_EVAL_SANDBOX_USD
    # 8 per-domain buckets (math, code, tools, python_tool, chat, preference, code_broad, chat_broad) + grounding = 9 domains.
    total_cases = 8 * cases_per_domain + grounded_cases
    if preference_generation:
        # One independent generation for every ranking, including three Python families of twelve.
        total_cases += cases_per_domain
        sandbox_usd *= 1.125  # Extra quarter-domain of submissions beside the two code domains.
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
    stage_remaining_fractions: Mapping[str, float] | None = None,
    eval_baseline_cached: bool = False,
) -> CostEstimate:
    """Project wall hours and USD spend for explicit scheduled jobs using per-GPU rates."""
    r = default_rates_for_spec(plan) if rates is None else rates
    agg_usd_per_h = plan.world_size * r.gpu_usd_per_hour
    fracs: Mapping[str, float] = {} if stage_remaining_fractions is None else stage_remaining_fractions

    def _frac(name: str) -> float:
        return max(0.0, min(1.0, float(fracs.get(name, 1.0))))

    if jobs is not None:
        active_jobs = tuple(jobs)
    else:
        active_jobs = planned_jobs(plan, include_calibrate=True)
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
        elif job.kind in {"rl", "rl_pilot"}:
            rl_f = _frac(job.kind)
            rollouts = (
                plan.pilot_batches * plan.rl_prompts_per_batch * plan.group_size
                if job.kind == "rl_pilot"
                else plan.rl_rollouts
            )
            eff_rl_mean_gen = float(plan.rl_mean_gen_tokens) if r.rl_mean_gen_tokens is None else r.rl_mean_gen_tokens
            r_h = (rollouts * eff_rl_mean_gen * rl_f) / (r.rl_action_tok_per_s * plan.world_size * 3600.0)
            if job.kind == "rl" and plan.rl_kl_coeff > 0.0:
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
                preference_generation=job.eval_stage == "pref" or (
                    job.eval_stage is None and (
                        plan.stage == "pref"
                        or (plan.stage == "eval" and plan.targeted_preferences)
                        # A final comparison can select any promoted stage.
                        or (plan.stage == "all" and plan.pref_steps > 0)
                    )
                ),
            )
            eval_h += e_h * ev_f
            eval_sandbox_usd += e_sb * ev_f

    cpu_build_h = plan.cpu_build_hours if run_cpu_build else 0.0
    cpu_build_usd = cpu_build_h * MODAL_CPU_MEM_4C_16G_USD_PER_HOUR

    ext_est = StageCostEstimate("long_extension", ext_h, ext_h * agg_usd_per_h)
    sft_est = StageCostEstimate("sft", sft_h, sft_h * agg_usd_per_h)
    pref_est = StageCostEstimate("pref", pref_h, pref_h * agg_usd_per_h)
    rl_est = StageCostEstimate("rl", rl_h, rl_h * agg_usd_per_h)
    calib_est = StageCostEstimate("calibration", calib_h, calib_h * agg_usd_per_h)
    # Evaluation runs on a single GPU matching the plan's GPU family.
    eval_est = StageCostEstimate("eval", eval_h, eval_h * r.gpu_usd_per_hour)
    total_cpu_sandbox_usd = cpu_build_usd + rl_sandbox_usd + calib_sandbox_usd + eval_sandbox_usd
    cpu_est = StageCostEstimate("cpu_sandbox", cpu_build_h, total_cpu_sandbox_usd)

    phase_costs: tuple[tuple[BudgetPhase, float], ...] = (
        ("long_extension", ext_est.usd),
        ("sft", sft_est.usd),
        ("pref", pref_est.usd),
        ("rl", rl_est.usd + rl_sandbox_usd),
        ("eval", eval_est.usd + eval_sandbox_usd),
        ("calibration", calib_est.usd + calib_sandbox_usd),
    )
    phase_usd: dict[BudgetPhase, float] = {
        p_name: p_cost
        for p_name, p_cost in phase_costs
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
    """Suggest halving RL prompts if that brings the plan within budget without dropping a domain."""
    if plan.rl_prompts <= plan.rl_prompts_per_batch:
        return None
    half_prompts = ((plan.rl_prompts // 2) // plan.rl_prompts_per_batch) * plan.rl_prompts_per_batch
    cand = replace(plan, rl_prompts=half_prompts)
    est = estimate(cand, rates, include_cpu_build=ledger.build_receipt_usd <= 0.0)
    if ledger.total_committed_usd + ledger.running_usd + est.reserved_usd > plan.budget_ceiling_usd:
        return None
    for p_name, p_est in est.phase_usd.items():
        p_cap = cand.phase_budgets.for_phase(p_name)
        if p_cap is not None and ledger.phase_spent(p_name) + ledger.phase_running(p_name) + 1.20 * p_est > p_cap:
            return None
    return cand


def admit(  # noqa: PLR0913
    plan: PostTrainSpec,
    ledger: BudgetLedger | None = None,
    rates: ThroughputRates | None = None,
    *,
    jobs: Sequence[ScheduledJob] | None = None,
    include_cpu_build: bool | None = None,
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
        stage_remaining_fractions=stage_remaining_fractions,
        eval_baseline_cached=eval_baseline_cached,
    )
    projected = led.total_committed_usd + led.running_usd + est.reserved_usd
    phase_projected: dict[BudgetPhase, float] = {}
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
    resume_training_config: Mapping[str, object] | None,
    resume_step: int | None = None,
) -> ScalingJobSpec:
    """Build the `717M c8` `long_extension` `ScalingJobSpec` from `sota_717m`.

    Supports configurable `extra_pretrain_tokens` by constructing a matching `Schedule717MSpec`
    when `plan.extra_pretrain_tokens != DEFAULT_LONG_EXT_TOKENS`. Always requires real saved
    `resume_training_config` loaded from the completed `extension` or partial `long_extension` checkpoint.
    """
    if resume_training_config is None:
        raise ValueError(
            "long_extension requires real saved training_config loaded from the extension resume checkpoint"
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


def validate_v5_c8_parent_contract(  # noqa: PLR0912, PLR0913
    model_cfg: Mapping[str, object],
    *,
    num_params: int,
    expected_max_seq_len: int | None = None,
    parent_summary: Mapping[str, object] | None = None,
    expected_corpus_manifest_hash: str | None = None,
    expected_tokenizer_sha256: str | None = None,
    required_milestone: RequiredMilestone | None = None,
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
