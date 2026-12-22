"""Pinned Corpus v5 (`sota_v5_21b`) recipe, global holdout routing, census, and eval writers.

Pure local/CPU module (zero Modal dependency) encoding the Corpus v5 contract:
  - Frozen `V = 49,152` vocabulary (`32` special control tokens `0..31`, Qwen-style ` ?\\p{N}` regex).
  - Multi-language permissive code (`codeparrot/github-code`, 20 curated languages, fail-closed SPDX).
  - Exact `262,144,001`-ID shards (`[0]` unscored seed + `4,000 * 65,536` scored targets -> `72` main
    `L=512` + `8` extension `L=2,048` blocks = `20,971,520,000` primary targets, PLUS a dedicated
    `long_extension` `L=8,192` split for long-horizon reasoning/tool/code trajectories).
  - Global deterministic group-level split partitioning BEFORE tokenizer fitting (overflow stays
    quarantined forever and never leaks into training).
  - Supply-aware feasible quota planning with explicit capability-class AND long-context raw gates
    (`>= 80%` per class, nonzero `kind == "tool_loop"` closed loops, bounded replay `<= 2x` on
    scarce chat/tool pools, `1x` on raw/FIM/OpenThoughts/Synth-APIGen/local fixtures).
  - Raw-only `eval/{dev,final}.bin` (whole documents, single initial seed) and separate structured
    `eval/{dev,final}_capability.jsonl` panels covering chat, reasoning, tool loops, tool calls,
    and PSM FIM (with `middle_mask`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from aro.data.benchmark_registry import benchmark_registry_sha256
from aro.data.chat_format import (
    EOD_ID,
    FORMATTER_VERSION,
    V5_PRETOKENIZER_REGEX,
    V5_SPECIAL_TOKENS,
    EncodedStructuredRecord,
)
from aro.data.scaling_corpus import PackedSplitStats, atomic_write_json
from aro.data.v5_packer import (
    V5_UPDATE_TOKENS,
    V5_UPDATES_PER_FULL_BLOCK,
    AtomicPlacement,
    PackableRecord,
    allocate_integer_quotas,
    compute_schedulable_atomic_capacity,
    stable_pack_digest,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

V5_VOCAB_SIZE = 49_152
V5_SEED = 42
V5_ROUTING_VERSION = "v5_route_2"
V5_ADAPTER_VERSION = "v5_adapt_2"
V5_REPLAY_POLICY_VERSION = "v5_replay_2"
V5_EVAL_POLICY_VERSION = "v5_eval_2"
V5_COOLDOWN_V2_VERSION = "v5_cd2_1"

type V5SplitKind = Literal["train", "dev", "final", "long"]
type V5PhaseName = Literal["main", "extension", "long_extension"]
type V5CapabilityClass = Literal["chat", "reasoning", "tools", "fim_psm"]

# Exact 40-hex HF dataset revisions pinned for reproducible builds.
V5_SOURCE_REVISIONS: dict[str, str] = {
    "HuggingFaceTB/smollm-corpus": "3ba9d605774198c5868892d7a8deda78031a781f",
    "mlfoundations/dclm-baseline-1.0-parquet": "817d6752765f6a41261085171dd546b104f60626",
    "HuggingFaceTB/finemath": "e92b25a616738fe95dc186b64dfb19f9c8525594",
    "codeparrot/github-code": "b5661e6b17396364b2bcf8e68977b0d28e1ebd19",
    "emozilla/pg19": "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4",
    "HuggingFaceTB/smoltalk2": "fc6cc2103c066455aade5d7fbb346039ae36ca5e",
    "argilla/Synth-APIGen-v0.1": "20107f6709aabd18c7f7b4afc96fe7bfe848b5bb",
}

# Curated 20-language allowlist for `codeparrot/github-code` (excludes HTML/CSS/TeX/Markdown noise).
V5_CODE_LANGUAGES: frozenset[str] = frozenset(
    {
        "Python",
        "JavaScript",
        "TypeScript",
        "C",
        "C++",
        "Rust",
        "GO",
        "Java",
        "C#",
        "SQL",
        "Shell",
        "Ruby",
        "PHP",
        "Scala",
        "Lua",
        "Haskell",
        "Julia",
        "CMake",
        "Dockerfile",
        "Makefile",
    }
)

# Exact 1,000,000,000 UTF-8 byte stratified train-only tokenizer fit budget.
V5_FIT_BYTES: dict[str, int] = {
    "fineweb": 460_000_000,
    "dclm": 300_000_000,
    "cosmopedia": 100_000_000,
    "finemath": 60_000_000,
    "code": 60_000_000,
    "pg19": 10_000_000,
    "magpie": 6_000_000,
    "system_think": 3_000_000,
    "hermes": 1_000_000,
}

# Exact parts-per-million predicted-target allocations (each sums to 1,000,000).
V5_MAIN_PPM: dict[str, int] = {
    "fineweb": 476_700,
    "dclm": 317_800,
    "cosmopedia": 100_000,
    "finemath": 50_000,
    "code_ltr": 35_000,
    "code_psm": 15_000,
    "magpie": 4_800,
    "persona_if": 190,
    "everyday": 10,
    "system_think": 100,
    "synth_apigen": 300,
    "local_loops": 100,
}

V5_EXT_PPM: dict[str, int] = {
    "long_fineweb": 360_000,
    "long_dclm": 240_000,
    "pg19": 150_000,
    "long_code": 40_000,
    "code_psm": 10_000,
    "fineweb": 84_000,
    "dclm": 56_000,
    "cosmopedia": 20_000,
    "finemath": 10_000,
    "magpie": 13_000,
    "persona_if": 2_000,
    "system_think": 6_000,
    "multiturn_think": 2_500,
    "openthoughts": 4_500,
    "hermes": 1_500,
    "smolagents": 50,
    "local_loops": 450,
}

# Dedicated L=8,192 long-horizon split capturing intact 2,049..8,192 trajectories + long code/books.
V5_LONG_EXT_PPM: dict[str, int] = {
    "long_fineweb": 300_000,
    "long_dclm": 200_000,
    "pg19": 200_000,
    "long_code": 120_000,
    "code_psm": 30_000,
    "openthoughts": 60_000,
    "system_think": 25_000,
    "multiturn_think": 20_000,
    "magpie": 20_000,
    "hermes": 10_000,
    "smolagents": 10_000,
    "local_loops": 5_000,
}

# Cooldown V2 (`v5_cd2_1`) L=2,048 extension-only mixture (sums to 1,000,000 PPM).
V5_COOLDOWN_V2_PPM: dict[str, int] = {
    "long_fineweb": 290_000,
    "fineweb": 155_000,
    "long_dclm": 150_000,
    "dclm": 70_000,
    "cosmopedia": 110_000,
    "finemath": 85_000,
    "long_code": 35_000,
    "code_ltr": 45_000,
    "code_psm": 20_000,
    "magpie": 15_000,
    "persona_if": 2_000,
    "system_think": 12_000,
    "multiturn_think": 5_500,
    "openthoughts": 3_000,
    "hermes": 1_500,
    "smolagents": 100,
    "local_loops": 100,
    "synth_apigen": 800,
}

V5_RAW_EVAL_PPM: dict[str, int] = {
    "fineweb": 480_000,
    "dclm": 320_000,
    "cosmopedia": 100_000,
    "finemath": 50_000,
    "code_ltr": 50_000,
}

V5_LONG_RAW_SOURCES: frozenset[str] = frozenset({"long_fineweb", "long_dclm", "pg19", "long_code"})

V5_SOURCE_CAPABILITY_CLASS: dict[str, V5CapabilityClass] = {
    "magpie": "chat",
    "persona_if": "chat",
    "everyday": "chat",
    "system_think": "reasoning",
    "multiturn_think": "reasoning",
    "openthoughts": "reasoning",
    "synth_apigen": "tools",
    "local_loops": "tools",
    "hermes": "tools",
    "smolagents": "tools",
    "code_psm": "fim_psm",
}

V5_CLOSED_TOOL_LOOP_SOURCES: frozenset[str] = frozenset({"local_loops", "hermes", "smolagents"})
V5_MAX_CLUSTER_USES_2: frozenset[str] = frozenset(
    {"magpie", "persona_if", "everyday", "system_think", "multiturn_think", "hermes", "smolagents"}
)

V5_SMOLTALK2_SPLITS: dict[str, tuple[str, str]] = {
    "magpie": ("SFT", "smoltalk_smollm3_smol_magpie_ultra_no_think"),
    "persona_if": ("SFT", "tulu_3_sft_personas_instruction_following_no_think"),
    "everyday": ("SFT", "smoltalk_smollm3_everyday_conversations_no_think"),
    "system_think": ("SFT", "smoltalk_systemchats_Qwen3_32B_think"),
    "multiturn_think": ("SFT", "multi_turn_reasoning_if_think"),
    "openthoughts": ("Mid", "OpenThoughts3_1.2M"),
    "hermes": ("SFT", "hermes_function_calling_v1_no_think"),
    "smolagents": ("SFT", "smolagents_toolcalling_traces_think"),
}


@dataclass(frozen=True, slots=True)
class V5CorpusPreset:
    """Immutable specification for a v5 corpus build (`smoke_v5` or `sota_v5_21b`)."""

    preset_name: str
    vocab_size: int
    main_updates: int
    ext_updates: int
    long_ext_updates: int
    updates_per_block: int
    main_seq_len: int
    ext_seq_len: int
    long_ext_seq_len: int
    update_tokens: int
    dev_raw_targets: int
    final_raw_targets: int
    long_eval_docs: int
    long_eval_tokens: int
    tokenizer_fit_bytes: int
    local_tool_loop_count: int
    ext_updates_per_block: int | None = None
    long_ext_updates_per_block: int | None = None
    raw_holdout_bucket_size: int = 50  # out of 10,000 per eval bucket (0.5% in prod, 5% in smoke)
    cap_holdout_bucket_size: int = 200  # out of 10,000 per eval bucket (2% in prod, 10% in smoke)
    seed: int = V5_SEED

    def __post_init__(self) -> None:
        if self.vocab_size != V5_VOCAB_SIZE:
            raise ValueError(f"v5 corpus requires vocab_size={V5_VOCAB_SIZE}, got {self.vocab_size}")
        if self.update_tokens != V5_UPDATE_TOKENS:
            raise ValueError(f"v5 corpus requires update_tokens={V5_UPDATE_TOKENS}")
        if min(self.main_updates, self.ext_updates, self.updates_per_block) <= 0:
            raise ValueError("Update counts must be positive")
        if self.long_ext_updates < 0:
            raise ValueError("long_ext_updates must be non-negative")
        for seq_l in (self.main_seq_len, self.ext_seq_len, self.long_ext_seq_len):
            if self.update_tokens % seq_l != 0:
                raise ValueError(f"update_tokens ({self.update_tokens}) not divisible by seq_len={seq_l}")
        if not 0 < self.raw_holdout_bucket_size * 3 < 10_000:
            raise ValueError("raw_holdout_bucket_size * 3 must be in (0, 10_000)")
        if not 0 < self.cap_holdout_bucket_size * 2 < 10_000:
            raise ValueError("cap_holdout_bucket_size * 2 must be in (0, 10_000)")

    @property
    def main_targets(self) -> int:
        return self.main_updates * self.update_tokens

    @property
    def ext_targets(self) -> int:
        return self.ext_updates * self.update_tokens

    @property
    def long_ext_targets(self) -> int:
        return self.long_ext_updates * self.update_tokens

    def phase_updates(self, phase: V5PhaseName) -> int:
        if phase == "main":
            return self.main_updates
        if phase == "extension":
            return self.ext_updates
        return self.long_ext_updates

    def phase_targets(self, phase: V5PhaseName) -> int:
        return self.phase_updates(phase) * self.update_tokens

    def phase_seq_len(self, phase: V5PhaseName) -> int:
        if phase == "main":
            return self.main_seq_len
        if phase == "extension":
            return self.ext_seq_len
        return self.long_ext_seq_len

    def phase_streams(self, phase: V5PhaseName) -> int:
        return self.update_tokens // self.phase_seq_len(phase)

    def phase_updates_per_block(self, phase: V5PhaseName) -> int:
        if phase == "main":
            return self.updates_per_block
        if phase == "extension":
            return self.ext_updates_per_block if self.ext_updates_per_block is not None else self.updates_per_block
        return (
            self.long_ext_updates_per_block
            if self.long_ext_updates_per_block is not None
            else self.updates_per_block
        )

    def phase_num_blocks(self, phase: V5PhaseName) -> int:
        ups = self.phase_updates(phase)
        if ups == 0:
            return 0
        upb = self.phase_updates_per_block(phase)
        return (ups + upb - 1) // upb

    def phase_stream_capacity(self, phase: V5PhaseName) -> int:
        """Exact label capacity of one contiguous stream inside one packed block of `phase`."""
        upb = min(self.phase_updates(phase), self.phase_updates_per_block(phase))
        return upb * self.phase_seq_len(phase)

    def max_placeable_raw_label_len(self, phase: V5PhaseName, *, is_pg19: bool = False) -> int:
        """Maximum raw document label length physically guaranteed to fit inside one stream of `phase`.

        Leaves at least `2 * seq_len` closing headroom whenever stream capacity exceeds `2 * seq_len`,
        and strictly caps to `32,769` general raw (`65,537` PG-19) in full production blocks.
        """
        cap_limit = 65_537 if is_pg19 else 32_769
        stream_cap = self.phase_stream_capacity(phase)
        seq_l = self.phase_seq_len(phase)
        safe_cap = (stream_cap - 2 * seq_l) if stream_cap > 3 * seq_l else max(seq_l, stream_cap // 2)
        return min(cap_limit, safe_cap)

    def recipe_sha256(self) -> str:
        """Return full 64-hex SHA-256 over the immutable v5 recipe, pins, routing, and benchmarks."""
        payload = {
            "preset": asdict(self),
            "formatter_version": FORMATTER_VERSION,
            "routing_version": V5_ROUTING_VERSION,
            "adapter_version": V5_ADAPTER_VERSION,
            "replay_policy_version": V5_REPLAY_POLICY_VERSION,
            "eval_policy_version": V5_EVAL_POLICY_VERSION,
            "benchmark_registry_sha256": benchmark_registry_sha256(),
            "special_tokens": list(V5_SPECIAL_TOKENS),
            "regex": V5_PRETOKENIZER_REGEX,
            "revisions": V5_SOURCE_REVISIONS,
            "code_languages": sorted(V5_CODE_LANGUAGES),
            "smoltalk2_splits": V5_SMOLTALK2_SPLITS,
            "max_cluster_uses_2": sorted(V5_MAX_CLUSTER_USES_2),
            "main_ppm": V5_MAIN_PPM,
            "ext_ppm": V5_EXT_PPM,
            "long_ext_ppm": V5_LONG_EXT_PPM,
            "raw_eval_ppm": V5_RAW_EVAL_PPM,
            "fit_bytes": V5_FIT_BYTES,
        }
        return stable_pack_digest(payload)


def build_v5_preset(name: Literal["smoke_v5", "sota_v5_21b"]) -> V5CorpusPreset:
    """Return a validated v5 corpus build preset aligned with 717M training presets."""
    if name == "smoke_v5":
        return V5CorpusPreset(
            preset_name="smoke_v5",
            vocab_size=V5_VOCAB_SIZE,
            main_updates=40,  # 2 blocks of 20 updates = 2,621,440 targets (matches 717m_smoke!)
            ext_updates=16,  # 2 blocks of 8 updates = 1,048,576 targets (matches 717m_smoke!)
            long_ext_updates=4,  # 1 block of 4 updates = 262,144 L=8,192 targets
            updates_per_block=20,
            ext_updates_per_block=8,
            long_ext_updates_per_block=4,
            main_seq_len=512,
            ext_seq_len=2048,
            long_ext_seq_len=8192,
            update_tokens=V5_UPDATE_TOKENS,
            dev_raw_targets=131_072,
            final_raw_targets=131_072,
            long_eval_docs=32,
            long_eval_tokens=2_080,
            tokenizer_fit_bytes=64_000_000,
            local_tool_loop_count=600,
            raw_holdout_bucket_size=500,  # 5% dev / 5% final / 5% long in smoke
            cap_holdout_bucket_size=1_000,  # 10% dev / 10% final in smoke
        )
    return V5CorpusPreset(
        preset_name="sota_v5_21b",
        vocab_size=V5_VOCAB_SIZE,
        main_updates=288_000,  # 72 blocks * 4,000 = 18,874,368,000 targets
        ext_updates=32_000,  # 8 blocks * 4,000 = 2,097,152,000 targets
        long_ext_updates=8_000,  # 2 blocks * 4,000 = 524,288,000 L=8,192 targets
        updates_per_block=V5_UPDATES_PER_FULL_BLOCK,
        ext_updates_per_block=V5_UPDATES_PER_FULL_BLOCK,
        long_ext_updates_per_block=V5_UPDATES_PER_FULL_BLOCK,
        main_seq_len=512,
        ext_seq_len=2048,
        long_ext_seq_len=8192,
        update_tokens=V5_UPDATE_TOKENS,
        dev_raw_targets=10_000_000,
        final_raw_targets=10_000_000,
        long_eval_docs=2_048,
        long_eval_tokens=2_080,
        tokenizer_fit_bytes=1_000_000_000,
        local_tool_loop_count=12_000,
        raw_holdout_bucket_size=50,  # 0.5% dev / 0.5% final / 0.5% long
        cap_holdout_bucket_size=200,  # 2% dev / 2% final
    )


def route_v5_group_split(
    group_key: str | bytes,
    *,
    is_capability: bool,
    seed: int = V5_SEED,
    raw_holdout_bucket_size: int = 50,
    cap_holdout_bucket_size: int = 200,
) -> V5SplitKind:
    """Assign an entire canonical deduplication cluster deterministically BEFORE tokenizer fitting.

    Uses 10,000 buckets:
      - Raw groups: `[0, b)` dev, `[b, 2b)` final, `[2b, 3b)` long, rest train (`b=50` prod / `500` smoke).
      - Capability groups: `[0, c)` dev, `[c, 2c)` final, rest train (`c=200` prod / `1000` smoke).
    Held-out clusters NEVER overflow into train.
    """
    raw = group_key.encode("utf-8") if isinstance(group_key, str) else group_key
    h = hashlib.blake2b(f"{seed}:".encode() + raw, digest_size=8).digest()
    bucket = int.from_bytes(h, "little") % 10_000
    if is_capability:
        if bucket < cap_holdout_bucket_size:
            return "dev"
        if bucket < 2 * cap_holdout_bucket_size:
            return "final"
        return "train"
    if bucket < raw_holdout_bucket_size:
        return "dev"
    if bucket < 2 * raw_holdout_bucket_size:
        return "final"
    if bucket < 3 * raw_holdout_bucket_size:
        return "long"
    return "train"


def max_cluster_uses(source: str) -> int:
    """Return allowed parent exposures (2 for scarce named chat/trace/tool pools, 1 otherwise)."""
    return 2 if source in V5_MAX_CLUSTER_USES_2 else 1


@dataclass(frozen=True, slots=True)
class FeasibleQuotaPlan:
    """Supply-checked phase target quotas with explicit deviation accounting and gate verification."""

    phase: V5PhaseName
    total_targets: int
    requested_targets: dict[str, int]
    feasible_targets: dict[str, int]
    supply_targets: dict[str, int]
    deviations: dict[str, int]
    class_fulfillment: dict[str, float]
    long_raw_fulfillment: float = 1.0


def plan_feasible_phase_quotas(  # noqa: PLR0912, PLR0914, PLR0915
    phase: V5PhaseName,
    total_targets: int,
    ppm_by_source: Mapping[str, int],
    supply_by_source: Mapping[str, int],
    *,
    min_class_fulfillment: float = 0.80,
    min_long_raw_fulfillment: float = 0.80,
    closed_tool_loop_supply_by_source: Mapping[str, int] | None = None,
    min_record_len_by_source: Mapping[str, int] | None = None,
    pre_multiplied_sources: Collection[str] | None = None,
    min_closed_tool_loop_len_by_source: Mapping[str, int] | None = None,
) -> FeasibleQuotaPlan:
    """Compute a frozen feasible quota plan from actual post-filter unique supply.

    Enforces:
      - Caps every source at `max_cluster_uses(src) * supply_by_source[src]`.
      - Drops tiny sub-record quotas (`req < min_record_len_by_source[src]`) cleanly into shortfall.
      - Reassigns capability shortfalls within the same capability class first.
      - Reassigns long-context raw shortfalls (`long_fineweb`, `long_dclm`, `pg19`, `long_code`)
        within other long-context raw sources first and requires `>= min_long_raw_fulfillment` (80%)
        so an extension phase can NEVER silently degrade into short web text.
      - Requires `>= min_class_fulfillment` (80%) for every capability class present in the phase.
      - Requires strictly positive `kind == "tool_loop"` closed-loop tool supply.
    """
    requested = allocate_integer_quotas(total_targets, ppm_by_source)
    pre_mult: frozenset[str] = (
        frozenset(pre_multiplied_sources) if pre_multiplied_sources is not None else frozenset()
    )
    cap_by_src = {
        src: (
            max(0, supply_by_source.get(src, 0))
            if src in pre_mult
            else max_cluster_uses(src) * max(0, supply_by_source.get(src, 0))
        )
        for src in requested
    }
    feasible: dict[str, int] = {}
    shortfalls_by_class: dict[str, int] = {}
    long_raw_shortfall = 0
    short_raw_shortfall = 0

    for src, req in requested.items():
        cap = cap_by_src[src]
        min_len = 0 if min_record_len_by_source is None else min_record_len_by_source.get(src, 0)
        take = min(req, cap)
        if min_len > 0 and 0 < take < min_len:
            take = 0
            cap_by_src[src] = 0
        feasible[src] = take
        short = req - take
        if short > 0:
            cls_name = V5_SOURCE_CAPABILITY_CLASS.get(src)
            if cls_name is not None:
                shortfalls_by_class[cls_name] = shortfalls_by_class.get(cls_name, 0) + short
            elif src in V5_LONG_RAW_SOURCES:
                long_raw_shortfall += short
            else:
                short_raw_shortfall += short

    # 1. Reassign capability shortfalls within the same capability class first.
    unmet_cap = 0
    for cls_name, deficit in sorted(shortfalls_by_class.items()):
        rem = deficit
        donors = sorted(
            src
            for src in requested
            if V5_SOURCE_CAPABILITY_CLASS.get(src) == cls_name and cap_by_src[src] > feasible[src]
        )
        for donor in donors:
            if rem <= 0:
                break
            headroom = cap_by_src[donor] - feasible[donor]
            add = min(rem, headroom)
            feasible[donor] += add
            rem -= add
        unmet_cap += rem

    # 2. Reassign long-context raw shortfalls ONLY within long-context raw sources first.
    unmet_long_raw = 0
    if long_raw_shortfall > 0:
        rem = long_raw_shortfall
        long_donors = sorted(
            src
            for src in requested
            if src in V5_LONG_RAW_SOURCES and cap_by_src[src] > feasible[src]
        )
        for donor in long_donors:
            if rem <= 0:
                break
            headroom = cap_by_src[donor] - feasible[donor]
            add = min(rem, headroom)
            feasible[donor] += add
            rem -= add
        unmet_long_raw = rem

    # 3. Verify explicit long-context raw fulfillment gate (>= 80%).
    long_raw_req = sum(req for src, req in requested.items() if src in V5_LONG_RAW_SOURCES)
    long_raw_fulfillment = 1.0
    if long_raw_req > 0:
        long_raw_got = sum(feasible[src] for src in requested if src in V5_LONG_RAW_SOURCES)
        long_raw_fulfillment = round(float(long_raw_got) / float(long_raw_req), 6)
        if long_raw_fulfillment < min_long_raw_fulfillment:
            raise ValueError(
                f"Phase {phase!r} long-context raw sources fulfilled only "
                + f"{long_raw_fulfillment:.1%} ({long_raw_got:,}/{long_raw_req:,} < "
                + f"{min_long_raw_fulfillment:.0%})"
            )

    # 4. Verify capability-class fulfillment gates (>= 80%) and closed-loop tool presence.
    class_fulfillment: dict[str, float] = {}
    for cls_name in ("chat", "reasoning", "tools", "fim_psm"):
        cls_req = sum(
            req for src, req in requested.items() if V5_SOURCE_CAPABILITY_CLASS.get(src) == cls_name
        )
        if cls_req <= 0:
            continue
        cls_got = sum(
            feasible[src]
            for src in requested
            if V5_SOURCE_CAPABILITY_CLASS.get(src) == cls_name
        )
        frac = float(cls_got) / float(cls_req)
        class_fulfillment[cls_name] = round(frac, 6)
        if frac < min_class_fulfillment:
            raise ValueError(
                f"Phase {phase!r} capability class {cls_name!r} fulfilled only "
                + f"{frac:.1%} ({cls_got:,}/{cls_req:,} targets < {min_class_fulfillment:.0%})"
            )

    if closed_tool_loop_supply_by_source is not None:
        closed_tool_targets = 0
        for src in V5_CLOSED_TOOL_LOOP_SOURCES:
            feas_s = feasible.get(src, 0)
            loop_cap = (
                max(0, closed_tool_loop_supply_by_source.get(src, 0))
                if src in pre_mult
                else max_cluster_uses(src) * max(0, closed_tool_loop_supply_by_source.get(src, 0))
            )
            min_loop = (
                0
                if min_closed_tool_loop_len_by_source is None
                else int(min_closed_tool_loop_len_by_source.get(src, 0))
            )
            if min_loop > 0 and feas_s < min_loop:
                continue
            closed_tool_targets += min(feas_s, loop_cap)
    else:
        closed_tool_targets = sum(feasible.get(src, 0) for src in V5_CLOSED_TOOL_LOOP_SOURCES)
    if closed_tool_targets <= 0:
        raise ValueError(
            f"Phase {phase!r} has zero closed-loop tool targets (kind=='tool_loop' in local_loops/hermes/smolagents)"
        )

    # 5. Redirect remaining shortfall 60:40 to primary raw web (`fineweb`/`dclm` or `long_fineweb`/`long_dclm`).
    total_redirect = unmet_cap + unmet_long_raw + short_raw_shortfall
    if total_redirect > 0:
        primary_pair = (
            ("fineweb", "dclm")
            if ("fineweb" in feasible and "dclm" in feasible)
            else ("long_fineweb", "long_dclm")
        )
        fw_k, dclm_k = primary_pair
        if fw_k not in feasible or dclm_k not in feasible:
            raise ValueError(
                f"Phase {phase!r} cannot redirect {total_redirect} shortfall without {primary_pair}"
            )
        fw_add = (total_redirect * 60) // 100
        fw_headroom = cap_by_src[fw_k] - feasible[fw_k]
        dclm_headroom = cap_by_src[dclm_k] - feasible[dclm_k]
        if fw_headroom + dclm_headroom < total_redirect:
            raise ValueError(
                f"Phase {phase!r} raw web supply insufficient for redirect: need {total_redirect:,}, "
                + f"have {fw_headroom + dclm_headroom:,}"
            )
        take_fw = min(fw_add, fw_headroom)
        rem_after_fw = total_redirect - take_fw
        take_dclm = min(rem_after_fw, dclm_headroom)
        leftover = rem_after_fw - take_dclm
        feasible[fw_k] += take_fw + leftover
        feasible[dclm_k] += take_dclm

    deviations = {src: feasible[src] - requested[src] for src in requested if feasible[src] != requested[src]}
    return FeasibleQuotaPlan(
        phase=phase,
        total_targets=total_targets,
        requested_targets=requested,
        feasible_targets=feasible,
        supply_targets={src: supply_by_source.get(src, 0) for src in requested},
        deviations=deviations,
        class_fulfillment=class_fulfillment,
        long_raw_fulfillment=long_raw_fulfillment,
    )


def verify_packed_phase_composition(  # noqa: PLR0912
    plan: FeasibleQuotaPlan,
    actual_targets_by_source: Mapping[str, int],
    placements: Sequence[AtomicPlacement],
    *,
    min_class_fulfillment: float = 0.80,
    min_long_raw_fulfillment: float = 0.80,
    max_raw_abs_share_drift: float = 0.03,
    allowed_filler_sources: frozenset[str] | None = None,
) -> dict[str, object]:
    """Post-pack certification checking realized source totals, unplanned sources, and capability classes."""
    total_actual = sum(actual_targets_by_source.values())
    if total_actual != plan.total_targets:
        raise ValueError(
            f"Phase {plan.phase!r} packed {total_actual:,} targets != planned {plan.total_targets:,}"
        )

    # 1. Reject any unexpected / zero-budget emitted source (especially unplanned capability sources!).
    filler_ok: frozenset[str] = allowed_filler_sources if allowed_filler_sources is not None else frozenset()
    for src, cnt in actual_targets_by_source.items():
        if cnt < 0:
            raise ValueError(f"Phase {plan.phase!r} source {src!r} has negative target count {cnt}")
        if cnt == 0:
            continue
        planned_src = plan.feasible_targets.get(src, 0)
        if planned_src <= 0 and (src in V5_SOURCE_CAPABILITY_CLASS or src not in filler_ok):
            raise ValueError(
                f"Phase {plan.phase!r} emitted unexpected/zero-budget source {src!r} with {cnt:,} targets"
            )

    # 2. Reconcile per-source atomic placements against actual_targets_by_source and feasible budgets.
    placed_by_src: dict[str, int] = {}
    for pl in placements:
        if plan.feasible_targets.get(pl.source, 0) <= 0:
            raise ValueError(
                f"Phase {plan.phase!r} placed atomic record from zero-budget/unplanned source {pl.source!r}"
            )
        placed_by_src[pl.source] = placed_by_src.get(pl.source, 0) + pl.label_len
    for src, planned_cap in plan.feasible_targets.items():
        if src not in V5_SOURCE_CAPABILITY_CLASS:
            continue
        actual_cap = actual_targets_by_source.get(src, 0)
        if actual_cap > planned_cap:
            raise ValueError(
                f"Phase {plan.phase!r} capability source {src!r} exceeded budget: "
                + f"actual {actual_cap:,} > planned {planned_cap:,}"
            )
        if placed_by_src.get(src, 0) != actual_cap:
            raise ValueError(
                f"Phase {plan.phase!r} capability source {src!r} placement sum "
                + f"{placed_by_src.get(src, 0):,} != actual_targets_by_source {actual_cap:,}"
            )

    actual_class_fulfillment: dict[str, float] = {}
    for cls_name in ("chat", "reasoning", "tools", "fim_psm"):
        cls_req = sum(
            req
            for src, req in plan.requested_targets.items()
            if V5_SOURCE_CAPABILITY_CLASS.get(src) == cls_name
        )
        if cls_req <= 0:
            continue
        cls_got = sum(
            actual_targets_by_source.get(src, 0)
            for src in plan.requested_targets
            if V5_SOURCE_CAPABILITY_CLASS.get(src) == cls_name
        )
        frac = float(cls_got) / float(cls_req)
        actual_class_fulfillment[cls_name] = round(frac, 6)
        if frac < min_class_fulfillment:
            raise ValueError(
                f"Phase {plan.phase!r} post-pack capability class {cls_name!r} achieved only "
                + f"{frac:.1%} ({cls_got:,}/{cls_req:,} < {min_class_fulfillment:.0%})"
            )

    closed_loop_actual = sum(pl.label_len for pl in placements if pl.kind == "tool_loop")
    if closed_loop_actual <= 0:
        raise ValueError(f"Phase {plan.phase!r} post-pack has zero kind=='tool_loop' placements")

    long_raw_req = sum(
        req for src, req in plan.requested_targets.items() if src in V5_LONG_RAW_SOURCES
    )
    actual_long_raw_fulfillment = 1.0
    if long_raw_req > 0:
        long_raw_got = sum(
            actual_targets_by_source.get(src, 0)
            for src in plan.requested_targets
            if src in V5_LONG_RAW_SOURCES
        )
        actual_long_raw_fulfillment = round(float(long_raw_got) / float(long_raw_req), 6)
        if actual_long_raw_fulfillment < min_long_raw_fulfillment:
            raise ValueError(
                f"Phase {plan.phase!r} post-pack long-context raw achieved only "
                + f"{actual_long_raw_fulfillment:.1%} < {min_long_raw_fulfillment:.0%}"
            )

    max_drift = 0.0
    for src, target in plan.feasible_targets.items():
        if src in V5_SOURCE_CAPABILITY_CLASS:
            continue
        planned_share = float(target) / float(plan.total_targets)
        actual_share = float(actual_targets_by_source.get(src, 0)) / float(total_actual)
        drift = abs(actual_share - planned_share)
        max_drift = max(max_drift, drift)
        if drift > max_raw_abs_share_drift:
            raise ValueError(
                f"Phase {plan.phase!r} raw source {src!r} drifted by {drift:.4f} "
                + f"(planned {planned_share:.4f}, actual {actual_share:.4f} > tol {max_raw_abs_share_drift:.4f})"
            )

    return {
        "phase": plan.phase,
        "total_targets": total_actual,
        "actual_class_fulfillment": actual_class_fulfillment,
        "actual_long_raw_fulfillment": actual_long_raw_fulfillment,
        "closed_loop_targets": closed_loop_actual,
        "max_raw_abs_share_drift": round(max_drift, 6),
    }


def verify_global_parent_exposures(
    placements_by_phase: Mapping[str, Sequence[AtomicPlacement]],
    *,
    prior_parent_uses: Mapping[tuple[str, str], int] | None = None,
) -> dict[str, int]:
    """Certify that no atomic `(source, parent_id)` exceeds `max_cluster_uses(source)` globally across phases."""
    counts: dict[tuple[str, str], int] = {}
    max_seen_by_src: dict[str, int] = {}
    if prior_parent_uses is not None:
        for (src, pid), prior_c in prior_parent_uses.items():
            c = int(prior_c)
            counts[(src, pid)] = c
            max_seen_by_src[src] = max(max_seen_by_src.get(src, 0), c)
    for _phase, pls in placements_by_phase.items():
        for pl in pls:
            key = (pl.source, pl.parent_id)
            c = counts.get(key, 0) + 1
            counts[key] = c
            limit = max_cluster_uses(pl.source)
            if c > limit:
                raise ValueError(
                    f"Global parent exposure cap violated for ({pl.source!r}, {pl.parent_id!r}): "
                    + f"{c} exposures > max_cluster_uses={limit}"
                )
            if c > max_seen_by_src.get(pl.source, 0):
                max_seen_by_src[pl.source] = c
    return dict(sorted(max_seen_by_src.items()))


def verify_reader_order_prefix_composition(
    plan: FeasibleQuotaPlan,
    update_targets_by_source: Sequence[Mapping[str, int]],
    *,
    prefix_update_checkpoints: Sequence[int],
    max_raw_abs_share_drift: float = 0.05,
    max_cap_abs_share_drift: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Certify exact update-level reader-order prefix mixture shares for BOTH raw & capability sources (`P1-F`).

    Operates at strict single-update granularity (`u = 1..total_updates`), rejects invalid or
    unreachable checkpoints, bounds raw share drift (`max_raw_abs_share_drift`), AND bounds
    capability source share drift (`max_cap_abs_share_drift`) so pilot prefixes cannot silently
    omit or back-load capability sources (e.g. `local_loops` or `magpie`).
    """
    total_updates = len(update_targets_by_source)
    if total_updates <= 0:
        raise ValueError("update_targets_by_source must be non-empty")
    raw_cps = list(prefix_update_checkpoints)
    if not raw_cps:
        raise ValueError("prefix_update_checkpoints must be non-empty")
    for cp in raw_cps:
        if cp <= 0 or cp > total_updates:
            raise ValueError(
                f"Prefix checkpoint {cp} is outside reachable update range [1, {total_updates}]"
            )
    cp_set = set(raw_cps)
    cum_by_src: dict[str, int] = {}
    cum_total = 0
    report: dict[str, dict[str, float]] = {}
    for u_idx, u_tbs in enumerate(update_targets_by_source, start=1):
        for src, cnt in u_tbs.items():
            cum_by_src[src] = cum_by_src.get(src, 0) + cnt
            cum_total += cnt
        if u_idx in cp_set:
            drifts: dict[str, float] = {}
            for src, target in plan.feasible_targets.items():
                if target <= 0:
                    continue
                is_cap = src in V5_SOURCE_CAPABILITY_CLASS
                tol = max_cap_abs_share_drift if is_cap else max_raw_abs_share_drift
                planned_share = float(target) / float(plan.total_targets)
                actual_share = float(cum_by_src.get(src, 0)) / float(max(1, cum_total))
                drift = abs(actual_share - planned_share)
                drifts[src] = round(drift, 6)
                if drift > tol:
                    kind_lbl = "capability" if is_cap else "raw"
                    raise ValueError(
                        f"Phase {plan.phase!r} prefix @{u_idx} updates {kind_lbl} source {src!r} drifted by "
                        + f"{drift:.4f} (planned {planned_share:.4f}, actual {actual_share:.4f} > {tol:.4f})"
                    )
            report[f"u{u_idx}"] = drifts
    return report


def write_v5_update_composition(
    root_dir: Path,
    phase_name: V5PhaseName,
    update_targets_by_source: Sequence[Mapping[str, int]],
) -> str:
    """Persist exact per-update source counts as `{phase}/update_composition.json` for audit (`P1-F`)."""
    sources = sorted({src for row in update_targets_by_source for src, cnt in row.items() if cnt > 0})
    matrix = [[int(row.get(src, 0)) for src in sources] for row in update_targets_by_source]
    out_path = root_dir / phase_name / "update_composition.json"
    return atomic_write_json(
        out_path,
        {
            "schema": "v5_update_composition_v1",
            "phase": phase_name,
            "num_updates": len(update_targets_by_source),
            "sources": sources,
            "counts": matrix,
        },
        indent=0,
    )


def write_v5_raw_eval_split(
    path: Path,
    docs: Iterable[Sequence[int] | NDArray[np.uint16]],
    *,
    min_labels: int,
    byte_lengths: NDArray[np.uint16],
    eod_id: int = EOD_ID,
) -> PackedSplitStats:
    """Write a raw-only v5 eval split (`dev.bin`/`final.bin`) closing strictly at whole documents.

    Starts with a single unscored `[0]` seed and appends complete documents followed by `[0]`,
    never truncating a document mid-body.
    """
    if min_labels <= 0:
        raise ValueError("min_labels must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    seed_arr = np.asarray([eod_id], dtype="<u2")
    num_tokens = 1
    num_utf8_bytes = 0
    num_docs = 0
    labels_written = 0

    with path.open("wb") as fh:
        seed_raw = memoryview(seed_arr).cast("B")
        _ = fh.write(seed_raw)
        sha.update(seed_raw)
        for doc in docs:
            if len(doc) == 0:
                continue
            body = (
                np.ascontiguousarray(doc, dtype="<u2")
                if isinstance(doc, np.ndarray)
                else np.asarray(doc, dtype="<u2")
            )
            body_raw = memoryview(body).cast("B")
            _ = fh.write(body_raw)
            _ = fh.write(seed_raw)
            sha.update(body_raw)
            sha.update(seed_raw)
            doc_labels = len(body) + 1
            num_tokens += doc_labels
            labels_written += doc_labels
            num_utf8_bytes += int(np.sum(byte_lengths[body], dtype=np.int64))
            num_docs += 1
            if labels_written >= min_labels:
                break

    if labels_written < min_labels:
        raise RuntimeError(
            f"Raw eval split {path.name} underfilled: wrote {labels_written:,} < {min_labels:,} labels"
        )
    return PackedSplitStats(
        filename=path.name,
        num_tokens=num_tokens,
        num_utf8_bytes=num_utf8_bytes,
        num_docs=num_docs,
        sha256=sha.hexdigest(),
    )


def write_v5_capability_eval_panel(
    path: Path,
    records: Sequence[tuple[str, str, EncodedStructuredRecord]],
    *,
    min_per_kind: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Write a structured capability eval panel (`(source, parent_id, record)`) with explicit masks."""
    if not records:
        raise ValueError(f"Capability eval panel {path.name} cannot be empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    by_kind: dict[str, int] = {}
    by_source: dict[str, int] = {}
    lines: list[str] = []
    for source, parent_id, rec in records:
        by_kind[rec.kind] = by_kind.get(rec.kind, 0) + 1
        by_source[source] = by_source.get(source, 0) + 1
        asst_mask = [1 if a else 0 for a in rec.assistant_payload_mask]
        row: dict[str, object] = {
            "source": source,
            "parent_id": parent_id,
            "kind": rec.kind,
            "body_ids": list(rec.body_ids),
            "control_mask": [1 if c else 0 for c in rec.control_mask],
            "assistant_payload_mask": asst_mask,
        }
        if rec.kind == "fim_psm":
            row["middle_mask"] = asst_mask
        lines.append(json.dumps(row, sort_keys=True, separators=(",", ":")))
    if min_per_kind is not None:
        missing = {
            k: (by_kind.get(k, 0), req)
            for k, req in min_per_kind.items()
            if by_kind.get(k, 0) < req
        }
        if missing:
            raise ValueError(
                f"Capability eval panel {path.name} failed per-kind minimums: {missing}"
            )
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    _ = path.write_bytes(payload)
    return {
        "filename": path.name,
        "count": len(records),
        "by_kind": dict(sorted(by_kind.items())),
        "by_source": dict(sorted(by_source.items())),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def write_v5_root_manifest(
    output_dir: Path,
    manifest_fields: Mapping[str, object],
    *,
    write_complete_marker: bool = True,
) -> tuple[str, str]:
    """Write `manifest.json` (and optionally `COMPLETE.json`) bound by a canonical content root.

    For certified publication (`P0-13`), call with `write_complete_marker=False`, run a fresh
    `verify_corpus_manifest(..., verify_train=True, require_complete=False)` readback, and then
    call `write_v5_complete_marker(...)` LAST.
    """
    clean_fields = {k: v for k, v in manifest_fields.items() if k != "manifest_root_sha256"}
    root_sha = stable_pack_digest(clean_fields)
    full_manifest = {**clean_fields, "manifest_root_sha256": root_sha}
    _ = atomic_write_json(output_dir / "manifest.json", full_manifest)
    if write_complete_marker:
        _ = write_v5_complete_marker(output_dir, clean_fields, root_sha)
    return root_sha, str(output_dir / "manifest.json")


def write_v5_complete_marker(
    output_dir: Path,
    manifest_fields: Mapping[str, object],
    root_sha: str,
) -> str:
    """Publish `COMPLETE.json` LAST after fresh readback certification has succeeded."""
    return atomic_write_json(
        output_dir / "COMPLETE.json",
        {
            "complete": True,
            "manifest_root_sha256": root_sha,
            "recipe_sha256": manifest_fields["recipe_sha256"],
            "tokenizer_sha256": manifest_fields["tokenizer_sha256"],
            "formatter_version": FORMATTER_VERSION,
        },
    )


def plan_v5_long_eval_doc_quotas(preset: V5CorpusPreset) -> dict[str, int]:
    """Allocate `long_eval` document quotas strictly across long-capable raw sources."""
    shares = {"fineweb": 0.55, "dclm": 0.35, "code": 0.10}
    return {
        src: max(1, int(preset.long_eval_docs * frac) + 2)
        for src, frac in shares.items()
    }


def compute_v5_surplus_filler_caps(
    preset: V5CorpusPreset,
    phase: V5PhaseName,
    avail_by_source: Mapping[str, int],
    requested_by_source: Mapping[str, int],
    eligible_filler_by_source: Mapping[str, int],
) -> dict[str, int]:
    """Compute surplus-only filler caps scaling with phase size without eating requested quotas."""
    phase_reserve_per_src = max(65_536, preset.phase_targets(phase) // 16)
    out_caps: dict[str, int] = {}
    for src in ("fineweb", "dclm", "cosmopedia", "finemath"):
        avail = int(avail_by_source.get(src, 0))
        surplus = max(0, avail - int(requested_by_source.get(src, 0)))
        if surplus <= 0:
            out_caps[src] = 0
            continue
        elig = max(0, int(eligible_filler_by_source.get(src, 0)))
        out_caps[src] = min(phase_reserve_per_src, surplus, elig, max(0, avail // 8))
    return out_caps


def compute_v5_phase_atomic_capacity(
    preset: V5CorpusPreset,
    phase: V5PhaseName,
    requested_by_source: Mapping[str, int],
    pools: Mapping[str, Sequence[PackableRecord]],
    global_parent_uses: Mapping[tuple[str, str], int] | None = None,
) -> dict[str, int]:
    """Compute 2-pass joint schedulable atomic capacity with intra-class shortfall donor headroom."""
    total_updates = preset.phase_updates(phase)
    streams = preset.phase_streams(phase)
    updates_per_block = min(preset.phase_updates_per_block(phase), total_updates)
    seq_len = preset.phase_seq_len(phase)
    max_uses_map = {s: max_cluster_uses(s) for s in pools}
    base_budgets = {s: int(requested_by_source.get(s, 0)) for s in pools}
    base_cap = compute_schedulable_atomic_capacity(
        pools,
        total_updates=total_updates,
        streams=streams,
        updates_per_block=updates_per_block,
        seq_len=seq_len,
        max_uses_by_source=max_uses_map,
        global_parent_uses=global_parent_uses,
        budget_by_source=base_budgets,
        joint=True,
        seed=preset.seed,
    )
    cls_shortfall: dict[str, int] = {}
    for s, q in base_budgets.items():
        short = max(0, q - base_cap.get(s, 0))
        cls = V5_SOURCE_CAPABILITY_CLASS.get(s)
        if short > 0 and cls is not None:
            cls_shortfall[cls] = cls_shortfall.get(cls, 0) + short
    if not cls_shortfall:
        return base_cap
    donor_budgets = {
        s: base_budgets[s] + cls_shortfall.get(V5_SOURCE_CAPABILITY_CLASS[s], 0)
        if s in V5_SOURCE_CAPABILITY_CLASS and base_cap.get(s, 0) > 0
        else base_budgets[s]
        for s in pools
    }
    return compute_schedulable_atomic_capacity(
        pools,
        total_updates=total_updates,
        streams=streams,
        updates_per_block=updates_per_block,
        seq_len=seq_len,
        max_uses_by_source=max_uses_map,
        global_parent_uses=global_parent_uses,
        budget_by_source=donor_budgets,
        joint=True,
        seed=preset.seed,
    )


def cooldown_v2_recipe_sha256(
    preset: V5CorpusPreset,
    parent_manifest_root_sha256: str,
) -> str:
    """Return full 64-hex SHA-256 over the Cooldown V2 extension recipe and parent lineage."""
    if not parent_manifest_root_sha256:
        raise ValueError("parent_manifest_root_sha256 must be non-empty")
    payload = {
        "cooldown_v2_version": V5_COOLDOWN_V2_VERSION,
        "parent_manifest_root_sha256": parent_manifest_root_sha256,
        "preset_name": preset.preset_name,
        "vocab_size": preset.vocab_size,
        "ext_updates": preset.ext_updates,
        "ext_updates_per_block": preset.phase_updates_per_block("extension"),
        "ext_seq_len": preset.ext_seq_len,
        "update_tokens": preset.update_tokens,
        "seed": preset.seed,
        "file_order_seed": preset.seed + 1009,
        "formatter_version": FORMATTER_VERSION,
        "routing_version": V5_ROUTING_VERSION,
        "adapter_version": V5_ADAPTER_VERSION,
        "benchmark_registry_sha256": benchmark_registry_sha256(),
        "revisions": V5_SOURCE_REVISIONS,
        "code_languages": sorted(V5_CODE_LANGUAGES),
        "smoltalk2_splits": V5_SMOLTALK2_SPLITS,
        "max_cluster_uses_2": sorted(V5_MAX_CLUSTER_USES_2),
        "cooldown_v2_ppm": V5_COOLDOWN_V2_PPM,
    }
    return stable_pack_digest(payload)


def verify_cooldown_v2_tail_composition(  # noqa: PLR0912, PLR0914
    blocks_meta: Sequence[Mapping[str, object]],
    *,
    reasoning_sources: Sequence[str] = ("system_think", "multiturn_think", "openthoughts"),
    max_tail_rel_drift: float = 0.10,
    update_targets_by_source: Sequence[Mapping[str, int]] | None = None,
    final_tail_updates: int = 1_000,
    max_final_updates_rel_drift: float = 0.20,
) -> dict[str, object]:
    """Certify balanced capability exposure across blocks, final quarter, and final 1,000 reader updates.

    Verifies:
      (a) Positive exposure for every funded reasoning source in every full block.
      (b) Aggregate reasoning share in the final quarter (last 2 of 8 blocks / final 8,000 updates)
          within `+-max_tail_rel_drift` (default 10% relative) of the realized phase share.
      (c) When `update_targets_by_source` is provided, positive and bounded-drift exposure for
          `chat`, `reasoning`, and `tools` across the final `final_tail_updates` (default 1,000)
          reader updates.
    """
    if not blocks_meta:
        raise ValueError("blocks_meta must be non-empty")

    blk_totals: list[int] = []
    blk_maps: list[dict[str, int]] = []
    phase_by_src: dict[str, int] = dict.fromkeys(reasoning_sources, 0)
    phase_total = 0

    for blk in blocks_meta:
        tbs_raw = cast("Mapping[str, object]", blk["targets_by_source"])
        tbs = {str(k): int(str(v)) for k, v in tbs_raw.items()}
        blk_total = int(str(blk["scored_targets"])) if "scored_targets" in blk else sum(tbs.values())
        if blk_total <= 0:
            raise ValueError("Block scored_targets must be positive")
        blk_totals.append(blk_total)
        blk_maps.append(tbs)
        phase_total += blk_total
        for src in reasoning_sources:
            phase_by_src[src] += tbs.get(src, 0)

    funded_sources = [src for src in reasoning_sources if phase_by_src[src] > 0]
    if not funded_sources:
        raise ValueError(f"No funded reasoning sources found among {tuple(reasoning_sources)}")

    max_blk_targets = max(blk_totals)
    per_block_reasoning: list[dict[str, int]] = []
    for idx, (blk_total, tbs) in enumerate(zip(blk_totals, blk_maps, strict=True)):
        row = {src: tbs.get(src, 0) for src in funded_sources}
        per_block_reasoning.append(row)
        if blk_total == max_blk_targets:
            for src in funded_sources:
                if row[src] <= 0:
                    raise ValueError(
                        f"Full block {idx} has zero exposure for funded reasoning source {src!r}"
                    )

    tail_blocks = max(1, len(blocks_meta) // 4)
    tail_total = sum(blk_totals[-tail_blocks:])
    tail_reasoning = sum(
        tbs.get(src, 0) for tbs in blk_maps[-tail_blocks:] for src in funded_sources
    )
    phase_reasoning = sum(phase_by_src[src] for src in funded_sources)
    phase_share = float(phase_reasoning) / float(phase_total)
    tail_share = float(tail_reasoning) / float(tail_total)
    rel_drift = abs(tail_share - phase_share) / phase_share
    if rel_drift > max_tail_rel_drift:
        raise ValueError(
            f"Final-quarter reasoning share drifted by {rel_drift:.2%} relative "
            + f"(tail={tail_share:.6f}, phase={phase_share:.6f} > tol={max_tail_rel_drift:.0%})"
        )

    report: dict[str, object] = {
        "num_blocks": len(blocks_meta),
        "tail_blocks": tail_blocks,
        "funded_reasoning_sources": funded_sources,
        "phase_reasoning_share": round(phase_share, 8),
        "tail_reasoning_share": round(tail_share, 8),
        "tail_relative_drift": round(rel_drift, 6),
        "per_block_reasoning_targets": per_block_reasoning,
    }

    if update_targets_by_source is not None:
        tail_u = min(final_tail_updates, len(update_targets_by_source))
        tail_start = len(update_targets_by_source) - tail_u
        required_classes = ("chat", "reasoning", "tools")
        phase_cls_targets = dict.fromkeys(required_classes, 0)
        tail_cls_targets = dict.fromkeys(required_classes, 0)
        phase_u_total = 0
        tail_u_total = 0
        for u_idx, u_map in enumerate(update_targets_by_source):
            in_tail = u_idx >= tail_start
            for src, cnt in u_map.items():
                phase_u_total += cnt
                if in_tail:
                    tail_u_total += cnt
                cls_name = V5_SOURCE_CAPABILITY_CLASS.get(src)
                if cls_name in phase_cls_targets:
                    phase_cls_targets[cls_name] += cnt
                    if in_tail:
                        tail_cls_targets[cls_name] += cnt
        final_u_shares: dict[str, dict[str, object]] = {}
        for cls_name in required_classes:
            if tail_cls_targets[cls_name] <= 0:
                raise ValueError(
                    f"Final {tail_u} reader updates have zero exposure for capability class {cls_name!r}"
                )
            phase_cls_share = float(phase_cls_targets[cls_name]) / float(phase_u_total)
            tail_cls_share = float(tail_cls_targets[cls_name]) / float(tail_u_total)
            cls_rel_drift = abs(tail_cls_share - phase_cls_share) / phase_cls_share
            if cls_rel_drift > max_final_updates_rel_drift:
                raise ValueError(
                    f"Final {tail_u} reader updates {cls_name!r} share drifted by {cls_rel_drift:.2%} relative "
                    + f"(tail={tail_cls_share:.6f}, phase={phase_cls_share:.6f} > tol={max_final_updates_rel_drift:.0%})"
                )
            final_u_shares[cls_name] = {
                "phase_share": round(phase_cls_share, 8),
                "tail_share": round(tail_cls_share, 8),
                "tail_targets": tail_cls_targets[cls_name],
                "relative_drift": round(cls_rel_drift, 6),
            }
        report["final_updates_window"] = tail_u
        report["final_updates_capability_shares"] = final_u_shares

    return report


__all__ = [
    "V5_ADAPTER_VERSION",
    "V5_CLOSED_TOOL_LOOP_SOURCES",
    "V5_CODE_LANGUAGES",
    "V5_COOLDOWN_V2_PPM",
    "V5_COOLDOWN_V2_VERSION",
    "V5_EVAL_POLICY_VERSION",
    "V5_EXT_PPM",
    "V5_FIT_BYTES",
    "V5_LONG_EXT_PPM",
    "V5_LONG_RAW_SOURCES",
    "V5_MAIN_PPM",
    "V5_MAX_CLUSTER_USES_2",
    "V5_RAW_EVAL_PPM",
    "V5_REPLAY_POLICY_VERSION",
    "V5_ROUTING_VERSION",
    "V5_SEED",
    "V5_SMOLTALK2_SPLITS",
    "V5_SOURCE_CAPABILITY_CLASS",
    "V5_SOURCE_REVISIONS",
    "V5_VOCAB_SIZE",
    "FeasibleQuotaPlan",
    "V5CorpusPreset",
    "V5PhaseName",
    "build_v5_preset",
    "compute_v5_phase_atomic_capacity",
    "compute_v5_surplus_filler_caps",
    "cooldown_v2_recipe_sha256",
    "max_cluster_uses",
    "plan_feasible_phase_quotas",
    "plan_v5_long_eval_doc_quotas",
    "route_v5_group_split",
    "verify_cooldown_v2_tail_composition",
    "verify_global_parent_exposures",
    "verify_packed_phase_composition",
    "verify_reader_order_prefix_composition",
    "write_v5_capability_eval_panel",
    "write_v5_complete_marker",
    "write_v5_raw_eval_split",
    "write_v5_root_manifest",
]
