"""CPU-only Modal post-training data builder and independent readback certifier (`POST_TRAINING.md` §3, §7).

Mounts `aro-data` read-only at `/data` and `aro-runs` read-write at `/runs`, freezes dev and locked
evaluation panel exclusions before ingestion, loads the real v5 `firewall_bin/` index, routes every
conversation through the canonical v5 content-digest holdout router, streams pinned HF revisions
without remote code, enforces post-deduplication SFT domain/language/tool-loop quotas and 50/25/25
UltraFeedback/Orca/local preference shares, packs EOD-isolated SFT windows and atomic preference
pairs, writes `build_receipt.json` + `eval_exclusions.json`, commits staged shards, reloads, verifies
independently via `verify_build(require_complete=False)`, and publishes `COMPLETE.json` strictly LAST.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import random
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import modal

from aro.data.chat_format import (
    ChatConversation,
    ChatTurn,
    adapt_openthoughts_row,
    adapt_smoltalk2_row,
    adapt_synth_apigen_row,
    render_training_record,
)
from aro.data.posttrain_data import (
    PostTrainBuildRecipe,
    PostTrainRow,
    build_shards,
    load_bucket_metas,
    matches_exclusion_fingerprints,
    matches_pair_exclusion_fingerprints,
    normalize_fingerprint,
    plan_bucket_schedule,
    publish_complete_marker,
    resolve_steps_for_scored_target,
    scheduled_prefix_stats,
    verify_build,
    verify_exclusion_payload,
)
from aro.data.posttrain_sources import (
    POSTTRAIN_SOURCES,
    QuarantineCounter,
    SourceSpec,
    adapt_code,
    adapt_codefeedback,
    adapt_hotpotqa,
    adapt_math,
    adapt_pair,
    build_validated_preference_pair,
    is_concise_code_conversation,
    make_concise_python_conversation,
)
from aro.data.posttrain_tasks import (
    make_broad_code,
    make_code,
    make_compositional_chat,
    make_grounded,
    make_math,
    make_python_tool_task,
    make_tool_world,
    make_tool_world_reference_conversation,
    make_unique_broad_code_panel,
    make_unique_math_panel,
    make_unique_python_tool_panel,
    make_word_problem,
    task_prompt_fingerprint,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    sha256_file,
)
from aro.data.sota_corpus import BenchmarkFirewall, ExactDocDeduplicator
from aro.data.v5_recipe import route_v5_group_split
from aro.data.v5_stage_helpers import conv_firewall_text
from aro.train import modal_train as mt
from aro.train.posttrain_config import resolve_plan

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from tokenizers import Tokenizer

    from aro.data.posttrain_data import PostTrainManifest
    from aro.data.posttrain_sources import PreferencePair
    from aro.data.posttrain_tasks import ArithmeticDifficulty

    class _ParquetBatchProto(Protocol):
        def to_pylist(self) -> list[dict[str, object]]: ...

    class _ParquetFileProto(Protocol):
        def iter_batches(self, *, batch_size: int) -> Iterable[_ParquetBatchProto]: ...

type BuildTier = Literal["lite", "standard", "max"]
type SftProfileName = Literal["balanced", "arithmetic_polish"]
type DatasetLoader = Callable[[SourceSpec], Iterable[Mapping[str, object]]]

# Modal 4 physical CPU cores ($0.04716/core-h) + 16 GiB RAM ($0.007992/GiB-h).
CPU_USD_PER_HOUR = 0.316512
MIN_PRODUCTION_UTILIZATION = 0.90
DEFAULT_V5_FIREWALL_RELPATH = "scaling_v5/sota_v5_21b/b01/firewall_bin"
DEFAULT_HF_CACHE_RELPATH = "posttrain/hf_cache"
HF_CACHE_MAX_SHARDS: dict[str, int] = {
    # Giant multi-million-row repos: 8 shards (~625K OpenCodeInstruct / ~85K OpenThoughts3 rows) gives >10x Max headroom.
    "opencodeinstruct": 8,
    "openthoughts3": 8,
}
_HF_META_JSON_NAMES: frozenset[str] = frozenset(
    {"dataset_infos.json", "dataset_dict.json", "state.json", "config.json"}
)


def _tier_requirements(tier: BuildTier) -> dict[str, int]:
    spec = resolve_plan(tier)
    assert spec.sft_scored_tokens is not None  # noqa: S101
    return {
        "sft_scored_tokens": spec.sft_scored_tokens,
        "sft_positions": spec.sft_packed_positions,
        "pref_pairs": spec.pref_pairs,
        "required_bucket": spec.max_seq_len,
        "world_size": spec.world_size,
        "batch_positions": spec.sft_batch_positions,
    }


PRODUCTION_TIER_REQUIREMENTS: dict[BuildTier, dict[str, int]] = {
    tier: _tier_requirements(tier) for tier in ("lite", "standard", "max")
}
SFT_SHARE_TOLERANCE = 0.02
MAX_LOCAL_CODE_EXAMPLES = 2_500
OPENCODEINSTRUCT_CONCISE_SHARE = 0.40
MIN_CONCISE_PYTHON_SHARE = 0.25
DEFAULT_HF_SHUFFLE_BUFFER = 2_048
MIN_CLOSED_TOOL_LOOP_SHARE = 0.75
MIN_LOCAL_PREF_SHARE = 0.20
_CODE_LANGS: tuple[str, ...] = ("python", "javascript", "typescript", "java", "cpp", "go", "rust", "sql")
# Keep `_GROUNDED_VARIANTS` immutable for frozen eval exclusions and seed fixtures.
_GROUNDED_VARIANTS: tuple[Literal["normal", "swapped", "missing", "reordered"], ...] = (
    "normal",
    "swapped",
    "missing",
    "reordered",
)
# Dedicated 20-slot SFT training schedule: 17/20 (85%) answerable + 3/20 (15%) missing.
_GROUNDED_TRAIN_VARIANTS: tuple[Literal["normal", "swapped", "missing", "reordered"], ...] = (
    "normal",
    "swapped",
    "reordered",
    "normal",
    "swapped",
    "reordered",
    "missing",
    "normal",
    "swapped",
    "reordered",
    "normal",
    "swapped",
    "reordered",
    "missing",
    "normal",
    "swapped",
    "reordered",
    "normal",
    "swapped",
    "missing",
)


@dataclass(frozen=True, slots=True)
class SftBuildProfile:
    """Single source of truth for SFT domain targets, HF/local allocations, and release validation bounds."""

    name: SftProfileName
    domain_shares: dict[str, float]
    hf_source_shares: dict[str, tuple[tuple[str, float], ...]]
    local_shares: dict[str, float]
    local_python_tool_share: float
    magicoder_python_share: float
    magicoder_non_python_share: float
    local_scored_min: float
    local_scored_max: float
    max_local_record_share: float

    def digest(self) -> str:
        """Return a stable SHA-256 over this profile's complete recipe parameters."""
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


SFT_BUILD_PROFILES: dict[SftProfileName, SftBuildProfile] = {
    "balanced": SftBuildProfile(
        name="balanced",
        domain_shares={
            "chat": 0.35,
            "code": 0.30,
            "reasoning": 0.10,
            "math": 0.14,
            "tools": 0.06,
            "grounded": 0.05,
        },
        hf_source_shares={
            "chat": (
                ("smoltalk2_everyday", 0.005),
                ("smoltalk2_rewrite", 0.018),
                ("smoltalk2_summarize", 0.018),
                ("smoltalk2_systemchats_nothink", 0.032),
                ("smoltalk_constraints", 0.064),
                ("smoltalk2_persona_if", 0.085),
                ("smoltalk2_magpie", 0.120),
            ),
            "code": (
                ("magicoder_oss", 0.095),
                ("codefeedback", 0.038),
                ("opencodeinstruct", 0.163),
            ),
            "reasoning": (
                ("openthoughts3", 0.015),
                ("smoltalk2_multiturn_think", 0.025),
                ("smoltalk2_system_think", 0.060),
            ),
            "math": (("openmathinstruct2", 0.095),),
            "tools": (
                ("smoltalk2_smolagents", 0.0006),
                ("smoltalk2_hermes", 0.0094),
                ("synth_apigen", 0.0120),
            ),
            "grounded": (
                ("smoltalk2_table_gpt", 0.013),
                ("hotpotqa", 0.015),
            ),
        },
        local_shares={
            "chat": 0.008,
            "code": 0.004,
            "math": 0.045,
            "tools": 0.038,
            "grounded": 0.022,
        },
        local_python_tool_share=0.015,
        magicoder_python_share=0.015,
        magicoder_non_python_share=0.080,
        local_scored_min=0.0,
        local_scored_max=0.14,
        max_local_record_share=0.25,
    ),
    "arithmetic_polish": SftBuildProfile(
        name="arithmetic_polish",
        domain_shares={
            "chat": 0.19,
            "code": 0.15,
            "reasoning": 0.05,
            "math": 0.26,
            "tools": 0.20,
            "grounded": 0.15,
        },
        hf_source_shares={
            "chat": (
                ("smoltalk2_everyday", 0.004),
                ("smoltalk2_rewrite", 0.010),
                ("smoltalk2_summarize", 0.010),
                ("smoltalk2_systemchats_nothink", 0.018),
                ("smoltalk_constraints", 0.034),
                ("smoltalk2_persona_if", 0.044),
                ("smoltalk2_magpie", 0.060),
            ),
            "code": (
                ("magicoder_oss", 0.045),
                ("codefeedback", 0.020),
                ("opencodeinstruct", 0.075),
            ),
            "reasoning": (
                ("openthoughts3", 0.007),
                ("smoltalk2_multiturn_think", 0.013),
                ("smoltalk2_system_think", 0.030),
            ),
            "math": (("openmathinstruct2", 0.040),),
            "tools": (
                ("smoltalk2_smolagents", 0.0006),
                ("smoltalk2_hermes", 0.0084),
                ("synth_apigen", 0.0110),
            ),
            "grounded": (
                ("smoltalk2_table_gpt", 0.009),
                ("hotpotqa", 0.011),
            ),
        },
        local_shares={
            "chat": 0.010,
            "code": 0.010,
            "math": 0.220,
            "tools": 0.180,
            "grounded": 0.130,
        },
        local_python_tool_share=0.020,
        magicoder_python_share=0.008,
        magicoder_non_python_share=0.037,
        local_scored_min=0.53,
        local_scored_max=0.57,
        max_local_record_share=0.90,
    ),
}

# Module-level canonical aliases pointing directly to the default `balanced` profile.
_DEFAULT_PROFILE = SFT_BUILD_PROFILES["balanced"]
TARGET_SFT_DOMAIN_SHARES: dict[str, float] = _DEFAULT_PROFILE.domain_shares
REQUIRED_PRODUCTION_DOMAINS: tuple[str, ...] = tuple(TARGET_SFT_DOMAIN_SHARES.keys())
MAX_LOCAL_SCORED_SHARE = _DEFAULT_PROFILE.local_scored_max
MAX_LOCAL_RECORD_SHARE = _DEFAULT_PROFILE.max_local_record_share
SFT_V2_HF_SOURCE_SHARES: dict[str, tuple[tuple[str, float], ...]] = _DEFAULT_PROFILE.hf_source_shares
SFT_V2_MAGICODER_PYTHON_SHARE = _DEFAULT_PROFILE.magicoder_python_share
SFT_V2_MAGICODER_NON_PYTHON_SHARE = _DEFAULT_PROFILE.magicoder_non_python_share
SFT_V2_LOCAL_SHARES: dict[str, float] = _DEFAULT_PROFILE.local_shares
SFT_V2_LOCAL_PYTHON_TOOL_SHARE = _DEFAULT_PROFILE.local_python_tool_share


def resolve_sft_profile(name: str) -> SftBuildProfile:
    """Resolve a named SFT build profile (`balanced` or `arithmetic_polish`)."""
    if name == "balanced":
        return SFT_BUILD_PROFILES["balanced"]
    if name == "arithmetic_polish":
        return SFT_BUILD_PROFILES["arithmetic_polish"]
    raise ValueError(f"Unknown sft_profile {name!r}; expected one of {sorted(SFT_BUILD_PROFILES)}")


_DIRECT_CHAT_SMOLTALK_SOURCES: frozenset[str] = frozenset(
    {
        "smoltalk2_magpie",
        "smoltalk2_everyday",
        "smoltalk2_persona_if",
        "smoltalk_constraints",
        "smoltalk2_systemchats_nothink",
        "smoltalk2_rewrite",
        "smoltalk2_summarize",
        "smoltalk2_table_gpt",
    }
)
_THINK_SMOLTALK_SOURCES: frozenset[str] = frozenset(
    {"smoltalk2_system_think", "smoltalk2_multiturn_think"}
)

# Match exact eval seed namespaces from posttrain_worker.py so frozen exclusions cover original + expanded panels.
_DEV_EVAL_SEED_OFFSET = 5_000_000
_LOCKED_EVAL_SEED_OFFSET = 9_000_000
EXPANDED_BROAD_CODE_SEED_OFFSET = 500_000
EXPANDED_COMP_CHAT_SEED_OFFSET = 600_000
EXPANDED_PYTHON_TOOL_SEED_OFFSET = 700_000

app = modal.App("aro-posttrain-build")
_cpu_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install("numpy", "tokenizers>=0.23.3,<1.0", "datasets", "pyarrow", "torch==2.16.0")
    .env({"HF_HUB_DOWNLOAD_TIMEOUT": "120", "HF_HUB_ETAG_TIMEOUT": "60"})
    .add_local_python_source("aro")
)
_hf_secret = modal.Secret.from_name("huggingface-secret")
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


def select_hf_source_files(
    spec: SourceSpec,
    repo_files: Sequence[str],
    *,
    max_shards: int | None = None,
) -> tuple[Literal["parquet", "json"], list[str]]:
    """Select deterministic Parquet or JSON/JSONL data files in `repo_files` matching `spec`."""
    data_files: list[str] = []
    for path in sorted(repo_files):
        low = path.lower()
        name = Path(path).name.lower()
        if low.endswith(".parquet") or (low.endswith((".jsonl", ".json")) and name not in _HF_META_JSON_NAMES):
            data_files.append(path)

    if spec.hf_config:
        cfg_matches = [p for p in data_files if spec.hf_config in Path(p).parts[:-1]]
        if cfg_matches:
            data_files = cfg_matches

    split_prefix = f"{spec.hf_split}-"
    split_dot = f"{spec.hf_split}."
    split_matches = [
        p
        for p in data_files
        if Path(p).name.startswith(split_prefix)
        or Path(p).name.startswith(split_dot)
        or Path(p).stem == spec.hf_split
    ]
    if split_matches:
        data_files = split_matches

    pq_files = [p for p in data_files if p.lower().endswith(".parquet")]
    if pq_files:
        fmt: Literal["parquet", "json"] = "parquet"
        chosen = pq_files
    else:
        json_files = [p for p in data_files if p.lower().endswith((".jsonl", ".json"))]
        if not json_files:
            raise ValueError(
                f"No parquet/json files matched source {spec.name!r} "
                + f"(repo={spec.hf_repo!r}, config={spec.hf_config!r}, split={spec.hf_split!r})"
            )
        fmt = "json"
        chosen = json_files
    if max_shards is not None and max_shards > 0:
        chosen = chosen[:max_shards]
    return fmt, chosen


def _load_hf_stream(spec: SourceSpec) -> Iterable[Mapping[str, object]]:  # pragma: no cover - live HF network
    datasets_mod = importlib.import_module("datasets")
    load_fn = cast("Callable[..., Iterable[Mapping[str, object]]]", datasets_mod.load_dataset)
    return load_fn(
        spec.hf_repo,
        spec.hf_config,
        split=spec.hf_split,
        revision=spec.hf_revision,
        streaming=True,
    )


def _iter_local_cached_rows(fmt: str, local_files: Sequence[Path]) -> Iterator[Mapping[str, object]]:
    """Stream dicts directly from local Parquet or JSON/JSONL mirror files with zero network or `datasets` overhead."""
    if fmt == "parquet":
        pq_mod = importlib.import_module("pyarrow.parquet")
        pf_cls = cast("Callable[[Path], _ParquetFileProto]", pq_mod.ParquetFile)
        for path in local_files:
            pf = pf_cls(path)
            for batch in pf.iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        return

    for path in local_files:
        with path.open("r", encoding="utf-8") as fh:
            first_ch = ""
            while True:
                ch = fh.read(1)
                if not ch or not ch.isspace():
                    first_ch = ch
                    break
            _ = fh.seek(0)
            if first_ch == "[":
                yield from cast("list[dict[str, object]]", json.load(fh))
            else:
                for line in fh:
                    if line.strip():
                        yield cast("dict[str, object]", json.loads(line))


def _make_cached_hf_loader(hf_cache_dir: Path | None) -> DatasetLoader:
    """Return a `DatasetLoader` reading completed local volume mirrors offline-first, else live HF."""
    if hf_cache_dir is None:
        return _load_hf_stream

    def _loader(spec: SourceSpec) -> Iterable[Mapping[str, object]]:
        src_dir = hf_cache_dir / spec.name / spec.hf_revision
        marker = src_dir / "COMPLETE.json"
        if marker.is_file():
            meta = cast("dict[str, object]", json.loads(marker.read_text(encoding="utf-8")))
            fmt = str(meta["format"])
            rel_files = [str(f) for f in cast("list[object]", meta["files"])]
            local_files = [src_dir / f for f in rel_files]
            if local_files and all(p.is_file() for p in local_files):
                return _iter_local_cached_rows(fmt, local_files)
        return _load_hf_stream(spec)

    return _loader


def _first_exchange_conv(conv: ChatConversation) -> ChatConversation | None:
    """Extract the first user+assistant exchange ONLY when the first assistant turn is a completed text answer."""
    if conv.call_only:
        return None
    turns = conv.turns
    out: list[ChatTurn] = []
    seen_user = False
    for t in turns:
        if t.role == "system" and not seen_user:
            out.append(t)
        elif t.role == "user" and not seen_user:
            out.append(t)
            seen_user = True
        elif t.role == "assistant" and seen_user:
            # Tool-calling assistant turns have pending calls and cannot terminate a closed conversation!
            if t.tool_calls or not t.content.strip():
                return None
            out.append(t)
            break
    if not seen_user or not out or out[-1].role != "assistant":
        return None
    return ChatConversation(turns=tuple(out))


def passes_v5_firewall_and_holdout(
    conv: ChatConversation,
    firewall: BenchmarkFirewall | None,
) -> bool:
    """Apply canonical v5 content-digest holdout routing & `BenchmarkFirewall` to full + completed first-exchange renders."""
    candidates: list[ChatConversation] = [conv]
    first_ex = _first_exchange_conv(conv)
    if first_ex is not None and len(first_ex.turns) < len(conv.turns):
        candidates.append(first_ex)
    for cand in candidates:
        fw_text = conv_firewall_text(cand)
        digest = ExactDocDeduplicator.content_digest(fw_text, preserve_code_format=False)
        if route_v5_group_split(digest, is_capability=True) != "train":
            return False
        if firewall is not None and firewall.match_task(fw_text) is not None:
            return False
    return True


def build_frozen_eval_exclusions(  # noqa: PLR0914
    tok: Tokenizer,
    *,
    seed: int = 42,
    cases_per_domain: int = 128,
    grounded_budgets: Sequence[int] = (256, 4096, 7168),
) -> frozenset[str]:
    """Freeze complete dev & locked evaluation panels (4-to-8 call tool worlds + all grounding budgets/variants)."""
    fps: set[str] = set()
    has_long = any(b >= 4096 for b in grounded_budgets)
    panels: tuple[tuple[Literal["dev", "locked"], int], ...] = (
        ("dev", _DEV_EVAL_SEED_OFFSET),
        ("locked", _LOCKED_EVAL_SEED_OFFSET),
    )
    for split, ns_base in panels:
        math_tasks = make_unique_math_panel(ns_base, seed, cases_per_domain, split=split)
        broad_code_tasks = make_unique_broad_code_panel(
            ns_base + EXPANDED_BROAD_CODE_SEED_OFFSET, seed, cases_per_domain, split=split
        )
        python_tool_tasks = make_unique_python_tool_panel(
            ns_base + EXPANDED_PYTHON_TOOL_SEED_OFFSET, seed, cases_per_domain, split=split
        )
        for i in range(cases_per_domain):
            m = math_tasks[i]
            c = make_code(ns_base + 100_000 + seed * 10_000 + i, language="python", split=split)
            p_c = make_code(ns_base + 400_000 + seed * 10_000 + i, language="python", split=split)
            bc = broad_code_tasks[i]
            cc = make_compositional_chat(ns_base + EXPANDED_COMP_CHAT_SEED_OFFSET + seed * 10_000 + i, split=split)
            pt = python_tool_tasks[i]
            tasks_to_hash = [m, c, p_c, bc, cc, pt]

            # Freeze 4-to-8 call tool worlds matching eval's short and long `required_calls` schedules.
            tool_cfgs: set[tuple[int, int]] = {(4, 0)}
            if has_long:
                tool_cfgs.add(((4, 0), (4, 0), (6, 3072), (8, 5632))[i % 4])
                tool_cfgs.add(((4, 0), (5, 0), (6, 3072), (7, 4096), (8, 5632))[i % 5])
            for t_turns, t_ctx in sorted(tool_cfgs):
                w = make_tool_world(
                    ns_base + 300_000 + seed * 10_000 + i,
                    turns=t_turns,
                    split=split,
                    tok=tok if t_ctx > 0 else None,
                    context_budget=t_ctx,
                )
                tasks_to_hash.append(w.to_task())

            for tsk in tasks_to_hash:
                fps.add(task_prompt_fingerprint(tsk))
                user_turns = [x.content for x in tsk.prompt_turns if x.role == "user"]
                if user_turns:
                    fps.add(normalize_fingerprint("\n".join(user_turns)))
                    if len(user_turns) > 1:
                        fps.add(normalize_fingerprint(user_turns[0]))
            req_tag = f"SUMMARY-{ns_base + seed + i}"
            chat_prompt_str = (
                f"Write a short status note starting with `{req_tag}` on line 1, "
                "followed by exactly 2 bullet lines starting with `- `, and do not use the word `deprecated`."
            )
            fps.add(normalize_fingerprint(chat_prompt_str))

        # Freeze ALL locked grounding worlds (128 worlds = 256 twin prompts) and dev grounding worlds independently.
        n_g_worlds = cases_per_domain if split == "locked" else (cases_per_domain + 1) // 2
        for pair_idx in range(n_g_worlds):
            g_seed = ns_base + 200_000 + seed * 10_000 + pair_idx
            for b in grounded_budgets:
                for gv in _GROUNDED_VARIANTS:
                    g_tsk = make_grounded(g_seed, tok, b, variant=gv, split=split)
                    fps.add(task_prompt_fingerprint(g_tsk))
                    user_txt = "\n".join(x.content for x in g_tsk.prompt_turns if x.role == "user")
                    if user_txt:
                        fps.add(normalize_fingerprint(user_txt))
    return frozenset(fps)


def _wrong_math_answer(expected_answer: str, idx: int) -> str:
    delta = 1 if idx % 2 == 0 else -1
    if "/" in expected_answer:
        num_s, den_s = expected_answer.split("/", 1)
        num_i, den_i = int(num_s), int(den_s)
        cand = num_i + delta
        if cand == 0 or math.gcd(abs(cand), den_i) != 1:
            cand = num_i + (2 * delta if math.gcd(abs(num_i + 2 * delta), den_i) == 1 else 1)
        if cand == num_i:
            cand = num_i + 1
        return f"{cand}/{den_i}"
    return str(int(expected_answer) + delta)


def _make_local_tools_pref_candidate(
    sub_idx: int,
    seed: int,
    tok: Tokenizer,
    pref_slot_len: int,
) -> PreferencePair | None:
    w = make_tool_world(seed + 250_000 + sub_idx, turns=4, split="train")
    ref_conv = make_tool_world_reference_conversation(w)
    prompt_turns = ref_conv.turns[:-1]
    chosen = ref_conv.turns[-1]
    if sub_idx % 2 == 0:
        delta = max(1, w.backup_handling_fee) * (1 if (sub_idx // 2) % 2 == 0 else -1)
        wrong_total = max(1, w.expected_final_total + delta)
        wrong_within = wrong_total <= w.budget_limit
    else:
        wrong_total = w.expected_final_total
        wrong_within = not w.within_budget
    wrong_cmp = "<=" if wrong_within else ">"
    wrong_tail = (
        f"Total = {wrong_total}. Compare {wrong_total} {wrong_cmp} {w.budget_limit} -> "
        f"within_budget = {'true' if wrong_within else 'false'}."
    )
    wrong_json = json.dumps(
        {
            "total_cost": wrong_total,
            "within_budget": wrong_within,
            "warehouse": w.backup_warehouse,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    if chosen.think is not None:
        head, sep, _ = chosen.think.rpartition("Total = ")
        wrong_think: str | None = f"{head}{wrong_tail}" if sep else chosen.think
    else:
        wrong_think = None
    return build_validated_preference_pair(
        prompt_turns,
        chosen,
        ChatTurn(role="assistant", content=wrong_json, think=wrong_think),
        source="local_verified_tools",
        score_gap=4.0,
        tok=tok,
        max_slot_len=pref_slot_len,
    )


def _make_local_pref_candidate(  # noqa: PLR0914
    domain: Literal["code", "math", "tools", "grounded"],
    sub_idx: int,
    *,
    seed: int,
    tok: Tokenizer,
    pref_slot_len: int,
) -> PreferencePair | None:
    if domain == "code":
        p_lang = _CODE_LANGS[sub_idx % len(_CODE_LANGS)]
        p_task = make_code(seed + 50_000 + sub_idx, language=p_lang, split="train")
        c_gold = str(p_task.private_key["golden_solution"])
        c_wrong = str(p_task.private_key["wrong_mutation"])
        c_lang = str(p_task.private_key["language"])
        return build_validated_preference_pair(
            p_task.prompt_turns,
            ChatTurn(role="assistant", content=f"```{c_lang}\n{c_gold}```"),
            ChatTurn(role="assistant", content=f"```{c_lang}\n{c_wrong}```"),
            source="local_verified_code",
            score_gap=4.0,
            tok=tok,
            max_slot_len=pref_slot_len,
        )
    if domain == "math":
        req_think = sub_idx % 2 == 1
        m_task = make_math(
            seed + 150_000 + sub_idx,
            level=(sub_idx % 3) + 1,
            request_think=req_think,
            split="train",
        )
        if m_task.reference_conversation is None:
            return None
        chosen = m_task.reference_conversation.turns[-1]
        exp_ans = str(m_task.private_key["expected_answer"])
        wrong_ans = _wrong_math_answer(exp_ans, sub_idx)
        wrong_content = chosen.content.replace(f"\\boxed{{{exp_ans}}}", f"\\boxed{{{wrong_ans}}}")
        if chosen.think is not None:
            head, sep, tail = chosen.think.rpartition(exp_ans)
            wrong_think: str | None = f"{head}{wrong_ans}{tail}" if sep else chosen.think
        else:
            wrong_think = None
        return build_validated_preference_pair(
            m_task.prompt_turns,
            chosen,
            ChatTurn(role="assistant", content=wrong_content, think=wrong_think),
            source="local_verified_math",
            score_gap=4.0,
            tok=tok,
            max_slot_len=pref_slot_len,
        )
    if domain == "tools":
        return _make_local_tools_pref_candidate(sub_idx, seed, tok, pref_slot_len)
    g_var = _GROUNDED_VARIANTS[sub_idx % 4]
    g_task = make_grounded(seed + 350_000 + sub_idx, tok, 420, variant=g_var, split="train")
    if g_task.reference_conversation is None:
        return None
    chosen = g_task.reference_conversation.turns[-1]
    if g_var == "missing":
        wrong_json = json.dumps(
            {"answer": 420 + (sub_idx % 97), "evidence_ids": ["DOC-10", "DOC-11"]},
            separators=(",", ":"),
        )
        wrong_think_g: str | None = None
    else:
        exp_val = int(str(g_task.private_key["answer"]))
        wrong_val = exp_val + 17 + (sub_idx % 29)
        ev_ids = [str(x) for x in cast("list[object]", g_task.private_key["evidence_ids"])]
        wrong_json = json.dumps(
            {"answer": wrong_val, "evidence_ids": ev_ids},
            separators=(",", ":"),
        )
        wrong_think_g = (
            chosen.think.replace(f"= {exp_val}.", f"= {wrong_val}.")
            if chosen.think is not None
            else None
        )
    return build_validated_preference_pair(
        g_task.prompt_turns,
        chosen,
        ChatTurn(role="assistant", content=wrong_json, think=wrong_think_g),
        source="local_verified_grounded",
        score_gap=4.0,
        tok=tok,
        max_slot_len=pref_slot_len,
    )


def build_local_preference_pairs(  # noqa: PLR0913
    tok: Tokenizer,
    *,
    target_pairs: int,
    seed: int = 42,
    pref_slot_len: int = 2048,
    firewall: BenchmarkFirewall | None = None,
    excluded_fingerprints: frozenset[str] | None = None,
    seen_sft_prompt_fps: set[str] | None = None,
    seen_pair_fps: set[str] | None = None,
) -> list[PreferencePair]:
    """Generate `target_pairs` accepted, deduplicated, firewalled, packable local pairs across 4 domains."""
    if target_pairs <= 0:
        return []
    excl: frozenset[str] = frozenset() if excluded_fingerprints is None else excluded_fingerprints
    sft_fps: set[str] = set() if seen_sft_prompt_fps is None else seen_sft_prompt_fps
    pair_fps: set[str] = set() if seen_pair_fps is None else seen_pair_fps
    domains: tuple[Literal["code", "math", "tools", "grounded"], ...] = (
        "code",
        "math",
        "tools",
        "grounded",
    )
    sub_counts: dict[str, int] = dict.fromkeys(domains, 0)
    pairs: list[PreferencePair] = []
    max_attempts = max(target_pairs * 16, 1024)
    for attempt in range(max_attempts):
        if len(pairs) >= target_pairs:
            break
        dom = domains[attempt % len(domains)]
        sub_idx = sub_counts[dom]
        sub_counts[dom] = sub_idx + 1
        pair = _make_local_pref_candidate(
            dom, sub_idx, seed=seed, tok=tok, pref_slot_len=pref_slot_len
        )
        if pair is None:
            continue
        p_fp = normalize_fingerprint("\n".join(t.content for t in pair.prompt_turns if t.role == "user"))
        if excl and matches_pair_exclusion_fingerprints(pair, p_fp, excl):
            continue
        if p_fp in sft_fps or p_fp in pair_fps:
            continue
        if firewall is not None and not (
            passes_v5_firewall_and_holdout(pair.chosen_conversation, firewall)
            and passes_v5_firewall_and_holdout(pair.rejected_conversation, firewall)
        ):
            continue
        pair_fps.add(p_fp)
        pairs.append(pair)
    return pairs


def interleave_preference_pairs(pairs: Sequence[PreferencePair]) -> list[PreferencePair]:
    """Deterministically interleave UltraFeedback, Orca, and local preference pairs proportionally."""
    if len(pairs) <= 1:
        return list(pairs)
    groups: dict[str, list[PreferencePair]] = {}
    for p in pairs:
        key = "local" if p.source.startswith("local_verified_") else p.source
        groups.setdefault(key, []).append(p)
    preferred_order = ("ultrafeedback", "orca_dpo", "local")
    keys = [k for k in preferred_order if k in groups] + [
        k for k in sorted(groups) if k not in preferred_order
    ]
    total = len(pairs)
    weights = [len(groups[k]) / float(total) for k in keys]
    scores = [0.0 for _ in keys]
    cursors = [0 for _ in keys]
    out: list[PreferencePair] = []
    for _ in range(total):
        for i, w in enumerate(weights):
            scores[i] += w
        eligible = [i for i, k in enumerate(keys) if cursors[i] < len(groups[k])]
        best = max(eligible, key=lambda i: scores[i])
        scores[best] -= 1.0
        out.append(groups[keys[best]][cursors[best]])
        cursors[best] += 1
    return out


def build_local_seed_rows(
    tok: Tokenizer,
    *,
    tier: BuildTier,
    seed: int = 42,
    count_per_domain: int | None = None,
    include_long_buckets: bool = False,
) -> list[PostTrainRow]:
    """Build deterministic locally-verified math, multi-lang code, grounded (short/4K/8K), and tool SFT rows."""
    default_n = {"lite": 16, "standard": 32, "max": 48}[tier]
    n = default_n if count_per_domain is None else count_per_domain
    rows: list[PostTrainRow] = []
    use_long = tier == "max" or include_long_buckets

    for i in range(n):
        req_think = i % 2 == 1
        m_task = make_math(seed + i, level=(i % 3) + 1, request_think=req_think, split="train")
        if m_task.reference_conversation is not None:
            rows.append(
                PostTrainRow(
                    m_task.task_id,
                    m_task.group_id,
                    "reasoning" if req_think else "math",
                    "local_math",
                    m_task.reference_conversation,
                )
            )
        lang = _CODE_LANGS[i % len(_CODE_LANGS)]
        c_task = make_code(seed + i, language=lang, split="train")
        if c_task.reference_conversation is not None:
            rows.append(
                PostTrainRow(
                    c_task.task_id,
                    c_task.group_id,
                    "code",
                    "local_code",
                    c_task.reference_conversation,
                    code_lang=lang,
                )
            )
        variant = _GROUNDED_VARIANTS[i % 4]
        budget = (420, 4096, 7600)[i % 3] if use_long else 420
        g_task = make_grounded(seed + i, tok, budget, variant=variant, split="train")
        if g_task.reference_conversation is not None:
            rows.append(
                PostTrainRow(
                    g_task.task_id, g_task.group_id, "grounded", "local_grounded", g_task.reference_conversation
                )
            )
        t_turns = (4, 6, 8)[i % 3] if use_long else 4
        t_ctx = 3600 if (use_long and i % 3 == 2) else 0
        t_world = make_tool_world(seed + i, turns=t_turns, split="train", tok=tok, context_budget=t_ctx)
        t_conv = make_tool_world_reference_conversation(t_world)
        rows.append(
            PostTrainRow(
                t_world.world_id,
                t_world.world_id,
                "tools",
                "local_tools",
                t_conv,
            )
        )
    return rows


def _iter_shuffled_stream(
    stream: Iterable[Mapping[str, object]],
    *,
    seed: int,
    tag: str,
    buffer_size: int = DEFAULT_HF_SHUFFLE_BUFFER,
) -> Iterator[Mapping[str, object]]:
    """Deterministically shuffle an HF stream via a bounded sliding buffer."""
    if buffer_size <= 1:
        yield from stream
        return
    digest = hashlib.blake2b(f"hf_shuffle:{seed}:{tag}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "little"))  # noqa: S311
    buf: list[Mapping[str, object]] = []
    for item in stream:
        if len(buf) < buffer_size:
            buf.append(item)
        else:
            pick = rng.randrange(buffer_size)
            yield buf[pick]
            buf[pick] = item
    rng.shuffle(buf)
    yield from buf


def _build_local_allocated_rows(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    domain: Literal["chat", "math", "code", "tools", "grounded"],
    target_scored_tokens: int,
    seed: int,
    max_bucket: int,
    use_long: bool,
    firewall: BenchmarkFirewall | None,
    excluded_fingerprints: frozenset[str],
    seen_sft_fps: set[str],
    max_examples: int | None = None,
    compact: bool = False,
    profile: SftBuildProfile = _DEFAULT_PROFILE,
) -> tuple[list[PostTrainRow], int]:
    """Generate explicitly allocated local SFT rows for `domain` (bounded by scored budget and example cap)."""
    if target_scored_tokens <= 0:
        return [], 0
    rows: list[PostTrainRow] = []
    scored_acc = 0
    py_tool_scored_acc = 0
    tools_local_share = profile.local_shares["tools"]
    py_tool_target = (
        round(target_scored_tokens * (profile.local_python_tool_share / tools_local_share))
        if (domain == "tools" and tools_local_share > 0.0)
        else 0
    )
    wh_tool_target = max(0, target_scored_tokens - py_tool_target) if domain == "tools" else 0
    wh_tool_scored_acc = 0
    wp_math_target = round(target_scored_tokens * 0.40) if domain == "math" else 0
    arith_math_target = max(0, target_scored_tokens - wp_math_target) if domain == "math" else 0
    wp_math_scored_acc = 0
    arith_math_scored_acc = 0
    wp_math_idx = 0
    arith_math_idx = 0
    seen_math_canons: set[str] = set()
    example_cap = max_examples if max_examples is not None else max(target_scored_tokens // 4, 256)
    max_attempts = max(example_cap * 4, target_scored_tokens // 4, 256)
    seed_base = {
        "chat": 1_000_000,
        "math": 1_200_000,
        "code": 1_300_000,
        "tools": 1_400_000,
        "grounded": 1_500_000,
    }[domain]
    for idx in range(max_attempts):
        if scored_acc >= target_scored_tokens or len(rows) >= example_cap:
            break
        code_lang = ""
        math_canon: str | None = None
        if domain == "chat":
            tsk = make_compositional_chat(seed + seed_base + idx, split="train")
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_chat"
        elif domain == "math":
            want_wp = wp_math_scored_acc < wp_math_target and (
                arith_math_scored_acc >= arith_math_target
                or (wp_math_scored_acc * 3 <= arith_math_scored_acc * 2)
            )
            if want_wp:
                wp_diff: Literal["c1", "c2", "c3"] = ("c1", "c2", "c3")[wp_math_idx % 3]
                tsk = make_word_problem(seed + seed_base + 200_000 + wp_math_idx, split="train", difficulty=wp_diff)
                wp_math_idx += 1
                src = "local_math_word"
            else:
                # Curriculum C0-C3 over compact 2-4 equality arithmetic with balanced reducible/irreducible L2.
                arith_diff: ArithmeticDifficulty = ("c0", "c1", "c2", "c3")[(arith_math_idx // 3) % 4]
                tsk = make_math(
                    seed + seed_base + arith_math_idx,
                    level=(arith_math_idx % 3) + 1,
                    request_think=(arith_math_idx % 4 == 3),
                    split="train",
                    difficulty=arith_diff,
                )
                arith_math_idx += 1
                src = "local_math"
            math_canon = str(tsk.private_key["canonical_key"])
            if math_canon in seen_math_canons:
                continue
            conv = tsk.reference_conversation
            row_id, group_id = tsk.task_id, tsk.group_id
        elif domain == "code":
            code_lang = "python"
            if idx % 4 == 0:
                tsk = make_code(seed + seed_base + idx, language="python", split="train")
            else:
                tsk = make_broad_code(seed + seed_base + 50_000 + idx, split="train")
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_code"
        elif domain == "tools":
            want_py = py_tool_scored_acc < py_tool_target and (
                wh_tool_scored_acc >= wh_tool_target or idx % 3 == 2
            )
            if want_py:
                tsk = make_python_tool_task(seed + seed_base + 500_000 + idx, split="train")
                conv = tsk.reference_conversation
                row_id, group_id, src = tsk.task_id, tsk.group_id, "local_python_tool"
            else:
                t_turns = (4, 6, 8)[idx % 3] if use_long else 4
                t_ctx = 3600 if (use_long and idx % 3 == 2) else 0
                w = make_tool_world(
                    seed + seed_base + idx,
                    turns=t_turns,
                    split="train",
                    tok=tok if t_ctx > 0 else None,
                    context_budget=t_ctx,
                    train_easy=(idx % 2 == 0),
                )
                conv = make_tool_world_reference_conversation(w)
                row_id, group_id, src = w.world_id, w.world_id, "local_tools"
        else:
            g_var = _GROUNDED_TRAIN_VARIANTS[idx % len(_GROUNDED_TRAIN_VARIANTS)]
            budget = (256, 256, 4096, 7168)[(idx // len(_GROUNDED_TRAIN_VARIANTS)) % 4] if use_long else 256
            tsk = make_grounded(
                seed + seed_base + idx,
                tok,
                budget,
                variant=g_var,
                split="train",
                train_easy=(idx % 2 == 0 and g_var != "missing"),
            )
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_grounded"
        if conv is None:
            continue
        user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
        if user_fp in seen_sft_fps or (
            excluded_fingerprints and matches_exclusion_fingerprints(conv, user_fp, excluded_fingerprints)
        ):
            continue
        if firewall is not None and not passes_v5_firewall_and_holdout(conv, firewall):
            continue
        rendered = render_training_record(tok, conv)
        if len(rendered.record.body_ids) + 2 > max_bucket + 1:
            continue
        row_scored = sum(1 for m in rendered.assistant_action_mask if m)
        if row_scored <= 0:
            continue
        seen_sft_fps.add(user_fp)
        if math_canon is not None:
            seen_math_canons.add(math_canon)
        is_closed_loop = not conv.call_only and any(t.role == "tool" for t in conv.turns)
        is_concise = is_concise_code_conversation(conv) if (domain == "code" and code_lang == "python") else False
        rows.append(
            PostTrainRow(
                row_id=row_id,
                group_id=group_id,
                domain=domain,
                source=src,
                conversation=None if compact else conv,
                code_lang=code_lang,
                body_ids=array("H", rendered.record.body_ids),
                assistant_action_mask=bytes(1 if m else 0 for m in rendered.assistant_action_mask),
                user_fp=user_fp,
                is_closed_tool_loop=is_closed_loop,
                is_concise_code=is_concise if (domain == "code" and code_lang == "python") else None,
                scored_tokens=row_scored,
            )
        )
        scored_acc += row_scored
        if src == "local_python_tool":
            py_tool_scored_acc += row_scored
        elif src == "local_tools":
            wh_tool_scored_acc += row_scored
        elif src == "local_math_word":
            wp_math_scored_acc += row_scored
        elif src == "local_math":
            arith_math_scored_acc += row_scored
    return rows, scored_acc


def _conv_text_chars(conv: ChatConversation) -> int:
    return sum(len(t.content) + (len(t.think) if t.think is not None else 0) for t in conv.turns)


def _adapt_sft_hf_row(  # noqa: PLR0911
    name: str,
    raw_row: Mapping[str, object],
    counter: QuarantineCounter,
) -> tuple[ChatConversation | None, str]:
    """Dispatch one raw HF row to its pinned strict adapter, returning `(conv, code_lang)`."""
    if name in _DIRECT_CHAT_SMOLTALK_SOURCES:
        return adapt_smoltalk2_row(raw_row, forbid_think=True), ""
    if name in _THINK_SMOLTALK_SOURCES:
        return adapt_smoltalk2_row(raw_row, require_think=True), ""
    if name == "smoltalk2_hermes":
        return adapt_smoltalk2_row(raw_row, forbid_think=True, require_closed_tool_loop=True), ""
    if name == "smoltalk2_smolagents":
        return (
            adapt_smoltalk2_row(
                raw_row,
                require_closed_tool_loop=True,
                translate_smolagents_final_answer=True,
            ),
            "",
        )
    if name == "openthoughts3":
        return adapt_openthoughts_row(raw_row), ""
    if name == "synth_apigen":
        return adapt_synth_apigen_row(raw_row), ""
    if name == "openmathinstruct2":
        return adapt_math(raw_row, for_rl=False, counter=counter), ""
    if name == "hotpotqa":
        return adapt_hotpotqa(raw_row, counter=counter), ""
    if name in {"magicoder_oss", "opencodeinstruct"}:
        adapted = adapt_code(raw_row, source_name=name, counter=counter)
        return (adapted[0], adapted[1]) if adapted is not None else (None, "")
    if name == "codefeedback":
        adapted = adapt_codefeedback(raw_row, counter=counter)
        return (adapted[0], adapted[1]) if adapted is not None else (None, "")
    return None, ""


_SELF_COUNTING_ADAPTERS: frozenset[str] = frozenset(
    {"openmathinstruct2", "magicoder_oss", "opencodeinstruct", "codefeedback", "hotpotqa"}
)


def ingest_pinned_hf_sources(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    target_rows_per_source: Mapping[str, int] | None = None,
    target_scored_tokens_per_source: Mapping[str, int] | None = None,
    magicoder_python_target: int | None = None,
    magicoder_non_python_target: int | None = None,
    opencodeinstruct_concise_share: float = OPENCODEINSTRUCT_CONCISE_SHARE,
    max_sft_bucket: int | None = None,
    target_pref_pairs: int,
    pref_slot_len: int = 2048,
    firewall: BenchmarkFirewall | None = None,
    excluded_fingerprints: frozenset[str] | None = None,
    seen_sft_prompt_fps: set[str] | None = None,
    seen_pair_fps: set[str] | None = None,
    loader: DatasetLoader = _load_hf_stream,
    ultrafeedback_share: float = 0.50,
    orca_share: float = 0.25,
    seed: int = 42,
    shuffle_buffer_size: int = DEFAULT_HF_SHUFFLE_BUFFER,
    shortfalls_out: dict[str, int] | None = None,
    compact: bool = False,
) -> tuple[list[PostTrainRow], list[PreferencePair], dict[str, str], dict[str, dict[str, object]]]:
    """Stream pinned HF datasets with deterministic shuffle buffers, first-pass concise Python conversion, and same-domain redistribution."""
    rows: list[PostTrainRow] = []
    pairs: list[PreferencePair] = []
    pair_fps: set[str] = set() if seen_pair_fps is None else seen_pair_fps
    excl_fps: frozenset[str] = frozenset() if excluded_fingerprints is None else excluded_fingerprints
    sft_fps: set[str] = set() if seen_sft_prompt_fps is None else seen_sft_prompt_fps
    consumed_revs: dict[str, str] = {}
    quarantine_stats: dict[str, dict[str, object]] = {}

    use_scored_budget = target_scored_tokens_per_source is not None
    source_limits = (
        target_scored_tokens_per_source
        if target_scored_tokens_per_source is not None
        else (target_rows_per_source or {})
    )

    # Track same-domain HF shortfalls so exhausted sources redistribute strictly to compatible HF sources.
    domain_shortfall: dict[str, int] = {}
    code_py_shortfall = 0
    code_non_py_shortfall = 0

    for name, base_limit in source_limits.items():
        spec = POSTTRAIN_SOURCES[name]
        eff_limit = base_limit
        py_limit = 0
        non_py_limit = 0
        split_magicoder = (
            use_scored_budget
            and name == "magicoder_oss"
            and (magicoder_python_target is not None or magicoder_non_python_target is not None)
        )
        if use_scored_budget:
            if spec.domain == "code":
                if split_magicoder:
                    py_limit = max(0, magicoder_python_target or 0) + code_py_shortfall
                    non_py_limit = max(0, magicoder_non_python_target or 0) + code_non_py_shortfall
                    code_py_shortfall = 0
                    code_non_py_shortfall = 0
                    eff_limit = py_limit + non_py_limit
                elif name == "opencodeinstruct":
                    eff_limit = base_limit + code_py_shortfall + code_non_py_shortfall
                    code_py_shortfall = 0
                    code_non_py_shortfall = 0
                elif name == "codefeedback":
                    eff_limit = base_limit + code_non_py_shortfall
                    code_non_py_shortfall = 0
            else:
                eff_limit = base_limit + domain_shortfall.pop(spec.domain, 0)
        if eff_limit <= 0:
            continue

        counter = QuarantineCounter()
        kept = 0
        kept_scored = 0
        kept_py = 0
        kept_non_py = 0
        kept_concise_py = 0
        kept_py_for_concise = 0

        stream = _iter_shuffled_stream(
            loader(spec), seed=seed, tag=name, buffer_size=shuffle_buffer_size
        )
        for idx, raw_row in enumerate(stream):
            if use_scored_budget:
                if split_magicoder:
                    if kept_py >= py_limit and kept_non_py >= non_py_limit:
                        break
                elif kept_scored >= eff_limit:
                    break
            elif kept >= eff_limit:
                break

            conv, code_lang = _adapt_sft_hf_row(name, raw_row, counter)
            if conv is None:
                if name not in _SELF_COUNTING_ADAPTERS:
                    counter.reject("invalid_row")
                continue
            # CodeFeedback supplements the non-Python HF quota in scored SFT mode.
            if use_scored_budget and name == "codefeedback" and code_lang == "python":
                counter.reject("python_skipped_for_non_python_quota")
                continue
            if split_magicoder:
                if code_lang == "python" and kept_py >= py_limit:
                    counter.reject("python_quota_full")
                    continue
                if code_lang != "python" and kept_non_py >= non_py_limit:
                    counter.reject("non_python_quota_full")
                    continue
            if max_sft_bucket is not None and _conv_text_chars(conv) > max_sft_bucket * 8:
                counter.reject("overlength")
                continue
            user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
            if user_fp in excl_fps or user_fp in sft_fps:
                counter.reject("excluded_or_duplicate")
                continue

            # Deterministically convert qualifying passing Python rows on the FIRST pass to reach concise share.
            final_conv = conv
            converted_concise = False
            is_concise: bool | None = None
            if spec.domain == "code" and code_lang == "python":
                is_concise = is_concise_code_conversation(conv)
                want_concise = (
                    use_scored_budget
                    and opencodeinstruct_concise_share > 0.0
                    and name in {"opencodeinstruct", "magicoder_oss"}
                    and (
                        kept_py_for_concise == 0
                        or (kept_concise_py / float(kept_py_for_concise)) < opencodeinstruct_concise_share
                    )
                )
                if want_concise and not is_concise:
                    concise_cand = make_concise_python_conversation(conv)
                    if concise_cand is not None:
                        final_conv = concise_cand
                        is_concise = True
                        converted_concise = True

            pre_body: Sequence[int] | None = None
            pre_mask: Sequence[bool] | bytes | None = None
            row_scored = 0
            if use_scored_budget or max_sft_bucket is not None:
                rendered = render_training_record(tok, final_conv)
                if max_sft_bucket is not None and len(rendered.record.body_ids) + 2 > max_sft_bucket + 1:
                    counter.reject("overlength")
                    continue
                row_scored = sum(1 for m in rendered.assistant_action_mask if m)
                if row_scored <= 0:
                    counter.reject("zero_scored_tokens")
                    continue
                pre_body = array("H", rendered.record.body_ids)
                pre_mask = bytes(1 if m else 0 for m in rendered.assistant_action_mask)
            if not passes_v5_firewall_and_holdout(conv, firewall):
                counter.reject("firewall_or_holdout")
                continue
            if converted_concise and not passes_v5_firewall_and_holdout(final_conv, firewall):
                counter.reject("firewall_or_holdout")
                continue
            if excl_fps and matches_exclusion_fingerprints(final_conv, user_fp, excl_fps):
                counter.reject("excluded_or_duplicate")
                continue

            is_closed_loop = not final_conv.call_only and any(t.role == "tool" for t in final_conv.turns)
            row_obj = PostTrainRow(
                row_id=f"{name}:{idx}",
                group_id=f"{name}:{idx}",
                domain=spec.domain,
                source=name,
                conversation=None if (compact and pre_body is not None and pre_mask is not None) else final_conv,
                code_lang=code_lang,
                body_ids=pre_body,
                assistant_action_mask=pre_mask,
                user_fp=user_fp,
                is_closed_tool_loop=is_closed_loop,
                is_concise_code=is_concise,
                scored_tokens=row_scored if (use_scored_budget or max_sft_bucket is not None) else None,
            )

            sft_fps.add(user_fp)
            rows.append(row_obj)
            kept += 1
            if use_scored_budget or max_sft_bucket is not None:
                kept_scored += row_scored
                if spec.domain == "code" and code_lang == "python" and name in {"opencodeinstruct", "magicoder_oss"}:
                    kept_py_for_concise += row_scored
                    if is_concise:
                        kept_concise_py += row_scored
                if split_magicoder:
                    if code_lang == "python":
                        kept_py += row_scored
                    else:
                        kept_non_py += row_scored

        if use_scored_budget:
            if split_magicoder:
                py_sf = max(0, py_limit - kept_py)
                non_py_sf = max(0, non_py_limit - kept_non_py)
                code_py_shortfall += py_sf
                code_non_py_shortfall += non_py_sf
                if shortfalls_out is not None:
                    if py_sf > 0:
                        shortfalls_out["magicoder_oss_python"] = py_sf
                    if non_py_sf > 0:
                        shortfalls_out["magicoder_oss_non_python"] = non_py_sf
            elif kept_scored < eff_limit:
                sf = eff_limit - kept_scored
                if shortfalls_out is not None:
                    shortfalls_out[name] = sf
                if name == "codefeedback":
                    code_non_py_shortfall += sf
                elif name == "opencodeinstruct":
                    code_py_shortfall += sf
                else:
                    domain_shortfall[spec.domain] = domain_shortfall.get(spec.domain, 0) + sf

        if kept > 0:
            consumed_revs[name] = spec.hf_revision
        q_entry: dict[str, object] = {"accepted": kept, "rejected": dict(counter.reasons)}
        if use_scored_budget:
            q_entry["scored_tokens"] = kept_scored
            if name == "opencodeinstruct" and opencodeinstruct_concise_share > 0.0:
                q_entry["concise_scored_tokens"] = kept_concise_py
            if split_magicoder:
                q_entry["python_scored_tokens"] = kept_py
                q_entry["non_python_scored_tokens"] = kept_non_py
                if opencodeinstruct_concise_share > 0.0:
                    q_entry["concise_python_scored_tokens"] = kept_concise_py
        quarantine_stats[name] = q_entry

    # Collect post-dedup packable preference survivors ONLY when `target_pref_pairs > 0`.
    if target_pref_pairs > 0:
        pref_targets: tuple[tuple[str, int], ...] = (
            ("ultrafeedback", round(target_pref_pairs * ultrafeedback_share)),
            ("orca_dpo", round(target_pref_pairs * orca_share)),
        )
        for p_name, p_limit in pref_targets:
            if p_limit <= 0:
                continue
            spec = POSTTRAIN_SOURCES[p_name]
            counter = QuarantineCounter()
            kept_p = 0
            p_stream = _iter_shuffled_stream(
                loader(spec), seed=seed, tag=p_name, buffer_size=shuffle_buffer_size
            )
            for raw_row in p_stream:
                if kept_p >= p_limit:
                    break
                pair = adapt_pair(
                    raw_row,
                    source=p_name,
                    tok=tok,
                    max_slot_len=pref_slot_len,
                    counter=counter,
                )
                if pair is None:
                    continue
                p_fp = normalize_fingerprint("\n".join(t.content for t in pair.prompt_turns if t.role == "user"))
                if (
                    (excl_fps and matches_pair_exclusion_fingerprints(pair, p_fp, excl_fps))
                    or p_fp in sft_fps
                    or p_fp in pair_fps
                ):
                    counter.reject("duplicate_or_excluded_pair")
                    continue
                if not passes_v5_firewall_and_holdout(pair.chosen_conversation, firewall):
                    counter.reject("firewall_or_holdout")
                    continue
                if not passes_v5_firewall_and_holdout(pair.rejected_conversation, firewall):
                    counter.reject("firewall_or_holdout")
                    continue
                pair_fps.add(p_fp)
                pairs.append(pair)
                kept_p += 1
            if kept_p > 0:
                consumed_revs[p_name] = spec.hf_revision
            quarantine_stats[p_name] = {"accepted": kept_p, "rejected": dict(counter.reasons)}

    return rows, pairs, consumed_revs, quarantine_stats


def validate_production_release(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    manifest: PostTrainManifest,
    *,
    tier: BuildTier,
    sft_profile: SftProfileName = "balanced",
    min_sft_positions: int | None = None,
    min_sft_scored_tokens: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    include_long_buckets: bool = False,
    enforce_domain_shares: bool = True,
    batch_positions: int | None = None,
    build_dir: Path | None = None,
    meta_by_bucket: Mapping[int, Sequence[dict[str, object]]] | None = None,
) -> int | None:
    """Enforce production SFT volume, complete schedulable batches, profile 6-domain ±2pp shares, local caps, and preference mix."""
    profile = resolve_sft_profile(sft_profile)
    reqs = PRODUCTION_TIER_REQUIREMENTS[tier]
    need_pairs = reqs["pref_pairs"] if min_pref_pairs is None else min_pref_pairs
    use_long = include_long_buckets or tier == "max"
    need_bucket = (
        8192 if use_long and required_bucket is None
        else (reqs["required_bucket"] if required_bucket is None else required_bucket)
    )
    eff_max_seq = 8192 if use_long else 2048
    eff_long_frac = 0.125 if use_long else None

    if need_bucket not in manifest.buckets or manifest.buckets[need_bucket].num_windows == 0:
        raise ValueError(
            f"Production {tier!r} build missing occupied required SFT bucket L={need_bucket}"
        )
    if use_long and not any(
        b >= 4096 and st.num_windows > 0 for b, st in manifest.buckets.items()
    ):
        raise ValueError(f"Production {tier!r} build requires occupied >=4096 long SFT buckets")

    planned_steps: int | None = None
    total_pos = sum(b.total_positions for b in manifest.buckets.values())
    total_bucket_scored = sum(b.scored_tokens for b in manifest.buckets.values())
    if min_sft_scored_tokens is not None:
        if total_bucket_scored < min_sft_scored_tokens:
            raise ValueError(
                f"Production {tier!r} build has {total_bucket_scored} SFT scored tokens < required {min_sft_scored_tokens}"
            )
        eff_batch_pos = (
            batch_positions
            if batch_positions is not None
            else min(reqs["batch_positions"], max(need_bucket, total_pos))
        )
        eff_world_size = reqs["world_size"] if eff_batch_pos >= reqs["batch_positions"] else 1
        if build_dir is not None:
            planned_steps = resolve_steps_for_scored_target(
                manifest,
                build_dir,
                min_sft_scored_tokens,
                eff_batch_pos,
                eff_world_size,
                max_seq_len=eff_max_seq,
                long_fraction=eff_long_frac,
                allow_wrap=False,
                meta_by_bucket=meta_by_bucket,
            )
    if min_sft_positions is not None or min_sft_scored_tokens is None:
        need_pos = reqs["sft_positions"] if min_sft_positions is None else min_sft_positions
        if total_pos < need_pos:
            raise ValueError(
                f"Production {tier!r} build has {total_pos} packed SFT positions < required {need_pos}"
            )
        eff_batch_pos = (
            batch_positions
            if batch_positions is not None
            else min(reqs["batch_positions"], need_pos)
        )
        eff_world_size = reqs["world_size"] if eff_batch_pos >= reqs["batch_positions"] else 1
        eff_steps = max(1, need_pos // eff_batch_pos)
        _ = plan_bucket_schedule(
            manifest,
            total_steps=eff_steps,
            batch_positions=eff_batch_pos,
            world_size=eff_world_size,
            max_seq_len=eff_max_seq,
            long_fraction=eff_long_frac,
            allow_wrap=False,
        )

    if need_pairs > 0 and manifest.pref_pairs < need_pairs:
        raise ValueError(
            f"Production {tier!r} build has {manifest.pref_pairs} preference pairs < required {need_pairs}"
        )
    missing_domains = [
        d for d in REQUIRED_PRODUCTION_DOMAINS if manifest.domain_scored_tokens.get(d, 0) <= 0
    ]
    if missing_domains:
        raise ValueError(f"Production {tier!r} build missing scored tokens for domains: {missing_domains}")
    total_scored = sum(manifest.domain_scored_tokens.get(d, 0) for d in REQUIRED_PRODUCTION_DOMAINS)
    if enforce_domain_shares:
        bad_shares: list[str] = []
        for dom, target_share in profile.domain_shares.items():
            actual = manifest.domain_scored_tokens.get(dom, 0) / float(total_scored)
            if abs(actual - target_share) > SFT_SHARE_TOLERANCE + 1e-9:
                bad_shares.append(f"{dom}={actual:.3f} (target {target_share:.2f}±{SFT_SHARE_TOLERANCE:.2f})")
        if bad_shares:
            raise ValueError(
                f"Production {tier!r} ({profile.name}) build SFT scored-token shares outside ±2pp tolerance: {', '.join(bad_shares)}"
            )
        local_scored_share = manifest.local_scored_tokens / float(total_scored)
        if local_scored_share > profile.local_scored_max + 1e-6:
            raise ValueError(
                f"Production {tier!r} ({profile.name}) build local scored-token share {local_scored_share:.3f} "
                + f"exceeds max {profile.local_scored_max:.2f}"
            )
        if profile.local_scored_min > 0.0 and local_scored_share < profile.local_scored_min - 1e-6:
            raise ValueError(
                f"Production {tier!r} ({profile.name}) build local scored-token share {local_scored_share:.3f} "
                + f"below min {profile.local_scored_min:.2f}"
            )
        if manifest.total_records > 0:
            local_rec_share = manifest.local_records / float(manifest.total_records)
            if local_rec_share > profile.max_local_record_share + 1e-6:
                raise ValueError(
                    f"Production {tier!r} ({profile.name}) build local record share {local_rec_share:.3f} "
                    + f"exceeds max {profile.max_local_record_share:.2f}"
                )
    # Enforce >= 75% closed tool loops out of tools scored tokens.
    if manifest.tools_total_scored_tokens > 0:
        closed_share = manifest.tools_closed_scored_tokens / float(manifest.tools_total_scored_tokens)
        if closed_share < MIN_CLOSED_TOOL_LOOP_SHARE - 1e-6:
            raise ValueError(
                f"Production {tier!r} build closed tool-loop share {closed_share:.3f} < required {MIN_CLOSED_TOOL_LOOP_SHARE:.2f}"
            )
    # Enforce realized concise Python share when Python scored tokens are tracked in scored builds.
    if enforce_domain_shares and manifest.python_scored_tokens > 0:
        concise_py_share = manifest.concise_python_scored_tokens / float(manifest.python_scored_tokens)
        if concise_py_share < MIN_CONCISE_PYTHON_SHARE - 1e-6:
            raise ValueError(
                f"Production {tier!r} build concise Python share {concise_py_share:.3f} "
                + f"< required {MIN_CONCISE_PYTHON_SHARE:.2f}"
            )
    # Enforce locally verified preference pairs share ONLY when preference pairs are required/present.
    if need_pairs > 0 and manifest.pref_pairs > 0 and manifest.pref_source_counts:
        local_pref = sum(
            cnt for src, cnt in manifest.pref_source_counts.items() if src.startswith("local_verified_")
        )
        local_share = local_pref / float(manifest.pref_pairs)
        if local_share < MIN_LOCAL_PREF_SHARE - 1e-6:
            raise ValueError(
                f"Production {tier!r} build local verified preference share {local_share:.3f} < required {MIN_LOCAL_PREF_SHARE:.2f}"
            )
    return planned_steps


def _row_scored_tokens(row: PostTrainRow, tok: Tokenizer) -> int:
    if row.scored_tokens is not None:
        return row.scored_tokens
    mask = row.assistant_action_mask
    if mask is not None:
        return mask.count(1) if isinstance(mask, (bytes, bytearray)) else sum(1 for m in mask if m)
    if row.conversation is not None:
        return sum(1 for m in render_training_record(tok, row.conversation).assistant_action_mask if m)
    return 0


def _check_unrecoverable_ingestion_deficits(  # noqa: PLR0913
    rows: Sequence[PostTrainRow],
    tok: Tokenizer,
    *,
    tier: BuildTier,
    target_total_scored: int,
    target_scored_req: int | None,
    profile: SftBuildProfile = _DEFAULT_PROFILE,
) -> None:
    """Fail closed immediately after ingestion (before packing) if any domain has an unrecoverable deficit."""
    domain_scored: dict[str, int] = {}
    hf_domain_scored: dict[str, int] = {}
    for row in rows:
        sc = _row_scored_tokens(row, tok)
        domain_scored[row.domain] = domain_scored.get(row.domain, 0) + sc
        if not (row.source == "local" or row.source.startswith("local_")):
            hf_domain_scored[row.domain] = hf_domain_scored.get(row.domain, 0) + sc
    total_ingested = sum(domain_scored.get(d, 0) for d in REQUIRED_PRODUCTION_DOMAINS)
    if total_ingested <= 0:
        raise ValueError(
            f"Unrecoverable SFT ingestion deficit before packing for {tier!r}: zero scored tokens ingested"
        )
    bad_deficits: list[str] = []
    for dom, target_share in profile.domain_shares.items():
        actual_tok = domain_scored.get(dom, 0)
        expected_tok = round(target_total_scored * target_share)
        deficit_share = (
            (expected_tok - actual_tok) / float(target_total_scored) if target_total_scored > 0 else 0.0
        )
        hf_target_share = sum(w for _, w in profile.hf_source_shares[dom])
        hf_expected_tok = round(target_total_scored * hf_target_share)
        hf_actual_tok = hf_domain_scored.get(dom, 0)
        hf_deficit_share = (
            (hf_expected_tok - hf_actual_tok) / float(target_total_scored) if target_total_scored > 0 else 0.0
        )
        actual_share = actual_tok / float(total_ingested)
        if (
            actual_tok <= 0
            or deficit_share > SFT_SHARE_TOLERANCE + 1e-9
            or hf_deficit_share > SFT_SHARE_TOLERANCE + 1e-9
            or abs(actual_share - target_share) > SFT_SHARE_TOLERANCE + 1e-9
        ):
            bad_deficits.append(
                f"{dom}={actual_tok}/{expected_tok} (hf={hf_actual_tok}/{hf_expected_tok}, "
                + f"share={actual_share:.3f}, target={target_share:.2f}±{SFT_SHARE_TOLERANCE:.2f})"
            )
    if bad_deficits:
        raise ValueError(
            f"Unrecoverable SFT ingestion deficit before packing for {tier!r}: {', '.join(bad_deficits)}"
        )
    if target_scored_req is not None and total_ingested < target_scored_req:
        dom_summary = ", ".join(f"{d}={domain_scored.get(d, 0)}" for d in REQUIRED_PRODUCTION_DOMAINS)
        raise ValueError(
            f"Unrecoverable SFT ingestion deficit before packing for {tier!r}: "
            + f"ingested {total_ingested} scored tokens < required {target_scored_req} ({dom_summary})"
        )


def _verify_exclusion_artifact(out_dir: Path, manifest: PostTrainManifest) -> None:
    expected_sha = manifest.exclusion_sha256
    if not expected_sha:
        return
    excl_path = out_dir / "eval_exclusions.json"
    if not excl_path.is_file():
        raise ValueError(
            f"Build {manifest.build_id!r} missing required eval_exclusions.json (expected SHA {expected_sha[:12]})"
        )
    raw = cast("dict[str, object]", json.loads(excl_path.read_text(encoding="utf-8")))
    _ = verify_exclusion_payload(raw, manifest)


def _verify_reused_release(  # noqa: PLR0913
    out_dir: Path,
    *,
    expected_tok_sha: str,
    tier: BuildTier,
    seed: int,
    is_fixture: bool,
    sft_profile: SftProfileName = "balanced",
    min_sft_positions: int | None = None,
    min_sft_scored_tokens: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    include_long_buckets: bool = False,
    batch_positions: int | None = None,
    enforce_domain_shares: bool = True,
) -> PostTrainManifest:
    verified = verify_build(out_dir, require_complete=True)
    _verify_exclusion_artifact(out_dir, verified)
    if verified.tokenizer_sha256 != expected_tok_sha:
        raise ValueError(
            f"Existing build {verified.build_id!r} tokenizer_sha256={verified.tokenizer_sha256[:12]} "
            + f"!= requested {expected_tok_sha[:12]}"
        )
    if verified.is_fixture != is_fixture:
        raise ValueError(
            f"Existing build {verified.build_id!r} is_fixture={verified.is_fixture} != requested {is_fixture}"
        )
    receipt_path = out_dir / "build_receipt.json"
    if not receipt_path.is_file():
        raise ValueError(f"Existing build {verified.build_id!r} missing required build_receipt.json")
    old_rec = cast("dict[str, object]", json.loads(receipt_path.read_text(encoding="utf-8")))
    old_profile = str(old_rec.get("sft_profile", "balanced"))
    req_digest = resolve_sft_profile(sft_profile).digest()
    old_digest = old_rec.get("sft_profile_digest")
    if (
        old_rec.get("tier") != tier
        or int(str(old_rec.get("seed", -1))) != seed
        or old_profile != sft_profile
        or (old_digest is not None and str(old_digest) != req_digest)
    ):
        raise ValueError(
            f"Existing build {verified.build_id!r} has tier={old_rec.get('tier')!r}, "
            + f"seed={old_rec.get('seed')!r}, sft_profile={old_profile!r}, digest={old_digest!r}; "
            + f"requested tier={tier!r}, seed={seed}, sft_profile={sft_profile!r}, digest={req_digest!r}"
        )
    if not is_fixture:
        _ = validate_production_release(
            verified,
            tier=tier,
            sft_profile=sft_profile,
            min_sft_positions=min_sft_positions,
            min_sft_scored_tokens=min_sft_scored_tokens,
            min_pref_pairs=min_pref_pairs,
            required_bucket=required_bucket,
            include_long_buckets=include_long_buckets,
            enforce_domain_shares=enforce_domain_shares,
            batch_positions=batch_positions,
            build_dir=out_dir,
        )
        return verified
    if min_sft_scored_tokens is not None:
        actual_scored = sum(b.scored_tokens for b in verified.buckets.values())
        if actual_scored < min_sft_scored_tokens:
            raise ValueError(
                f"Existing build {verified.build_id!r} has {actual_scored} SFT scored tokens "
                + f"< requested {min_sft_scored_tokens}"
            )
    if min_pref_pairs is not None and verified.pref_pairs < min_pref_pairs:
        raise ValueError(
            f"Existing build {verified.build_id!r} has {verified.pref_pairs} preference pairs "
            + f"< requested {min_pref_pairs}"
        )
    return verified


def build_posttrain_release(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    *,
    tier: BuildTier,
    build_id: str,
    tokenizer_path: Path,
    out_root: Path,
    extra_rows: Sequence[PostTrainRow] = (),
    extra_pairs: Sequence[PreferencePair] = (),
    firewall_fingerprints: frozenset[str] | None = None,
    benchmark_firewall_dir: Path | None = None,
    require_firewall: bool = False,
    seed: int = 42,
    local_seed_offset: int = 0,
    local_count_per_domain: int | None = None,
    is_fixture: bool = False,
    include_long_buckets: bool = False,
    hf_loader: DatasetLoader | None = None,
    hf_rows_per_source: Mapping[str, int] | None = None,
    sft_scored_tokens: int | None = None,
    pref_pairs: int | None = None,
    min_sft_positions: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    eval_exclusion_cases: int | None = None,
    enforce_domain_shares: bool | None = None,
    sft_profile: SftProfileName = "balanced",
    shuffle_buffer_size: int = DEFAULT_HF_SHUFFLE_BUFFER,
    pre_publish_hook: Callable[[], None] | None = None,
) -> tuple[PostTrainManifest, dict[str, object]]:
    """Build, verify staged shards, write `build_receipt.json`, and publish `COMPLETE.json` strictly LAST."""
    t0 = time.perf_counter()
    profile = resolve_sft_profile(sft_profile)
    tok = load_verified_tokenizer(tokenizer_path)
    tok_sha = sha256_file(tokenizer_path)
    reqs = PRODUCTION_TIER_REQUIREMENTS[tier]
    target_pairs_total = (
        pref_pairs
        if pref_pairs is not None
        else (min_pref_pairs if min_pref_pairs is not None else reqs["pref_pairs"])
    )
    if target_pairs_total < 0:
        raise ValueError(f"pref_pairs must be >= 0, got {target_pairs_total}")
    if sft_scored_tokens is not None:
        if sft_scored_tokens <= 0:
            raise ValueError(f"sft_scored_tokens must be positive, got {sft_scored_tokens}")
        target_scored_req: int | None = sft_scored_tokens
    elif min_sft_positions is None:
        target_scored_req = reqs["sft_scored_tokens"]
    else:
        target_scored_req = None

    use_long = tier == "max" or include_long_buckets
    base_buckets: tuple[int, ...] = (2048, 4096, 8192) if use_long else (2048,)
    if required_bucket is not None and required_bucket not in base_buckets:
        buckets = tuple(sorted((*base_buckets, required_bucket)))
    else:
        buckets = base_buckets
    max_bucket = max(buckets)

    eff_batch_pos = reqs["batch_positions"]
    if min_sft_positions is not None:
        eff_batch_pos = min(eff_batch_pos, min_sft_positions)
    elif target_scored_req is not None and target_scored_req < eff_batch_pos:
        # Small test/smoke builds: pick the largest multiple of `max_bucket` <= `eff_batch_pos` that fits.
        eff_batch_pos = max(max_bucket, min(eff_batch_pos, (max(1, target_scored_req // max_bucket) * max_bucket)))
    if eff_batch_pos % max_bucket != 0:
        eff_batch_pos = max(max_bucket, (eff_batch_pos // max_bucket) * max_bucket)
    check_shares = (
        (hf_rows_per_source is None) if enforce_domain_shares is None else enforce_domain_shares
    )

    sub_dir = "fixtures" if is_fixture else "data"
    out_dir = out_root / "posttrain" / sub_dir / build_id
    if (out_dir / "COMPLETE.json").is_file():
        reuse_min_pairs = (
            (pref_pairs if pref_pairs is not None else min_pref_pairs)
            if is_fixture
            else target_pairs_total
        )
        verified = _verify_reused_release(
            out_dir,
            expected_tok_sha=tok_sha,
            tier=tier,
            seed=seed,
            is_fixture=is_fixture,
            sft_profile=profile.name,
            min_sft_positions=min_sft_positions,
            min_sft_scored_tokens=(
                sft_scored_tokens
                if is_fixture
                else (target_scored_req if min_sft_positions is None else None)
            ),
            min_pref_pairs=reuse_min_pairs,
            required_bucket=required_bucket,
            include_long_buckets=include_long_buckets,
            batch_positions=eff_batch_pos,
            enforce_domain_shares=check_shares,
        )
        receipt: dict[str, object] = {
            "build_id": build_id,
            "tier": tier,
            "sft_profile": profile.name,
            "sft_profile_digest": profile.digest(),
            "seed": seed,
            "is_fixture": is_fixture,
            "tokenizer_sha256": tok_sha,
            "reused": True,
            "elapsed_s": 0.0,
            "cost_usd": 0.0,
            "source_revisions": {},
        }
        return verified, receipt

    fw: BenchmarkFirewall | None = None
    if benchmark_firewall_dir is not None:
        if (benchmark_firewall_dir / "firewall_index.json").is_file():
            fw = BenchmarkFirewall.load_binary(benchmark_firewall_dir, verify_hashes=True)
        elif require_firewall:
            raise ValueError(f"Required v5 BenchmarkFirewall index missing at {benchmark_firewall_dir}")
    elif require_firewall:
        raise ValueError("Production build requires benchmark_firewall_dir pointing to v5 firewall_bin")

    # Freeze complete dev and locked evaluation panels (original + expanded) BEFORE building training shards!
    excl_n = (8 if is_fixture else 128) if eval_exclusion_cases is None else eval_exclusion_cases
    excl_budgets = (256, 4096, 7168) if (not is_fixture or use_long) else (256,)
    frozen_eval_fps: frozenset[str] = (
        build_frozen_eval_exclusions(
            tok,
            seed=seed,
            cases_per_domain=excl_n,
            grounded_budgets=excl_budgets,
        )
        if excl_n > 0
        else frozenset()
    )
    extra_fw: frozenset[str] = frozenset() if firewall_fingerprints is None else firewall_fingerprints
    combined_exclusions: frozenset[str] = frozen_eval_fps | extra_fw

    use_scored_sft = not is_fixture and hf_rows_per_source is None and (hf_loader is not None or not extra_rows)

    local_seed = seed + local_seed_offset
    local_rows = build_local_seed_rows(
        tok,
        tier=tier,
        seed=local_seed,
        count_per_domain=(0 if use_scored_sft and local_count_per_domain is None else local_count_per_domain),
        include_long_buckets=include_long_buckets,
    )
    if fw is not None:
        local_rows = [
            r
            for r in local_rows
            if r.conversation is None or passes_v5_firewall_and_holdout(r.conversation, fw)
        ]
    filtered_extra_rows = (
        [
            r
            for r in extra_rows
            if r.conversation is None or passes_v5_firewall_and_holdout(r.conversation, fw)
        ]
        if fw is not None
        else list(extra_rows)
    )
    sft_fps: set[str] = {
        r.user_fp
        or normalize_fingerprint(
            "\n".join(t.content for t in (r.conversation.turns if r.conversation is not None else ()) if t.role == "user")
        )
        for r in (*local_rows, *filtered_extra_rows)
    }

    consumed_revs: dict[str, str] = {}
    quarantine_stats: dict[str, dict[str, object]] = {}
    shortfalls: dict[str, int] = {}
    hf_rows: list[PostTrainRow] = []
    hf_pairs: list[PreferencePair] = []
    pair_fps: set[str] = set()
    allocated_local_rows: list[PostTrainRow] = []

    if not is_fixture and (hf_loader is not None or not extra_rows):
        loader_fn = _load_hf_stream if hf_loader is None else hf_loader
        if use_scored_sft:
            if target_scored_req is not None:
                # Add one complete batch of scored headroom so non-wrapping scheduled updates cover target_scored_req.
                headroom = max(512, round(eff_batch_pos * 0.55))
                target_total_scored = target_scored_req + headroom
            else:
                assert min_sft_positions is not None  # noqa: S101
                target_positions = min_sft_positions + len(buckets) * eff_batch_pos
                target_total_scored = max(2_000, round(target_positions * 0.45))

            scored_targets: dict[str, int] = {}
            for src_list in profile.hf_source_shares.values():
                for src_name, total_share in src_list:
                    scored_targets[src_name] = max(1, round(target_total_scored * total_share))
            if max_bucket <= 2048 and "openthoughts3" in scored_targets:
                # Most OpenThoughts3 traces exceed L=2048; shift its reasoning share to L=2048-friendly SmolTalk2 think.
                ot_tok = scored_targets.pop("openthoughts3")
                scored_targets["smoltalk2_system_think"] = scored_targets.get("smoltalk2_system_think", 0) + ot_tok
            mag_py_target = max(1, round(target_total_scored * profile.magicoder_python_share))
            mag_non_py_target = max(1, round(target_total_scored * profile.magicoder_non_python_share))

            # Generate capped local code FIRST so any Standard/Max cap shortfall shifts cleanly to HF OpenCodeInstruct.
            local_code_budget = round(target_total_scored * profile.local_shares["code"])
            local_code_rows, local_code_scored = _build_local_allocated_rows(
                tok,
                domain="code",
                target_scored_tokens=local_code_budget,
                seed=local_seed,
                max_bucket=max_bucket,
                use_long=use_long,
                firewall=fw,
                excluded_fingerprints=combined_exclusions,
                seen_sft_fps=sft_fps,
                max_examples=MAX_LOCAL_CODE_EXAMPLES,
                compact=True,
                profile=profile,
            )
            allocated_local_rows.extend(local_code_rows)
            local_code_shortfall = max(0, local_code_budget - local_code_scored)
            if local_code_shortfall > 0:
                scored_targets["opencodeinstruct"] = scored_targets.get("opencodeinstruct", 0) + local_code_shortfall

            hf_rows, hf_pairs, consumed_revs, quarantine_stats = ingest_pinned_hf_sources(
                tok,
                target_scored_tokens_per_source=scored_targets,
                magicoder_python_target=mag_py_target,
                magicoder_non_python_target=mag_non_py_target,
                max_sft_bucket=max_bucket,
                target_pref_pairs=target_pairs_total,
                firewall=fw,
                excluded_fingerprints=combined_exclusions,
                seen_sft_prompt_fps=sft_fps,
                seen_pair_fps=pair_fps,
                loader=loader_fn,
                seed=seed,
                shuffle_buffer_size=shuffle_buffer_size,
                shortfalls_out=shortfalls,
                compact=True,
            )

            # Generate remaining explicit local SFT allocations (never unrestricted deficit backfill!).
            for dom_name in ("chat", "math", "tools", "grounded"):
                local_budget = round(target_total_scored * profile.local_shares[dom_name])
                added, _ = _build_local_allocated_rows(
                    tok,
                    domain=dom_name,
                    target_scored_tokens=local_budget,
                    seed=local_seed,
                    max_bucket=max_bucket,
                    use_long=use_long,
                    firewall=fw,
                    excluded_fingerprints=combined_exclusions,
                    seen_sft_fps=sft_fps,
                    compact=True,
                    profile=profile,
                )
                allocated_local_rows.extend(added)

            if check_shares:
                _check_unrecoverable_ingestion_deficits(
                    (*local_rows, *hf_rows, *allocated_local_rows, *filtered_extra_rows),
                    tok,
                    tier=tier,
                    target_total_scored=target_total_scored,
                    target_scored_req=target_scored_req,
                    profile=profile,
                )
        else:
            hf_rows, hf_pairs, consumed_revs, quarantine_stats = ingest_pinned_hf_sources(
                tok,
                target_rows_per_source=hf_rows_per_source,
                target_pref_pairs=target_pairs_total,
                firewall=fw,
                excluded_fingerprints=combined_exclusions,
                seen_sft_prompt_fps=sft_fps,
                seen_pair_fps=pair_fps,
                loader=loader_fn,
                seed=seed,
                shuffle_buffer_size=shuffle_buffer_size,
                compact=True,
            )

    # Generate accepted, deduplicated, packable local preference pairs ONLY when target_pairs_total > 0.
    if target_pairs_total > 0:
        uf_orca_target = round(target_pairs_total * 0.50) + round(target_pairs_total * 0.25)
        local_pair_target = (
            max(1, target_pairs_total - uf_orca_target)
            if not is_fixture
            else (local_count_per_domain or 8)
        )
        local_pairs = build_local_preference_pairs(
            tok,
            target_pairs=local_pair_target,
            seed=local_seed,
            firewall=fw,
            excluded_fingerprints=combined_exclusions,
            seen_sft_prompt_fps=sft_fps,
            seen_pair_fps=pair_fps,
        )
    else:
        local_pairs = []

    filtered_extra_pairs = (
        [
            p
            for p in extra_pairs
            if passes_v5_firewall_and_holdout(p.chosen_conversation, fw)
            and passes_v5_firewall_and_holdout(p.rejected_conversation, fw)
        ]
        if fw is not None
        else list(extra_pairs)
    )
    all_rows: list[PostTrainRow] = []
    all_rows.extend(local_rows)
    local_rows.clear()
    all_rows.extend(hf_rows)
    hf_rows.clear()
    all_rows.extend(allocated_local_rows)
    allocated_local_rows.clear()
    all_rows.extend(filtered_extra_rows)
    filtered_extra_rows.clear()
    all_pairs = interleave_preference_pairs([*hf_pairs, *local_pairs, *filtered_extra_pairs])
    hf_pairs.clear()
    local_pairs.clear()
    filtered_extra_pairs.clear()

    recipe = PostTrainBuildRecipe(
        build_id=build_id,
        buckets=buckets,
        min_utilization=0.0 if is_fixture else MIN_PRODUCTION_UTILIZATION,
        seed=seed,
        firewall_fingerprints=combined_exclusions,
        batch_positions=eff_batch_pos,
        exclusion_cases_per_domain=excl_n,
    )
    _ = build_shards(
        all_rows,
        recipe,
        tok,
        out_dir,
        pairs=all_pairs,
        tokenizer_sha256=tok_sha,
        publish_complete=False,
        is_fixture=is_fixture,
        tier=tier,
    )
    all_rows.clear()
    all_pairs.clear()
    _ = atomic_write_json(
        out_dir / "eval_exclusions.json",
        {
            "seed": seed,
            "cases_per_domain": excl_n,
            "count": len(combined_exclusions),
            "fingerprints": sorted(combined_exclusions),
        },
    )
    if pre_publish_hook is not None:
        pre_publish_hook()
    staged = verify_build(out_dir, require_complete=False, verify_masks=True)
    _verify_exclusion_artifact(out_dir, staged)
    meta_by_bucket: dict[int, list[dict[str, object]]] | None = None
    planned_steps: int | None = None
    if not is_fixture:
        if target_scored_req is not None and staged.buckets:
            meta_by_bucket = load_bucket_metas(out_dir, sorted(staged.buckets))
        planned_steps = validate_production_release(
            staged,
            tier=tier,
            sft_profile=profile.name,
            min_sft_positions=min_sft_positions,
            min_sft_scored_tokens=target_scored_req if min_sft_positions is None else None,
            min_pref_pairs=target_pairs_total,
            required_bucket=required_bucket,
            include_long_buckets=include_long_buckets,
            enforce_domain_shares=check_shares,
            batch_positions=eff_batch_pos,
            build_dir=out_dir,
            meta_by_bucket=meta_by_bucket,
        )

    tot_scored = sum(staged.domain_scored_tokens.values())
    sched_prefix_summary: dict[str, object] | None = None
    if staged.update_scored_tokens and staged.buckets and target_scored_req is not None and not is_fixture:
        eff_max_seq = 8192 if use_long else 2048
        eff_long_frac = 0.125 if use_long else None
        eff_world_size = reqs["world_size"] if eff_batch_pos >= reqs["batch_positions"] else 1
        if planned_steps is None:
            planned_steps = resolve_steps_for_scored_target(
                staged,
                out_dir,
                target_scored_req,
                eff_batch_pos,
                eff_world_size,
                max_seq_len=eff_max_seq,
                long_fraction=eff_long_frac,
                allow_wrap=False,
                meta_by_bucket=meta_by_bucket,
            )
        sched_prefix_summary = scheduled_prefix_stats(
            staged,
            out_dir,
            total_steps=planned_steps,
            batch_positions=eff_batch_pos,
            world_size=eff_world_size,
            max_seq_len=eff_max_seq,
            long_fraction=eff_long_frac,
            allow_wrap=False,
            meta_by_bucket=meta_by_bucket,
        )

    elapsed_s = time.perf_counter() - t0
    receipt = {
        "build_id": build_id,
        "tier": tier,
        "sft_profile": profile.name,
        "sft_profile_digest": profile.digest(),
        "seed": seed,
        "is_fixture": is_fixture,
        "include_long_buckets": include_long_buckets,
        "tokenizer_sha256": tok_sha,
        "reused": False,
        "elapsed_s": round(elapsed_s, 3),
        "cost_usd": round((elapsed_s / 3600.0) * CPU_USD_PER_HOUR, 4),
        "manifest_digest": hashlib.sha256(
            json.dumps(asdict(staged), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sft_scored_tokens_target": target_scored_req,
        "sft_scored_tokens_actual": tot_scored,
        "pref_pairs_target": target_pairs_total,
        "local_scored_share": round(staged.local_scored_tokens / float(tot_scored), 5) if tot_scored > 0 else 0.0,
        "local_record_share": (
            round(staged.local_records / float(staged.total_records), 5) if staged.total_records > 0 else 0.0
        ),
        "think_scored_tokens": staged.think_scored_tokens,
        "think_scored_share": round(staged.think_scored_tokens / float(tot_scored), 5) if tot_scored > 0 else 0.0,
        "python_scored_tokens": staged.python_scored_tokens,
        "concise_python_scored_tokens": staged.concise_python_scored_tokens,
        "concise_python_share": (
            round(staged.concise_python_scored_tokens / float(staged.python_scored_tokens), 5)
            if staged.python_scored_tokens > 0
            else 0.0
        ),
        "source_revisions": consumed_revs,
        "quarantine": quarantine_stats,
        "shortfalls": shortfalls,
        "scheduled_prefix": sched_prefix_summary,
    }
    _ = atomic_write_json(out_dir / "build_receipt.json", receipt)
    _ = publish_complete_marker(out_dir, verify=False)
    return staged, receipt


@app.function(
    image=_cpu_image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    secrets=[_hf_secret],
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def run_modal_cache_hf(  # noqa: PLR0914  # pragma: no cover - Modal remote HF mirror
    source_names: list[str] | None = None,
    force: bool = False,  # noqa: FBT001, FBT002
) -> dict[str, object]:
    """Mirror pinned post-training HF dataset shards onto `aro-data:/posttrain/hf_cache` once for offline builds."""
    _data_vol.reload()
    hf_hub = importlib.import_module("huggingface_hub")
    list_files_fn = cast("Callable[..., Sequence[str]]", hf_hub.list_repo_files)
    dl_fn = cast("Callable[..., str]", hf_hub.hf_hub_download)
    cache_root = Path(mt.REMOTE_DATA_MOUNT) / DEFAULT_HF_CACHE_RELPATH
    names = list(POSTTRAIN_SOURCES.keys()) if source_names is None else list(source_names)
    t_all = time.perf_counter()
    results: dict[str, dict[str, object]] = {}

    for name in names:
        spec = POSTTRAIN_SOURCES[name]
        src_dir = cache_root / spec.name / spec.hf_revision
        marker = src_dir / "COMPLETE.json"
        if marker.is_file() and not force:
            existing = cast("dict[str, object]", json.loads(marker.read_text(encoding="utf-8")))
            results[name] = {
                "cached": True,
                "reused": True,
                "format": existing.get("format"),
                "num_files": len(cast("list[object]", existing.get("files", []))),
            }
            print(f"[hf_cache] reuse {name} ({results[name]['num_files']} files)", flush=True)  # noqa: T201
            continue

        t0 = time.perf_counter()
        repo_files = list(list_files_fn(spec.hf_repo, repo_type="dataset", revision=spec.hf_revision))
        fmt, chosen = select_hf_source_files(spec, repo_files, max_shards=HF_CACHE_MAX_SHARDS.get(name))
        src_dir.mkdir(parents=True, exist_ok=True)

        def _download_one(rel_path: str, *, _spec: SourceSpec = spec, _dir: Path = src_dir) -> int:
            local_path = Path(
                dl_fn(
                    repo_id=_spec.hf_repo,
                    filename=rel_path,
                    repo_type="dataset",
                    revision=_spec.hf_revision,
                    local_dir=str(_dir),
                )
            )
            return local_path.stat().st_size

        with ThreadPoolExecutor(max_workers=4) as pool:
            sizes = list(pool.map(_download_one, chosen))

        total_bytes = sum(sizes)
        _ = atomic_write_json(
            marker,
            {
                "source": spec.name,
                "hf_repo": spec.hf_repo,
                "hf_config": spec.hf_config,
                "hf_split": spec.hf_split,
                "hf_revision": spec.hf_revision,
                "format": fmt,
                "files": chosen,
                "total_bytes": total_bytes,
            },
        )
        _data_vol.commit()
        elapsed = round(time.perf_counter() - t0, 2)
        results[name] = {
            "cached": True,
            "reused": False,
            "format": fmt,
            "num_files": len(chosen),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "elapsed_s": elapsed,
        }
        print(  # noqa: T201
            f"[hf_cache] cached {name}: {len(chosen)} {fmt} files, "
            + f"{results[name]['total_mb']} MiB in {elapsed}s",
            flush=True,
        )

    return {
        "cache_root": str(cache_root),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "sources": results,
    }


@app.function(
    image=_cpu_image,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    secrets=[_hf_secret],
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_build(  # noqa: PLR0913, PLR0917  # pragma: no cover - Modal remote entrypoint
    tier: BuildTier,
    build_id: str,
    tokenizer_relpath: str = "scaling_v5/sota_v5_21b/b01/tokenizer.json",
    firewall_relpath: str = DEFAULT_V5_FIREWALL_RELPATH,
    seed: int = 42,
    is_fixture: bool = False,  # noqa: FBT001, FBT002
    include_long_buckets: bool = False,  # noqa: FBT001, FBT002
    sft_scored_tokens: int | None = None,
    pref_pairs: int | None = None,
    local_seed_offset: int = 0,
    sft_profile: SftProfileName = "balanced",
) -> dict[str, object]:
    """Execute CPU-only post-training build on Modal with reload-before-check and two-phase commit -> reload -> verify -> complete."""
    _data_vol.reload()
    _runs_vol.reload()
    tok_path = Path(mt.REMOTE_DATA_MOUNT) / tokenizer_relpath
    fw_dir = Path(mt.REMOTE_DATA_MOUNT) / firewall_relpath
    hf_cache_dir = Path(mt.REMOTE_DATA_MOUNT) / DEFAULT_HF_CACHE_RELPATH
    runs_root = Path(mt.REMOTE_RUNS_MOUNT)

    def _commit_and_reload() -> None:
        _runs_vol.commit()
        _runs_vol.reload()

    manifest, receipt = build_posttrain_release(
        tier=tier,
        build_id=build_id,
        tokenizer_path=tok_path,
        out_root=runs_root,
        benchmark_firewall_dir=fw_dir,
        require_firewall=not is_fixture,
        seed=seed,
        local_seed_offset=local_seed_offset,
        is_fixture=is_fixture,
        include_long_buckets=include_long_buckets,
        hf_loader=_make_cached_hf_loader(hf_cache_dir),
        sft_scored_tokens=sft_scored_tokens,
        pref_pairs=pref_pairs,
        sft_profile=sft_profile,
        pre_publish_hook=_commit_and_reload,
    )
    _runs_vol.commit()
    return {"manifest": asdict(manifest), "receipt": receipt}


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917  # pragma: no cover - Modal local entrypoint
    tier: str = "standard",
    build_id: str = "pt01",
    tokenizer: str = "scaling_v5/sota_v5_21b/b01/tokenizer.json",
    firewall_dir: str = DEFAULT_V5_FIREWALL_RELPATH,
    seed: int = 42,
    fixture: bool = False,  # noqa: FBT001, FBT002
    include_long_buckets: bool = False,  # noqa: FBT001, FBT002
    sft_scored_tokens: int | None = None,
    pref_pairs: int | None = None,
    local_seed_offset: int = 0,
    sft_profile: str = "balanced",
    cache_hf: bool = False,  # noqa: FBT001, FBT002
    force_cache: bool = False,  # noqa: FBT001, FBT002
) -> None:
    """Trigger the CPU-only Modal post-training HF cache mirror and/or data build."""
    if cache_hf:
        cache_res = run_modal_cache_hf.remote(force=force_cache)
        print(json.dumps(cache_res, indent=2, sort_keys=True))  # noqa: T201
        return
    res = run_modal_build.remote(
        cast("BuildTier", tier),
        build_id,
        tokenizer,
        firewall_dir,
        seed,
        fixture,
        include_long_buckets,
        sft_scored_tokens,
        pref_pairs,
        local_seed_offset,
        cast("SftProfileName", sft_profile),
    )
    print(json.dumps(res, indent=2, sort_keys=True))  # noqa: T201
