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
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import modal

from aro.data.chat_format import (
    ChatConversation,
    ChatTurn,
    ToolCall,
    ToolResponse,
    adapt_openthoughts_row,
    adapt_smoltalk2_row,
    adapt_synth_apigen_row,
    render_training_record,
)
from aro.data.posttrain_data import (
    PostTrainBuildRecipe,
    PostTrainRow,
    build_shards,
    normalize_fingerprint,
    plan_bucket_schedule,
    publish_complete_marker,
    verify_build,
)
from aro.data.posttrain_sources import (
    POSTTRAIN_SOURCES,
    QuarantineCounter,
    SourceSpec,
    adapt_code,
    adapt_math,
    adapt_pair,
    build_validated_preference_pair,
)
from aro.data.posttrain_tasks import (
    make_code,
    make_grounded,
    make_math,
    make_tool_world,
    make_tool_world_reference_conversation,
    make_unique_math_panel,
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

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_data import PostTrainManifest
    from aro.data.posttrain_sources import PreferencePair

type BuildTier = Literal["lite", "standard", "max"]
type DatasetLoader = Callable[[SourceSpec], Iterable[Mapping[str, object]]]

# Modal 4 physical CPU cores ($0.04716/core-h) + 16 GiB RAM ($0.007992/GiB-h).
CPU_USD_PER_HOUR = 0.316512
MIN_PRODUCTION_UTILIZATION = 0.90
DEFAULT_V5_FIREWALL_RELPATH = "scaling_v5/sota_v5_21b/b01/firewall_bin"

PRODUCTION_TIER_REQUIREMENTS: dict[BuildTier, dict[str, int]] = {
    "lite": {
        "sft_positions": 16_777_216,
        "pref_pairs": 2_048,
        "required_bucket": 2048,
        "world_size": 1,
        "batch_positions": 65_536,
    },
    "standard": {
        "sft_positions": 67_108_864,
        "pref_pairs": 8_192,
        "required_bucket": 2048,
        "world_size": 4,
        "batch_positions": 65_536,
    },
    "max": {
        "sft_positions": 100_663_296,
        "pref_pairs": 12_288,
        "required_bucket": 8192,
        "world_size": 8,
        "batch_positions": 65_536,
    },
}
TARGET_SFT_DOMAIN_SHARES: dict[str, float] = {
    "chat": 0.25,
    "reasoning": 0.15,
    "math": 0.15,
    "code": 0.20,
    "tools": 0.15,
    "grounded": 0.10,
}
SFT_SHARE_TOLERANCE = 0.02
REQUIRED_PRODUCTION_DOMAINS: tuple[str, ...] = tuple(TARGET_SFT_DOMAIN_SHARES.keys())
MAX_PYTHON_CODE_SHARE = 0.40
MIN_CLOSED_TOOL_LOOP_SHARE = 0.75
MIN_LOCAL_PREF_SHARE = 0.20
_CODE_LANGS: tuple[str, ...] = ("python", "javascript", "typescript", "java", "cpp", "go", "rust", "sql")
_NON_PY_CODE_LANGS: tuple[str, ...] = ("javascript", "typescript", "java", "cpp", "go", "rust", "sql")
_GROUNDED_VARIANTS: tuple[Literal["normal", "swapped", "missing", "reordered"], ...] = (
    "normal",
    "swapped",
    "missing",
    "reordered",
)

# Per-domain HF source weights used for scored-token production SFT allocation (`POST_TRAINING.md` §3).
_DOMAIN_HF_SOURCE_WEIGHTS: dict[str, tuple[tuple[str, float], ...]] = {
    "chat": (
        ("smoltalk2_everyday", 0.10),
        ("smoltalk2_persona_if", 0.25),
        ("smoltalk2_magpie", 0.65),
    ),
    "reasoning": (
        ("openthoughts3", 0.50),
        ("smoltalk2_system_think", 0.25),
        ("smoltalk2_multiturn_think", 0.25),
    ),
    "math": (("openmathinstruct2", 0.85),),
    "code": (
        ("magicoder_oss", 0.25),
        ("opencodeinstruct", 0.20),
    ),
    "tools": (
        ("smoltalk2_hermes", 0.35),
        ("smoltalk2_smolagents", 0.35),
        ("synth_apigen", 0.15),
    ),
}

# Match exact eval seed namespaces from posttrain_worker.py so frozen exclusions cover both panels.
_DEV_EVAL_SEED_OFFSET = 5_000_000
_LOCKED_EVAL_SEED_OFFSET = 9_000_000

app = modal.App("aro-posttrain-build")
_cpu_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install("numpy", "tokenizers>=0.23.3,<1.0", "datasets", "pyarrow", "torch==2.16.0")
    .add_local_python_source("aro")
)
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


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
        for i in range(cases_per_domain):
            m = math_tasks[i]
            c = make_code(ns_base + 100_000 + seed * 10_000 + i, language="python", split=split)
            p_c = make_code(ns_base + 400_000 + seed * 10_000 + i, language="python", split=split)
            tasks_to_hash = [m, c, p_c]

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
                user_txt = "\n".join(x.content for x in tsk.prompt_turns if x.role == "user")
                if user_txt:
                    fps.add(normalize_fingerprint(user_txt))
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
        wrong_think = (
            chosen.think.replace(exp_ans, wrong_ans) if chosen.think is not None else None
        )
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
        w = make_tool_world(seed + 250_000 + sub_idx, turns=4, split="train")
        quote_tool = w.tools[-1]
        call_args: dict[str, JsonValue] = {"warehouse": w.backup_warehouse, "quantity": w.quantity}
        prompt_turns = (
            ChatTurn(
                role="system",
                content="Use the shipment tool and report the exact total cost and budget status as JSON.",
                tools=(quote_tool,),
            ),
            ChatTurn(
                role="user",
                content=(
                    f"Order {w.quantity} units of {w.sku} at {w.unit_price} credits/unit from warehouse "
                    f"{w.backup_warehouse}. Budget limit: {w.budget_limit} credits. "
                    'Reply with JSON {"total_cost": <int>, "within_budget": <bool>, "warehouse": <str>}.'
                ),
            ),
            ChatTurn(
                role="assistant",
                content="",
                tool_calls=(ToolCall(id="c0", name=quote_tool.name, arguments=call_args),),
            ),
            ChatTurn(
                role="tool",
                tool_responses=(
                    ToolResponse(
                        id="c0",
                        name=quote_tool.name,
                        content={
                            "warehouse": w.backup_warehouse,
                            "quantity": w.quantity,
                            "shipping_cost": w.quantity * w.shipping_per_unit,
                            "handling_fee": w.backup_handling_fee,
                        },
                    ),
                ),
            ),
        )
        chosen_json = json.dumps(
            {
                "total_cost": w.expected_final_total,
                "within_budget": w.within_budget,
                "warehouse": w.backup_warehouse,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        wrong_total = w.expected_final_total - max(1, w.backup_handling_fee)
        wrong_json = json.dumps(
            {
                "total_cost": wrong_total,
                "within_budget": not w.within_budget,
                "warehouse": w.primary_warehouse,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return build_validated_preference_pair(
            prompt_turns,
            ChatTurn(role="assistant", content=chosen_json),
            ChatTurn(role="assistant", content=wrong_json),
            source="local_verified_tools",
            score_gap=4.0,
            tok=tok,
            max_slot_len=pref_slot_len,
        )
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
    else:
        exp_val = int(str(g_task.private_key["answer"]))
        ev_ids = [str(x) for x in cast("list[object]", g_task.private_key["evidence_ids"])]
        wrong_json = json.dumps(
            {"answer": exp_val + 17 + (sub_idx % 29), "evidence_ids": ev_ids},
            separators=(",", ":"),
        )
    return build_validated_preference_pair(
        g_task.prompt_turns,
        chosen,
        ChatTurn(role="assistant", content=wrong_json),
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
        p_rendered_fp = hashlib.sha256(
            "\n---\n".join(f"{t.role}:{t.content}" for t in pair.prompt_turns).encode("utf-8")
        ).hexdigest()
        p_full_fp = normalize_fingerprint(
            "\n".join(t.content for t in (*pair.prompt_turns, pair.chosen_turn, pair.rejected_turn))
        )
        if p_fp in excl or p_rendered_fp in excl or p_full_fp in excl:
            continue
        if p_fp in sft_fps or p_fp in pair_fps or p_full_fp in pair_fps:
            continue
        if firewall is not None and not (
            passes_v5_firewall_and_holdout(pair.chosen_conversation, firewall)
            and passes_v5_firewall_and_holdout(pair.rejected_conversation, firewall)
        ):
            continue
        pair_fps.add(p_fp)
        pair_fps.add(p_full_fp)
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


def build_local_seed_rows(  # noqa: PLR0914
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
        t_task = t_world.to_task()
        t_conv = make_tool_world_reference_conversation(t_world)
        rows.append(
            PostTrainRow(
                t_task.task_id,
                t_task.group_id,
                "tools",
                "local_tools",
                t_conv,
            )
        )
    return rows


def _build_local_domain_topup_rows(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    domain: Literal["reasoning", "math", "code", "tools", "grounded"],
    target_scored_tokens: int,
    seed: int,
    max_bucket: int,
    use_long: bool,
    firewall: BenchmarkFirewall | None,
    excluded_fingerprints: frozenset[str],
    seen_sft_fps: set[str],
    prefer_non_python: bool = False,
) -> tuple[list[PostTrainRow], int]:
    """Generate accepted, deduplicated, packable local SFT rows for `domain` until hitting `target_scored_tokens`."""
    if target_scored_tokens <= 0:
        return [], 0
    rows: list[PostTrainRow] = []
    scored_acc = 0
    code_langs = _NON_PY_CODE_LANGS if prefer_non_python else _CODE_LANGS
    max_attempts = max(target_scored_tokens // 4, 256)
    seed_base = {
        "reasoning": 1_100_000,
        "math": 1_200_000,
        "code": 1_300_000,
        "tools": 1_400_000,
        "grounded": 1_500_000,
    }[domain]
    for idx in range(max_attempts):
        if scored_acc >= target_scored_tokens:
            break
        code_lang = ""
        if domain == "reasoning":
            tsk = make_math(seed + seed_base + idx, level=(idx % 3) + 1, request_think=True, split="train")
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_math"
        elif domain == "math":
            tsk = make_math(seed + seed_base + idx, level=(idx % 3) + 1, request_think=False, split="train")
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_math"
        elif domain == "code":
            code_lang = code_langs[idx % len(code_langs)]
            tsk = make_code(seed + seed_base + idx, language=code_lang, split="train")
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_code"
        elif domain == "tools":
            t_turns = (4, 6, 8)[idx % 3] if use_long else 4
            t_ctx = 3600 if (use_long and idx % 3 == 2) else 0
            w = make_tool_world(
                seed + seed_base + idx,
                turns=t_turns,
                split="train",
                tok=tok if t_ctx > 0 else None,
                context_budget=t_ctx,
            )
            t_task = w.to_task()
            conv = make_tool_world_reference_conversation(w)
            row_id, group_id, src = t_task.task_id, t_task.group_id, "local_tools"
        else:
            g_var = _GROUNDED_VARIANTS[idx % 4]
            budget = (256, 256, 4096, 7168)[(idx // 4) % 4] if use_long else 256
            tsk = make_grounded(seed + seed_base + idx, tok, budget, variant=g_var, split="train")
            conv = tsk.reference_conversation
            row_id, group_id, src = tsk.task_id, tsk.group_id, "local_grounded"
        if conv is None:
            continue
        user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
        full_fp = normalize_fingerprint(
            "\n".join(t.content for t in conv.turns if t.role in {"user", "assistant"})
        )
        if user_fp in excluded_fingerprints or full_fp in excluded_fingerprints or user_fp in seen_sft_fps:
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
        rows.append(
            PostTrainRow(
                row_id=row_id,
                group_id=group_id,
                domain=domain,
                source=src,
                conversation=conv,
                code_lang=code_lang,
                body_ids=rendered.record.body_ids,
                assistant_action_mask=rendered.assistant_action_mask,
            )
        )
        scored_acc += row_scored
    return rows, scored_acc


def _conv_text_chars(conv: ChatConversation) -> int:
    return sum(len(t.content) + (len(t.think) if t.think is not None else 0) for t in conv.turns)


def ingest_pinned_hf_sources(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    target_rows_per_source: Mapping[str, int] | None = None,
    target_scored_tokens_per_source: Mapping[str, int] | None = None,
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
) -> tuple[list[PostTrainRow], list[PreferencePair], dict[str, str], dict[str, dict[str, object]]]:
    """Stream pinned HF datasets (by row count or scored-token budget) and enforce 50/25/25 pref quotas."""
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

    chat_shortfall = 0
    for name, base_limit in source_limits.items():
        limit = base_limit + (chat_shortfall if use_scored_budget and name == "smoltalk2_magpie" else 0)
        if limit <= 0:
            continue
        spec = POSTTRAIN_SOURCES[name]
        counter = QuarantineCounter()
        kept = 0
        kept_scored = 0
        for idx, raw_row in enumerate(loader(spec)):
            if (kept_scored >= limit) if use_scored_budget else (kept >= limit):
                break
            conv: ChatConversation | None = None
            code_lang = ""
            if name == "smoltalk2_smolagents":
                conv = adapt_smoltalk2_row(
                    raw_row,
                    require_closed_tool_loop=True,
                    translate_smolagents_final_answer=True,
                )
            elif name.startswith("smoltalk2_"):
                conv = adapt_smoltalk2_row(raw_row)
            elif name == "openthoughts3":
                conv = adapt_openthoughts_row(raw_row)
            elif name == "synth_apigen":
                conv = adapt_synth_apigen_row(raw_row)
            elif name == "openmathinstruct2":
                conv = adapt_math(raw_row, for_rl=False, counter=counter)
            elif name in {"magicoder_oss", "opencodeinstruct"}:
                adapted = adapt_code(raw_row, source_name=name, counter=counter)
                if adapted is not None:
                    conv, code_lang = adapted
            if conv is None:
                if name not in {"openmathinstruct2", "magicoder_oss", "opencodeinstruct"}:
                    counter.reject("invalid_row")
                continue
            if max_sft_bucket is not None and _conv_text_chars(conv) > max_sft_bucket * 8:
                counter.reject("overlength")
                continue
            user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
            if user_fp in excl_fps or user_fp in sft_fps:
                counter.reject("excluded_or_duplicate")
                continue
            pre_body: tuple[int, ...] | None = None
            pre_mask: tuple[bool, ...] | None = None
            row_scored = 0
            if use_scored_budget or max_sft_bucket is not None:
                rendered = render_training_record(tok, conv)
                if max_sft_bucket is not None and len(rendered.record.body_ids) + 2 > max_sft_bucket + 1:
                    counter.reject("overlength")
                    continue
                row_scored = sum(1 for m in rendered.assistant_action_mask if m)
                if row_scored <= 0:
                    counter.reject("zero_scored_tokens")
                    continue
                pre_body = rendered.record.body_ids
                pre_mask = rendered.assistant_action_mask
            if not passes_v5_firewall_and_holdout(conv, firewall):
                counter.reject("firewall_or_holdout")
                continue
            if use_scored_budget or max_sft_bucket is not None:
                kept_scored += row_scored
            sft_fps.add(user_fp)
            # Preserve `"reasoning"` distinctly from `"chat"` (`POST_TRAINING.md` §3)!
            rows.append(
                PostTrainRow(
                    row_id=f"{name}:{idx}",
                    group_id=f"{name}:{idx}",
                    domain=spec.domain,
                    source=name,
                    conversation=conv,
                    code_lang=code_lang,
                    body_ids=pre_body,
                    assistant_action_mask=pre_mask,
                )
            )
            kept += 1
        if use_scored_budget and spec.domain == "chat" and name != "smoltalk2_magpie" and kept_scored < limit:
            chat_shortfall += limit - kept_scored
        if kept > 0:
            consumed_revs[name] = spec.hf_revision
        quarantine_stats[name] = {"accepted": kept, "rejected": dict(counter.reasons)}

    # Collect post-dedup packable survivors matching exact 50% UltraFeedback + 25% Orca shares (remaining 25% local).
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
        for raw_row in loader(spec):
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
            if p_fp in excl_fps or p_fp in sft_fps or p_fp in pair_fps:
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


def validate_production_release(  # noqa: PLR0912, PLR0913, PLR0914
    manifest: PostTrainManifest,
    *,
    tier: BuildTier,
    min_sft_positions: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    include_long_buckets: bool = False,
    enforce_domain_shares: bool = True,
    world_size: int | None = None,
    batch_positions: int | None = None,
) -> None:
    """Enforce production position volume, schedulable complete batches, 6-domain ±2pp shares, and preference mix."""
    reqs = PRODUCTION_TIER_REQUIREMENTS[tier]
    need_pos = reqs["sft_positions"] if min_sft_positions is None else min_sft_positions
    need_pairs = reqs["pref_pairs"] if min_pref_pairs is None else min_pref_pairs
    use_long = include_long_buckets or tier == "max"
    need_bucket = (
        8192 if use_long and required_bucket is None
        else (reqs["required_bucket"] if required_bucket is None else required_bucket)
    )

    total_pos = sum(b.total_positions for b in manifest.buckets.values())
    if total_pos < need_pos:
        raise ValueError(
            f"Production {tier!r} build has {total_pos} packed SFT positions < required {need_pos}"
        )
    if need_bucket not in manifest.buckets or manifest.buckets[need_bucket].num_windows == 0:
        raise ValueError(
            f"Production {tier!r} build missing occupied required SFT bucket L={need_bucket}"
        )
    if use_long and not any(
        b >= 4096 and st.num_windows > 0 for b, st in manifest.buckets.items()
    ):
        raise ValueError(f"Production {tier!r} build requires occupied >=4096 long SFT buckets")

    # Validate that the resolved non-wrapping distributed SFT schedule never runs out of complete batches!
    eff_batch_pos = (
        batch_positions
        if batch_positions is not None
        else min(reqs["batch_positions"], need_pos)
    )
    eff_world_size = (
        world_size
        if world_size is not None
        else (reqs["world_size"] if eff_batch_pos >= reqs["batch_positions"] else 1)
    )
    eff_steps = max(1, need_pos // eff_batch_pos)
    eff_max_seq = 8192 if use_long else 2048
    eff_long_frac = 0.125 if use_long else None
    _ = plan_bucket_schedule(
        manifest,
        total_steps=eff_steps,
        batch_positions=eff_batch_pos,
        world_size=eff_world_size,
        max_seq_len=eff_max_seq,
        long_fraction=eff_long_frac,
        allow_wrap=False,
    )

    if manifest.pref_pairs < need_pairs:
        raise ValueError(
            f"Production {tier!r} build has {manifest.pref_pairs} preference pairs < required {need_pairs}"
        )
    missing_domains = [
        d for d in REQUIRED_PRODUCTION_DOMAINS if manifest.domain_scored_tokens.get(d, 0) <= 0
    ]
    if missing_domains:
        raise ValueError(f"Production {tier!r} build missing scored tokens for domains: {missing_domains}")
    if enforce_domain_shares:
        total_scored = sum(manifest.domain_scored_tokens.get(d, 0) for d in REQUIRED_PRODUCTION_DOMAINS)
        if total_scored <= 0:
            raise ValueError(f"Production {tier!r} build has zero SFT scored tokens")
        bad_shares: list[str] = []
        for dom, target_share in TARGET_SFT_DOMAIN_SHARES.items():
            actual = manifest.domain_scored_tokens.get(dom, 0) / float(total_scored)
            if abs(actual - target_share) > SFT_SHARE_TOLERANCE + 1e-9:
                bad_shares.append(f"{dom}={actual:.3f} (target {target_share:.2f}±{SFT_SHARE_TOLERANCE:.2f})")
        if bad_shares:
            raise ValueError(
                f"Production {tier!r} build SFT scored-token shares outside ±2pp tolerance: {', '.join(bad_shares)}"
            )
    # Enforce Python <= 40% of code scored tokens when code language stats exist.
    code_tot = sum(manifest.code_lang_scored_tokens.values())
    if code_tot > 0:
        py_share = manifest.code_lang_scored_tokens.get("python", 0) / float(code_tot)
        if py_share > MAX_PYTHON_CODE_SHARE + 1e-6:
            raise ValueError(
                f"Production {tier!r} build Python code share {py_share:.3f} exceeds max {MAX_PYTHON_CODE_SHARE:.2f}"
            )
    # Enforce >= 75% closed tool loops out of tools scored tokens.
    if manifest.tools_total_scored_tokens > 0:
        closed_share = manifest.tools_closed_scored_tokens / float(manifest.tools_total_scored_tokens)
        if closed_share < MIN_CLOSED_TOOL_LOOP_SHARE - 1e-6:
            raise ValueError(
                f"Production {tier!r} build closed tool-loop share {closed_share:.3f} < required {MIN_CLOSED_TOOL_LOOP_SHARE:.2f}"
            )
    # Enforce locally verified preference pairs share (>= 20% of packed pairs across all local_verified_* domains).
    if manifest.pref_pairs > 0 and manifest.pref_source_counts:
        local_pref = sum(
            cnt for src, cnt in manifest.pref_source_counts.items() if src.startswith("local_verified_")
        )
        local_share = local_pref / float(manifest.pref_pairs)
        if local_share < MIN_LOCAL_PREF_SHARE - 1e-6:
            raise ValueError(
                f"Production {tier!r} build local verified preference share {local_share:.3f} < required {MIN_LOCAL_PREF_SHARE:.2f}"
            )


def _verify_reused_release(
    out_dir: Path,
    *,
    expected_tok_sha: str,
    tier: BuildTier,
    seed: int,
    is_fixture: bool,
) -> PostTrainManifest:
    verified = verify_build(out_dir, require_complete=True)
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
    if old_rec.get("tier") != tier or int(str(old_rec.get("seed", -1))) != seed:
        raise ValueError(
            f"Existing build {verified.build_id!r} has tier={old_rec.get('tier')!r}, "
            + f"seed={old_rec.get('seed')!r}; requested tier={tier!r}, seed={seed}"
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
    local_count_per_domain: int | None = None,
    is_fixture: bool = False,
    include_long_buckets: bool = False,
    hf_loader: DatasetLoader | None = None,
    hf_rows_per_source: Mapping[str, int] | None = None,
    min_sft_positions: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    eval_exclusion_cases: int | None = None,
    enforce_domain_shares: bool | None = None,
    pre_publish_hook: Callable[[], None] | None = None,
) -> tuple[PostTrainManifest, dict[str, object]]:
    """Build, verify staged shards, write `build_receipt.json`, and publish `COMPLETE.json` strictly LAST."""
    t0 = time.perf_counter()
    tok = load_verified_tokenizer(tokenizer_path)
    tok_sha = sha256_file(tokenizer_path)
    sub_dir = "fixtures" if is_fixture else "data"
    out_dir = out_root / "posttrain" / sub_dir / build_id
    if (out_dir / "COMPLETE.json").is_file():
        verified = _verify_reused_release(
            out_dir, expected_tok_sha=tok_sha, tier=tier, seed=seed, is_fixture=is_fixture
        )
        receipt: dict[str, object] = {
            "build_id": build_id,
            "tier": tier,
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

    use_long = tier == "max" or include_long_buckets
    buckets = (512, 1024, 2048, 4096, 8192) if use_long else (512, 1024, 2048)
    max_bucket = max(buckets)

    # Freeze complete dev and locked evaluation panels BEFORE building training shards!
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

    reqs = PRODUCTION_TIER_REQUIREMENTS[tier]
    need_pos = reqs["sft_positions"] if min_sft_positions is None else min_sft_positions
    target_pairs_total = reqs["pref_pairs"] if min_pref_pairs is None else min_pref_pairs
    use_scored_sft = not is_fixture and hf_rows_per_source is None and (hf_loader is not None or not extra_rows)

    local_rows = build_local_seed_rows(
        tok,
        tier=tier,
        seed=seed,
        count_per_domain=(0 if use_scored_sft and local_count_per_domain is None else local_count_per_domain),
        include_long_buckets=include_long_buckets,
    )
    if fw is not None:
        local_rows = [r for r in local_rows if passes_v5_firewall_and_holdout(r.conversation, fw)]
    filtered_extra_rows = (
        [r for r in extra_rows if passes_v5_firewall_and_holdout(r.conversation, fw)]
        if fw is not None
        else list(extra_rows)
    )
    sft_fps: set[str] = {
        normalize_fingerprint("\n".join(t.content for t in r.conversation.turns if t.role == "user"))
        for r in (*local_rows, *filtered_extra_rows)
    }

    consumed_revs: dict[str, str] = {}
    quarantine_stats: dict[str, dict[str, object]] = {}
    hf_rows: list[PostTrainRow] = []
    hf_pairs: list[PreferencePair] = []
    pair_fps: set[str] = set()
    topup_rows: list[PostTrainRow] = []

    if not is_fixture and (hf_loader is not None or not extra_rows):
        loader_fn = _load_hf_stream if hf_loader is None else hf_loader
        if use_scored_sft:
            eff_batch_pos = min(reqs["batch_positions"], need_pos)
            target_positions = need_pos + len(buckets) * eff_batch_pos
            target_total_scored = max(2_000, round(target_positions * 0.45))
            scored_targets: dict[str, int] = {}
            for dom, src_weights in _DOMAIN_HF_SOURCE_WEIGHTS.items():
                dom_budget = round(target_total_scored * TARGET_SFT_DOMAIN_SHARES[dom])
                for src_name, src_w in src_weights:
                    scored_targets[src_name] = max(1, round(dom_budget * src_w))
            hf_rows, hf_pairs, consumed_revs, quarantine_stats = ingest_pinned_hf_sources(
                tok,
                target_scored_tokens_per_source=scored_targets,
                max_sft_bucket=max_bucket,
                target_pref_pairs=target_pairs_total,
                firewall=fw,
                excluded_fingerprints=combined_exclusions,
                seen_sft_prompt_fps=sft_fps,
                seen_pair_fps=pair_fps,
                loader=loader_fn,
            )
            # Measure actual scored tokens per domain across local + HF + extra rows, then top up
            # local reasoning/math/code/tools/grounded to hit exact 25/15/15/20/15/10 scored-token shares!
            dom_scored: dict[str, int] = dict.fromkeys(REQUIRED_PRODUCTION_DOMAINS, 0)
            code_lang_toks: dict[str, int] = {}
            rendered_local: list[PostTrainRow] = []
            for r in (*local_rows, *filtered_extra_rows):
                row_item = r
                if row_item.body_ids is None or row_item.assistant_action_mask is None:
                    rec = render_training_record(tok, row_item.conversation)
                    row_item = PostTrainRow(
                        row_id=row_item.row_id,
                        group_id=row_item.group_id,
                        domain=row_item.domain,
                        source=row_item.source,
                        conversation=row_item.conversation,
                        code_lang=row_item.code_lang,
                        body_ids=rec.record.body_ids,
                        assistant_action_mask=rec.assistant_action_mask,
                    )
                rendered_local.append(row_item)
            local_rows = rendered_local[: len(local_rows)]
            filtered_extra_rows = rendered_local[len(local_rows) :]
            for r in (*local_rows, *hf_rows, *filtered_extra_rows):
                assert r.body_ids is not None and r.assistant_action_mask is not None  # noqa: S101, PT018
                if len(r.body_ids) + 2 > max_bucket + 1:
                    continue
                n_sc = sum(1 for m in r.assistant_action_mask if m)
                dom_scored[r.domain] = dom_scored.get(r.domain, 0) + n_sc
                if r.domain == "code" and r.code_lang:
                    code_lang_toks[r.code_lang] = code_lang_toks.get(r.code_lang, 0) + n_sc
            eff_total = (
                round(dom_scored["chat"] / TARGET_SFT_DOMAIN_SHARES["chat"])
                if dom_scored["chat"] > 0
                else target_total_scored
            )
            py_toks = code_lang_toks.get("python", 0)
            code_tot = sum(code_lang_toks.values())
            prefer_non_py = code_tot > 0 and (py_toks / float(code_tot)) > 0.32
            for dom_name in ("reasoning", "math", "code", "tools", "grounded"):
                need_dom = max(0, round(eff_total * TARGET_SFT_DOMAIN_SHARES[dom_name]) - dom_scored[dom_name])
                if need_dom > 0:
                    added, added_sc = _build_local_domain_topup_rows(
                        tok,
                        domain=dom_name,
                        target_scored_tokens=need_dom,
                        seed=seed,
                        max_bucket=max_bucket,
                        use_long=use_long,
                        firewall=fw,
                        excluded_fingerprints=combined_exclusions,
                        seen_sft_fps=sft_fps,
                        prefer_non_python=(dom_name == "code" and prefer_non_py),
                    )
                    topup_rows.extend(added)
                    dom_scored[dom_name] += added_sc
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
            )

    # Generate accepted, deduplicated, packable local preference pairs across math/code/tools/grounded
    # filling the exact remaining 25% quota after UltraFeedback (50%) and Orca (25%), then interleave!
    uf_orca_target = round(target_pairs_total * 0.50) + round(target_pairs_total * 0.25)
    local_pair_target = (
        max(1, target_pairs_total - uf_orca_target)
        if not is_fixture
        else (local_count_per_domain or 8)
    )
    local_pairs = build_local_preference_pairs(
        tok,
        target_pairs=local_pair_target,
        seed=seed,
        firewall=fw,
        excluded_fingerprints=combined_exclusions,
        seen_sft_prompt_fps=sft_fps,
        seen_pair_fps=pair_fps,
    )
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
    all_rows = [*local_rows, *hf_rows, *topup_rows, *filtered_extra_rows]
    all_pairs = interleave_preference_pairs([*hf_pairs, *local_pairs, *filtered_extra_pairs])

    recipe = PostTrainBuildRecipe(
        build_id=build_id,
        buckets=buckets,
        min_utilization=0.0 if is_fixture else MIN_PRODUCTION_UTILIZATION,
        seed=seed,
        firewall_fingerprints=combined_exclusions,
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
    if not is_fixture:
        check_shares = (
            (hf_rows_per_source is None) if enforce_domain_shares is None else enforce_domain_shares
        )
        validate_production_release(
            staged,
            tier=tier,
            min_sft_positions=min_sft_positions,
            min_pref_pairs=min_pref_pairs,
            required_bucket=required_bucket,
            include_long_buckets=include_long_buckets,
            enforce_domain_shares=check_shares,
        )
    elapsed_s = time.perf_counter() - t0
    receipt = {
        "build_id": build_id,
        "tier": tier,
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
        "source_revisions": consumed_revs,
        "quarantine": quarantine_stats,
    }
    _ = atomic_write_json(out_dir / "build_receipt.json", receipt)
    _ = publish_complete_marker(out_dir, verify=False)
    return staged, receipt


@app.function(
    image=_cpu_image,
    cpu=4.0,
    memory=16384,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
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
) -> dict[str, object]:
    """Execute CPU-only post-training build on Modal with reload-before-check and two-phase commit -> reload -> verify -> complete."""
    _runs_vol.reload()
    tok_path = Path(mt.REMOTE_DATA_MOUNT) / tokenizer_relpath
    fw_dir = Path(mt.REMOTE_DATA_MOUNT) / firewall_relpath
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
        is_fixture=is_fixture,
        include_long_buckets=include_long_buckets,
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
) -> None:
    """Trigger the CPU-only Modal post-training data build."""
    res = run_modal_build.remote(
        cast("BuildTier", tier),
        build_id,
        tokenizer,
        firewall_dir,
        seed,
        fixture,
        include_long_buckets,
    )
    print(json.dumps(res, indent=2, sort_keys=True))  # noqa: T201
