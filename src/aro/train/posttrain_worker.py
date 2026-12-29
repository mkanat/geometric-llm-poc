"""`torchrun` worker entry point for single-node multi-GPU ARO post-training stages (`POST_TRAINING.md` §7).

Supports all five stages (`calibrate`, `sft`, `pref`, `rl`, `eval`), enforces verified build
manifests & full 717M `c8` parent/baseline contracts, runs deadline-aware multi-bucket SFT/Pref
and globally stratified 50/25/25 short/4K/8K RL with split-partitioned zero-contamination tasks,
warms and persists real per-bucket/rollout/eval calibration receipts, distributes evaluation cases
across ranks when `world_size > 1`, and wires pinned public benchmark + matched raw/long-doc scoring.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, cast

import numpy as np
import torch

from aro.data.benchmark_registry import (
    DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH,
    stable_json_sha256,
)
from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    PAD_ID,
    ChatTurn,
    ToolCall,
    encode_literal,
    parse_assistant_turn_ids,
    render_generation_prefix,
)
from aro.data.posttrain_chat_eval import verify_chat_eval
from aro.data.posttrain_data import (
    index_sft_users,
    load_bucket_metas,
    normalize_fingerprint,
    plan_bucket_schedule,
    read_batch,
    read_pref_batch,
    read_pref_rows,
    read_verified_code_config,
    scheduled_prefix_stats,
    verify_build_with_sha,
    verify_exclusion_payload,
)
from aro.data.posttrain_developer import (
    DEBUG_CYCLE,
    WORKFLOW_CYCLE,
    make_developer_task,
    verify_developer_answer,
)
from aro.data.posttrain_eval_tasks import (
    PANEL_VERSION,
    generation_tasks,
    task_fingerprints,
)
from aro.data.posttrain_preferences import preference_generation_task, preference_panel
from aro.data.posttrain_ranking_eval import make_ranking_eval
from aro.data.posttrain_tasks import (
    advance,
    expected_next_call,
    make_broad_code,
    make_compositional_chat,
    make_grounded,
    make_math,
    make_python_tool_task,
    make_tool_world,
    make_word_problem,
    verify_compositional_chat,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    sha256_file,
    token_id_byte_table,
    token_utf8_byte_lengths,
)
from aro.geometry import prewarm_static_geometry_cache
from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.nn_utils import backward_loss, highest_precision_scope, module_device, seed_all
from aro.train.distributed import (
    CoalescedGradAllReducer,
    allreduce_any_bool_,
    allreduce_max_float,
    allreduce_sum_tensor_,
    barrier,
    broadcast_module_params,
)
from aro.train.distributed_worker import torchrun_process_group
from aro.train.modal_train import (
    portable_compile_cache_scope_for_tag,
    posttrain_compile_workload_tag,
)
from aro.train.posttrain_admission import (
    PRIVATE_TRIAL,
    V5_PATH,
    V5_SHA,
    reviewed_campaign,
    trial_exposure,
    trial_update_order,
    validate_worker_admission,
)
from aro.train.posttrain_assessment import Assessment, public_confirmation
from aro.train.posttrain_calibration import TRIAL_STEPS, SftCalibration, trial_summary
from aro.train.posttrain_config import (
    DEFAULT_EVAL_MAX_NEW_TOKENS,
    LOCKED_EVAL_CASES_PER_DOMAIN,
    MODAL_CPU_MEM_4C_16G_USD_PER_HOUR,
    RL_RECIPE_VERSION,
    TARGETED_SIMPO_BATCHES,
    calibration_probes_for_mode,
    eval_baseline_cache_index_relpath,
    eval_baseline_cache_version,
    gpu_hourly_rate_usd,
    sft_execution_policy,
    validate_v5_c8_parent_contract,
)
from aro.train.posttrain_eval import (
    CD2_DECODE_ROWS,
    DomainMetrics,
    EvalCase,
    EvalCaseResult,
    EvalPanel,
    StageEvalReport,
    VerificationVerdict,
    evaluate_stage,
    is_tools_chain_ok,
    promotion_report,
    summarize_cases,
    validate_eval_roster,
)
from aro.train.posttrain_eval_calibration import dev_timings, price_public_work
from aro.train.posttrain_execution import (
    check_sft_execution,
    evaluation_numerics,
    microbatch_budget,
    microbatch_rows,
    training_numerics,
)
from aro.train.posttrain_losses import PairLossConfig, PolicyLossConfig, masked_nll
from aro.train.posttrain_observability import action_domains, validate_sft_boundary
from aro.train.posttrain_probes import load_probe_panel
from aro.train.posttrain_retention import (
    freeze_retention_inputs,
    persist_retention,
    pinned_public_items,
    validate_retention,
)
from aro.train.posttrain_rewards import (
    check_tool_call,
    verify_grounded,
    verify_math,
    verify_tool_answer,
)
from aro.train.posttrain_rollouts import (
    PYTHON_TOOL_MAX_TURNS,
    PythonToolState,
    RolloutBatch,
    collect,
    shard_global_minibatches,
    step_python_tool_turn,
    step_tool_world_turn,
)
from aro.train.posttrain_runner import (
    OnlineRlConfig,
    ReferenceCacheHeader,
    ReferenceScoreCache,
    StageRunConfig,
    all_gather_objects,
    build_posttrain_optimizer,
    build_reference_score_cache,
    max_replay_ratio_error,
    preference_log_probs,
    preference_loss_terms,
    run_stage,
    step_update,
    train_online,
    verify_reference_cache,
)
from aro.train.posttrain_sandbox import (
    ModalSandboxBackend,
    SandboxInfraError,
    SandboxJob,
    SubprocessSandboxBackend,
    qualify_sandbox_backend,
    verify_one,
)
from aro.train.posttrain_transfer_run import run_panel
from aro.train.public_eval import CACHE_DIR as PUBLIC_EVAL_CACHE_DIR
from aro.train.public_eval import DEFAULT_TASKS as PUBLIC_EVAL_TASKS
from aro.train.public_eval import (
    ChoiceExample,
    LambadaExample,
    evaluate_choice_task,
    evaluate_lambada,
    evaluate_long_lm_texts,
    load_strict_fp32_master,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue, ParsedAssistantTurn
    from aro.data.posttrain_data import PostTrainManifest, SftUserIndex
    from aro.data.posttrain_preferences import Contrast
    from aro.data.posttrain_tasks import (
        ArithmeticDifficulty,
        GroundedRequest,
        Task,
        ToolWorldState,
    )
    from aro.models.aro_lm import AROLanguageModel
    from aro.train.distributed import DistributedContext
    from aro.train.posttrain_config import CalibrateForMode
    from aro.train.posttrain_eval import EvalDomain, StageName
    from aro.train.posttrain_losses import LossTerms, PrefLossMode
    from aro.train.posttrain_probes import ProbePanel
    from aro.train.posttrain_runner import OnlineRolloutMinibatch
    from aro.train.posttrain_sandbox import SandboxBackend, SandboxRawResult

RL_SEED_OFFSET = 1_000_000
POSTTRAIN_PUBLIC_EVAL_TASKS: tuple[str, ...] = (*PUBLIC_EVAL_TASKS, "boolq")
SANDBOX_USD_PER_HOUR = MODAL_CPU_MEM_4C_16G_USD_PER_HOUR / 4.0
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)


class _MeteredSandboxBackend:
    """Thread-safe wrapper accounting for actual wall time and USD spent in sandbox calls."""

    def __init__(self, inner: SandboxBackend) -> None:
        self._inner: SandboxBackend = inner
        self._lock: threading.Lock = threading.Lock()
        self.total_wall_s: float = 0.0
        self.calls: int = 0

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        t0 = time.perf_counter()
        try:
            return self._inner.run(payload_bytes, timeout_s=timeout_s)
        finally:
            dt = time.perf_counter() - t0
            with self._lock:
                self.total_wall_s += dt
                self.calls += 1


def _global_sandbox_spend_usd(
    metered: _MeteredSandboxBackend,
    ctx: DistributedContext,
    dev: torch.device,
) -> float:
    wall_t = torch.tensor([metered.total_wall_s], device=dev, dtype=torch.float64)
    _ = allreduce_sum_tensor_(wall_t, ctx)
    return round((float(wall_t[0].item()) / 3600.0) * SANDBOX_USD_PER_HOUR, 6)


@dataclass(frozen=True, slots=True)
class _PostTrainWorkerArgs:
    spec: Path
    data_root: Path
    output_root: Path
    result_out: Path
    device_type: str


def _parse_args(argv: list[str] | None = None) -> _PostTrainWorkerArgs:
    parser = argparse.ArgumentParser(description="Multi-GPU torchrun worker for ARO post-training")
    _ = parser.add_argument("--spec", type=Path, required=True)
    _ = parser.add_argument("--data-root", type=Path, required=True)
    _ = parser.add_argument("--output-root", type=Path, required=True)
    _ = parser.add_argument("--result-out", type=Path, required=True)
    _ = parser.add_argument("--device-type", choices=("auto", "cuda", "cpu"), default="auto")
    ns = cast("dict[str, object]", vars(parser.parse_args(argv)))
    return _PostTrainWorkerArgs(
        spec=cast("Path", ns["spec"]),
        data_root=cast("Path", ns["data_root"]),
        output_root=cast("Path", ns["output_root"]),
        result_out=cast("Path", ns["result_out"]),
        device_type=str(ns["device_type"]),
    )


def _resolve_path(raw: str, base_root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else base_root / p


def _deadline_unix_from_payload(payload: dict[str, object]) -> float | None:
    if payload.get("stop_deadline_unix") is not None:
        return float(str(payload["stop_deadline_unix"]))
    return None


def _expected_corpus_hash(payload: dict[str, object], tok_path: Path | None, *, enforce_c8: bool) -> str | None:
    if payload.get("expected_corpus_manifest_hash"):
        return str(payload["expected_corpus_manifest_hash"])
    if enforce_c8 and tok_path is not None:
        man_path = tok_path.parent / "manifest.json"
        if man_path.is_file():
            raw = cast("dict[str, object]", json.loads(man_path.read_text(encoding="utf-8")))
            return str(raw["manifest_root_sha256"])
    return None


def _validate_checkpoint_lineage(  # noqa: PLR0913
    model: AROLanguageModel,
    meta: dict[str, object],
    *,
    enforce_c8: bool,
    expected_max_seq_len: int | None,
    expected_tok_sha: str,
    expected_corpus_sha: str | None,
    required_milestone: Literal["21b", "long_extension"] | None = None,
    label: str = "Parent checkpoint",
) -> tuple[str, str]:
    ckpt_tok_sha = str(meta.get("checkpoint_tokenizer_sha256") or "")
    ckpt_corpus_sha = str(meta.get("checkpoint_corpus_manifest_hash") or "")
    summary_raw = meta.get("summary")
    parent_summary = cast("dict[str, object]", summary_raw) if isinstance(summary_raw, dict) else None

    if enforce_c8:
        validate_v5_c8_parent_contract(
            asdict(model.cfg),
            num_params=int(str(meta["parameters"])),
            expected_max_seq_len=expected_max_seq_len,
            parent_summary=parent_summary,
            expected_corpus_manifest_hash=expected_corpus_sha,
            expected_tokenizer_sha256=expected_tok_sha or None,
            required_milestone=required_milestone,
        )
        if not ckpt_tok_sha or not ckpt_corpus_sha:
            raise ValueError(
                f"Production {label.lower()} missing required tokenizer_hash or corpus_manifest_hash lineage"
            )
    elif model.cfg.eod_token_id != EOD_ID:
        raise ValueError(
            f"{label} eod_token_id={model.cfg.eod_token_id} != required {EOD_ID}"
        )

    if not enforce_c8:
        if expected_tok_sha and ckpt_tok_sha and ckpt_tok_sha != expected_tok_sha:
            raise ValueError(
                f"{label} tokenizer_sha256={ckpt_tok_sha[:12]} != requested {expected_tok_sha[:12]}"
            )
        if expected_corpus_sha and ckpt_corpus_sha and ckpt_corpus_sha != expected_corpus_sha:
            raise ValueError(
                f"{label} corpus_manifest_hash={ckpt_corpus_sha[:12]} != required {expected_corpus_sha[:12]}"
            )
    return ckpt_tok_sha, ckpt_corpus_sha


def _validate_parent_and_build(
    payload: dict[str, object],
    model: AROLanguageModel,
    meta: dict[str, object],
    data_root: Path,
) -> tuple[Path | None, PostTrainManifest | None, Path | None, str, str, str]:
    enforce_c8 = bool(payload.get("enforce_c8_contract", True))
    expected_max_seq = (
        None
        if payload.get("expected_max_seq_len") is None
        else int(str(payload["expected_max_seq_len"]))
    )
    tok_path: Path | None = None
    tok_sha = ""
    if payload.get("tokenizer_path"):
        tok_path = _resolve_path(str(payload["tokenizer_path"]), data_root)
        tok_sha = sha256_file(tok_path)

    expected_corpus_sha = _expected_corpus_hash(payload, tok_path, enforce_c8=enforce_c8)
    req_milestone_raw = payload.get("required_milestone")
    req_milestone = cast(
        "Literal['21b', 'long_extension'] | None",
        None if req_milestone_raw is None else str(req_milestone_raw),
    )
    ckpt_tok_sha, ckpt_corpus_sha = _validate_checkpoint_lineage(
        model,
        meta,
        enforce_c8=enforce_c8,
        expected_max_seq_len=expected_max_seq,
        expected_tok_sha=tok_sha,
        expected_corpus_sha=expected_corpus_sha,
        required_milestone=req_milestone,
    )

    build_rel = payload.get("build_relpath")
    expected_config = payload.get("tested_code_config_sha256")
    if not build_rel:
        if payload.get("release_manifest_sha256") is not None:
            raise ValueError("A release is required to verify the pinned manifest")
        if expected_config is not None:
            raise ValueError("A release is required to verify imported Python test coverage")
        return None, None, tok_path, tok_sha or ckpt_tok_sha, ckpt_corpus_sha, ""
    build_dir = _resolve_path(str(build_rel), data_root)
    # Fast digest + publication receipt check on workers (structural masks verified at immutable publication!).
    manifest, manifest_sha = verify_build_with_sha(build_dir, require_complete=True, verify_masks=False)
    if payload.get("release_manifest_sha256") is not None and (
        manifest_sha != payload["release_manifest_sha256"] or manifest.build_id != build_dir.name
    ):
        raise ValueError(f"Release {build_dir.name!r} does not match the pinned manifest")
    if expected_config is not None:
        if manifest.seed != int(str(payload.get("seed", 42))):
            raise ValueError(f"Release seed {manifest.seed} differs from the campaign seed")
        if manifest.build_id != build_dir.name or read_verified_code_config(build_dir, manifest) != expected_config:
            raise ValueError("Worker cannot verify the release's imported Python test coverage")
    width = payload.get("pref_slot_positions")
    if width is not None and manifest.pref_pairs and int(str(width)) != manifest.pref_slot_len:
        raise ValueError(f"pref_slot_positions={width} != release width {manifest.pref_slot_len}")
    if manifest.is_fixture and not payload.get("allow_fixture"):
        raise ValueError(f"Refusing fixture build {manifest.build_id!r} without allow_fixture=True")
    if tok_sha and manifest.tokenizer_sha256 != tok_sha:
        raise ValueError(
            f"Build manifest tokenizer_sha256={manifest.tokenizer_sha256[:12]} != expected {tok_sha[:12]}"
        )
    if ckpt_tok_sha and manifest.tokenizer_sha256 != ckpt_tok_sha:
        raise ValueError(
            f"Build manifest tokenizer_sha256={manifest.tokenizer_sha256[:12]} != checkpoint {ckpt_tok_sha[:12]}"
        )
    return build_dir, manifest, tok_path, tok_sha or manifest.tokenizer_sha256, ckpt_corpus_sha, manifest_sha


def _merge_dpo_ref_shards(
    header: ReferenceCacheHeader,
    pref_pairs: int,
    shards: Sequence[tuple[list[int], ReferenceScoreCache]],
) -> ReferenceScoreCache:
    c_sums = [0.0] * pref_pairs
    c_cnts = [0] * pref_pairs
    r_sums = [0.0] * pref_pairs
    r_cnts = [0] * pref_pairs
    for idxs, shard in shards:
        for j, pair_idx in enumerate(idxs):
            c_sums[pair_idx] = shard.chosen_sums[j]
            c_cnts[pair_idx] = shard.chosen_counts[j]
            r_sums[pair_idx] = shard.rejected_sums[j]
            r_cnts[pair_idx] = shard.rejected_counts[j]
    return ReferenceScoreCache(
        header=header,
        chosen_sums=tuple(c_sums),
        chosen_counts=tuple(c_cnts),
        rejected_sums=tuple(r_sums),
        rejected_counts=tuple(r_cnts),
    )


def _load_dpo_cache(
    path: Path,
    header: ReferenceCacheHeader,
    manifest: PostTrainManifest,
    build_dir: Path,
) -> ReferenceScoreCache:
    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    if raw.get("header") != asdict(header):
        raise ValueError("Stale DPO reference header or reduction")

    def _values(key: str) -> list[object]:
        values = raw.get(key)
        if not isinstance(values, list) or len(cast("list[object]", values)) != manifest.pref_pairs:
            raise ValueError(f"Invalid DPO cache cardinality for {key}")
        return cast("list[object]", values)

    cache = ReferenceScoreCache(
        header=header,
        chosen_sums=tuple(float(str(x)) for x in _values("chosen_sums")),
        chosen_counts=tuple(int(str(x)) for x in _values("chosen_counts")),
        rejected_sums=tuple(float(str(x)) for x in _values("rejected_sums")),
        rejected_counts=tuple(int(str(x)) for x in _values("rejected_counts")),
    )
    verify_reference_cache(cache)
    if cache.digest() != raw.get("sha256"):
        raise ValueError("Corrupt DPO cache digest")
    for start in range(0, manifest.pref_pairs, 256):
        end = min(start + 256, manifest.pref_pairs)
        _, _, cm, rm = read_pref_rows(build_dir, range(start, end), slot_len=manifest.pref_slot_len)
        if not torch.equal(cm.sum(-1), torch.tensor(cache.chosen_counts[start:end])) or not torch.equal(
            rm.sum(-1), torch.tensor(cache.rejected_counts[start:end])
        ):
            raise ValueError("DPO reference counts disagree with packed masks")
    return cache


def _build_or_load_dpo_ref_cache(  # noqa: PLR0913
    model: AROLanguageModel,
    build_dir: Path,
    manifest: PostTrainManifest,
    *,
    parent_sha256: str,
    chunk_size: int,
    attempt_dir: Path,
    ctx: DistributedContext,
    dev: torch.device,
    micro_pairs: int,
    local_pairs: int,
) -> ReferenceScoreCache:
    pairs_key = stable_json_sha256((
        "dpo-v2", chunk_size, micro_pairs, local_pairs, manifest.pref_pairs, manifest.pref_slot_len, manifest.pref_meta_sha256,
        manifest.pref_ids_sha256, manifest.pref_chosen_mask_sha256, manifest.pref_rejected_mask_sha256,
    ))
    header = ReferenceCacheHeader(
        sft_sha256=parent_sha256,
        tokenizer_sha256=manifest.tokenizer_sha256,
        pairs_sha256=pairs_key,
    )
    cache_path = attempt_dir / f"dpo_ref_cache_{header.digest()[:12]}.json"
    if cache_path.is_file():
        return _load_dpo_cache(cache_path, header, manifest, build_dir)

    # Match the policy microbatch shapes, including short final microbatches.
    local_indices = [i for i in range(manifest.pref_pairs) if (i // local_pairs) % ctx.world_size == ctx.rank]
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if local_indices:
        px, py, cm, rm = read_pref_rows(build_dir, local_indices, slot_len=manifest.pref_slot_len)
        for start in range(0, len(local_indices), local_pairs):
            end = min(start + local_pairs, len(local_indices))
            for off in range(start, end, micro_pairs):
                rows = slice(off, min(off + micro_pairs, end))
                batches.append((px[rows].to(dev), py[rows].to(dev), cm[rows].to(dev), rm[rows].to(dev)))
    local_cache = build_reference_score_cache(model, batches, header, chunk_size=chunk_size)
    cache = _merge_dpo_ref_shards(
        header, manifest.pref_pairs, all_gather_objects((local_indices, local_cache), ctx)
    )
    verify_reference_cache(cache)
    if ctx.is_primary:
        _ = atomic_write_json(cache_path, {**asdict(cache), "sha256": cache.digest()})
    barrier(ctx)
    return cache


_CUDA_DEFAULT_CHUNK_SIZE = 2_048


@contextmanager
def _posttrain_compile_scope(  # noqa: PLR0913
    model: AROLanguageModel,
    *,
    stage: str,
    bucket_lens: Sequence[int],
    dev: torch.device,
    payload: dict[str, object],
    output_root: Path,
    is_primary: bool,
) -> Generator[None]:
    """Restore/save portable Inductor cache, prewarm geometry, compile backbone layers, and enter CUDA train ctx."""
    use_compile = dev.type == "cuda"
    mode = str(payload.get("sft_fp8", "off"))
    fp8 = mode == "safe"
    checked = stage == "sft" or (stage == "pref" and payload.get("compact_simpo") is True)
    policy = sft_execution_policy(mode) if checked else ""
    if checked:
        if payload.get("sft_execution", policy) != policy:
            raise ValueError("SFT execution policy does not match this worker")
        model.cfg = replace(model.cfg, readout_gap_version=2)
        _ = model.train()
    uniq_lens = sorted(set(bucket_lens))
    max_len = max(uniq_lens, default=model.cfg.max_seq_len)
    mb_tokens = microbatch_budget(max_len)
    workload = f"{stage}_{policy}" if checked else stage
    if stage == "sft" and payload.get("campaign_attempt"):
        workload += "_" + str(payload["approval_sha256"])
    tag = posttrain_compile_workload_tag(
        workload,
        asdict(model.cfg),
        dtype=str(model.token_emb.dtype),
        fp8=fp8,
        bucket_lens=uniq_lens,
        microbatch_tokens=mb_tokens,
    )
    with training_numerics(dev, fp8=fp8), portable_compile_cache_scope_for_tag(
        tag,
        use_compile=use_compile,
        output_root=output_root,
        dev=dev,
        save_on_miss=is_primary,
    ):
        if use_compile:
            for b_len in uniq_lens:
                prewarm_static_geometry_cache(b_len, dev, model.token_emb.dtype)
            model.compile_backbone_layers()
            if checked:
                check_sft_execution(model, policy)
        yield


def _default_chunk_size(dev: torch.device) -> int:
    return _CUDA_DEFAULT_CHUNK_SIZE if dev.type == "cuda" else 256


def _hourly_rate_from_payload(payload: dict[str, object], world_size: int, device_type: str) -> float:
    if device_type == "cpu":
        return 0.0
    gpu_spec = str(payload.get("gpu", "H100!"))
    return gpu_hourly_rate_usd(gpu_spec) * world_size


def _verified_probe_panel(tok_path: Path | None, tokenizer_sha256: str, expected: object) -> ProbePanel:
    if tok_path is None:
        raise ValueError("SFT requires the verified diagnostic panel and tokenizer")
    panel = load_probe_panel(tok_path.parent / "eval" / "dev.bin", tok_path.parent / "token_byte_lengths.bin", tokenizer_sha256)
    if panel.digest() != expected:
        raise ValueError("Frozen SFT diagnostic panel differs from the approved identity")
    return panel


def _sft_step_plan(schedule: Sequence[tuple[int, int]], *, repeat: bool) -> list[tuple[int, int, int]]:
    """Resolve absolute step indices once so every rank and restart reads the same complete batches."""
    seen_bucket_steps: dict[int, int] = {}
    step_plan: list[tuple[int, int, int]] = []
    for b_len, local_windows in schedule:
        b_step = seen_bucket_steps.get(b_len, 0)
        step_plan.append((b_len, local_windows, b_step))
        seen_bucket_steps[b_len] = b_step + 1
    if repeat:
        step_plan = [step_plan[i] for i in trial_update_order(len(schedule))]
    return step_plan


def _run_sft_stage(  # noqa: PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    build_dir: Path,
    manifest: PostTrainManifest,
    manifest_sha256: str,
    parent_sha256: str,
    tokenizer_sha256: str,
    tok_path: Path | None,
    corpus_sha256: str,
    attempt_dir: Path,
    output_root: Path,
    resume_from: Path | None,
    stop_deadline_unix: float | None,
    device_type: str,
    trial: SftCalibration | None = None,
) -> dict[str, object]:
    dev = module_device(model)
    total_steps = int(str(payload["total_steps"]))
    seg_end_raw = payload.get("segment_end_step")
    seg_end = None if seg_end_raw is None else int(str(seg_end_raw))
    batch_positions = int(str(payload.get("batch_positions", 65_536)))
    long_frac_raw = payload.get("long_sft_fraction")
    long_frac = None if long_frac_raw is None else float(str(long_frac_raw))
    allow_wrap = bool(payload.get("allow_fixture"))
    repeat = manifest.build_id == PRIVATE_TRIAL
    if repeat and (allow_wrap or total_steps % 2 or not payload.get("campaign_attempt")):
        raise ValueError("Invalid CD2 private two-pass schedule")
    unique_steps = total_steps // 2 if repeat else total_steps
    schedule = plan_bucket_schedule(
        manifest,
        total_steps=unique_steps,
        batch_positions=batch_positions,
        world_size=ctx.world_size,
        max_seq_len=model.cfg.max_seq_len,
        long_fraction=long_frac,
        allow_wrap=allow_wrap,
    )
    track_sft = not manifest.is_fixture
    probe_panel = (
        _verified_probe_panel(tok_path, tokenizer_sha256, payload.get("sft_probe_sha256"))
        if track_sft else None
    )
    metadata = load_bucket_metas(build_dir, sorted({b for b, _ in schedule})) if track_sft else None
    step_plan = _sft_step_plan(schedule, repeat=repeat)

    def _batch_fn(step: int) -> list[object]:
        b_len, local_windows, b_step = step_plan[step]
        micro_windows = microbatch_rows(b_len, local_windows, dev)
        b = read_batch(
            build_dir,
            b_step,
            ctx.rank,
            world_size=ctx.world_size,
            bucket_len=b_len,
            local_batch=local_windows,
            allow_wrap=allow_wrap,
        )
        mbs: list[object] = []
        for off in range(0, local_windows, micro_windows):
            end = min(local_windows, off + micro_windows)
            tensors = (b.x[off:end], b.y[off:end], b.mask[off:end])
            if metadata is None:
                mbs.append(tensors)
            else:
                base = local_windows * (ctx.world_size * b_step + ctx.rank)
                labels = action_domains(tensors[1], tensors[2], metadata[b_len][base + off:base + end])
                mbs.append((*tensors, labels))
        return mbs

    run_cfg = StageRunConfig(
        stage="sft",
        resume_pointer_sha256=(
            str(payload["resume_pointer_sha256"]) if payload.get("campaign_attempt") and resume_from is not None else None
        ),
        execution_policy=sft_execution_policy(str(payload.get("sft_fp8", "off"))),
        total_steps=total_steps,
        segment_end_step=seg_end if trial is None else TRIAL_STEPS,
        peak_lr=float(str(payload["peak_lr"])),
        emb_lr_scale=float(str(payload.get("emb_lr_scale", 1.0))),
        radial_lr_scale=float(str(payload.get("radial_lr_scale", 1.0))),
        res_alpha_lr_scale=float(str(payload.get("res_alpha_lr_scale", 1.0))),
        role_pairs_lr_scale=float(str(payload.get("role_pairs_lr_scale", 1.0))),
        save_every=0 if track_sft else int(str(payload.get("save_every", 0))),
        chunk_size=_default_chunk_size(dev),
        parent_sha256=parent_sha256,
        input_sha256=manifest_sha256,
        lineage_sha256=str(payload.get("lineage_sha256", "")),
        tokenizer_sha256=tokenizer_sha256,
        corpus_sha256=corpus_sha256,
        stop_deadline_unix=stop_deadline_unix,
        checkpoint_interval_s=float(str(payload.get("checkpoint_interval_s", 600.0))),
        hourly_usd_rate=_hourly_rate_from_payload(payload, ctx.world_size, device_type),
    )
    with _posttrain_compile_scope(
        model,
        stage="sft",
        bucket_lens=[b_len for b_len, _ in schedule],
        dev=dev,
        payload=payload,
        output_root=output_root,
        is_primary=ctx.is_primary,
    ):
        res = run_stage(
            model,
            run_cfg,
            ctx,
            _batch_fn,
            attempt_dir=attempt_dir,
            resume_from=resume_from,
            runs_root=output_root,
            probe_panel=probe_panel, trial=trial,
        )
    if (
        payload.get("sft_scored_tokens") is not None
        and not allow_wrap
        and res.steps_completed >= total_steps
        and res.scored_tokens < int(str(payload["sft_scored_tokens"]))
    ):
        raise ValueError(
            f"SFT undertrained scored-token target: realized={res.scored_tokens} "
            + f"< requested={int(str(payload['sft_scored_tokens']))}"
        )
    out = asdict(res)
    out["sft_execution"] = run_cfg.execution_policy
    if trial is not None:
        if (
            res.stopped_early_reason or res.steps_completed != TRIAL_STEPS or res.skipped_steps
            or res.consumed_tokens != TRIAL_STEPS * 65_536 or res.scored_tokens <= 0
        ):
            raise ValueError("Failed or partial CD2 SFT calibration")
        rank_evidence = trial.evidence()
        rank_evidence.update({
            "rank": ctx.rank,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(dev),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(dev),
            "device_bytes": torch.cuda.mem_get_info(dev)[1],
        })
        ranks = all_gather_objects(rank_evidence, ctx)
        if ctx.is_primary:
            path = attempt_dir / f"resume_step_{TRIAL_STEPS:06d}.pt"
            out.update(trial_summary(path, ranks))
        for key in ("last_boundary_path", "final_infer_checkpoint_path", "final_infer_sha256"):
            del out[key]
        return out
    if (
        total_steps > 0
        and ctx.is_primary
        and res.steps_completed >= total_steps
    ):
        prefix = scheduled_prefix_stats(
            manifest,
            build_dir,
            total_steps=unique_steps,
            batch_positions=batch_positions,
            world_size=ctx.world_size,
            max_seq_len=model.cfg.max_seq_len,
            long_fraction=long_frac,
            allow_wrap=allow_wrap,
            schedule=schedule,
            meta_by_bucket=metadata,
        )
        if repeat:
            prefix = trial_exposure(prefix)
        if track_sft:
            if not (res.last_boundary_path and res.final_infer_sha256):
                raise ValueError("Missing final SFT boundary or inference hash")
            receipt = validate_sft_boundary(Path(res.last_boundary_path), final=True)
            if res.final_infer_sha256 != receipt["inference_sha256"]:
                raise ValueError("SFT inference readback differs from the worker result")
            out["telemetry_segment_id"] = receipt["segment_id"]
            out["telemetry_sha256"] = sha256_file(attempt_dir / "telemetry.json")
            if (
                prefix["total_scored_tokens"] != res.scored_tokens
                or prefix["total_packed_positions"] != res.consumed_tokens
                or res.skipped_steps != 0
            ):
                raise ValueError("SFT completion does not reconcile with scheduled prefix or saved boundary")
        out["scheduled_prefix_stats"] = prefix
    return out


type PreferenceBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]


def _compact_simpo_batches(batch: PreferenceBatch) -> list[PreferenceBatch]:
    """Keep causal prefixes, labels, positions, and pair order. Only trailing PAD can be omitted."""
    px, py, chosen, rejected, indices = batch
    if px.shape != (32, 2048) or len(indices) != 32 or any(t.shape != px.shape for t in (py, chosen, rejected)):
        raise ValueError("Expected 32 targeted pairs in 2048-position slots")
    offset = 0
    batches: list[PreferenceBatch] = []
    for count, width in TARGETED_SIMPO_BATCHES:
        rows = slice(offset, offset + count)
        if (chosen[rows, width:] | rejected[rows, width:] | (py[rows, width:] != PAD_ID)).any().item():
            raise ValueError("Targeted SimPO batch would truncate a non-padding token or scored label")
        batches.append((
            px[rows, :width].contiguous(), py[rows, :width].contiguous(),
            chosen[rows, :width].contiguous(), rejected[rows, :width].contiguous(), indices[rows],
        ))
        offset += count
    return batches


def _run_pref_stage(  # noqa: PLR0913
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    build_dir: Path,
    tok_path: Path | None,
    manifest: PostTrainManifest,
    manifest_sha256: str,
    parent_sha256: str,
    tokenizer_sha256: str,
    corpus_sha256: str,
    attempt_dir: Path,
    output_root: Path,
    resume_from: Path | None,
    dev: torch.device,
    stop_deadline_unix: float | None,
    device_type: str,
) -> dict[str, object]:
    if manifest.pref_pairs <= 0:
        raise ValueError(f"Build {manifest.build_id!r} contains 0 preference pairs")
    total_steps = int(str(payload["total_steps"]))
    seg_end_raw = payload.get("segment_end_step")
    seg_end = None if seg_end_raw is None else int(str(seg_end_raw))
    batch_pairs = int(str(payload.get("batch_pairs", 32)))
    if batch_pairs <= 0 or batch_pairs % ctx.world_size != 0:
        raise ValueError(f"batch_pairs={batch_pairs} must be a positive multiple of world_size={ctx.world_size}")
    local_pairs = batch_pairs // ctx.world_size
    micro_pairs = microbatch_rows(manifest.pref_slot_len, local_pairs, dev)
    pref_mode = cast("PrefLossMode", str(payload.get("pref_mode", "simpo")))
    compact = payload.get("compact_simpo") is True
    if compact and (pref_mode != "simpo" or ctx.world_size != 1 or local_pairs != 32):
        raise ValueError("Compact batches require single-rank SimPO with 32 pairs")
    chunk_size = _default_chunk_size(dev)
    allow_wrap = bool(payload.get("allow_fixture"))

    ref_cache: ReferenceScoreCache | None = None

    def _batch_fn(step: int) -> list[object]:
        px, py, cm, rm, wrapped_idxs = read_pref_batch(
            build_dir,
            step,
            ctx.rank,
            world_size=ctx.world_size,
            slot_len=manifest.pref_slot_len,
            local_pairs=local_pairs,
            allow_wrap=allow_wrap,
        )
        if compact:
            return list(_compact_simpo_batches((px, py, cm, rm, wrapped_idxs)))
        mbs: list[object] = []
        for off in range(0, local_pairs, micro_pairs):
            end = min(local_pairs, off + micro_pairs)
            mbs.append((px[off:end], py[off:end], cm[off:end], rm[off:end], wrapped_idxs[off:end]))
        return mbs

    run_cfg = StageRunConfig(
        stage="pref",
        execution_policy=sft_execution_policy(str(payload.get("sft_fp8", "off"))) if compact else "",
        total_steps=total_steps,
        segment_end_step=seg_end,
        peak_lr=float(str(payload["peak_lr"])),
        emb_lr_scale=float(str(payload.get("emb_lr_scale", 1.0))),
        radial_lr_scale=float(str(payload.get("radial_lr_scale", 1.0))),
        res_alpha_lr_scale=float(str(payload.get("res_alpha_lr_scale", 1.0))),
        role_pairs_lr_scale=float(str(payload.get("role_pairs_lr_scale", 1.0))),
        save_every=int(str(payload.get("save_every", 0))),
        chunk_size=chunk_size,
        parent_sha256=parent_sha256,
        input_sha256=manifest_sha256,
        lineage_sha256=str(payload.get("lineage_sha256", "")),
        tokenizer_sha256=tokenizer_sha256,
        corpus_sha256=corpus_sha256,
        pair_cfg=PairLossConfig(mode=pref_mode),
        stop_deadline_unix=stop_deadline_unix,
        checkpoint_interval_s=float(str(payload.get("checkpoint_interval_s", 600.0))),
        hourly_usd_rate=_hourly_rate_from_payload(payload, ctx.world_size, device_type),
    )
    with _posttrain_compile_scope(
        model,
        stage="pref",
        bucket_lens=tuple(w for _, w in TARGETED_SIMPO_BATCHES) if compact else (manifest.pref_slot_len,),
        dev=dev,
        payload=payload,
        output_root=output_root,
        is_primary=ctx.is_primary,
    ):
        if pref_mode in {"dpo", "dpo-mean"}:
            ref_cache = _build_or_load_dpo_ref_cache(
                model,
                build_dir,
                manifest,
                parent_sha256=parent_sha256,
                chunk_size=chunk_size,
                attempt_dir=attempt_dir,
                ctx=ctx,
                dev=dev,
                micro_pairs=micro_pairs,
                local_pairs=local_pairs,
            )

        res = run_stage(
            model,
            run_cfg,
            ctx,
            _batch_fn,
            attempt_dir=attempt_dir,
            resume_from=resume_from,
            ref_cache=ref_cache,
            runs_root=output_root,
            probe_panel=_verified_probe_panel(tok_path, tokenizer_sha256, payload.get("sft_probe_sha256")) if compact else None,
        )
    report = asdict(res)
    if compact:
        report["microbatches"] = TARGETED_SIMPO_BATCHES
        report["execution"] = run_cfg.execution_policy
    return report


def _load_build_exclusions(
    build_dir: Path | None,
    *,
    manifest: PostTrainManifest | None,
    expected_seed: int | None = None,
    min_cases_per_domain: int | None = None,
) -> frozenset[str]:
    if build_dir is None or manifest is None:
        return frozenset()
    p = build_dir / "eval_exclusions.json"
    if not p.is_file():
        raise ValueError(
            f"Missing required eval_exclusions.json at {p} (expected SHA {manifest.exclusion_sha256[:12]})"
        )
    raw = cast("dict[str, object]", json.loads(p.read_text(encoding="utf-8")))
    return verify_exclusion_payload(
        raw,
        manifest,
        expected_seed=expected_seed,
        min_cases_per_domain=min_cases_per_domain,
    )


# The short grounding cell is 256 tokens in every RL and eval stage, including `long_extension`.
_SHORT_GROUNDED_BUDGET = 256
_NO_FINGERPRINTS: frozenset[str] = frozenset()
type _RlSlotKind = Literal[
    "code_broad",
    "chat_broad",
    "developer_debug",
    "developer_workflow",
    "math_word",
    "python_tool",
    "math_arithmetic",
    "grounded_answerable",
    "grounded_missing",
    "grounded_varied",
    "warehouse",
]
# Shared by the frozen pilot and training. Measure within-prompt variation on the selected parent.
_RL_TASK_CYCLE: tuple[_RlSlotKind, ...] = (
    "code_broad",
    "chat_broad",
    "python_tool",
    "math_word",
    "grounded_answerable",
    "math_arithmetic",
    "python_tool",
    "math_word",
    "grounded_missing",
    "warehouse",
    "python_tool",
    "developer_debug",
    "grounded_varied",
    "math_arithmetic",
    "python_tool",
    "developer_workflow",
)
_RL_CYCLE_COUNTS = Counter(_RL_TASK_CYCLE)
_RL_PREFIX_OCC: tuple[int, ...] = tuple(
    sum(1 for prev in _RL_TASK_CYCLE[:idx] if prev == kind) for idx, kind in enumerate(_RL_TASK_CYCLE)
)
# One family per category in the pilot, then the remaining ten during training.
_RL_CODE_FAMILIES = (8, 10, 1, 3, 5, 7, 15, 16, 0, 2, 4, 6, 9, 11, 12, 13, 14, 17)
_RL_GROUNDED_REQUESTS: tuple[GroundedRequest, ...] = (
    "cost", "order", "invoice", "subtotal", "order", "subtotal", "order", "balance",
)
_RL_GROUNDED_BUDGETS = (_SHORT_GROUNDED_BUDGET, _SHORT_GROUNDED_BUDGET, 4096, 7168)


def _rl_slot_kind_and_occ(global_idx: int) -> tuple[_RlSlotKind, int]:
    cycle, pos = divmod(global_idx, len(_RL_TASK_CYCLE))
    kind = _RL_TASK_CYCLE[pos]
    return kind, cycle * _RL_CYCLE_COUNTS[kind] + _RL_PREFIX_OCC[pos]


def _rl_chat(seed: int) -> Task:
    """Show how to fit six facts into a short response using a different training example."""
    task = make_compositional_chat(seed, split="train")
    spec = cast("dict[str, JsonValue]", task.private_key["constraints"])
    # Revision requests already include the complete facts in the previous answer.
    if len(task.prompt_turns) > 1 or "rewrite_facts" not in spec or spec.get("list_count") == 5:
        return task
    if task.reference_conversation is None:
        raise ValueError("Missing chat reference")
    facts = cast("dict[str, JsonValue]", spec["rewrite_facts"])
    for idx in range(512):
        demo = make_compositional_chat(seed * 1000 + idx, split="train")
        if demo.private_key["family"] != task.private_key["family"] or demo.reference_conversation is None:
            continue
        other = cast("dict[str, JsonValue]", demo.private_key["constraints"])
        if any(spec.get(k) != other.get(k) for k in ("list_count", "exact_sentences", "bullet_prefix")):
            continue
        other_facts = cast("dict[str, JsonValue]", other["rewrite_facts"])
        if facts["subject"] == other_facts["subject"] or facts["owner"] == other_facts["owner"]:
            continue
        turns = (*demo.reference_conversation.turns, *task.prompt_turns)
        ref = replace(task.reference_conversation, turns=(*turns, task.reference_conversation.turns[-1]))
        return replace(task, prompt_turns=turns, reference_conversation=ref)
    return task


def _rl_code(seed: int, occ: int) -> Task:
    """Require the same single-block response format that we test on fresh programs."""
    family = _RL_CODE_FAMILIES[occ % len(_RL_CODE_FAMILIES)]
    task = make_broad_code(seed, family=family, split="train")
    if task.reference_conversation is None:
        raise ValueError("Missing Python reference")
    user = task.prompt_turns[0]
    user = replace(user, content=user.content + "\n\nReturn only the solution in one ```python``` block.")
    return replace(
        task,
        prompt_turns=(user,),
        private_key={**task.private_key, "require_python_block": True},
        reference_conversation=replace(task.reference_conversation, turns=(user, task.reference_conversation.turns[-1])),
    )


def _rl_warehouse(seed: int, occ: int, tok: Tokenizer, *, use_long: bool) -> tuple[Task, ToolWorldState, str]:
    """Keep full routes and practice the decisions that the frozen actor rarely reaches."""
    turns = (4, 5, 6, 7, 4, 5, 6, 8 if use_long else 7)[occ % 8]
    context = (3072 if turns == 6 else 5632) if use_long and turns >= 6 else 0
    world = make_tool_world(seed, turns=turns, split="train", tok=tok, context_budget=context)
    world = replace(world, quote_style="guided" if occ % 8 < 4 else "concise")
    task = world.to_task()
    if world.quote_style == "concise" or turns == 4:
        return task, world, "warehouse"

    # Supply an authentic, unscored history. For five calls, resume at shipping
    # and still require the complete quote. On longer routes isolate one fallback.
    prefix_len = {5: 4, 6: 2, 7: 3}[turns]
    history = list(task.prompt_turns)
    for i, (_, name, args) in enumerate(world.required_call_sequence()[:prefix_len]):
        call = ToolCall(id=f"c{i}", name=name, arguments=args)
        history.append(ChatTurn(role="assistant", tool_calls=(call,)))
        world, response = advance(world, [call])
        history.append(response)
    if turns == 5:
        return replace(task, prompt_turns=tuple(history)), world, "warehouse_resume"
    task = replace(
        task,
        prompt_turns=tuple(history),
        private_key={"tool_kind": "warehouse_next", "canonical_key": world.canonical_key},
        max_new_tokens=96,
    )
    return task, world, "warehouse_next"


def _make_rl_task_batch(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    seed: int,
    batch_idx: int,
    prompts_per_batch: int,
    max_new_tokens: int,
    model_max_seq_len: int = 2048,
    excluded_fingerprints: frozenset[str] = _NO_FINGERPRINTS,
    compute_max_new_tokens: bool = True,
    prompt_ids_out: dict[str, tuple[int, ...]] | None = None,
    strata_out: dict[str, str] | None = None,
) -> tuple[list[Task], dict[str, ToolWorldState]]:
    """Build split-partitioned RL tasks following `_RL_TASK_CYCLE`."""
    tasks: list[Task] = []
    worlds: dict[str, ToolWorldState] = {}
    base = RL_SEED_OFFSET + seed * 100_000 + batch_idx * prompts_per_batch
    use_long = model_max_seq_len >= 8192

    for i in range(prompts_per_batch):
        global_idx = batch_idx * prompts_per_batch + i
        kind, occ = _rl_slot_kind_and_occ(global_idx)
        stratum: str = kind
        placed = False
        for attempt in range(32):
            cur_seed = base + i + attempt * 10_000_000
            cand_prefix: tuple[int, ...] | None = None
            cand_world: ToolWorldState | None = None
            if kind == "code_broad":
                t_c = _rl_code(cur_seed, occ)
                cand = replace(t_c, max_new_tokens=min(max_new_tokens, 256))
            elif kind == "chat_broad":
                t_ch = _rl_chat(cur_seed)
                cand = replace(t_ch, max_new_tokens=min(max_new_tokens, 256))
            elif kind in {"developer_debug", "developer_workflow"}:
                cycle = DEBUG_CYCLE if kind == "developer_debug" else WORKFLOW_CYCLE
                repeat, index = divmod(occ, len(cycle))
                # Each position in an eight-batch cycle sees all four review layouts in 32 batches.
                exercise = make_developer_task(cur_seed, family=cycle[index], layout=(repeat + index // 2) % 4)
                stratum = "developer_repair" if exercise.domain == "code" else f"review_{exercise.private_key['developer_kind']}"
                cand = replace(exercise, max_new_tokens=min(max_new_tokens, exercise.max_new_tokens))
            elif kind == "math_word":
                wp_diff: Literal["c1", "c2", "c3"] = ("c1", "c2")[occ % 2]
                t_wp = make_word_problem(cur_seed, split="train", difficulty=wp_diff)
                cand = replace(t_wp, max_new_tokens=min(max_new_tokens, max(512, t_wp.max_new_tokens)))
            elif kind == "math_arithmetic":
                m_diff: ArithmeticDifficulty = ("c1", "c2")[occ % 2]
                t_m = make_math(
                    cur_seed,
                    level=(occ % 3) + 1,
                    request_think=(occ % 4 == 3),
                    split="train",
                    difficulty=m_diff,
                )
                cand = replace(t_m, max_new_tokens=min(max_new_tokens, max(512, t_m.max_new_tokens)))
            elif kind in {"grounded_answerable", "grounded_missing", "grounded_varied"}:
                # Rotate the two slots together and offset the independent third task.
                offset = (occ + occ // 4 + (2 if kind == "grounded_varied" else 0)) % 4
                budget = _RL_GROUNDED_BUDGETS[offset] if use_long else _SHORT_GROUNDED_BUDGET
                if kind == "grounded_varied":
                    t_g = make_grounded(
                        cur_seed, tok, budget,
                        variant="swapped" if occ % 2 == 0 else "reordered",
                        split="train", request=("order", "subtotal")[occ // 2 % 2],
                    )
                else:
                    # Anchor both variants to the same position even across batch boundaries.
                    # Reject the whole pair if either prompt is held out.
                    pair_seed = cur_seed - global_idx % len(_RL_TASK_CYCLE) + _RL_TASK_CYCLE.index("grounded_answerable")
                    request = _RL_GROUNDED_REQUESTS[occ % len(_RL_GROUNDED_REQUESTS)]
                    complete = make_grounded(pair_seed, tok, budget, split="train", request=request)
                    missing = make_grounded(
                        pair_seed, tok, budget, split="train", request=request, variant="missing"
                    )
                    if excluded_fingerprints and not excluded_fingerprints.isdisjoint(
                        task_fingerprints(complete) | task_fingerprints(missing)
                    ):
                        continue
                    t_g = complete if kind == "grounded_answerable" else missing
                if compute_max_new_tokens:
                    cand_prefix = render_generation_prefix(tok, t_g.prompt_turns)
                    prompt_len = len(cand_prefix) + 1
                    safe_ans = min(
                        max_new_tokens,
                        max(96, max_new_tokens // 2),
                        max(64, model_max_seq_len - prompt_len - 16),
                    )
                    cand = replace(t_g, max_new_tokens=safe_ans)
                else:
                    cand = t_g
            elif kind == "python_tool":
                t_py = make_python_tool_task(cur_seed, split="train", stratum_idx=occ)
                if compute_max_new_tokens:
                    cand_prefix = render_generation_prefix(tok, t_py.prompt_turns)
                    prompt_len = len(cand_prefix) + 1
                    safe_py = min(max_new_tokens, 256, max(64, (model_max_seq_len - prompt_len - 256) // 4))
                    cand = replace(t_py, max_new_tokens=safe_py)
                else:
                    cand = t_py
            else:
                t, w, stratum = _rl_warehouse(cur_seed, occ, tok, use_long=use_long)
                if compute_max_new_tokens:
                    cand_prefix = render_generation_prefix(tok, t.prompt_turns)
                    prompt_len = len(cand_prefix) + 1
                    # Intermediate tool calls emit ~40 tokens; reserve 64 call + 96 host tokens per call so final arithmetic has generous budget.
                    tool_turn_reserve = (w.max_turns - len(w.transitions_done)) * (64 + 96)
                    safe_turn = min(
                        max_new_tokens,
                        t.max_new_tokens,
                        max(64, model_max_seq_len - prompt_len - tool_turn_reserve),
                    )
                    cand = replace(t, max_new_tokens=safe_turn)
                else:
                    cand = t
                cand_world = w
            if not excluded_fingerprints or excluded_fingerprints.isdisjoint(task_fingerprints(cand)):
                tasks.append(cand)
                if cand_world is not None:
                    worlds[cand.task_id] = cand_world
                if prompt_ids_out is not None and cand_prefix is not None:
                    prompt_ids_out[cand.task_id] = (EOD_ID, *cand_prefix)
                if strata_out is not None:
                    strata_out[cand.task_id] = stratum
                placed = True
                break
        if not placed:
            raise ValueError(f"Exhausted non-excluded RL task candidates at batch={batch_idx}, slot={i}")
    return tasks, worlds


def score_task_ids(  # noqa: PLR0911, PLR0913
    task: Task,
    gen_ids: tuple[int, ...],
    world: ToolWorldState | None,
    *,
    byte_table: Sequence[bytes],
    sandbox_backend: SandboxBackend,
    parsed: ParsedAssistantTurn | None = None,
) -> tuple[float, str | None]:
    """Score one generated assistant turn ID sequence against the task's deterministic verifier."""
    p = parse_assistant_turn_ids(gen_ids, byte_table) if parsed is None else parsed
    if p.stop_reason != "im_end":
        return 0.0, f"bad_stop:{p.stop_reason}"
    pk = task.private_key
    if "developer_kind" in pk and p.tool_calls:
        return 0.0, "unexpected_tool_call"
    if task.domain == "chat" and "developer_kind" in pk:
        passed, reason = verify_developer_answer(task, p.content)
        return float(passed), reason
    if task.domain == "chat":
        verifier = verify_chat_eval if pk.get("chat_eval_version") == 2 else verify_compositional_chat
        passed_c, reason_c = verifier(task, p.content)
        return (1.0, None) if passed_c else (0.0, reason_c)
    if task.domain == "math":
        ans_fmt = cast(
            "Literal['expression', 'integer', 'reduced_rational']",
            str(pk.get("answer_format", "expression")),
        )
        out = verify_math(
            p.content,
            str(pk["expected_answer"]),
            require_think=bool(pk.get("require_think", False)),
            valid_think=p.think is not None and bool(p.think.strip()),
            answer_format=ans_fmt,
        )
        return out.reward, out.failure_reason
    if task.domain == "grounded":
        out = verify_grounded(
            p.content,
            expected_answer=pk["answer"],
            expected_evidence_ids=[str(x) for x in cast("list[object]", pk["evidence_ids"])],
            insufficient=bool(pk.get("insufficient", False)),
        )
        return out.reward, out.failure_reason
    if task.domain == "tools":
        if pk.get("tool_kind") == "warehouse_next":
            if world is None or (expected := expected_next_call(world)) is None:
                raise ValueError("Next-call practice requires an unfinished warehouse history")
            if len(p.tool_calls) != 1:
                return 0.0, "expected_one_tool_call"
            error = check_tool_call(
                p.tool_calls[0], world.tools, prior_call_ids=world.used_call_ids, expected_call=expected
            )
            return float(error is None), error
        if pk.get("tool_kind") == "python_repl":
            if p.tool_calls:
                return 0.0, "unfinished_python_tool_call"
            ans_fmt = cast(
                "Literal['expression', 'integer', 'reduced_rational']",
                str(pk.get("answer_format", "integer")),
            )
            out = verify_math(p.content, str(pk["expected_answer"]), answer_format=ans_fmt)
            return out.reward, out.failure_reason
        done_t = () if world is None else world.transitions_done
        out = verify_tool_answer(
            p,
            expected_final_json={
                "total_cost": pk["expected_total"],
                "within_budget": pk["within_budget"],
                "warehouse": pk["expected_warehouse"],
            },
            required_transitions=[str(x) for x in cast("list[object]", pk["required_transitions"])],
            completed_transitions=done_t,
        )
        return out.reward, out.failure_reason

    return _score_code_answer(task, p.content, sandbox_backend)


def _verify_preference_turn(
    task: Task, parsed: ParsedAssistantTurn, backend: SandboxBackend,
) -> VerificationVerdict:
    """Keep the independent content grade even if the model ran out of tokens."""
    valid = parsed.stop_reason == "im_end"
    reward, reason = (
        (0.0, "unexpected_tool_call") if parsed.tool_calls
        else score_preference_answer(task, parsed.content, backend)
    )
    passed = reward > 0.0 and valid
    return VerificationVerdict(
        passed, float(passed), valid, reason if valid else f"bad_stop:{parsed.stop_reason}",
        content_passed=reward > 0.0,
    )


def score_preference_answer(  # noqa: PLR0911
    task: Task, answer: str, sandbox_backend: SandboxBackend
) -> tuple[float, str | None]:
    """Grade visible content independently of the stop, with private calls for Python."""
    key = task.private_key
    if not answer.strip():
        return 0.0, "empty_answer"
    if task.domain == "code":
        return _score_code_answer(task, answer, sandbox_backend)
    kind = str(key["preference_kind"])
    if kind in {"minimum", "maximum"}:
        count = len(answer.split())
        bound = int(str(key["word_bound"]))
        if (kind == "minimum" and count < bound) or (kind == "maximum" and count > bound):
            return 0.0, "word_bound"
        answer = " ".join(answer.split())
    answers = cast("list[str]", key["answers"])
    if answer in answers:
        return 1.0, None
    if any(target.startswith(answer) for target in answers):
        return 0.0, "premature_ending"
    if any(answer.startswith(target) for target in answers):
        return 0.0, "extra_text"
    return 0.0, "content_or_format"


def _score_code_answer(task: Task, answer: str, sandbox_backend: SandboxBackend) -> tuple[float, str | None]:
    pk = task.private_key
    raw_cases = cast("list[dict[str, object]]", pk["cases"])
    case_args = tuple(tuple(cast("list[JsonValue]", c["args"])) for c in raw_cases)
    expected_outs = tuple(cast("JsonValue", c["expected"]) for c in raw_cases)
    fences = cast("list[str]", _CODE_FENCE_RE.findall(answer))
    if len(fences) > 1:
        return 0.0, "ambiguous_code_fences"
    if pk.get("require_python_block"):
        block = re.fullmatch(r"```python[ \t]*\r?\n(.*?)\r?\n```", answer.strip(), re.DOTALL)
        if block is None:
            return 0.0, "python_block_required"
        code_src = block.group(1)
    else:
        code_src = fences[0] if fences else answer
    job = SandboxJob(
        code=code_src,
        function_name=str(pk["function_name"]),
        case_args=case_args,
        expected_outputs=expected_outs,
    )
    verdict = verify_one(job, sandbox_backend)
    if verdict.infra_error:
        raise SandboxInfraError(f"Sandbox infrastructure failure on {task.task_id}: {verdict.failure_reason}")
    return float(verdict.passed), verdict.failure_reason


def _resolve_sandbox_backend(kind: str, *, allow_subprocess: bool) -> SandboxBackend:
    if kind == "modal":  # pragma: no cover - live Modal sandbox
        return ModalSandboxBackend()
    if kind == "subprocess":
        if not allow_subprocess:
            raise ValueError("Production post-training worker forbids local 'subprocess' sandbox; use 'modal'")
        return SubprocessSandboxBackend()
    raise ValueError(f"Unsupported sandbox_backend {kind!r}; expected 'modal'")


def _collect_rl_batch(  # noqa: PLR0913
    session: StaticInferenceSession,
    ctx: DistributedContext,
    *,
    batch_idx: int,
    policy_version: int,
    tok: Tokenizer,
    byte_table: Sequence[bytes],
    sandbox_backend: SandboxBackend,
    prompts_per_batch: int,
    group_size: int,
    max_new_tokens: int,
    seed: int,
    exclusions: frozenset[str],
    dev: torch.device,
    stop_deadline_unix: float | None,
) -> tuple[RolloutBatch, int] | None:
    """Collect one sharded RL rollout batch with explicit strata; return `(batch, mb1_cut)` or `None` if truncated."""
    prompt_ids: dict[str, tuple[int, ...]] = {}
    strata_by_task: dict[str, str] = {}
    all_tasks, worlds = _make_rl_task_batch(
        tok,
        seed=seed,
        batch_idx=batch_idx,
        prompts_per_batch=prompts_per_batch,
        max_new_tokens=max_new_tokens,
        model_max_seq_len=session.model.cfg.max_seq_len,
        excluded_fingerprints=exclusions,
        prompt_ids_out=prompt_ids,
        strata_out=strata_by_task,
    )
    mb1_pairs, mb2_pairs = shard_global_minibatches(all_tasks, world_size=ctx.world_size, rank=ctx.rank)
    combined_pairs = [*mb1_pairs, *mb2_pairs]
    local_tasks = [t for _, t in combined_pairs]
    global_ids = [idx for idx, _ in combined_pairs]
    seed_offsets = [0] * len(mb1_pairs) + [31] * len(mb2_pairs)
    batch = collect(
        session,
        local_tasks,
        group_size=group_size,
        policy_version=policy_version,
        tok=tok,
        byte_table=byte_table,
        verifier=lambda task, ids, world: score_task_ids(
            task, ids, world, byte_table=byte_table, sandbox_backend=sandbox_backend
        ),
        tool_worlds=worlds,
        sandbox_backend=sandbox_backend,
        global_group_ids=global_ids,
        seed=seed + batch_idx * 997,
        task_seed_offsets=seed_offsets,
        cumulative_action_budget=max_new_tokens,
        stop_deadline_unix=stop_deadline_unix,
        prompt_ids_by_task=prompt_ids,
        strata_by_task=strata_by_task,
    )
    any_trunc = bool(
        allreduce_any_bool_(
            torch.tensor(batch.truncated_by_deadline, device=dev, dtype=torch.bool), ctx
        ).item()
    )
    if any_trunc:
        return None
    return batch, len(mb1_pairs) * group_size


def _rl_decode_layers(
    model: AROLanguageModel,
) -> Sequence[Callable[..., tuple[torch.Tensor, torch.Tensor]]] | None:
    """Use the development panel's CUDA readout for both sampling and policy replay."""
    if model.token_emb.device.type != "cuda":
        return None
    model.cfg = replace(model.cfg, readout_gap_version=2)
    return compile_decode_layers(model)


@contextmanager
def _rl_sampling_session(
    model: AROLanguageModel,
    layers: Sequence[Callable[..., tuple[torch.Tensor, torch.Tensor]]] | None,
) -> Generator[StaticInferenceSession]:
    """Capture only the decode step. Sampling and each trajectory's RNG stay outside the graph."""
    device = model.token_emb.device
    was_training = model.training
    _ = model.eval()
    try:
        with evaluation_numerics(device):
            yield StaticInferenceSession(model, compiled_decode_layers=layers, graph_decode=device.type == "cuda")
    finally:
        _ = model.train(was_training)


def _collect_rl_pair(  # noqa: PLR0913
    model: AROLanguageModel,
    ctx: DistributedContext,
    *,
    batch_idx: int,
    tok: Tokenizer,
    byte_table: Sequence[bytes],
    sandbox_backend: SandboxBackend,
    prompts_per_batch: int,
    group_size: int,
    max_new_tokens: int,
    seed: int,
    exclusions: frozenset[str],
    dev: torch.device,
    compiled_decode_layers: Sequence[Callable[..., tuple[torch.Tensor, torch.Tensor]]] | None,
    stop_deadline_unix: float | None,
) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None:
    """Collect both balanced RL minibatches in one batched rollout pass while preserving per-half seeds & padding."""
    with _rl_sampling_session(model, compiled_decode_layers) as session:
        collected = _collect_rl_batch(
            session,
            ctx,
            batch_idx=batch_idx,
            policy_version=batch_idx,
            tok=tok,
            byte_table=byte_table,
            sandbox_backend=sandbox_backend,
            prompts_per_batch=prompts_per_batch,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            seed=seed,
            exclusions=exclusions,
            dev=dev,
            stop_deadline_unix=stop_deadline_unix,
        )
    if collected is None:
        return None
    batch, cut = collected
    mb1 = RolloutBatch(batch_idx, batch.trajectories[:cut]).to_single_minibatch()
    mb2 = RolloutBatch(batch_idx, batch.trajectories[cut:]).to_single_minibatch()
    return mb1, mb2


def _run_rl_stage(  # noqa: PLR0913, PLR0914
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    tok: Tokenizer,
    build_dir: Path | None,
    manifest: PostTrainManifest | None,
    parent_sha256: str,
    tokenizer_sha256: str,
    corpus_sha256: str,
    attempt_dir: Path,
    output_root: Path,
    resume_from: Path | None,
    dev: torch.device,
    stop_deadline_unix: float | None,
    device_type: str,
) -> dict[str, object]:
    num_batches = int(str(payload["num_rollout_batches"]))
    seg_end_raw = payload.get("segment_end_batch")
    seg_end = None if seg_end_raw is None else int(str(seg_end_raw))
    prompts_per_batch = int(str(payload.get("prompts_per_batch", 16)))
    group_size = int(str(payload.get("group_size", 4)))
    max_new_tokens = int(str(payload.get("max_new_tokens", 1024)))
    kl_coeff = float(str(payload.get("kl_coeff", 0.0)))
    seed = int(str(payload.get("seed", 42)))
    bt = token_id_byte_table(tok)
    enforce_c8 = bool(payload.get("enforce_c8_contract", True))
    raw_backend = _resolve_sandbox_backend(
        str(payload.get("sandbox_backend", "modal")), allow_subprocess=not enforce_c8
    )
    metered_backend = _MeteredSandboxBackend(raw_backend)
    if enforce_c8 and ctx.is_primary:
        qualify_sandbox_backend(metered_backend)
    exclusions = _load_build_exclusions(build_dir, manifest=manifest)
    compiled_decode = _rl_decode_layers(model)

    ref_model: AROLanguageModel | None = None
    if kl_coeff > 0.0:
        ref_model = copy.deepcopy(model)
        _ = ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    def _collect_pair(batch_idx: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None:
        return _collect_rl_pair(
            model,
            ctx,
            batch_idx=batch_idx,
            tok=tok,
            byte_table=bt,
            sandbox_backend=metered_backend,
            prompts_per_batch=prompts_per_batch,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            seed=seed,
            exclusions=exclusions,
            dev=dev,
            compiled_decode_layers=compiled_decode,
            stop_deadline_unix=stop_deadline_unix,
        )

    rl_cfg = OnlineRlConfig(
        num_rollout_batches=num_batches,
        segment_end_batch=seg_end,
        peak_lr=float(str(payload.get("peak_lr", 1.0e-6))),
        policy_cfg=PolicyLossConfig(kl_coeff=kl_coeff, action_budget_h=max_new_tokens),
        chunk_size=_default_chunk_size(dev),
        parent_sha256=parent_sha256,
        input_sha256=f"rl_{RL_RECIPE_VERSION}_seed:{seed}:H:{max_new_tokens}",
        lineage_sha256=str(payload.get("lineage_sha256", "")),
        tokenizer_sha256=tokenizer_sha256,
        corpus_sha256=corpus_sha256,
        stop_deadline_unix=stop_deadline_unix,
        checkpoint_interval_s=float(str(payload.get("checkpoint_interval_s", 600.0))),
        hourly_usd_rate=_hourly_rate_from_payload(payload, ctx.world_size, device_type),
    )
    res = train_online(
        model,
        rl_cfg,
        ctx,
        _collect_pair,
        attempt_dir=attempt_dir,
        ref_model=ref_model,
        resume_from=resume_from,
        runs_root=output_root,
    )
    out = asdict(res)
    out["sandbox_spend_usd"] = _global_sandbox_spend_usd(metered_backend, ctx, dev)
    return out


class _PilotRollout(NamedTuple):
    batch_idx: int
    group_id: int
    stratum: str
    reward: float
    stop_reason: str
    failure_reason: str | None
    full_ids: tuple[int, ...]
    action_mask: tuple[bool, ...]


def _pilot_groups(
    records: list[list[_PilotRollout]], batches: int, prompts_per_batch: int, group_size: int,
) -> dict[tuple[int, int], list[_PilotRollout]]:
    """Reassemble each global prompt once, rejecting incomplete or inconsistent groups."""
    groups: dict[tuple[int, int], list[_PilotRollout]] = {}
    for part in records:
        for record in part:
            groups.setdefault((record.batch_idx, record.group_id), []).append(record)
    expected = {(b, g) for b in range(batches) for g in range(prompts_per_batch)}
    if groups.keys() != expected or any(
        len(group) != group_size or len({r.stratum for r in group}) != 1 for group in groups.values()
    ):
        raise ValueError("RL pilot received incomplete or inconsistent prompt groups")
    return groups


def _run_rl_pilot_stage(  # noqa: PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    tok: Tokenizer,
    build_dir: Path | None,
    manifest: PostTrainManifest | None,
    manifest_sha256: str,
    parent_sha256: str,
    attempt_dir: Path,
    dev: torch.device,
    stop_deadline_unix: float | None,
    device_type: str,
) -> dict[str, object]:
    """Run a zero-update frozen-policy RL sampling pilot to verify per-stratum mixed-group signal."""
    t_pilot0 = time.perf_counter()
    num_batches = int(str(payload.get("num_rollout_batches", 14)))
    prompts_per_batch = int(str(payload.get("prompts_per_batch", 16)))
    group_size = int(str(payload.get("group_size", 4)))
    max_new_tokens = int(str(payload.get("max_new_tokens", 1024)))
    seed = int(str(payload.get("seed", 42)))
    min_mixed_frac = float(str(payload.get("min_mixed_frac", 0.25)))
    bt = token_id_byte_table(tok)
    enforce_c8 = bool(payload.get("enforce_c8_contract", True))
    raw_backend = _resolve_sandbox_backend(
        str(payload.get("sandbox_backend", "modal")), allow_subprocess=not enforce_c8
    )
    metered_backend = _MeteredSandboxBackend(raw_backend)
    if enforce_c8 and ctx.is_primary:
        qualify_sandbox_backend(metered_backend)
    exclusions = _load_build_exclusions(build_dir, manifest=manifest, expected_seed=seed)
    compiled_decode = _rl_decode_layers(model)
    local_records: list[_PilotRollout] = []
    truncated = False
    batches_done = 0
    replay_error: float | None = None
    with _rl_sampling_session(model, compiled_decode) as session:
        for b_idx in range(num_batches):
            collected = _collect_rl_batch(
                session,
                ctx,
                batch_idx=b_idx,
                policy_version=0,
                tok=tok,
                byte_table=bt,
                sandbox_backend=metered_backend,
                prompts_per_batch=prompts_per_batch,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                seed=seed,
                exclusions=exclusions,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
            )
            if collected is None:
                truncated = True
                break
            batch, _ = collected
            if b_idx == 0 and enforce_c8:
                # Check the first draw of each prompt against the independent full forward.
                sample = RolloutBatch(0, batch.trajectories[::group_size]).to_single_minibatch()
                error = max_replay_ratio_error(model, sample, chunk_size=_default_chunk_size(dev))
                replay_error = max(all_gather_objects(error, ctx))
            batches_done += 1
            local_records.extend(
                _PilotRollout(
                    b_idx, traj.group_id, traj.stratum, traj.reward, traj.stop_reason, traj.failure_reason,
                    traj.full_ids, traj.action_mask,
                )
                for traj in batch.trajectories
            )

    by_group = _pilot_groups(all_gather_objects(local_records, ctx), batches_done, prompts_per_batch, group_size)
    counts_by_stratum: dict[str, Counter[str]] = {}
    failures_by_stratum: dict[str, Counter[str]] = {}
    for grp in by_group.values():
        st = grp[0].stratum
        counts = counts_by_stratum.setdefault(st, Counter())
        rews = [r.reward for r in grp]
        counts["groups"] += 1
        if max(rews) > min(rews):
            counts["mixed"] += 1
        elif max(rews) <= 0.0:
            counts["all_zero"] += 1
        elif min(rews) >= 1.0:
            counts["all_one"] += 1
        counts["rollouts"] += len(grp)
        # For math, both 0.95 and 1.0 mean a correct answer. Only the trace bonus differs.
        successes = sum(rew > 0.0 for rew in rews)
        counts["successes"] += successes
        counts["mixed_outcomes"] += int(0 < successes < len(grp))
        counts["truncations"] += sum(r.stop_reason == "max_tokens" for r in grp)
        # A sampled end token can follow malformed control tokens. Count each failed turn once.
        counts["invalid_stops"] += sum(
            r.stop_reason != "im_end" or (r.failure_reason or "").startswith("bad_stop:") for r in grp
        )
        counts["tokens"] += sum(sum(r.action_mask) for r in grp)
        failures_by_stratum.setdefault(st, Counter()).update(
            r.failure_reason for r in grp if r.failure_reason is not None
        )
    total_groups = len(by_group)
    total_mixed = sum(c["mixed"] for c in counts_by_stratum.values())
    mixed_outcomes = sum(c["mixed_outcomes"] for c in counts_by_stratum.values())

    elapsed_s = time.perf_counter() - t_pilot0
    hourly_rate = _hourly_rate_from_payload(payload, ctx.world_size, device_type)
    gpu_spend = (elapsed_s / 3600.0) * hourly_rate
    sb_spend = _global_sandbox_spend_usd(metered_backend, ctx, dev)
    strata_summary: dict[str, dict[str, object]] = {}
    for st, c in sorted(counts_by_stratum.items()):
        strata_summary[st] = {
            "groups": c["groups"],
            "mixed": c["mixed"],
            "mixed_outcomes": c["mixed_outcomes"],
            "mixed_rate": round(c["mixed"] / c["groups"], 4),
            "all_zero": c["all_zero"],
            "all_one": c["all_one"],
            "rollouts": c["rollouts"],
            "successes": c["successes"],
            "success_rate": round(c["successes"] / c["rollouts"], 4),
            "truncation_rate": round(c["truncations"] / c["rollouts"], 4),
            "invalid_stop_rate": round(c["invalid_stops"] / c["rollouts"], 4),
            "mean_output_tokens": round(c["tokens"] / c["rollouts"], 1),
            "top_failure_reasons": dict(sorted(failures_by_stratum[st].items(), key=lambda kv: (-kv[1], kv[0]))[:5]),
        }
    mixed_frac = total_mixed / float(total_groups) if total_groups > 0 else 0.0
    outcome_frac = mixed_outcomes / total_groups if total_groups else 0.0
    out: dict[str, object] = {
        "stage": "rl_pilot",
        "recipe_version": RL_RECIPE_VERSION,
        "checkpoint": str(payload["parent_checkpoint"]),
        "checkpoint_sha256": parent_sha256,
        "release_manifest_sha256": manifest_sha256,
        "exclusion_sha256": manifest.exclusion_sha256 if manifest else None,
        "seed": seed,
        "group_size": group_size,
        "prompts_per_batch": prompts_per_batch,
        "max_new_tokens": max_new_tokens,
        "requested_batches": num_batches,
        "graph_decode": session.graph_decode,
        "readout_gap_version": model.cfg.readout_gap_version,
        "first_batch_max_replay_ratio_error": replay_error,
        "batches_completed": batches_done,
        "total_groups": total_groups,
        "total_mixed": total_mixed,
        "mixed_group_frac": round(mixed_frac, 4),
        "total_mixed_outcomes": mixed_outcomes,
        "mixed_outcome_frac": round(outcome_frac, 4),
        "min_mixed_frac": min_mixed_frac,
        "gate_passed": (not truncated) and total_groups > 0 and outcome_frac >= min_mixed_frac,
        "mixed_groups_per_usd": round(total_mixed / max(1e-6, gpu_spend + sb_spend), 2)
        if (gpu_spend + sb_spend) > 0.0
        else 0.0,
        "strata": strata_summary,
        "sandbox_spend_usd": sb_spend,
        "promoted": False,
    }
    if truncated:
        out["stopped_early_reason"] = "wall_clock_deadline_reached"
    if ctx.is_primary:
        # Keep generated text and tool actions private. The report only publishes a digest.
        out["samples_sha256"] = atomic_write_json(
            attempt_dir / "rl_pilot_samples.json",
            [r._asdict() for key in sorted(by_group) for r in by_group[key]],
            indent=0,
        )
        _ = atomic_write_json(attempt_dir / "rl_pilot_report.json", out)
    return out


def _run_cuda_rl_calibration_probe(  # noqa: PLR0913, PLR0914
    rl_probe_model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    tok: Tokenizer,
    bt: Sequence[bytes],
    metered_sb: _MeteredSandboxBackend,
    build_dir: Path,
    manifest: PostTrainManifest,
    cal_rl_cap: int,
    cal_chunk_size: int,
    dev: torch.device,
    stop_deadline_unix: float | None,
) -> tuple[float, float, bool]:  # pragma: no cover - live CUDA production RL probe
    cal_prompts = int(str(payload.get("prompts_per_batch", max(16, 2 * ctx.world_size))))
    cal_group = int(str(payload.get("group_size", 4)))
    cal_exclusions = _load_build_exclusions(build_dir, manifest=manifest)
    cal_compiled_decode = _rl_decode_layers(rl_probe_model)
    total_act_toks = 0
    total_trajs = 0
    t_r0 = 0.0
    # The first batch compiles; only the second is timed.
    for b_idx in range(2):
        if b_idx == 1:
            torch.cuda.synchronize(dev)
            barrier(ctx)
            t_r0 = time.perf_counter()
        pair = _collect_rl_pair(
            rl_probe_model,
            ctx,
            batch_idx=b_idx,
            tok=tok,
            byte_table=bt,
            sandbox_backend=metered_sb,
            prompts_per_batch=cal_prompts,
            group_size=cal_group,
            max_new_tokens=cal_rl_cap,
            seed=int(str(payload.get("seed", 42))),
            exclusions=cal_exclusions,
            dev=dev,
            compiled_decode_layers=cal_compiled_decode,
            stop_deadline_unix=stop_deadline_unix,
        )
        if pair is None:
            return 0.0, 0.0, True
        for mb in pair:
            _ = max_replay_ratio_error(rl_probe_model, mb, chunk_size=cal_chunk_size)
            rl_probe_model.zero_grad(set_to_none=True)
            bsz_m = int(mb.ids.shape[0])
            cap_m = 1 if int(mb.ids.shape[1]) >= 1024 else 2  # Same as `OnlineRlConfig.replay_microbatch_size`.
            for off in range(0, bsz_m, cap_m):
                end = min(bsz_m, off + cap_m)
                m_d = mb.action_mask[off:end].to(dev)
                if not bool(m_d.any().item()):
                    continue
                sel_lp = rl_probe_model.forward_action_log_probs(
                    mb.ids[off:end].to(dev),
                    mb.targets[off:end].to(dev),
                    m_d,
                    chunk_size=cal_chunk_size,
                )
                backward_loss(-sel_lp.mean())
            if b_idx == 1:
                total_act_toks += int(mb.action_mask.sum().item())
                total_trajs += bsz_m
    torch.cuda.synchronize(dev)
    barrier(ctx)
    dt_r = max(1e-6, time.perf_counter() - t_r0)
    tot_vec = torch.tensor([float(total_act_toks), float(total_trajs)], device=dev, dtype=torch.float64)
    _ = allreduce_sum_tensor_(tot_vec, ctx)
    global_act = float(tot_vec[0].item())
    global_trajs = float(tot_vec[1].item())
    return global_act / (float(ctx.world_size) * dt_r), global_act / global_trajs, False


def _run_rl_calibration_probe(  # noqa: PLR0913
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    tok: Tokenizer,
    bt: Sequence[bytes],
    metered_sb: _MeteredSandboxBackend,
    build_dir: Path,
    manifest: PostTrainManifest,
    cal_rl_cap: int,
    cal_chunk_size: int,
    enforce_c8: bool,
    dev: torch.device,
    stop_deadline_unix: float | None,
) -> tuple[float, float, bool]:
    """Time representative RL rollout + verify + validation + replay; returns `(tok_per_s, mean_gen, truncated)`."""
    rl_probe_model = copy.deepcopy(model)
    _ = rl_probe_model.train()
    try:
        if enforce_c8 and dev.type == "cuda":  # pragma: no cover - live CUDA production RL probe
            return _run_cuda_rl_calibration_probe(
                rl_probe_model,
                payload,
                ctx,
                tok=tok,
                bt=bt,
                metered_sb=metered_sb,
                build_dir=build_dir,
                manifest=manifest,
                cal_rl_cap=cal_rl_cap,
                cal_chunk_size=cal_chunk_size,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
            )
        sess = StaticInferenceSession(model)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_r0 = time.perf_counter()
        total_act_toks = 0
        total_trajs = 0
        for b_idx in range(2 if enforce_c8 else 1):
            m_probe = make_math(42 + b_idx * 31, level=1, split="train")
            g_probe = make_grounded(142 + b_idx * 31, tok, 256, variant="normal", split="train")
            p_tasks = [
                replace(m_probe, max_new_tokens=min(cal_rl_cap, model.cfg.max_seq_len - 128)),
                replace(g_probe, max_new_tokens=min(cal_rl_cap, 96)),
            ]
            rb = collect(
                sess,
                p_tasks,
                group_size=2,
                policy_version=b_idx,
                tok=tok,
                byte_table=bt,
                verifier=lambda t, ids, w: score_task_ids(t, ids, w, byte_table=bt, sandbox_backend=metered_sb),
                seed=42 + b_idx,
                stop_deadline_unix=stop_deadline_unix,
            )
            if rb.truncated_by_deadline:
                return 0.0, 0.0, True
            mb = rb.to_single_minibatch()
            rl_probe_model.zero_grad(set_to_none=True)
            sel_lp = rl_probe_model.forward_action_log_probs(
                mb.ids.to(dev), mb.targets.to(dev), mb.action_mask.to(dev), chunk_size=cal_chunk_size
            )
            if sel_lp.numel() > 0:
                backward_loss(-sel_lp.mean())
            total_act_toks += int(mb.action_mask.sum().item())
            total_trajs += len(rb.trajectories)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        dt_r = max(1e-6, time.perf_counter() - t_r0)
        return total_act_toks / dt_r, total_act_toks / total_trajs, False
    finally:
        del rl_probe_model
        if dev.type == "cuda":  # pragma: no cover
            torch.cuda.empty_cache()


def _time_preference_steps(  # noqa: PLR0913
    model: AROLanguageModel, batches: Sequence[PreferenceBatch], ctx: DistributedContext, *,
    mode: str, timed_iters: int, lr: float, chunk_size: int,
) -> float:
    """Exclude cold compilation. Include the optimizer and reduction for disposable SimPO updates."""
    dev = module_device(model)
    opt = build_posttrain_optimizer(model, lr=lr)
    reducer = CoalescedGradAllReducer([p for p in model.parameters() if p.requires_grad], dev)

    def _terms(mb: object) -> LossTerms:
        return preference_loss_terms(model, mb, pair_cfg=PairLossConfig(mode="simpo"), chunk_size=chunk_size)

    def _update() -> None:
        if mode == "simpo":
            step = step_update(model, opt, reducer, ctx, batches, _terms)
            if not step.stepped:
                raise ValueError("SimPO calibration update failed")
        else:
            # DPO needs a reference cache for its objective. Measure the dense scoring path alone.
            model.zero_grad(set_to_none=True)
            for x, y, cm, rm, _ in batches:
                lp = preference_log_probs(model, x.to(dev), y.to(dev), cm.to(dev), rm.to(dev), mode=mode, chunk_size=chunk_size)
                mask = (cm | rm).to(device=dev, dtype=lp.dtype)
                backward_loss(-(lp * mask).sum() / mask.sum())

    _update()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    start = time.perf_counter()
    for _ in range(timed_iters):
        _update()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return max(1e-6, allreduce_max_float(time.perf_counter() - start, dev, ctx))


def _run_calibrate_stage(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    build_dir: Path,
    manifest: PostTrainManifest,
    parent_sha256: str,
    tok_path: Path | None,
    attempt_dir: Path,
    output_root: Path,
    dev: torch.device,
    stop_deadline_unix: float | None,
) -> dict[str, object]:
    """Run warmed per-bucket SFT/Pref timing, RL rollout+replay & eval slice probes, and persist receipt."""
    base_lr = float(str(payload["peak_lr"]))
    allow_wrap = bool(payload.get("allow_fixture"))
    enforce_c8 = bool(payload.get("enforce_c8_contract", True))
    timed_iters = int(str(payload.get("calibrate_timed_iters", 20 if enforce_c8 else 2)))
    calibrate_for = cast("CalibrateForMode", str(payload.get("calibrate_for", "all")))
    sft_fp8_mode = str(payload.get("sft_fp8", "off"))
    pref_mode = str(payload.get("pref_mode", "simpo"))
    plan_pref_pairs = int(str(payload.get("pref_pairs", manifest.pref_pairs)))
    has_pref = manifest.pref_pairs > 0 and plan_pref_pairs > 0 and pref_mode != "off"
    has_rl = int(str(payload.get("rl_rollouts", 1))) > 0
    probes = calibration_probes_for_mode(calibrate_for, has_pref=has_pref, has_rl=has_rl)
    if not probes:
        raise ValueError("No executable calibration probes for selected calibrate_for mode and release")
    run_sft_probe = "sft" in probes
    run_pref_probe = "pref" in probes
    run_rl_probe = "rl" in probes
    run_eval_probe = "eval" in probes

    # 1. Warmed per-bucket end-to-end training step steady-state timing (forward+backward+clip+AdamW).
    short_rates: list[float] = []
    long_rates: list[float] = []
    pref_pos_s = 0.0
    truncated = False
    sft_final_loss = 0.0
    sft_nonfinite = False
    sft_probe_steps = 0
    consumed_total = 0
    batch_positions = int(str(payload.get("batch_positions", 65_536)))
    cal_chunk_size = _default_chunk_size(dev)
    if run_sft_probe:
        probe_model = copy.deepcopy(model)
        _ = probe_model.train()
        probe_params = [p for p in probe_model.parameters() if p.requires_grad]
        probe_opt = build_posttrain_optimizer(
            probe_model,
            lr=base_lr,
            emb_lr_scale=float(str(payload.get("emb_lr_scale", 1.0))),
            radial_lr_scale=float(str(payload.get("radial_lr_scale", 1.0))),
            res_alpha_lr_scale=float(str(payload.get("res_alpha_lr_scale", 1.0))),
            role_pairs_lr_scale=float(str(payload.get("role_pairs_lr_scale", 1.0))),
        )
        sft_probe_lens = [b_len for b_len in sorted(manifest.buckets) if b_len <= probe_model.cfg.max_seq_len]
        sft_reducer = CoalescedGradAllReducer(probe_params, dev)

        def _cal_sft_terms(mb: object) -> LossTerms:
            mx, my, mm = cast("tuple[torch.Tensor, torch.Tensor, torch.Tensor]", mb)
            return masked_nll(probe_model.forward_action_log_probs(mx, my, mm, chunk_size=cal_chunk_size))

        with _posttrain_compile_scope(
            probe_model,
            stage="sft",
            bucket_lens=sft_probe_lens,
            dev=dev,
            payload=payload,
            output_root=output_root,
            is_primary=ctx.is_primary,
        ):
            for b_len in sft_probe_lens:
                expired = bool(stop_deadline_unix is not None and time.time() >= stop_deadline_unix)
                if bool(allreduce_any_bool_(torch.tensor(expired, device=dev, dtype=torch.bool), ctx).item()):
                    truncated = True
                    break
                avail_w = max(1, manifest.buckets[b_len].num_windows // ctx.world_size)
                cal_local_batch = microbatch_rows(b_len, min(avail_w, max(1, batch_positions // (ctx.world_size * b_len))), dev)
                b = read_batch(
                    build_dir,
                    0,
                    ctx.rank,
                    world_size=ctx.world_size,
                    bucket_len=b_len,
                    local_batch=cal_local_batch,
                    allow_wrap=allow_wrap,
                )
                x_d, y_d, m_d = b.x.to(dev), b.y.to(dev), b.mask.to(dev)
                accum_steps = max(1, batch_positions // (ctx.world_size * cal_local_batch * b_len))
                eff_accum = 1 if (not enforce_c8 and timed_iters < accum_steps) else accum_steps
                n_opt_steps = max(1, timed_iters // eff_accum)
                n_micro = n_opt_steps * eff_accum
                warm_res = step_update(
                    probe_model,
                    probe_opt,
                    sft_reducer,
                    ctx,
                    [(x_d, y_d, m_d)],
                    _cal_sft_terms,
                    params=probe_params,
                )
                if warm_res.skipped_reason == "nonfinite":
                    sft_nonfinite = True
                elif warm_res.stepped:
                    sft_final_loss = warm_res.loss
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                barrier(ctx)
                step_mbs: list[object] = [(x_d, y_d, m_d)] * eff_accum
                t_b0 = time.perf_counter()
                for _ in range(n_opt_steps):
                    st = step_update(
                        probe_model,
                        probe_opt,
                        sft_reducer,
                        ctx,
                        step_mbs,
                        _cal_sft_terms,
                        params=probe_params,
                    )
                    if st.skipped_reason == "nonfinite":
                        sft_nonfinite = True
                    elif st.stepped:
                        sft_final_loss = st.loss
                        sft_probe_steps += 1
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                dt = max(1e-6, allreduce_max_float(time.perf_counter() - t_b0, dev, ctx))
                consumed_total += int(x_d.numel()) * n_micro
                pos_per_s = (float(x_d.numel()) * n_micro) / dt
                if b_len >= 4096:
                    long_rates.append(pos_per_s)
                else:
                    short_rates.append(pos_per_s)
        del probe_opt, probe_params, probe_model, sft_reducer
        if dev.type == "cuda":  # pragma: no cover
            torch.cuda.empty_cache()

    if run_pref_probe and not truncated:
        if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
            truncated = True
        else:
            pref_probe_model = copy.deepcopy(model)
            _ = pref_probe_model.train()
            avail_pairs = max(1, manifest.pref_pairs // ctx.world_size)
            compact = payload.get("compact_simpo") is True
            cal_local_pairs = 32 if compact else microbatch_rows(manifest.pref_slot_len, avail_pairs, dev)
            batch = read_pref_batch(
                build_dir, 0, ctx.rank, world_size=ctx.world_size, slot_len=manifest.pref_slot_len,
                local_pairs=cal_local_pairs, allow_wrap=allow_wrap,
            )
            batches = _compact_simpo_batches(batch) if compact else [batch]
            positions = sum(b[0].numel() for b in batches)
            with _posttrain_compile_scope(
                pref_probe_model, stage="pref", bucket_lens=[b[0].size(1) for b in batches],
                dev=dev, payload=payload, output_root=output_root, is_primary=ctx.is_primary,
            ):
                dt_p = _time_preference_steps(
                    pref_probe_model, batches, ctx, mode=pref_mode, timed_iters=timed_iters,
                    lr=base_lr, chunk_size=cal_chunk_size,
                )
            pref_pos_s = (float(positions) * timed_iters) / dt_p
            del pref_probe_model
            if dev.type == "cuda":  # pragma: no cover
                torch.cuda.empty_cache()

    # 2. Representative rollout + verify + replay AND eval slice timing when requested and tokenizer is available.
    rl_tok_per_s = 0.0
    observed_mean_gen_tokens = 0.0
    eval_tok_per_s = 0.0
    if tok_path is not None and not truncated and (run_rl_probe or run_eval_probe):
        tok = load_verified_tokenizer(tok_path)
        bt = token_id_byte_table(tok)
        raw_sb = _resolve_sandbox_backend(
            str(payload.get("sandbox_backend", "modal" if enforce_c8 else "subprocess")),
            allow_subprocess=not enforce_c8,
        )
        metered_sb = _MeteredSandboxBackend(raw_sb)
        cal_rl_cap = int(str(payload.get("rl_max_new_tokens", 256 if enforce_c8 else 16)))
        if run_rl_probe:
            rl_tok_per_s, observed_mean_gen_tokens, truncated = _run_rl_calibration_probe(
                model,
                payload,
                ctx,
                tok=tok,
                bt=bt,
                metered_sb=metered_sb,
                build_dir=build_dir,
                manifest=manifest,
                cal_rl_cap=cal_rl_cap,
                cal_chunk_size=cal_chunk_size,
                enforce_c8=enforce_c8,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
            )

        # Timed representative eval slice.
        if run_eval_probe and not truncated:
            if run_sft_probe:
                model.cfg = replace(model.cfg, readout_gap_version=2)
            eval_slice_n = max(1, min(4, int(str(payload.get("eval_cases_per_domain", 2 if enforce_c8 else 1)))))
            eval_cap = int(str(payload.get("eval_max_new_tokens", cal_rl_cap)))
            ev_panel, ev_tasks, _, _ = build_eval_panel_and_tasks(
                tok,
                panel_id="calibrate_eval_slice",
                panel_kind="dev",
                cases_per_domain=eval_slice_n,
                seed=42,
                max_new_tokens=min(32, eval_cap),
                model_max_seq_len=model.cfg.max_seq_len,
                include_expanded=False,
            )
            # Score non-tool/non-code subset + preference cases cleanly for fast eval throughput calibration.
            slice_cases = tuple(c for c in ev_panel.cases if c.domain in {"math", "grounding", "chat", "preference"})
            slice_panel = EvalPanel("calibrate_eval_slice", "dev", slice_cases)
            t_e0 = time.perf_counter()
            ev_rep = evaluate_stage(
                model,
                slice_panel,
                lambda case, gids: _verify_eval_case(
                    case,
                    gids,
                    task_map=ev_tasks,
                    bt=bt,
                    sandbox_backend=metered_sb,
                ),
                stage="sft",
                checkpoint_sha256=parent_sha256,
                stop_deadline_unix=stop_deadline_unix,
            )
            if ev_rep.truncated_by_deadline:
                truncated = True
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_e = max(1e-6, time.perf_counter() - t_e0)
            eval_out_toks = sum(c.output_tokens for c in ev_rep.cases)
            eval_tok_per_s = float(eval_out_toks) / dt_e

    cal_flags = allreduce_any_bool_(
        torch.tensor([truncated, sft_nonfinite], device=dev, dtype=torch.bool), ctx
    )
    any_trunc, any_sft_nonfinite = cast("list[bool]", cal_flags.tolist())  # pyright: ignore[reportUnknownMemberType]
    short_pos_s = sum(short_rates) / float(len(short_rates)) if short_rates else 0.0
    long_pos_s = sum(long_rates) / float(len(long_rates)) if long_rates else short_pos_s * 0.25
    sft_probe_failed = run_sft_probe and not any_trunc and (
        any_sft_nonfinite or not math.isfinite(sft_final_loss) or sft_final_loss <= 0.0
    )
    receipt: dict[str, object] = {
        "stage": "calibrate",
        "gpu": str(payload.get("gpu", "H100!")),
        "calibrate_for": calibrate_for,
        "sft_fp8": sft_fp8_mode,
        "sft_execution": sft_execution_policy(sft_fp8_mode),
        "use_compile": dev.type == "cuda",
        "parent_sha256": parent_sha256,
        "build_id": manifest.build_id,
        "world_size": ctx.world_size,
        "batch_positions": batch_positions,
        "max_seq_len": model.cfg.max_seq_len,
        "lineage_sha256": str(payload.get("lineage_sha256", "")),
        "probes_executed": sorted(probes),
        "steps_completed": sft_probe_steps,
        "consumed_tokens": consumed_total,
        "final_loss": 0.0 if sft_probe_failed else sft_final_loss,
        "truncated_by_deadline": any_trunc,
    }
    if short_pos_s > 0.0:
        receipt["short_sft_pos_per_s"] = round(short_pos_s, 2)
        receipt["long_sft_pos_per_s"] = round(long_pos_s, 2)
    if pref_pos_s > 0.0:
        receipt["pref_pos_per_s"] = round(pref_pos_s, 2)
    if rl_tok_per_s > 0.0:
        receipt["rl_action_tok_per_s"] = round(rl_tok_per_s, 2)
        receipt["observed_mean_gen_tokens"] = round(observed_mean_gen_tokens, 2)
    if eval_tok_per_s > 0.0:
        receipt["eval_tok_per_s"] = round(eval_tok_per_s, 2)
    if any_trunc:
        receipt["stopped_early_reason"] = "wall_clock_deadline_reached"
    elif sft_probe_failed:
        receipt["stopped_early_reason"] = "calibration_sft_probe_failed"
        receipt["calibration_failed"] = True
    elif ctx.is_primary:
        receipt_rel = payload.get("calibration_receipt_relpath")
        receipt_path = (
            _resolve_path(str(receipt_rel), output_root)
            if receipt_rel
            else attempt_dir.parent / "calibration_receipt.json"
        )
        _ = atomic_write_json(receipt_path, receipt)
    return receipt


def _verify_eval_case(  # noqa: PLR0913
    case: EvalCase,
    gen_ids: tuple[int, ...],
    *,
    task_map: dict[str, Task],
    bt: Sequence[bytes],
    sandbox_backend: SandboxBackend,
    world: ToolWorldState | None = None,
    tool_failure_reason: str | None = None,
) -> VerificationVerdict:
    parsed_any = parse_assistant_turn_ids(gen_ids, bt)
    valid_stop = parsed_any.stop_reason == "im_end"
    if tool_failure_reason is not None:
        return VerificationVerdict(
            passed=False,
            score=0.0,
            valid_stop=valid_stop,
            failure_reason=f"invalid_intermediate_tool_call:{tool_failure_reason}",
        )
    task = task_map[case.case_id]
    if case.domain == "preference_generation":
        return _verify_preference_turn(task, parsed_any, sandbox_backend)
    if parsed_any.tool_calls and task.domain != "tools":
        return VerificationVerdict(passed=False, score=0.0, valid_stop=valid_stop, failure_reason="unexpected_tool_call")
    reward, reason = score_task_ids(
        task, gen_ids, world, byte_table=bt, sandbox_backend=sandbox_backend, parsed=parsed_any,
    )
    return VerificationVerdict(reward > 0.0, reward, valid_stop, reason)


def _private_task_digest(task: Task, world: ToolWorldState | None = None) -> str:
    payload: dict[str, object] = {
        "task_id": task.task_id,
        "domain": task.domain,
        "private_key": task.private_key,
        "world_total": None if world is None else world.expected_final_total,
        "world_sku": None if world is None else world.sku,
    }
    return stable_json_sha256(payload)


def _load_corpus_raw_and_long_eval(  # noqa: PLR0912, PLR0914, PLR0915
    tok: Tokenizer,
    tok_path: Path | None,
    *,
    panel_kind: Literal["dev", "locked"],
    max_seq_len: int,
    require_locked_corpus: bool,
) -> tuple[list[tuple[int, ...]], list[int], list[tuple[int, ...]], tuple[int, ...]]:
    """Load real matched v5 raw BPB windows (`eval/dev.bin`/`final.bin`) and disjoint `eval/long_docs.json` slices."""
    raw_windows: list[tuple[int, ...]] = []
    raw_bytes: list[int] = []
    long_docs: list[tuple[int, ...]] = []
    long_lens: tuple[int, ...] = ()
    if tok_path is None:
        if require_locked_corpus:
            raise ValueError("Locked evaluation requires tokenizer_path pointing to verified corpus eval artifacts")
        return raw_windows, raw_bytes, long_docs, long_lens
    eval_dir = tok_path.parent / "eval"
    raw_bin = eval_dir / ("final.bin" if panel_kind == "locked" else "dev.bin")
    if raw_bin.is_file():
        bt_path = tok_path.parent / "token_byte_lengths.bin"
        if bt_path.is_file():
            blens = np.frombuffer(bt_path.read_bytes(), dtype="<u2")
        elif require_locked_corpus:
            raise ValueError(f"Locked evaluation missing required token_byte_lengths.bin at {bt_path}")
        else:
            blens = np.asarray(token_utf8_byte_lengths(tok), dtype="<u2")
        win_len = min(max_seq_len, 2048)
        stride = win_len + 1
        arr = np.fromfile(raw_bin, dtype="<u2", count=128 * stride)
        n_win = int(arr.size) // stride
        rows_arr = arr[: n_win * stride].reshape(n_win, stride)
        rows_list = cast("list[list[int]]", rows_arr.tolist())
        for r_idx, row in enumerate(rows_list):
            raw_windows.append(tuple(row))
            n_bytes = int(np.sum(blens[rows_arr[r_idx, 1:]], dtype=np.int64))
            if n_bytes <= 0:
                raise ValueError("Raw retention requires positive UTF-8 target bytes")
            raw_bytes.append(n_bytes)
    elif require_locked_corpus:
        raise ValueError(f"Locked evaluation missing required raw eval binary at {raw_bin}")

    long_docs_path = eval_dir / "long_docs.json"
    if long_docs_path.is_file() and max_seq_len >= 2048:
        raw_ld = cast("list[dict[str, object]]", json.loads(long_docs_path.read_text(encoding="utf-8")))
        # Assign documents before context filtering so fallback cannot move one between panels.
        docs = [
            tids for row in raw_ld
            if len(tids := cast("list[int]", row["token_ids"])) >= 2049
        ]
        locked = panel_kind == "locked"
        pool = docs[32:] if locked else docs[:32]
        eff_ctx = max_seq_len
        eligible = [doc for doc in pool if len(doc) > eff_ctx]
        if len(eligible) < (64 if locked else 2):
            eff_ctx = 2048
            eligible = pool
        long_docs = [tuple(doc[: eff_ctx + 1]) for doc in eligible[:64]]
        if len(long_docs) >= 2:
            if eff_ctx >= 8192:
                long_lens = (2048, 4096, 8192)
            elif eff_ctx >= 4096:
                long_lens = (2048, 4096)
            else:
                long_lens = (1024, 2048)
    elif require_locked_corpus:
        raise ValueError(f"Locked evaluation missing required long-context artifact at {long_docs_path}")
    if require_locked_corpus and len(long_docs) < 64:
        raise ValueError(
            f"Locked evaluation requires >=64 disjoint long documents of length >= {max_seq_len + 1} "
            + f"(or >= 2049), got {len(long_docs)}"
        )
    return raw_windows, raw_bytes, long_docs, long_lens


def _load_verified_cached_public_task(cache_dir: Path, task: str) -> list[dict[str, object]]:
    p = cache_dir / f"{task}.json"
    raw = cast("dict[str, object]", json.loads(p.read_text(encoding="utf-8")))
    items = cast("list[dict[str, object]]", raw.get("items", []))
    actual_sha = stable_json_sha256(items)
    if raw.get("task") != task or not items or actual_sha != str(raw.get("sha256", "")):
        raise ValueError(f"Corrupt or unverified public eval cache for {task!r} at {p}")
    return items


def _score_cached_public_macro(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    tok: Tokenizer,
    *,
    cache_dir: Path,
    max_examples: int = 0,
    require_complete: bool = False,
    pinned: bool = False,
    details_out: dict[str, object] | None,
    stop_deadline_unix: float | None,
    timings: dict[str, float] | None = None,
) -> float | None:
    """Verify cache digests and score pinned public benchmarks including BoolQ and WikiText-103."""
    if not cache_dir.is_dir():
        if require_complete:
            raise ValueError(f"Locked evaluation missing required public eval cache directory: {cache_dir}")
        return None
    missing = [t for t in POSTTRAIN_PUBLIC_EVAL_TASKS if not (cache_dir / f"{t}.json").is_file()]
    if require_complete and missing:
        raise ValueError(f"Locked evaluation missing required cached public benchmark files: {missing}")

    accs: list[float] = []
    scored_tasks: list[str] = []
    wt_bpb: float | None = None
    metrics: dict[str, dict[str, object]] = {}
    wiki_sums: dict[str, list[float]] = {}
    lambada_sums: list[float] = []
    truncated = False
    with highest_precision_scope(), torch.no_grad():
        for task in POSTTRAIN_PUBLIC_EVAL_TASKS:
            started = time.perf_counter()
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                truncated = True
                break
            p = cache_dir / f"{task}.json"
            if not p.is_file():
                continue
            items = pinned_public_items(p, task) if pinned else _load_verified_cached_public_task(cache_dir, task)
            if max_examples > 0:
                items = items[:max_examples]
            if task == "wikitext103":
                texts = [str(r["text"]) for r in items]
                wt_lens = tuple(ln for ln in (128, 256, 512, 1024) if ln <= model.cfg.max_seq_len)
                if not wt_lens:
                    wt_lens = (max(8, model.cfg.max_seq_len),)
                tail_toks = min(32, *wt_lens)
                wt_res = evaluate_long_lm_texts(
                    model,
                    tok,
                    texts,
                    lengths=wt_lens,
                    tail_tokens=tail_toks,
                    nll_sums_out=wiki_sums,
                    stop_deadline_unix=stop_deadline_unix,
                )
                if bool(wt_res.get("truncated_by_deadline")):
                    truncated = True
                    break
                metrics[task] = wt_res
                wt_lengths = cast("dict[str, dict[str, object]]", wt_res.get("lengths", {}))
                bpb_raw = wt_lengths.get(str(max(wt_lens)), {}).get("bpb_on")
                if bpb_raw is not None:
                    wt_bpb = float(str(bpb_raw))
                scored_tasks.append(task)
            elif task == "lambada_openai":
                exs = [LambadaExample(str(r["prompt"]), str(r["target"])) for r in items]
                res = evaluate_lambada(
                    model, tok, exs, nll_sums_out=lambada_sums, stop_deadline_unix=stop_deadline_unix
                )
                if bool(res.get("truncated_by_deadline")):
                    truncated = True
                    break
                metrics[task] = res
                accs.append(float(str(res["acc"])))
                scored_tasks.append(task)
            else:
                c_exs = [
                    ChoiceExample(
                        str(r["prompt"]),
                        tuple(str(c) for c in cast("list[object]", r["choices"])),
                        int(str(r["answer"])),
                        str(r["suffix"]) if task == "winogrande" else None,
                    )
                    for r in items
                ]
                res = evaluate_choice_task(
                    model, tok, c_exs, task=task, stop_deadline_unix=stop_deadline_unix
                )
                if bool(res.get("truncated_by_deadline")):
                    truncated = True
                    break
                metrics[task] = res
                accs.append(float(str(res.get("acc_norm", res["acc"]))))
                scored_tasks.append(task)
            if timings is not None:
                timings[task] = time.perf_counter() - started
    if details_out is not None:
        if pinned:
            details_out.update(metrics=metrics, wiki_nll_sums=wiki_sums, lambada_nll_sums=lambada_sums)
        details_out["scored_tasks"] = scored_tasks
        details_out["wikitext103_bpb"] = wt_bpb
        details_out["truncated_by_deadline"] = truncated
    return None if (truncated or not accs) else sum(accs) / float(len(accs))


def targeted_preference_cases(
    tok: Tokenizer, split: Literal["dev", "locked"], seed: int, rows: Sequence[Contrast],
    *, exclusions: frozenset[str] | None = None,
) -> tuple[EvalCase, ...]:
    """Freeze the same targeted comparisons for parent screening and candidate evaluation."""
    cases: list[EvalCase] = []
    for i, row in enumerate(rows):
        if exclusions is not None and any(
            normalize_fingerprint(text) not in exclusions for text in (row.prompt, row.chosen, row.rejected)
        ):
            raise ValueError("Targeted preference panel was not frozen in this release")
        prompt = (EOD_ID, *render_generation_prefix(tok, (ChatTurn("user", row.prompt),)))
        chosen = (*prompt, *encode_literal(tok, row.chosen), IM_END_ID)
        rejected = (*prompt, *encode_literal(tok, row.rejected), IM_END_ID)
        if chosen == rejected:
            raise ValueError("Identical rendered preference branches")
        cid = f"{split}_pref_v2_{row.kind}_{seed}_{i}"
        cases.append(EvalCase(
            cid, cid, "preference", prompt, 0, chosen_ids=chosen, rejected_ids=rejected,
            private_digest=stable_json_sha256(asdict(row)),
        ))
    return tuple(cases)


def build_eval_panel_and_tasks(  # noqa: PLR0913, PLR0914
    tok: Tokenizer,
    *,
    panel_id: str,
    panel_kind: Literal["dev", "locked"],
    cases_per_domain: int,
    seed: int,
    max_new_tokens: int,
    model_max_seq_len: int = 2048,
    train_prompt_fingerprints: frozenset[str] = _NO_FINGERPRINTS,
    sft_users: SftUserIndex | None = None,
    tokenizer_path: Path | None = None,
    grounded_cases: int | None = None,
    require_locked_corpus: bool = False,
    include_fixture_raw: bool = False,
    include_expanded: bool = True,
    targeted_preferences: bool = False,
    preference_exclusions: frozenset[str] | None = None,
) -> tuple[EvalPanel, dict[str, Task], dict[str, ToolWorldState], dict[str, str]]:
    """Return the versioned panel, verifiers, initial tool worlds and case-to-family map."""
    raw_windows, raw_bytes, long_docs, long_lens = _load_corpus_raw_and_long_eval(
        tok, tokenizer_path, panel_kind=panel_kind, max_seq_len=model_max_seq_len,
        require_locked_corpus=require_locked_corpus,
    )
    use_synthetic_raw = include_fixture_raw and not raw_windows and panel_kind == "dev"
    cases: list[EvalCase] = []
    tasks: dict[str, Task] = {}
    worlds: dict[str, ToolWorldState] = {}
    families: dict[str, str] = {}
    contamination = 0

    def seen_in_training(text: str) -> bool:
        return (
            normalize_fingerprint(text) in train_prompt_fingerprints
            or (sft_users is not None and sft_users.contains(tok, text))
        )

    for item in generation_tasks(
        tok, split=panel_kind, seed=seed, count=cases_per_domain,
        long_context=model_max_seq_len >= 8192, grounded_cases=grounded_cases, expanded=include_expanded,
    ):
        task = item.task
        if (
            (train_prompt_fingerprints and not train_prompt_fingerprints.isdisjoint(task_fingerprints(task)))
            or (sft_users is not None and any(
                sft_users.contains(tok, turn.content) for turn in task.prompt_turns if turn.role == "user"
            ))
        ):
            contamination += 1
        tasks[task.task_id] = task
        families[task.task_id] = str(task.private_key["family"])
        turns = PYTHON_TOOL_MAX_TURNS + 1 if item.domain == "python_tool" else 1
        if item.world is not None:
            worlds[task.task_id] = item.world
            turns = item.world.max_turns + 1
        prompt = (EOD_ID, *render_generation_prefix(tok, task.prompt_turns))
        cases.append(EvalCase(
            task.task_id, task.group_id, item.domain, prompt, max_new_tokens=max_new_tokens,
            max_turns=turns, context_budget=item.context_budget,
            private_digest=_private_task_digest(task, item.world),
        ))
        if use_synthetic_raw and item.domain == "code":
            raw_txt = f"ARO fixture {task.task_id}: {task.private_key['golden_solution']}"
            raw_windows.append((EOD_ID, *encode_literal(tok, raw_txt)))
            raw_bytes.append(len(raw_txt.encode("utf-8")))

    if targeted_preferences:
        # The preference stage retains its own paired free-generation and ranking tasks.
        pref_rows = preference_panel(seed, panel_kind, cases_per_domain)
        targeted = targeted_preference_cases(
            tok, panel_kind, seed, pref_rows, exclusions=preference_exclusions,
        )
        cases.extend(targeted)
        for ranked, target in zip(targeted, pref_rows, strict=True):
            contamination += int(seen_in_training(target.prompt))
            task = preference_generation_task(target, ranked.case_id, max_new_tokens)
            tasks[task.task_id] = task
            families[ranked.case_id] = families[task.task_id] = target.kind
            cases.append(EvalCase(
                task.task_id, task.group_id, "preference_generation", ranked.prompt_ids,
                max_new_tokens, private_digest=_private_task_digest(task),
            ))
    else:
        for i in range(cases_per_domain):
            contrast = make_ranking_eval(seed, i, split=panel_kind)
            contamination += int(seen_in_training(contrast.prompt))
            prompt = (EOD_ID, *render_generation_prefix(tok, (ChatTurn("user", contrast.prompt),)))
            chosen = (*prompt, *encode_literal(tok, contrast.chosen), IM_END_ID)
            rejected = (*prompt, *encode_literal(tok, contrast.rejected), IM_END_ID)
            if chosen == rejected:
                raise ValueError("Ranking alternatives render identically")
            cid = f"{panel_kind}_rank_{seed}_{i}"
            families[cid] = contrast.family
            cases.append(EvalCase(
                cid, contrast.group_id, "preference", prompt, 0, chosen_ids=chosen, rejected_ids=rejected,
                private_digest=stable_json_sha256(asdict(contrast)),
            ))
    if len(families) != len(cases) or len({c.prompt_ids for c in cases if c.domain != "preference_generation"}) != (
        len(cases) - (cases_per_domain if targeted_preferences else 0)
    ):
        raise ValueError("Duplicate evaluation case ID or rendered prompt")
    panel = EvalPanel(
        panel_id=panel_id, panel_kind=panel_kind, cases=tuple(cases),
        verifier_version=f"{PANEL_VERSION}-pref" if targeted_preferences else PANEL_VERSION,
        raw_windows=tuple(raw_windows), raw_window_utf8_bytes=tuple(raw_bytes),
        long_docs=tuple(long_docs), long_context_lens=long_lens, contamination_hits=contamination,
    )
    return panel, tasks, worlds, families


def _merge_sharded_eval_reports(  # noqa: PLR0913
    full_panel: EvalPanel,
    stage: str,
    checkpoint_sha256: str,
    shard_reports: list[StageEvalReport],
    public_macro: float | None,
    *,
    panel_sha256: str,
) -> StageEvalReport:
    """Reassemble rank-sharded `StageEvalReport`s into one exact canonical report matching `full_panel`."""
    all_cases: list[EvalCaseResult] = []
    for rep in shard_reports:
        all_cases.extend(rep.cases)
    order = {c.case_id: idx for idx, c in enumerate(full_panel.cases)}
    all_cases.sort(key=lambda r: order[r.case_id])
    primary_rep = shard_reports[0]
    merged = StageEvalReport(
        stage=stage,
        checkpoint_sha256=checkpoint_sha256,
        panel_id=full_panel.panel_id,
        panel_sha256=panel_sha256,
        panel_kind=full_panel.panel_kind,
        domains=summarize_cases(all_cases),
        cases=tuple(all_cases),
        public_macro=public_macro,
        raw_bpb=primary_rep.raw_bpb,
        raw_nll_sum=primary_rep.raw_nll_sum,
        raw_scored_targets=primary_rep.raw_scored_targets,
        raw_scored_utf8_bytes=primary_rep.raw_scored_utf8_bytes,
        raw_window_nll_sums=primary_rep.raw_window_nll_sums,
        long_window_nll_sums=primary_rep.long_window_nll_sums,
        long_context_intact_nll=primary_rep.long_context_intact_nll,
        long_context_corrupted_nll=primary_rep.long_context_corrupted_nll,
        long_context_doc_count=primary_rep.long_context_doc_count,
        contamination_hits=full_panel.contamination_hits,
        truncated_by_deadline=any(r.truncated_by_deadline for r in shard_reports),
    )
    validate_eval_roster(full_panel, merged)
    return merged


def _report_flag(row: dict[str, object], key: str) -> bool:
    value = row[key]
    if not isinstance(value, bool):
        raise TypeError(f"Expected a boolean for {key} in evaluation report")
    return value


def _stage_eval_report_from_dict(raw: dict[str, object]) -> StageEvalReport:
    domains_raw = cast("dict[str, dict[str, object]]", raw["domains"])
    domains = {
        k: DomainMetrics(
            domain=str(v["domain"]),
            eligible=int(str(v["eligible"])),
            passed=int(str(v["passed"])),
            pass_rate=float(str(v["pass_rate"])),
            mean_score=float(str(v["mean_score"])),
            valid_stop_rate=float(str(v["valid_stop_rate"])),
            mean_output_tokens=float(str(v["mean_output_tokens"])),
        )
        for k, v in domains_raw.items()
    }
    cases = tuple(
        EvalCaseResult(
            case_id=str(c["case_id"]),
            group_id=str(c["group_id"]),
            domain=cast("EvalDomain", str(c["domain"])),
            passed=_report_flag(c, "passed"),
            score=float(str(c["score"])),
            valid_stop=_report_flag(c, "valid_stop"),
            output_tokens=int(str(c["output_tokens"])),
            failure_reason=None if c["failure_reason"] is None else str(c["failure_reason"]),
            context_budget=int(str(c["context_budget"])),
            chosen_sum=None if c.get("chosen_sum") is None else float(str(c["chosen_sum"])),
            rejected_sum=None if c.get("rejected_sum") is None else float(str(c["rejected_sum"])),
        )
        for c in cast("list[dict[str, object]]", raw["cases"])
    )
    per_doc = cast("dict[str, list[float]] | None", raw.get("long_window_nll_sums"))
    lc_i_raw = raw["long_context_intact_nll"]
    lc_c_raw = raw["long_context_corrupted_nll"]
    return StageEvalReport(
        stage=str(raw["stage"]),
        checkpoint_sha256=str(raw["checkpoint_sha256"]),
        panel_id=str(raw["panel_id"]),
        panel_sha256=str(raw["panel_sha256"]),
        panel_kind=cast("Literal['dev', 'locked']", str(raw["panel_kind"])),
        domains=domains,
        cases=cases,
        public_macro=None if raw["public_macro"] is None else float(str(raw["public_macro"])),
        raw_bpb=None if raw["raw_bpb"] is None else float(str(raw["raw_bpb"])),
        raw_nll_sum=float(str(raw["raw_nll_sum"])),
        raw_scored_targets=int(str(raw["raw_scored_targets"])),
        raw_scored_utf8_bytes=int(str(raw["raw_scored_utf8_bytes"])),
        raw_window_nll_sums=tuple(cast("list[float]", raw.get("raw_window_nll_sums", []))),
        long_window_nll_sums=None if per_doc is None else {k: tuple(v) for k, v in per_doc.items()},
        retention_sha256=str(raw.get("retention_sha256", "")),
        long_context_intact_nll=(
            None
            if lc_i_raw is None
            else {int(str(k)): float(str(v)) for k, v in cast("dict[object, object]", lc_i_raw).items()}
        ),
        long_context_corrupted_nll=(
            None
            if lc_c_raw is None
            else {int(str(k)): float(str(v)) for k, v in cast("dict[object, object]", lc_c_raw).items()}
        ),
        long_context_doc_count=int(str(raw["long_context_doc_count"])),
        contamination_hits=int(str(raw["contamination_hits"])),
        truncated_by_deadline=_report_flag(raw, "truncated_by_deadline"),
    )


def _load_reference_report(path: Path, expected_sha: object) -> StageEvalReport:
    """Bind the scored report to the requested checkpoint before running a comparison."""
    if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("reference_report_path requires a valid reference_sha256")
    if not path.is_file():
        raise ValueError(f"Missing required reference_report_path at {path}")
    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    report = cast("dict[str, object]", raw.get("report", raw))
    if report.get("checkpoint_sha256") != expected_sha or raw.get("checkpoint_sha256", expected_sha) != expected_sha:
        raise ValueError(f"Reference report checkpoint_sha256 does not match reference_sha256 at {path}")
    return _stage_eval_report_from_dict(report)


def _rate_bucket(cases: Sequence[EvalCaseResult]) -> dict[str, object]:
    total = len(cases)
    passed = sum(1 for c in cases if c.passed)
    return {
        "passed": passed,
        "total": total,
        "pass_rate": passed / float(total),
    }


def _failure_reason_counts(cases: Sequence[EvalCaseResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in cases:
        if not c.passed:
            key = c.failure_reason or "unknown"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _summarize_math_diagnostics(math_cases: Sequence[EvalCaseResult]) -> dict[str, object]:
    math_by_level: dict[str, list[EvalCaseResult]] = {
        lvl: [] for lvl in ("math_l1", "math_l2", "math_l3")
    }
    for c in math_cases:
        if c.case_id[7:8] == "_" and (lvl := c.case_id[:7]) in math_by_level:
            math_by_level[lvl].append(c)
    by_level: dict[str, object] = {
        lvl: _rate_bucket(sub) for lvl, sub in math_by_level.items() if sub
    }
    all_levels_nonzero = all(
        bool(sub) and any(c.passed for c in sub) for sub in math_by_level.values()
    )
    return {
        **_rate_bucket(math_cases),
        "by_level": by_level,
        "all_levels_nonzero": all_levels_nonzero,
        "failure_reasons": _failure_reason_counts(math_cases),
    }


def _summarize_grounding_diagnostics(grounding_cases: Sequence[EvalCaseResult]) -> dict[str, object]:
    grounding_by_var: dict[str, list[EvalCaseResult]] = {
        var: [] for var in ("missing", "normal", "swapped", "reordered")
    }
    answerable_sub: list[EvalCaseResult] = []
    for c in grounding_cases:
        _, sep, suffix = c.case_id.rpartition("_")
        if sep and suffix in grounding_by_var:
            grounding_by_var[suffix].append(c)
        if not (sep and suffix == "missing"):
            answerable_sub.append(c)
    by_variant: dict[str, dict[str, object]] = {
        var: _rate_bucket(sub) for var, sub in grounding_by_var.items() if sub
    }
    g_diag: dict[str, object] = {
        **_rate_bucket(grounding_cases),
        "by_variant": by_variant,
        "failure_reasons": _failure_reason_counts(grounding_cases),
    }
    if answerable_sub:
        g_diag["answerable"] = _rate_bucket(answerable_sub)
        g_diag["answerable_failure_reasons"] = _failure_reason_counts(answerable_sub)
    if "missing" in by_variant:
        g_diag["missing"] = dict(by_variant["missing"])
    return g_diag


def _summarize_preference_generations(
    cases: Sequence[EvalCaseResult], ranks: Sequence[EvalCaseResult],
    task_map: dict[str, Task],
) -> dict[str, object]:
    ranked = {r.case_id: r.passed for r in ranks}

    def _counts(rows: Sequence[EvalCaseResult]) -> dict[str, object]:
        return {
            **_rate_bucket(rows),
            "matched_rankings": sum(c.group_id in ranked for c in rows),
            "ranking_wins": sum(ranked.get(c.group_id, False) for c in rows),
            "ranking_wins_without_generation_pass": sum(
                ranked.get(c.group_id, False) and not c.passed for c in rows
            ),
            "failure_reasons": _failure_reason_counts(rows),
        }

    by_family: dict[str, list[EvalCaseResult]] = {}
    for case in cases:
        name = str(task_map[case.case_id].private_key["preference_kind"])
        by_family.setdefault(name, []).append(case)
    return {**_counts(cases), "by_family": {k: _counts(v) for k, v in by_family.items()}}


def _capability_diagnostics(report: StageEvalReport, families: dict[str, str]) -> dict[str, object]:
    """Expose concentration and paired success, without treating variations as independent problems."""
    cells: dict[str, dict[str, dict[str, list[bool]]]] = {}
    for case in report.cases:
        family = families[case.case_id]
        groups = cells.setdefault(case.domain, {}).setdefault(family, {})
        groups.setdefault(case.group_id, []).append(case.passed)
    result: dict[str, object] = {}
    for domain, by_family in sorted(cells.items()):
        details: dict[str, dict[str, int | float]] = {}
        rates: list[float] = []
        for name, groups in sorted(by_family.items()):
            pairs = [values for values in groups.values() if len(values) == 2]
            rates.append(math.fsum(sum(vals) / len(vals) for vals in groups.values()) / len(groups))
            details[name] = {
                "cases": sum(map(len, groups.values())),
                "passed": sum(sum(vals) for vals in groups.values()),
                "groups": len(groups),
                "group_mean": rates[-1],
                "pairs": len(pairs),
                "both_passed": sum(all(vals) for vals in pairs),
                "one_passed": sum(vals[0] != vals[1] for vals in pairs),
                "neither_passed": sum(not any(vals) for vals in pairs),
            }
        counts = ("cases", "passed", "groups", "pairs", "both_passed", "one_passed", "neither_passed")
        result[domain] = {
            "families": details,
            "family_mean": math.fsum(rates) / len(rates),
            **{key: sum(row[key] for row in details.values()) for key in counts},
        }
    return result


def _summarize_eval_domain_diagnostics(
    report: StageEvalReport, task_map: dict[str, Task],
) -> dict[str, object]:
    """Summarize per-level math, per-variant grounding, warehouse chain, and failure-reason diagnostics."""
    by_dom: dict[str, list[EvalCaseResult]] = {}
    for c in report.cases:
        by_dom.setdefault(c.domain, []).append(c)

    out: dict[str, object] = {}
    if generations := by_dom.get("preference_generation"):
        out["preference_generation"] = _summarize_preference_generations(
            generations, by_dom.get("preference", ()), task_map,
        )
    if math_cases := by_dom.get("math"):
        out["math"] = _summarize_math_diagnostics(math_cases)
    if grounding_cases := by_dom.get("grounding"):
        out["grounding"] = _summarize_grounding_diagnostics(grounding_cases)
    if tools_cases := by_dom.get("tools"):
        chain_ok = sum(1 for c in tools_cases if is_tools_chain_ok(c))
        json_mismatch_count = sum(
            1 for c in tools_cases if not c.passed and c.failure_reason == "final_json_mismatch"
        )
        out["tools"] = {
            **_rate_bucket(tools_cases),
            "chain_passed": chain_ok,
            "chain_pass_rate": chain_ok / float(len(tools_cases)),
            "json_mismatch_count": json_mismatch_count,
            "failure_reasons": _failure_reason_counts(tools_cases),
        }
    for domain in ("chat", "chat_broad", "code", "code_broad", "python_tool"):
        if rows := by_dom.get(domain):
            out[domain] = {**_rate_bucket(rows), "failure_reasons": _failure_reason_counts(rows)}
    return out


def _build_chat_transcript_record(
    case: EvalCase,
    gen_ids: tuple[int, ...],
    verdict: VerificationVerdict,
    *,
    tok: Tokenizer,
    bt: Sequence[bytes],
) -> dict[str, object]:
    """Build a JSON-serializable transcript record for a dev/locked `chat` or `chat_broad` case."""
    parsed = parse_assistant_turn_ids(gen_ids, bt)
    return {
        "case_id": case.case_id,
        "domain": case.domain,
        "group_id": case.group_id,
        "passed": verdict.passed,
        "failure_reason": verdict.failure_reason,
        "stop_reason": parsed.stop_reason,
        "output_tokens": len(gen_ids),
        "prompt": tok.decode(list(case.prompt_ids), skip_special_tokens=False),
        "raw_output": tok.decode(list(gen_ids), skip_special_tokens=False),
        "content": parsed.content,
    }


def _collect_ordered_chat_transcripts(
    panel: EvalPanel,
    local_transcripts: dict[str, dict[str, object]],
    ctx: DistributedContext,
) -> list[dict[str, object]]:
    """Gather rank-local chat transcripts and return them in canonical `panel.cases` order."""
    merged = {k: v for shard in all_gather_objects(local_transcripts, ctx) for k, v in shard.items()}
    return [merged[c.case_id] for c in panel.cases if c.case_id in merged]


def _shard_eval_panel(panel: EvalPanel, ctx: DistributedContext) -> EvalPanel:
    """Slice `panel.cases` across distributed ranks while keeping raw/long-doc scoring on rank 0."""
    return replace(
        panel,
        cases=tuple(c for i, c in enumerate(panel.cases) if i % ctx.world_size == ctx.rank),
        raw_windows=panel.raw_windows if ctx.is_primary else (),
        raw_window_utf8_bytes=panel.raw_window_utf8_bytes if ctx.is_primary else (),
        long_docs=panel.long_docs if ctx.is_primary else (),
        long_context_lens=panel.long_context_lens if ctx.is_primary else (),
    )


def _record_chat_transcript_if_needed(
    chat_transcripts_out: list[dict[str, object]] | None,
    local_chat_transcripts: dict[str, dict[str, object]],
    lock: threading.Lock,
    rec_args: tuple[EvalCase, tuple[int, ...], VerificationVerdict, Tokenizer, Sequence[bytes]],
) -> None:
    case, gen_ids, verdict, tok, bt = rec_args
    if chat_transcripts_out is None or case.domain not in {"chat", "chat_broad"}:
        return
    rec = _build_chat_transcript_record(case, gen_ids, verdict, tok=tok, bt=bt)
    with lock:
        local_chat_transcripts[case.case_id] = rec


def _write_dev_preference_evidence(  # noqa: PLR0913, PLR0917
    directory: Path, role: Literal["parent", "candidate"], panel: EvalPanel,
    report: StageEvalReport, task_map: dict[str, Task], records: Sequence[dict[str, object]], tok: Tokenizer,
) -> None:
    """Publish the dev-only paired evidence with visible answers and independent stop fields."""
    if panel.panel_kind != "dev" or report.panel_kind != "dev" or report.truncated_by_deadline:
        raise ValueError("Preference exports require a complete dev report")
    by_id = {r.case_id: r for r in report.cases}
    captured = {str(r["case_id"]): r for r in records}
    ranks = [c for c in panel.cases if c.domain == "preference"]
    if len(captured) != len(records) or set(captured) != {f"{c.case_id}_generation" for c in ranks}:
        raise ValueError("Incomplete preference generation evidence")
    roster: list[dict[str, object]] = []
    scores: list[dict[str, object]] = []
    protocol = stable_json_sha256({"panel": report.panel_sha256, "scoring": "fp32_greedy_mean_im_end_v2"})
    for c in ranks:
        rank = by_id[c.case_id]
        gen = by_id[f"{c.case_id}_generation"]
        rec = captured[gen.case_id]
        task = task_map[gen.case_id]
        if c.chosen_ids is None or c.rejected_ids is None or rank.chosen_sum is None or rank.rejected_sum is None:
            raise ValueError("Missing preference branch scores")
        if gen.group_id != c.case_id or (rec["stop_reason"] == "im_end") != gen.valid_stop:
            raise ValueError("Mismatched preference case or stop reason")
        if (not isinstance(rec["content_passed"], bool)
            or (rec["tool_calls"] != 0 and rec["content_passed"])
            or (rec["content_passed"] and gen.valid_stop) != gen.passed):
            raise ValueError("Preference generation evidence disagrees with its report")
        shared = {
            "id": c.case_id, "panel": report.panel_sha256,
            "chosen_tokens": len(c.chosen_ids) - len(c.prompt_ids),
            "rejected_tokens": len(c.rejected_ids) - len(c.prompt_ids),
        }
        roster.append({
            **shared, "group_id": c.group_id, "family": task.private_key["preference_kind"],
            "prompt": task.prompt_turns[0].content,
            "chosen": tok.decode(list(c.chosen_ids[len(c.prompt_ids):-1]), skip_special_tokens=False),
            "rejected": tok.decode(list(c.rejected_ids[len(c.prompt_ids):-1]), skip_special_tokens=False),
        })
        scores.append({
            **shared, "protocol": protocol, "checkpoint": report.checkpoint_sha256,
            "chosen_sum": rank.chosen_sum, "rejected_sum": rank.rejected_sum,
            "passed": rec["content_passed"], "valid_stop": gen.valid_stop,
            "output_tokens": gen.output_tokens, "generated": rec["content"],
            "stop_reason": rec["stop_reason"], "tool_calls": rec["tool_calls"],
            "failure_reason": gen.failure_reason,
        })
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, rows in (("roster", roster), (role, scores)):
        dest = directory / f"{name}.jsonl"
        tmp = dest.with_suffix(".jsonl.tmp")
        _ = tmp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
        _ = tmp.replace(dest)


def _run_eval_stage(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    tok: Tokenizer,
    tok_path: Path | None,
    tok_sha: str,
    corpus_sha: str,
    build_dir: Path | None,
    manifest: PostTrainManifest | None,
    checkpoint_sha256: str,
    dev: torch.device,
    data_root: Path,
    output_root: Path,
    attempt_dir: Path,
    stop_deadline_unix: float | None,
    assessment: Assessment | None = None,
) -> dict[str, object]:
    panel_kind = cast("Literal['dev', 'locked']", str(payload.get("eval_panel", "dev")))
    default_cases = LOCKED_EVAL_CASES_PER_DOMAIN if panel_kind == "locked" else 4
    cases_per_domain = int(str(payload.get("eval_cases_per_domain", default_cases)))
    grounded_cases_raw = payload.get("eval_grounded_cases")
    grounded_cases = None if grounded_cases_raw is None else int(str(grounded_cases_raw))
    seed = int(str(payload.get("seed", 42)))
    default_eval_cap = min(DEFAULT_EVAL_MAX_NEW_TOKENS, max(32, model.cfg.max_seq_len - 256))
    max_new_tokens = int(str(payload.get("eval_max_new_tokens", default_eval_cap)))
    eval_stage_name = cast("StageName", str(payload.get("eval_stage", "sft")))
    bt = token_id_byte_table(tok)
    enforce_c8 = bool(payload.get("enforce_c8_contract", True))
    allow_fixture = bool(payload.get("allow_fixture"))
    if panel_kind not in {"dev", "locked"} or (enforce_c8 and allow_fixture):
        raise ValueError("Invalid evaluation panel or production fixture override")
    require_locked_evidence = panel_kind == "locked" and not allow_fixture
    public_limit = 0 if panel_kind == "locked" else int(str(payload.get("public_eval_max_examples", 0)))
    raw_backend = _resolve_sandbox_backend(
        str(payload.get("sandbox_backend", "modal")),
        allow_subprocess=not enforce_c8,
    )
    metered_backend = _MeteredSandboxBackend(raw_backend)
    if assessment is not None:
        qualify_sandbox_backend(metered_backend)
    exclusions = _load_build_exclusions(
        build_dir,
        manifest=manifest,
        expected_seed=None if allow_fixture else seed,
        min_cases_per_domain=None if allow_fixture else cases_per_domain,
    )

    # Verify exclusions across ALL scheduled RL batches (not just the first 16 prompts!).
    rl_batches = max(1, int(str(payload.get("rl_rollout_batches", 1))))
    rl_ppb = max(4, int(str(payload.get("rl_prompts_per_batch", 16))))
    train_fp_set: set[str] = set()
    for b_idx in range(rl_batches):
        batch_tasks, _ = _make_rl_task_batch(
            tok,
            seed=seed,
            batch_idx=b_idx,
            prompts_per_batch=rl_ppb,
            max_new_tokens=max_new_tokens,
            model_max_seq_len=model.cfg.max_seq_len,
            excluded_fingerprints=exclusions,
            compute_max_new_tokens=False,
        )
        for t_tr in batch_tasks:
            train_fp_set |= task_fingerprints(t_tr)
    train_fps = frozenset(train_fp_set)

    # Older releases predate this panel. Check every packed user turn alongside the RL roster.
    sft_users = (
        index_sft_users(build_dir, manifest, tok)
        if eval_stage_name == "sft" and build_dir is not None and manifest is not None and manifest.buckets
        else None
    )
    panel, task_map, world_map, families = build_eval_panel_and_tasks(
        tok,
        panel_id=f"aro_eval_{panel_kind}_{seed}",
        panel_kind=panel_kind,
        cases_per_domain=cases_per_domain,
        seed=seed,
        max_new_tokens=max_new_tokens,
        model_max_seq_len=model.cfg.max_seq_len,
        train_prompt_fingerprints=train_fps,
        sft_users=sft_users,
        tokenizer_path=tok_path,
        grounded_cases=grounded_cases,
        require_locked_corpus=require_locked_evidence,
        include_fixture_raw=allow_fixture and not enforce_c8,
        targeted_preferences=eval_stage_name == "pref",
        preference_exclusions=exclusions if build_dir is not None and not allow_fixture else None,
    )
    pub_cache_dir = (
        _resolve_path(str(payload["public_eval_cache_dir"]), data_root)
        if payload.get("public_eval_cache_dir")
        else PUBLIC_EVAL_CACHE_DIR
    )
    retention_root = output_root / "posttrain" / "eval_cache" / "retention"
    retention = None
    if enforce_c8:
        retention = freeze_retention_inputs(
            panel, tok, tok_path, pub_cache_dir, max_examples=public_limit,
            sandbox=str(payload.get("sandbox_backend", "modal")),
            runtime=f"{torch.__version__}-{dev.type}-{ctx.world_size}",
        )
        panel = replace(panel, verifier_version=f"{panel.verifier_version}-{retention.sha256}")
    panel_sha = panel.sha256()
    export_dev_preferences = panel_kind == "dev" and eval_stage_name == "pref"
    evidence_dir = attempt_dir / "dev_preference"
    ref_rep_raw = payload.get("reference_report_path")
    ref_report = None
    if ref_rep_raw and payload.get("baseline_checkpoint"):
        ref_report = _load_reference_report(
            _resolve_path(str(ref_rep_raw), output_root), payload.get("reference_sha256")
        )
        if ref_report.panel_sha256 != panel_sha:
            raise ValueError("Reference and child reports must come from the exact same frozen panel")
        validate_eval_roster(panel, ref_report)
        if retention is not None:
            validate_retention(retention_root, retention, ref_report)

    def _run_eval_for(  # noqa: PLR0915
        mdl: AROLanguageModel,
        ckpt_sha: str,
        pub_details_out: dict[str, object] | None = None,
        chat_transcripts_out: list[dict[str, object]] | None = None,
        *,
        preference_answers: list[dict[str, object]] | None = None,
    ) -> StageEvalReport:
        if retention is not None:
            mdl.cfg = replace(mdl.cfg, readout_gap_version=2)
        if assessment is not None:
            _ = mdl.eval()
            assessment.qualify(mdl, ckpt_sha, check_decode=True)
        active_worlds: dict[str, ToolWorldState] = dict(world_map)
        python_states = {
            case.case_id: PythonToolState(str(task_map[case.case_id].private_key["expected_answer"]))
            for case in panel.cases if case.domain == "python_tool"
        }
        failed_tool_reasons: dict[str, str] = {}
        local_chat_transcripts: dict[str, dict[str, object]] = {}
        local_answers: dict[str, dict[str, object]] = {}
        tool_state_lock = threading.Lock()

        def _respond_tool(
            case: EvalCase, turn_ids: tuple[int, ...], turn_idx: int
        ) -> tuple[int, ...] | None:
            if case.domain == "python_tool":
                host_ids, err = step_python_tool_turn(
                    turn_ids,
                    bt,
                    tok,
                    backend=metered_backend,
                    state=python_states[case.case_id],
                    allow_tool_calls=(turn_idx < PYTHON_TOOL_MAX_TURNS),
                )
            else:
                with tool_state_lock:
                    cur_w = active_worlds[case.case_id]
                next_w, host_ids, err = step_tool_world_turn(cur_w, turn_ids, bt, tok)
                if host_ids is not None:
                    with tool_state_lock:
                        active_worlds[case.case_id] = next_w
            if err is not None and not err.startswith("bad_stop:"):
                with tool_state_lock:
                    failed_tool_reasons[case.case_id] = err
            return host_ids

        def _verify(case: EvalCase, gen_ids: tuple[int, ...]) -> VerificationVerdict:
            with tool_state_lock:
                cur_world = active_worlds.get(case.case_id)
                tool_err = failed_tool_reasons.get(case.case_id)
            verdict = _verify_eval_case(
                case,
                gen_ids,
                task_map=task_map,
                bt=bt,
                sandbox_backend=metered_backend,
                world=cur_world,
                tool_failure_reason=tool_err,
            )
            _record_chat_transcript_if_needed(
                chat_transcripts_out, local_chat_transcripts, tool_state_lock, (case, gen_ids, verdict, tok, bt)
            )
            if preference_answers is not None and case.domain == "preference_generation":
                visible = parse_assistant_turn_ids(gen_ids, bt)
                with tool_state_lock:
                    local_answers[case.case_id] = {
                        "case_id": case.case_id, "content_passed": verdict.content_passed,
                        "content": visible.content, "stop_reason": visible.stop_reason,
                        "tool_calls": len(visible.tool_calls),
                    }
            return verdict

        pub_details = {} if pub_details_out is None else pub_details_out
        pub_macro = (
            _score_cached_public_macro(
                mdl,
                tok,
                cache_dir=pub_cache_dir,
                max_examples=public_limit,
                require_complete=require_locked_evidence or enforce_c8,
                pinned=enforce_c8,
                details_out=pub_details,
                stop_deadline_unix=stop_deadline_unix,
            )
            if ctx.is_primary
            else None
        )
        pub_trunc = bool(pub_details.get("truncated_by_deadline", False))
        if bool(allreduce_any_bool_(torch.tensor(pub_trunc, device=dev, dtype=torch.bool), ctx).item()):
            return StageEvalReport(
                stage=eval_stage_name,
                checkpoint_sha256=ckpt_sha,
                panel_id=panel.panel_id,
                panel_sha256=panel_sha,
                panel_kind=panel.panel_kind,
                domains={},
                cases=(),
                public_macro=None,
                contamination_hits=panel.contamination_hits,
                truncated_by_deadline=True,
            )

        # Shard cases across ALL ranks (zero idle GPUs!).
        local_rep = evaluate_stage(
            mdl,
            _shard_eval_panel(panel, ctx),
            _verify,
            stage=eval_stage_name,
            checkpoint_sha256=ckpt_sha,
            tool_responder=_respond_tool,
            stop_deadline_unix=stop_deadline_unix,
            panel_sha256=panel_sha,
            use_compile=dev.type == "cuda",
            graph_decode=assessment is not None,
        )
        rep = _merge_sharded_eval_reports(
            panel,
            eval_stage_name,
            ckpt_sha,
            all_gather_objects(local_rep, ctx),
            pub_macro,
            panel_sha256=panel_sha,
        )
        if retention is not None and ctx.is_primary and not rep.truncated_by_deadline:
            rep = persist_retention(retention_root, retention, rep, pub_details)
            for key in ("metrics", "wiki_nll_sums", "lambada_nll_sums"):
                del pub_details[key]
            pub_details["inputs_sha256"] = retention.sha256
            pub_details["retention_sha256"] = rep.retention_sha256
        if assessment is not None:
            digest = atomic_write_json(attempt_dir / "reports" / f"{ckpt_sha}.json", asdict(rep))
            assessment.progress({
                "report_sha256": digest, "checkpoint_sha256": ckpt_sha, "panel_sha256": panel_sha,
                "cases": len(rep.cases), "retention_sha256": rep.retention_sha256,
            })
        if chat_transcripts_out is not None:
            chat_transcripts_out.extend(_collect_ordered_chat_transcripts(panel, local_chat_transcripts, ctx))
        if preference_answers is not None:
            preference_answers.extend(_collect_ordered_chat_transcripts(panel, local_answers, ctx))
        return rep

    child_pub_details: dict[str, object] = {}
    child_chat_transcripts: list[dict[str, object]] = []
    child_answers: list[dict[str, object]] = []
    child_report = _run_eval_for(
        model,
        checkpoint_sha256,
        child_pub_details,
        child_chat_transcripts,
        preference_answers=child_answers if export_dev_preferences else None,
    )
    out: dict[str, object] = {
        "stage": "eval",
        "eval_stage": eval_stage_name,
        "checkpoint": str(payload["parent_checkpoint"]),
        "checkpoint_sha256": checkpoint_sha256,
        "report": asdict(child_report),
        "domain_diagnostics": _summarize_eval_domain_diagnostics(child_report, task_map),
        "verifier_version": panel.verifier_version,
        "capabilities": _capability_diagnostics(child_report, families),
        "sft_user_turns_checked": sft_users.turn_count if sft_users is not None else None,
        "public_eval_details": child_pub_details,
        "promoted": False,
    }
    if ctx.is_primary and child_chat_transcripts:
        attempt_dir.mkdir(parents=True, exist_ok=True)
        chat_transcripts_path = attempt_dir / f"{panel_kind}_chat_transcripts.jsonl"
        chat_tmp = chat_transcripts_path.with_suffix(".jsonl.tmp")
        _ = chat_tmp.write_text(
            "".join(json.dumps(rec, sort_keys=True) + "\n" for rec in child_chat_transcripts),
            encoding="utf-8",
        )
        _ = chat_tmp.replace(chat_transcripts_path)
        out["chat_transcripts_path"] = str(chat_transcripts_path)
    if child_report.truncated_by_deadline:
        out["stopped_early_reason"] = "wall_clock_deadline_reached"
        out["sandbox_spend_usd"] = _global_sandbox_spend_usd(metered_backend, ctx, dev)
        if ctx.is_primary:
            _ = atomic_write_json(attempt_dir / "eval_report.json", out)
        return out

    if ctx.is_primary and export_dev_preferences:
        role = "candidate" if payload.get("baseline_checkpoint") else "parent"
        _write_dev_preference_evidence(evidence_dir, role, panel, child_report, task_map, child_answers, tok)
        out["dev_preference_path"] = str(evidence_dir)

    def _eval_or_load_cached_checkpoint_report(  # noqa: PLR0912
        ckpt_raw: str,
        *,
        expected_sha: object,
        label: str,
        write_index: bool,
    ) -> tuple[StageEvalReport | None, bool, bool]:
        """Evaluate or load a SHA-256-verified cached `StageEvalReport` for a comparison checkpoint."""
        ckpt_p = _resolve_path(ckpt_raw, output_root)
        if not ckpt_p.is_file():
            ckpt_p = _resolve_path(ckpt_raw, data_root)
        if not ckpt_p.is_file():
            raise ValueError(f"Missing required {label} checkpoint at {ckpt_p}")
        if enforce_c8 and expected_sha is None:
            raise ValueError(f"Production {label} requires explicit sha256")
        sha_key = str(expected_sha).strip().lower() if expected_sha is not None else sha256_file(ckpt_p)
        if enforce_c8 and sha256_file(ckpt_p) != sha_key:
            raise ValueError(f"{label} checkpoint bytes changed")
        cache_key = stable_json_sha256(
            {
                "cache_version": eval_baseline_cache_version(eval_stage_name),
                "baseline_sha256": sha_key,
                "panel_sha256": panel_sha,
                "public_eval_max_examples": public_limit,
                "eval_stage": eval_stage_name,
                "baseline_public_macro": None,  # Always null; kept so that existing cache keys stay valid.
            }
        )[:24]
        cache_file = output_root / "posttrain" / "eval_cache" / f"{cache_key}.json"
        cached_rep: StageEvalReport | None = None
        answers: list[dict[str, object]] = []
        reuse_dev = panel_kind == "dev" and eval_stage_name in {"pref", "rl"}
        if ctx.is_primary and (assessment is None or reuse_dev) and cache_file.is_file():
            raw_cached = cast("dict[str, object]", json.loads(cache_file.read_text(encoding="utf-8")))
            if raw_cached.pop("cache_sha256", None) != stable_json_sha256(raw_cached):
                raise ValueError("Evaluation cache digest mismatch")
            cand_cached = _stage_eval_report_from_dict(raw_cached)
            if (
                cand_cached.checkpoint_sha256 == sha_key
                and cand_cached.panel_sha256 == panel_sha
                and not cand_cached.truncated_by_deadline
            ):
                validate_eval_roster(panel, cand_cached)
                if retention is not None:
                    validate_retention(retention_root, retention, cand_cached)
                cached_rep = cand_cached
                if export_dev_preferences and write_index:
                    answers = cast("list[dict[str, object]]", raw_cached["dev_preference_answers"])
                    if stable_json_sha256(answers) != raw_cached.get("dev_preference_answers_sha256"):
                        raise ValueError("Cached preference answers failed their digest check")
                    _write_dev_preference_evidence(evidence_dir, "parent", panel, cand_cached, task_map, answers, tok)
        hit = cached_rep is not None
        if bool(allreduce_any_bool_(torch.tensor(hit, device=dev, dtype=torch.bool), ctx).item()):
            return cached_rep, True, False
        eval_model, eval_meta = load_strict_fp32_master(
            ckpt_p, None if expected_sha is None else str(expected_sha), dev
        )
        _ = _validate_checkpoint_lineage(
            eval_model,
            eval_meta,
            enforce_c8=enforce_c8,
            expected_max_seq_len=None,
            expected_tok_sha=tok_sha,
            expected_corpus_sha=corpus_sha or None,
            label=label,
        )
        rep = _run_eval_for(
            eval_model,
            str(eval_meta["checkpoint_sha256"]),
            preference_answers=answers if export_dev_preferences else None,
        )
        del eval_model
        if rep.truncated_by_deadline:
            return None, False, True
        if ctx.is_primary:
            cache_data = asdict(rep)
            if export_dev_preferences:
                cache_data["dev_preference_answers"] = answers
                cache_data["dev_preference_answers_sha256"] = stable_json_sha256(answers)
                if write_index:
                    _write_dev_preference_evidence(evidence_dir, "parent", panel, rep, task_map, answers, tok)
            cache_data["cache_sha256"] = stable_json_sha256(cache_data)
            _ = atomic_write_json(cache_file, cache_data)
            if write_index:
                idx_rel = eval_baseline_cache_index_relpath(
                    baseline_sha256=sha_key,
                    eval_panel=panel_kind,
                    eval_stage=eval_stage_name,
                    cases_per_domain=cases_per_domain,
                    grounded_cases=sum(1 for c in panel.cases if c.domain == "grounding"),
                    eval_max_new_tokens=max_new_tokens,
                    max_seq_len=model.cfg.max_seq_len,
                    seed=seed,
                    public_eval_max_examples=public_limit,
                )
                _ = atomic_write_json(
                    output_root / idx_rel,
                    {
                        "cache_key": cache_key,
                        "baseline_sha256": sha_key,
                        "panel_sha256": panel_sha,
                        "truncated_by_deadline": False,
                    },
                )
        return rep, False, False

    baseline_raw = payload.get("baseline_checkpoint")
    if baseline_raw:
        parent_report, cache_hit, parent_trunc = _eval_or_load_cached_checkpoint_report(
            str(baseline_raw),
            expected_sha=payload.get("baseline_sha256"),
            label="Eval baseline",
            write_index=True,
        )
        out["baseline_cache_hit"] = cache_hit
        if parent_trunc:
            out["stopped_early_reason"] = "wall_clock_deadline_reached"
            out["sandbox_spend_usd"] = _global_sandbox_spend_usd(metered_backend, ctx, dev)
            if ctx.is_primary:
                _ = atomic_write_json(attempt_dir / "eval_report.json", out)
            return out

        ref_ckpt_raw = payload.get("reference_checkpoint")
        if not ref_rep_raw and ref_ckpt_raw:
            ref_report, ref_cache_hit, ref_trunc = _eval_or_load_cached_checkpoint_report(
                str(ref_ckpt_raw),
                expected_sha=payload.get("reference_sha256"),
                label="Eval reference",
                write_index=False,
            )
            out["reference_cache_hit"] = ref_cache_hit
            if ref_trunc:
                out["stopped_early_reason"] = "wall_clock_deadline_reached"
                out["sandbox_spend_usd"] = _global_sandbox_spend_usd(metered_backend, ctx, dev)
                if ctx.is_primary:
                    _ = atomic_write_json(attempt_dir / "eval_report.json", out)
                return out

        if assessment is not None and panel_kind == "dev" and eval_stage_name == "sft":
            incumbent, _, _ = _eval_or_load_cached_checkpoint_report(
                V5_PATH, expected_sha=V5_SHA, label="Dev incumbent", write_index=False,
            )
            if incumbent is None:
                raise ValueError("Missing matched v5 development comparison")
            out["incumbent_sha256"] = V5_SHA
            out["incumbent_report_sha256"] = atomic_write_json(attempt_dir / "incumbent_report.json", asdict(incumbent))

        if ctx.is_primary:
            assert parent_report is not None  # noqa: S101
            base_rep_file = attempt_dir / "baseline_report.json"
            _ = atomic_write_json(base_rep_file, asdict(parent_report))
            out["baseline_report_path"] = str(base_rep_file)
            out["baseline_capabilities"] = _capability_diagnostics(parent_report, families)
            if ref_report is not None:
                out["reference_capabilities"] = _capability_diagnostics(ref_report, families)
            if eval_stage_name == "pref":
                out["baseline_domain_diagnostics"] = _summarize_eval_domain_diagnostics(parent_report, task_map)
            if ref_report is not None and not ref_rep_raw:
                ref_rep_file = attempt_dir / "reference_report.json"
                _ = atomic_write_json(ref_rep_file, asdict(ref_report))
                out["reference_report_path"] = str(ref_rep_file)
            req_ref = bool(payload.get("require_reference_report", eval_stage_name == "sft"))
            promo = promotion_report(
                eval_stage_name,
                parent_report,
                child_report,
                reference_report=ref_report,
                preference_families=families,
                require_reference=req_ref,
                n_resamples=int(str(payload.get("bootstrap_resamples", 10_000))),
                seed=seed,
            )
            out["promotion"] = asdict(promo)
            out["promoted"] = promo.promote
    out["sandbox_spend_usd"] = _global_sandbox_spend_usd(metered_backend, ctx, dev)
    out["sandbox_calls"] = metered_backend.calls
    out["sandbox_wall_s"] = metered_backend.total_wall_s
    if ctx.is_primary:
        _ = atomic_write_json(attempt_dir / "eval_report.json", out)
    return out


@contextmanager
def _campaign_eval_scope(
    model: AROLanguageModel, dev: torch.device, output_root: Path, payload: dict[str, object],
) -> Generator[None]:
    if dev.type != "cuda" or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("CD2 evaluation requires strict FP32 masters on the approved device")
    model.cfg = replace(model.cfg, readout_gap_version=2)
    _ = model.eval()
    stage = payload.get("eval_stage")
    workload = f"eval_{stage}_v2" if stage in {"pref", "rl"} else "eval_cd2_" + str(payload["approval_sha256"])
    tag = posttrain_compile_workload_tag(
        workload, asdict(model.cfg), dtype=str(model.token_emb.dtype),
        fp8=False, bucket_lens=[512, 1024], microbatch_tokens=CD2_DECODE_ROWS,
    )
    with evaluation_numerics(dev), portable_compile_cache_scope_for_tag(
        tag, use_compile=True, output_root=output_root, dev=dev,
    ):
        if not torch.are_deterministic_algorithms_enabled():
            raise ValueError("Campaign evaluation requires deterministic algorithms")
        yield


def _calibrate_cd2_eval(  # noqa: PLR0913
    model: AROLanguageModel, payload: dict[str, object], *, tok_path: Path, data_root: Path, start: float, stop: float,
) -> dict[str, object]:
    tok = load_verified_tokenizer(tok_path)
    panel, _, _, _ = build_eval_panel_and_tasks(
        tok, panel_id="aro_eval_dev_42", panel_kind="dev", cases_per_domain=128, seed=42,
        max_new_tokens=1024, model_max_seq_len=2048, tokenizer_path=tok_path, grounded_cases=128,
    )
    cache = _resolve_path(str(payload["public_eval_cache_dir"]), data_root)
    _ = freeze_retention_inputs(panel, tok, tok_path, cache, max_examples=128, sandbox="modal", runtime="calibrate")
    result = dev_timings(model, panel, start=start, stop=stop)
    timings: dict[str, float] = {}
    if _score_cached_public_macro(
        model, tok, cache_dir=cache, max_examples=128, require_complete=True, pinned=True, details_out=None,
        stop_deadline_unix=stop, timings=timings,
    ) is None:
        raise ValueError("Missing CD2 public retention timing")
    result.update(price_public_work(timings))
    backend = _MeteredSandboxBackend(ModalSandboxBackend())
    qualify_sandbox_backend(backend)
    cold = backend.total_wall_s
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(qualify_sandbox_backend, backend) for _ in range(8)]
        for future in futures:
            _ = future.result()
    if backend.calls != 18 or backend.total_wall_s <= cold:
        raise ValueError("Incomplete sandbox measurements")
    result.update({
        "sandbox_qualified": True, "sandbox_calls": backend.calls, "sandbox_cold_s": cold,
        "sandbox_wall_s": backend.total_wall_s,
        "sandbox_call_s": (backend.total_wall_s - cold) / (backend.calls - 2),
        "sandbox_spend_usd": backend.total_wall_s * SANDBOX_USD_PER_HOUR / 3600.0,
    })
    return result


def _run_cd2_assessment(  # noqa: PLR0913
    model: AROLanguageModel, payload: dict[str, object], ctx: DistributedContext, *,
    build_dir: Path, manifest: PostTrainManifest, tok_path: Path, tok_sha: str, corpus_sha: str,
    meta: dict[str, object], output_root: Path, data_root: Path, attempt_dir: Path,
    start: float, stop: float,
) -> dict[str, object]:
    dev = module_device(model)
    probe = _verified_probe_panel(tok_path, tok_sha, payload.get("sft_probe_sha256"))
    assessment = Assessment(attempt_dir, payload, probe, stop)
    which = str(payload.get("eval_panel", "calibration"))
    checkpoint = str(meta["checkpoint_sha256"])
    with assessment.record_failures():
        assessment.progress({"stage": which})
        with _campaign_eval_scope(model, dev, output_root, payload):
            if which not in {"dev", "locked"}:
                assessment.qualify(model, checkpoint, check_decode=which != "calibration")
            if which == "calibration":
                result = _calibrate_cd2_eval(
                    model, payload, tok_path=tok_path, data_root=data_root, start=start, stop=stop,
                )
            elif which in {"dev", "locked"}:
                result = _run_eval_stage(
                    model, payload, ctx, tok=load_verified_tokenizer(tok_path), tok_path=tok_path,
                    tok_sha=tok_sha, corpus_sha=corpus_sha, build_dir=build_dir, manifest=manifest,
                    checkpoint_sha256=checkpoint, dev=dev, data_root=data_root, output_root=output_root,
                    attempt_dir=attempt_dir, stop_deadline_unix=stop, assessment=assessment,
                )
            else:
                backend = _MeteredSandboxBackend(ModalSandboxBackend())
                tok = load_verified_tokenizer(tok_path)
                if which == "public":
                    result = public_confirmation(
                        model, tok, assessment=assessment, backend=backend, meta=meta,
                        cache=Path("/data") / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH, tokenizer_sha=tok_sha,
                    )
                else:
                    result = run_panel(
                        model, tok, build_dir / "admission", attempt_dir, which=which, stop=stop,
                        checkpoint=checkpoint, progress=assessment.progress, backend=backend,
                    )
                result.update({
                    "sandbox_calls": backend.calls, "sandbox_wall_s": backend.total_wall_s,
                    "sandbox_spend_usd": _global_sandbox_spend_usd(backend, ctx, dev),
                })
        assessment.finish(result)
    return result


def run_worker_payload(  # noqa: PLR0912, PLR0914, PLR0915
    payload: dict[str, object],
    *,
    data_root: Path,
    output_root: Path,
    device_type: str,
) -> tuple[bool, dict[str, object]]:
    """Execute one distributed post-training stage inside a managed `torchrun` process group."""
    t0 = time.perf_counter()
    stop_deadline_unix = _deadline_unix_from_payload(payload)
    with torchrun_process_group(device_type) as (ctx, dev_str):
        dev = torch.device(dev_str)
        ckpt_path = _resolve_path(str(payload["parent_checkpoint"]), output_root)
        expected_sha = payload.get("parent_sha256")
        if bool(payload.get("enforce_c8_contract", True)) and expected_sha is None:
            raise ValueError("Production post-training worker requires explicit parent_sha256")
        model, meta = load_strict_fp32_master(
            ckpt_path,
            None if expected_sha is None else str(expected_sha),
            dev,
        )
        broadcast_module_params(model, ctx)
        parent_sha = str(meta["checkpoint_sha256"])
        build_dir, manifest, tok_path, tok_sha, corpus_sha, manifest_sha = _validate_parent_and_build(
            payload, model, meta, data_root
        )
        stage_str = str(payload["stage"])
        if build_dir is not None and manifest is not None and reviewed_campaign(build_dir, manifest):
            validate_worker_admission(
                payload, build_dir, manifest, manifest_sha, output_root=output_root, world_size=ctx.world_size,
            )
            random.seed(42)
            seed_all(42)
            if dev.type != "cuda" or "H100" not in torch.cuda.get_device_name(dev):
                raise ValueError("CD2 requires matched H100 hardware")
        elif payload.get("campaign_attempt"):
            raise ValueError("Campaign request needs the reviewed release")
        attempt_dir = _resolve_path(str(payload["attempt_relpath"]), output_root)
        resume_raw = payload.get("resume_from")
        resume_from = None if not resume_raw else _resolve_path(str(resume_raw), output_root)

        trial_mode = str(payload["calibrate_for"]) if stage_str == "calibrate" and payload.get("campaign_attempt") else ""
        if stage_str == "sft" or trial_mode == "sft":
            if build_dir is None or manifest is None:
                raise ValueError("SFT stage requires build_relpath")
            result = _run_sft_stage(
                model,
                payload,
                ctx,
                build_dir=build_dir,
                manifest=manifest,
                manifest_sha256=manifest_sha,
                parent_sha256=parent_sha,
                tokenizer_sha256=tok_sha,
                tok_path=tok_path,
                corpus_sha256=corpus_sha,
                attempt_dir=attempt_dir,
                output_root=output_root,
                resume_from=resume_from,
                stop_deadline_unix=stop_deadline_unix,
                device_type=device_type, trial=SftCalibration(t0) if trial_mode else None,
            )
        elif stage_str == "pref":
            if build_dir is None or manifest is None:
                raise ValueError("Preference stage requires build_relpath")
            if not manifest.is_fixture and resume_from is None:
                if tok_path is None:
                    raise ValueError("Preference parent screening requires tokenizer_path")
                seed = int(str(payload.get("seed", 42)))
                count = int(str(payload.get("pref_dev_cases", 128)))
                exclusions = _load_build_exclusions(
                    build_dir, manifest=manifest, expected_seed=seed, min_cases_per_domain=count
                )
                _ = targeted_preference_cases(
                    load_verified_tokenizer(tok_path), "dev", seed, preference_panel(seed, "dev", count),
                    exclusions=exclusions,
                )
            result = _run_pref_stage(
                model,
                payload,
                ctx,
                build_dir=build_dir,
                tok_path=tok_path,
                manifest=manifest,
                manifest_sha256=manifest_sha,
                parent_sha256=parent_sha,
                tokenizer_sha256=tok_sha,
                corpus_sha256=corpus_sha,
                attempt_dir=attempt_dir,
                output_root=output_root,
                resume_from=resume_from,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
                device_type=device_type,
            )
        elif stage_str == "rl":
            if tok_path is None:
                raise ValueError("RL stage requires tokenizer_path")
            tok = load_verified_tokenizer(tok_path)
            result = _run_rl_stage(
                model,
                payload,
                ctx,
                tok=tok,
                build_dir=build_dir,
                manifest=manifest,
                parent_sha256=parent_sha,
                tokenizer_sha256=tok_sha,
                corpus_sha256=corpus_sha,
                attempt_dir=attempt_dir,
                output_root=output_root,
                resume_from=resume_from,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
                device_type=device_type,
            )
        elif stage_str == "rl_pilot":
            if tok_path is None:
                raise ValueError("RL pilot stage requires tokenizer_path")
            tok = load_verified_tokenizer(tok_path)
            result = _run_rl_pilot_stage(
                model,
                payload,
                ctx,
                tok=tok,
                build_dir=build_dir,
                manifest=manifest,
                manifest_sha256=manifest_sha,
                parent_sha256=parent_sha,
                attempt_dir=attempt_dir,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
                device_type=device_type,
            )
        elif trial_mode == "eval" or (stage_str == "eval" and (
            payload.get("campaign_attempt") or (dev.type == "cuda" and payload.get("eval_stage") in {"pref", "rl"})
        )):
            if tok_path is None or stop_deadline_unix is None or build_dir is None or manifest is None:
                raise ValueError("Expected tokenizer, release and deadline for CD2 assessment")
            result = _run_cd2_assessment(
                model, payload, ctx, build_dir=build_dir, manifest=manifest, tok_path=tok_path,
                tok_sha=tok_sha, corpus_sha=corpus_sha, meta=meta, output_root=output_root,
                data_root=data_root, attempt_dir=attempt_dir, start=t0, stop=stop_deadline_unix,
            )
        elif stage_str == "calibrate":
            if build_dir is None or manifest is None:
                raise ValueError("Calibrate stage requires build_relpath")
            result = _run_calibrate_stage(
                model,
                payload,
                ctx,
                build_dir=build_dir,
                manifest=manifest,
                parent_sha256=parent_sha,
                tok_path=tok_path,
                attempt_dir=attempt_dir,
                output_root=output_root,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
            )
        elif stage_str == "eval":
            if tok_path is None:
                raise ValueError("Eval stage requires tokenizer_path")
            tok = load_verified_tokenizer(tok_path)
            result = _run_eval_stage(
                model,
                payload,
                ctx,
                tok=tok,
                tok_path=tok_path,
                tok_sha=tok_sha,
                corpus_sha=corpus_sha,
                build_dir=build_dir,
                manifest=manifest,
                checkpoint_sha256=parent_sha,
                dev=dev,
                data_root=data_root,
                output_root=output_root,
                attempt_dir=attempt_dir,
                stop_deadline_unix=stop_deadline_unix,
            )
        else:
            raise ValueError(f"Unsupported posttrain_worker stage {stage_str!r}")

        campaign = ctx.is_primary and bool(payload.get("campaign_attempt"))
        if campaign:
            result.update({
                "attempt": payload["campaign_attempt"], "approval_sha256": payload["approval_sha256"],
                "lineage_sha256": payload["lineage_sha256"], "request_sha256": stable_json_sha256(payload),
            })
        if trial_mode and ctx.is_primary:
            if stop_deadline_unix is None or time.time() >= stop_deadline_unix:
                raise ValueError("CD2 calibration exceeded its deadline")
            result.update({
                "stage": "calibrate", "calibrate_for": trial_mode, "probes_executed": [trial_mode],
                "parent_sha256": parent_sha, "sft_fp8": payload["sft_fp8"],
                "world_size": ctx.world_size, "gpu": payload["gpu"], "batch_positions": payload["batch_positions"],
                "max_seq_len": model.cfg.max_seq_len, "sft_execution": payload["sft_execution"],
                "use_compile": dev.type == "cuda", "truncated_by_deadline": False, "qualified": True,
                "readout_gap_version": model.cfg.readout_gap_version,
            })
            _ = atomic_write_json(attempt_dir / "calibration_receipt.json", result)
        elapsed_s = time.perf_counter() - t0
        hourly_rate = _hourly_rate_from_payload(payload, ctx.world_size, device_type)
        spend_usd = round((elapsed_s / 3600.0) * hourly_rate, 4)
        result["elapsed_s"] = round(elapsed_s, 3)
        result["spend_usd"] = spend_usd
        if "sandbox_spend_usd" not in result:
            result["sandbox_spend_usd"] = 0.0
        if "checkpoint" not in result:
            result["checkpoint"] = result.get("final_infer_checkpoint_path")
        if "checkpoint_sha256" not in result:
            result["checkpoint_sha256"] = result.get("final_infer_sha256", "")
        if "promoted" not in result:
            result["promoted"] = False
        if campaign:
            _ = stable_json_sha256(result)
            _ = atomic_write_json(attempt_dir / "worker_result.json", result)
        return ctx.is_primary, result


def main(argv: list[str] | None = None) -> None:
    """Entry point invoked by `torchrun -m aro.train.posttrain_worker`."""
    args = _parse_args(argv)
    payload = cast("dict[str, object]", json.loads(args.spec.read_text(encoding="utf-8")))
    is_primary, result = run_worker_payload(
        payload,
        data_root=args.data_root,
        output_root=args.output_root,
        device_type=args.device_type,
    )
    if is_primary:
        _ = atomic_write_json(args.result_out, result)


if __name__ == "__main__":
    main()
