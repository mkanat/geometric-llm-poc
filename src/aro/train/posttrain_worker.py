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
import hashlib
import importlib
import json
import math
import os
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
    ChatTurn,
    encode_literal,
    parse_assistant_turn_ids,
    render_generation_prefix,
)
from aro.data.posttrain_data import (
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
from aro.data.posttrain_preferences import preference_generation_task, preference_panel
from aro.data.posttrain_tasks import (
    make_code,
    make_compositional_chat,
    make_grounded,
    make_math,
    make_python_tool_task,
    make_tool_world,
    make_unique_broad_code_panel,
    make_unique_math_panel,
    make_unique_python_tool_panel,
    make_word_problem,
    task_prompt_fingerprint,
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
from aro.kernels import aro_runtime_mode, fast_hopper_mode, hopper_fp8_mode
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
    EVAL_BASELINE_CACHE_VERSION,
    LOCKED_EVAL_CASES_PER_DOMAIN,
    MODAL_CPU_MEM_4C_16G_USD_PER_HOUR,
    STRICT_SFT_MICROBATCH_TOKENS,
    calibration_probes_for_mode,
    eval_baseline_cache_index_relpath,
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
    score_preference_case,
    summarize_domain,
    validate_eval_roster,
)
from aro.train.posttrain_eval_calibration import dev_timings, price_public_work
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
    verify_grounded,
    verify_math,
    verify_tool_turn,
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
    from contextlib import AbstractContextManager

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue, ParsedAssistantTurn
    from aro.data.posttrain_data import PostTrainManifest
    from aro.data.posttrain_tasks import ArithmeticDifficulty, Task, ToolWorldState
    from aro.models.aro_lm import AROLanguageModel
    from aro.train.distributed import DistributedContext
    from aro.train.posttrain_config import CalibrateForMode
    from aro.train.posttrain_eval import EvalDomain, StageName
    from aro.train.posttrain_losses import LossTerms, PrefLossMode
    from aro.train.posttrain_probes import ProbePanel
    from aro.train.posttrain_runner import OnlineRolloutMinibatch
    from aro.train.posttrain_sandbox import SandboxBackend, SandboxRawResult

# Disjoint seed offsets + canonical split partitioning guaranteeing ZERO overlap across train/dev/locked!
RL_SEED_OFFSET = 1_000_000
DEV_EVAL_SEED_OFFSET = 5_000_000
LOCKED_EVAL_SEED_OFFSET = 9_000_000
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
            dt = max(0.0, time.perf_counter() - t0)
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
        if expected_config is not None:
            raise ValueError("A release is required to verify imported Python test coverage")
        return None, None, tok_path, tok_sha or ckpt_tok_sha, ckpt_corpus_sha, ""
    build_dir = _resolve_path(str(build_rel), data_root)
    # Fast digest + publication receipt check on workers (structural masks verified at immutable publication!).
    manifest, manifest_sha = verify_build_with_sha(build_dir, require_complete=True, verify_masks=False)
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
    verify_reference_cache(cache, header)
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
    verify_reference_cache(cache, header)
    if ctx.is_primary:
        _ = atomic_write_json(cache_path, {**asdict(cache), "sha256": cache.digest()})
    barrier(ctx)
    return cache


_CUDA_DEFAULT_MICROBATCH_TOKENS = 16_384
_CUDA_LONG_MICROBATCH_TOKENS = 8_192
_CUDA_DEFAULT_CHUNK_SIZE = 2_048


@contextmanager
def _train_numerics(dev: torch.device, *, fp8: bool, strict: bool) -> Generator[None]:
    if dev.type != "cuda":
        yield
        return
    if not strict:
        with highest_precision_scope(), fast_hopper_mode(), hopper_fp8_mode("safe" if fp8 else "off"):  # pragma: no cover
            yield
        return
    if fp8:
        raise ValueError("Strict post-training cannot enable FP8")
    env = {"TORCHINDUCTOR_NUMERICS": "strict", "TRITON_DEFAULT_FP_FUSION": "0"}
    saved = {key: os.environ.get(key) for key in env}
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        os.environ.update(env)
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8":
            torch.use_deterministic_algorithms(mode=True)
        config = importlib.import_module("torch._inductor.config")
        patch = cast("Callable[[dict[str, object]], AbstractContextManager[object]]", config.patch)
        with (
            highest_precision_scope(),
            aro_runtime_mode("reference"),
            hopper_fp8_mode("off"),
            patch({"numerics": "strict", "triton.enable_fp_fusion": False}),
        ):
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        for key, old in saved.items():
            if old is None:
                _ = os.environ.pop(key, None)
            else:
                os.environ[key] = old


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
    strict = stage == "sft" and not fp8
    policy = sft_execution_policy(mode, graph=bool(payload.get("campaign_attempt"))) if stage == "sft" else ""
    if stage == "sft":
        if payload.get("sft_execution", policy) != policy:
            raise ValueError("SFT execution policy does not match this worker")
        if strict and use_compile and any(p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("Strict SFT requires FP32 weights")
        if strict:
            model.cfg = replace(model.cfg, readout_gap_version=2)
    uniq_lens = sorted(set(bucket_lens))
    max_len = max(uniq_lens, default=model.cfg.max_seq_len)
    mb_tokens = _CUDA_DEFAULT_MICROBATCH_TOKENS if max_len <= 2048 else _CUDA_LONG_MICROBATCH_TOKENS
    if strict:
        mb_tokens = STRICT_SFT_MICROBATCH_TOKENS
    workload = f"{stage}_{policy}" if stage == "sft" else stage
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
    with _train_numerics(dev, fp8=fp8, strict=strict), portable_compile_cache_scope_for_tag(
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
        yield


def _microbatch_rows(row_len: int, local_rows: int, dev: torch.device) -> int:
    if dev.type == "cuda":
        budget = _CUDA_DEFAULT_MICROBATCH_TOKENS if row_len <= 2048 else _CUDA_LONG_MICROBATCH_TOKENS
        return max(1, min(local_rows, budget // row_len))
    return 1


def _sft_microbatch_rows(row_len: int, local_rows: int, dev: torch.device, payload: dict[str, object]) -> int:
    if dev.type == "cuda" and payload.get("sft_fp8", "off") == "off":
        return max(1, min(local_rows, STRICT_SFT_MICROBATCH_TOKENS // row_len))
    return _microbatch_rows(row_len, local_rows, dev)


def _default_chunk_size(dev: torch.device) -> int:
    return _CUDA_DEFAULT_CHUNK_SIZE if dev.type == "cuda" else 256


def _hourly_rate_from_payload(payload: dict[str, object], world_size: int, device_type: str) -> float:
    if device_type == "cpu":
        return 0.0
    gpu_spec = str(payload.get("gpu", "H100!"))
    return gpu_hourly_rate_usd(gpu_spec) * world_size


def _verified_probe_panel(tok_path: Path | None, tokenizer_sha256: str, expected: object) -> ProbePanel:
    if tok_path is None:
        raise ValueError("Strict SFT requires the verified diagnostic panel and tokenizer")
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
        if track_sft and payload.get("sft_fp8", "off") == "off" else None
    )
    metadata = load_bucket_metas(build_dir, sorted({b for b, _ in schedule})) if track_sft else None
    step_plan = _sft_step_plan(schedule, repeat=repeat)

    def _batch_fn(step: int, rank: int) -> list[object]:
        b_len, local_windows, b_step = step_plan[step]
        micro_windows = _sft_microbatch_rows(b_len, local_windows, dev, payload)
        b = read_batch(
            build_dir,
            b_step,
            rank,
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
                base = local_windows * (ctx.world_size * b_step + rank)
                labels = action_domains(tensors[1], tensors[2], metadata[b_len][base + off:base + end])
                mbs.append((*tensors, labels))
        return mbs

    run_cfg = StageRunConfig(
        stage="sft",
        resume_pointer_sha256=(
            str(payload["resume_pointer_sha256"]) if payload.get("campaign_attempt") and resume_from is not None else None
        ),
        track_sft=track_sft,
        capture_sft=bool(payload.get("campaign_attempt")),
        execution_policy=sft_execution_policy(
            str(payload.get("sft_fp8", "off")), graph=bool(payload.get("campaign_attempt")),
        ),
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
        if track_sft and not (res.last_boundary_path and res.final_infer_sha256):
            raise ValueError("Missing final SFT boundary or inference hash")
        if track_sft and res.last_boundary_path:
            receipt = validate_sft_boundary(Path(res.last_boundary_path), final=True)
            if res.final_infer_sha256 != receipt["inference_sha256"]:
                raise ValueError("SFT inference readback differs from the worker result")
            out["telemetry_segment_id"] = receipt["segment_id"]
            out["telemetry_sha256"] = sha256_file(attempt_dir / "telemetry.json")
        if track_sft and (
            prefix["total_scored_tokens"] != res.scored_tokens
            or prefix["total_packed_positions"] != res.consumed_tokens
            or res.skipped_steps != 0
        ):
            raise ValueError("SFT completion does not reconcile with scheduled prefix or saved boundary")
        out["scheduled_prefix_stats"] = prefix
    return out


def _run_pref_stage(  # noqa: PLR0913
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    build_dir: Path,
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
    micro_pairs = _microbatch_rows(manifest.pref_slot_len, local_pairs, dev)
    pref_mode = cast("PrefLossMode", str(payload.get("pref_mode", "simpo")))
    chunk_size = _default_chunk_size(dev)
    allow_wrap = bool(payload.get("allow_fixture"))

    ref_cache: ReferenceScoreCache | None = None

    def _batch_fn(step: int, rank: int) -> list[object]:
        px, py, cm, rm, wrapped_idxs = read_pref_batch(
            build_dir,
            step,
            rank,
            world_size=ctx.world_size,
            slot_len=manifest.pref_slot_len,
            local_pairs=local_pairs,
            allow_wrap=allow_wrap,
        )
        mbs: list[object] = []
        for off in range(0, local_pairs, micro_pairs):
            end = min(local_pairs, off + micro_pairs)
            mbs.append((px[off:end], py[off:end], cm[off:end], rm[off:end], wrapped_idxs[off:end]))
        return mbs

    run_cfg = StageRunConfig(
        stage="pref",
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
        bucket_lens=(manifest.pref_slot_len,),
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
        )
    return asdict(res)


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


RL_RECIPE_VERSION = "v5"
# The short grounding cell is 256 tokens in every RL and eval stage, including `long_extension`.
_SHORT_GROUNDED_BUDGET = 256
_NO_FINGERPRINTS: frozenset[str] = frozenset()
type _RlSlotKind = Literal[
    "code_basic",
    "chat_broad",
    "math_word",
    "python_tool",
    "math_arithmetic",
    "grounded_answerable",
    "warehouse",
]
# Pilot-calibrated 16-slot RL v4 mixture (empirically >=35% mixed groups):
# 4 python_tool (75% mixed), 4 math_word (26% mixed), 3 grounded_answerable (29% mixed),
# 2 math_arithmetic (29% mixed), 1 code_basic (30% mixed), 1 chat_broad, 1 warehouse.
_RL_TASK_CYCLE: tuple[_RlSlotKind, ...] = (
    "code_basic",
    "chat_broad",
    "python_tool",
    "math_word",
    "grounded_answerable",
    "math_arithmetic",
    "python_tool",
    "math_word",
    "grounded_answerable",
    "warehouse",
    "python_tool",
    "math_word",
    "grounded_answerable",
    "math_arithmetic",
    "python_tool",
    "math_word",
)
_RL_CYCLE_COUNTS = Counter(_RL_TASK_CYCLE)
_RL_PREFIX_OCC: tuple[int, ...] = tuple(
    sum(1 for prev in _RL_TASK_CYCLE[:idx] if prev == kind) for idx, kind in enumerate(_RL_TASK_CYCLE)
)
_RL_ANSWERABLE_GROUNDED: tuple[Literal["normal", "swapped", "reordered"], ...] = (
    "normal",
    "swapped",
    "reordered",
)


def _rl_slot_kind_and_occ(global_idx: int) -> tuple[_RlSlotKind, int]:
    cycle, pos = divmod(global_idx, len(_RL_TASK_CYCLE))
    kind = _RL_TASK_CYCLE[pos]
    return kind, cycle * _RL_CYCLE_COUNTS[kind] + _RL_PREFIX_OCC[pos]


def _task_fingerprints(task: Task) -> set[str]:
    """Return both fingerprints that contamination checks compare: rendered prompt and joined user text."""
    fps = {task_prompt_fingerprint(task)}
    user_txt = "\n".join(t.content for t in task.prompt_turns if t.role == "user")
    if user_txt:
        fps.add(normalize_fingerprint(user_txt))
    return fps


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
        placed = False
        for attempt in range(32):
            cur_seed = base + i + attempt * 10_000_000
            cand_prefix: tuple[int, ...] | None = None
            cand_world: ToolWorldState | None = None
            if kind == "code_basic":
                t_c = make_code(cur_seed, language="python", split="train")
                cand = replace(t_c, max_new_tokens=min(max_new_tokens, 256))
            elif kind == "chat_broad":
                t_ch = make_compositional_chat(cur_seed, split="train")
                cand = replace(t_ch, max_new_tokens=min(max_new_tokens, 256))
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
            elif kind == "grounded_answerable":
                eff_budget = (
                    (_SHORT_GROUNDED_BUDGET, _SHORT_GROUNDED_BUDGET, 4096, 7168)[occ % 4]
                    if use_long
                    else _SHORT_GROUNDED_BUDGET
                )
                g_var = _RL_ANSWERABLE_GROUNDED[occ % 3]
                t_g = make_grounded(
                    cur_seed, tok, eff_budget, variant=g_var, split="train", train_easy=True
                )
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
                # Curriculum warehouse tool worlds (easy operand range on train; 4/4/6/8-turn when extended).
                if use_long:
                    t_turns = (4, 4, 6, 8)[occ % 4]
                    t_ctx = (0, 0, 3072, 5632)[occ % 4]
                else:
                    t_turns = 4
                    t_ctx = 0
                w = make_tool_world(
                    cur_seed,
                    turns=t_turns,
                    split="train",
                    tok=tok,
                    context_budget=t_ctx,
                    train_easy=True,
                )
                t = w.to_task()
                if compute_max_new_tokens:
                    cand_prefix = render_generation_prefix(tok, t.prompt_turns)
                    prompt_len = len(cand_prefix) + 1
                    # Intermediate tool calls emit ~40 tokens; reserve 64 call + 96 host tokens per call so final arithmetic has generous budget.
                    tool_turn_reserve = t_turns * (64 + 96)
                    safe_turn = min(
                        max_new_tokens,
                        max(512, t.max_new_tokens),
                        max(64, model_max_seq_len - prompt_len - tool_turn_reserve),
                    )
                    cand = replace(t, max_new_tokens=safe_turn)
                else:
                    cand = t
                cand_world = w
            if not excluded_fingerprints or excluded_fingerprints.isdisjoint(_task_fingerprints(cand)):
                tasks.append(cand)
                if cand_world is not None:
                    worlds[cand.task_id] = cand_world
                if prompt_ids_out is not None and cand_prefix is not None:
                    prompt_ids_out[cand.task_id] = (EOD_ID, *cand_prefix)
                if strata_out is not None:
                    strata_out[cand.task_id] = kind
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
    if "preference_kind" in pk:
        verdict = _verify_preference_turn(task, p, sandbox_backend)
        return verdict.score, verdict.failure_reason
    if task.domain == "chat":
        passed_c, reason_c = verify_compositional_chat(task, p.content)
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
        if pk.get("tool_kind") == "python_repl":
            if p.tool_calls:
                return 0.0, "unfinished_python_tool_call"
            ans_fmt = cast(
                "Literal['expression', 'integer', 'reduced_rational']",
                str(pk.get("answer_format", "integer")),
            )
            out = verify_math(p.content, str(pk["expected_answer"]), answer_format=ans_fmt)
            return out.reward, out.failure_reason
        declared = () if world is None else world.tools
        done_t = () if world is None else world.transitions_done
        out = verify_tool_turn(
            p,
            declared,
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
    if "preference_kind" not in key:
        raise ValueError("Expected a targeted preference task")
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
    code_src = fences[0] if fences else answer
    job = SandboxJob(
        job_id=task.task_id,
        language=str(pk.get("language", "python")),
        code=code_src,
        function_name=str(pk["function_name"]),
        case_args=case_args,
        expected_outputs=expected_outs,
    )
    verdict = verify_one(job, sandbox_backend)
    if verdict.infra_error:
        raise SandboxInfraError(f"Sandbox infrastructure failure on {task.task_id}: {verdict.failure_reason}")
    return verdict.reward, verdict.failure_reason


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


def _collect_rl_pair(  # noqa: PLR0913
    model: AROLanguageModel,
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
    compiled_decode_layers: Sequence[Callable[..., tuple[torch.Tensor, torch.Tensor]]] | None,
    stop_deadline_unix: float | None,
) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None:
    """Collect both balanced RL minibatches in one batched rollout pass while preserving per-half seeds & padding."""
    session = StaticInferenceSession(model, compiled_decode_layers=compiled_decode_layers)
    collected = _collect_rl_batch(
        session,
        ctx,
        batch_idx=batch_idx,
        policy_version=policy_version,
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
    mb1 = RolloutBatch(policy_version, batch.trajectories[:cut]).to_single_minibatch()
    mb2 = RolloutBatch(policy_version, batch.trajectories[cut:]).to_single_minibatch()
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
    compiled_decode = compile_decode_layers(model) if dev.type == "cuda" else None

    ref_model: AROLanguageModel | None = None
    if kl_coeff > 0.0:
        ref_model = copy.deepcopy(model)
        _ = ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    def _collect_pair(
        batch_idx: int, policy_version: int
    ) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None:
        return _collect_rl_pair(
            model,
            ctx,
            batch_idx=batch_idx,
            policy_version=policy_version,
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
    action_tokens: int


def _run_rl_pilot_stage(  # noqa: PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    payload: dict[str, object],
    ctx: DistributedContext,
    *,
    tok: Tokenizer,
    build_dir: Path | None,
    manifest: PostTrainManifest | None,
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
    exclusions = _load_build_exclusions(build_dir, manifest=manifest)
    compiled_decode = compile_decode_layers(model) if dev.type == "cuda" else None
    session = StaticInferenceSession(model, compiled_decode_layers=compiled_decode)

    local_records: list[_PilotRollout] = []
    truncated = False
    batches_done = 0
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
        batches_done += 1
        local_records.extend(
            _PilotRollout(
                b_idx, traj.group_id, traj.stratum, traj.reward, traj.stop_reason, traj.failure_reason, sum(traj.action_mask)
            )
            for traj in batch.trajectories
        )

    by_group: dict[tuple[int, int], list[_PilotRollout]] = {}
    for part in all_gather_objects(local_records, ctx):
        for r in part:
            by_group.setdefault((r.batch_idx, r.group_id), []).append(r)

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
        counts["successes"] += sum(rew > 0.0 for rew in rews)
        counts["truncations"] += sum(r.stop_reason == "max_tokens" for r in grp)
        counts["invalid_stops"] += sum(r.stop_reason != "im_end" for r in grp)
        counts["tokens"] += sum(r.action_tokens for r in grp)
        failures_by_stratum.setdefault(st, Counter()).update(
            r.failure_reason for r in grp if r.failure_reason is not None
        )
    total_groups = len(by_group)
    total_mixed = sum(c["mixed"] for c in counts_by_stratum.values())

    elapsed_s = time.perf_counter() - t_pilot0
    hourly_rate = _hourly_rate_from_payload(payload, ctx.world_size, device_type)
    gpu_spend = (elapsed_s / 3600.0) * hourly_rate if hourly_rate > 0.0 else 0.0
    sb_spend = _global_sandbox_spend_usd(metered_backend, ctx, dev)
    strata_summary: dict[str, dict[str, object]] = {}
    for st, c in sorted(counts_by_stratum.items()):
        strata_summary[st] = {
            "groups": c["groups"],
            "mixed": c["mixed"],
            "mixed_rate": round(c["mixed"] / c["groups"], 4),
            "all_zero": c["all_zero"],
            "all_one": c["all_one"],
            "rollouts": c["rollouts"],
            "success_rate": round(c["successes"] / c["rollouts"], 4),
            "truncation_rate": round(c["truncations"] / c["rollouts"], 4),
            "invalid_stop_rate": round(c["invalid_stops"] / c["rollouts"], 4),
            "mean_output_tokens": round(c["tokens"] / c["rollouts"], 1),
            "top_failure_reasons": dict(sorted(failures_by_stratum[st].items(), key=lambda kv: (-kv[1], kv[0]))[:5]),
        }
    mixed_frac = total_mixed / float(total_groups) if total_groups > 0 else 0.0
    out: dict[str, object] = {
        "stage": "rl_pilot",
        "recipe_version": RL_RECIPE_VERSION,
        "checkpoint": str(payload["parent_checkpoint"]),
        "checkpoint_sha256": parent_sha256,
        "batches_completed": batches_done,
        "total_groups": total_groups,
        "total_mixed": total_mixed,
        "mixed_group_frac": round(mixed_frac, 4),
        "min_mixed_frac": min_mixed_frac,
        "gate_passed": (not truncated) and total_groups > 0 and mixed_frac >= min_mixed_frac,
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
    cal_rl_batches: int,
    dev: torch.device,
    stop_deadline_unix: float | None,
) -> tuple[float, float, bool]:  # pragma: no cover - live CUDA production RL probe
    cal_prompts = int(str(payload.get("prompts_per_batch", max(16, 2 * ctx.world_size))))
    cal_group = int(str(payload.get("group_size", 4)))
    cal_exclusions = _load_build_exclusions(build_dir, manifest=manifest)
    cal_compiled_decode = compile_decode_layers(rl_probe_model)
    total_act_toks = 0
    total_trajs = 0
    t_r0 = 0.0
    warm_idx = 1 if cal_rl_batches >= 2 else 0
    for b_idx in range(cal_rl_batches):
        if b_idx == warm_idx:
            torch.cuda.synchronize(dev)
            barrier(ctx)
            t_r0 = time.perf_counter()
        pair = _collect_rl_pair(
            rl_probe_model,
            ctx,
            batch_idx=b_idx,
            policy_version=b_idx,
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
                if sel_lp.numel() > 0:
                    backward_loss(-sel_lp.mean())
            if b_idx >= warm_idx:
                total_act_toks += int(mb.action_mask.sum().item())
                total_trajs += bsz_m
    if t_r0 <= 0.0:
        return 0.0, 0.0, False
    torch.cuda.synchronize(dev)
    barrier(ctx)
    dt_r = max(1e-6, time.perf_counter() - t_r0)
    tot_vec = torch.tensor([float(total_act_toks), float(total_trajs)], device=dev, dtype=torch.float64)
    _ = allreduce_sum_tensor_(tot_vec, ctx)
    global_act = float(tot_vec[0].item())
    global_trajs = float(tot_vec[1].item())
    return global_act / (float(ctx.world_size) * dt_r), global_act / max(1.0, global_trajs), False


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
    cal_rl_batches = 2 if enforce_c8 else 1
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
                cal_rl_batches=cal_rl_batches,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
            )
        sess = StaticInferenceSession(model)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_r0 = time.perf_counter()
        total_act_toks = 0
        total_trajs = 0
        for b_idx in range(cal_rl_batches):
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
        probe_opt = cast(
            "torch.optim.Optimizer",
            build_posttrain_optimizer(
                probe_model,
                lr=base_lr,
                emb_lr_scale=float(str(payload.get("emb_lr_scale", 1.0))),
                radial_lr_scale=float(str(payload.get("radial_lr_scale", 1.0))),
                res_alpha_lr_scale=float(str(payload.get("res_alpha_lr_scale", 1.0))),
                role_pairs_lr_scale=float(str(payload.get("role_pairs_lr_scale", 1.0))),
            ),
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
                cal_local_batch = _sft_microbatch_rows(b_len, avail_w, dev, payload)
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
            cal_local_pairs = _microbatch_rows(manifest.pref_slot_len, avail_pairs, dev)
            px, py, cm, rm, _ = read_pref_batch(
                build_dir,
                0,
                ctx.rank,
                world_size=ctx.world_size,
                slot_len=manifest.pref_slot_len,
                local_pairs=cal_local_pairs,
                allow_wrap=allow_wrap,
            )
            px_d, py_d = px.to(dev), py.to(dev)
            cm_d, rm_d = cm.to(dev), rm.to(dev)
            with _posttrain_compile_scope(
                pref_probe_model,
                stage="pref",
                bucket_lens=(manifest.pref_slot_len,),
                dev=dev,
                payload=payload,
                output_root=output_root,
                is_primary=ctx.is_primary,
            ):
                pref_probe_model.zero_grad(set_to_none=True)
                lp_pw = preference_log_probs(
                    pref_probe_model, px_d, py_d, cm_d, rm_d, mode=pref_mode, chunk_size=cal_chunk_size
                )
                pw_mask = (cm_d | rm_d).to(lp_pw.dtype)
                backward_loss(-(lp_pw * pw_mask).sum() / pw_mask.sum())
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_p0 = time.perf_counter()
                for _ in range(timed_iters):
                    pref_probe_model.zero_grad(set_to_none=True)
                    lp_pt = preference_log_probs(
                        pref_probe_model, px_d, py_d, cm_d, rm_d, mode=pref_mode, chunk_size=cal_chunk_size
                    )
                    backward_loss(-(lp_pt * pw_mask).sum() / pw_mask.sum())
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
            dt_p = max(1e-6, time.perf_counter() - t_p0)
            pref_pos_s = (float(px_d.numel()) * timed_iters) / dt_p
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
            if run_sft_probe and sft_fp8_mode == "off":
                model.cfg = replace(model.cfg, readout_gap_version=2)
            eval_slice_n = max(1, min(4, int(str(payload.get("eval_cases_per_domain", 2 if enforce_c8 else 1)))))
            eval_cap = int(str(payload.get("eval_max_new_tokens", cal_rl_cap)))
            ev_panel, ev_tasks, _, ev_chat = build_eval_panel_and_tasks(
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
                    chat_constraints=ev_chat,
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
    chat_constraints: dict[str, tuple[str, str]],
    bt: Sequence[bytes],
    sandbox_backend: SandboxBackend,
    world: ToolWorldState | None = None,
    tool_failed: bool = False,
    tool_failure_reason: str | None = None,
) -> VerificationVerdict:
    parsed_any = parse_assistant_turn_ids(gen_ids, bt)
    valid_stop = parsed_any.stop_reason == "im_end"
    if tool_failed or tool_failure_reason is not None:
        reason = (
            f"invalid_intermediate_tool_call:{tool_failure_reason}"
            if tool_failure_reason
            else "invalid_intermediate_tool_call"
        )
        return VerificationVerdict(
            passed=False,
            score=0.0,
            valid_stop=valid_stop,
            failure_reason=reason,
        )
    if case.case_id in task_map:
        task_obj = task_map[case.case_id]
        if case.domain == "preference_generation":
            return _verify_preference_turn(task_obj, parsed_any, sandbox_backend)
        rew, err = score_task_ids(
            task_obj,
            gen_ids,
            world,
            byte_table=bt,
            sandbox_backend=sandbox_backend,
            parsed=parsed_any,
        )
        return VerificationVerdict(rew > 0.0, rew, valid_stop, err)
    if not valid_stop:
        return VerificationVerdict(
            passed=False, score=0.0, valid_stop=False, failure_reason=f"bad_chat:{parsed_any.stop_reason}"
        )
    req_tag, forb_word = chat_constraints[case.case_id]
    passed, reason = _verify_chat_constraints(parsed_any.content, req_tag, forb_word)
    return VerificationVerdict(passed=passed, score=1.0 if passed else 0.0, valid_stop=True, failure_reason=reason)


def _private_task_digest(task: Task, world: ToolWorldState | None = None) -> str:
    payload: dict[str, object] = {
        "task_id": task.task_id,
        "domain": task.domain,
        "private_key": task.private_key,
        "world_total": None if world is None else world.expected_final_total,
        "world_sku": None if world is None else world.sku,
    }
    return stable_json_sha256(payload)


def _verify_chat_constraints(text: str, required_tag: str, forbidden_word: str) -> tuple[bool, str | None]:
    """Verify header tag on line 1, optional single blank line, 2 nonempty `- ` bullets, and no forbidden word."""
    # Allow one trailing newline and an optional Markdown blank line between header and bullets; reject extra prose.
    cleaned = text.removesuffix("\r\n") if text.endswith("\r\n") else text.removesuffix("\n")
    lines = cleaned.split("\n")
    if len(lines) == 4 and lines[1] == "":
        lines = [lines[0], lines[2], lines[3]]
    if len(lines) != 3:
        return False, "wrong_line_count"
    if lines[0] != required_tag:
        return False, "missing_required_header"
    if not (lines[1].startswith("- ") and bool(lines[1][2:].strip())):
        return False, "invalid_bullet_1"
    if not (lines[2].startswith("- ") and bool(lines[2][2:].strip())):
        return False, "invalid_bullet_2"
    if forbidden_word.lower() in cleaned.lower():
        return False, "forbidden_word_present"
    return True, None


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
        if require_locked_corpus and panel_kind == "locked":
            raise ValueError("Locked evaluation requires tokenizer_path pointing to verified corpus eval artifacts")
        return raw_windows, raw_bytes, long_docs, long_lens
    eval_dir = tok_path.parent / "eval"
    raw_bin = eval_dir / ("final.bin" if panel_kind == "locked" else "dev.bin")
    if raw_bin.is_file():
        bt_path = tok_path.parent / "token_byte_lengths.bin"
        if bt_path.is_file():
            blens = np.frombuffer(bt_path.read_bytes(), dtype="<u2")
        elif require_locked_corpus and panel_kind == "locked":
            raise ValueError(f"Locked evaluation missing required token_byte_lengths.bin at {bt_path}")
        else:
            blens = np.asarray(token_utf8_byte_lengths(tok), dtype="<u2")
        win_len = min(max_seq_len, 2048)
        stride = win_len + 1
        arr = np.fromfile(raw_bin, dtype="<u2", count=128 * stride)
        n_win = int(arr.size) // stride
        if n_win > 0:
            rows_arr = arr[: n_win * stride].reshape(n_win, stride)
            rows_list = cast("list[list[int]]", rows_arr.tolist())
            for r_idx, row in enumerate(rows_list):
                raw_windows.append(tuple(row))
                n_bytes = int(np.sum(blens[rows_arr[r_idx, 1:]], dtype=np.int64))
                if n_bytes <= 0:
                    raise ValueError("Raw retention requires positive UTF-8 target bytes")
                raw_bytes.append(n_bytes)
    elif require_locked_corpus and panel_kind == "locked":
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
    elif require_locked_corpus and panel_kind == "locked":
        raise ValueError(f"Locked evaluation missing required long-context artifact at {long_docs_path}")
    if require_locked_corpus and panel_kind == "locked" and len(long_docs) < 64:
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
    with highest_precision_scope(enabled=True), torch.no_grad():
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
                    task="wikitext103",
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
    tok: Tokenizer, split: Literal["dev", "locked"], seed: int, count: int,
    *, exclusions: frozenset[str] | None = None,
) -> tuple[EvalCase, ...]:
    """Freeze the same targeted comparisons for parent screening and candidate evaluation."""
    cases: list[EvalCase] = []
    for i, row in enumerate(preference_panel(seed, split, count)):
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


def _screen_preference_parent(  # noqa: PLR0913
    model: AROLanguageModel, tok: Tokenizer, *, seed: int, count: int, exclusions: frozenset[str],
    parent_sha: str, attempt_dir: Path, ctx: DistributedContext, dev: torch.device,
) -> None:
    cases = targeted_preference_cases(tok, "dev", seed, count, exclusions=exclusions)
    was_training = model.training
    try:
        _ = model.eval()
        with highest_precision_scope(enabled=True), torch.no_grad():
            local = [score_preference_case(model, c, dev) for c in cases[ctx.rank::ctx.world_size]]
    finally:
        _ = model.train(was_training)
    rows = [row for shard in all_gather_objects(local, ctx) for row in shard]
    passed = sum(row.passed for row in rows)
    if ctx.is_primary:
        _ = atomic_write_json(attempt_dir / "preference_parent.json", {
            "parent_sha256": parent_sha,
            "cases_sha256": stable_json_sha256([asdict(c) for c in cases]),
            "cases": [asdict(row) for row in sorted(rows, key=lambda r: r.case_id)],
            "passed": passed,
            "eligible": count,
        })
    if passed == count:
        raise ValueError("Preference dev panel is saturated on the parent; no positive gain is possible")


def build_eval_panel_and_tasks(  # noqa: PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    panel_id: str,
    panel_kind: Literal["dev", "locked"],
    cases_per_domain: int,
    seed: int,
    max_new_tokens: int,
    model_max_seq_len: int = 2048,
    train_prompt_fingerprints: frozenset[str] = _NO_FINGERPRINTS,
    tokenizer_path: Path | None = None,
    grounded_cases: int | None = None,
    require_locked_corpus: bool = False,
    include_fixture_raw: bool = False,
    include_expanded: bool = True,
    targeted_preferences: bool = False,
    preference_exclusions: frozenset[str] | None = None,
) -> tuple[EvalPanel, dict[str, Task], dict[str, ToolWorldState], dict[str, tuple[str, str]]]:
    """Construct split-partitioned dev vs locked eval panels preserving matched short/4K/8K cells."""
    ns_base = LOCKED_EVAL_SEED_OFFSET if panel_kind == "locked" else DEV_EVAL_SEED_OFFSET
    pref_rows = preference_panel(seed, panel_kind, cases_per_domain) if targeted_preferences else ()
    targeted = (
        targeted_preference_cases(tok, panel_kind, seed, cases_per_domain, exclusions=preference_exclusions)
        if targeted_preferences else ()
    )
    cases: list[EvalCase] = []
    task_map: dict[str, Task] = {}
    world_map: dict[str, ToolWorldState] = {}
    chat_constraints: dict[str, tuple[str, str]] = {}
    raw_windows, raw_bytes, long_docs, long_lens = _load_corpus_raw_and_long_eval(
        tok,
        tokenizer_path,
        panel_kind=panel_kind,
        max_seq_len=model_max_seq_len,
        require_locked_corpus=require_locked_corpus,
    )
    # Never fabricate synthetic raw regression text on locked panels!
    use_synthetic_raw = include_fixture_raw and not raw_windows and panel_kind == "dev"
    use_long = model_max_seq_len >= 8192
    contamination = 0
    g_var_pairs: tuple[
        tuple[Literal["normal", "swapped", "missing", "reordered"], Literal["normal", "swapped", "missing", "reordered"]],
        ...,
    ] = (("normal", "swapped"), ("missing", "reordered"))
    # Grounding twins share a group_id, so locked panels default to `2 * cases_per_domain` cases = `cases_per_domain` groups!
    n_grounded = (
        grounded_cases
        if grounded_cases is not None
        else (cases_per_domain * 2 if panel_kind == "locked" else cases_per_domain)
    )

    def _check_contam(t: Task) -> None:
        nonlocal contamination
        if train_prompt_fingerprints and not train_prompt_fingerprints.isdisjoint(_task_fingerprints(t)):
            contamination += 1

    contamination += sum(normalize_fingerprint(row.prompt) in train_prompt_fingerprints for row in pref_rows)
    math_tasks = make_unique_math_panel(ns_base, seed, cases_per_domain, split=panel_kind)
    broad_code_tasks = (
        make_unique_broad_code_panel(ns_base + 500_000, seed, cases_per_domain, split=panel_kind)
        if include_expanded
        else []
    )
    python_tool_tasks = (
        make_unique_python_tool_panel(ns_base + 700_000, seed, cases_per_domain, split=panel_kind)
        if include_expanded
        else []
    )
    for i in range(cases_per_domain):
        m = math_tasks[i]
        m_prompt = (EOD_ID, *render_generation_prefix(tok, m.prompt_turns))
        task_map[m.task_id] = m

        c_t = make_code(ns_base + 100_000 + seed * 10_000 + i, language="python", split=panel_kind)
        c_t_prompt = (EOD_ID, *render_generation_prefix(tok, c_t.prompt_turns))
        task_map[c_t.task_id] = c_t

        t_turns = (4, 4, 6, 8)[i % 4] if use_long else 4
        t_ctx = (0, 0, 3072, 5632)[i % 4] if use_long else 0
        w = make_tool_world(
            ns_base + 300_000 + seed * 10_000 + i,
            turns=t_turns,
            split=panel_kind,
            tok=tok,
            context_budget=t_ctx,
        )
        t = w.to_task()
        t_prompt = (EOD_ID, *render_generation_prefix(tok, t.prompt_turns))
        task_map[t.task_id] = t
        world_map[t.task_id] = w

        for t_chk in (m, c_t, t):
            _check_contam(t_chk)

        req_tag = f"SUMMARY-{ns_base + seed + i}"
        forb_word = "deprecated"
        chat_id = f"{panel_kind}_chat_{seed + i}"
        chat_constraints[chat_id] = (req_tag, forb_word)
        chat_prompt_str = (
            f"Write a short status note starting with `{req_tag}` on line 1, "
            f"followed by exactly 2 bullet lines starting with `- `, and do not use the word `{forb_word}`."
        )
        c_prompt = (EOD_ID, *render_generation_prefix(tok, (ChatTurn(role="user", content=chat_prompt_str),)))
        pref_task = make_code(ns_base + 400_000 + seed * 10_000 + i, language="python", split=panel_kind)
        if not targeted:
            _check_contam(pref_task)
        pref_prompt = (EOD_ID, *render_generation_prefix(tok, pref_task.prompt_turns))
        c_gold = f"```python\n{pref_task.private_key['golden_solution']}```"
        c_bad = f"```python\n{pref_task.private_key['wrong_mutation']}```"
        c_ids = (*tok.encode(c_gold, add_special_tokens=False).ids, IM_END_ID)
        r_ids = (*tok.encode(c_bad, add_special_tokens=False).ids, IM_END_ID)
        if use_synthetic_raw:
            raw_txt = f"ARO {panel_kind} regression text sample {ns_base + seed + i}: {c_gold}"
            raw_tok = (EOD_ID, *tok.encode(raw_txt, add_special_tokens=False).ids)
            if len(raw_tok) >= 2:
                raw_windows.append(raw_tok)
                raw_bytes.append(len(raw_txt.encode("utf-8")))
        chat_digest = hashlib.sha256(f"{req_tag}:{forb_word}".encode()).hexdigest()
        pref_digest = _private_task_digest(pref_task)
        cases.extend(
            [
                EvalCase(m.task_id, m.group_id, "math", m_prompt, max_new_tokens=max_new_tokens, private_digest=_private_task_digest(m)),
                EvalCase(c_t.task_id, c_t.group_id, "code", c_t_prompt, max_new_tokens=max_new_tokens, private_digest=_private_task_digest(c_t)),
                EvalCase(
                    t.task_id,
                    t.group_id,
                    "tools",
                    t_prompt,
                    max_new_tokens=max_new_tokens,
                    max_turns=w.max_turns + 1,
                    private_digest=_private_task_digest(t, w),
                ),
                EvalCase(
                    case_id=chat_id,
                    group_id=f"{panel_kind}_chat_g_{seed + i}",
                    domain="chat",
                    prompt_ids=c_prompt,
                    max_new_tokens=max_new_tokens,
                    private_digest=chat_digest,
                ),
                targeted[i] if targeted else EvalCase(
                    case_id=f"{panel_kind}_pref_{seed + i}",
                    group_id=f"{panel_kind}_pref_g_{seed + i}",
                    domain="preference",
                    prompt_ids=pref_prompt,
                    max_new_tokens=max_new_tokens,
                    chosen_ids=pref_prompt + c_ids,
                    rejected_ids=pref_prompt + r_ids,
                    private_digest=pref_digest,
                ),
            ]
        )
        if include_expanded:
            bc = broad_code_tasks[i]
            bc_prompt = (EOD_ID, *render_generation_prefix(tok, bc.prompt_turns))
            task_map[bc.task_id] = bc
            _check_contam(bc)
            cc = make_compositional_chat(ns_base + 600_000 + seed * 10_000 + i, split=panel_kind)
            cc_prompt = (EOD_ID, *render_generation_prefix(tok, cc.prompt_turns))
            task_map[cc.task_id] = cc
            _check_contam(cc)
            pt = python_tool_tasks[i]
            pt_prompt = (EOD_ID, *render_generation_prefix(tok, pt.prompt_turns))
            task_map[pt.task_id] = pt
            _check_contam(pt)
            cases.extend(
                [
                    EvalCase(
                        bc.task_id,
                        bc.group_id,
                        "code_broad",
                        bc_prompt,
                        max_new_tokens=max_new_tokens,
                        private_digest=_private_task_digest(bc),
                    ),
                    EvalCase(
                        cc.task_id,
                        cc.group_id,
                        "chat_broad",
                        cc_prompt,
                        max_new_tokens=max_new_tokens,
                        private_digest=_private_task_digest(cc),
                    ),
                    EvalCase(
                        pt.task_id,
                        pt.group_id,
                        "python_tool",
                        pt_prompt,
                        max_new_tokens=max_new_tokens,
                        max_turns=PYTHON_TOOL_MAX_TURNS + 1,
                        private_digest=_private_task_digest(pt),
                    ),
                ]
            )

    # Preserve matched short (`256`) + long (`4096`, `7168`) grounding cells across ALL stages including `long_extension`!
    for g_i in range(n_grounded):
        pair_idx = g_i // 2
        g_seed = ns_base + 200_000 + seed * 10_000 + pair_idx
        eff_g_budget = (
            (_SHORT_GROUNDED_BUDGET, _SHORT_GROUNDED_BUDGET, 4096, 7168)[pair_idx % 4]
            if use_long
            else _SHORT_GROUNDED_BUDGET
        )
        g_var = g_var_pairs[(pair_idx // 4) % 2][g_i % 2]
        g = make_grounded(g_seed, tok, eff_g_budget, variant=g_var, split=panel_kind)
        g_prompt = (EOD_ID, *render_generation_prefix(tok, g.prompt_turns))
        task_map[g.task_id] = g
        _check_contam(g)
        cases.append(
            EvalCase(
                g.task_id,
                g.group_id,
                "grounding",
                g_prompt,
                max_new_tokens=max_new_tokens,
                private_digest=_private_task_digest(g),
                context_budget=eff_g_budget,
            )
        )

    for ranked, row in zip(targeted, pref_rows, strict=True):
        task = preference_generation_task(row, ranked.case_id, max_new_tokens)
        task_map[task.task_id] = task
        cases.append(EvalCase(
            task.task_id, task.group_id, "preference_generation", ranked.prompt_ids,
            max_new_tokens, private_digest=_private_task_digest(task),
        ))

    return (
        EvalPanel(
            panel_id=panel_id,
            panel_kind=panel_kind,
            cases=tuple(cases),
            verifier_version="preference_generation_v2" if targeted else "v1",
            raw_windows=tuple(raw_windows),
            raw_window_utf8_bytes=tuple(raw_bytes),
            long_docs=tuple(long_docs),
            long_context_lens=long_lens,
            contamination_hits=contamination,
        ),
        task_map,
        world_map,
        chat_constraints,
    )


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
    by_domain: dict[str, list[EvalCaseResult]] = {}
    for res in all_cases:
        by_domain.setdefault(res.domain, []).append(res)
    domain_metrics = {dom: summarize_domain(dom, by_domain[dom]) for dom in sorted(by_domain)}
    primary_rep = shard_reports[0]
    merged = StageEvalReport(
        stage=stage,
        checkpoint_sha256=checkpoint_sha256,
        panel_id=full_panel.panel_id,
        panel_sha256=panel_sha256,
        panel_kind=full_panel.panel_kind,
        domains=domain_metrics,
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
            passed=bool(c["passed"]),
            score=float(str(c["score"])),
            valid_stop=bool(c["valid_stop"]),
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
        truncated_by_deadline=bool(raw["truncated_by_deadline"]),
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
    if chat_broad_cases := by_dom.get("chat_broad"):
        kv_violations = sum(
            1
            for c in chat_broad_cases
            if not c.passed
            and c.failure_reason is not None
            and (
                c.failure_reason == "kv_key_count_mismatch"
                or c.failure_reason.startswith(("invalid_kv_", "kv_fact_mismatch:"))
            )
        )
        out["chat_broad"] = {
            **_rate_bucket(chat_broad_cases),
            "kv_violation_count": kv_violations,
            "failure_reasons": _failure_reason_counts(chat_broad_cases),
        }
    if code_broad_cases := by_dom.get("code_broad"):
        out["code_broad"] = {
            **_rate_bucket(code_broad_cases),
            "failure_reasons": _failure_reason_counts(code_broad_cases),
        }
    if py_tool_cases := by_dom.get("python_tool"):
        out["python_tool"] = {
            **_rate_bucket(py_tool_cases),
            "failure_reasons": _failure_reason_counts(py_tool_cases),
        }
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
    return EvalPanel(
        panel_id=panel.panel_id,
        panel_kind=panel.panel_kind,
        cases=tuple(c for i, c in enumerate(panel.cases) if i % ctx.world_size == ctx.rank),
        raw_windows=panel.raw_windows if ctx.is_primary else (),
        raw_window_utf8_bytes=panel.raw_window_utf8_bytes if ctx.is_primary else (),
        long_docs=panel.long_docs if ctx.is_primary else (),
        long_context_lens=panel.long_context_lens if ctx.is_primary else (),
        long_target_window=panel.long_target_window,
        contamination_hits=panel.contamination_hits,
        verifier_version=panel.verifier_version,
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
    if payload.get("campaign_attempt"):
        qualify_sandbox_backend(metered_backend)
    exclusions = _load_build_exclusions(
        build_dir,
        manifest=manifest,
        expected_seed=seed if (build_dir is not None and not allow_fixture) else None,
        min_cases_per_domain=cases_per_domain if (build_dir is not None and not allow_fixture) else None,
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
            train_fp_set |= _task_fingerprints(t_tr)
    train_fps = frozenset(train_fp_set)

    panel, task_map, world_map, chat_constraints = build_eval_panel_and_tasks(
        tok,
        panel_id=f"aro_eval_{panel_kind}_{seed}",
        panel_kind=panel_kind,
        cases_per_domain=cases_per_domain,
        seed=seed,
        max_new_tokens=max_new_tokens,
        model_max_seq_len=model.cfg.max_seq_len,
        train_prompt_fingerprints=train_fps,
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
                    # Keep exact `"invalid_intermediate_tool_call"` for warehouse `tools` because
                    # `posttrain_eval.is_tools_chain_ok` checks exact membership; retain exact
                    # `step_python_tool_turn` error detail for `python_tool` diagnostics.
                    failed_tool_reasons[case.case_id] = err if case.domain == "python_tool" else ""
            return host_ids

        def _verify(case: EvalCase, gen_ids: tuple[int, ...]) -> VerificationVerdict:
            with tool_state_lock:
                cur_world = active_worlds.get(case.case_id)
                tool_err = failed_tool_reasons.get(case.case_id)
            verdict = _verify_eval_case(
                case,
                gen_ids,
                task_map=task_map,
                chat_constraints=chat_constraints,
                bt=bt,
                sandbox_backend=metered_backend,
                world=cur_world,
                tool_failed=tool_err is not None,
                tool_failure_reason=tool_err or None,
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

        if ctx.world_size == 1:
            rep = evaluate_stage(
                mdl,
                panel,
                _verify,
                stage=eval_stage_name,
                checkpoint_sha256=ckpt_sha,
                public_macro=pub_macro,
                tool_responder=_respond_tool,
                stop_deadline_unix=stop_deadline_unix,
                panel_sha256=panel_sha,
                use_compile=dev.type == "cuda",
                graph_decode=assessment is not None,
            )
            validate_eval_roster(panel, rep)
        else:
            # Shard cases cleanly across ALL ranks when world_size > 1 (zero idle GPUs!).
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
                "cache_version": EVAL_BASELINE_CACHE_VERSION,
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
        if ctx.is_primary and assessment is None and cache_file.is_file():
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

        if assessment is not None and panel_kind == "dev":
            incumbent, cached, truncated = _eval_or_load_cached_checkpoint_report(
                V5_PATH, expected_sha=V5_SHA, label="Dev incumbent", write_index=False,
            )
            if (
                cached or truncated or incumbent is None or incumbent.checkpoint_sha256 != V5_SHA
                or incumbent.panel_sha256 != child_report.panel_sha256
            ):
                raise ValueError("Missing matched v5 development comparison")
            out["incumbent_sha256"] = V5_SHA
            out["incumbent_report_sha256"] = atomic_write_json(attempt_dir / "incumbent_report.json", asdict(incumbent))

        if ctx.is_primary:
            assert parent_report is not None  # noqa: S101
            base_rep_file = attempt_dir / "baseline_report.json"
            _ = atomic_write_json(base_rep_file, asdict(parent_report))
            out["baseline_report_path"] = str(base_rep_file)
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
    if not payload.get("campaign_attempt"):
        yield
        return
    if dev.type != "cuda" or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("CD2 evaluation requires strict FP32 masters on the approved device")
    model.cfg = replace(model.cfg, readout_gap_version=2)
    _ = model.eval()
    tag = posttrain_compile_workload_tag(
        "eval_cd2_" + str(payload["approval_sha256"]), asdict(model.cfg), dtype=str(model.token_emb.dtype),
        fp8=False, bucket_lens=[512, 1024], microbatch_tokens=CD2_DECODE_ROWS,
    )
    with _train_numerics(dev, fp8=False, strict=True), portable_compile_cache_scope_for_tag(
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
        require_locked_corpus=True,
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
    result.update(price_public_work(timings, POSTTRAIN_PUBLIC_EVAL_TASKS))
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
                _screen_preference_parent(
                    model, load_verified_tokenizer(tok_path), seed=seed, count=count, exclusions=exclusions,
                    parent_sha=parent_sha, attempt_dir=attempt_dir, ctx=ctx, dev=dev,
                )
            result = _run_pref_stage(
                model,
                payload,
                ctx,
                build_dir=build_dir,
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
                parent_sha256=parent_sha,
                attempt_dir=attempt_dir,
                dev=dev,
                stop_deadline_unix=stop_deadline_unix,
                device_type=device_type,
            )
        elif trial_mode == "eval" or (stage_str == "eval" and payload.get("campaign_attempt")):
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
            with _campaign_eval_scope(model, dev, output_root, payload):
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

        if trial_mode and ctx.is_primary:
            if stop_deadline_unix is None or time.time() >= stop_deadline_unix:
                raise ValueError("CD2 calibration exceeded its deadline")
            result.update({
                "stage": "calibrate", "calibrate_for": trial_mode, "probes_executed": [trial_mode],
                "attempt": payload["campaign_attempt"], "approval_sha256": payload["approval_sha256"],
                "lineage_sha256": payload["lineage_sha256"], "request_sha256": stable_json_sha256(payload),
                "parent_sha256": parent_sha, "sft_fp8": payload["sft_fp8"],
                "world_size": ctx.world_size, "gpu": payload["gpu"], "batch_positions": payload["batch_positions"],
                "max_seq_len": model.cfg.max_seq_len, "sft_execution": payload["sft_execution"],
                "use_compile": dev.type == "cuda", "truncated_by_deadline": False, "qualified": True,
                "readout_gap_version": model.cfg.readout_gap_version,
            })
            _ = atomic_write_json(attempt_dir / "calibration_receipt.json", result)
        elapsed_s = time.perf_counter() - t0
        hourly_rate = _hourly_rate_from_payload(payload, ctx.world_size, device_type)
        spend_usd = round((elapsed_s / 3600.0) * hourly_rate, 4) if hourly_rate > 0.0 else 0.0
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
        if ctx.is_primary and payload.get("campaign_attempt"):
            result.update({
                "attempt": payload["campaign_attempt"], "approval_sha256": payload["approval_sha256"],
                "lineage_sha256": payload["lineage_sha256"], "request_sha256": stable_json_sha256(payload),
            })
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
