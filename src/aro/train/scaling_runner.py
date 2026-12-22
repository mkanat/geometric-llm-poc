"""Resumable WSD scaling runner, validated job specs, and deterministic ARO training controls.

Provides:
  - Strict payload validation (`ScalingJobSpec`, rejecting unknown keys).
  - Separated RNG streams (`emb_seed`, `body_seed`) so varying `spatial_dim` (`N`) preserves
    bitwise-identical initial body weights.
  - Resumable Warmup-Stable-Decay (WSD) training segments with independent cooldown forks,
    deterministic strided/packed window reading, multi-microbatch CUDA Graph gradient
    accumulation, full restart checkpoints, strict FP32 dev telemetry, and inference milestones.
  - Pre-launch cost admission checks with 1.20x safety reserve.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch

from aro.data.scaling_corpus import (
    atomic_write_json,
    sha256_file,
    verify_corpus_manifest,
)
from aro.geometry import (
    measure_embedding_geometry,
    prewarm_static_geometry_cache,
)
from aro.kernels import aro_runtime_mode, fast_hopper_mode, hopper_fp8_mode
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import (
    HybridMuonAdamW,
    ModelOptimizerConfig,
    adamw_is_fused,
    build_model_optimizer,
    clip_and_step_optimizer,
    cpu_threads_scope,
    ensure_adamw_fused_flag,
    highest_precision_scope,
    peak_vram_mib,
    reset_peak_vram,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
    uncapped_ppl,
)
from aro.spec_parsing import MODEL_KINDS, parse_bool, parse_choice, reject_unknown_keys
from aro.train.distributed import (
    DEFAULT_BUCKET_BYTES,
    CoalescedGradAllReducer,
    DistributedContext,
    Zero1MuonSharder,
    allreduce_any_bool_,
    allreduce_max_float,
    allreduce_sum_tensor_,
    barrier,
    broadcast_module_params,
)
from aro.train.train_lm import (
    CudaGraphStepRunner,
    StridedBlockReader,
    WsdSchedule,
    block_manifest_from_raw,
    cpu_state_dict,
    eager_accum_step,
    exact_masked_text_bpb,
    is_wsd_constant_lr_step,
    load_token_tensor,
    save_model_checkpoint,
    write_checkpoint,
    wsd_lr,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence
    from pathlib import Path

    from torch import Tensor

    from aro.data.scaling_corpus import CorpusPhase, PackedCorpusManifest
    from aro.kernels import FP8Mode
    from aro.nn_utils import OptimizerMode, PrecisionMode
    from aro.spec_parsing import ModelKind
    from aro.train.train_lm import CooldownCurve

type BpbAccountingKind = Literal["exact_target_bytes", "split_ratio_estimate"]
type BatchReaderMode = Literal["contiguous", "strided"]


@dataclass(frozen=True, slots=True)
class ScalingJobSpec:
    """Strictly validated specification for one resumable WSD scaling segment or cooldown fork."""

    run_name: str
    model_kind: ModelKind
    model_cfg: dict[str, object]
    corpus_subdir: str
    target_steps: int = 1500
    segment_steps: int = 1500
    microbatch_size: int = 32
    grad_accum_steps: int = 1
    seq_len: int = 128
    peak_lr: float = 3e-3
    min_lr: float | None = None
    warmup_steps: int = 100
    cooldown_start_step: int | None = None
    cooldown_steps: int = 0
    cooldown_curve: CooldownCurve = "linear"
    weight_decay: float = 0.05
    emb_weight_decay: float | None = None
    optimizer_mode: OptimizerMode = "adamw"
    beta2: float = 0.999
    grad_clip: float = 1.0
    precision: PrecisionMode = "fp32"
    seed: int = 42
    emb_seed: int | None = None
    body_seed: int | None = None
    batch_reader_mode: BatchReaderMode = "strided"
    freeze_embeddings: bool = False
    resume_from: str | None = None
    milestone_steps: tuple[int, ...] = ()
    extra_milestone_steps: tuple[int, ...] = ()
    eval_every: int = 250
    eval_batches: int = 8
    use_cuda_graph: bool = True
    use_compile: bool = False
    gpu: str = "L40S"
    corpus_phase: CorpusPhase = "auto"
    reset_data_cursor: bool = False
    fast_hopper: bool = False
    fp8_mode: FP8Mode = "off"
    adamw_lr_scale: float = 1.0
    eval_tokens: int | None = None
    expected_parent_step: int | None = None
    expected_parent_phase: str | None = None
    world_size: int = 1

    @property
    def resolved_min_lr(self) -> float:
        """Resolved cooldown floor LR (`0.1 * peak_lr` when `min_lr` is omitted)."""
        return 0.1 * self.peak_lr if self.min_lr is None else self.min_lr

    @property
    def resolved_emb_seed(self) -> int:
        """Resolved embedding initialization seed (`1000 + seed` by default)."""
        return 1000 + self.seed if self.emb_seed is None else self.emb_seed

    @property
    def resolved_body_seed(self) -> int:
        """Resolved body initialization seed (`2000 + seed` by default)."""
        return 2000 + self.seed if self.body_seed is None else self.body_seed

    def to_payload(self) -> dict[str, object]:
        """Serialize this spec to a plain JSON-safe dictionary."""
        raw = asdict(self)
        raw["milestone_steps"] = list(self.milestone_steps)
        raw["extra_milestone_steps"] = list(self.extra_milestone_steps)
        return raw

    @staticmethod
    def from_payload(raw: dict[str, object]) -> ScalingJobSpec:
        """Reconstruct a typed `ScalingJobSpec`, rejecting unknown keys and invalid values."""
        reject_unknown_keys("ScalingJobSpec", raw, (f.name for f in fields(ScalingJobSpec)))

        def opt_int(key: str) -> int | None:
            val = raw.get(key)
            return None if val is None else int(str(val))

        min_lr_raw = raw.get("min_lr")
        emb_wd_raw = raw.get("emb_weight_decay")
        resume_raw = raw.get("resume_from")
        return ScalingJobSpec(
            run_name=str(raw["run_name"]),
            model_kind=parse_choice("model_kind", raw["model_kind"], MODEL_KINDS),
            model_cfg=dict(cast("dict[str, object]", raw["model_cfg"])),
            corpus_subdir=str(raw["corpus_subdir"]),
            target_steps=int(str(raw.get("target_steps", 1500))),
            segment_steps=int(str(raw.get("segment_steps", 1500))),
            microbatch_size=int(str(raw.get("microbatch_size", 32))),
            grad_accum_steps=int(str(raw.get("grad_accum_steps", 1))),
            seq_len=int(str(raw.get("seq_len", 128))),
            peak_lr=float(str(raw.get("peak_lr", 3e-3))),
            min_lr=float(str(min_lr_raw)) if min_lr_raw is not None else None,
            warmup_steps=int(str(raw.get("warmup_steps", 100))),
            cooldown_start_step=opt_int("cooldown_start_step"),
            cooldown_steps=int(str(raw.get("cooldown_steps", 0))),
            cooldown_curve=parse_choice(
                "cooldown_curve",
                raw.get("cooldown_curve", "linear"),
                ("linear", "one_minus_sqrt"),
            ),
            weight_decay=float(str(raw.get("weight_decay", 0.05))),
            emb_weight_decay=float(str(emb_wd_raw)) if emb_wd_raw is not None else None,
            optimizer_mode=parse_choice(
                "optimizer_mode",
                raw.get("optimizer_mode", "adamw"),
                ("adamw", "muon_adamw"),
            ),
            beta2=float(str(raw.get("beta2", 0.999))),
            grad_clip=float(str(raw.get("grad_clip", 1.0))),
            precision=parse_choice("precision", raw.get("precision", "fp32"), ("fp64", "fp32")),
            seed=int(str(raw.get("seed", 42))),
            emb_seed=opt_int("emb_seed"),
            body_seed=opt_int("body_seed"),
            batch_reader_mode=parse_choice(
                "batch_reader_mode", raw.get("batch_reader_mode", "strided"), ("contiguous", "strided")
            ),
            freeze_embeddings=parse_bool("freeze_embeddings", raw.get("freeze_embeddings", False)),
            resume_from=str(resume_raw) if resume_raw is not None else None,
            milestone_steps=tuple(
                int(str(x)) for x in cast("list[object]", raw.get("milestone_steps", []))
            ),
            extra_milestone_steps=tuple(
                int(str(x)) for x in cast("list[object]", raw.get("extra_milestone_steps", []))
            ),
            eval_every=int(str(raw.get("eval_every", 250))),
            eval_batches=int(str(raw.get("eval_batches", 8))),
            use_cuda_graph=parse_bool("use_cuda_graph", raw.get("use_cuda_graph", True)),
            use_compile=parse_bool("use_compile", raw.get("use_compile", False)),
            gpu=str(raw.get("gpu", "L40S")),
            corpus_phase=parse_choice(
                "corpus_phase",
                raw.get("corpus_phase", "auto"),
                ("auto", "main", "extension", "long_extension"),
            ),
            reset_data_cursor=parse_bool("reset_data_cursor", raw.get("reset_data_cursor", False)),
            fast_hopper=parse_bool("fast_hopper", raw.get("fast_hopper", False)),
            fp8_mode=parse_choice("fp8_mode", raw.get("fp8_mode", "off"), ("off", "safe")),
            adamw_lr_scale=float(str(raw.get("adamw_lr_scale", 1.0))),
            eval_tokens=opt_int("eval_tokens"),
            expected_parent_step=opt_int("expected_parent_step"),
            expected_parent_phase=(
                None if raw.get("expected_parent_phase") is None else str(raw["expected_parent_phase"])
            ),
            world_size=int(str(raw.get("world_size", 1))),
        )


@dataclass(frozen=True, slots=True)
class TierALogEntry:
    """Frequent Tier A training health check record."""

    step: int
    tokens_seen: int
    distinct_tokens_seen: int
    lr: float
    train_loss: float
    grad_norm: float
    dev_nll: float
    dev_ppl: float
    dev_bpb: float
    tokens_per_sec: float
    eod_count: int = 0
    grad_clipped: bool = False
    clipped_steps_interval: int = 0
    max_grad_norm_interval: float = 0.0
    dev_bpb_kind: BpbAccountingKind = "split_ratio_estimate"
    dev_scored_targets: int = 0
    dev_scored_utf8_bytes: int = 0
    dev_nll_sum: float = 0.0
    optimizer_group_lrs: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ScalingSegmentResult:
    """Structured telemetry returned after one resumable scaling training segment."""

    run_name: str
    model_kind: ModelKind
    gpu_requested: str
    gpu_actual: str
    precision: PrecisionMode
    actual_dtype: str
    tf32_matmul_enabled: bool
    num_params: int
    num_embedding_params: int
    num_body_params: int
    start_step: int
    end_step: int
    target_steps: int
    completed: bool
    tokens_seen: int
    distinct_tokens_seen: int
    data_cursor: int
    elapsed_seconds: float
    tokens_per_sec: float
    peak_vram_mib: float
    final_dev_nll: float
    final_dev_ppl: float
    final_dev_bpb: float
    resume_checkpoint_path: str
    saved_milestones: tuple[str, ...]
    history: tuple[TierALogEntry, ...]
    emb_geometry: dict[str, float] | None = None
    attempt_id: str = ""
    lineage_sha256: str = ""
    fp8_mode: str = "off"
    dev_scored_targets: int = 0
    dev_scored_utf8_bytes: int = 0
    parent_checkpoint_sha256: str | None = None
    telemetry_schema_version: str = "aro_scaling_v2"
    probe_manifest_sha256: str = ""
    precision_diagnostics: dict[str, object] | None = None
    geometry_diagnostics: dict[str, object] | None = None
    world_size: int = 1


def copy_aro_body_weights(src: AROLanguageModel, dst: AROLanguageModel) -> None:
    """Copy all body parameters from `src` into `dst`."""
    _ = dst.layers.load_state_dict(src.layers.state_dict())
    _ = dst.readout.load_state_dict(src.readout.state_dict())
    with torch.no_grad():
        _ = dst.log_gamma.copy_(src.log_gamma.to(device=dst.log_gamma.device, dtype=dst.log_gamma.dtype))
    _ = dst.init_s.load_state_dict(src.init_s.state_dict())


def init_scaling_model(spec: ScalingJobSpec) -> AROLanguageModel:
    """Instantiate an ARO model with separated RNG streams so `N` never shifts body init."""
    # Seed backbone weights from `resolved_body_seed` at `spatial_dim == resolved_frame_dim`
    # so varying `spatial_dim` preserves bitwise-identical initial body weights whenever `K` is fixed.
    cfg = AROLMConfig.from_dict(spec.model_cfg)
    seed_all(spec.resolved_body_seed)
    if cfg.spatial_dim == cfg.resolved_frame_dim:
        model_aro = AROLanguageModel(cfg)
    else:
        ref_cfg = dict(spec.model_cfg)
        ref_cfg["spatial_dim"] = cfg.resolved_frame_dim
        body_ref = AROLanguageModel(AROLMConfig.from_dict(ref_cfg))
        model_aro = AROLanguageModel(cfg)
        copy_aro_body_weights(body_ref, model_aro)

    emb_gen = torch.Generator(device="cpu").manual_seed(spec.resolved_emb_seed)
    with torch.no_grad():
        _ = model_aro.token_emb.copy_(
            torch.randn(model_aro.token_emb.shape, generator=emb_gen) * 0.5
        )
    if spec.freeze_embeddings:
        model_aro.token_emb.requires_grad = False
    return model_aro


def check_cost_admission(
    *,
    spent_usd: float,
    running_usd: float,
    est_compute_usd: float,
    budget_ceiling_usd: float,
) -> float:
    """Validate `spent + running + 1.20 * est <= budget_ceiling` and return reserved USD."""
    if est_compute_usd < 0.0:
        raise ValueError(f"est_compute_usd must be non-negative, got {est_compute_usd}")
    reserved = 1.20 * est_compute_usd
    projected_total = spent_usd + running_usd + reserved
    if projected_total > budget_ceiling_usd:
        raise ValueError(
            f"Cost admission rejected: spent=${spent_usd:.4f} + running=${running_usd:.4f} + "
            + f"reserved(1.2x)=${reserved:.4f} = ${projected_total:.4f} > ceiling=${budget_ceiling_usd:.4f}"
        )
    return reserved


def current_git_revision() -> str:
    """Return short Git HEAD hash or `'unknown'` when outside a Git checkout."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def save_inference_checkpoint(
    path: Path,
    model: AROLanguageModel,
    spec: ScalingJobSpec,
    metadata: dict[str, object],
) -> None:
    """Save a lightweight CPU inference checkpoint loadable by `aro.models.checkpoint.load_checkpoint`."""
    save_model_checkpoint(
        path,
        model,
        model_kind=spec.model_kind,
        precision=spec.precision,
        training_seq_len=spec.seq_len,
        summary=metadata,
    )


def average_inference_checkpoints(  # noqa: PLR0914
    paths_and_weights: Sequence[tuple[Path, float]],
    out_path: Path,
    *,
    dev_metrics: dict[str, object] | None = None,
) -> str:
    """Sequentially average inference checkpoints on CPU, preserving terminal fixed buffers.

    Loads the terminal checkpoint as the base model (retaining fixed buffers such as
    `frame_contrasts` unchanged), streams each source checkpoint on CPU via `mmap=True` to
    accumulate the weighted parameter sum, records source hashes/weights and `"phase"` in
    `summary`, and returns the SHA-256 hex digest of `out_path`.
    """
    if not paths_and_weights:
        raise ValueError("paths_and_weights must be non-empty")
    weight_sum = sum(w for _, w in paths_and_weights)
    if any(not math.isfinite(w) or w <= 0.0 for _, w in paths_and_weights) or not math.isclose(
        weight_sum, 1.0, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError(f"Averaging weights must be positive and sum to 1.0, got sum={weight_sum}")

    terminal_path, _ = paths_and_weights[-1]
    terminal_loaded = load_checkpoint(terminal_path, device="cpu")
    averaged_model = terminal_loaded.model
    terminal_payload = terminal_loaded.payload
    model_kind: ModelKind = parse_choice("model_kind", terminal_payload["model_kind"], MODEL_KINDS)
    model_cfg_raw = dict(cast("dict[str, object]", terminal_payload["model_cfg"]))
    precision = terminal_payload.get("precision")
    training_seq_len = terminal_payload.get("training_seq_len")
    terminal_summary = dict(cast("dict[str, object]", terminal_payload.get("summary", {})))
    del terminal_loaded, terminal_payload

    named_params = tuple(averaged_model.named_parameters())
    sources: list[dict[str, object]] = []
    for idx, (ckpt_path, weight) in enumerate(paths_and_weights):
        ckpt_sha = sha256_file(ckpt_path)
        raw = cast(
            "dict[str, object]",
            torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True),
        )
        if raw.get("model_cfg") != model_cfg_raw:
            raise ValueError(f"Checkpoint {ckpt_path} model_cfg differs from terminal checkpoint")
        state = cast("dict[str, Tensor]", raw["state_dict"])
        summary = cast("dict[str, object]", raw.get("summary", {}))
        sources.append(
            {
                "path": ckpt_path.name,
                "sha256": ckpt_sha,
                "weight": float(weight),
                "step": summary.get("step"),
            }
        )
        with torch.no_grad():
            for name, param in named_params:
                src_t = state[name]
                if idx == 0:
                    _ = param.copy_(src_t)
                    _ = param.mul_(float(weight))
                else:
                    _ = param.add_(src_t, alpha=float(weight))
        del raw, state

    base_summary = {
        k: v
        for k, v in terminal_summary.items()
        if not k.startswith("dev_") and not k.startswith("final_dev_")
    }
    out_summary: dict[str, object] = {
        **base_summary,
        "phase": str(terminal_summary.get("phase") or "extension"),
        "averaging": {
            "method": "weighted_parameter_average",
            "sources": sources,
            "weights": [float(w) for _, w in paths_and_weights],
        },
    }
    if dev_metrics is not None:
        out_summary.update(dev_metrics)
    extra_meta: dict[str, object] = {"summary": out_summary}
    if precision is not None:
        extra_meta["precision"] = precision
    if training_seq_len is not None:
        extra_meta["training_seq_len"] = training_seq_len
    save_model_checkpoint(out_path, averaged_model, model_kind=model_kind, **extra_meta)
    return sha256_file(out_path)


def compute_run_lineage_sha256(spec: ScalingJobSpec, manifest: PackedCorpusManifest) -> str:
    """Compute canonical SHA-256 over ALL immutable training, trajectory, eval, and corpus semantics."""
    payload: dict[str, object] = {
        "model_kind": spec.model_kind,
        "model_cfg": spec.model_cfg,
        "corpus_manifest_hash": manifest.train.sha256,
        "tokenizer_hash": manifest.tokenizer_sha256,
        "corpus_phase": spec.corpus_phase,
        "batch_reader_mode": spec.batch_reader_mode,
        "microbatch_size": spec.microbatch_size,
        "grad_accum_steps": spec.grad_accum_steps,
        "effective_batch_tokens": spec.microbatch_size * spec.grad_accum_steps * spec.seq_len,
        "seq_len": spec.seq_len,
        "optimizer_mode": spec.optimizer_mode,
        "peak_lr": spec.peak_lr,
        "min_lr": spec.resolved_min_lr,
        "adamw_lr_scale": spec.adamw_lr_scale,
        "weight_decay": spec.weight_decay,
        "emb_weight_decay": spec.emb_weight_decay,
        "beta2": spec.beta2,
        "grad_clip": spec.grad_clip,
        "precision": spec.precision,
        "fp8_mode": spec.fp8_mode,
        "fast_hopper": spec.fast_hopper,
        "freeze_embeddings": spec.freeze_embeddings,
        "use_compile": spec.use_compile,
        "use_cuda_graph": spec.use_cuda_graph,
        "warmup_steps": spec.warmup_steps,
        "cooldown_start_step": spec.cooldown_start_step,
        "cooldown_steps": spec.cooldown_steps,
        "eval_tokens": spec.eval_tokens,
        "eval_batches": spec.eval_batches,
        "expected_parent_step": spec.expected_parent_step,
        "expected_parent_phase": spec.expected_parent_phase,
        "seed": spec.seed,
        "emb_seed": spec.emb_seed,
        "body_seed": spec.body_seed,
    }
    if spec.cooldown_curve != "linear":
        payload["cooldown_curve"] = spec.cooldown_curve
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _compute_probe_manifest_sha256(
    spec: ScalingJobSpec,
    manifest: PackedCorpusManifest,
    *,
    dev_byte_table_sha256: str,
) -> str:
    ev_n, ev_b = dev_eval_shape(spec)
    payload = {
        "dev_filename": manifest.dev.filename,
        "dev_sha256": manifest.dev.sha256,
        "dev_tokens": manifest.dev.num_tokens,
        "dev_docs": manifest.dev.num_docs,
        "dev_utf8_bytes": manifest.dev.num_utf8_bytes,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "dev_byte_table_sha256": dev_byte_table_sha256,
        "eod_token_id": manifest.eod_token_id,
        "excluded_target_ids": [manifest.eod_token_id],
        "seq_len": spec.seq_len,
        "eval_batch_size": ev_b,
        "eval_batches": ev_n,
        "eval_tokens": spec.eval_tokens,
        "target_mask_policy": "exact_target_bytes_excluding_eod_cross_doc",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _ResumeSnapshot:
    """Full state saved for exact resumable WSD segments, phase transitions, and cooldown forks."""

    model: AROLanguageModel
    opt: torch.optim.Optimizer
    spec: ScalingJobSpec
    manifest: PackedCorpusManifest
    lineage_sha256: str
    global_step: int
    tokens_seen: int
    distinct_tokens_seen: int
    data_cursor: int
    history: list[TierALogEntry]
    dev: torch.device
    parent_checkpoint_sha256: str | None = None
    phase_origin_checkpoint_sha256: str | None = None
    attempt_id: str = ""
    cumulative_clipped_steps: int = 0
    nonfinite_events: int = 0
    optimizer_state_override: dict[str, object] | None = None


def _save_resume_checkpoint(
    path: Path,
    snap: _ResumeSnapshot,
) -> None:
    cuda_rng = (
        torch.cuda.get_rng_state(snap.dev).cpu()
        if snap.dev.type == "cuda"
        else None
    )
    opt_state = (
        snap.optimizer_state_override
        if snap.optimizer_state_override is not None
        else snap.opt.state_dict()
    )
    payload: dict[str, object] = {
        "model_state": cpu_state_dict(snap.model),
        "optimizer_state": opt_state,
        "global_step": snap.global_step,
        "tokens_seen": snap.tokens_seen,
        "distinct_tokens_seen": snap.distinct_tokens_seen,
        "schedule_state": {
            "peak_lr": snap.spec.peak_lr,
            "min_lr": snap.spec.resolved_min_lr,
            "warmup_steps": snap.spec.warmup_steps,
            "cooldown_start_step": snap.spec.cooldown_start_step,
            "cooldown_steps": snap.spec.cooldown_steps,
            "cooldown_curve": snap.spec.cooldown_curve,
        },
        "data_cursor": snap.data_cursor,
        "batch_reader_mode": snap.spec.batch_reader_mode,
        "data_order_seed": snap.manifest.seed,
        "python_rng_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": cuda_rng,
        "model_config": asdict(snap.model.cfg),
        "training_config": snap.spec.to_payload(),
        "tokenizer_hash": snap.manifest.tokenizer_sha256,
        "corpus_manifest_hash": snap.manifest.train.sha256,
        "lineage_sha256": snap.lineage_sha256,
        "parent_checkpoint_sha256": snap.parent_checkpoint_sha256,
        "phase_origin_checkpoint_sha256": snap.phase_origin_checkpoint_sha256,
        "attempt_id": snap.attempt_id,
        "code_revision": current_git_revision(),
        "precision": snap.spec.precision,
        "cumulative_clipped_steps": snap.cumulative_clipped_steps,
        "nonfinite_events": snap.nonfinite_events,
        "history": [asdict(h) for h in snap.history],
    }
    write_checkpoint(path, payload)


def _parse_tier_a_entry(h: dict[str, object]) -> TierALogEntry:
    opt_lrs_raw = h.get("optimizer_group_lrs")
    opt_lrs = (
        {str(k): float(str(v)) for k, v in cast("dict[str, object]", opt_lrs_raw).items()}
        if isinstance(opt_lrs_raw, dict)
        else None
    )
    return TierALogEntry(
        step=int(str(h["step"])),
        tokens_seen=int(str(h["tokens_seen"])),
        distinct_tokens_seen=int(str(h["distinct_tokens_seen"])),
        lr=float(str(h["lr"])),
        train_loss=float(str(h["train_loss"])),
        grad_norm=float(str(h["grad_norm"])),
        dev_nll=float(str(h["dev_nll"])),
        dev_ppl=float(str(h["dev_ppl"])),
        dev_bpb=float(str(h["dev_bpb"])),
        tokens_per_sec=float(str(h["tokens_per_sec"])),
        eod_count=int(str(h.get("eod_count", 0))),
        grad_clipped=parse_bool("grad_clipped", h.get("grad_clipped", False)),
        clipped_steps_interval=int(str(h.get("clipped_steps_interval", 0))),
        max_grad_norm_interval=float(str(h.get("max_grad_norm_interval", 0.0))),
        dev_bpb_kind=cast(
            "BpbAccountingKind",
            str(h.get("dev_bpb_kind", "split_ratio_estimate")),
        ),
        dev_scored_targets=int(str(h.get("dev_scored_targets", 0))),
        dev_scored_utf8_bytes=int(str(h.get("dev_scored_utf8_bytes", 0))),
        dev_nll_sum=float(str(h.get("dev_nll_sum", 0.0))),
        optimizer_group_lrs=opt_lrs,
    )


_VALID_PHASE_TRANSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("main", "extension"),
        ("extension", "long_extension"),
        ("main", "long_extension"),
    }
)


def _model_cfg_compatible_for_transition(
    saved_cfg: AROLMConfig,
    target_cfg: AROLMConfig,
    *,
    is_phase_transition: bool,
) -> bool:
    """Exact equality within a phase; allow non-shrinking `max_seq_len` on phase transitions."""
    if saved_cfg == target_cfg:
        return True
    if not is_phase_transition:
        return False
    return (
        saved_cfg.max_seq_len <= target_cfg.max_seq_len
        and replace(saved_cfg, max_seq_len=target_cfg.max_seq_len) == target_cfg
    )


def _validate_resume_lineage(  # noqa: PLR0912, PLR0914, PLR0915
    raw: dict[str, object],
    spec: ScalingJobSpec,
    manifest: PackedCorpusManifest,
    expected_model_cfg: AROLMConfig,
) -> int:
    """Validate checkpoint compatibility with the current corpus, model config, and phase."""
    if str(raw["tokenizer_hash"]) != manifest.tokenizer_sha256:
        raise ValueError("Resume checkpoint tokenizer_hash does not match corpus manifest")

    saved_model_cfg = raw.get("model_config")
    if saved_model_cfg is None or not isinstance(saved_model_cfg, dict):
        raise ValueError("Resume checkpoint missing model_config")
    restored_cfg = AROLMConfig.from_dict(cast("dict[str, object]", saved_model_cfg))

    saved_tc_raw = raw.get("training_config")
    if saved_tc_raw is None or not isinstance(saved_tc_raw, dict):
        raise ValueError("Resume checkpoint missing training_config")
    saved_spec = ScalingJobSpec.from_payload(cast("dict[str, object]", saved_tc_raw))

    saved_phase = saved_spec.corpus_phase
    is_phase_transition = saved_phase != spec.corpus_phase
    is_main_to_extension = saved_phase == "main" and spec.corpus_phase == "extension"

    allowed_manifest_hashes = {manifest.train.sha256}
    if is_main_to_extension and manifest.parent_manifest_root_sha256 is not None:
        allowed_manifest_hashes.add(manifest.parent_manifest_root_sha256)
    if str(raw["corpus_manifest_hash"]) not in allowed_manifest_hashes:
        raise ValueError("Resume checkpoint corpus_manifest_hash does not match corpus manifest")

    if not _model_cfg_compatible_for_transition(
        restored_cfg, expected_model_cfg, is_phase_transition=is_phase_transition
    ):
        raise ValueError(
            f"Resume checkpoint model_config {restored_cfg} != current {expected_model_cfg}"
        )

    saved_eff_tokens = saved_spec.microbatch_size * saved_spec.grad_accum_steps * saved_spec.seq_len
    cur_eff_tokens = spec.microbatch_size * spec.grad_accum_steps * spec.seq_len
    if saved_eff_tokens != cur_eff_tokens:
        raise ValueError(
            f"Resume checkpoint effective_batch_tokens={saved_eff_tokens} != current {cur_eff_tokens}"
        )
    if not is_phase_transition and saved_spec.seq_len != spec.seq_len:
        raise ValueError(f"Resume checkpoint seq_len={saved_spec.seq_len} != current {spec.seq_len}")

    resumed_step = int(str(raw["global_step"]))
    saved_already_cooled = (
        saved_spec.cooldown_start_step is not None
        and saved_spec.cooldown_steps > 0
        and saved_spec.cooldown_start_step < resumed_step
    )
    allow_cooldown_override = is_main_to_extension and not saved_already_cooled
    locked_fields: tuple[str, ...] = (
        "batch_reader_mode",
        "optimizer_mode",
        "precision",
        "fp8_mode",
        "weight_decay",
        "emb_weight_decay",
        "beta2",
        "eval_tokens",
        "peak_lr",
        "adamw_lr_scale",
        "grad_clip",
        "warmup_steps",
        "fast_hopper",
        "freeze_embeddings",
        "seed",
        "emb_seed",
        "body_seed",
    )
    if not allow_cooldown_override:
        locked_fields = (*locked_fields, "resolved_min_lr", "cooldown_curve")
    for field_name in locked_fields:
        saved_val = cast("object", getattr(saved_spec, field_name))
        cur_val = cast("object", getattr(spec, field_name))
        if saved_val != cur_val:
            raise ValueError(
                f"Resume checkpoint {field_name}={saved_val!r} != current {cur_val!r}"
            )

    if resumed_step > spec.target_steps:
        raise ValueError(
            f"Resume checkpoint step {resumed_step} overshoots requested target_steps={spec.target_steps}"
        )

    if is_phase_transition:
        if not spec.reset_data_cursor:
            raise ValueError(
                f"Phase transition {saved_phase!r} -> {spec.corpus_phase!r} requires reset_data_cursor=True"
            )
        if (saved_phase, spec.corpus_phase) not in _VALID_PHASE_TRANSITIONS:
            raise ValueError(
                f"Unsupported phase transition {saved_phase!r} -> {spec.corpus_phase!r}"
            )
        if spec.expected_parent_phase is not None and saved_phase != spec.expected_parent_phase:
            raise ValueError(
                f"Phase transition parent phase mismatch: checkpoint={saved_phase!r} != expected={spec.expected_parent_phase!r}"
            )
        if spec.expected_parent_step is not None and resumed_step != spec.expected_parent_step:
            raise ValueError(
                f"Phase transition parent step mismatch: checkpoint step={resumed_step} != "
                + f"expected_parent_step={spec.expected_parent_step}"
            )
    elif spec.reset_data_cursor:
        raise ValueError(
            f"reset_data_cursor=True is forbidden during same-phase ({spec.corpus_phase!r}) resume"
        )
    else:
        saved_cd = (saved_spec.cooldown_start_step, saved_spec.cooldown_steps)
        cur_cd = (spec.cooldown_start_step, spec.cooldown_steps)
        cur_retroactive_cool = (
            spec.cooldown_start_step is not None
            and spec.cooldown_steps > 0
            and spec.cooldown_start_step < resumed_step
        )
        if (saved_already_cooled or cur_retroactive_cool) and saved_cd != cur_cd:
            raise ValueError(
                f"Resume checkpoint cooldown schedule {saved_cd} incompatible with current {cur_cd} "
                + f"at step {resumed_step}"
            )
    return resumed_step


def _restore_resume_state(
    raw: dict[str, object],
    rt: SegmentRuntime,
) -> tuple[int, int, int, int, list[TierALogEntry], int, int]:
    resumed_step = int(str(raw["global_step"]))
    _ = rt.model.load_state_dict(cast("dict[str, Tensor]", raw["model_state"]))
    opt_state_raw = cast("dict[str, object]", raw["optimizer_state"])
    if rt.muon_sharder is not None:
        opt_state_raw = rt.muon_sharder.filter_optimizer_state_for_rank(opt_state_raw)
    rt.opt.load_state_dict(opt_state_raw)
    ensure_adamw_fused_flag(rt.opt, expected_fused=rt.expected_fused)
    random.setstate(cast("tuple[object, ...]", raw["python_rng_state"]))
    torch.set_rng_state(cast("Tensor", raw["torch_cpu_rng_state"]))
    cuda_rng = raw.get("torch_cuda_rng_state")
    if rt.dev.type == "cuda" and isinstance(cuda_rng, torch.Tensor):
        torch.cuda.set_rng_state(cuda_rng, device=rt.dev)
    hist_raw = cast("list[dict[str, object]]", raw.get("history", []))
    history = [_parse_tier_a_entry(h) for h in hist_raw]
    cum_clipped = int(str(raw.get("cumulative_clipped_steps", 0)))
    cum_nonfinite = int(str(raw.get("nonfinite_events", 0)))
    return (
        resumed_step,
        int(str(raw["tokens_seen"])),
        int(str(raw["distinct_tokens_seen"])),
        int(str(raw["data_cursor"])),
        history,
        cum_clipped,
        cum_nonfinite,
    )


def build_scaling_optimizer(
    model: AROLanguageModel,
    spec: ScalingJobSpec,
    *,
    use_fused: bool = True,
) -> torch.optim.Optimizer:
    """Build the production scaling-segment optimizer (`use_fused=False` gives the eager reference)."""
    return build_model_optimizer(
        model,
        ModelOptimizerConfig(
            optimizer_mode=spec.optimizer_mode,
            lr=spec.peak_lr,
            betas=(0.9, spec.beta2),
            weight_decay=spec.weight_decay,
            emb_weight_decay=spec.emb_weight_decay,
            use_fused=use_fused,
        ),
    )


@dataclass(slots=True)
class SegmentRuntime:
    """Model, optimizer, compiled step, and corpus readers for one scaling segment."""

    model: AROLanguageModel
    opt: torch.optim.Optimizer
    expected_fused: bool
    trainable_params: list[torch.nn.Parameter]
    schedule: WsdSchedule
    loss_fn: Callable[[Tensor, Tensor], Tensor]
    graph_runner: CudaGraphStepRunner | None
    block_reader: StridedBlockReader
    dev_data: Tensor
    dev_byte_lengths: tuple[int, ...]
    dev_byte_table_sha256: str
    replay_prefix: list[int]
    manifest: PackedCorpusManifest
    lineage_sha256: str
    dev: torch.device
    gpu_actual: str
    init_emb: Tensor
    update_graph: torch.cuda.CUDAGraph | None = None
    muon_apply_graph: torch.cuda.CUDAGraph | None = None
    update_graph_lr: float | None = None
    update_grad_norm: Tensor | None = None
    eager_opt_steps_done: int = 0
    dist_ctx: DistributedContext = field(default_factory=DistributedContext)
    grad_reducer: CoalescedGradAllReducer | None = None
    muon_sharder: Zero1MuonSharder | None = None


@contextmanager
def scaling_numerics_scope(spec: ScalingJobSpec, dev: torch.device) -> Generator[None]:
    """Enter the thread, `fast_hopper_mode`, `hopper_fp8_mode`, and strict FP32 matmul settings."""
    if spec.adamw_lr_scale <= 0.0:
        raise ValueError(f"adamw_lr_scale must be positive, got {spec.adamw_lr_scale}")
    with (
        cpu_threads_scope(dev, 16),
        highest_precision_scope(),
        fast_hopper_mode() if spec.fast_hopper else nullcontext(),
        hopper_fp8_mode(spec.fp8_mode) if spec.fast_hopper and spec.fp8_mode != "off" else nullcontext(),
    ):
        yield


def build_production_loss_fn(
    model: AROLanguageModel,
    spec: ScalingJobSpec,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Compile `model` once when `spec.use_compile` is set and return its direct `(xb, yb) -> loss`."""
    if spec.use_compile:
        model.compile_backbone_layers()
    return model.forward_loss


def capture_production_graph(  # noqa: PLR0913
    model: AROLanguageModel,
    spec: ScalingJobSpec,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    opt: torch.optim.Optimizer,
    dev: torch.device,
    *,
    local_grad_accum_steps: int | None = None,
) -> CudaGraphStepRunner | None:
    """Capture the production CUDA Graph step (`None` when graphs are off or not on CUDA)."""
    if spec.use_cuda_graph and dev.type == "cuda":
        accum = spec.grad_accum_steps if local_grad_accum_steps is None else local_grad_accum_steps
        sample_ids = torch.zeros((spec.microbatch_size, spec.seq_len), dtype=torch.long, device=dev)
        pack_ctx = model.packed_qkv_for_capture() if spec.fast_hopper else nullcontext()
        with pack_ctx:
            return CudaGraphStepRunner(
                loss_fn,
                opt,
                (sample_ids, sample_ids),
                grad_accum_steps=accum,
                loss_scale=1.0 / float(spec.grad_accum_steps),
            )
    return None


def _open_sharded_corpus(
    corpus_dir: Path,
    manifest: PackedCorpusManifest,
    spec: ScalingJobSpec,
) -> tuple[StridedBlockReader, list[int]]:
    if spec.batch_reader_mode != "strided":
        raise ValueError(
            f"Sharded corpus {spec.corpus_subdir!r} supports only batch_reader_mode='strided', "
            + f"got {spec.batch_reader_mode!r}"
        )
    raw_blocks = cast(
        "list[dict[str, object]]",
        json.loads((corpus_dir / manifest.train.filename).read_text(encoding="utf-8")),
    )
    block_manifest = block_manifest_from_raw(raw_blocks)
    first_block = block_manifest.blocks[0]
    if first_block.seq_len != spec.seq_len:
        raise ValueError(
            f"Sharded block seq_len ({first_block.seq_len}) != spec.seq_len ({spec.seq_len})"
        )
    eff_b = spec.microbatch_size * spec.grad_accum_steps
    if eff_b % first_block.streams != 0:
        raise ValueError(
            f"Effective batch ({eff_b}) must be a positive multiple of block streams ({first_block.streams})"
        )
    return StridedBlockReader(corpus_dir, block_manifest), replay_prefix_sums_from_blocks(raw_blocks)


def prepare_segment_runtime(  # noqa: PLR0914
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    device: str | torch.device,
    dist_ctx: DistributedContext | None = None,
    manifest: PackedCorpusManifest | None = None,
) -> SegmentRuntime:
    """Load the verified corpus and build the model, optimizer and production step of `spec`.

    Call inside `scaling_numerics_scope`.
    """
    ctx = DistributedContext() if dist_ctx is None else dist_ctx
    if spec.grad_accum_steps % ctx.world_size != 0:
        raise ValueError(
            f"grad_accum_steps ({spec.grad_accum_steps}) must be divisible by world_size ({ctx.world_size})"
        )
    local_grad_accum = spec.grad_accum_steps // ctx.world_size
    dev = device if isinstance(device, torch.device) else resolve_device(device)
    gpu_actual = reset_peak_vram(dev)

    corpus_dir = data_root / spec.corpus_subdir
    if manifest is None:
        manifest = verify_corpus_manifest(corpus_dir, phase=spec.corpus_phase, verify_train=False)
    block_reader, replay_prefix = _open_sharded_corpus(corpus_dir, manifest, spec)
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)
    prec_dt = resolve_precision_dtype(spec.precision)
    model = init_scaling_model(spec).to(device=dev, dtype=prec_dt)
    if spec.resume_from is None:
        broadcast_module_params(model, ctx)
    if model.cfg.vocab_size != manifest.vocab_size:
        raise ValueError(
            f"Model vocabulary ({model.cfg.vocab_size}) does not match packed tokenizer ({manifest.vocab_size})"
        )
    if model.cfg.eod_token_id not in {None, manifest.eod_token_id}:
        raise ValueError("Model EOD does not match the packed corpus")
    bt_bytes = (corpus_dir / "token_byte_lengths.bin").read_bytes()
    dev_byte_table_sha256 = hashlib.sha256(bt_bytes).hexdigest()
    arr_bl = np.frombuffer(bt_bytes, dtype="<u2")
    if len(arr_bl) != model.cfg.vocab_size:
        raise ValueError(
            f"token_byte_lengths.bin length ({len(arr_bl)}) != model vocab ({model.cfg.vocab_size})"
        )
    dev_byte_lengths = tuple(int(x) for x in cast("list[int]", arr_bl.tolist()))
    if spec.use_compile:
        prewarm_static_geometry_cache(spec.seq_len, model.token_emb.device, prec_dt)
    _ = model.train(mode=True)
    loss_fn = build_production_loss_fn(model, spec)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = build_scaling_optimizer(model, spec)
    graph_runner = capture_production_graph(
        model, spec, loss_fn, opt, dev, local_grad_accum_steps=local_grad_accum
    )
    bucket_bytes = 256 * 1024 * 1024 if ctx.world_size >= 8 else DEFAULT_BUCKET_BYTES
    grad_reducer = (
        CoalescedGradAllReducer(
            trainable_params,
            dev,
            bucket_bytes=bucket_bytes,
            static_all_present=(graph_runner is not None),
        )
        if ctx.is_distributed
        else None
    )
    muon_sharder: Zero1MuonSharder | None = None
    if (
        ctx.is_distributed
        and isinstance(opt, HybridMuonAdamW)
        and opt.muon is not None
        and prec_dt == torch.float32
    ):
        muon_sharder = Zero1MuonSharder(opt, ctx, dev)
    return SegmentRuntime(
        model=model,
        opt=opt,
        expected_fused=adamw_is_fused(opt),
        trainable_params=trainable_params,
        schedule=WsdSchedule(
            peak_lr=spec.peak_lr,
            min_lr=spec.resolved_min_lr,
            warmup_steps=spec.warmup_steps,
            cooldown_start_step=spec.cooldown_start_step,
            cooldown_steps=spec.cooldown_steps,
            cooldown_curve=spec.cooldown_curve,
        ),
        loss_fn=loss_fn,
        graph_runner=graph_runner,
        block_reader=block_reader,
        dev_data=dev_data,
        dev_byte_lengths=dev_byte_lengths,
        dev_byte_table_sha256=dev_byte_table_sha256,
        replay_prefix=replay_prefix,
        manifest=manifest,
        lineage_sha256=compute_run_lineage_sha256(spec, manifest),
        dev=dev,
        gpu_actual=gpu_actual,
        init_emb=model.token_emb.detach().cpu().clone(),
        dist_ctx=ctx,
        grad_reducer=grad_reducer,
        muon_sharder=muon_sharder,
    )


def step_microbatches(  # noqa: PLR0914
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    cursor: int,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[list[tuple[Tensor, Tensor]], int]:
    """Read this rank's microbatches (or all microbatches when `world_size=1`) plus global next cursor."""
    local_ga = spec.grad_accum_steps // world_size
    first_mb = rank * local_ga
    block_streams = rt.block_reader.manifest.blocks[0].streams
    eff_b = spec.microbatch_size * spec.grad_accum_steps
    n_reads = eff_b // block_streams
    mb = spec.microbatch_size
    microbatches: list[tuple[Tensor, Tensor]] = []
    for i in range(first_mb, first_mb + local_ga):
        rem = mb
        global_row = i * mb
        if (global_row % block_streams) + rem <= block_streams:
            read_off, row0 = divmod(global_row, block_streams)
            xb, yb = rt.block_reader.batch_slice(cursor + read_off, row0, rem)
        else:
            xs: list[Tensor] = []
            ys: list[Tensor] = []
            while rem > 0:
                read_off, row0 = divmod(global_row, block_streams)
                take = min(rem, block_streams - row0)
                xj, yj = rt.block_reader.batch_slice(cursor + read_off, row0, take)
                xs.append(xj)
                ys.append(yj)
                global_row += take
                rem -= take
            xb = torch.cat(xs, dim=0)
            yb = torch.cat(ys, dim=0)
        microbatches.append((xb, yb))
    return microbatches, cursor + n_reads


def _set_step_optimizer_lr(opt: torch.optim.Optimizer, lr_now: float, adamw_lr_scale: float) -> None:
    if isinstance(opt, HybridMuonAdamW):
        if opt.muon is not None:
            for group in opt.muon.param_groups:
                group["lr"] = lr_now
        if opt.adamw is not None:
            adamw_lr = lr_now * adamw_lr_scale
            for group in opt.adamw.param_groups:
                group["lr"] = adamw_lr
        return
    adamw_lr = lr_now * adamw_lr_scale
    for group in opt.param_groups:
        group["lr"] = adamw_lr


def execute_step_update(
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    step_idx: int,
    cursor: int,
    *,
    count_eods: bool = True,
) -> tuple[Tensor, Tensor, float, int, int]:
    """Run one WSD optimizer update; return `(loss, grad_norm, lr, next_cursor, eod_count)`."""
    lr_now = wsd_lr(step_idx, rt.schedule)
    _set_step_optimizer_lr(rt.opt, lr_now, spec.adamw_lr_scale)
    ctx = rt.dist_ctx
    local_batches, next_cursor = step_microbatches(
        rt, spec, cursor, rank=ctx.rank, world_size=ctx.world_size
    )
    eod_id = rt.manifest.eod_token_id
    eod_count = (
        sum(int((xb == eod_id).sum().item()) for xb, _ in local_batches) if count_eods else 0
    )
    if count_eods and ctx.is_distributed:
        eod_t = allreduce_sum_tensor_(torch.tensor(eod_count, device=rt.dev, dtype=torch.int64), ctx)
        eod_count = int(eod_t.item())
    if rt.graph_runner is not None:
        loss_t = rt.graph_runner.forward_backward_accum(local_batches)
    else:
        loss_t = eager_accum_step(
            rt.loss_fn,
            rt.opt,
            local_batches,
            rt.dev,
            loss_scale=1.0 / float(spec.grad_accum_steps),
        )
    if rt.grad_reducer is not None:
        rt.grad_reducer.allreduce_sum_(rt.trainable_params, ctx)
        loss_t = allreduce_sum_tensor_(loss_t.detach().clone(), ctx)
    can_replay_update = (
        rt.graph_runner is not None
        and spec.fast_hopper
        and rt.eager_opt_steps_done >= 2
        and is_wsd_constant_lr_step(step_idx, rt.schedule)
    )
    if can_replay_update:  # pragma: no cover - CUDA Graph optimizer replay on Hopper
        if rt.update_graph is not None and rt.update_graph_lr != lr_now:
            rt.update_graph = None
            rt.muon_apply_graph = None
            rt.update_graph_lr = None
        if rt.update_graph is None:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rt.update_grad_norm = clip_and_step_optimizer(
                    rt.opt, rt.trainable_params, spec.grad_clip
                )
            rt.update_graph = g
            rt.update_graph_lr = lr_now
        rt.update_graph.replay()
        assert rt.update_grad_norm is not None  # noqa: S101
        grad_norm_t = rt.update_grad_norm
    else:
        grad_norm_t = clip_and_step_optimizer(rt.opt, rt.trainable_params, spec.grad_clip)
        rt.eager_opt_steps_done += 1
    if rt.muon_sharder is not None:
        rt.muon_sharder.all_gather_deltas_()
        if can_replay_update:  # pragma: no cover - CUDA Graph Muon apply replay on Hopper
            if rt.muon_apply_graph is None:
                ag = torch.cuda.CUDAGraph()
                with torch.cuda.graph(ag):
                    rt.muon_sharder.apply_gathered_deltas_()
                rt.muon_apply_graph = ag
            rt.muon_apply_graph.replay()
        else:
            rt.muon_sharder.apply_gathered_deltas_()
    return loss_t, grad_norm_t, lr_now, next_cursor, eod_count


@dataclass(slots=True)
class _SegmentLoopState:
    global_step: int
    tokens_seen: int
    distinct_tokens: int
    data_cursor: int
    history: list[TierALogEntry]
    saved_milestones: list[str]
    clipped_steps_t: Tensor
    max_grad_norm_t: Tensor
    nonfinite_any_t: Tensor
    telemetry_counters: dict[str, int]
    dev_nll: float = 0.0
    dev_bpb: float = 0.0
    dev_scored_targets: int = 0
    dev_scored_utf8_bytes: int = 0
    attempt_id: str = ""
    parent_checkpoint_sha256: str | None = None
    phase_origin_checkpoint_sha256: str | None = None
    cumulative_clipped_steps: int = 0
    nonfinite_events: int = 0


def _measure_module_grad_norms(model: AROLanguageModel) -> dict[str, float]:
    """Compute per-component L2 gradient norms (embedding, backbone layers, readout) with one host sync."""
    dev = model.token_emb.device
    emb_sq = torch.zeros((), device=dev, dtype=torch.float32)
    body_sq = torch.zeros((), device=dev, dtype=torch.float32)
    readout_sq = torch.zeros((), device=dev, dtype=torch.float32)
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        g_sq = param.grad.detach().float().pow(2).sum()
        if "token_emb" in name:
            emb_sq += g_sq
        elif "readout" in name:
            readout_sq += g_sq
        else:
            body_sq += g_sq
    vals = torch.stack((emb_sq, body_sq, readout_sq)).sqrt().cpu()
    return {
        "embedding_grad_norm": round(float(vals[0].item()), 6),
        "body_grad_norm": round(float(vals[1].item()), 6),
        "readout_grad_norm": round(float(vals[2].item()), 6),
    }


def _sync_interval_telemetry(
    st: _SegmentLoopState,
    loss_t: Tensor,
    grad_norm_t: Tensor,
) -> tuple[float, float, int, float]:
    train_loss = float(loss_t.item())
    grad_norm = float(grad_norm_t.item())
    if bool(st.nonfinite_any_t.item()) or not math.isfinite(train_loss) or not math.isfinite(grad_norm):
        st.nonfinite_events += 1
        st.telemetry_counters["nonfinite_events"] = st.nonfinite_events
        st.telemetry_counters["cumulative_clipped_steps"] = st.cumulative_clipped_steps
        raise RuntimeError(
            f"Non-finite training state at step {st.global_step}: "
            + f"loss={train_loss}, grad_norm={grad_norm}"
        )
    clipped_interval = int(st.clipped_steps_t.item())
    st.cumulative_clipped_steps += clipped_interval
    st.telemetry_counters["cumulative_clipped_steps"] = st.cumulative_clipped_steps
    st.telemetry_counters["nonfinite_events"] = st.nonfinite_events
    max_gn_interval = float(st.max_grad_norm_t.item())
    _ = st.clipped_steps_t.zero_()
    _ = st.max_grad_norm_t.zero_()
    return train_loss, grad_norm, clipped_interval, max_gn_interval


def dev_eval_shape(spec: ScalingJobSpec) -> tuple[int, int]:
    """Return `(n_batches, batch_size)` covering a fixed dev prefix with bounded eval VRAM.

    When `spec.eval_tokens` is set, freezes total evaluated sequences to `eval_tokens // seq_len`
    independently of `grad_accum_steps` so GA4 and GA8 evaluate the exact same dev prefix.
    """
    if min(spec.eval_batches, spec.grad_accum_steps, spec.microbatch_size, spec.seq_len) <= 0:
        raise ValueError(
            "Expected positive eval_batches, grad_accum_steps, microbatch_size, and seq_len"
        )
    if spec.eval_tokens is not None:
        if spec.eval_tokens <= 0 or spec.eval_tokens % spec.seq_len != 0:
            raise ValueError(
                f"eval_tokens ({spec.eval_tokens}) must be a positive multiple of seq_len ({spec.seq_len})"
            )
        total = spec.eval_tokens // spec.seq_len
    else:
        total = spec.eval_batches * spec.grad_accum_steps * spec.microbatch_size
    cap = max(1, 8192 // spec.seq_len)
    upper = min(cap, spec.microbatch_size, total)
    eval_mb = next(n for n in range(upper, 0, -1) if total % n == 0)
    return total // eval_mb, eval_mb


def _eval_dev_reference(
    rt: SegmentRuntime, spec: ScalingJobSpec
) -> tuple[float, float, BpbAccountingKind, int, int]:
    """Evaluate exact masked target-byte dev NLL and BPB in strict FP32."""
    eval_n_batches, eval_batch_size = dev_eval_shape(spec)
    ctx = rt.dist_ctx

    def _reduce_sum(t: Tensor) -> Tensor:
        return allreduce_sum_tensor_(t, ctx)

    reduce_fn: Callable[[Tensor], Tensor] | None = _reduce_sum if ctx.is_distributed else None
    with highest_precision_scope(), aro_runtime_mode("reference"):
        m = exact_masked_text_bpb(
            rt.model,
            rt.dev_data,
            rt.dev_byte_lengths,
            n_batches=eval_n_batches,
            batch_size=eval_batch_size,
            seq_len=spec.seq_len,
            excluded_ids=(rt.manifest.eod_token_id,),
            max_eval_tokens=2048,
            rank=ctx.rank,
            world_size=ctx.world_size,
            reduce_fn=reduce_fn,
        )
        return m.mean_nll, m.bpb, "exact_target_bytes", m.scored_targets, m.scored_utf8_bytes


def _maybe_log_and_checkpoint(  # noqa: PLR0913, PLR0914
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    st: _SegmentLoopState,
    run_dir: Path,
    step_metrics: tuple[Tensor, Tensor, float, int, int, float, int],
    *,
    is_milestone: bool,
    save_resume: bool = True,
) -> tuple[float, int]:
    loss_t, grad_norm_t, lr_now, eod_count, steps_since_eval, last_eval_t, end_target = step_metrics
    st.nonfinite_any_t = allreduce_any_bool_(st.nonfinite_any_t, rt.dist_ctx)
    train_loss, grad_norm, clipped_interval, max_gn_interval = _sync_interval_telemetry(
        st, loss_t, grad_norm_t
    )
    tps = float(steps_since_eval * spec.microbatch_size * spec.grad_accum_steps * spec.seq_len) / max(
        1e-6, time.perf_counter() - last_eval_t
    )
    (
        st.dev_nll,
        st.dev_bpb,
        bpb_kind,
        st.dev_scored_targets,
        st.dev_scored_utf8_bytes,
    ) = _eval_dev_reference(rt, spec)
    opt_group_lrs = {
        f"g{i}_{g.get('kind', 'default')}": float(cast("float", g["lr"]))
        for i, g in enumerate(rt.opt.param_groups)
    }
    entry = TierALogEntry(
        step=st.global_step,
        tokens_seen=st.tokens_seen,
        distinct_tokens_seen=st.distinct_tokens,
        lr=lr_now,
        train_loss=train_loss,
        grad_norm=grad_norm,
        dev_nll=st.dev_nll,
        dev_ppl=uncapped_ppl(st.dev_nll),
        dev_bpb=st.dev_bpb,
        tokens_per_sec=tps,
        eod_count=eod_count,
        grad_clipped=grad_norm > spec.grad_clip,
        clipped_steps_interval=clipped_interval,
        max_grad_norm_interval=max_gn_interval,
        dev_bpb_kind=bpb_kind,
        dev_scored_targets=st.dev_scored_targets,
        dev_scored_utf8_bytes=st.dev_scored_utf8_bytes,
        dev_nll_sum=st.dev_nll * float(st.dev_scored_targets),
        optimizer_group_lrs=opt_group_lrs,
    )
    st.history.append(entry)
    if rt.dist_ctx.is_primary:
        vram_now = peak_vram_mib(rt.dev)
        rec = {
            "run_name": spec.run_name,
            "attempt_id": st.attempt_id,
            "timestamp_s": round(time.time(), 2),
            "step": entry.step,
            "target_steps": spec.target_steps,
            "tokens_seen": entry.tokens_seen,
            "distinct_tokens_seen": entry.distinct_tokens_seen,
            "lr": entry.lr,
            "train_loss": round(entry.train_loss, 6),
            "grad_norm": round(entry.grad_norm, 6),
            "max_grad_norm_interval": round(entry.max_grad_norm_interval, 6),
            "clipped_steps_interval": entry.clipped_steps_interval,
            "cumulative_clipped_steps": st.cumulative_clipped_steps,
            "nonfinite_events": st.nonfinite_events,
            "dev_nll": round(entry.dev_nll, 6),
            "dev_bpb": round(entry.dev_bpb, 6),
            "dev_ppl": round(entry.dev_ppl, 4),
            "tokens_per_sec": round(entry.tokens_per_sec, 1),
            "peak_vram_mib": round(vram_now, 1),
            "optimizer_group_lrs": entry.optimizer_group_lrs,
        }
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
            _ = mf.write(json.dumps(rec, sort_keys=True) + "\n")
        _ = sys.stdout.write(
            f"[eval] run={spec.run_name} step={entry.step}/{spec.target_steps} "
            + f"tok={entry.tokens_seen:,} dev_bpb={entry.dev_bpb:.4f} dev_nll={entry.dev_nll:.4f} "
            + f"loss={entry.train_loss:.4f} gn={entry.grad_norm:.3f} max_gn={entry.max_grad_norm_interval:.3f} "
            + f"clip={entry.clipped_steps_interval} lr={entry.lr:.2e} tok/s={entry.tokens_per_sec:,.0f} "
            + f"vram={vram_now:.0f}MiB\n"
        )
        _ = sys.stdout.flush()
    last_eval_t = time.perf_counter()
    steps_since_eval = 0

    if is_milestone:
        ms_path = run_dir / f"step_{st.global_step:06d}.pt"
        res_ms_path = run_dir / f"resume_step_{st.global_step:06d}.pt"
        opt_sd = (
            rt.muon_sharder.consolidate_optimizer_state_dict()
            if (save_resume and rt.muon_sharder is not None)
            else None
        )
        barrier(rt.dist_ctx)
        if rt.dist_ctx.is_primary:
            # Always publish the full resumable checkpoint BEFORE the inference checkpoint so
            # preemption can never leave an inference milestone without a resumable parent.
            if save_resume:
                _save_resume_checkpoint(
                    res_ms_path,
                    _ResumeSnapshot(
                        model=rt.model,
                        opt=rt.opt,
                        spec=spec,
                        manifest=rt.manifest,
                        lineage_sha256=rt.lineage_sha256,
                        global_step=st.global_step,
                        tokens_seen=st.tokens_seen,
                        distinct_tokens_seen=st.distinct_tokens,
                        data_cursor=st.data_cursor,
                        history=st.history,
                        dev=rt.dev,
                        parent_checkpoint_sha256=st.parent_checkpoint_sha256,
                        phase_origin_checkpoint_sha256=st.phase_origin_checkpoint_sha256,
                        attempt_id=st.attempt_id,
                        cumulative_clipped_steps=st.cumulative_clipped_steps,
                        nonfinite_events=st.nonfinite_events,
                        optimizer_state_override=opt_sd,
                    ),
                )
            save_inference_checkpoint(
                ms_path,
                rt.model,
                spec,
                {
                    "step": st.global_step,
                    "phase": spec.corpus_phase,
                    "tokens_seen": st.tokens_seen,
                    "distinct_tokens_seen": st.distinct_tokens,
                    "dev_nll": st.dev_nll,
                    "dev_bpb": st.dev_bpb,
                    "dev_scored_targets": st.dev_scored_targets,
                    "dev_scored_utf8_bytes": st.dev_scored_utf8_bytes,
                    "tokenizer_hash": rt.manifest.tokenizer_sha256,
                    "corpus_manifest_hash": rt.manifest.train.sha256,
                    "lineage_sha256": rt.lineage_sha256,
                    "attempt_id": st.attempt_id,
                },
            )
        if st.global_step != end_target:
            barrier(rt.dist_ctx)
        st.saved_milestones.append(str(ms_path))
    return last_eval_t, steps_since_eval


def _write_run_telemetry_json(  # noqa: PLR0913
    run_dir: Path,
    *,
    spec: ScalingJobSpec,
    result: ScalingSegmentResult,
    cumulative_clipped_steps: int,
    nonfinite_events: int,
    module_grad_norms: dict[str, float] | None = None,
    optimizer_components: dict[str, object] | None = None,
) -> None:
    """Atomically write the §5 observability contract to `<run_dir>/telemetry.json` (`P1-K`)."""
    last_entry = result.history[-1] if result.history else None
    eff_upd = (
        round(last_entry.lr * min(last_entry.grad_norm, spec.grad_clip), 8)
        if last_entry is not None
        else None
    )
    telemetry_doc: dict[str, object] = {
        "schema_version": "aro_scaling_v2",
        "status": "completed" if result.completed else "in_progress",
        "run_name": spec.run_name,
        "attempt_id": result.attempt_id,
        "lineage_sha256": result.lineage_sha256,
        "parent_checkpoint_sha256": result.parent_checkpoint_sha256,
        "probe_manifest_sha256": result.probe_manifest_sha256,
        "ancestry": {
            "corpus_phase": spec.corpus_phase,
            "expected_parent_phase": spec.expected_parent_phase,
            "expected_parent_step": spec.expected_parent_step,
            "parent_checkpoint_sha256": result.parent_checkpoint_sha256,
            "cumulative_tokens_seen": result.tokens_seen,
            "cumulative_distinct_tokens_seen": result.distinct_tokens_seen,
        },
        "counters": {
            "start_step": result.start_step,
            "end_step": result.end_step,
            "segment_steps": result.end_step - result.start_step,
            "target_steps": result.target_steps,
            "tokens_seen": result.tokens_seen,
            "distinct_tokens_seen": result.distinct_tokens_seen,
            "data_cursor": result.data_cursor,
            "cumulative_clipped_steps": cumulative_clipped_steps,
            "cumulative_clip_fraction": round(
                float(cumulative_clipped_steps) / float(max(1, result.end_step)), 6
            ),
            "nonfinite_events": nonfinite_events,
        },
        "applicability": {
            "optimization": "applicable",
            "fp8_precision": "applicable" if (spec.fast_hopper and spec.fp8_mode != "off") else "inapplicable",
            "aro_geometry": "applicable",
            "dev_bpb_exact": "applicable" if (last_entry is not None and last_entry.dev_bpb_kind == "exact_target_bytes") else "inapplicable",
        },
        "dev_eval": {
            "dev_nll": result.final_dev_nll,
            "dev_nll_sum": last_entry.dev_nll_sum if last_entry is not None else result.final_dev_nll * float(result.dev_scored_targets),
            "dev_ppl": result.final_dev_ppl,
            "dev_bpb": result.final_dev_bpb,
            "dev_bpb_kind": last_entry.dev_bpb_kind if last_entry is not None else "split_ratio_estimate",
            "dev_scored_targets": result.dev_scored_targets,
            "dev_scored_utf8_bytes": result.dev_scored_utf8_bytes,
        },
        "optimization": {
            "optimizer_mode": spec.optimizer_mode,
            "optimizer_group_lrs": last_entry.optimizer_group_lrs if last_entry is not None else None,
            "optimizer_components": optimizer_components,
            "last_grad_norm": last_entry.grad_norm if last_entry is not None else None,
            "clipped_grad_step_proxy": eff_upd,
            "module_grad_norms": module_grad_norms,
            "last_max_grad_norm_interval": last_entry.max_grad_norm_interval if last_entry is not None else None,
            "last_clipped_steps_interval": last_entry.clipped_steps_interval if last_entry is not None else 0,
        },
        "precision_diagnostics": result.precision_diagnostics,
        "geometry_diagnostics": result.geometry_diagnostics,
    }
    _ = atomic_write_json(run_dir / "telemetry.json", telemetry_doc)


def _atomic_link_or_copy(src: Path, dst: Path) -> None:
    """Atomically publish `dst` as a hard link to `src` (falling back to copy across filesystems)."""
    if dst.exists() and dst.samefile(src):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        _ = shutil.copy2(src, tmp)
    _ = tmp.replace(dst)


def _finalize_segment_result(  # noqa: PLR0914
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    st: _SegmentLoopState,
    run_dir: Path,
    timing: tuple[int, float],
) -> ScalingSegmentResult:
    start_step, elapsed = timing
    peak_mib = allreduce_max_float(peak_vram_mib(rt.dev), rt.dev, rt.dist_ctx)
    immutable_ckpt = run_dir / f"resume_step_{st.global_step:06d}.pt"
    immutable_res = run_dir / f"segment_result_step_{st.global_step:06d}.json"
    resume_out = run_dir / "resume_latest.pt"
    toks_per_step = spec.microbatch_size * spec.grad_accum_steps * spec.seq_len
    num_params = sum(p.numel() for p in rt.model.parameters())
    emb_params = rt.model.token_emb.numel()
    emb_geom = measure_embedding_geometry(
        rt.model.token_emb, rt.init_emb.to(rt.model.token_emb.device)
    )
    probe_sha = _compute_probe_manifest_sha256(
        spec, rt.manifest, dev_byte_table_sha256=rt.dev_byte_table_sha256
    )
    readout_sq = sum(
        float(p.detach().float().pow(2).sum().item()) for p in rt.model.readout.parameters()
    )
    readout_norm = round(math.sqrt(readout_sq), 6)
    attn_beta_rms = [
        round(
            float(layer.attn.radial_kernel.beta_raw.detach().float().pow(2).mean().sqrt().item()),
            6,
        )
        for layer in rt.model.aro_layers
    ]
    result = ScalingSegmentResult(
        run_name=spec.run_name,
        model_kind=spec.model_kind,
        gpu_requested=spec.gpu,
        gpu_actual=rt.gpu_actual,
        precision=spec.precision,
        actual_dtype=str(rt.model.token_emb.dtype),
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        num_params=num_params,
        num_embedding_params=emb_params,
        num_body_params=num_params - emb_params,
        start_step=start_step,
        end_step=st.global_step,
        target_steps=spec.target_steps,
        completed=st.global_step >= spec.target_steps,
        tokens_seen=st.tokens_seen,
        distinct_tokens_seen=st.distinct_tokens,
        data_cursor=st.data_cursor,
        elapsed_seconds=elapsed,
        tokens_per_sec=float((st.global_step - start_step) * toks_per_step) / elapsed,
        peak_vram_mib=peak_mib,
        final_dev_nll=st.dev_nll,
        final_dev_ppl=uncapped_ppl(st.dev_nll),
        final_dev_bpb=st.dev_bpb,
        resume_checkpoint_path=str(resume_out),
        saved_milestones=tuple(st.saved_milestones),
        history=tuple(st.history),
        emb_geometry=emb_geom,
        attempt_id=st.attempt_id,
        lineage_sha256=rt.lineage_sha256,
        fp8_mode=spec.fp8_mode,
        dev_scored_targets=st.dev_scored_targets,
        dev_scored_utf8_bytes=st.dev_scored_utf8_bytes,
        parent_checkpoint_sha256=st.parent_checkpoint_sha256,
        telemetry_schema_version="aro_scaling_v2",
        probe_manifest_sha256=probe_sha,
        precision_diagnostics={
            "precision": spec.precision,
            "fast_hopper": spec.fast_hopper,
            "fp8_mode": spec.fp8_mode,
            "applicability": "applicable" if (spec.fast_hopper and spec.fp8_mode != "off") else "inapplicable",
            "nonfinite_events": st.nonfinite_events,
        },
        geometry_diagnostics={
            "applicability": "applicable",
            "status": "measured",
            "embedding_geometry": emb_geom,
            "readout_weight_l2": readout_norm,
            "attention_log_beta_rms_by_layer": attn_beta_rms,
        },
        world_size=rt.dist_ctx.world_size,
    )
    if rt.dist_ctx.is_primary:
        opt_components: dict[str, object] = {
            "mode": spec.optimizer_mode,
            "num_groups": len(rt.opt.param_groups),
            "param_counts": [
                sum(int(p.numel()) for p in cast("list[Tensor]", g["params"]))
                for g in rt.opt.param_groups
            ],
        }
        # 2. Write immutable + latest segment results AND atomic `telemetry.json` BEFORE publishing `resume_latest.pt`!
        result_payload = asdict(result)
        _ = atomic_write_json(immutable_res, result_payload)
        _ = atomic_write_json(run_dir / "segment_result.json", result_payload)
        _write_run_telemetry_json(
            run_dir,
            spec=spec,
            result=result,
            cumulative_clipped_steps=st.cumulative_clipped_steps,
            nonfinite_events=st.nonfinite_events,
            module_grad_norms=_measure_module_grad_norms(rt.model),
            optimizer_components=opt_components,
        )
        # 3. Atomically hard-link `resume_latest.pt` LAST (single 5.5 GiB serialization per segment!).
        _atomic_link_or_copy(immutable_ckpt, resume_out)
    return result


def _peek_and_validate_resume_step(
    ckpt_path: Path, spec: ScalingJobSpec, data_root: Path
) -> tuple[int, dict[str, object], PackedCorpusManifest]:
    raw = cast(
        "dict[str, object]",
        torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True),
    )
    corpus_dir = data_root / spec.corpus_subdir
    manifest = verify_corpus_manifest(corpus_dir, phase=spec.corpus_phase, verify_train=False)
    expected_cfg = AROLMConfig.from_dict(spec.model_cfg)
    step = _validate_resume_lineage(raw, spec, manifest, expected_cfg)
    return step, raw, manifest


def _parse_segment_result_dict(raw: dict[str, object]) -> ScalingSegmentResult:
    emb_raw = cast("dict[str, object] | None", raw.get("emb_geometry"))
    parent_raw = raw.get("parent_checkpoint_sha256")
    return ScalingSegmentResult(
        run_name=str(raw["run_name"]),
        model_kind=parse_choice("model_kind", raw["model_kind"], MODEL_KINDS),
        gpu_requested=str(raw["gpu_requested"]),
        gpu_actual=str(raw["gpu_actual"]),
        precision=parse_choice("precision", raw["precision"], ("fp64", "fp32")),
        actual_dtype=str(raw["actual_dtype"]),
        tf32_matmul_enabled=parse_bool("tf32_matmul_enabled", raw["tf32_matmul_enabled"]),
        num_params=int(str(raw["num_params"])),
        num_embedding_params=int(str(raw["num_embedding_params"])),
        num_body_params=int(str(raw["num_body_params"])),
        start_step=int(str(raw["start_step"])),
        end_step=int(str(raw["end_step"])),
        target_steps=int(str(raw["target_steps"])),
        completed=parse_bool("completed", raw["completed"]),
        tokens_seen=int(str(raw["tokens_seen"])),
        distinct_tokens_seen=int(str(raw["distinct_tokens_seen"])),
        data_cursor=int(str(raw["data_cursor"])),
        elapsed_seconds=float(str(raw["elapsed_seconds"])),
        tokens_per_sec=float(str(raw["tokens_per_sec"])),
        peak_vram_mib=float(str(raw["peak_vram_mib"])),
        final_dev_nll=float(str(raw["final_dev_nll"])),
        final_dev_ppl=float(str(raw["final_dev_ppl"])),
        final_dev_bpb=float(str(raw["final_dev_bpb"])),
        resume_checkpoint_path=str(raw["resume_checkpoint_path"]),
        saved_milestones=tuple(str(p) for p in cast("list[object]", raw["saved_milestones"])),
        history=tuple(
            _parse_tier_a_entry(cast("dict[str, object]", h))
            for h in cast("list[object]", raw["history"])
        ),
        emb_geometry=None if emb_raw is None else {k: float(str(v)) for k, v in emb_raw.items()},
        attempt_id=str(raw.get("attempt_id", "")),
        lineage_sha256=str(raw.get("lineage_sha256", "")),
        fp8_mode=str(raw.get("fp8_mode", "off")),
        dev_scored_targets=int(str(raw.get("dev_scored_targets", 0))),
        dev_scored_utf8_bytes=int(str(raw.get("dev_scored_utf8_bytes", 0))),
        parent_checkpoint_sha256=None if parent_raw is None else str(parent_raw),
        telemetry_schema_version=str(raw.get("telemetry_schema_version", "aro_scaling_v2")),
        probe_manifest_sha256=str(raw.get("probe_manifest_sha256", "")),
        precision_diagnostics=cast("dict[str, object] | None", raw.get("precision_diagnostics")),
        geometry_diagnostics=cast("dict[str, object] | None", raw.get("geometry_diagnostics")),
        world_size=int(str(raw.get("world_size", 1))),
    )


def _ensure_inference_checkpoint_from_resume(  # noqa: PLR0913
    run_dir: Path,
    resumed_step: int,
    *,
    ckpt_raw: dict[str, object],
    spec: ScalingJobSpec,
    manifest: PackedCorpusManifest,
    lineage_sha256: str,
) -> None:
    """Reconstruct a missing milestone inference checkpoint directly from CPU resume state."""
    ms_path = run_dir / f"step_{resumed_step:06d}.pt"
    if ms_path.is_file():
        return
    hist_raw = cast("list[dict[str, object]]", ckpt_raw.get("history", []))
    last_h = _parse_tier_a_entry(hist_raw[-1]) if hist_raw else None
    write_checkpoint(
        ms_path,
        {
            "model_kind": spec.model_kind,
            "model_cfg": cast("dict[str, object]", ckpt_raw["model_config"]),
            "state_dict": cast("dict[str, Tensor]", ckpt_raw["model_state"]),
            "precision": spec.precision,
            "training_seq_len": spec.seq_len,
            "summary": {
                "step": resumed_step,
                "phase": spec.corpus_phase,
                "tokens_seen": int(str(ckpt_raw["tokens_seen"])),
                "distinct_tokens_seen": int(str(ckpt_raw["distinct_tokens_seen"])),
                "dev_nll": last_h.dev_nll if last_h is not None else 0.0,
                "dev_bpb": last_h.dev_bpb if last_h is not None else 0.0,
                "dev_scored_targets": last_h.dev_scored_targets if last_h is not None else 0,
                "dev_scored_utf8_bytes": last_h.dev_scored_utf8_bytes if last_h is not None else 0,
                "tokenizer_hash": manifest.tokenizer_sha256,
                "corpus_manifest_hash": manifest.train.sha256,
                "lineage_sha256": lineage_sha256,
                "attempt_id": str(ckpt_raw.get("attempt_id", "")),
            },
        },
    )


def _load_finished_segment_result(  # noqa: PLR0913, PLR0914
    run_dir: Path,
    resumed_step: int,
    *,
    spec: ScalingJobSpec,
    ckpt_raw: dict[str, object],
    manifest: PackedCorpusManifest,
    ckpt_path: Path,
    corpus_dir: Path,
) -> ScalingSegmentResult:
    imm_res_path = run_dir / f"segment_result_step_{resumed_step:06d}.json"
    latest_res_path = run_dir / "segment_result.json"
    imm_ckpt_path = run_dir / f"resume_step_{resumed_step:06d}.pt"
    cum_clipped = int(str(ckpt_raw.get("cumulative_clipped_steps", 0)))
    cum_nonfinite = int(str(ckpt_raw.get("nonfinite_events", 0)))
    lineage_sha256 = compute_run_lineage_sha256(spec, manifest)
    known_valid: set[Path] = set()
    known_invalid: set[Path] = set()

    def _json_matches_step(path: Path, *, is_telemetry: bool = False) -> bool:
        if not path.is_file():
            return False
        try:
            doc = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
            if is_telemetry:
                counters = cast("dict[str, object]", doc.get("counters", {}))
                return doc.get("status") == "completed" and int(str(counters.get("end_step", -1))) == resumed_step
            return bool(doc.get("completed")) and int(str(doc.get("end_step", -1))) == resumed_step
        except (OSError, ValueError, TypeError, KeyError):
            return False

    def _publish(res: ScalingSegmentResult) -> ScalingSegmentResult:
        if ckpt_path.parent.resolve() != run_dir.resolve():
            fork_raw = dict(ckpt_raw)
            fork_raw["phase_origin_checkpoint_sha256"] = sha256_file(ckpt_path)
            write_checkpoint(imm_ckpt_path, fork_raw)
        elif not imm_ckpt_path.is_file() or ckpt_path.resolve() != imm_ckpt_path.resolve():
            _atomic_link_or_copy(ckpt_path, imm_ckpt_path)
        _ensure_inference_checkpoint_from_resume(
            run_dir,
            resumed_step,
            ckpt_raw=ckpt_raw,
            spec=spec,
            manifest=manifest,
            lineage_sha256=lineage_sha256,
        )
        payload = asdict(res)
        for res_path in (imm_res_path, latest_res_path):
            if res_path not in known_valid and (
                res_path in known_invalid or not _json_matches_step(res_path)
            ):
                _ = atomic_write_json(res_path, payload)
        if not _json_matches_step(run_dir / "telemetry.json", is_telemetry=True):
            _write_run_telemetry_json(
                run_dir,
                spec=spec,
                result=res,
                cumulative_clipped_steps=cum_clipped,
                nonfinite_events=cum_nonfinite,
            )
        _atomic_link_or_copy(imm_ckpt_path, run_dir / "resume_latest.pt")
        return res

    def _try_load_result(path: Path) -> ScalingSegmentResult | None:
        try:
            return _parse_segment_result_dict(
                cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None

    for cand_path in (imm_res_path, latest_res_path):
        if cand_path.is_file():
            parsed = _try_load_result(cand_path)
            if parsed is not None and parsed.end_step == resumed_step and parsed.completed:
                known_valid.add(cand_path)
                return _publish(parsed)
        known_invalid.add(cand_path)

    hist_raw = cast("list[dict[str, object]]", ckpt_raw.get("history", []))
    ckpt_history = tuple(_parse_tier_a_entry(h) for h in hist_raw)
    if not ckpt_history or ckpt_history[-1].step != resumed_step:
        raise ValueError(
            f"Resume checkpoint is already at step {resumed_step} (== target_steps) "
            + f"but {latest_res_path} is missing and checkpoint history cannot recover it"
        )
    last_h = ckpt_history[-1]
    model_state = cast("dict[str, Tensor]", ckpt_raw["model_state"])
    num_params = sum(int(t.numel()) for t in model_state.values())
    emb_t = model_state.get("token_emb")
    emb_params = int(emb_t.numel()) if emb_t is not None else 0
    bt_sha = sha256_file(corpus_dir / "token_byte_lengths.bin")
    saved_tc = cast("dict[str, object]", ckpt_raw.get("training_config", {}))
    saved_world_size = int(str(saved_tc.get("world_size", 1)))
    recovered = ScalingSegmentResult(
        run_name=spec.run_name,
        model_kind=spec.model_kind,
        gpu_requested=spec.gpu,
        gpu_actual="recovered_from_checkpoint",
        precision=spec.precision,
        actual_dtype=str(emb_t.dtype) if emb_t is not None else "torch.float32",
        tf32_matmul_enabled=False,
        num_params=num_params,
        num_embedding_params=emb_params,
        num_body_params=num_params - emb_params,
        start_step=resumed_step,
        end_step=resumed_step,
        target_steps=spec.target_steps,
        completed=True,
        tokens_seen=int(str(ckpt_raw["tokens_seen"])),
        distinct_tokens_seen=int(str(ckpt_raw["distinct_tokens_seen"])),
        data_cursor=int(str(ckpt_raw["data_cursor"])),
        elapsed_seconds=0.0,
        tokens_per_sec=last_h.tokens_per_sec,
        peak_vram_mib=0.0,
        final_dev_nll=last_h.dev_nll,
        final_dev_ppl=last_h.dev_ppl,
        final_dev_bpb=last_h.dev_bpb,
        resume_checkpoint_path=str(run_dir / "resume_latest.pt"),
        saved_milestones=(),
        history=ckpt_history,
        emb_geometry=None,
        attempt_id=str(ckpt_raw.get("attempt_id", "")),
        lineage_sha256=lineage_sha256,
        fp8_mode=spec.fp8_mode,
        dev_scored_targets=last_h.dev_scored_targets,
        dev_scored_utf8_bytes=last_h.dev_scored_utf8_bytes,
        parent_checkpoint_sha256=cast("str | None", ckpt_raw.get("parent_checkpoint_sha256")),
        probe_manifest_sha256=_compute_probe_manifest_sha256(spec, manifest, dev_byte_table_sha256=bt_sha),
        world_size=saved_world_size,
    )
    return _publish(recovered)


def replay_prefix_sums_from_blocks(blocks: Sequence[Mapping[str, object]]) -> list[int]:
    """Return cumulative replay target counts by reader update across `blocks`."""
    prefix: list[int] = [0]
    cum = 0
    for blk in blocks:
        streams = int(str(blk["streams"]))
        seq_len = int(str(blk["seq_len"]))
        scored = int(str(blk.get("scored_targets", int(str(blk["token_count"])) - 1)))
        n_u = max(0, scored // (streams * seq_len))
        if n_u == 0:
            continue
        rbu_raw = blk.get("replay_by_update")
        if isinstance(rbu_raw, dict):
            rbu = {int(str(k)): int(str(v)) for k, v in cast("dict[object, object]", rbu_raw).items()}
            for u in range(n_u):
                cum += rbu.get(u, 0)
                prefix.append(cum)
        else:
            blk_rep = int(str(blk.get("replay_targets", 0)))
            for u in range(n_u):
                if u == n_u - 1:
                    cum += blk_rep
                prefix.append(cum)
    return prefix


def _run_segment_body(  # noqa: PLR0913, PLR0914, PLR0915
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    run_dir: Path,
    device: str,
    attempt_id: str,
    parent_ckpt_sha: str | None,
    phase_origin_ckpt_sha: str | None,
    step_tracker: list[int],
    telemetry_counters: dict[str, int],
    dist_ctx: DistributedContext,
    preloaded_ckpt: dict[str, object] | None = None,
    preloaded_manifest: PackedCorpusManifest | None = None,
) -> ScalingSegmentResult:
    dev = resolve_device(device)
    with scaling_numerics_scope(spec, dev):
        rt = prepare_segment_runtime(
            spec,
            data_root=data_root,
            device=dev,
            dist_ctx=dist_ctx,
            manifest=preloaded_manifest,
        )
        prec_dt = rt.model.token_emb.dtype
        st = _SegmentLoopState(
            0,
            0,
            0,
            0,
            [],
            [],
            clipped_steps_t=torch.zeros((), device=rt.dev, dtype=torch.long),
            max_grad_norm_t=torch.zeros((), device=rt.dev, dtype=prec_dt),
            nonfinite_any_t=torch.zeros((), device=rt.dev, dtype=torch.bool),
            telemetry_counters=telemetry_counters,
            attempt_id=attempt_id,
            parent_checkpoint_sha256=parent_ckpt_sha,
            phase_origin_checkpoint_sha256=phase_origin_ckpt_sha,
        )
        if preloaded_ckpt is not None:
            (
                st.global_step,
                st.tokens_seen,
                st.distinct_tokens,
                st.data_cursor,
                st.history,
                st.cumulative_clipped_steps,
                st.nonfinite_events,
            ) = _restore_resume_state(preloaded_ckpt, rt)
            preloaded_ckpt = None
            telemetry_counters["cumulative_clipped_steps"] = st.cumulative_clipped_steps
            telemetry_counters["nonfinite_events"] = st.nonfinite_events
            if spec.reset_data_cursor:
                st.data_cursor = 0
        step_tracker[0] = st.global_step

        start_step = st.global_step
        end_target = min(spec.target_steps, start_step + spec.segment_steps)
        replay_prefix = rt.replay_prefix
        block_streams = rt.block_reader.manifest.blocks[0].streams
        reads_per_step = (spec.microbatch_size * spec.grad_accum_steps) // block_streams
        total_usable = sum(b.usable_updates for b in rt.block_reader.manifest.blocks)
        # Reconcile sharded cursor strictly on same-phase resume (`P0-J`)!
        if spec.resume_from is not None and not spec.reset_data_cursor:
            phase_start = int(spec.expected_parent_step or 0)
            expected_cursor = (start_step - phase_start) * reads_per_step
            if st.data_cursor != expected_cursor:
                raise ValueError(
                    f"Sharded resume data_cursor={st.data_cursor} != expected {expected_cursor} "
                    + f"for {start_step - phase_start} steps * reads_per_step={reads_per_step}"
                )
        full_needed = st.data_cursor + (spec.target_steps - start_step) * reads_per_step
        if full_needed > total_usable:
            raise ValueError(
                f"Sharded phase {spec.corpus_phase!r} has {total_usable} usable updates, "
                + f"but cursor {st.data_cursor} + {spec.target_steps - start_step} remaining steps "
                + f"(reads_per_step={reads_per_step}) requires {full_needed}"
            )

        toks_per_step = spec.microbatch_size * spec.grad_accum_steps * spec.seq_len
        if rt.dist_ctx.is_primary:
            run_dir.mkdir(parents=True, exist_ok=True)
        barrier(rt.dist_ctx)
        t0 = time.perf_counter()
        last_eval_t = t0
        steps_since_eval = 0
        milestones = frozenset(spec.milestone_steps)
        extra_milestones = frozenset(spec.extra_milestone_steps)

        for step in range(start_step + 1, end_target + 1):
            is_full_milestone = step in milestones or step == end_target
            is_milestone = is_full_milestone or step in extra_milestones
            is_eval_step = step == 1 or step % spec.eval_every == 0 or is_milestone
            prev_cursor = st.data_cursor
            loss_t, grad_norm_t, lr_now, st.data_cursor, eod_count = execute_step_update(
                rt,
                spec,
                step - 1,
                st.data_cursor,
                count_eods=is_eval_step,
            )
            st.global_step = step
            step_tracker[0] = step
            st.tokens_seen += toks_per_step
            u_end = min(st.data_cursor, len(replay_prefix) - 1)
            u_start = min(prev_cursor, u_end)
            replayed = replay_prefix[u_end] - replay_prefix[u_start]
            st.distinct_tokens += max(0, toks_per_step - replayed)
            st.clipped_steps_t += (grad_norm_t > spec.grad_clip).to(torch.long)
            st.max_grad_norm_t = torch.maximum(st.max_grad_norm_t, grad_norm_t.to(prec_dt))
            st.nonfinite_any_t |= (~torch.isfinite(loss_t)) | (~torch.isfinite(grad_norm_t))
            steps_since_eval += 1
            if is_eval_step:
                last_eval_t, steps_since_eval = _maybe_log_and_checkpoint(
                    rt,
                    spec,
                    st,
                    run_dir,
                    (loss_t, grad_norm_t, lr_now, eod_count, steps_since_eval, last_eval_t, end_target),
                    is_milestone=is_milestone,
                    save_resume=is_full_milestone,
                )

        return _finalize_segment_result(
            rt,
            spec,
            st,
            run_dir,
            (start_step, max(1e-6, time.perf_counter() - t0)),
        )


def _execute_scaling_segment_inner(  # noqa: PLR0913
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    output_root: Path,
    run_dir: Path,
    device: str,
    attempt_id: str,
    step_tracker: list[int],
    parent_sha_holder: list[str | None],
    telemetry_counters: dict[str, int],
    dist_ctx: DistributedContext,
) -> ScalingSegmentResult:
    if spec.segment_steps <= 0 or spec.target_steps <= 0:
        raise ValueError(
            f"segment_steps ({spec.segment_steps}) and target_steps ({spec.target_steps}) must be positive"
        )
    preloaded_ckpt: dict[str, object] | None = None
    preloaded_manifest: PackedCorpusManifest | None = None
    if spec.resume_from is not None:
        ckpt_path = output_root / spec.resume_from
        resumed_step, ckpt_raw, peek_manifest = _peek_and_validate_resume_step(
            ckpt_path, spec, data_root
        )
        step_tracker[0] = resumed_step
        if resumed_step == spec.target_steps:
            barrier(dist_ctx)
            finished: ScalingSegmentResult | None = None
            if dist_ctx.is_primary:
                finished = _load_finished_segment_result(
                    run_dir,
                    resumed_step,
                    spec=spec,
                    ckpt_raw=ckpt_raw,
                    manifest=peek_manifest,
                    ckpt_path=ckpt_path,
                    corpus_dir=data_root / spec.corpus_subdir,
                )
            barrier(dist_ctx)
            if finished is None:
                imm_res_path = run_dir / f"segment_result_step_{resumed_step:06d}.json"
                finished = _parse_segment_result_dict(
                    cast("dict[str, object]", json.loads(imm_res_path.read_text(encoding="utf-8")))
                )
            return finished
        same_run_dir = ckpt_path.parent.resolve() == run_dir.resolve()
        if dist_ctx.is_primary and not spec.reset_data_cursor and same_run_dir:
            imm_ckpt_path = run_dir / f"resume_step_{resumed_step:06d}.pt"
            if not imm_ckpt_path.is_file() or ckpt_path.resolve() != imm_ckpt_path.resolve():
                _atomic_link_or_copy(ckpt_path, imm_ckpt_path)
            _ensure_inference_checkpoint_from_resume(
                run_dir,
                resumed_step,
                ckpt_raw=ckpt_raw,
                spec=spec,
                manifest=peek_manifest,
                lineage_sha256=compute_run_lineage_sha256(spec, peek_manifest),
            )
        parent_sha = sha256_file(ckpt_path) if dist_ctx.is_primary else None
        parent_sha_holder[0] = parent_sha
        is_cross_run_origin = spec.reset_data_cursor or not same_run_dir
        saved_origin = ckpt_raw.get("phase_origin_checkpoint_sha256")
        phase_origin_sha = (
            parent_sha
            if is_cross_run_origin
            else (None if saved_origin is None else str(saved_origin))
        )
        preloaded_ckpt = ckpt_raw
        preloaded_manifest = peek_manifest
    else:
        phase_origin_sha = None

    return _run_segment_body(
        spec,
        data_root=data_root,
        run_dir=run_dir,
        device=device,
        attempt_id=attempt_id,
        parent_ckpt_sha=parent_sha_holder[0],
        phase_origin_ckpt_sha=phase_origin_sha,
        step_tracker=step_tracker,
        telemetry_counters=telemetry_counters,
        dist_ctx=dist_ctx,
        preloaded_ckpt=preloaded_ckpt,
        preloaded_manifest=preloaded_manifest,
    )


def _has_completed_telemetry(run_dir: Path) -> bool:
    tel_path = run_dir / "telemetry.json"
    if not tel_path.is_file():
        return False
    try:
        doc = cast("dict[str, object]", json.loads(tel_path.read_text(encoding="utf-8")))
        return doc.get("status") == "completed"
    except (OSError, ValueError, TypeError):
        return False


def run_scaling_segment(
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    output_root: Path,
    device: str = "auto",
    dist_ctx: DistributedContext | None = None,
) -> ScalingSegmentResult:
    """Execute one resumable WSD scaling segment with Tier A checks and failure receipts."""
    ctx = DistributedContext() if dist_ctx is None else dist_ctx
    run_dir = output_root / spec.run_name
    attempt_id = f"att_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    parent_sha_holder: list[str | None] = [None]
    step_tracker = [0]
    telemetry_counters: dict[str, int] = {"cumulative_clipped_steps": 0, "nonfinite_events": 0}
    try:
        return _execute_scaling_segment_inner(
            spec,
            data_root=data_root,
            output_root=output_root,
            run_dir=run_dir,
            device=device,
            attempt_id=attempt_id,
            step_tracker=step_tracker,
            parent_sha_holder=parent_sha_holder,
            telemetry_counters=telemetry_counters,
            dist_ctx=ctx,
        )
    except Exception as exc:
        if ctx.is_primary:
            run_dir.mkdir(parents=True, exist_ok=True)
            failure_payload: dict[str, object] = {
                "telemetry_schema_version": "aro_scaling_v2",
                "attempt_id": attempt_id,
                "run_name": spec.run_name,
                "corpus_subdir": spec.corpus_subdir,
                "corpus_phase": spec.corpus_phase,
                "fp8_mode": spec.fp8_mode,
                "world_size": ctx.world_size,
                "last_step_reached": step_tracker[0],
                "target_steps": spec.target_steps,
                "parent_checkpoint_sha256": parent_sha_holder[0],
                "cumulative_clipped_steps": telemetry_counters["cumulative_clipped_steps"],
                "nonfinite_events": telemetry_counters["nonfinite_events"],
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "timestamp_unix": time.time(),
            }
            _ = atomic_write_json(run_dir / "failures" / f"{attempt_id}.json", failure_payload)
            if not _has_completed_telemetry(run_dir):
                _ = atomic_write_json(run_dir / "failure.json", failure_payload)
                _ = atomic_write_json(
                    run_dir / "telemetry.json",
                    {
                        "schema_version": "aro_scaling_v2",
                        "status": "failed",
                        "run_name": spec.run_name,
                        "attempt_id": attempt_id,
                        "parent_checkpoint_sha256": parent_sha_holder[0],
                        "last_step_reached": step_tracker[0],
                        "target_steps": spec.target_steps,
                        "counters": {
                            "last_step_reached": step_tracker[0],
                            "target_steps": spec.target_steps,
                            "cumulative_clipped_steps": telemetry_counters["cumulative_clipped_steps"],
                            "nonfinite_events": telemetry_counters["nonfinite_events"],
                        },
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "applicability": {
                            "optimization": "failed",
                            "fp8_precision": "applicable" if (spec.fast_hopper and spec.fp8_mode != "off") else "inapplicable",
                            "aro_geometry": "failed",
                            "dev_bpb_exact": "failed",
                        },
                    },
                )
        raise
