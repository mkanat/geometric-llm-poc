"""Resumable WSD scaling-study runner, validated job specs, and geometric N-sweep controls.

Implements P0 training prerequisites (`src/aro/SCALING.md` & `tmp/aro-scaling-plan.md`):
  - Canonical Phase 1 ARO (`aro_b`, `aro_w`, `aro_c`) and matched GPT model ladders.
  - Strict payload validation (rejects unknown keys).
  - Separated RNG streams (`emb_seed`, `body_seed`, `aux_seed`) so varying `spatial_dim` (`N`)
    preserves bitwise-identical initial body weights, plus explicit body copy and exact
    isometric lifting (`N -> N' > N`).
  - Resumable Warmup-Stable-Decay (WSD) training segments with independent cooldown forks,
    deterministic sequential packed-window reading, multi-microbatch CUDA Graph gradient
    accumulation, full 16-field restart checkpoints, and lightweight inference milestones.
  - Pre-launch cost admission checks with 1.20x safety reserve.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Literal, cast

import torch

from aro.data.scaling_corpus import compute_bpb, verify_corpus_manifest
from aro.geometry import (
    measure_embedding_geometry,
    prewarm_static_geometry_cache,
    qr_orthonormal_rows,
    work_float_dtype,
)
from aro.kernels import fast_hopper_enabled, fast_hopper_mode
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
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
)
from aro.spec_parsing import MODEL_KINDS, parse_bool, parse_choice, reject_unknown_keys
from aro.telemetry import uncapped_ppl
from aro.train.train_lm import (
    CudaGraphStepRunner,
    StridedBlockReader,
    WsdSchedule,
    build_step_microbatches,
    compile_lm_forward,
    cpu_state_dict,
    eager_accum_step,
    load_block_manifest,
    load_token_tensor,
    make_lm_loss_fn,
    packed_dev_nll,
    save_model_checkpoint,
    write_checkpoint,
    wsd_lr,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from torch import Tensor

    from aro.data.scaling_corpus import CorpusPhase, PackedCorpusManifest
    from aro.nn_utils import OptimizerMode, PrecisionMode
    from aro.spec_parsing import ModelKind
    from aro.telemetry import BpbAccountingKind

type ScalingFamily = Literal["aro_b", "aro_w", "aro_wb", "aro_wf", "aro_c", "aro_v04", "gpt"]
type ScalingScale = Literal["xs", "s", "m", "l", "xl", "s_body", "m_body"]
type BatchReaderMode = Literal["contiguous", "strided"]

_ARO_SCALE_TABLE: dict[str, tuple[int, int, int, int]] = {
    # scale -> (num_channels, n_layers, n_heads, recursive_channels)
    "xs": (72, 4, 6, 16),
    "s": (144, 6, 6, 24),
    "m": (288, 8, 6, 36),
    "l": (384, 12, 6, 48),
    "xl": (512, 16, 8, 64),
}

_ARO_V04_SCALE_TABLE: dict[str, tuple[int, int, int, int]] = {
    # scale -> (num_channels, n_layers, n_heads, scalar_dim) matching XS/S/M/L total budgets
    "xs": (18, 4, 6, 174),
    "s": (24, 6, 6, 228),
    "m": (36, 8, 6, 330),
    "l": (42, 12, 6, 378),
}

_GPT_SCALE_TABLE: dict[str, tuple[int, int, int]] = {
    # scale -> (d_model, n_heads, n_layers)
    "xs": (170, 5, 4),
    "s": (228, 6, 6),
    "m": (330, 5, 8),
    "l": (378, 7, 12),
    "s_body": (108, 3, 6),
    "m_body": (216, 6, 8),
}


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
    weight_decay: float = 0.05
    emb_weight_decay: float | None = None
    optimizer_mode: OptimizerMode = "adamw"
    beta2: float = 0.999
    grad_clip: float = 1.0
    precision: PrecisionMode = "fp32"
    seed: int = 42
    emb_seed: int | None = None
    body_seed: int | None = None
    aux_seed: int | None = None
    batch_reader_mode: BatchReaderMode = "strided"
    freeze_embeddings: bool = False
    resume_from: str | None = None
    milestone_steps: tuple[int, ...] = ()
    eval_every: int = 250
    eval_batches: int = 8
    use_cuda_graph: bool = True
    use_compile: bool = False
    gpu: str = "L40S"
    corpus_phase: CorpusPhase = "auto"
    reset_data_cursor: bool = False
    fast_hopper: bool = False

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

    @property
    def resolved_aux_seed(self) -> int:
        """Resolved auxiliary/recursive initialization seed (`3000 + seed` by default)."""
        return 3000 + self.seed if self.aux_seed is None else self.aux_seed

    def to_payload(self) -> dict[str, object]:
        """Serialize this spec to a plain JSON-safe dictionary."""
        raw = asdict(self)
        raw["milestone_steps"] = list(self.milestone_steps)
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
            weight_decay=float(str(raw.get("weight_decay", 0.05))),
            emb_weight_decay=float(str(emb_wd_raw)) if emb_wd_raw is not None else None,
            optimizer_mode=parse_choice(
                "optimizer_mode",
                raw.get("optimizer_mode", "adamw"),
                ("adamw", "per_point_rms_adamw", "muon_adamw"),
            ),
            beta2=float(str(raw.get("beta2", 0.999))),
            grad_clip=float(str(raw.get("grad_clip", 1.0))),
            precision=parse_choice("precision", raw.get("precision", "fp32"), ("fp64", "fp32")),
            seed=int(str(raw.get("seed", 42))),
            emb_seed=opt_int("emb_seed"),
            body_seed=opt_int("body_seed"),
            aux_seed=opt_int("aux_seed"),
            batch_reader_mode=parse_choice(
                "batch_reader_mode", raw.get("batch_reader_mode", "strided"), ("contiguous", "strided")
            ),
            freeze_embeddings=parse_bool("freeze_embeddings", raw.get("freeze_embeddings", False)),
            resume_from=str(resume_raw) if resume_raw is not None else None,
            milestone_steps=tuple(
                int(str(x)) for x in cast("list[object]", raw.get("milestone_steps", []))
            ),
            eval_every=int(str(raw.get("eval_every", 250))),
            eval_batches=int(str(raw.get("eval_batches", 8))),
            use_cuda_graph=parse_bool("use_cuda_graph", raw.get("use_cuda_graph", True)),
            use_compile=parse_bool("use_compile", raw.get("use_compile", False)),
            gpu=str(raw.get("gpu", "L40S")),
            corpus_phase=parse_choice(
                "corpus_phase", raw.get("corpus_phase", "auto"), ("auto", "main", "extension")
            ),
            reset_data_cursor=parse_bool("reset_data_cursor", raw.get("reset_data_cursor", False)),
            fast_hopper=parse_bool("fast_hopper", raw.get("fast_hopper", False)),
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


def build_scaling_model_cfg(  # noqa: PLR0913
    family: ScalingFamily,
    scale: ScalingScale,
    *,
    spatial_dim: int = 8,
    n_layers_override: int | None = None,
    vocab_size: int = 4096,
    eod_token_id: int | None = None,
) -> tuple[ModelKind, dict[str, object]]:
    """Build canonical Phase 1 ARO (`aro_b`/`aro_w`/`aro_c`/`aro_v04`) or matched GPT config.

    `eod_token_id` (the packed corpus's) confines attention to each document, so GPT baselines
    get the same document isolation as flat ARO (the recursive `aro_c` rejects it).
    """
    if family == "gpt":
        if scale not in _GPT_SCALE_TABLE:
            raise ValueError(f"Unsupported GPT scale {scale!r}; expected {tuple(_GPT_SCALE_TABLE)}")
        d_model, n_heads, n_layers = _GPT_SCALE_TABLE[scale]
        layers_eff = n_layers if n_layers_override is None else n_layers_override
        return (
            "gpt",
            asdict(
                GPTConfig(
                    vocab_size=vocab_size,
                    max_seq_len=128,
                    d_model=d_model,
                    n_layers=layers_eff,
                    n_heads=n_heads,
                    ffn_mult=4,
                    dropout=0.0,
                    eod_token_id=eod_token_id,
                )
            ),
        )
    if family in {"aro_v04", "aro_wf"}:
        if scale not in _ARO_V04_SCALE_TABLE:
            raise ValueError(
                f"Unsupported {family} scale {scale!r}; expected {tuple(_ARO_V04_SCALE_TABLE)}"
            )
        num_ch, n_layers, n_heads, s_dim = _ARO_V04_SCALE_TABLE[scale]
        layers_eff = n_layers if n_layers_override is None else n_layers_override
        is_pure_wf = family == "aro_wf"
        return (
            "aro",
            asdict(
                AROLMConfig(
                    vocab_size=vocab_size,
                    max_seq_len=128,
                    num_channels=num_ch,
                    spatial_dim=spatial_dim,
                    n_layers=layers_eff,
                    n_heads=n_heads,
                    scalar_dim=s_dim,
                    scalar_mult=4,
                    dropout=0.0,
                    time_ruler_mode="linear" if is_pure_wf else "log",
                    use_bipolar_roles=True,
                    use_spatial_frame=True,
                    attn_kernel="algebraic" if is_pure_wf else "exp_rbf",
                    gate_mode="algebraic" if is_pure_wf else "sigmoid_tanh",
                    readout_mode="alg_gap" if is_pure_wf else "softmax",
                    midpoint_refinement=False,
                    use_witness=is_pure_wf,
                    witness_hops=2,
                    witness_heads=2,
                    witness_match_channels=max(4, min(16, num_ch // 4)),
                    witness_window=4,
                    use_recursive_mediator=False,
                    eod_token_id=eod_token_id,
                )
            ),
        )
    if scale not in _ARO_SCALE_TABLE:
        raise ValueError(f"Unsupported ARO scale {scale!r}; expected {tuple(_ARO_SCALE_TABLE)}")
    num_ch, n_layers, n_heads, rec_ch = _ARO_SCALE_TABLE[scale]
    layers_eff = n_layers if n_layers_override is None else n_layers_override
    return (
        "aro",
        asdict(
            AROLMConfig(
                vocab_size=vocab_size,
                max_seq_len=128,
                num_channels=num_ch,
                spatial_dim=spatial_dim,
                n_layers=layers_eff,
                n_heads=n_heads,
                scalar_dim=0,
                dropout=0.0,
                time_ruler_mode="linear",
                use_bipolar_roles=family == "aro_wb",
                use_spatial_frame=family == "aro_wb",
                attn_kernel="algebraic",
                gate_mode="algebraic",
                readout_mode="alg_gap",
                use_witness=family in {"aro_w", "aro_wb", "aro_c"},
                witness_hops=2,
                witness_heads=2,
                witness_match_channels=max(1, min(16, num_ch // 4)),
                witness_window=4,
                use_recursive_mediator=family == "aro_c",
                recursive_rounds=3,
                recursive_hops=1,
                recursive_channels=rec_ch,
                recursive_struct_heads=4,
                recursive_use_addr_pointers=False,
                recursive_learned_boundary=True,
                recursive_evidence_gate=True,
                recursive_use_contextual_struct=True,
                eod_token_id=eod_token_id,
            )
        ),
    )


def copy_aro_body_weights(src: AROLanguageModel, dst: AROLanguageModel) -> None:
    """Copy all body parameters from `src` into `dst` (including `init_s` for dual-stream v0.4)."""
    _ = dst.layers.load_state_dict(src.layers.state_dict())
    _ = dst.readout.load_state_dict(src.readout.state_dict())
    with torch.no_grad():
        _ = dst.log_gamma.copy_(src.log_gamma.to(device=dst.log_gamma.device, dtype=dst.log_gamma.dtype))
    if src.init_s is not None and dst.init_s is not None:
        _ = dst.init_s.load_state_dict(src.init_s.state_dict())
    if src.witness_layer is not None and dst.witness_layer is not None:
        _ = dst.witness_layer.load_state_dict(src.witness_layer.state_dict())
    if src.witness_blend_raw is not None and dst.witness_blend_raw is not None:
        with torch.no_grad():
            _ = dst.witness_blend_raw.copy_(
                src.witness_blend_raw.to(
                    device=dst.witness_blend_raw.device, dtype=dst.witness_blend_raw.dtype
                )
            )


def init_scaling_model(
    spec: ScalingJobSpec,
) -> AROLanguageModel | StandardGPTBaseline:
    """Instantiate an ARO or GPT model with separated RNG streams so `N` never shifts body init."""
    if spec.model_kind == "gpt":
        seed_all(spec.resolved_body_seed)
        model_gpt = StandardGPTBaseline(GPTConfig.from_dict(spec.model_cfg))
        emb_gen = torch.Generator(device="cpu").manual_seed(spec.resolved_emb_seed)
        with torch.no_grad():
            _ = model_gpt.token_emb.copy_(
                torch.randn(model_gpt.token_emb.shape, generator=emb_gen) * 0.02
            )
        if spec.freeze_embeddings:
            model_gpt.token_emb.requires_grad = False
        return model_gpt

    # Build a minimal-N reference for backbone & witness weights using `resolved_body_seed` so
    # varying `spatial_dim` (`N=8..512`) preserves bitwise-identical initial body weights —
    # including `WF` whenever `emergent_frame_dim` (`K`) is fixed!
    ref_cfg = dict(spec.model_cfg)
    frame_dim_raw = ref_cfg.get("emergent_frame_dim")
    has_frame_scalar = (
        bool(ref_cfg.get("use_spatial_frame")) and int(str(ref_cfg.get("scalar_dim", 0))) > 0
    )
    if frame_dim_raw is not None:
        ref_cfg["spatial_dim"] = int(str(frame_dim_raw))
    elif not has_frame_scalar:
        ref_cfg["spatial_dim"] = 1
    ref_cfg["use_recursive_mediator"] = False
    seed_all(spec.resolved_body_seed)
    body_ref = AROLanguageModel(AROLMConfig.from_dict(ref_cfg))

    seed_all(spec.resolved_aux_seed)
    model_aro = AROLanguageModel(AROLMConfig.from_dict(spec.model_cfg))
    copy_aro_body_weights(body_ref, model_aro)

    emb_gen = torch.Generator(device="cpu").manual_seed(spec.resolved_emb_seed)
    with torch.no_grad():
        _ = model_aro.token_emb.copy_(
            torch.randn(model_aro.token_emb.shape, generator=emb_gen) * 0.5
        )
        if model_aro.output_emb is not None:
            _ = model_aro.output_emb.copy_(model_aro.token_emb)
    if spec.freeze_embeddings:
        model_aro.token_emb.requires_grad = False
        if model_aro.output_emb is not None:
            model_aro.output_emb.requires_grad = False
    return model_aro


def isometrically_lift_aro(
    src: AROLanguageModel,
    target_dim: int,
    *,
    seed: int = 0,
) -> AROLanguageModel:
    """Embed a trained `AROLanguageModel` from `R^N` into `R^{target_dim}` via exact isometry."""
    src_dim = src.cfg.spatial_dim
    if target_dim < src_dim:
        raise ValueError(f"target_dim ({target_dim}) must be >= src spatial_dim ({src_dim})")
    if src.cfg.use_spatial_frame or src.cfg.use_bipolar_roles or src.cfg.use_recursive_mediator:
        raise ValueError("Isometric lifting requires role/frame/recursive-disabled bare/witness ARO")
    lifted_cfg = asdict(src.cfg)
    lifted_cfg["spatial_dim"] = target_dim
    dst = AROLanguageModel(AROLMConfig.from_dict(lifted_cfg)).to(
        device=src.token_emb.device, dtype=src.token_emb.dtype
    )
    copy_aro_body_weights(src, dst)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    wd = work_float_dtype(src.token_emb.dtype)
    raw = torch.randn((src_dim, target_dim), dtype=wd, generator=gen)
    q_isom = qr_orthonormal_rows(raw).to(
        device=src.token_emb.device, dtype=src.token_emb.dtype
    )
    with torch.no_grad():
        _ = dst.token_emb.copy_(torch.matmul(src.token_emb, q_isom))
    return dst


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
    model: AROLanguageModel | StandardGPTBaseline,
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


@dataclass(frozen=True, slots=True)
class _ResumeSnapshot:
    """Full 16-field state saved for exact resumable WSD segments and cooldown forks."""

    model: AROLanguageModel | StandardGPTBaseline
    opt: torch.optim.Optimizer
    spec: ScalingJobSpec
    manifest: PackedCorpusManifest
    global_step: int
    tokens_seen: int
    distinct_tokens_seen: int
    data_cursor: int
    history: list[TierALogEntry]
    dev: torch.device


def _save_resume_checkpoint(path: Path, snap: _ResumeSnapshot) -> None:
    cuda_rng = (
        torch.cuda.get_rng_state(snap.dev).cpu()
        if snap.dev.type == "cuda"
        else None
    )
    payload: dict[str, object] = {
        "model_state": cpu_state_dict(snap.model),
        "optimizer_state": snap.opt.state_dict(),
        "global_step": snap.global_step,
        "tokens_seen": snap.tokens_seen,
        "distinct_tokens_seen": snap.distinct_tokens_seen,
        "schedule_state": {
            "peak_lr": snap.spec.peak_lr,
            "min_lr": snap.spec.resolved_min_lr,
            "warmup_steps": snap.spec.warmup_steps,
            "cooldown_start_step": snap.spec.cooldown_start_step,
            "cooldown_steps": snap.spec.cooldown_steps,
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
        "code_revision": current_git_revision(),
        "precision": snap.spec.precision,
        "history": [asdict(h) for h in snap.history],
    }
    write_checkpoint(path, payload)


def _parse_tier_a_entry(h: dict[str, object]) -> TierALogEntry:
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
    )


def _restore_resume_state(
    ckpt_path: Path,
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
) -> tuple[int, int, int, int, list[TierALogEntry]]:
    raw = cast("dict[str, object]", torch.load(ckpt_path, map_location="cpu", weights_only=True))
    if str(raw["tokenizer_hash"]) != rt.manifest.tokenizer_sha256:
        raise ValueError("Resume checkpoint tokenizer_hash does not match corpus manifest")
    if str(raw["corpus_manifest_hash"]) != rt.manifest.train.sha256:
        raise ValueError("Resume checkpoint corpus_manifest_hash does not match corpus manifest")
    saved_reader = str(raw.get("batch_reader_mode", "contiguous"))
    if saved_reader != spec.batch_reader_mode:
        raise ValueError(
            f"Resume checkpoint batch_reader_mode={saved_reader!r} != {spec.batch_reader_mode!r}"
        )
    _ = rt.model.load_state_dict(cast("dict[str, Tensor]", raw["model_state"]))
    rt.opt.load_state_dict(cast("dict[str, object]", raw["optimizer_state"]))
    ensure_adamw_fused_flag(rt.opt, expected_fused=rt.expected_fused)
    random.setstate(cast("tuple[object, ...]", raw["python_rng_state"]))
    torch.set_rng_state(cast("Tensor", raw["torch_cpu_rng_state"]))
    cuda_rng = raw.get("torch_cuda_rng_state")
    if rt.dev.type == "cuda" and isinstance(cuda_rng, torch.Tensor):
        torch.cuda.set_rng_state(cuda_rng, device=rt.dev)
    hist_raw = cast("list[dict[str, object]]", raw.get("history", []))
    history = [_parse_tier_a_entry(h) for h in hist_raw]
    return (
        int(str(raw["global_step"])),
        int(str(raw["tokens_seen"])),
        int(str(raw["distinct_tokens_seen"])),
        int(str(raw["data_cursor"])),
        history,
    )


def build_scaling_optimizer(
    model: AROLanguageModel | StandardGPTBaseline,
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

    model: AROLanguageModel | StandardGPTBaseline
    opt: torch.optim.Optimizer
    expected_fused: bool
    trainable_params: list[torch.nn.Parameter]
    schedule: WsdSchedule
    loss_fn: Callable[[Tensor, Tensor], Tensor]
    graph_runner: CudaGraphStepRunner | None
    train_data: Tensor | None
    block_reader: StridedBlockReader | None
    dev_data: Tensor
    manifest: PackedCorpusManifest
    dev: torch.device
    gpu_actual: str
    init_emb: Tensor
    update_graph: torch.cuda.CUDAGraph | None = None
    update_grad_norm: Tensor | None = None
    eager_opt_steps_done: int = 0


@contextmanager
def scaling_numerics_scope(spec: ScalingJobSpec, dev: torch.device) -> Generator[None]:
    """Enter the thread, `fast_hopper_mode` and matmul-precision settings of `run_scaling_segment`."""
    with (
        cpu_threads_scope(dev, 16),
        fast_hopper_mode() if spec.fast_hopper else nullcontext(),
        highest_precision_scope(enabled=not (spec.fast_hopper or fast_hopper_enabled())),
    ):
        yield


def build_production_loss_fn(
    model: AROLanguageModel | StandardGPTBaseline,
    spec: ScalingJobSpec,
    dev: torch.device,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Compile `model` as `run_scaling_segment` does and return its `(xb, yb) -> loss` callable."""
    if spec.fast_hopper and isinstance(model, AROLanguageModel) and dev.type == "cuda":
        model.compile_backbone_layers()
    fwd_fn = compile_lm_forward(model, use_compile=spec.use_compile)
    return make_lm_loss_fn(model, fwd_fn, use_direct_loss=isinstance(model, AROLanguageModel))


def capture_production_graph(
    model: AROLanguageModel | StandardGPTBaseline,
    spec: ScalingJobSpec,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    opt: torch.optim.Optimizer,
    dev: torch.device,
) -> CudaGraphStepRunner | None:
    """Capture the production CUDA Graph step (`None` when graphs are off or not on CUDA)."""
    if spec.use_cuda_graph and dev.type == "cuda":
        sample_ids = torch.zeros((spec.microbatch_size, spec.seq_len), dtype=torch.long, device=dev)
        pack_ctx = (
            model.packed_qkv_for_capture()
            if spec.fast_hopper and isinstance(model, AROLanguageModel)
            else nullcontext()
        )
        with pack_ctx:
            return CudaGraphStepRunner(
                loss_fn, opt, (sample_ids, sample_ids), grad_accum_steps=spec.grad_accum_steps
            )
    return None


def prepare_segment_runtime(
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    device: str,
) -> SegmentRuntime:
    """Load the verified corpus and build the model, optimizer and production step of `spec`.

    Call inside `scaling_numerics_scope`.
    """
    dev = resolve_device(device)
    gpu_actual = reset_peak_vram(dev)

    corpus_dir = data_root / spec.corpus_subdir
    manifest = verify_corpus_manifest(corpus_dir, phase=spec.corpus_phase)
    train_data: Tensor | None = None
    block_reader: StridedBlockReader | None = None
    if manifest.sharded:
        if spec.batch_reader_mode != "strided":
            raise ValueError(
                f"Sharded corpus {spec.corpus_subdir!r} supports only batch_reader_mode='strided', "
                + f"got {spec.batch_reader_mode!r}"
            )
        block_reader = StridedBlockReader(corpus_dir, load_block_manifest(corpus_dir / manifest.train.filename))
    else:
        train_data = load_token_tensor(corpus_dir / manifest.train.filename, token_dtype=manifest.token_dtype)
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename, token_dtype=manifest.token_dtype)
    prec_dt = resolve_precision_dtype(spec.precision)
    model = init_scaling_model(spec).to(device=dev, dtype=prec_dt)
    if manifest.vocab_size is not None and model.cfg.vocab_size < manifest.vocab_size:
        raise ValueError("Model vocabulary does not cover the packed tokenizer")
    if model.cfg.eod_token_id not in {None, manifest.eod_token_id}:
        raise ValueError("Model EOD does not match the packed corpus")
    if spec.use_compile:
        prewarm_static_geometry_cache(spec.seq_len, model.token_emb.device, prec_dt)
    _ = model.train(mode=True)
    loss_fn = build_production_loss_fn(model, spec, dev)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = build_scaling_optimizer(model, spec)
    graph_runner = capture_production_graph(model, spec, loss_fn, opt, dev)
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
        ),
        loss_fn=loss_fn,
        graph_runner=graph_runner,
        train_data=train_data,
        block_reader=block_reader,
        dev_data=dev_data,
        manifest=manifest,
        dev=dev,
        gpu_actual=gpu_actual,
        init_emb=model.token_emb.detach().cpu().clone(),
    )


def step_microbatches(
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    step_idx: int,
    cursor: int,
) -> tuple[list[tuple[Tensor, Tensor]], int]:
    """Read one effective batch split into `grad_accum_steps` microbatches, plus the next cursor."""
    if rt.block_reader is None:
        assert rt.train_data is not None  # noqa: S101
        return build_step_microbatches(
            rt.train_data,
            step_idx,
            cursor,
            (spec.microbatch_size, spec.grad_accum_steps, spec.seq_len),
            reader_mode=spec.batch_reader_mode,
        )
    xb_full, yb_full = rt.block_reader.batch(cursor)
    eff_b = spec.microbatch_size * spec.grad_accum_steps
    if xb_full.shape != (eff_b, spec.seq_len):
        raise ValueError(
            f"Sharded block batch shape {tuple(xb_full.shape)} != expected {(eff_b, spec.seq_len)}"
        )
    mb = spec.microbatch_size
    microbatches = [
        (xb_full[i * mb : (i + 1) * mb], yb_full[i * mb : (i + 1) * mb])
        for i in range(spec.grad_accum_steps)
    ]
    return microbatches, cursor + 1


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
    for group in rt.opt.param_groups:
        group["lr"] = lr_now
    microbatches, next_cursor = step_microbatches(rt, spec, step_idx, cursor)
    eod_id = rt.manifest.eod_token_id
    eod_count = (
        sum(int((xb == eod_id).sum().item()) for xb, _ in microbatches) if count_eods else 0
    )
    if rt.graph_runner is not None:
        loss_t = rt.graph_runner.forward_backward_accum(microbatches)
    else:
        loss_t = eager_accum_step(rt.loss_fn, rt.opt, microbatches, rt.dev)
    can_replay_update = (
        rt.graph_runner is not None
        and spec.fast_hopper
        and rt.eager_opt_steps_done >= 2
        and lr_now == spec.peak_lr
    )
    if can_replay_update:  # pragma: no cover - CUDA Graph optimizer replay on Hopper
        if rt.update_graph is None:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                rt.update_grad_norm = clip_and_step_optimizer(
                    rt.opt, rt.trainable_params, spec.grad_clip
                )
            rt.update_graph = g
        rt.update_graph.replay()
        assert rt.update_grad_norm is not None  # noqa: S101
        grad_norm_t = rt.update_grad_norm
    else:
        grad_norm_t = clip_and_step_optimizer(rt.opt, rt.trainable_params, spec.grad_clip)
        rt.eager_opt_steps_done += 1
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
    dev_nll: float = 0.0
    dev_bpb: float = 0.0


def _sync_interval_telemetry(
    st: _SegmentLoopState,
    loss_t: Tensor,
    grad_norm_t: Tensor,
) -> tuple[float, float, int, float]:
    train_loss = float(loss_t.item())
    grad_norm = float(grad_norm_t.item())
    if bool(st.nonfinite_any_t.item()) or not math.isfinite(train_loss) or not math.isfinite(grad_norm):
        raise RuntimeError(
            f"Non-finite training state at step {st.global_step}: "
            + f"loss={train_loss}, grad_norm={grad_norm}"
        )
    clipped_interval = int(st.clipped_steps_t.item())
    max_gn_interval = float(st.max_grad_norm_t.item())
    _ = st.clipped_steps_t.zero_()
    _ = st.max_grad_norm_t.zero_()
    return train_loss, grad_norm, clipped_interval, max_gn_interval


def _maybe_log_and_checkpoint(
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    st: _SegmentLoopState,
    run_dir: Path,
    step_metrics: tuple[Tensor, Tensor, float, int, int, float, int],
) -> tuple[float, int]:
    loss_t, grad_norm_t, lr_now, eod_count, steps_since_eval, last_eval_t, end_target = step_metrics
    milestones = set(spec.milestone_steps)
    is_milestone = st.global_step in milestones or st.global_step == end_target
    if st.global_step == 1 or st.global_step % spec.eval_every == 0 or is_milestone:
        train_loss, grad_norm, clipped_interval, max_gn_interval = _sync_interval_telemetry(
            st, loss_t, grad_norm_t
        )
        st.dev_nll = packed_dev_nll(
            rt.model,
            rt.dev_data,
            n_batches=spec.eval_batches * spec.grad_accum_steps,
            batch_size=spec.microbatch_size,
            seq_len=spec.seq_len,
        )
        st.dev_bpb = compute_bpb(st.dev_nll, rt.manifest.dev.num_tokens, rt.manifest.dev.num_utf8_bytes)
        tps = float(steps_since_eval * spec.microbatch_size * spec.grad_accum_steps * spec.seq_len) / max(
            1e-6, time.perf_counter() - last_eval_t
        )
        st.history.append(
            TierALogEntry(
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
                dev_bpb_kind="split_ratio_estimate",
            )
        )
        last_eval_t = time.perf_counter()
        steps_since_eval = 0

    if is_milestone:
        ms_path = run_dir / f"step_{st.global_step:06d}.pt"
        save_inference_checkpoint(
            ms_path,
            rt.model,
            spec,
            {
                "step": st.global_step,
                "tokens_seen": st.tokens_seen,
                "distinct_tokens_seen": st.distinct_tokens,
                "dev_nll": st.dev_nll,
                "dev_bpb": st.dev_bpb,
                "tokenizer_hash": rt.manifest.tokenizer_sha256,
                "corpus_manifest_hash": rt.manifest.train.sha256,
            },
        )
        st.saved_milestones.append(str(ms_path))
        if st.global_step in milestones:
            _save_resume_checkpoint(
                run_dir / f"resume_step_{st.global_step:06d}.pt",
                _ResumeSnapshot(
                    model=rt.model,
                    opt=rt.opt,
                    spec=spec,
                    manifest=rt.manifest,
                    global_step=st.global_step,
                    tokens_seen=st.tokens_seen,
                    distinct_tokens_seen=st.distinct_tokens,
                    data_cursor=st.data_cursor,
                    history=st.history,
                    dev=rt.dev,
                ),
            )
    return last_eval_t, steps_since_eval


def _finalize_segment_result(
    rt: SegmentRuntime,
    spec: ScalingJobSpec,
    st: _SegmentLoopState,
    run_dir: Path,
    timing: tuple[int, float],
) -> ScalingSegmentResult:
    start_step, elapsed = timing
    peak_mib = peak_vram_mib(rt.dev)

    resume_out = run_dir / "resume_latest.pt"
    _save_resume_checkpoint(
        resume_out,
        _ResumeSnapshot(
            model=rt.model,
            opt=rt.opt,
            spec=spec,
            manifest=rt.manifest,
            global_step=st.global_step,
            tokens_seen=st.tokens_seen,
            distinct_tokens_seen=st.distinct_tokens,
            data_cursor=st.data_cursor,
            history=st.history,
            dev=rt.dev,
        ),
    )
    toks_per_step = spec.microbatch_size * spec.grad_accum_steps * spec.seq_len
    num_params = sum(p.numel() for p in rt.model.parameters())
    emb_params = rt.model.token_emb.numel()
    emb_geom = (
        measure_embedding_geometry(rt.model.token_emb, rt.init_emb.to(rt.model.token_emb.device))
        if isinstance(rt.model, AROLanguageModel)
        else None
    )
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
    )
    _ = (run_dir / "segment_result.json").write_text(
        json.dumps(asdict(result), indent=2), encoding="utf-8"
    )
    return result


def _peek_resume_step(ckpt_path: Path) -> int:
    raw = cast(
        "dict[str, object]",
        torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True),
    )
    return int(str(raw["global_step"]))


def _load_finished_segment_result(run_dir: Path, resumed_step: int) -> ScalingSegmentResult:
    result_path = run_dir / "segment_result.json"
    if not result_path.is_file():
        raise ValueError(
            f"Resume checkpoint is already at step {resumed_step} (>= target_steps) "
            + f"but {result_path} holds no stored segment result"
        )
    raw = cast("dict[str, object]", json.loads(result_path.read_text(encoding="utf-8")))
    if int(str(raw["end_step"])) != resumed_step:
        raise ValueError(
            f"Stored segment result ends at step {raw['end_step']}, "
            + f"but the resume checkpoint is at step {resumed_step}"
        )
    emb_raw = cast("dict[str, object] | None", raw.get("emb_geometry"))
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
    )


def run_scaling_segment(
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    output_root: Path,
    device: str = "auto",
) -> ScalingSegmentResult:
    """Execute one resumable WSD scaling segment with Tier A checks and milestone checkpoints.

    Resuming a checkpoint already at `target_steps` returns the run's stored segment result and
    rewrites nothing, so relaunching a finished run is idempotent.
    """
    if spec.resume_from is not None:
        resumed_step = _peek_resume_step(output_root / spec.resume_from)
        if resumed_step >= spec.target_steps:
            return _load_finished_segment_result(output_root / spec.run_name, resumed_step)
    with scaling_numerics_scope(spec, resolve_device(device)):
        rt = prepare_segment_runtime(spec, data_root=data_root, device=device)
        prec_dt = resolve_precision_dtype(spec.precision)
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
        )
        if spec.resume_from is not None:
            (
                st.global_step,
                st.tokens_seen,
                st.distinct_tokens,
                st.data_cursor,
                st.history,
            ) = _restore_resume_state(output_root / spec.resume_from, rt, spec)
            if spec.reset_data_cursor:
                st.data_cursor = 0

        start_step = st.global_step
        end_target = min(spec.target_steps, start_step + spec.segment_steps)
        toks_per_step = spec.microbatch_size * spec.grad_accum_steps * spec.seq_len
        run_dir = output_root / spec.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        last_eval_t = t0
        steps_since_eval = 0

        for step in range(start_step + 1, end_target + 1):
            loss_t, grad_norm_t, lr_now, st.data_cursor, eod_count = execute_step_update(
                rt,
                spec,
                step - 1,
                st.data_cursor,
                count_eods=(
                    step == 1
                    or step % spec.eval_every == 0
                    or step in spec.milestone_steps
                    or step == end_target
                ),
            )
            st.global_step = step
            st.tokens_seen += toks_per_step
            if rt.block_reader is not None:
                st.distinct_tokens += toks_per_step
            else:
                st.distinct_tokens = min(st.tokens_seen, rt.manifest.train.num_tokens)
            st.clipped_steps_t += (grad_norm_t > spec.grad_clip).to(torch.long)
            st.max_grad_norm_t = torch.maximum(st.max_grad_norm_t, grad_norm_t.to(prec_dt))
            st.nonfinite_any_t |= (~torch.isfinite(loss_t)) | (~torch.isfinite(grad_norm_t))
            steps_since_eval += 1
            last_eval_t, steps_since_eval = _maybe_log_and_checkpoint(
                rt,
                spec,
                st,
                run_dir,
                (loss_t, grad_norm_t, lr_now, eod_count, steps_since_eval, last_eval_t, end_target),
            )

        return _finalize_segment_result(
            rt, spec, st, run_dir, (start_step, max(1e-6, time.perf_counter() - t0))
        )
