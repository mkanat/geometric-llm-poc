"""Cost-guarded Modal GPU training harness with strict IEEE FP32/FP64 precision.

Designed for:
  - Ephemeral GPU training runs on Modal (`modal run` only; never deployed or detached).
  - Local CPU inference and read-only evaluation (checkpoints are saved on CPU preserving exact
    `torch.float32` or `torch.float64` tensors).
  - Zero precision shortcuts: defaults to strict IEEE-754 `float32` (`allow_tf32=False`,
    `TRITON_DEFAULT_FP_FUSION=0`, `TORCHINDUCTOR_NUMERICS=strict`, zero `bf16`), with full `fp64`
    supported via `precision="fp64"`.
  - Provisional default GPU: `DEFAULT_MODAL_GPU = "L40S"` for strict IEEE FP32, with controlled
    same-worker diagnostics and real-batch benchmarking built in.
  - Ephemeral cost guardrails: `retries=0`, `min_containers=0`, `scaledown_window=2`,
    tight per-function `timeout` (note: Modal also bills startup/teardown outside `timeout`),
    strict-precision compile cache namespace, and separated compute vs. projected cost fields.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sysconfig
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import modal
import torch

from aro.data.scaling_corpus import verify_corpus_manifest
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
    backward_loss,
    build_adamw,
    configure_highest_precision,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
    step_optimizer,
)
from aro.qualify import (
    ParityExecutionPair,
    eager_accum_fb,
    verify_training_parity,
)
from aro.train.recursive_adapt import RecursiveAdaptSpec, run_recursive_adaptation
from aro.train.scaling_runner import (
    ScalingJobSpec,
    init_scaling_model,
    run_scaling_segment,
)
from aro.train.train_lm import (
    CudaGraphStepRunner,
    LMTrainConfig,
    build_step_microbatches,
    cosine_lr,
    load_token_tensor,
    make_lm_loss_fn,
    measure_lm_sim_invariance,
    sample_lm_batch,
    train_language_model,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from aro.nn_utils import PrecisionMode
    from aro.qualify import StepParityReport

type ModelKind = Literal["aro", "gpt"]

DATA_VOLUME_NAME = "aro-data"
RUNS_VOLUME_NAME = "aro-runs"
REMOTE_DATA_MOUNT = "/data"
REMOTE_RUNS_MOUNT = "/runs"
DEFAULT_MODAL_GPU = "L40S"
DEFAULT_CPU_CORES = 4.0
DEFAULT_MEMORY_GIB = 16.0
DEFAULT_MAX_CONTAINERS = 5
MAX_TIMEOUT_SECONDS = 3600
COMPILE_CACHE_DIR = "/tmp/aro-compile"  # noqa: S108
PORTABLE_CACHE_ARTIFACTS_DIR = f"{REMOTE_RUNS_MOUNT}/.compile_artifacts_strict"

# Official Modal per-second compute rates (USD / second) for transparent cost accounting.
GPU_PRICE_PER_SECOND_USD: dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100": 0.000608,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H100!": 0.001192,
    "H200": 0.001386,
}
CPU_PRICE_PER_CORE_SECOND_USD = 0.0000131
MEMORY_PRICE_PER_GIB_SECOND_USD = 0.00000222


@dataclass(frozen=True, slots=True)
class ModalTrainJobSpec:
    """JSON-serializable specification for one full-precision Modal GPU training job."""

    run_name: str
    model_kind: ModelKind
    model_cfg: dict[str, object]
    steps: int = 1500
    batch_size: int = 32
    seq_len: int = 128
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    eval_every: int = 150
    eval_batches: int = 16
    precision: PrecisionMode = "fp32"
    seed: int = 42
    use_compile: bool = False
    use_cuda_graph: bool = True
    gpu: str = DEFAULT_MODAL_GPU

    def to_payload(self) -> dict[str, object]:
        """Serialize this job specification to a plain JSON-safe dictionary."""
        return asdict(self)

    @staticmethod
    def from_payload(raw: dict[str, object]) -> ModalTrainJobSpec:
        """Reconstruct a typed `ModalTrainJobSpec` from a plain dictionary."""
        kind_raw = str(raw["model_kind"])
        if kind_raw not in {"aro", "gpt"}:
            raise ValueError(f"Unsupported model_kind {kind_raw!r}; expected 'aro' or 'gpt'")
        prec_raw = str(raw.get("precision", "fp32"))
        if prec_raw not in {"fp64", "fp32"}:
            raise ValueError(f"Unsupported precision {prec_raw!r}; expected 'fp64' or 'fp32'")
        return ModalTrainJobSpec(
            run_name=str(raw["run_name"]),
            model_kind="aro" if kind_raw == "aro" else "gpt",
            model_cfg=dict(cast("dict[str, object]", raw["model_cfg"])),
            steps=int(str(raw.get("steps", 1500))),
            batch_size=int(str(raw.get("batch_size", 32))),
            seq_len=int(str(raw.get("seq_len", 128))),
            lr=float(str(raw.get("lr", 3e-3))),
            min_lr=float(str(raw.get("min_lr", 3e-4))),
            warmup_steps=int(str(raw.get("warmup_steps", 100))),
            weight_decay=float(str(raw.get("weight_decay", 0.05))),
            grad_clip=float(str(raw.get("grad_clip", 1.0))),
            eval_every=int(str(raw.get("eval_every", 150))),
            eval_batches=int(str(raw.get("eval_batches", 16))),
            precision="fp64" if prec_raw == "fp64" else "fp32",
            seed=int(str(raw.get("seed", 42))),
            use_compile=bool(raw.get("use_compile")),
            use_cuda_graph=bool(raw.get("use_cuda_graph", True)),
            gpu=str(raw.get("gpu", DEFAULT_MODAL_GPU)),
        )


@dataclass(frozen=True, slots=True)
class ModalRunResult:
    """Structured telemetry, accuracy, precision verification, and cost record for one run."""

    run_name: str
    gpu_requested: str
    gpu_actual: str
    precision: PrecisionMode
    actual_dtype: str
    tf32_matmul_enabled: bool
    num_params: int
    final_val_loss: float
    final_val_ppl: float
    sim_invariance_error: float | None
    tokens_seen: int
    tokens_per_sec: float
    elapsed_seconds: float
    peak_vram_mib: float
    estimated_train_loop_cost_usd: float
    checkpoint_path: str
    summary_path: str


@dataclass(frozen=True, slots=True)
class ModalBenchResult:
    """Empirical throughput and separated compute/projected USD cost for one GPU + precision."""

    gpu_requested: str
    gpu_actual: str
    precision: PrecisionMode
    actual_dtype: str
    use_compile: bool
    use_cuda_graph: bool
    data_source: Literal["synthetic", "real"]
    tf32_matmul_enabled: bool
    num_params: int
    batch_size: int
    seq_len: int
    warmup_steps: int
    timed_steps: int
    compile_warmup_seconds: float
    timed_elapsed_seconds: float
    benchmark_compute_seconds: float
    benchmark_compute_cost_usd: float
    steps_per_sec: float
    tokens_per_sec: float
    peak_vram_mib: float
    projected_1500_step_seconds: float
    projected_1500_step_cost_usd: float
    final_loss: float


def estimate_run_cost_usd(
    gpu: str,
    elapsed_seconds: float,
    *,
    cpu_cores: float = DEFAULT_CPU_CORES,
    memory_gib: float = DEFAULT_MEMORY_GIB,
) -> float:
    """Estimate Modal compute cost in USD (GPU + attached CPU/RAM) for `elapsed_seconds`."""
    if elapsed_seconds < 0.0:
        raise ValueError(f"elapsed_seconds must be non-negative, got {elapsed_seconds}")
    if gpu not in GPU_PRICE_PER_SECOND_USD:
        raise ValueError(f"Unknown Modal GPU {gpu!r}; known GPUs: {tuple(GPU_PRICE_PER_SECOND_USD)}")
    per_sec = (
        GPU_PRICE_PER_SECOND_USD[gpu]
        + cpu_cores * CPU_PRICE_PER_CORE_SECOND_USD
        + memory_gib * MEMORY_PRICE_PER_GIB_SECOND_USD
    )
    return per_sec * elapsed_seconds


def build_model_from_spec(spec: ModalTrainJobSpec) -> AROLanguageModel | StandardGPTBaseline:
    """Instantiate an `AROLanguageModel` or `StandardGPTBaseline` from `spec`."""
    cfg_dict = spec.model_cfg
    if spec.model_kind == "aro":
        return AROLanguageModel(
            AROLMConfig(
                vocab_size=int(str(cfg_dict["vocab_size"])),
                max_seq_len=int(str(cfg_dict.get("max_seq_len", 256))),
                num_channels=int(str(cfg_dict.get("num_channels", 144))),
                spatial_dim=int(str(cfg_dict.get("spatial_dim", 8))),
                n_layers=int(str(cfg_dict.get("n_layers", 6))),
                n_heads=int(str(cfg_dict.get("n_heads", 6))),
                scalar_dim=int(str(cfg_dict.get("scalar_dim", 0))),
                scalar_mult=int(str(cfg_dict.get("scalar_mult", 2))),
                dropout=float(str(cfg_dict.get("dropout", 0.0))),
                time_ruler_mode="linear" if cfg_dict.get("time_ruler_mode", "linear") == "linear" else "log",
                use_bipolar_roles=bool(cfg_dict.get("use_bipolar_roles", False)),
                use_spatial_frame=bool(cfg_dict.get("use_spatial_frame", False)),
                attn_kernel="algebraic" if cfg_dict.get("attn_kernel", "algebraic") == "algebraic" else "exp_rbf",
                attn_log2_power=int(str(cfg_dict.get("attn_log2_power", 4))),
                gate_mode="algebraic" if cfg_dict.get("gate_mode", "algebraic") == "algebraic" else "sigmoid_tanh",
                readout_mode="alg_gap" if cfg_dict.get("readout_mode", "alg_gap") == "alg_gap" else "softmax",
                readout_log2_power=int(str(cfg_dict.get("readout_log2_power", 5))),
                midpoint_refinement=bool(cfg_dict.get("midpoint_refinement", False)),
                midpoint_eta=float(str(cfg_dict.get("midpoint_eta", 0.5))),
                use_witness=bool(cfg_dict.get("use_witness", True)),
                witness_hops=int(str(cfg_dict.get("witness_hops", 2))),
                witness_heads=int(str(cfg_dict.get("witness_heads", 2))),
                witness_match_channels=int(str(cfg_dict.get("witness_match_channels", 16))),
                witness_window=int(str(cfg_dict.get("witness_window", 4))),
                use_recursive_mediator=bool(cfg_dict.get("use_recursive_mediator", True)),
                recursive_rounds=int(str(cfg_dict.get("recursive_rounds", 3))),
                recursive_hops=int(str(cfg_dict.get("recursive_hops", 1))),
                recursive_channels=int(str(cfg_dict.get("recursive_channels", 24))),
                recursive_struct_heads=int(str(cfg_dict.get("recursive_struct_heads", 4))),
                recursive_use_addr_pointers=bool(cfg_dict.get("recursive_use_addr_pointers", False)),
                recursive_learned_boundary=bool(cfg_dict.get("recursive_learned_boundary", True)),
                recursive_evidence_gate=bool(cfg_dict.get("recursive_evidence_gate", True)),
                recursive_use_contextual_struct=bool(cfg_dict.get("recursive_use_contextual_struct", True)),
                recursive_adaptive_halt=bool(cfg_dict.get("recursive_adaptive_halt", False)),
            )
        )
    return StandardGPTBaseline(
        GPTConfig(
            vocab_size=int(str(cfg_dict["vocab_size"])),
            max_seq_len=int(str(cfg_dict.get("max_seq_len", 256))),
            d_model=int(str(cfg_dict.get("d_model", 192))),
            n_layers=int(str(cfg_dict.get("n_layers", 6))),
            n_heads=int(str(cfg_dict.get("n_heads", 6))),
            ffn_mult=int(str(cfg_dict.get("ffn_mult", 4))),
            dropout=float(str(cfg_dict.get("dropout", 0.0))),
        )
    )


def default_coexist_6m_cfg(vocab_size: int = 4096) -> dict[str, object]:
    """Return the canonical ~6.05M Coexistence ARO-LM config used for benchmarking and training."""
    return asdict(
        AROLMConfig(
            vocab_size=vocab_size,
            max_seq_len=256,
            num_channels=144,
            spatial_dim=8,
            n_layers=6,
            n_heads=6,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_hops=2,
            witness_heads=2,
            witness_match_channels=16,
            witness_window=4,
            use_recursive_mediator=True,
            recursive_rounds=3,
            recursive_hops=1,
            recursive_channels=24,
            recursive_struct_heads=4,
            recursive_use_addr_pointers=False,
            recursive_learned_boundary=True,
            recursive_evidence_gate=True,
            recursive_use_contextual_struct=True,
        )
    )


def reset_gpu_peak_memory(dev: torch.device) -> str:
    """Reset CUDA peak memory stats and return the active device name."""
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        return str(torch.cuda.get_device_name(dev))
    return "cpu"


def sync_device(dev: torch.device) -> None:
    """Synchronize the active CUDA stream (no-op on CPU)."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def sync_peak_vram_mib(dev: torch.device) -> float:
    """Synchronize CUDA stream and return peak allocated/reserved VRAM in MiB (0.0 on CPU)."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_bytes = max(
            torch.cuda.max_memory_allocated(dev),
            torch.cuda.max_memory_reserved(dev),
        )
        return float(peak_bytes) / (1024.0 * 1024.0)
    return 0.0


def _maybe_compile_forward(
    model: AROLanguageModel | StandardGPTBaseline,
    *,
    use_compile: bool,
) -> Callable[[Tensor], Tensor]:
    if not use_compile:
        return model.forward
    if isinstance(model, AROLanguageModel):
        model.compile_backbone_layers()
        return model.forward
    return cast("Callable[[Tensor], Tensor]", torch.compile(model))


def execute_training_job(
    spec: ModalTrainJobSpec,
    *,
    data_dir: Path,
    output_dir: Path,
    device: str = "auto",
) -> ModalRunResult:
    """Execute one full-precision training job locally or inside a Modal GPU container."""
    configure_highest_precision()
    dev = resolve_device(device)
    gpu_actual = reset_gpu_peak_memory(dev)
    seed_all(spec.seed)
    model = build_model_from_spec(spec)
    dtype = resolve_precision_dtype(spec.precision)
    model = model.to(device=dev, dtype=dtype)
    fwd_fn = _maybe_compile_forward(model, use_compile=spec.use_compile)

    ckpt_path = output_dir / f"{spec.run_name}.pt"
    hist_path = output_dir / f"{spec.run_name}_summary.json"
    tcfg = LMTrainConfig(
        train_bin=data_dir / "train.bin",
        val_bin=data_dir / "val.bin",
        tokenizer_path=data_dir / "tokenizer.json",
        checkpoint_path=ckpt_path,
        history_path=hist_path,
        seq_len=spec.seq_len,
        batch_size=spec.batch_size,
        steps=spec.steps,
        eval_every=spec.eval_every,
        eval_batches=spec.eval_batches,
        lr=spec.lr,
        min_lr=spec.min_lr,
        warmup_steps=spec.warmup_steps,
        weight_decay=spec.weight_decay,
        grad_clip=spec.grad_clip,
        precision=spec.precision,
        device=str(dev),
        seed=spec.seed,
        use_cuda_graph=spec.use_cuda_graph,
    )
    summary = train_language_model(model, spec.model_kind, tcfg, forward_fn=fwd_fn)
    peak_mib = sync_peak_vram_mib(dev)
    first_param = next(model.parameters())
    est_cost = estimate_run_cost_usd(spec.gpu, summary.elapsed_seconds)
    return ModalRunResult(
        run_name=spec.run_name,
        gpu_requested=spec.gpu,
        gpu_actual=gpu_actual,
        precision=spec.precision,
        actual_dtype=str(first_param.dtype),
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        num_params=summary.num_params,
        final_val_loss=summary.final_val_loss,
        final_val_ppl=summary.final_val_ppl,
        sim_invariance_error=summary.sim_invariance_error,
        tokens_seen=summary.tokens_seen,
        tokens_per_sec=float(summary.tokens_seen) / max(1e-6, summary.elapsed_seconds),
        elapsed_seconds=summary.elapsed_seconds,
        peak_vram_mib=peak_mib,
        estimated_train_loop_cost_usd=est_cost,
        checkpoint_path=str(ckpt_path),
        summary_path=str(hist_path),
    )


def _run_bench_steps(
    step_fn: Callable[[int], Tensor],
    n_steps: int,
    start_step: int,
    dev: torch.device,
) -> tuple[float, float, float]:
    sync_device(dev)
    t0 = time.perf_counter()
    last_loss: Tensor | None = None
    for idx in range(n_steps):
        last_loss = step_fn(start_step + idx)
    peak_mib = sync_peak_vram_mib(dev)
    elapsed = max(1e-6, time.perf_counter() - t0)
    loss_val = float(last_loss.item()) if last_loss is not None else 0.0
    return elapsed, peak_mib, loss_val


def _make_batch_provider(
    spec: ModalTrainJobSpec,
    vocab_size: int,
    dev: torch.device,
    train_data: Tensor | None,
) -> Callable[[], tuple[Tensor, Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(spec.seed)
    if train_data is None:
        fixed_xb = torch.randint(0, vocab_size, (spec.batch_size, spec.seq_len), generator=gen).to(dev)
        fixed_yb = torch.randint(0, vocab_size, (spec.batch_size, spec.seq_len), generator=gen).to(dev)
        return lambda: (fixed_xb, fixed_yb)

    def _real_batch() -> tuple[Tensor, Tensor]:
        return sample_lm_batch(train_data, spec.batch_size, spec.seq_len, gen)

    return _real_batch


def _make_bench_step_fn(
    model: AROLanguageModel | StandardGPTBaseline,
    spec: ModalTrainJobSpec,
    dev: torch.device,
    *,
    train_data: Tensor | None,
) -> Callable[[int], Tensor]:
    fwd_fn = _maybe_compile_forward(model, use_compile=spec.use_compile)
    loss_fn = make_lm_loss_fn(model, fwd_fn, use_direct_loss=isinstance(model, AROLanguageModel))
    opt = build_adamw(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    next_batch = _make_batch_provider(spec, model.cfg.vocab_size, dev, train_data)
    use_lr_schedule = train_data is not None
    lr_cfg = LMTrainConfig(
        train_bin=Path("unused"),
        val_bin=Path("unused"),
        tokenizer_path=Path("unused"),
        checkpoint_path=Path("unused"),
        steps=spec.steps,
        lr=spec.lr,
        min_lr=spec.min_lr,
        warmup_steps=spec.warmup_steps,
    )
    graph_runner: CudaGraphStepRunner | None = None
    if spec.use_cuda_graph and dev.type == "cuda":
        sample_ids = torch.zeros((spec.batch_size, spec.seq_len), dtype=torch.long, device=dev)
        graph_runner = CudaGraphStepRunner(loss_fn, opt, (sample_ids, sample_ids))

    def _one_step(step_idx: int) -> Tensor:
        if use_lr_schedule:
            lr_now = cosine_lr(step_idx, lr_cfg)
            for group in opt.param_groups:
                group["lr"] = lr_now
        xb, yb = next_batch()
        if graph_runner is not None:
            loss = graph_runner.forward_backward(xb, yb)
        else:
            opt.zero_grad()
            loss = loss_fn(xb.to(dev), yb.to(dev))
            backward_loss(loss)
            loss = loss.detach()
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
        step_optimizer(opt)
        return loss

    return _one_step


def benchmark_step_throughput(
    spec: ModalTrainJobSpec,
    *,
    warmup_steps: int = 3,
    timed_steps: int = 10,
    device: str = "auto",
    data_dir: Path | None = None,
) -> ModalBenchResult:
    """Measure exact forward+backward+AdamW throughput and separated compute/projected USD cost."""
    if timed_steps <= 0:
        raise ValueError(f"timed_steps must be positive, got {timed_steps}")
    configure_highest_precision()
    dev = resolve_device(device)
    gpu_actual = reset_gpu_peak_memory(dev)
    seed_all(spec.seed)

    train_data = load_token_tensor(data_dir / "train.bin") if data_dir is not None else None
    model = build_model_from_spec(spec).to(device=dev, dtype=resolve_precision_dtype(spec.precision))
    _ = model.train(mode=True)
    sync_device(dev)
    t_setup = time.perf_counter()
    step_fn = _make_bench_step_fn(model, spec, dev, train_data=train_data)
    sync_device(dev)
    warmup_s = (time.perf_counter() - t_setup) + _run_bench_steps(step_fn, warmup_steps, 0, dev)[0]
    elapsed, peak_mib, last_loss = _run_bench_steps(step_fn, timed_steps, warmup_steps, dev)
    sps = float(timed_steps) / elapsed
    proj_s = warmup_s + float(max(0, spec.steps - warmup_steps)) / sps
    return ModalBenchResult(
        gpu_requested=spec.gpu,
        gpu_actual=gpu_actual,
        precision=spec.precision,
        actual_dtype=str(next(model.parameters()).dtype),
        use_compile=spec.use_compile,
        use_cuda_graph=spec.use_cuda_graph and dev.type == "cuda",
        data_source="real" if train_data is not None else "synthetic",
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        num_params=sum(p.numel() for p in model.parameters()),
        batch_size=spec.batch_size,
        seq_len=spec.seq_len,
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        compile_warmup_seconds=warmup_s,
        timed_elapsed_seconds=elapsed,
        benchmark_compute_seconds=warmup_s + elapsed,
        benchmark_compute_cost_usd=estimate_run_cost_usd(spec.gpu, warmup_s + elapsed),
        steps_per_sec=sps,
        tokens_per_sec=sps * float(spec.batch_size * spec.seq_len),
        peak_vram_mib=peak_mib,
        projected_1500_step_seconds=proj_s,
        projected_1500_step_cost_usd=estimate_run_cost_usd(spec.gpu, proj_s),
        final_loss=last_loss,
    )


def _sha256_prefix(path: Path, n_chars: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def configure_triton_libdevice(
    candidate_paths: Sequence[Path] | None = None,
) -> tuple[str, str]:
    """Pin `TRITON_LIBDEVICE_PATH` to a verified `libdevice.10.bc` and return `(path, sha16)`."""
    env_p = os.environ.get("TRITON_LIBDEVICE_PATH", "")
    if env_p and Path(env_p).is_file():
        return env_p, _sha256_prefix(Path(env_p))
    if candidate_paths is None:
        purelib = Path(sysconfig.get_paths().get("purelib", "/usr/local/lib"))
        search = (
            Path("/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"),
            purelib / "nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc",
            purelib / "triton/backends/nvidia/lib/libdevice.10.bc",
        )
    else:
        search = tuple(candidate_paths)
    for cand in search:
        if cand.is_file():
            os.environ["TRITON_LIBDEVICE_PATH"] = str(cand)
            return str(cand), _sha256_prefix(cand)
    return "", "none"


def portable_compile_cache_key(
    workload_tag: str,
    dev: torch.device,
    *,
    libdevice_sha: str = "none",
) -> str:
    """Compute a deterministic cache key across PyTorch/CUDA/GPU/strict-numerics/libdevice/workload."""
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    payload = "|".join(
        [
            f"torch={torch.__version__}",
            f"cuda={torch.version.cuda}",
            f"gpu={gpu_name}",
            f"fp_fusion={os.environ.get('TRITON_DEFAULT_FP_FUSION', 'unset')}",
            f"num={os.environ.get('TORCHINDUCTOR_NUMERICS', 'unset')}",
            f"libdev={libdevice_sha}",
            f"workload={workload_tag}",
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    safe_tag = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in workload_tag)[:40]
    return f"{safe_tag}_{digest}"


def save_portable_compile_cache(artifact_dir: Path, cache_key: str) -> dict[str, object]:
    """Export container-local Inductor/Triton cache artifacts atomically to `artifact_dir`."""
    t0 = time.perf_counter()
    saved = torch.compiler.save_cache_artifacts()
    if saved is None:
        return {"saved": False, "key": cache_key, "bytes": 0, "elapsed_ms": 0.0}
    blob, info = saved
    artifact_dir.mkdir(parents=True, exist_ok=True)
    target = artifact_dir / f"{cache_key}.bin"
    tmp_path = artifact_dir / f".{cache_key}.{os.getpid()}.tmp"
    _ = tmp_path.write_bytes(blob)
    _ = tmp_path.replace(target)
    return {
        "saved": True,
        "key": cache_key,
        "path": str(target),
        "bytes": len(blob),
        "inductor_artifacts": len(info.inductor_artifacts),
        "autotune_artifacts": len(info.autotune_artifacts),
        "aot_autograd_artifacts": len(info.aot_autograd_artifacts),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def load_portable_compile_cache(artifact_dir: Path, cache_key: str) -> dict[str, object]:
    """Restore an immutable portable compiler cache artifact into container-local cache once."""
    target = artifact_dir / f"{cache_key}.bin"
    if not target.is_file():
        return {"loaded": False, "key": cache_key, "bytes": 0, "elapsed_ms": 0.0}
    t0 = time.perf_counter()
    blob = target.read_bytes()
    info = torch.compiler.load_cache_artifacts(blob)
    return {
        "loaded": info is not None,
        "key": cache_key,
        "bytes": len(blob),
        "inductor_artifacts": 0 if info is None else len(info.inductor_artifacts),
        "aot_autograd_artifacts": 0 if info is None else len(info.aot_autograd_artifacts),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_modal_image() -> modal.Image:
    """Build the Python 3.15 CUDA image with container-local strict IEEE Inductor/Triton caches."""
    return (
        modal.Image.debian_slim(python_version="3.15")
        .uv_pip_install("torch==2.15.0", "numpy", "tokenizers", "tqdm")
        .env(
            {
                "TRITON_DEFAULT_FP_FUSION": "0",
                "TORCHINDUCTOR_NUMERICS": "strict",
                "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE_DIR}/inductor",
                "TRITON_CACHE_DIR": f"{COMPILE_CACHE_DIR}/triton",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
            }
        )
        .add_local_python_source("aro")
    )


app = modal.App("aro-train")
_image = build_modal_image()
_data_vol = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(RUNS_VOLUME_NAME, create_if_missing=True, version=2)


@app.function(
    image=_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=900,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=1,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_training_job(
    spec_payload: dict[str, object],
    *,
    data_dir: str = REMOTE_DATA_MOUNT,
    output_dir: str = REMOTE_RUNS_MOUNT,
    device: str = "auto",
    commit_volume: bool = True,
) -> dict[str, object]:
    """Execute one cost-guarded full-precision training run and commit artifacts to `aro-runs`."""
    spec = ModalTrainJobSpec.from_payload(spec_payload)
    result = execute_training_job(spec, data_dir=Path(data_dir), output_dir=Path(output_dir), device=device)
    if commit_volume:
        _runs_vol.commit()
    return asdict(result)


@app.function(
    image=_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=180,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=1,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_benchmark_job(
    spec_payload: dict[str, object],
    *,
    warmup_steps: int = 3,
    timed_steps: int = 10,
    device: str = "auto",
    data_dir: str | None = None,
) -> dict[str, object]:
    """Run a tight-timeout throughput and cost benchmark for one GPU + precision configuration."""
    spec = ModalTrainJobSpec.from_payload(spec_payload)
    resolved_data = Path(data_dir) if data_dir is not None else None
    result = benchmark_step_throughput(
        spec,
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        device=device,
        data_dir=resolved_data,
    )
    if spec.use_compile:
        _runs_vol.commit()
    return asdict(result)


@dataclass(frozen=True, slots=True)
class ShapeBenchResult:
    """Stage 0 real-batch shape throughput, VRAM, cost/1M-tok, and numerical parity record."""

    run_name: str
    model_kind: ModelKind
    gpu_requested: str
    gpu_actual: str
    precision: PrecisionMode
    actual_dtype: str
    tf32_matmul_enabled: bool
    use_cuda_graph: bool
    num_params: int
    num_embedding_params: int
    num_body_params: int
    microbatch_size: int
    grad_accum_steps: int
    seq_len: int
    tokens_per_sec: float
    ms_per_step: float
    peak_vram_mib: float
    vram_under_40gib: bool
    cost_per_million_tokens_usd: float
    sim_invariance_error: float | None
    graph_vs_eager_loss_diff: float
    graph_vs_eager_max_grad_diff: float
    graph_vs_eager_max_param_diff: float = 0.0
    graph_vs_eager_max_moment_diff: float = 0.0
    graph_vs_eager_grad_none_mismatches: tuple[str, ...] = ()
    graph_parity_passed: bool = True


def _check_graph_parity(
    spec: ScalingJobSpec,
    step_batches: list[list[tuple[Tensor, Tensor]]],
    dev: torch.device,
) -> StepParityReport:
    dtype = resolve_precision_dtype(spec.precision)
    ref_mod = init_scaling_model(spec).to(device=dev, dtype=dtype)
    _ = ref_mod.train(mode=True)
    ref_loss_fn = make_lm_loss_fn(
        ref_mod, ref_mod.forward, use_direct_loss=isinstance(ref_mod, AROLanguageModel)
    )
    ref_opt = build_adamw(
        [p for p in ref_mod.parameters() if p.requires_grad],
        lr=spec.peak_lr,
        betas=(0.9, spec.beta2),
        weight_decay=spec.weight_decay,
        use_fused=False,
    )

    cand_mod = init_scaling_model(spec).to(device=dev, dtype=dtype)
    _ = cand_mod.train(mode=True)
    cand_fwd = _maybe_compile_forward(cand_mod, use_compile=spec.use_compile)
    cand_loss_fn = make_lm_loss_fn(
        cand_mod, cand_fwd, use_direct_loss=isinstance(cand_mod, AROLanguageModel)
    )
    cand_opt = build_adamw(
        [p for p in cand_mod.parameters() if p.requires_grad],
        lr=spec.peak_lr,
        betas=(0.9, spec.beta2),
        weight_decay=spec.weight_decay,
        use_fused=True,
    )
    sample_ids = torch.zeros((spec.microbatch_size, spec.seq_len), dtype=torch.long, device=dev)
    runner = CudaGraphStepRunner(
        cand_loss_fn, cand_opt, (sample_ids, sample_ids), grad_accum_steps=spec.grad_accum_steps
    )
    pair = ParityExecutionPair(
        ref_model=ref_mod,
        cand_model=cand_mod,
        ref_opt=ref_opt,
        cand_opt=cand_opt,
        ref_step_fb=lambda mbs: eager_accum_fb(ref_loss_fn, ref_opt, mbs, dev),
        cand_step_fb=runner.forward_backward_accum,
        grad_clip=spec.grad_clip,
    )
    report = verify_training_parity(pair, step_batches)
    sync_device(dev)
    return report


def _make_shape_step_fn(
    model: AROLanguageModel | StandardGPTBaseline,
    spec: ScalingJobSpec,
    train_data: Tensor,
    dev: torch.device,
) -> tuple[Callable[[int], Tensor], bool]:
    dtype = resolve_precision_dtype(spec.precision)
    fwd_fn = _maybe_compile_forward(model, use_compile=spec.use_compile)
    loss_fn = make_lm_loss_fn(model, fwd_fn, use_direct_loss=isinstance(model, AROLanguageModel))
    opt = build_adamw(
        model.parameters(), lr=spec.peak_lr, betas=(0.9, spec.beta2), weight_decay=spec.weight_decay
    )
    runner = (
        CudaGraphStepRunner(
            loss_fn,
            opt,
            (
                torch.zeros((spec.microbatch_size, spec.seq_len), dtype=torch.long, device=dev),
                torch.zeros((spec.microbatch_size, spec.seq_len), dtype=torch.long, device=dev),
            ),
            grad_accum_steps=spec.grad_accum_steps,
        )
        if (spec.use_cuda_graph and dev.type == "cuda")
        else None
    )
    cursor = 0

    def _step(step_idx: int) -> Tensor:
        nonlocal cursor
        mbs, cursor = build_step_microbatches(
            train_data,
            step_idx,
            cursor,
            (spec.microbatch_size, spec.grad_accum_steps, spec.seq_len),
            reader_mode=spec.batch_reader_mode,
        )
        if runner is not None:
            loss_t = runner.forward_backward_accum(mbs)
        else:
            opt.zero_grad()
            scale = 1.0 / float(spec.grad_accum_steps)
            loss_t = torch.zeros((), device=dev, dtype=dtype)
            for xb, yb in mbs:
                scaled = loss_fn(xb.to(dev), yb.to(dev)) * scale
                backward_loss(scaled)
                loss_t += scaled.detach()
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
        step_optimizer(opt)
        return loss_t

    return _step, runner is not None


def _collect_probe_batches(
    train_data: Tensor, spec: ScalingJobSpec
) -> list[list[tuple[Tensor, Tensor]]]:
    b0, cur = build_step_microbatches(
        train_data,
        0,
        0,
        (spec.microbatch_size, spec.grad_accum_steps, spec.seq_len),
        reader_mode=spec.batch_reader_mode,
    )
    b1, _ = build_step_microbatches(
        train_data,
        1,
        cur,
        (spec.microbatch_size, spec.grad_accum_steps, spec.seq_len),
        reader_mode=spec.batch_reader_mode,
    )
    return [b0, b1]


def _measure_shape_throughput(
    model: AROLanguageModel | StandardGPTBaseline,
    spec: ScalingJobSpec,
    train_data: Tensor,
    dev: torch.device,
    steps: tuple[int, int],
) -> tuple[float, float, bool]:
    warmup_steps, timed_steps = steps
    _ = model.train(mode=True)
    step_fn, used_graph = _make_shape_step_fn(model, spec, train_data, dev)
    _ = _run_bench_steps(step_fn, warmup_steps, 0, dev)
    _ = reset_gpu_peak_memory(dev)
    elapsed, peak_mib, _ = _run_bench_steps(step_fn, timed_steps, warmup_steps, dev)
    return elapsed, peak_mib, used_graph


def benchmark_scaling_shape(
    spec: ScalingJobSpec,
    *,
    data_root: Path,
    warmup_steps: int = 10,
    timed_steps: int = 50,
    device: str = "auto",
) -> ShapeBenchResult:
    """Measure Stage 0 shape throughput, VRAM, cost/1M tokens, Sim(N), and graph parity."""
    configure_highest_precision()
    dev = resolve_device(device)
    gpu_actual = reset_gpu_peak_memory(dev)
    corpus_dir = data_root / spec.corpus_subdir
    train_data = load_token_tensor(corpus_dir / verify_corpus_manifest(corpus_dir).train.filename)
    probe_steps = _collect_probe_batches(train_data, spec)
    parity = (
        _check_graph_parity(spec, probe_steps, dev)
        if (spec.use_cuda_graph and dev.type == "cuda")
        else None
    )
    model = init_scaling_model(spec).to(device=dev, dtype=resolve_precision_dtype(spec.precision))
    sim_err = (
        measure_lm_sim_invariance(model, probe_steps[0][0][0][:2, : min(16, spec.seq_len)])
        if isinstance(model, AROLanguageModel)
        else None
    )
    elapsed, peak_mib, used_graph = _measure_shape_throughput(
        model, spec, train_data, dev, (warmup_steps, timed_steps)
    )
    tps = (
        float(timed_steps * spec.microbatch_size * spec.grad_accum_steps * spec.seq_len) / elapsed
    )
    num_params = sum(p.numel() for p in model.parameters())
    emb_params = model.token_emb.numel()
    return ShapeBenchResult(
        run_name=spec.run_name,
        model_kind=spec.model_kind,
        gpu_requested=spec.gpu,
        gpu_actual=gpu_actual,
        precision=spec.precision,
        actual_dtype=str(model.token_emb.dtype),
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        use_cuda_graph=used_graph,
        num_params=num_params,
        num_embedding_params=emb_params,
        num_body_params=num_params - emb_params,
        microbatch_size=spec.microbatch_size,
        grad_accum_steps=spec.grad_accum_steps,
        seq_len=spec.seq_len,
        tokens_per_sec=tps,
        ms_per_step=1000.0 * elapsed / float(timed_steps),
        peak_vram_mib=peak_mib,
        vram_under_40gib=peak_mib <= 40.0 * 1024.0,
        cost_per_million_tokens_usd=estimate_run_cost_usd(spec.gpu, 1_000_000.0 / tps),
        sim_invariance_error=sim_err,
        graph_vs_eager_loss_diff=0.0 if parity is None else parity.loss_diff,
        graph_vs_eager_max_grad_diff=0.0 if parity is None else parity.max_grad_diff,
        graph_vs_eager_max_param_diff=0.0 if parity is None else parity.max_param_diff,
        graph_vs_eager_max_moment_diff=0.0 if parity is None else parity.max_moment_diff,
        graph_vs_eager_grad_none_mismatches=() if parity is None else parity.grad_none_mismatches,
        graph_parity_passed=True if parity is None else parity.passed,
    )


@app.function(
    image=_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=2100,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=DEFAULT_MAX_CONTAINERS,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_scaling_segment(
    spec_payload: dict[str, object],
    *,
    data_root: str = REMOTE_DATA_MOUNT,
    output_root: str = REMOTE_RUNS_MOUNT,
    device: str = "auto",
    commit_volume: bool = True,
) -> dict[str, object]:
    """Execute one resumable WSD scaling segment on Modal and commit checkpoints to `aro-runs`."""
    spec = ScalingJobSpec.from_payload(spec_payload)
    if (
        commit_volume
        and spec.resume_from is not None
        and not (Path(output_root) / spec.resume_from).exists()
    ):
        _ = gc.collect()
        _runs_vol.reload()
    result = run_scaling_segment(
        spec, data_root=Path(data_root), output_root=Path(output_root), device=device
    )
    if commit_volume:
        _runs_vol.commit()
    return asdict(result)


@app.function(
    image=_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=1800,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=DEFAULT_MAX_CONTAINERS,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_recursive_adapt(
    spec_payload: dict[str, object],
    *,
    data_root: str = REMOTE_DATA_MOUNT,
    runs_root: str = REMOTE_RUNS_MOUNT,
    device: str = "auto",
    commit_volume: bool = True,
) -> dict[str, object]:
    """Execute one Stage 3 recursive adaptation job on Modal and commit checkpoints to `aro-runs`."""
    spec = RecursiveAdaptSpec.from_payload(spec_payload)
    parent_p = Path(spec.parent_checkpoint)
    resolved_parent = parent_p if parent_p.is_absolute() else Path(runs_root) / parent_p
    if commit_volume and not resolved_parent.exists():
        _ = gc.collect()
        _runs_vol.reload()
    result = run_recursive_adaptation(
        spec, data_root=Path(data_root), runs_root=Path(runs_root), device=device
    )
    if commit_volume:
        _runs_vol.commit()
    return asdict(result)


@app.function(
    image=_image,
    gpu=DEFAULT_MODAL_GPU,
    cpu=DEFAULT_CPU_CORES,
    memory=int(DEFAULT_MEMORY_GIB * 1024),
    timeout=300,
    retries=0,
    scaledown_window=2,
    min_containers=0,
    max_containers=DEFAULT_MAX_CONTAINERS,
    volumes={
        REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_shape_benchmark(
    spec_payload: dict[str, object],
    *,
    warmup_steps: int = 10,
    timed_steps: int = 50,
    data_root: str = REMOTE_DATA_MOUNT,
    device: str = "auto",
) -> dict[str, object]:
    """Run one Stage 0 real-batch shape benchmark + parity check on Modal."""
    spec = ScalingJobSpec.from_payload(spec_payload)
    result = benchmark_scaling_shape(
        spec,
        data_root=Path(data_root),
        warmup_steps=warmup_steps,
        timed_steps=timed_steps,
        device=device,
    )
    if spec.use_compile:
        _runs_vol.commit()
    return asdict(result)


def format_benchmark_table(results: list[dict[str, object]]) -> str:
    """Format a compact plain-text cost-and-throughput table across benchmarked Modal GPUs."""
    header = (
        f"{'GPU (actual)':24s} | {'Prec':4s} | {'Grph':4s} | {'Comp':4s} | {'tok/s':>9s} | "
        + f"{'VRAM MiB':>8s} | {'1500-step s':>11s} | {'Proj. Cost':>10s}"
    )
    lines = [header, "-" * len(header)]
    for row in results:
        gpu_lbl = f"{row['gpu_requested']} ({row['gpu_actual']})"[:24]
        grph = "yes" if bool(row.get("use_cuda_graph")) else "no"
        comp = "yes" if bool(row["use_compile"]) else "no"
        tps = float(str(row["tokens_per_sec"]))
        vram = float(str(row["peak_vram_mib"]))
        proj_s = float(str(row["projected_1500_step_seconds"]))
        cost = float(str(row["projected_1500_step_cost_usd"]))
        lines.append(
            f"{gpu_lbl:24s} | {row['precision']!s:4s} | {grph:4s} | {comp:4s} | {tps:9,.0f} | "
            + f"{vram:8.1f} | {proj_s:11.1f} | ${cost:9.4f}"
        )
    return "\n".join(lines)


def _run_benchmark_cli(  # pragma: no cover
    mode: str,
    gpus: str,
    prec: PrecisionMode,
    extra: dict[str, object],
    *,
    use_compile: bool,
) -> None:
    clamped_timeout = max(60, min(240, int(str(extra.get("timeout", 240)))))
    warmup_steps = int(str(extra.get("warmup_steps", 5 if mode == "bench_real" else 3)))
    timed_steps = int(str(extra.get("timed_steps", 30 if mode == "bench_real" else 10)))
    use_cuda_graph = bool(extra.get("use_cuda_graph", True))
    data_dir = REMOTE_DATA_MOUNT if mode == "bench_real" else None
    rows: list[dict[str, object]] = []
    for gpu_raw in (g.strip() for g in gpus.split(",") if g.strip()):
        spec = ModalTrainJobSpec(
            run_name=f"{mode}_{gpu_raw}_{prec}",
            model_kind="aro",
            model_cfg=default_coexist_6m_cfg(),
            steps=int(str(extra.get("steps", 1500))),
            batch_size=int(str(extra.get("batch_size", 32))),
            seq_len=int(str(extra.get("seq_len", 128))),
            precision=prec,
            use_compile=use_compile,
            use_cuda_graph=use_cuda_graph,
            gpu=gpu_raw,
        )
        fn = run_modal_benchmark_job.with_options(gpu=gpu_raw, timeout=clamped_timeout)
        rows.append(
            fn.remote(
                spec.to_payload(),
                warmup_steps=warmup_steps,
                timed_steps=timed_steps,
                data_dir=data_dir,
            )
        )
    print(format_benchmark_table(rows))
    print(json.dumps(rows, indent=2))


def _run_scaling_cli(mode: str, gpus: str, extra: dict[str, object]) -> None:  # pragma: no cover
    spec_file = Path(str(extra["spec_file"]))
    raw_loaded = cast("object", json.loads(spec_file.read_text(encoding="utf-8")))
    spec_payloads = (
        cast("list[dict[str, object]]", raw_loaded)
        if isinstance(raw_loaded, list)
        else [cast("dict[str, object]", raw_loaded)]
    )
    gpu_target = gpus.split(",", maxsplit=1)[0].strip()
    max_conc = min(DEFAULT_MAX_CONTAINERS, len(spec_payloads))
    if mode == "shape_bench":
        warmup_steps = int(str(extra.get("warmup_steps", 10)))
        timed_steps = int(str(extra.get("timed_steps", 50)))
        fn_b = run_modal_shape_benchmark.with_options(gpu=gpu_target, max_containers=max_conc)
        rows = [
            fn_b.remote(p, warmup_steps=warmup_steps, timed_steps=timed_steps)
            for p in spec_payloads
        ]
    else:
        clamped_timeout = max(120, min(2100, int(str(extra.get("timeout", 2100)))))
        fn_s = run_modal_scaling_segment.with_options(
            gpu=gpu_target, timeout=clamped_timeout, max_containers=max_conc
        )
        rows = cast("list[dict[str, object]]", list(fn_s.map(spec_payloads)))
    out_file = extra.get("out_file")
    if out_file is not None:
        out_path = Path(str(out_file))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _ = out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


@app.local_entrypoint()
def main(  # pragma: no cover
    mode: str = "benchmark",
    gpus: str = DEFAULT_MODAL_GPU,
    precision: str = "fp32",
    config_json: str = "{}",
    *,
    use_compile: bool = False,
) -> None:
    """Ephemeral Modal CLI entrypoint (`uv run modal run src/aro/train/modal_train.py ...`)."""
    prec: PrecisionMode = "fp64" if precision == "fp64" else "fp32"
    extra = cast("dict[str, object]", json.loads(config_json))
    if mode in {"benchmark", "bench_real"}:
        _run_benchmark_cli(mode, gpus, prec, extra, use_compile=use_compile)
        return
    if mode in {"scaling", "shape_bench"}:
        _run_scaling_cli(mode, gpus, extra)
        return

    clamped_timeout = max(60, min(MAX_TIMEOUT_SECONDS, int(str(extra.get("timeout", 900)))))
    run_name = str(extra.get("run_name", "aro_coexist_fp32"))
    steps = int(str(extra.get("steps", 1500)))
    seed_list = [int(s.strip()) for s in str(extra.get("seeds", "42")).split(",") if s.strip()]
    gpu_target = gpus.split(",", maxsplit=1)[0].strip()
    use_cuda_graph = bool(extra.get("use_cuda_graph", True))
    specs = [
        ModalTrainJobSpec(
            run_name=f"{run_name}_s{sd}",
            model_kind="aro",
            model_cfg=default_coexist_6m_cfg(),
            steps=steps,
            precision=prec,
            seed=sd,
            use_compile=use_compile,
            use_cuda_graph=use_cuda_graph,
            gpu=gpu_target,
        ).to_payload()
        for sd in seed_list
    ]
    fn = run_modal_training_job.with_options(
        gpu=gpu_target,
        timeout=clamped_timeout,
        max_containers=min(4, len(specs)),
    )
    results = cast("list[dict[str, object]]", list(fn.map(specs)))
    print(json.dumps(results, indent=2))
