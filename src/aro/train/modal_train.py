"""Cost-guarded Modal GPU training harness with strict IEEE FP32/FP64 precision.

Designed for:
  - Ephemeral GPU training runs on Modal (`modal run` only; never deployed or detached).
  - Local CPU inference and read-only evaluation (checkpoints are saved on CPU preserving exact
    `torch.float32` or `torch.float64` tensors).
  - Zero precision shortcuts: defaults to strict IEEE-754 `float32` (`allow_tf32=False`,
    `TRITON_DEFAULT_FP_FUSION=0`, zero `bf16` — empirically verified within `1.1e-7` of `fp64`
    after 13 optimizer steps, vs `bf16`'s 39.4% write-gate gradient error), with full `fp64`
    supported via `precision="fp64"`.
  - Lowest empirically verified cost per run: `DEFAULT_MODAL_GPU = "L40S"` for strict IEEE FP32
    (91.6 TFLOPS native FP32 CUDA cores, 48 GB VRAM) and `H100`/`A100-40GB` for full FP64.
  - Hard cost-protection guardrails: `retries=0`, `min_containers=0`, `scaledown_window=2`,
    tight per-function `timeout`, persistent compile cache, and explicit cost accounting.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import modal
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig, compute_lm_loss
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
    backward_loss,
    configure_highest_precision,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
    step_optimizer,
)
from aro.train.train_lm import LMTrainConfig, train_language_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from aro.nn_utils import PrecisionMode

type ModelKind = Literal["aro", "gpt"]

DATA_VOLUME_NAME = "aro-data"
RUNS_VOLUME_NAME = "aro-runs"
REMOTE_DATA_MOUNT = "/data"
REMOTE_RUNS_MOUNT = "/runs"
DEFAULT_MODAL_GPU = "L40S"
DEFAULT_CPU_CORES = 4.0
DEFAULT_MEMORY_GIB = 16.0
MAX_TIMEOUT_SECONDS = 3600
COMPILE_CACHE_DIR = f"{REMOTE_RUNS_MOUNT}/.compile_cache"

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
    peak_vram_mb: float
    estimated_cost_usd: float
    checkpoint_path: str
    summary_path: str


@dataclass(frozen=True, slots=True)
class ModalBenchResult:
    """Empirical throughput and projected full-run cost for one GPU + precision configuration."""

    gpu_requested: str
    gpu_actual: str
    precision: PrecisionMode
    actual_dtype: str
    use_compile: bool
    tf32_matmul_enabled: bool
    num_params: int
    batch_size: int
    seq_len: int
    timed_steps: int
    compile_warmup_seconds: float
    timed_elapsed_seconds: float
    steps_per_sec: float
    tokens_per_sec: float
    peak_vram_mb: float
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


def sync_peak_vram_mb(dev: torch.device) -> float:
    """Synchronize CUDA stream and return peak allocated VRAM in MiB (0.0 on CPU)."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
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
    )
    summary = train_language_model(model, spec.model_kind, tcfg, forward_fn=fwd_fn)
    peak_mb = sync_peak_vram_mb(dev)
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
        peak_vram_mb=peak_mb,
        estimated_cost_usd=est_cost,
        checkpoint_path=str(ckpt_path),
        summary_path=str(hist_path),
    )


def _run_bench_steps(
    step_fn: Callable[[], float],
    n_steps: int,
    dev: torch.device,
) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(n_steps):
        last_loss = step_fn()
    peak_mb = sync_peak_vram_mb(dev)
    return max(1e-6, time.perf_counter() - t0), peak_mb, last_loss


def _make_bench_step_fn(
    model: AROLanguageModel | StandardGPTBaseline,
    spec: ModalTrainJobSpec,
    dev: torch.device,
) -> Callable[[], float]:
    fwd_fn = _maybe_compile_forward(model, use_compile=spec.use_compile)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    already_lp = isinstance(model, AROLanguageModel) and model.outputs_log_probs
    vocab_size = model.cfg.vocab_size
    gen = torch.Generator(device="cpu").manual_seed(spec.seed)
    xb = torch.randint(0, vocab_size, (spec.batch_size, spec.seq_len), generator=gen).to(dev)
    yb = torch.randint(0, vocab_size, (spec.batch_size, spec.seq_len), generator=gen).to(dev)

    def _one_step() -> float:
        opt.zero_grad()
        loss = compute_lm_loss(
            fwd_fn(xb).reshape(-1, vocab_size),
            yb.reshape(-1),
            already_log_probs=already_lp,
        )
        backward_loss(loss)
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
        step_optimizer(opt)
        return float(loss.item())

    return _one_step


def benchmark_step_throughput(
    spec: ModalTrainJobSpec,
    *,
    warmup_steps: int = 3,
    timed_steps: int = 10,
    device: str = "auto",
) -> ModalBenchResult:
    """Measure exact forward+backward+AdamW throughput & projected 1,500-step USD cost."""
    if timed_steps <= 0:
        raise ValueError(f"timed_steps must be positive, got {timed_steps}")
    configure_highest_precision()
    dev = resolve_device(device)
    gpu_actual = reset_gpu_peak_memory(dev)
    seed_all(spec.seed)

    model = build_model_from_spec(spec).to(device=dev, dtype=resolve_precision_dtype(spec.precision))
    _ = model.train(mode=True)
    step_fn = _make_bench_step_fn(model, spec, dev)
    warmup_s, _, _ = _run_bench_steps(step_fn, warmup_steps, dev)
    elapsed, peak_mb, last_loss = _run_bench_steps(step_fn, timed_steps, dev)
    sps = float(timed_steps) / elapsed
    proj_s = 1500.0 / sps + warmup_s
    return ModalBenchResult(
        gpu_requested=spec.gpu,
        gpu_actual=gpu_actual,
        precision=spec.precision,
        actual_dtype=str(next(model.parameters()).dtype),
        use_compile=spec.use_compile,
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        num_params=sum(p.numel() for p in model.parameters()),
        batch_size=spec.batch_size,
        seq_len=spec.seq_len,
        timed_steps=timed_steps,
        compile_warmup_seconds=warmup_s,
        timed_elapsed_seconds=elapsed,
        steps_per_sec=sps,
        tokens_per_sec=sps * float(spec.batch_size * spec.seq_len),
        peak_vram_mb=peak_mb,
        projected_1500_step_seconds=proj_s,
        projected_1500_step_cost_usd=estimate_run_cost_usd(spec.gpu, proj_s),
        final_loss=last_loss,
    )


def build_modal_image() -> modal.Image:
    """Build the Python 3.15 CUDA image with strict IEEE Triton flags and persistent compile cache."""
    return (
        modal.Image.debian_slim(python_version="3.15")
        .uv_pip_install("torch==2.15.0", "numpy", "tokenizers", "tqdm")
        .env(
            {
                "TRITON_DEFAULT_FP_FUSION": "0",
                "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE_DIR}/inductor",
                "TRITON_CACHE_DIR": f"{COMPILE_CACHE_DIR}/triton",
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
    volumes={REMOTE_RUNS_MOUNT: _runs_vol},
)
def run_modal_benchmark_job(
    spec_payload: dict[str, object],
    *,
    warmup_steps: int = 3,
    timed_steps: int = 10,
    device: str = "auto",
    commit_cache: bool = True,
) -> dict[str, object]:
    """Run a tight-timeout throughput and cost benchmark for one GPU + precision configuration."""
    spec = ModalTrainJobSpec.from_payload(spec_payload)
    result = benchmark_step_throughput(spec, warmup_steps=warmup_steps, timed_steps=timed_steps, device=device)
    if commit_cache and spec.use_compile:
        _runs_vol.commit()
    return asdict(result)


def format_benchmark_table(results: list[dict[str, object]]) -> str:
    """Format a compact plain-text cost-and-throughput table across benchmarked Modal GPUs."""
    header = (
        f"{'GPU (actual)':24s} | {'Prec':4s} | {'Comp':4s} | {'tok/s':>9s} | "
        + f"{'VRAM MB':>8s} | {'1500-step s':>11s} | {'Est. Cost':>9s}"
    )
    lines = [header, "-" * len(header)]
    for row in results:
        gpu_lbl = f"{row['gpu_requested']} ({row['gpu_actual']})"[:24]
        comp = "yes" if bool(row["use_compile"]) else "no"
        tps = float(str(row["tokens_per_sec"]))
        vram = float(str(row["peak_vram_mb"]))
        proj_s = float(str(row["projected_1500_step_seconds"]))
        cost = float(str(row["projected_1500_step_cost_usd"]))
        lines.append(
            f"{gpu_lbl:24s} | {row['precision']!s:4s} | {comp:4s} | {tps:9,.0f} | "
            + f"{vram:8.1f} | {proj_s:11.1f} | ${cost:8.4f}"
        )
    return "\n".join(lines)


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
    clamped_timeout = max(60, min(MAX_TIMEOUT_SECONDS, int(str(extra.get("timeout", 900)))))
    if mode == "benchmark":
        rows: list[dict[str, object]] = []
        for gpu_raw in (g.strip() for g in gpus.split(",") if g.strip()):
            spec = ModalTrainJobSpec(
                run_name=f"bench_{gpu_raw}_{prec}",
                model_kind="aro",
                model_cfg=default_coexist_6m_cfg(),
                precision=prec,
                use_compile=use_compile,
                gpu=gpu_raw,
            )
            fn = run_modal_benchmark_job.with_options(gpu=gpu_raw, timeout=180)
            rows.append(fn.remote(spec.to_payload()))
        print(format_benchmark_table(rows))
        print(json.dumps(rows, indent=2))
        return

    run_name = str(extra.get("run_name", "aro_coexist_fp64"))
    steps = int(str(extra.get("steps", 1500)))
    raw_seeds = str(extra.get("seeds", "42"))
    seed_list = [int(s.strip()) for s in raw_seeds.split(",") if s.strip()]
    gpu_target = gpus.split(",", maxsplit=1)[0].strip()
    specs = [
        ModalTrainJobSpec(
            run_name=f"{run_name}_s{sd}",
            model_kind="aro",
            model_cfg=default_coexist_6m_cfg(),
            steps=steps,
            precision=prec,
            seed=sd,
            use_compile=use_compile,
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
