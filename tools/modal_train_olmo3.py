"""Durable two-phase SOTA Modal GPU trainer & public evaluator for upstream `Olmo3ForCausalLM`.

Matches `tools/modal_train_sota.py` (`150m_3b`) parameter-for-parameter and batch-for-batch on
`scaling_v4/sota_v4_21b`:
  - Unmodified upstream `Olmo3ForCausalLM` (`transformers>=5.27.1`), 16 layers (3:1 sliding-512
    / global attention), `d=768`, `12` heads, `intermediate=2048` (SwiGLU), tied `V=49,152`
    embeddings (`151.04M` params vs ARO's `150.63M`, `+0.28%`), `rope_theta=500000`.
  - Exact same `StridedBlockReader` batches (`41,200` main `L=512 B=128` -> `4,600` extension
    `L=2,048 B=32`, `3.0015B` tokens), `HybridMuonAdamW`, WSD schedule, BF16 autocast +
    `torch.compile` + SDPA on H100.
  - Built-in strict-FP32 public zero-shot evaluation via `aro.train.public_eval` scoring helpers.

Usage:
  uv run modal run tools/modal_train_olmo3.py --lr-sweep "1.5e-3,3e-3,6e-3" --pilot-steps 2000
  uv run modal run tools/modal_train_olmo3.py --peak-lr 3e-3 --run-name olmo3_sota_150m_3b_v4
  uv run modal run tools/modal_train_olmo3.py --eval-checkpoint olmo3_sota_150m_3b_v4_ext/step_045800.pt
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast, final, override

import modal
import torch
from torch import nn
from torch.nn import functional as fn

from aro.data.scaling_corpus import compute_bpb
from aro.nn_utils import (
    HybridMuonAdamW,
    ModelOptimizerConfig,
    backward_loss,
    clip_and_step_optimizer,
    highest_precision_scope,
    peak_vram_mib,
    reset_peak_vram,
    seed_all,
)
from aro.train import modal_train as mt
from aro.train.train_lm import (
    StridedBlockReader,
    WsdSchedule,
    load_block_manifest,
    load_token_tensor,
    next_packed_batch,
    wsd_lr,
)

if TYPE_CHECKING:
    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel

app = modal.App("aro-train-olmo3")
_image = mt.build_modal_image(extra_pip=("transformers>=5.27.1", "datasets"))
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)

_VOCAB_SIZE = 49_152
_MAIN_STEPS = 41_200  # 2.700B tokens at 65,536 tok/step
_EXT_STEPS = 4_600  # 301.5M tokens at 65,536 tok/step (total 3.0015B)
_SEGMENT_STEPS = 20_600  # 2 main segments (~1.1h each on H100) + 1 ext segment
_WARMUP_STEPS = 1_000


class _Olmo3Output(Protocol):
    @property
    def logits(self) -> Tensor: ...


class _Olmo3ConfigProto(Protocol):
    _attn_implementation: str

    def __init__(self, **kwargs: object) -> None: ...


class _Olmo3ModelProto(Protocol):
    def __call__(self, config: _Olmo3ConfigProto) -> nn.Module: ...


def _build_olmo3_model(*, attn_implementation: str = "sdpa") -> nn.Module:
    """Instantiate unmodified upstream `Olmo3ForCausalLM` matched to 150.6M params at V=49,152."""
    tf = importlib.import_module("transformers")
    cfg_cls = cast("type[_Olmo3ConfigProto]", tf.Olmo3Config)
    mdl_cls = cast("_Olmo3ModelProto", tf.Olmo3ForCausalLM)
    n_layers = 16
    layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 4
    rope_params = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 500_000.0},
        "full_attention": {"rope_type": "default", "rope_theta": 500_000.0},
    }
    cfg = cfg_cls(
        vocab_size=_VOCAB_SIZE,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=n_layers,
        num_attention_heads=12,
        num_key_value_heads=12,
        hidden_act="silu",
        max_position_embeddings=4096,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=False,
        tie_word_embeddings=True,
        attention_bias=False,
        attention_dropout=0.0,
        sliding_window=512,
        layer_types=layer_types,
        rope_parameters=rope_params,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    cfg._attn_implementation = attn_implementation  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    return mdl_cls(cfg)


def _build_olmo3_muon_optimizer(
    model: nn.Module, *, lr: float, weight_decay: float = 0.05, beta2: float = 0.95
) -> HybridMuonAdamW:
    """Apply Muon to all 2D hidden Transformer linear weights and fused AdamW to emb/norms."""
    muon_params: list[nn.Parameter] = []
    emb_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if "embed_tokens" in name or "lm_head" in name:
            emb_params.append(p)
        elif p.ndim == 2:
            muon_params.append(p)
        else:
            other_params.append(p)
    if not muon_params:
        raise RuntimeError("Expected 2D hidden linear parameters for Olmo3 Muon optimizer")
    oc = ModelOptimizerConfig(
        optimizer_mode="muon_adamw",
        lr=lr,
        betas=(0.9, beta2),
        weight_decay=weight_decay,
        emb_weight_decay=0.0,
        use_fused=True,
    )
    muon_groups: list[dict[str, object]] = [{"params": muon_params, "lr": oc.lr, "weight_decay": oc.weight_decay}]
    adam_groups: list[dict[str, object]] = []
    if emb_params:
        adam_groups.append({"params": emb_params, "lr": oc.lr, "weight_decay": 0.0})
    if other_params:
        adam_groups.append({"params": other_params, "lr": oc.lr, "weight_decay": 0.0})
    return HybridMuonAdamW(
        muon_groups,
        adam_groups,
        muon_momentum=oc.muon_momentum,
        adamw_betas=oc.betas,
        adamw_weight_decay=oc.weight_decay,
        use_fused_adamw=True,
    )


def _olmo3_loss(model: nn.Module, xb: Tensor, yb: Tensor) -> Tensor:
    out = cast("_Olmo3Output", model(input_ids=xb, use_cache=False))
    logits = out.logits
    return fn.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))


@torch.no_grad()
def _eval_dev_nll(  # noqa: PLR0913
    model: nn.Module,
    dev_data: Tensor,
    *,
    dev: torch.device,
    n_batches: int,
    batch_size: int,
    seq_len: int,
) -> float:
    was_training = model.training
    _ = model.eval()
    total = torch.zeros((), device=dev, dtype=torch.float32)
    cursor = 0
    try:
        for _ in range(n_batches):
            xb, yb, cursor = next_packed_batch(dev_data, cursor, batch_size, seq_len)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = _olmo3_loss(model, xb.to(dev), yb.to(dev))
            total += loss.float().detach()
    finally:
        _ = model.train(mode=was_training)
    return float(total.item()) / float(n_batches)


@app.function(
    image=_image,
    gpu="H100",
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=10800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_olmo3_segment(cfg: dict[str, object]) -> dict[str, object]:  # noqa: PLR0914, PLR0915
    """Run one resumable BF16+compile+Muon segment of upstream `Olmo3ForCausalLM` on Modal H100."""
    _runs_vol.reload()
    dev = torch.device("cuda")
    gpu_actual = reset_peak_vram(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_name = str(cfg["run_name"])
    corpus_dir = Path(mt.REMOTE_DATA_MOUNT) / str(cfg["corpus_subdir"])
    phase = str(cfg["phase"])
    target_steps = int(cast("int", cfg["target_steps"]))
    segment_steps = int(cast("int", cfg["segment_steps"]))
    microbatch = int(cast("int", cfg["microbatch_size"]))
    grad_accum = int(cast("int", cfg["grad_accum_steps"]))
    seq_len = int(cast("int", cfg["seq_len"]))
    peak_lr = float(cast("float", cfg["peak_lr"]))
    warmup_steps = int(cast("int", cfg["warmup_steps"]))
    cd_start_raw = cfg.get("cooldown_start_step")
    cd_start = None if cd_start_raw is None else int(cast("int", cd_start_raw))
    cd_steps = int(cast("int", cfg.get("cooldown_steps", 0)))
    eval_every = int(cast("int", cfg.get("eval_every", 1000)))
    eval_batches = int(cast("int", cfg.get("eval_batches", 8)))
    resume_raw = cfg.get("resume_from")
    resume_rel = None if resume_raw is None else str(resume_raw)
    reset_cursor = bool(cfg.get("reset_data_cursor"))
    auto_resume = bool(cfg.get("auto_resume"))

    out_dir = Path(mt.REMOTE_RUNS_MOUNT) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if auto_resume and (out_dir / "resume_latest.pt").is_file():
        resume_rel = f"{run_name}/resume_latest.pt"
        reset_cursor = False

    manifest_raw = cast("dict[str, object]", json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8")))
    dev_raw = cast("dict[str, object]", manifest_raw["dev_stats"])
    dev_tokens = int(cast("int", dev_raw["num_tokens"]))
    dev_utf8_bytes = int(cast("int", dev_raw["num_utf8_bytes"]))
    dev_data = load_token_tensor(corpus_dir / f"eval/{dev_raw['filename']}")
    reader = StridedBlockReader(corpus_dir, load_block_manifest(corpus_dir / phase / "blocks.json"))

    seed_all(42)
    raw_model = _build_olmo3_model(attn_implementation="sdpa").to(dev)
    n_params = sum(p.numel() for p in raw_model.parameters())
    opt = _build_olmo3_muon_optimizer(raw_model, lr=peak_lr)
    trainable = [p for p in raw_model.parameters() if p.requires_grad]

    global_step = 0
    tokens_seen = 0
    data_cursor = 0
    history: list[dict[str, object]] = []
    if resume_rel is not None:
        ckpt = cast(
            "dict[str, object]",
            torch.load(Path(mt.REMOTE_RUNS_MOUNT) / resume_rel, map_location="cpu", weights_only=True),
        )
        _ = raw_model.load_state_dict(cast("dict[str, Tensor]", ckpt["model_state"]))
        opt.load_state_dict(cast("dict[str, object]", ckpt["optimizer_state"]))
        global_step = int(cast("int", ckpt["global_step"]))
        tokens_seen = int(cast("int", ckpt["tokens_seen"]))
        data_cursor = 0 if reset_cursor else int(cast("int", ckpt["data_cursor"]))
        history = list(cast("list[dict[str, object]]", ckpt.get("history", [])))

    if global_step >= target_steps:
        prev = out_dir / "segment_result.json"
        if prev.is_file():
            return cast("dict[str, object]", json.loads(prev.read_text(encoding="utf-8")))

    compiled = cast("nn.Module", torch.compile(raw_model))
    sched = WsdSchedule(
        peak_lr=peak_lr,
        min_lr=0.1 * peak_lr,
        warmup_steps=warmup_steps,
        cooldown_start_step=cd_start,
        cooldown_steps=cd_steps,
    )
    start_step = global_step
    end_target = min(target_steps, start_step + segment_steps)
    toks_per_step = microbatch * grad_accum * seq_len

    clipped_interval = 0
    max_gn_interval = 0.0
    dev_nll = 0.0
    dev_bpb = 0.0
    t0 = time.perf_counter()
    last_eval_t = t0
    steps_since_eval = 0

    for step in range(start_step + 1, end_target + 1):
        lr_now = wsd_lr(step - 1, sched)
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        xb_full, yb_full = reader.batch(data_cursor)
        data_cursor += 1
        opt.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        for i in range(grad_accum):
            xb = xb_full[i * microbatch : (i + 1) * microbatch].to(dev, non_blocking=True)
            yb = yb_full[i * microbatch : (i + 1) * microbatch].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = _olmo3_loss(compiled, xb, yb) / float(grad_accum)
            backward_loss(loss)
            loss_acc += loss.float().detach()
        gn_t = clip_and_step_optimizer(opt, trainable, 1.0)
        global_step = step
        tokens_seen += toks_per_step
        steps_since_eval += 1

        if step == 1 or step % eval_every == 0 or step == end_target:
            train_loss = float(loss_acc.item())
            gn = float(gn_t.item())
            if not math.isfinite(train_loss) or not math.isfinite(gn):
                raise RuntimeError(f"Non-finite Olmo3 state at step {step}: loss={train_loss}, gn={gn}")
            max_gn_interval = max(max_gn_interval, gn)
            if gn > 1.0:
                clipped_interval += 1
            dev_nll = _eval_dev_nll(
                raw_model, dev_data, dev=dev, n_batches=eval_batches, batch_size=microbatch, seq_len=seq_len
            )
            dev_bpb = compute_bpb(dev_nll, dev_tokens, dev_utf8_bytes)
            tps = float(steps_since_eval * toks_per_step) / max(1e-6, time.perf_counter() - last_eval_t)
            history.append(
                {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "lr": lr_now,
                    "train_loss": train_loss,
                    "grad_norm": gn,
                    "dev_nll": dev_nll,
                    "dev_bpb": dev_bpb,
                    "max_grad_norm_interval": max_gn_interval,
                    "clipped_steps_interval": clipped_interval,
                    "tokens_per_sec": tps,
                }
            )
            clipped_interval = 0
            max_gn_interval = 0.0
            steps_since_eval = 0
            last_eval_t = time.perf_counter()

    elapsed = max(1e-6, time.perf_counter() - t0)
    raw_state = cast("dict[str, Tensor]", raw_model.state_dict())
    cpu_state = {k: v.detach().cpu() for k, v in raw_state.items()}
    ckpt_payload: dict[str, object] = {
        "model_kind": "olmo3",
        "model_state": cpu_state,
        "optimizer_state": opt.state_dict(),
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "data_cursor": data_cursor,
        "peak_lr": peak_lr,
        "history": history,
    }
    torch.save(ckpt_payload, out_dir / "resume_latest.pt")
    torch.save({"model_kind": "olmo3", "model_state": cpu_state, "step": global_step}, out_dir / f"step_{global_step:06d}.pt")
    result: dict[str, object] = {
        "run_name": run_name,
        "model_kind": "olmo3",
        "gpu_actual": gpu_actual,
        "num_params": n_params,
        "start_step": start_step,
        "end_step": global_step,
        "target_steps": target_steps,
        "completed": global_step >= target_steps,
        "tokens_seen": tokens_seen,
        "data_cursor": data_cursor,
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_sec": round(float((global_step - start_step) * toks_per_step) / elapsed, 1),
        "peak_vram_mib": round(peak_vram_mib(dev), 1),
        "final_dev_nll": round(dev_nll, 5),
        "final_dev_bpb": round(dev_bpb, 5),
        "history": history,
    }
    _ = (out_dir / "segment_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _runs_vol.commit()
    return result


@final
class _Olmo3LogProbAdapter(nn.Module):
    """Thin adapter exposing `forward(x) -> log_probs` and `outputs_log_probs=True` for `public_eval`."""

    outputs_log_probs: bool = True
    witness_layer: nn.Module | None = None

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @override
    def forward(self, token_ids: Tensor) -> Tensor:
        out = cast("_Olmo3Output", self.inner(input_ids=token_ids, use_cache=False))
        return fn.log_softmax(out.logits.float(), dim=-1)


@app.function(
    image=_image,
    gpu="H100",
    cpu=mt.DEFAULT_CPU_CORES,
    memory=int(mt.DEFAULT_MEMORY_GIB * 1024),
    timeout=3600,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol.with_mount_options(read_only=True),
    },
)
def eval_olmo3_public(checkpoint_rel: str, tokenizer_rel: str, run_id: str) -> dict[str, object]:
    """Score an `Olmo3ForCausalLM` checkpoint on all 8 `public_eval.py` zero-shot benchmarks in strict FP32."""
    from tokenizers import Tokenizer  # noqa: PLC0415

    from aro.train import public_eval as pe  # noqa: PLC0415

    t0 = time.monotonic()
    dev = torch.device("cuda")
    ckpt = cast(
        "dict[str, object]",
        torch.load(Path(mt.REMOTE_RUNS_MOUNT) / checkpoint_rel, map_location="cpu", weights_only=True),
    )
    inner = _build_olmo3_model(attn_implementation="sdpa").to(dev, dtype=torch.float32)
    _ = inner.load_state_dict(cast("dict[str, Tensor]", ckpt["model_state"]))
    _ = inner.eval()
    adapter = cast("AROLanguageModel", cast("object", _Olmo3LogProbAdapter(inner)))
    tok = Tokenizer.from_file(str(Path(mt.REMOTE_DATA_MOUNT) / tokenizer_rel))
    tok.encode_special_tokens = True

    results: dict[str, object] = {}
    with highest_precision_scope(), torch.autocast("cuda", enabled=False), torch.no_grad():
        for task in pe.DEFAULT_TASKS:
            t_task = time.monotonic()
            items, _sha = pe._load_or_cache_task(task, pe.CACHE_DIR)  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
            res = pe._score_single_task(adapter, tok, task, items)  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
            res["elapsed_s"] = round(time.monotonic() - t_task, 2)
            results[task] = res
    return {
        "ok": True,
        "run_id": run_id,
        "model_kind": "olmo3",
        "device": torch.cuda.get_device_name(dev),
        "checkpoint": checkpoint_rel,
        "tokenizer": tokenizer_rel,
        "results": results,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0914
    *,
    run_name: str = "olmo3_sota_150m_3b_v4",
    corpus_subdir: str = "scaling_v4/sota_v4_21b",
    peak_lr: float = 3e-3,
    lr_sweep: str = "",
    pilot_steps: int = 2000,
    eval_checkpoint: str = "",
    eval_run_id: str = "",
    fresh: bool = False,
) -> None:
    """Run Olmo3 LR pilot, full matched 3.0B two-phase training, or strict-FP32 public eval."""
    if eval_checkpoint:
        rid = eval_run_id or f"{run_name}_eval"
        rep = eval_olmo3_public.remote(eval_checkpoint, f"{corpus_subdir}/tokenizer.json", rid)
        out_dir = Path("results/public_evals") / rid
        out_dir.mkdir(parents=True, exist_ok=True)
        _ = (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        _ = sys.stdout.write(f"[olmo3_eval] saved -> {out_dir / 'report.json'}\n")
        return

    if lr_sweep:
        lrs = [float(x.strip()) for x in lr_sweep.split(",") if x.strip()]
        handles: list[tuple[float, modal.FunctionCall[dict[str, object]]]] = []
        for lr in lrs:
            tag = f"{lr:.0e}".replace("-", "m").replace("+", "p")
            cfg: dict[str, object] = {
                "run_name": f"{run_name}_lr_{tag}",
                "corpus_subdir": corpus_subdir,
                "phase": "main",
                "target_steps": pilot_steps,
                "segment_steps": pilot_steps,
                "microbatch_size": 64,
                "grad_accum_steps": 2,
                "seq_len": 512,
                "peak_lr": lr,
                "warmup_steps": min(_WARMUP_STEPS, max(10, pilot_steps // 10)),
                "eval_every": max(1, pilot_steps // 4),
                "eval_batches": 8,
            }
            handles.append((lr, run_olmo3_segment.spawn(cfg)))
        rows: list[dict[str, object]] = []
        for lr, h in handles:
            res = h.get()
            row: dict[str, object] = {
                "peak_lr": lr,
                "num_params": res["num_params"],
                "dev_nll": res["final_dev_nll"],
                "dev_bpb": res["final_dev_bpb"],
                "tok_per_s": res["tokens_per_sec"],
                "peak_vram_mib": res["peak_vram_mib"],
            }
            rows.append(row)
            _ = sys.stdout.write(f"[olmo3_lr_sweep] {json.dumps(row)}\n")
        out_p = Path("tmp") / f"{run_name}_lr_sweep.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        _ = out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return

    main_run = f"{run_name}_main"
    ext_run = f"{run_name}_ext"
    for phase, p_run, target, seq_len, mb, ga, cd_s, cd_len, init_res, reset_c in (
        ("main", main_run, _MAIN_STEPS, 512, 64, 2, None, 0, None, False),
        ("extension", ext_run, _MAIN_STEPS + _EXT_STEPS, 2048, 16, 2, _MAIN_STEPS, _EXT_STEPS, f"{main_run}/resume_latest.pt", True),
    ):
        res_rel = init_res
        use_auto = not fresh
        rc = reset_c
        while True:
            seg_cfg: dict[str, object] = {
                "run_name": p_run,
                "corpus_subdir": corpus_subdir,
                "phase": phase,
                "target_steps": target,
                "segment_steps": _SEGMENT_STEPS,
                "microbatch_size": mb,
                "grad_accum_steps": ga,
                "seq_len": seq_len,
                "peak_lr": peak_lr,
                "warmup_steps": _WARMUP_STEPS,
                "cooldown_start_step": cd_s,
                "cooldown_steps": cd_len,
                "eval_every": 1000,
                "eval_batches": 8,
                "resume_from": res_rel,
                "reset_data_cursor": rc,
                "auto_resume": use_auto,
            }
            out = run_olmo3_segment.remote(seg_cfg)
            _ = sys.stdout.write(
                f"[olmo3/{phase}] step={out['end_step']:,}/{out['target_steps']:,} "
                + f"dev_nll={out['final_dev_nll']} dev_bpb={out['final_dev_bpb']} "
                + f"tok/s={out['tokens_per_sec']} params={out['num_params']:,}\n"
            )
            if bool(out["completed"]):
                break
            res_rel = f"{p_run}/resume_latest.pt"
            rc = False
            use_auto = False

    # Automatically run strict-FP32 public zero-shot benchmarks at 3.0B!
    rep = eval_olmo3_public.remote(
        f"{ext_run}/step_{_MAIN_STEPS + _EXT_STEPS:06d}.pt",
        f"{corpus_subdir}/tokenizer.json",
        f"{run_name}_3b_cooled",
    )
    out_dir = Path("results/public_evals") / f"{run_name}_3b_cooled"
    out_dir.mkdir(parents=True, exist_ok=True)
    _ = (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    _ = sys.stdout.write(f"[olmo3] COMPLETE -> {out_dir / 'report.json'}\n")
