"""Durable two-phase SOTA Modal GPU trainer & public evaluator for upstream `Olmo3ForCausalLM`.

Matches `tools/modal_train_sota.py` (`150m_3b`) parameter-for-parameter and batch-for-batch on
`scaling_v4/sota_v4_21b` (with Codex-reviewed parity & isolation gates):
  - Unmodified upstream `Olmo3ForCausalLM` (`transformers==5.27.1`), 16 layers (3:1 sliding-512
    / global attention), `d=768`, `12` heads, `intermediate=2048` (SwiGLU), tied `V=49,152`
    embeddings (`151,044,864` params vs ARO's `150,627,833`, `+0.277%`), `rope_theta=500000`.
  - Exact packed-EOD document isolation matching `aro.inference.document_starts` on BOTH
    `full_attention` and `sliding_attention` layers (verified `0.0` cross-doc suffix delta and
    `0.0` prefix gradient at both `L=512` and `L=2,048`), with per-document RoPE `position_ids`.
  - Exact same `StridedBlockReader` batches (`41,200` main `L=512 B=128` -> `4,600` extension
    `L=2,048 B=32`, `3.0015B` tokens), `HybridMuonAdamW`, WSD schedule, matched `524,288`-target
    DEV evals, every-step GPU grad-norm/clip telemetry, atomic checkpoints, and strict hash-verified
    resume with phase/YaRN/schedule/parent-lineage validation.
  - Built-in strict-FP32 public zero-shot evaluation via `aro.train.public_eval` (raw FP32 logits,
    single `log_softmax`, pre-load FP32 & finite-weight verification, tokenizer SHA-256 verification,
    and checkpoint/task SHA-256 receipts).
  - Fairness disclosures vs ARO: OLMo 3 has 9.7% fewer body parameters (113.3M vs 125.5M due to
    larger tied embedding share at d=768), exempts 1D RMSNorm/QK-Norm weights from weight decay,
    and uses stock `HybridMuonAdamW` vs ARO's batched Hopper Muon implementation.

Usage:
  uv run modal run tools/modal_train_olmo3.py --smoke
  uv run modal run tools/modal_train_olmo3.py --lr-sweep "1.5e-3,3e-3,5e-3,8e-3" --pilot-steps 2000
  uv run modal run tools/modal_train_olmo3.py --peak-lr 3e-3 --run-name olmo3_sota_150m_3b_v4
  uv run modal run tools/modal_train_olmo3.py --peak-lr 3e-3 --run-name olmo3_sota_150m_3b_v4 --extension-only --use-yarn-4x
  uv run modal run tools/modal_train_olmo3.py --eval-checkpoint olmo3_sota_150m_3b_v4_ext/step_045800.pt
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, final, override

import modal
import torch
from torch import nn
from torch.nn import functional as fn

from aro.data.scaling_corpus import (
    atomic_write_json,
    compute_bpb,
    sha256_file,
    verify_corpus_manifest,
)
from aro.inference import document_starts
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
    write_checkpoint,
    wsd_lr,
)

if TYPE_CHECKING:
    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel

app = modal.App("aro-train-olmo3")
_PINNED_TRANSFORMERS = "5.27.1"
_image = mt.build_modal_image(extra_pip=(f"transformers=={_PINNED_TRANSFORMERS}", "datasets"))
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)

_VOCAB_SIZE = 49_152
_EOD_TOKEN_ID = 0
_SLIDING_WINDOW = 512
_EXPECTED_PARAMS = 151_044_864
_MAIN_STEPS = 41_200  # 2.700B tokens at 65,536 tok/step
_EXT_STEPS = 4_600  # 301.5M tokens at 65,536 tok/step (total 3.0015B)
_SEGMENT_STEPS = 10_300  # 4 main segments (matching ARO 675M/1.35B/2.025B/2.70B milestones) + 1 ext segment
_WARMUP_STEPS = 1_000


class _Olmo3Output(Protocol):
    @property
    def logits(self) -> Tensor: ...


class _Olmo3ConfigProto(Protocol):
    _attn_implementation: str

    def __init__(self, **kwargs: object) -> None: ...


class _Olmo3ModelProto(Protocol):
    def __call__(self, config: _Olmo3ConfigProto) -> nn.Module: ...


def _build_olmo3_model(
    *,
    attn_implementation: str = "sdpa",
    use_yarn_4x: bool = False,
) -> nn.Module:
    """Instantiate unmodified upstream `Olmo3ForCausalLM` matched to 150.6M params at V=49,152."""
    tf = importlib.import_module("transformers")
    cfg_cls = cast("type[_Olmo3ConfigProto]", tf.Olmo3Config)
    mdl_cls = cast("_Olmo3ModelProto", tf.Olmo3ForCausalLM)
    n_layers = 16
    layer_types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 4
    full_rope: dict[str, object] = (
        {
            "rope_type": "yarn",
            "rope_theta": 500_000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 512,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 0.1 * math.log(4.0) + 1.0,
        }
        if use_yarn_4x
        else {"rope_type": "default", "rope_theta": 500_000.0}
    )
    rope_params = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 500_000.0},
        "full_attention": full_rope,
    }
    cfg = cfg_cls(
        vocab_size=_VOCAB_SIZE,
        hidden_size=768,
        intermediate_size=2048,
        num_hidden_layers=n_layers,
        num_attention_heads=12,
        num_key_value_heads=12,
        hidden_act="silu",
        # Match 4x YaRN target (512 * 4 = 2048) to avoid upstream factor mismatch warning.
        max_position_embeddings=2048 if use_yarn_4x else 4096,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=False,
        tie_word_embeddings=True,
        attention_bias=False,
        attention_dropout=0.0,
        sliding_window=_SLIDING_WINDOW,
        layer_types=layer_types,
        rope_parameters=rope_params,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    cfg._attn_implementation = attn_implementation  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    model = mdl_cls(cfg)
    emb_mod = cast("nn.Embedding", model.get_submodule("model.embed_tokens"))
    head_mod = cast("nn.Linear", model.get_submodule("lm_head"))
    if emb_mod.weight is not head_mod.weight:
        raise RuntimeError("Expected tied embed_tokens and lm_head weights in Olmo3ForCausalLM")
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != _EXPECTED_PARAMS:
        raise RuntimeError(f"Expected {_EXPECTED_PARAMS:,} Olmo3 params, got {n_params:,}")
    return model


def _build_doc_masks_and_positions(
    token_ids: Tensor, *, eod_token_id: int = _EOD_TOKEN_ID, sliding_window: int = _SLIDING_WINDOW
) -> tuple[dict[str, Tensor], Tensor]:
    """Build exact ARO-matched document-causal full & sliding masks plus per-document RoPE positions."""
    seq_len = token_ids.shape[1]
    starts = document_starts(token_ids, eod_token_id)
    pos = torch.arange(seq_len, device=token_ids.device)
    same_doc = starts.unsqueeze(2) == starts.unsqueeze(1)
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)
    causal = diff >= 0
    full_mask = (causal.unsqueeze(0) & same_doc).unsqueeze(1)
    sliding_mask = ((causal & (diff < sliding_window)).unsqueeze(0) & same_doc).unsqueeze(1)
    position_ids = pos.unsqueeze(0) - starts
    return {"full_attention": full_mask, "sliding_attention": sliding_mask}, position_ids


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
        # Conventional Transformer practice: 1D RMSNorm/QK-Norm weights exempt from weight decay.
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
    attn_mask, pos_ids = _build_doc_masks_and_positions(xb)
    out = cast(
        "_Olmo3Output",
        model(input_ids=xb, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False),
    )
    logits = out.logits
    return fn.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))


def _verify_olmo3_eod_isolation(  # noqa: PLR0914
    model: nn.Module, dev: torch.device, seq_len: int, *, compiled_model: nn.Module | None = None
) -> dict[str, float]:
    """Verify exact 0.0 cross-document suffix delta (FP32 eager + optional BF16 compiled) and prefix grad."""
    was_training = model.training
    _ = model.eval()
    gen = torch.Generator(device="cpu").manual_seed(123)
    ids = torch.randint(1, _VOCAB_SIZE, (1, seq_len), generator=gen, device="cpu").to(dev)
    cut = seq_len // 2
    ids[:, cut] = _EOD_TOKEN_ID
    other = ids.clone()
    other[:, :cut] = (ids[:, :cut] % (_VOCAB_SIZE - 1)) + 1
    bf16_suffix_delta = 0.0
    try:
        with highest_precision_scope(), torch.autocast("cuda", enabled=False):
            with torch.no_grad():
                m_a, p_a = _build_doc_masks_and_positions(ids)
                m_b, p_b = _build_doc_masks_and_positions(other)
                lp_a = fn.log_softmax(
                    cast("_Olmo3Output", model(input_ids=ids, attention_mask=m_a, position_ids=p_a)).logits.float(),
                    dim=-1,
                )
                lp_b = fn.log_softmax(
                    cast("_Olmo3Output", model(input_ids=other, attention_mask=m_b, position_ids=p_b)).logits.float(),
                    dim=-1,
                )
                suffix_delta = float((lp_a[:, cut:] - lp_b[:, cut:]).abs().max().item())
            embed_fn = cast("nn.Embedding", model.get_submodule("model.embed_tokens"))
            emb = embed_fn.forward(ids).detach()
            emb.requires_grad = True
            m_g, p_g = _build_doc_masks_and_positions(ids)
            out_g = cast("_Olmo3Output", model(inputs_embeds=emb, attention_mask=m_g, position_ids=p_g))
            grad_emb = torch.autograd.grad(out_g.logits[:, cut:].float().square().sum(), (emb,))[0]
            prefix_grad = float(grad_emb[:, :cut].abs().max().item())
        if compiled_model is not None:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                mc_a, pc_a = _build_doc_masks_and_positions(ids)
                mc_b, pc_b = _build_doc_masks_and_positions(other)
                lpc_a = fn.log_softmax(
                    cast(
                        "_Olmo3Output", compiled_model(input_ids=ids, attention_mask=mc_a, position_ids=pc_a)
                    ).logits.float(),
                    dim=-1,
                )
                lpc_b = fn.log_softmax(
                    cast(
                        "_Olmo3Output", compiled_model(input_ids=other, attention_mask=mc_b, position_ids=pc_b)
                    ).logits.float(),
                    dim=-1,
                )
                bf16_suffix_delta = float((lpc_a[:, cut:] - lpc_b[:, cut:]).abs().max().item())
    finally:
        _ = model.train(mode=was_training)
    if any(not math.isfinite(v) or v > 0.0 for v in (suffix_delta, prefix_grad, bf16_suffix_delta)):
        raise RuntimeError(
            f"Olmo3 EOD isolation failed at L={seq_len}: suffix_delta={suffix_delta}, "
            + f"prefix_grad={prefix_grad}, bf16_suffix_delta={bf16_suffix_delta}"
        )
    return {
        "seq_len": float(seq_len),
        "suffix_delta": suffix_delta,
        "prefix_grad": prefix_grad,
        "bf16_suffix_delta": bf16_suffix_delta,
    }


def _validate_same_phase_checkpoint(
    ckpt: dict[str, object],
    *,
    expected_meta: dict[str, object],
    expected_parent_sha: str | None,
) -> None:
    """Reject stale same-phase checkpoints whose phase, YaRN, batch/schedule, or parent lineage drifted."""
    for key, expected in expected_meta.items():
        if key not in ckpt:
            raise ValueError(f"Olmo3 same-phase resume checkpoint missing required metadata key {key!r}")
        actual = ckpt[key]
        if actual != expected:
            raise ValueError(f"Olmo3 same-phase resume mismatch for {key!r}: ckpt={actual!r} != cfg={expected!r}")
    if expected_parent_sha is not None and ckpt.get("parent_checkpoint_sha256") != expected_parent_sha:
        raise ValueError(
            "Olmo3 same-phase resume parent_checkpoint_sha256 mismatch: "
            + f"ckpt={ckpt.get('parent_checkpoint_sha256')!r} != parent={expected_parent_sha!r}"
        )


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
def run_olmo3_segment(cfg: dict[str, object]) -> dict[str, object]:  # noqa: PLR0912, PLR0914, PLR0915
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
    use_yarn_4x = bool(cfg.get("use_yarn_4x"))
    verify_eod = bool(cfg.get("verify_eod"))
    resume_raw = cfg.get("resume_from")
    init_resume_rel = None if resume_raw is None else str(resume_raw)
    resume_rel = init_resume_rel
    reset_cursor = bool(cfg.get("reset_data_cursor"))
    auto_resume = bool(cfg.get("auto_resume"))

    out_dir = Path(mt.REMOTE_RUNS_MOUNT) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_parent_sha = (
        sha256_file(Path(mt.REMOTE_RUNS_MOUNT) / init_resume_rel)
        if reset_cursor and init_resume_rel is not None
        else None
    )
    if auto_resume and (out_dir / "resume_latest.pt").is_file():
        resume_rel = f"{run_name}/resume_latest.pt"
        reset_cursor = False

    if phase not in {"main", "extension"}:
        raise ValueError(f"Unsupported Olmo3 phase: {phase!r}")
    phase_lit = cast("Literal['main', 'extension']", phase)
    manifest = verify_corpus_manifest(corpus_dir, phase=phase_lit, verify_train=False)
    if manifest.vocab_size != _VOCAB_SIZE or manifest.eod_token_id != _EOD_TOKEN_ID or manifest.seq_len != seq_len:
        raise ValueError(
            f"Corpus manifest mismatch: vocab={manifest.vocab_size}, eod={manifest.eod_token_id}, "
            + f"seq_len={manifest.seq_len} (expected {_VOCAB_SIZE}, {_EOD_TOKEN_ID}, {seq_len})"
        )
    recipe_sha = manifest.train.sha256
    tokenizer_sha = manifest.tokenizer_sha256
    dev_tokens = manifest.dev.num_tokens
    dev_utf8_bytes = manifest.dev.num_utf8_bytes
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)
    reader = StridedBlockReader(corpus_dir, load_block_manifest(corpus_dir / manifest.train.filename))

    seed_all(42)
    raw_model = _build_olmo3_model(attn_implementation="sdpa", use_yarn_4x=use_yarn_4x).to(dev)
    n_params = sum(p.numel() for p in raw_model.parameters())
    opt = _build_olmo3_muon_optimizer(raw_model, lr=peak_lr)
    trainable = [p for p in raw_model.parameters() if p.requires_grad]

    same_phase_meta: dict[str, object] = {
        "phase": phase,
        "use_yarn_4x": use_yarn_4x,
        "seq_len": seq_len,
        "microbatch_size": microbatch,
        "grad_accum_steps": grad_accum,
        "warmup_steps": warmup_steps,
        "cooldown_start_step": cd_start,
        "cooldown_steps": cd_steps,
    }
    global_step = 0
    tokens_seen = 0
    data_cursor = 0
    parent_checkpoint = init_resume_rel if reset_cursor else None
    parent_checkpoint_sha256 = expected_parent_sha
    history: list[dict[str, object]] = []
    if resume_rel is not None:
        resume_path = Path(mt.REMOTE_RUNS_MOUNT) / resume_rel
        loaded_sha = sha256_file(resume_path)
        ckpt = cast("dict[str, object]", torch.load(resume_path, map_location="cpu", weights_only=True))
        if str(ckpt.get("tokenizer_sha256", "")) != tokenizer_sha:
            raise ValueError("Olmo3 resume checkpoint tokenizer_sha256 mismatch")
        if str(ckpt.get("recipe_sha256", "")) != recipe_sha:
            raise ValueError("Olmo3 resume checkpoint recipe_sha256 mismatch")
        if abs(float(cast("float", ckpt.get("peak_lr", peak_lr))) - peak_lr) > 1e-12:
            raise ValueError(f"Olmo3 resume peak_lr mismatch: {ckpt.get('peak_lr')} != {peak_lr}")
        if reset_cursor:
            parent_checkpoint = resume_rel
            parent_checkpoint_sha256 = loaded_sha
        else:
            _validate_same_phase_checkpoint(
                ckpt, expected_meta=same_phase_meta, expected_parent_sha=expected_parent_sha
            )
            parent_checkpoint = cast("str | None", ckpt.get("parent_checkpoint"))
            parent_checkpoint_sha256 = cast("str | None", ckpt.get("parent_checkpoint_sha256"))
        _ = raw_model.load_state_dict(cast("dict[str, Tensor]", ckpt["model_state"]))
        opt.load_state_dict(cast("dict[str, object]", ckpt["optimizer_state"]))
        global_step = int(cast("int", ckpt["global_step"]))
        tokens_seen = int(cast("int", ckpt["tokens_seen"]))
        data_cursor = 0 if reset_cursor else int(cast("int", ckpt["data_cursor"]))
        history = list(cast("list[dict[str, object]]", ckpt.get("history", [])))

    if global_step >= target_steps:
        prev = out_dir / "segment_result.json"
        if prev.is_file():
            prev_res = cast("dict[str, object]", json.loads(prev.read_text(encoding="utf-8")))
            if (
                int(cast("int", prev_res.get("end_step", -1))) == global_step
                and bool(prev_res.get("use_yarn_4x")) == use_yarn_4x
                and str(prev_res.get("phase", "")) == phase
            ):
                return prev_res
            raise RuntimeError(
                "Existing segment_result.json does not match resumed step/config "
                + f"(end_step={prev_res.get('end_step')} vs {global_step}, phase={prev_res.get('phase')!r} vs {phase!r}, "
                + f"use_yarn_4x={prev_res.get('use_yarn_4x')} vs {use_yarn_4x})"
            )
        raise RuntimeError(f"Step {global_step} >= target_steps {target_steps} with no prior segment_result.json")

    compiled = cast("nn.Module", torch.compile(raw_model))
    eod_check = (
        _verify_olmo3_eod_isolation(raw_model, dev, seq_len, compiled_model=compiled) if verify_eod else None
    )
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

    clipped_steps_t = torch.zeros((), device=dev, dtype=torch.long)
    max_gn_t = torch.zeros((), device=dev, dtype=torch.float32)
    nonfinite_t = torch.zeros((), device=dev, dtype=torch.bool)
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
        if xb_full.shape != (microbatch * grad_accum, seq_len):
            raise ValueError(f"Batch shape {tuple(xb_full.shape)} != {(microbatch * grad_accum, seq_len)}")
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
        clipped_steps_t += (gn_t > 1.0).to(torch.long)
        max_gn_t = torch.maximum(max_gn_t, gn_t.float())
        nonfinite_t |= (~torch.isfinite(loss_acc)) | (~torch.isfinite(gn_t))
        global_step = step
        tokens_seen += toks_per_step
        steps_since_eval += 1

        if step == 1 or step % eval_every == 0 or step == end_target:
            train_loss = float(loss_acc.item())
            gn = float(gn_t.item())
            if bool(nonfinite_t.item()) or not math.isfinite(train_loss) or not math.isfinite(gn):
                raise RuntimeError(f"Non-finite Olmo3 state at step {step}: loss={train_loss}, gn={gn}")
            clips_iv = int(clipped_steps_t.item())
            max_gn_iv = float(max_gn_t.item())
            _ = clipped_steps_t.zero_()
            _ = max_gn_t.zero_()
            # Match ARO's exact 524,288-token packed DEV evaluation budget (`eval_batches * grad_accum`).
            dev_nll = _eval_dev_nll(
                raw_model,
                dev_data,
                dev=dev,
                n_batches=eval_batches * grad_accum,
                batch_size=microbatch,
                seq_len=seq_len,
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
                    "max_grad_norm_interval": max_gn_iv,
                    "clipped_steps_interval": clips_iv,
                    "tokens_per_sec": tps,
                }
            )
            steps_since_eval = 0
            last_eval_t = time.perf_counter()

    elapsed = max(1e-6, time.perf_counter() - t0)
    raw_state = cast("dict[str, Tensor]", raw_model.state_dict())
    cpu_state = {k: v.detach().cpu() for k, v in raw_state.items()}
    ckpt_payload: dict[str, object] = {
        "model_kind": "olmo3",
        "transformers_version": _PINNED_TRANSFORMERS,
        "tokenizer_sha256": tokenizer_sha,
        "recipe_sha256": recipe_sha,
        **same_phase_meta,
        "parent_checkpoint": parent_checkpoint,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "model_state": cpu_state,
        "optimizer_state": opt.state_dict(),
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "data_cursor": data_cursor,
        "peak_lr": peak_lr,
        "history": history,
    }
    write_checkpoint(out_dir / "resume_latest.pt", ckpt_payload)
    write_checkpoint(
        out_dir / f"step_{global_step:06d}.pt",
        {
            "model_kind": "olmo3",
            "transformers_version": _PINNED_TRANSFORMERS,
            "tokenizer_sha256": tokenizer_sha,
            "recipe_sha256": recipe_sha,
            **same_phase_meta,
            "parent_checkpoint": parent_checkpoint,
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "model_state": cpu_state,
            "step": global_step,
        },
    )
    result: dict[str, object] = {
        "run_name": run_name,
        "phase": phase,
        "model_kind": "olmo3",
        "transformers_version": _PINNED_TRANSFORMERS,
        "use_yarn_4x": use_yarn_4x,
        "parent_checkpoint": parent_checkpoint,
        "parent_checkpoint_sha256": parent_checkpoint_sha256,
        "eod_check": eod_check,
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
    _ = atomic_write_json(out_dir / "segment_result.json", result)
    _runs_vol.commit()
    return result


@final
class _Olmo3LogitsAdapter(nn.Module):
    """Thin adapter returning raw FP32 logits so `public_eval.py` applies `log_softmax` once."""

    outputs_log_probs: bool = False
    witness_layer: nn.Module | None = None

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @override
    def forward(self, token_ids: Tensor) -> Tensor:
        attn_mask, pos_ids = _build_doc_masks_and_positions(token_ids)
        out = cast(
            "_Olmo3Output",
            self.inner(input_ids=token_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False),
        )
        return out.logits.float()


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
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def eval_olmo3_public(  # noqa: PLR0914
    checkpoint_rel: str, tokenizer_rel: str, run_id: str, *, save_predictions: bool = False
) -> dict[str, object]:
    """Score an `Olmo3ForCausalLM` checkpoint on all 8 `public_eval.py` benchmarks in strict FP32."""
    from aro.train import public_eval as pe  # noqa: PLC0415

    t0 = time.monotonic()
    _runs_vol.reload()
    dev = torch.device("cuda")
    ckpt_path = Path(mt.REMOTE_RUNS_MOUNT) / checkpoint_rel
    with ckpt_path.open("rb") as fh:
        ckpt_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        _ = fh.seek(0)
        ckpt = cast("dict[str, object]", torch.load(fh, map_location="cpu", weights_only=True))
    use_yarn_4x = bool(ckpt.get("use_yarn_4x"))
    raw_state = cast("dict[str, Tensor]", ckpt["model_state"])
    for name, tensor in raw_state.items():
        if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Non-FP32 or non-finite stored Olmo3 weight before load: {name} ({tensor.dtype})")
    tok, tok_sha = pe._load_verified_tokenizer(tokenizer_rel, _VOCAB_SIZE)  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    ckpt_tok_sha = str(ckpt.get("tokenizer_sha256", ""))
    if not ckpt_tok_sha or ckpt_tok_sha != tok_sha:
        raise ValueError(
            f"Olmo3 eval tokenizer SHA mismatch: checkpoint={ckpt_tok_sha!r} != tokenizer={tok_sha!r}"
        )
    inner = _build_olmo3_model(attn_implementation="sdpa", use_yarn_4x=use_yarn_4x).to(dev, dtype=torch.float32)
    _ = inner.load_state_dict(raw_state, strict=True)
    for name, tensor in cast("dict[str, Tensor]", inner.state_dict()).items():
        if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Non-FP32 or non-finite loaded Olmo3 weight: {name}")
    _ = inner.eval()
    adapter = cast("AROLanguageModel", cast("object", _Olmo3LogitsAdapter(inner)))

    results: dict[str, object] = {}
    task_shas: dict[str, str] = {}
    all_preds: list[dict[str, object]] | None = [] if save_predictions else None
    with highest_precision_scope(), torch.autocast("cuda", enabled=False), torch.no_grad():
        for task in pe.DEFAULT_TASKS:
            t_task = time.monotonic()
            items, sha = pe._load_or_cache_task(task, pe.CACHE_DIR)  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
            task_shas[task] = sha
            res = pe._score_single_task(adapter, tok, task, items, predictions_out=all_preds)  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
            res["elapsed_s"] = round(time.monotonic() - t_task, 2)
            results[task] = res
    _runs_vol.commit()
    report: dict[str, object] = {
        "ok": True,
        "run_id": run_id,
        "model_kind": "olmo3",
        "transformers_version": _PINNED_TRANSFORMERS,
        "use_yarn_4x": use_yarn_4x,
        "device": torch.cuda.get_device_name(dev),
        "checkpoint": checkpoint_rel,
        "checkpoint_sha256": ckpt_sha,
        "tokenizer": tokenizer_rel,
        "tokenizer_sha256": tok_sha,
        "task_shas": task_shas,
        "results": results,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if all_preds is not None:
        report["predictions_jsonl_gz"] = pe.encode_predictions_jsonl_gz(all_preds)
    return report


def _run_smoke(corpus_subdir: str) -> None:
    """Verify exact EOD isolation (L=512 & L=2048), BF16 compile, resume, and extension memory."""
    main_cfg: dict[str, object] = {
        "run_name": "olmo3_smoke_v4_main",
        "corpus_subdir": corpus_subdir,
        "phase": "main",
        "target_steps": 16,
        "segment_steps": 16,
        "microbatch_size": 64,
        "grad_accum_steps": 2,
        "seq_len": 512,
        "peak_lr": 3e-3,
        "warmup_steps": 4,
        "eval_every": 8,
        "eval_batches": 2,
        "verify_eod": True,
    }
    r1 = run_olmo3_segment.remote(main_cfg)
    _ = sys.stdout.write(f"[olmo3/smoke/main] {json.dumps({k: v for k, v in r1.items() if k != 'history'})}\n")
    ext_cfg: dict[str, object] = {
        "run_name": "olmo3_smoke_v4_ext",
        "corpus_subdir": corpus_subdir,
        "phase": "extension",
        "target_steps": 20,
        "segment_steps": 4,
        "microbatch_size": 16,
        "grad_accum_steps": 2,
        "seq_len": 2048,
        "peak_lr": 3e-3,
        "warmup_steps": 4,
        "cooldown_start_step": 16,
        "cooldown_steps": 4,
        "eval_every": 4,
        "eval_batches": 2,
        "resume_from": "olmo3_smoke_v4_main/resume_latest.pt",
        "reset_data_cursor": True,
        "verify_eod": True,
    }
    r2 = run_olmo3_segment.remote(ext_cfg)
    _ = sys.stdout.write(f"[olmo3/smoke/ext] {json.dumps({k: v for k, v in r2.items() if k != 'history'})}\n")
    yarn_cfg: dict[str, object] = {
        **ext_cfg,
        "run_name": "olmo3_smoke_v4_ext_yarn4x",
        "use_yarn_4x": True,
    }
    r3 = run_olmo3_segment.remote(yarn_cfg)
    _ = sys.stdout.write(f"[olmo3/smoke/ext_yarn4x] {json.dumps({k: v for k, v in r3.items() if k != 'history'})}\n")


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0914, PLR0915
    *,
    run_name: str = "olmo3_sota_150m_3b_v4",
    corpus_subdir: str = "scaling_v4/sota_v4_21b",
    peak_lr: float = 3e-3,
    lr_sweep: str = "",
    pilot_steps: int = 2000,
    eval_checkpoint: str = "",
    eval_run_id: str = "",
    save_predictions: bool = False,
    use_yarn_4x: bool = False,
    extension_only: bool = False,
    smoke: bool = False,
    fresh: bool = False,
) -> None:
    """Run Olmo3 smoke qualification, LR pilot, matched 3.0B training, or strict-FP32 public eval."""
    if smoke:
        _run_smoke(corpus_subdir)
        return
    if eval_checkpoint:
        rid = eval_run_id or f"{run_name}_eval"
        rep = eval_olmo3_public.remote(
            eval_checkpoint, f"{corpus_subdir}/tokenizer.json", rid, save_predictions=save_predictions
        )
        out_dir = Path("results/public_evals") / rid
        out_dir.mkdir(parents=True, exist_ok=True)
        preds_gz = rep.pop("predictions_jsonl_gz", None)
        if isinstance(preds_gz, bytes):
            _ = (out_dir / "predictions.jsonl.gz").write_bytes(preds_gz)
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
            hist = cast("list[dict[str, object]]", res.get("history", []))
            max_gn = max((float(cast("float", x.get("max_grad_norm_interval", 0.0))) for x in hist), default=0.0)
            clips = sum(int(cast("int", x.get("clipped_steps_interval", 0))) for x in hist)
            row: dict[str, object] = {
                "peak_lr": lr,
                "num_params": res["num_params"],
                "dev_nll": res["final_dev_nll"],
                "dev_bpb": res["final_dev_bpb"],
                "max_grad_norm": round(max_gn, 4),
                "clipped_steps": clips,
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
    ext_run = f"{run_name}_ext_yarn4x" if use_yarn_4x else f"{run_name}_ext"
    eval_rid = f"{run_name}_3b_cooled_yarn4x" if use_yarn_4x else f"{run_name}_3b_cooled"
    phases: list[tuple[str, str, int, int, int, int, int | None, int, str | None, bool, bool]] = []
    if not extension_only:
        phases.append(("main", main_run, _MAIN_STEPS, 512, 64, 2, None, 0, None, False, False))
    phases.append(
        (
            "extension",
            ext_run,
            _MAIN_STEPS + _EXT_STEPS,
            2048,
            16,
            2,
            _MAIN_STEPS,
            _EXT_STEPS,
            f"{main_run}/resume_latest.pt",
            True,
            use_yarn_4x,
        )
    )
    for phase, p_run, target, seq_len, mb, ga, cd_s, cd_len, init_res, reset_c, yarn_flag in phases:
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
                "use_yarn_4x": yarn_flag,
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

    rep = eval_olmo3_public.remote(
        f"{ext_run}/step_{_MAIN_STEPS + _EXT_STEPS:06d}.pt",
        f"{corpus_subdir}/tokenizer.json",
        eval_rid,
    )
    out_dir = Path("results/public_evals") / eval_rid
    out_dir.mkdir(parents=True, exist_ok=True)
    _ = (out_dir / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    _ = sys.stdout.write(f"[olmo3] COMPLETE -> {out_dir / 'report.json'}\n")
