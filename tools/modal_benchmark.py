"""Durable, parallel pinned-GPU H100/H200 benchmarking & parity harness for ARO.

Runs exact parity, EOD zero-leakage, Sim(N) invariance, CUDA Graph replay, 65k readout
stress testing, and kernel-level CUDA profiler breakdowns across parallel Modal GPU shards.

Usage:
  uv run modal run tools/modal_benchmark.py
  uv run modal run tools/modal_benchmark.py --pilots c6,c8 --lengths 512,2048
  uv run modal run tools/modal_benchmark.py --corpus-subdir scaling_v5/sota_v5_21b/b01
  uv run modal run tools/modal_benchmark.py --baseline tmp/benchmark_reports/prev/report.json
  uv run modal run tools/modal_benchmark.py --gpu H200! --no-parallel
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import modal
import torch
from torch.utils import checkpoint as _ckpt_mod

from aro.data.scaling_corpus import verify_corpus_manifest
from aro.geometry import alg_gap_nll, build_emergent_spatial_frame, frame_role_axes
from aro.kernels import (
    aro_runtime_mode,
    fast_hopper_enabled,
    fast_hopper_mode,
    get_triton_launch_counts,
    hopper_fp8_mode,
    panel_vocab_nll,
    reset_triton_launch_counts,
    triton_kernels_available,
)
from aro.models.aro_lm import AROLanguageModel
from aro.nn_utils import (
    ModelOptimizerConfig,
    adamw_is_fused,
    backward_loss,
    build_model_optimizer,
    clip_and_step_optimizer,
    configure_highest_precision,
    seed_all,
)
from aro.train import modal_train as mt
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    PRESET_TO_ARCH_SCHED,
    build_717m_aro_cfg,
)
from aro.train.train_lm import (
    CudaGraphStepRunner,
    StridedBlockReader,
    load_block_manifest,
    load_token_tensor,
    measure_lm_sim_invariance,
    next_strided_packed_batch,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from aro.kernels import FP8Mode
    from aro.models.aro_lm import AROLMConfig
    from aro.train.sota_717m import Arch717MName

_DEFAULT_OUT = "tmp/benchmark_reports/h100_717m_v5/report.json"
_DEFAULT_VOCAB = 49152
_H100_BF16_PEAK_TFLOPS = 989.0

# Production 717M Arm C pilot qualification shards (q=16,384, L=512 & L=2048, GA=4 & GA=8 for ALL 3 arms).
_DEFAULT_PILOT_SHARDS: tuple[tuple[str, int, tuple[int, ...]], ...] = (
    ("717m_pilot_c6", 65_536, (512, 2048)),
    ("717m_pilot_c8", 65_536, (512, 2048)),
    ("717m_pilot_14l", 65_536, (512, 2048)),
    ("717m_pilot_c6", 131_072, (512, 2048)),
    ("717m_pilot_c8", 131_072, (512, 2048)),
    ("717m_pilot_14l", 131_072, (512, 2048)),
)
_PILOT_TO_ARCH: dict[str, Arch717MName] = {
    **{name: name for name in ARCH_717M_SPECS},
    **{preset: arch for preset, (arch, sched) in PRESET_TO_ARCH_SCHED.items() if sched == "pilot"},
}

app = modal.App("aro-gpu-benchmark")
_image = mt.build_modal_image()
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False)


def _pilot_cfg(pilot_name: str, length: int, vocab: int, eod: int) -> AROLMConfig:
    """Build the exact production 717M architecture shared with `modal_train_sota.py`."""
    if pilot_name not in _PILOT_TO_ARCH:
        raise ValueError(
            f"Unknown 717M pilot {pilot_name!r}; expected one of {sorted(_PILOT_TO_ARCH)}"
        )
    arch = ARCH_717M_SPECS[_PILOT_TO_ARCH[pilot_name]]
    return build_717m_aro_cfg(arch, vocab_size=vocab, eod_token_id=eod, max_seq_len=max(2048, length))


def _load_data(
    corpus_subdir: str, vocab: int, *, phase: str = "main"
) -> tuple[torch.Tensor | StridedBlockReader, int]:
    if corpus_subdir:
        root = Path(mt.REMOTE_DATA_MOUNT) / corpus_subdir
        is_sharded = (root / "main" / "blocks.json").is_file() or (root / "blocks.json").is_file()
        resolved_phase: Literal["auto", "main", "extension", "long_extension"] = (
            cast("Literal['main', 'extension', 'long_extension']", phase)
            if is_sharded and phase in {"main", "extension", "long_extension"}
            else "auto"
        )
        require_v5 = corpus_subdir.startswith("scaling_v5/") or vocab == 49_152
        manifest = verify_corpus_manifest(
            root,
            phase=resolved_phase,
            require_schema="sota_v5" if require_v5 else "any",
        )
        if manifest.vocab_size != vocab or not 0 <= manifest.eod_token_id < vocab:
            raise ValueError(f"Expected a V={vocab} packed corpus and valid EOD ID")
        if manifest.sharded:
            # Use the exact shared production `StridedBlockReader` so GA4/GA8 reads match production bit-for-bit (`P1-J`)!
            block_manifest = load_block_manifest(root / manifest.train.filename)
            return StridedBlockReader(root, block_manifest), manifest.eod_token_id
        data_path = root / manifest.train.filename
        return load_token_tensor(data_path, token_dtype=manifest.token_dtype), manifest.eod_token_id
    gen = torch.Generator().manual_seed(43)
    ids = torch.randint(1, vocab, (2**24,), generator=gen)
    ids[96::97] = 0
    return ids, 0


def _available_benchmark_steps(
    data: torch.Tensor | StridedBlockReader,
    batch: int,
) -> int | None:
    """Return total unique production steps available in a finite `StridedBlockReader`, else `None`."""
    if not isinstance(data, StridedBlockReader):
        return None
    streams = data.manifest.blocks[0].streams
    if batch % streams != 0:
        raise ValueError(f"Batch {batch} must be divisible by block streams {streams}")
    reads = batch // streams
    total_usable = sum(b.usable_updates for b in data.manifest.blocks)
    avail = total_usable // reads
    if avail <= 0:
        raise ValueError(f"Corpus has {total_usable} usable updates, fewer than reads_per_step={reads}")
    return avail


def _read_benchmark_batch(  # noqa: PLR0913
    data: torch.Tensor | StridedBlockReader,
    step_idx: int,
    batch: int,
    length: int,
    *,
    allow_benchmark_wrap: bool = False,
    unique_avail: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read one production-identical `(xb, yb)` batch (concatenating consecutive 65k updates for GA8).

    Production training (`StridedBlockReader`) NEVER wraps; benchmark timing loops may opt into
    explicit step-boundary modulo repetition (`allow_benchmark_wrap=True`) against finite smoke
    releases while reporting exact wrap counts (`P0-8`).
    """
    if isinstance(data, StridedBlockReader):
        blk_seq_len = int(data.manifest.blocks[0].seq_len)
        if blk_seq_len != length:
            raise ValueError(
                f"Requested benchmark seq_len={length} does not match corpus phase block seq_len={blk_seq_len}"
            )
        streams = data.manifest.blocks[0].streams
        if batch % streams != 0:
            raise ValueError(f"Batch {batch} must be divisible by block streams {streams}")
        reads = batch // streams
        eff_step = step_idx
        if allow_benchmark_wrap:
            avail = _available_benchmark_steps(data, batch) if unique_avail is None else unique_avail
            assert avail is not None  # noqa: S101
            eff_step = step_idx % avail
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        cursor = eff_step * reads
        for j in range(reads):
            xb_u, yb_u = data.batch(cursor + j)
            xs.append(xb_u)
            ys.append(yb_u)
        xb_out = xs[0] if reads == 1 else torch.cat(xs, dim=0)
        yb_out = ys[0] if reads == 1 else torch.cat(ys, dim=0)
        if tuple(xb_out.shape) != (batch, length) or tuple(yb_out.shape) != (batch, length):
            raise RuntimeError(
                f"Benchmark batch shape mismatch: expected ({batch}, {length}), got {tuple(xb_out.shape)}"
            )
        return xb_out, yb_out
    xb, yb, _ = next_strided_packed_batch(data, step_idx, batch, length)
    return xb, yb


def _isolation(model: AROLanguageModel, ids: torch.Tensor, vocab: int) -> dict[str, float]:  # noqa: PLR0914
    """Verify exact 0.0 suffix probability delta and prefix activation gradient across EOD."""
    cut = ids.shape[1] // 2
    other = ids.clone()
    other[:, :cut] = (ids[:, :cut] + 1) % vocab
    with torch.no_grad():
        a = model.forward_pure_probs(ids)[:, cut:]
        b = model.forward_pure_probs(other)[:, cut:]
        error = float((a - b).abs().max().item())
    frame = build_emergent_spatial_frame(model.token_emb, model.frame_contrasts)
    x = model.token_emb[ids]
    s = model.encode_initial_scalars(x, frame)
    roles = frame_role_axes(frame, model.cfg.num_channels)
    starts = model._document_starts(ids)  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    x0, s0 = x, s
    expected = torch.bfloat16 if fast_hopper_enabled() else torch.float32
    use_layer_ckpt = ids.shape[1] >= 2048 and not fast_hopper_enabled()
    for layer in model.aro_layers:
        if use_layer_ckpt:
            layer_fwd = layer.forward

            def _run_layer(
                lx: torch.Tensor,
                ls: torch.Tensor,
                *,
                _fwd: Callable[..., tuple[torch.Tensor, torch.Tensor]] = layer_fwd,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return _fwd(lx, ls, ref_scale=frame.vocab_scale, frame_axes=roles, starts=starts)

            ckpt_fn = cast("Callable[..., tuple[torch.Tensor, torch.Tensor]]", _ckpt_mod.checkpoint)
            x, s = ckpt_fn(_run_layer, x, s, use_reentrant=False)
        else:
            x, s = layer.forward(
                x, s, ref_scale=frame.vocab_scale, frame_axes=roles, starts=starts
            )
        if x.dtype != torch.float32 or s.dtype != expected:
            raise RuntimeError("Unexpected spatial or scalar residual precision")
    pts = model.readout.forward(x, s, frame, starts)
    gx, gs = torch.autograd.grad(pts[:, cut:].square().sum(), (x0, s0))
    leak = float(torch.maximum(gx[:, :cut].abs().max(), gs[:, :cut].abs().max()).item())
    return {"max_prob_delta": error, "max_prefix_gradient": leak}


def _readout_check(vocab: int, *, width: int = 768) -> dict[str, float]:  # noqa: PLR0914
    """Verify all five panel readout derivatives at production `CN` widths (768 and 1024)."""
    seed_all(271)
    x = torch.randn(33, width, device="cuda", requires_grad=True)
    e = torch.randn(vocab, width, device="cuda", requires_grad=True)
    norms = e.detach().square().sum(1).requires_grad_()
    den = torch.tensor(1024.0, device="cuda", requires_grad=True)
    gamma = torch.tensor(16.0, device="cuda", requires_grad=True)
    target = torch.randint(vocab, (33,), device="cuda")
    inputs = (x, e, norms, den, gamma)
    dist = (x.square().sum(1, keepdim=True) + norms - 2 * (x @ e.t())).clamp_min(0)
    ref = alg_gap_nll(dist / den, target, gamma, log2_power=7)
    expected = torch.autograd.grad(ref, inputs)
    xb, eb = x.detach().bfloat16().float(), e.detach().bfloat16().float()
    dot = (xb @ eb.T).requires_grad_()
    p2 = x.detach().square().sum(1, keepdim=True).requires_grad_()
    raw = p2 + norms - 2 * dot
    oracle = alg_gap_nll(raw.clamp_min(0) / den, target, gamma, log2_power=7)
    dg, dp, dn, ds, gg = torch.autograd.grad(oracle, (dot, p2, norms, den, gamma))
    g = dg.bfloat16().float()
    rounded = (g @ eb + 2 * dp * x.detach(), g.T @ xb, dn, ds, gg)
    with fast_hopper_mode():
        loss = panel_vocab_nll(
            x,
            e,
            norms,
            den,
            targets=target,
            gamma=gamma,
            log2_power=7,
        )
        actual = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(loss, oracle, atol=2e-5, rtol=2e-6)
    torch.testing.assert_close(loss, ref, atol=0.002, rtol=0)
    errors: dict[str, float] = {}
    for key, a, b, cast_ref in zip(
        ("points", "vocab", "norms", "scale", "gamma"),
        actual,
        expected,
        rounded,
        strict=True,
    ):
        torch.testing.assert_close(a, cast_ref, atol=2e-6, rtol=0.009)
        if not (a - b).square().sum() <= 0.03**2 * b.square().sum():
            raise RuntimeError(f"Readout gradient drift in {key}")
        errors[key] = float((a - b).abs().max().item())
    return errors


def _readout_stress(vocab: int) -> dict[str, float]:
    """Stress-test 65,536-row Arm C (C*N=768) panel readout under CUDA Graph replay."""
    rows = 65536
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(rows, 768, device="cuda", requires_grad=True)
    e = torch.randn(vocab, 768, device="cuda", requires_grad=True)
    y = torch.randint(vocab, (rows,), device="cuda")
    gamma = torch.tensor(16.0, device="cuda", requires_grad=True)

    def run() -> torch.Tensor:
        x.grad = e.grad = gamma.grad = None
        norms = e.square().sum(1)
        loss = panel_vocab_nll(
            x,
            e,
            norms,
            2 * norms.mean(),
            targets=y,
            gamma=gamma,
            log2_power=7,
        )
        backward_loss(loss)
        return loss

    with fast_hopper_mode():
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _ = run()
            _ = run()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss = run()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            graph.replay()
        end.record()
        end.synchronize()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite 65k readout loss")
        return {
            "rows": rows,
            "forward_backward_ms": start.elapsed_time(end) / 5,
            "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
        }


class _Kernel(Protocol):
    key: str
    count: int
    self_device_time_total: float


def _profile(
    step: Callable[[int], torch.Tensor], start: int, ms: float
) -> tuple[list[dict[str, object]], float, float]:
    repeats = 5
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for i in range(start, start + repeats):
            _ = step(i)
        torch.cuda.synchronize()
    rows = list(cast("Iterable[_Kernel]", prof.key_averages()))
    readout_ms = sum(
        row.self_device_time_total
        for row in rows
        if row.key.startswith(("_readout_mm_", "_vocab_alg_gap_nll_"))
    ) / (1000 * repeats)
    attention_ms = sum(
        row.self_device_time_total
        for row in rows
        if row.key.startswith(
            (
                "_hopper_gram_",
                "_hopper_rows_",
                "_hopper_apply_",
                "_hopper_bipolar_",
                "_flash_",
                "_tiled_",
            )
        )
    ) / (1000 * repeats)
    return (
        [
            {
                "name": row.key,
                "calls": row.count / repeats,
                "ms": round(row.self_device_time_total / (1000 * repeats), 4),
                "pct": round(row.self_device_time_total / (10 * repeats * ms), 2),
            }
            for row in sorted(
                rows, key=lambda r: r.self_device_time_total, reverse=True
            )
            if row.self_device_time_total > 0
        ],
        round(attention_ms, 4),
        round(readout_ms, 4),
    )


def _parity(  # noqa: PLR0914
    model: AROLanguageModel,
    xb: torch.Tensor,
    yb: torch.Tensor,
    *,
    fp8: FP8Mode = "off",
) -> dict[str, object]:
    """Compare strict vs fast_hopper loss, gradients, EOD isolation, and Sim(N) invariance."""
    xb = xb.clone()
    if model.cfg.eod_token_id is None:
        raise ValueError("EOD required")
    vocab = model.cfg.vocab_size
    xb[:, xb.shape[1] // 2] = model.cfg.eod_token_id
    with aro_runtime_mode("reference"):
        ref = model.forward_loss(xb, yb)
        backward_loss(ref)
        grads = [p.grad for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        strict_eod = _isolation(model, xb, vocab)
        strict_sim = measure_lm_sim_invariance(model, xb)
        _ = model.train()
    with fast_hopper_mode(), hopper_fp8_mode(fp8):
        reset_triton_launch_counts()
        mixed = model.forward_loss(xb, yb)
        backward_loss(mixed)
        counts = get_triton_launch_counts()
        fast_eod = _isolation(model, xb, vocab)
        fast_sim = measure_lm_sim_invariance(model, xb)
        _ = model.train()
    totals = torch.zeros(4, device=xb.device)
    for g, p in zip(grads, model.parameters(), strict=True):
        h = p.grad
        if g is None and h is None:
            continue
        if g is None or h is None:
            raise RuntimeError("Gradient coverage differs between training modes")
        totals += torch.stack(
            [g.square().sum(), h.square().sum(), (g * h).sum(), (g - h).square().sum()]
        )
    model.zero_grad(set_to_none=True)
    a, b, ab, diff = (float(t.item()) for t in totals)
    error = abs(float(ref.item()) - float(mixed.item()))
    relative = math.sqrt(diff / max(a, 1e-30))
    cosine = ab / max(math.sqrt(a * b), 1e-30)
    return {
        "loss_abs_error": error,
        "grad_relative_l2": relative,
        "grad_cosine": cosine,
        "strict_sim_max_error": strict_sim,
        "mixed_sim_max_error": fast_sim,
        "strict_eod": strict_eod,
        "fast_eod": fast_eod,
        "eod_pass": all(v == 0 for v in (*strict_eod.values(), *fast_eod.values())),
        "sim_pass": strict_sim <= 1e-4 and fast_sim <= (0.15 if fp8 != "off" else 0.05),
        "mixed_parity_pass": (
            (relative <= 0.12 and cosine >= 0.992 and error <= 0.02)
            if fp8 != "off"
            else (relative <= 0.03 and cosine >= 0.999 and error <= 0.002)
        ),
        "launches": counts,
    }


def _bench(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    cfg: AROLMConfig,
    data: torch.Tensor | StridedBlockReader,
    batch: int,
    length: int,
    *,
    muon: bool,
    compile_layers: bool = True,
    grad_accum: int = 0,
    fp8: FP8Mode = "off",
) -> dict[str, object]:
    warmup, timed = 20, 100
    torch.compiler.reset()
    _ = gc.collect()
    torch.cuda.empty_cache()
    seed_all(42)
    model = AROLanguageModel(cfg).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    # Match production q=16,384 microbatch (GA=4 at 65,536 tokens, GA=8 at 131,072 tokens).
    accum = grad_accum if grad_accum > 0 else max(1, (batch * length) // 16_384)
    if accum <= 0 or batch % accum != 0:
        raise ValueError(f"grad_accum={accum} must be a positive divisor of batch={batch}")
    micro = batch // accum
    unique_avail = _available_benchmark_steps(data, batch)
    x_full, y_full = _read_benchmark_batch(
        data, 0, batch, length, allow_benchmark_wrap=True, unique_avail=unique_avail
    )
    x, y = x_full[:micro], y_full[:micro]
    torch.cuda.reset_peak_memory_stats()
    parity = _parity(model, x[:1].cuda(), y[:1].cuda(), fp8=fp8)
    parity["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    if not (parity["sim_pass"] and parity["eod_pass"] and parity["mixed_parity_pass"]):
        return {"status": "parity_failed", "parity": parity}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with fast_hopper_mode(), hopper_fp8_mode(fp8):
        opt = build_model_optimizer(
            model,
            ModelOptimizerConfig(
                optimizer_mode="muon_adamw" if muon else "adamw",
                lr=3.0e-3,
                betas=(0.9, 0.95),
                weight_decay=0.05,
                emb_weight_decay=0.0,
            ),
        )
        if compile_layers:
            model.compile_backbone_layers()
        reset_triton_launch_counts()
        with model.packed_qkv_for_capture():
            runner = CudaGraphStepRunner(
                model.forward_loss, opt, (x.cuda(), y.cuda()), grad_accum_steps=accum
            )
        launches = get_triton_launch_counts()
        check_x, check_y = _read_benchmark_batch(
            data, 1, batch, length, allow_benchmark_wrap=True, unique_avail=unique_avail
        )

        def run_batch(xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
            if accum == 1:
                return runner.forward_backward(xb, yb)
            return runner.forward_backward_accum(
                list(zip(torch.split(xb, micro), torch.split(yb, micro), strict=True))
            )

        with torch.no_grad(), model.eager_mode():
            eager = torch.stack(
                [
                    model.forward_loss(mx.cuda(), my.cuda())
                    for mx, my in zip(
                        torch.split(check_x, micro),
                        torch.split(check_y, micro),
                        strict=True,
                    )
                ]
            ).mean()
        replay = run_batch(check_x, check_y)
        replay_error = float((eager - replay).abs().item())
        if not replay_error <= 0.002:
            return {
                "status": "graph_parity_failed",
                "abs_error": replay_error,
                "parity": parity,
            }
        steps_requested = warmup + timed + 10
        wrapped_for_bench = unique_avail is not None and steps_requested > unique_avail
        batches = [
            (xb.contiguous(), yb.contiguous())
            for xb, yb in (
                _read_benchmark_batch(
                    data, i, batch, length, allow_benchmark_wrap=True, unique_avail=unique_avail
                )
                for i in range(steps_requested)
            )
        ]
        history = torch.empty((warmup + timed, 2), device="cuda")
        for i in range(warmup):
            history[(i, 0)] = run_batch(*batches[i])
            history[(i, 1)] = clip_and_step_optimizer(opt, params, 1.0)
        update = torch.cuda.CUDAGraph()
        with torch.cuda.graph(update):
            grad_norm = clip_and_step_optimizer(opt, params, 1.0)

        def step(index: int) -> torch.Tensor:
            loss = run_batch(*batches[index])
            update.replay()
            return loss

        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        last = torch.zeros((), device="cuda")
        start.record()
        for i in range(warmup, warmup + timed):
            last = step(i)
            history[(i, 0)] = last
            history[(i, 1)] = grad_norm
        stop.record()
        stop.synchronize()
        ms = start.elapsed_time(stop) / timed
        rate = 1000 * batch * length / ms
        final_loss = float(last.item())
        if not torch.isfinite(history).all().item() or history[:, 1].min().item() <= 0:
            return {"status": "unhealthy_training", "parity": parity}
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        marks = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(5)
        ]
        for i, (begin, end) in enumerate(marks, warmup + timed):
            _ = run_batch(*batches[i])
            begin.record()
            update.replay()
            end.record()
        torch.cuda.synchronize()
        update_ms = sum(begin.elapsed_time(end) for begin, end in marks) / len(marks)
        kernels, attention_ms, readout_ms = _profile(
            step, warmup + timed + len(marks), ms
        )
        if not launches["geom_block_fwd"] or not launches["geom_block_bwd"]:
            raise RuntimeError("Expected fused geometric channel kernels")
        if not (attention_ms and readout_ms and launches["flash_alg_attn_fwd"] and launches["flash_alg_attn_bwd"]):
            raise RuntimeError("Expected staged attention and panel vocabulary kernels")
        # Verify complete forward+backward launch families for either tiled or staged attention.
        calls = {str(k["name"]): cast("float", k["calls"]) for k in kernels}
        tiled_ok = (
            calls.get("_tiled_flash_fwd_kernel", 0) > 0
            and calls.get("_tiled_flash_bwd_q_kernel", 0) > 0
            and calls.get("_tiled_flash_bwd_k_kernel", 0) > 0
        )
        staged_ok = (
            calls.get("_hopper_rows_tiled_kernel", 0) > 0
            and calls.get("_hopper_gram_kernel", 0) > 0
            and calls.get("_hopper_apply_kernel", 0) > 0
        )
        if not (tiled_ok or staged_ok):
            raise RuntimeError(f"Unexpected attention launches: {tiled_ok=} {staged_ok=}")
        if cfg.eod_token_id is None:
            raise RuntimeError("Expected an EOD marker")
        eods = sum(int((xb == cfg.eod_token_id).sum().item()) for xb, _ in batches)
        if not eods:
            raise ValueError("No EOD markers in the sampled corpus")
    return {
        "status": "ok" if math.isfinite(final_loss) else "nonfinite",
        "n_params": n_params,
        "tok_per_step": batch * length,
        "step_ms": round(ms, 3),
        "clip_and_optimizer_ms": round(update_ms, 3),
        "tok_per_s": round(rate, 1),
        "tflops_6p": round(6 * n_params * rate / 1e12, 2),
        "mfu_6p_pct": round(600 * n_params * rate / (_H100_BF16_PEAK_TFLOPS * 1e12), 2),
        "peak_alloc_gb": round(peak / 1024**3, 2),
        "peak_reserved_gb": round(reserved / 1024**3, 2),
        "final_loss": final_loss,
        "loss_and_preclip_norm": [
            [float(loss), float(norm)] for loss, norm in history.cpu()
        ],
        "microbatch_size": micro,
        "grad_accum_steps": accum,
        "parity": parity,
        "benchmark_batch_wrapping": {
            "unique_steps_available": unique_avail,
            "steps_requested": steps_requested,
            "wrapped_for_benchmark": wrapped_for_bench,
        },
        "capture_launches": launches,
        "graph_replay_loss_abs_error": replay_error,
        "fused_adamw": adamw_is_fused(opt),
        "attention_kernels_ms": attention_ms,
        "eods_per_step": eods / len(batches),
        "readout_kernels_ms": readout_ms,
        "forward_backward_ms": round(ms - update_ms, 3),
        "kernels": kernels,
    }


def _run_shard_configs(  # noqa: PLR0914
    shard: dict[str, object],
    corpus_subdir: str,
    vocab: int,
) -> tuple[list[dict[str, object]], int]:
    pilot = str(shard["pilot"])
    tokens = int(cast("int", shard["tokens"]))
    lengths = tuple(cast("list[int]", shard["lengths"]))
    muon_only = bool(shard.get("muon_only", True))
    compile_layers = bool(shard.get("compile_layers", True))
    grad_accum = int(cast("int", shard.get("grad_accum", 0)))
    fp8 = cast("FP8Mode", shard.get("fp8", "off"))
    muon_modes = (True,) if muon_only else (False, True)
    cached: dict[str, tuple[torch.Tensor | StridedBlockReader, int]] = {}
    results: list[dict[str, object]] = []
    last_eod = 0
    for length in lengths:
        phase = "long_extension" if length >= 8192 else ("extension" if length >= 2048 else "main")
        if phase not in cached:
            cached[phase] = _load_data(corpus_subdir, vocab, phase=phase)
        train_data, eod = cached[phase]
        last_eod = eod
        batch = tokens // length
        cfg = _pilot_cfg(pilot, length, vocab, eod)
        for muon in muon_modes:
            comp_tag = "" if compile_layers else "_nocompile"
            ga_tag = f"_ga{grad_accum}" if grad_accum > 0 else f"_ga{max(1, tokens // 16_384)}"
            fp8_tag = f"_fp8{fp8}" if fp8 != "off" else ""
            name = f"{pilot}_L{length}_B{batch}{ga_tag}{comp_tag}{fp8_tag}_{'muon' if muon else 'adamw'}"
            result: dict[str, object]
            try:
                result = _bench(
                    cfg,
                    train_data,
                    batch,
                    length,
                    muon=muon,
                    compile_layers=compile_layers,
                    grad_accum=grad_accum,
                    fp8=fp8,
                )
            except torch.OutOfMemoryError as exc:
                result = {"status": "oom", "error": str(exc)}
            result.update(
                name=name,
                pilot=pilot,
                batch_size=batch,
                seq_len=length,
                compile_layers=compile_layers,
                fp8=fp8,
            )
            _ = sys.stdout.write(json.dumps(result) + "\n")
            _ = sys.stdout.flush()
            results.append(result)
    return results, last_eod


@app.function(
    image=_image,
    gpu="H100!",
    cpu=4.0,
    memory=24576,
    timeout=3600,
    max_containers=8,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def run_benchmark_shard(shard: dict[str, object]) -> dict[str, object]:
    """Run one 717M pilot qualification shard on a dedicated single-use pinned GPU."""
    t0 = time.perf_counter()
    if not torch.cuda.is_available() or not triton_kernels_available():
        raise RuntimeError("CUDA and Triton required")
    configure_highest_precision()
    dev_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.mem_get_info()[1] / 1024**3
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError(f"Expected Hopper SM90 GPU, got {dev_name}")
    vocab = int(cast("int", shard["vocab"]))
    corpus_subdir = str(shard["corpus_subdir"])
    run_checks = bool(shard["run_readout_checks"])
    errors = (
        {"cn768": _readout_check(vocab, width=768), "cn1024": _readout_check(vocab, width=1024)}
        if run_checks
        else None
    )
    stress = _readout_stress(vocab) if run_checks else None
    results, eod = _run_shard_configs(shard, corpus_subdir, vocab)
    return {
        "gpu": dev_name,
        "eod_token_id": eod,
        "readout_max_abs_grad_error": errors,
        "readout_65k": stress,
        "total_vram_gb": round(total_vram_gb, 2),
        "torch_version": torch.__version__,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())


def _resolve_shards(
    pilots_csv: str, lengths_csv: str
) -> tuple[tuple[str, int, tuple[int, ...]], ...]:
    allowed = {p.strip() for p in pilots_csv.split(",") if p.strip()} if pilots_csv else None
    override_lengths = _parse_int_csv(lengths_csv) if lengths_csv else None
    shards: list[tuple[str, int, tuple[int, ...]]] = []
    for pilot, tokens, default_lengths in _DEFAULT_PILOT_SHARDS:
        if allowed is not None and pilot not in allowed and _PILOT_TO_ARCH.get(pilot, "") not in allowed:
            continue
        lengths = override_lengths if override_lengths is not None else default_lengths
        shards.append((pilot, tokens, lengths))
    if not shards:
        raise ValueError(
            f"No 717M benchmark shards matched pilots={pilots_csv!r}; "
            + f"expected subset of {sorted(_PILOT_TO_ARCH)}"
        )
    return tuple(shards)


@app.local_entrypoint()
def main(  # noqa: PLR0913
    *,
    gpu: str = "H100!",
    vocab: int = _DEFAULT_VOCAB,
    pilots: str = "",
    lengths: str = "",
    corpus_subdir: str = "",
    baseline: str = "",
    out: str = _DEFAULT_OUT,
    parallel: bool = True,
    muon_only: bool = True,
    no_compile: bool = False,
    grad_accum: int = 0,
    fp8: str = "off",
) -> None:
    """Launch pinned-GPU 717M qualification shards in parallel and write one merged JSON report."""
    if fp8 not in {"off", "safe"}:
        raise ValueError(f"Unsupported --fp8={fp8!r}; expected 'off' or 'safe'")
    if grad_accum < 0:
        raise ValueError(f"Expected grad_accum >= 0, got {grad_accum}")
    shards = _resolve_shards(pilots, lengths)
    for pilot, tokens, lens in shards:
        for length in lens:
            if length <= 0 or tokens % length != 0:
                raise ValueError(
                    f"Shard pilot={pilot} tokens={tokens} is not evenly divisible by length={length}"
                )
            batch = tokens // length
            if grad_accum > 0 and batch % grad_accum != 0:
                raise ValueError(
                    f"grad_accum={grad_accum} does not divide batch={batch} (tokens={tokens}, length={length})"
                )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fn = run_benchmark_shard.with_options(gpu=gpu)
    payloads: list[dict[str, object]] = [
        {
            "corpus_subdir": corpus_subdir,
            "vocab": vocab,
            "pilot": pilot,
            "tokens": tokens,
            "lengths": list(lens),
            "run_readout_checks": idx == 0,
            "muon_only": muon_only,
            "compile_layers": not no_compile,
            "grad_accum": grad_accum,
            "fp8": fp8,
        }
        for idx, (pilot, tokens, lens) in enumerate(shards)
    ]
    t0 = time.perf_counter()
    if parallel:
        handles = [fn.spawn(p) for p in payloads]
        shard_reports = [h.get() for h in handles]
    else:
        shard_reports = [fn.remote(p) for p in payloads]
    first = shard_reports[0]
    all_results: list[dict[str, object]] = []
    for sr in shard_reports:
        all_results.extend(cast("list[dict[str, object]]", sr["results"]))
    if baseline and Path(baseline).exists():
        base_doc = cast(
            "dict[str, list[dict[str, object]]]",
            json.loads(Path(baseline).read_text(encoding="utf-8")),
        )
        previous = {r["name"]: r for r in base_doc["results"]}
        for row in all_results:
            old = previous.get(row["name"])
            if old and row["status"] == "ok":
                row["speedup"] = cast("float", old["step_ms"]) / cast(
                    "float", row["step_ms"]
                )
                row["loss_delta_120"] = cast("float", row["final_loss"]) - cast(
                    "float", old["final_loss"]
                )
    report: dict[str, object] = {
        "gpu": first["gpu"],
        "gpu_requested": gpu,
        "corpus": corpus_subdir or "synthetic_uniform_documents_97",
        "vocab_size": vocab,
        "eod_token_id": first["eod_token_id"],
        "readout_max_abs_grad_error": first["readout_max_abs_grad_error"],
        "readout_65k": first["readout_65k"],
        "training_mode": "fast_hopper",
        "warmup_steps": 20,
        "timed_steps": 100,
        "total_vram_gb": first["total_vram_gb"],
        "torch_version": first["torch_version"],
        "parallel_shards": len(shards) if parallel else 1,
        "shard_elapsed_s": [sr["elapsed_s"] for sr in shard_reports],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": all_results,
    }
    _ = out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _ = sys.stdout.write(f"Saved report to {out_path}\n")
