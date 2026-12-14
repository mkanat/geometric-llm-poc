"""Tests for FP64 precision infrastructure, GPU/CPU portability, and Modal training harness."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, cast, final

import httpx
import pytest
import torch
from torch import nn

from aro.cli import load_lm_checkpoint
from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_nll,
    build_emergent_spatial_frame,
    zero_sum_contrast_matrix,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, compute_lm_loss
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
    configure_cpu_threads,
    configure_highest_precision,
    module_device,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
)
from aro.train.modal_train import (
    ModalTrainJobSpec,
    benchmark_step_throughput,
    build_modal_image,
    build_model_from_spec,
    configure_triton_libdevice,
    default_coexist_6m_cfg,
    estimate_run_cost_usd,
    execute_training_job,
    format_benchmark_table,
    load_portable_compile_cache,
    portable_compile_cache_key,
    reset_gpu_peak_memory,
    run_modal_benchmark_job,
    run_modal_training_job,
    save_portable_compile_cache,
    sync_device,
    sync_peak_vram_mib,
)
from aro.train.train_lm import (
    CudaGraphStepRunner,
    LMTrainConfig,
    sample_lm_batch,
    train_language_model,
)
from aro.witness import GeometricWitnessConfig, GeometricWitnessLayer

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_precision_and_device_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    configure_highest_precision()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert resolve_precision_dtype("fp64") == torch.float64
    assert resolve_precision_dtype("fp32") == torch.float32
    assert resolve_device("cpu") == torch.device("cpu")
    configure_cpu_threads(torch.device("cpu"), 2)
    configure_cpu_threads(torch.device("cuda"), 2)
    assert module_device(nn.Identity()) == torch.device("cpu")

    # Exercise CUDA detection branches deterministically on CPU host
    called: list[int] = []

    def _cuda_true() -> bool:
        return True

    def _cuda_false() -> bool:
        return False

    def _record_seed(s: int) -> None:
        called.append(s)

    monkeypatch.setattr(torch.cuda, "is_available", _cuda_true)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", _record_seed)
    assert resolve_device("auto") == torch.device("cuda")
    seed_all(99)
    assert called == [99]

    monkeypatch.setattr(torch.cuda, "is_available", _cuda_false)
    assert resolve_device("auto") == torch.device("cpu")
    seed_all(7)


def test_modal_job_spec_cost_model_builders_and_cuda_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    assert estimate_run_cost_usd("A100-40GB", 100.0) > 0.0
    assert estimate_run_cost_usd("H100", 100.0) > estimate_run_cost_usd("A100-40GB", 100.0)
    with pytest.raises(ValueError, match="non-negative"):
        _ = estimate_run_cost_usd("L4", -1.0)
    with pytest.raises(ValueError, match="Unknown Modal GPU"):
        _ = estimate_run_cost_usd("BOGUS_GPU", 10.0)

    coexist_cfg = default_coexist_6m_cfg(vocab_size=64)
    spec_aro = ModalTrainJobSpec("r1", "aro", coexist_cfg, precision="fp64", gpu="A100-40GB")
    assert ModalTrainJobSpec.from_payload(spec_aro.to_payload()) == spec_aro
    assert isinstance(build_model_from_spec(spec_aro), AROLanguageModel)

    gpt_cfg = asdict(GPTConfig(vocab_size=64, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, ffn_mult=2))
    spec_gpt = ModalTrainJobSpec("r2", "gpt", gpt_cfg, precision="fp32", use_compile=True, gpu="L4")
    assert ModalTrainJobSpec.from_payload(spec_gpt.to_payload()) == spec_gpt
    gpt_mod = build_model_from_spec(spec_gpt)
    assert isinstance(gpt_mod, StandardGPTBaseline)

    with pytest.raises(ValueError, match="Unsupported model_kind"):
        _ = ModalTrainJobSpec.from_payload({"run_name": "x", "model_kind": "rnn", "model_cfg": {}})
    with pytest.raises(ValueError, match="Unsupported precision"):
        _ = ModalTrainJobSpec.from_payload({"run_name": "x", "model_kind": "aro", "model_cfg": {}, "precision": "bf16"})

    # Exercise CUDA stats helpers without needing physical CUDA GPU
    assert reset_gpu_peak_memory(torch.device("cpu")) == "cpu"
    sync_device(torch.device("cpu"))
    assert sync_peak_vram_mib(torch.device("cpu")) == pytest.approx(0.0)

    def _noop_dev(_d: torch.device) -> None:
        return None

    def _mock_name(_d: torch.device) -> str:
        return "Mock H100"

    def _mock_vram(_d: torch.device) -> int:
        return 1024 * 1024 * 512

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _noop_dev)
    monkeypatch.setattr(torch.cuda, "get_device_name", _mock_name)
    monkeypatch.setattr(torch.cuda, "synchronize", _noop_dev)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", _mock_vram)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", _mock_vram)
    assert reset_gpu_peak_memory(torch.device("cuda")) == "Mock H100"
    sync_device(torch.device("cuda"))
    assert sync_peak_vram_mib(torch.device("cuda")) == pytest.approx(512.0)
    assert build_modal_image() is not None


def _tiny_corpus(tmp_path: Path) -> Path:
    sample_text = (
        "Once upon a time a little girl named Lily saw a red apple and a sweet banana. "
        + "The big dog ran to the park and found warm soup by the green forest.\n"
    ) * 40
    payload = sample_text.encode("utf-8")
    transport = httpx.MockTransport(lambda _req: httpx.Response(206, content=payload))
    art = prepare_corpus(
        CorpusConfig(
            data_dir=tmp_path / "data",
            vocab_size=64,
            max_train_bytes=len(payload),
            max_val_bytes=len(payload) // 2,
        ),
        transport=transport,
    )
    return art.train_bin.parent


def _tiny_aro_spec() -> ModalTrainJobSpec:
    tiny_aro_cfg = asdict(
        AROLMConfig(
            vocab_size=64,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_hops=1,
            witness_heads=2,
            witness_match_channels=4,
            use_recursive_mediator=True,
            recursive_rounds=2,
            recursive_hops=1,
            recursive_channels=8,
            recursive_struct_heads=2,
            recursive_learned_boundary=True,
            recursive_evidence_gate=True,
            recursive_use_contextual_struct=True,
        )
    )
    return ModalTrainJobSpec(
        run_name="tiny_fp64",
        model_kind="aro",
        model_cfg=tiny_aro_cfg,
        steps=2,
        batch_size=2,
        seq_len=10,
        eval_every=2,
        eval_batches=1,
        warmup_steps=1,
        precision="fp64",
        gpu="A100-40GB",
    )


def test_modal_local_training_and_fp64_checkpoint_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = _tiny_corpus(tmp_path)
    spec = _tiny_aro_spec()

    committed: list[bool] = []
    monkeypatch.setattr("aro.train.modal_train._runs_vol.commit", lambda: committed.append(True))
    res_dict = run_modal_training_job.local(
        spec.to_payload(),
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "runs"),
        device="cpu",
        commit_volume=True,
    )
    assert committed == [True]
    assert res_dict["actual_dtype"] == "torch.float64"
    assert res_dict["tf32_matmul_enabled"] is False
    assert float(str(res_dict["estimated_train_loop_cost_usd"])) > 0.0

    # Disturb global RNG before re-running the same seed to verify exact init reproducibility.
    _ = torch.randn(64, 64)
    loaded_fp64, kind = load_lm_checkpoint(tmp_path / "runs" / "tiny_fp64.pt")
    assert kind == "aro"
    assert isinstance(loaded_fp64, AROLanguageModel)
    assert loaded_fp64.token_emb.dtype == torch.float64

    loaded_fp32, _ = load_lm_checkpoint(tmp_path / "runs" / "tiny_fp64.pt", dtype=torch.float32)
    assert isinstance(loaded_fp32, AROLanguageModel)
    assert loaded_fp32.token_emb.dtype == torch.float32

    res_no_commit = run_modal_training_job.local(
        spec.to_payload(),
        data_dir=str(data_dir),
        output_dir=str(tmp_path / "runs2"),
        device="cpu",
        commit_volume=False,
    )
    assert res_no_commit["run_name"] == "tiny_fp64"
    assert float(str(res_no_commit["final_val_loss"])) == pytest.approx(
        float(str(res_dict["final_val_loss"])), abs=1e-12
    )
    assert len(committed) == 1


def test_modal_local_benchmark_and_gpt_fp32(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = _tiny_corpus(tmp_path)
    spec = _tiny_aro_spec()

    with pytest.raises(ValueError, match="positive"):
        _ = benchmark_step_throughput(spec, warmup_steps=0, timed_steps=0, device="cpu")
    bench_row = run_modal_benchmark_job.local(spec.to_payload(), warmup_steps=0, timed_steps=2, device="cpu")
    assert bench_row["actual_dtype"] == "torch.float64"
    assert bench_row["data_source"] == "synthetic"
    assert float(str(bench_row["benchmark_compute_cost_usd"])) > 0.0
    table = format_benchmark_table([bench_row])
    assert "A100-40GB" in table
    assert "fp64" in table

    real_bench = run_modal_benchmark_job.local(
        spec.to_payload(),
        warmup_steps=1,
        timed_steps=2,
        device="cpu",
        data_dir=str(data_dir),
    )
    assert real_bench["data_source"] == "real"

    # Exercise per-layer ARO compile + cache commit branch
    committed: list[bool] = []
    monkeypatch.setattr("aro.train.modal_train._runs_vol.commit", lambda: committed.append(True))

    def _passthrough_compile(fn_or_mod: object) -> object:
        return fn_or_mod

    monkeypatch.setattr(torch, "compile", _passthrough_compile)
    compiled_aro = replace(spec, use_compile=True)
    _ = run_modal_benchmark_job.local(compiled_aro.to_payload(), warmup_steps=1, timed_steps=1, device="cpu")
    assert committed == [True]

    def _mock_compile(mod: AROLanguageModel | StandardGPTBaseline) -> object:
        return mod.forward

    monkeypatch.setattr(torch, "compile", _mock_compile)
    gpt_spec = ModalTrainJobSpec(
        run_name="tiny_gpt",
        model_kind="gpt",
        model_cfg=asdict(GPTConfig(vocab_size=64, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, ffn_mult=2)),
        steps=1,
        batch_size=2,
        seq_len=10,
        eval_every=1,
        eval_batches=1,
        warmup_steps=1,
        precision="fp32",
        use_compile=True,
        gpu="L4",
    )
    gpt_bench = benchmark_step_throughput(gpt_spec, warmup_steps=1, timed_steps=1, device="cpu")
    assert gpt_bench.actual_dtype == "torch.float32"
    gpt_res = execute_training_job(gpt_spec, data_dir=data_dir, output_dir=tmp_path / "runs_gpt", device="cpu")
    assert gpt_res.actual_dtype == "torch.float32"


def test_sample_lm_batch_boundary() -> None:
    tiny_seq = torch.tensor([0, 1, 2, 3, 4], dtype=torch.uint16)
    xb, yb = sample_lm_batch(tiny_seq, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(0))
    assert torch.equal(xb[0], torch.tensor([0, 1, 2, 3], dtype=torch.long))
    assert torch.equal(yb[0], torch.tensor([1, 2, 3, 4], dtype=torch.long))


def test_alg_gap_nll_exact_equivalence() -> None:
    d2_vals = [[[0.5, 0.5, 1.2, 2.7], [1.0, 0.2, 0.2, 0.9]]]
    targets = torch.tensor([[1, 3]], dtype=torch.long)
    d2_ref = torch.tensor(d2_vals, dtype=torch.float64, requires_grad=True)
    gamma_ref = torch.tensor(8.5, dtype=torch.float64, requires_grad=True)
    lp_ref = alg_gap_log_probs(d2_ref, gamma_ref, log2_power=5)
    loss_ref = compute_lm_loss(lp_ref.reshape(-1, 4), targets.reshape(-1), already_log_probs=True)
    g_d2_ref, g_gam_ref = torch.autograd.grad(loss_ref, (d2_ref, gamma_ref))

    d2_opt = torch.tensor(d2_vals, dtype=torch.float64, requires_grad=True)
    gamma_opt = torch.tensor(8.5, dtype=torch.float64, requires_grad=True)
    loss_opt = alg_gap_nll(d2_opt, targets, gamma_opt, log2_power=5)
    g_d2_opt, g_gam_opt = torch.autograd.grad(loss_opt, (d2_opt, gamma_opt))

    assert loss_opt.item() == pytest.approx(loss_ref.item(), abs=1e-14)
    assert torch.allclose(g_d2_opt, g_d2_ref, atol=1e-13, rtol=1e-13)
    assert torch.allclose(g_gam_opt, g_gam_ref, atol=1e-13, rtol=1e-13)


def test_aro_lm_forward_loss_exact_equivalence() -> None:
    for mode in ("alg_gap", "softmax"):
        seed_all(7)
        cfg = AROLMConfig(
            vocab_size=32,
            max_seq_len=12,
            num_channels=8,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode=mode,
            use_witness=True,
            witness_hops=2,
            witness_heads=2,
            witness_match_channels=4,
        )
        mod = AROLanguageModel(cfg).to(dtype=torch.float64)
        ids = torch.randint(0, 32, (2, 6), generator=torch.Generator().manual_seed(11))
        tgt = torch.randint(0, 32, (2, 6), generator=torch.Generator().manual_seed(12))
        l_ref = compute_lm_loss(
            mod.forward(ids).reshape(-1, 32), tgt.reshape(-1), already_log_probs=mod.outputs_log_probs
        )
        g_ref = torch.autograd.grad(l_ref, tuple(mod.parameters()))
        l_dir = mod.forward_loss(ids, tgt)
        g_dir = torch.autograd.grad(l_dir, tuple(mod.parameters()))
        assert l_dir.item() == pytest.approx(l_ref.item(), abs=1e-13)
        for gr, gd in zip(g_ref, g_dir, strict=True):
            assert torch.allclose(gd, gr, atol=1e-12, rtol=1e-12)


def test_frame_and_witness_cache_equivalence() -> None:
    emb = torch.randn(32, 8, 4, dtype=torch.float64)
    contrasts = zero_sum_contrast_matrix(4, 32)
    f_full = build_emergent_spatial_frame(emb, contrasts, compute_axes=True)
    f_fast = build_emergent_spatial_frame(emb, contrasts, compute_axes=False)
    assert f_fast.q_axes.shape == (0, 4)
    assert torch.equal(f_fast.vocab_centroid, f_full.vocab_centroid)
    assert torch.equal(f_fast.vocab_scale, f_full.vocab_scale)
    assert torch.equal(f_fast.coord_scale, f_full.coord_scale)

    wit = GeometricWitnessLayer(
        GeometricWitnessConfig(num_channels=8, n_heads=2, match_channels=4, recency_tiebreak=0.0)
    ).to(dtype=torch.float64)
    x_q = torch.randn(2, 6, 8, 4, dtype=torch.float64)
    x_src = torch.randn(2, 6, 8, 4, dtype=torch.float64)
    cache = wit.prepare_source_cache(x_src, vocab_centroid=f_fast.vocab_centroid, vocab_scale=f_fast.vocab_scale)
    y_cached, c_cached = wit.forward_with_match(
        x_q, vocab_centroid=f_fast.vocab_centroid, vocab_scale=f_fast.vocab_scale, witness_source=cache
    )
    y_plain, c_plain = wit.forward_with_match(
        x_q, vocab_centroid=f_fast.vocab_centroid, vocab_scale=f_fast.vocab_scale, witness_source=x_src
    )
    assert torch.allclose(y_cached, y_plain, atol=1e-14)
    assert torch.allclose(c_cached, c_plain, atol=1e-14)


@final
class _MockCudaStream:
    device: object

    def __init__(self, device: object = None) -> None:
        self.device = device

    def wait_stream(self, _other: object) -> None:
        return None


def _patch_mock_cuda(monkeypatch: pytest.MonkeyPatch, replays: list[int]) -> None:
    @final
    class _MockCudaGraph:
        def replay(self) -> None:
            replays.append(1)

    def _cur_stream(device: object = None) -> _MockCudaStream:
        return _MockCudaStream(device)

    def _ctx(_obj: object) -> nullcontext[None]:
        return nullcontext()

    def _noop(_d: object) -> None:
        return None

    def _gpu_name(_d: object) -> str:
        return "Mock GPU"

    def _gpu_mem(_d: object) -> int:
        return 1024 * 1024 * 64

    monkeypatch.setattr(torch.cuda, "Stream", _MockCudaStream)
    monkeypatch.setattr(torch.cuda, "current_stream", _cur_stream)
    monkeypatch.setattr(torch.cuda, "stream", _ctx)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _MockCudaGraph)
    monkeypatch.setattr(torch.cuda, "graph", _ctx)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _noop)
    monkeypatch.setattr(torch.cuda, "get_device_name", _gpu_name)
    monkeypatch.setattr(torch.cuda, "synchronize", _noop)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", _gpu_mem)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", _gpu_mem)


def _redirect_cuda_allocs_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_zeros = cast("Callable[..., torch.Tensor]", torch.zeros)
    orig_to = cast("Callable[..., nn.Module]", torch.nn.Module.to)
    orig_tensor_to = cast("Callable[..., torch.Tensor]", torch.Tensor.to)

    def _cpu_zeros(*args: object, **kwargs: object) -> torch.Tensor:
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return orig_zeros(*args, **kwargs)

    def _cpu_mod_to(self_mod: nn.Module, *args: object, **kwargs: object) -> nn.Module:
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return orig_to(self_mod, *args, **kwargs)

    def _cpu_tensor_to(self_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        new_args = tuple(torch.device("cpu") if a == torch.device("cuda") else a for a in args)
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return orig_tensor_to(self_t, *new_args, **kwargs)

    monkeypatch.setattr(torch, "zeros", _cpu_zeros)
    monkeypatch.setattr(torch.nn.Module, "to", _cpu_mod_to)
    monkeypatch.setattr(torch.Tensor, "to", _cpu_tensor_to)


def test_cuda_graph_step_runner_and_train_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replays: list[int] = []
    _patch_mock_cuda(monkeypatch, replays)

    mod = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=12,
            num_channels=8,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
        )
    )
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
    xb = torch.randint(0, 32, (2, 6))
    yb = torch.randint(0, 32, (2, 6))
    runner = CudaGraphStepRunner(mod.forward_loss, opt, (xb, yb))
    out_loss = runner.forward_backward(xb, yb)
    assert out_loss.ndim == 0
    assert len(replays) == 1

    data_dir = _tiny_corpus(tmp_path)
    _redirect_cuda_allocs_to_cpu(monkeypatch)
    spec = _tiny_aro_spec()
    res_g = benchmark_step_throughput(spec, warmup_steps=1, timed_steps=1, device="cuda")
    assert res_g.use_cuda_graph is True
    assert res_g.peak_vram_mib == pytest.approx(64.0)

    tcfg = LMTrainConfig(
        train_bin=data_dir / "train.bin",
        val_bin=data_dir / "val.bin",
        tokenizer_path=data_dir / "tokenizer.json",
        checkpoint_path=tmp_path / "g.pt",
        seq_len=10,
        batch_size=2,
        steps=1,
        eval_every=1,
        eval_batches=1,
        precision="fp32",
        device="cuda",
        use_cuda_graph=True,
    )
    summary = train_language_model(build_model_from_spec(spec), "aro", tcfg)
    assert summary.tokens_seen == 20
    assert len(replays) >= 4


def test_triton_libdevice_and_portable_compile_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bc = tmp_path / "libdevice.10.bc"
    _ = fake_bc.write_bytes(b"fake-libdevice-bitcode-bytes")

    # 1) Candidate path hit -> sets TRITON_LIBDEVICE_PATH
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    p1, sha1 = configure_triton_libdevice([tmp_path / "missing.bc", fake_bc])
    assert p1 == str(fake_bc)
    assert len(sha1) == 16

    # 2) Existing env hit -> returns same path & sha
    p2, sha2 = configure_triton_libdevice([])
    assert p2 == str(fake_bc)
    assert sha2 == sha1

    # 3) Explicit miss & default search miss
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    assert configure_triton_libdevice([tmp_path / "nope.bc"]) == ("", "none")

    def _empty_paths() -> dict[str, str]:
        return {"purelib": str(tmp_path / "empty_lib")}

    def _never_file(_self: Path) -> bool:
        return False

    monkeypatch.setattr("sysconfig.get_paths", _empty_paths)
    orig_is_file = type(fake_bc).is_file
    monkeypatch.setattr(type(fake_bc), "is_file", _never_file)
    assert configure_triton_libdevice() == ("", "none")
    monkeypatch.setattr(type(fake_bc), "is_file", orig_is_file)

    # 4) Portable cache key on CPU and mock CUDA
    key_cpu = portable_compile_cache_key("wf-m/32x1", torch.device("cpu"), libdevice_sha=sha1)
    assert key_cpu.startswith("wf-m_32x1_")

    def _gpu_name(_d: object) -> str:
        return "NVIDIA L40S"

    monkeypatch.setattr(torch.cuda, "get_device_name", _gpu_name)
    key_cuda = portable_compile_cache_key("wf-m/32x1", torch.device("cuda"), libdevice_sha=sha1)
    assert key_cuda != key_cpu

    # 5) Save/load portable compiler cache artifacts (None, saved, miss, hit)
    art_dir = tmp_path / "artifacts"
    assert load_portable_compile_cache(art_dir, key_cpu)["loaded"] is False
    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", lambda: None)
    assert save_portable_compile_cache(art_dir, key_cpu)["saved"] is False

    @final
    class _FakeInfo:
        inductor_artifacts = ("a", "b")
        autotune_artifacts = ("c",)
        aot_autograd_artifacts = ("d",)

    def _save_ok() -> tuple[bytes, _FakeInfo]:
        return b"cached-blob", _FakeInfo()

    def _load_ok(_blob: bytes) -> _FakeInfo:
        return _FakeInfo()

    def _load_none(_blob: bytes) -> None:
        return None

    monkeypatch.setattr(torch.compiler, "save_cache_artifacts", _save_ok)
    saved = save_portable_compile_cache(art_dir, key_cpu)
    assert saved["saved"] is True
    assert saved["bytes"] == len(b"cached-blob")
    assert saved["inductor_artifacts"] == 2

    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", _load_ok)
    loaded = load_portable_compile_cache(art_dir, key_cpu)
    assert loaded["loaded"] is True
    assert loaded["inductor_artifacts"] == 2

    monkeypatch.setattr(torch.compiler, "load_cache_artifacts", _load_none)
    assert load_portable_compile_cache(art_dir, key_cpu)["loaded"] is False
