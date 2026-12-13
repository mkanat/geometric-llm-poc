"""Tests for FP64 precision infrastructure, GPU/CPU portability, and Modal training harness."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

import httpx
import pytest
import torch
from torch import nn

from aro.cli import load_lm_checkpoint
from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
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
    default_coexist_6m_cfg,
    estimate_run_cost_usd,
    execute_training_job,
    format_benchmark_table,
    reset_gpu_peak_memory,
    run_modal_benchmark_job,
    run_modal_training_job,
    sync_peak_vram_mb,
)

if TYPE_CHECKING:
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
    assert sync_peak_vram_mb(torch.device("cpu")) == pytest.approx(0.0)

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
    assert reset_gpu_peak_memory(torch.device("cuda")) == "Mock H100"
    assert sync_peak_vram_mb(torch.device("cuda")) == pytest.approx(512.0)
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
    assert float(str(res_dict["estimated_cost_usd"])) > 0.0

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
    assert len(committed) == 1


def test_modal_local_benchmark_and_gpt_fp32(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = _tiny_corpus(tmp_path)
    spec = _tiny_aro_spec()

    with pytest.raises(ValueError, match="positive"):
        _ = benchmark_step_throughput(spec, warmup_steps=0, timed_steps=0, device="cpu")
    bench_row = run_modal_benchmark_job.local(spec.to_payload(), warmup_steps=1, timed_steps=2, device="cpu", commit_cache=False)
    assert bench_row["actual_dtype"] == "torch.float64"
    table = format_benchmark_table([bench_row])
    assert "A100-40GB" in table
    assert "fp64" in table

    # Exercise per-layer ARO compile + cache commit branch
    committed: list[bool] = []
    monkeypatch.setattr("aro.train.modal_train._runs_vol.commit", lambda: committed.append(True))

    def _passthrough_compile(fn_or_mod: object) -> object:
        return fn_or_mod

    monkeypatch.setattr(torch, "compile", _passthrough_compile)
    compiled_aro = replace(spec, use_compile=True)
    _ = run_modal_benchmark_job.local(
        compiled_aro.to_payload(), warmup_steps=1, timed_steps=1, device="cpu", commit_cache=True
    )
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
    gpt_res = execute_training_job(gpt_spec, data_dir=data_dir, output_dir=tmp_path / "runs_gpt", device="cpu")
    assert gpt_res.actual_dtype == "torch.float32"
