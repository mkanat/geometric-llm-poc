"""Tests for FP64 precision infrastructure, exact-loss parity, and the Modal training harness."""

from __future__ import annotations

import os
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Literal

import modal
import pytest
import torch
from torch import nn

from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_nll,
    build_emergent_spatial_frame,
    zero_sum_contrast_matrix,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, compute_lm_loss
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import (
    backward_loss,
    configure_cpu_threads,
    configure_highest_precision,
    module_device,
    peak_vram_mib,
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
    run_modal_benchmark_job,
    run_modal_training_job,
    save_portable_compile_cache,
)
from aro.train.train_lm import CudaGraphStepRunner, sample_lm_batch
from aro.witness import GeometricWitnessConfig, GeometricWitnessLayer
from tests.tiny_corpus import write_tiny_corpus

if TYPE_CHECKING:
    from pathlib import Path

_TINY_GPT_CFG = asdict(
    GPTConfig(
        vocab_size=64, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, ffn_mult=2
    )
)


def test_highest_precision_disables_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    configure_highest_precision()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"


def test_device_and_dtype_helpers() -> None:
    assert resolve_precision_dtype("fp64") == torch.float64
    assert resolve_precision_dtype("fp32") == torch.float32
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto") == torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    assert module_device(nn.Identity()) == torch.device("cpu")
    assert module_device(nn.Linear(2, 2, dtype=torch.float64)) == torch.device("cpu")
    assert peak_vram_mib(torch.device("cpu")) == pytest.approx(0.0)

    n_threads = torch.get_num_threads()
    configure_cpu_threads(torch.device("cuda"), n_threads + 1)
    assert torch.get_num_threads() == n_threads
    configure_cpu_threads(torch.device("cpu"), n_threads)
    assert torch.get_num_threads() == n_threads


def test_seed_all_makes_global_sampling_reproducible() -> None:
    seed_all(7)
    first = torch.randn(4)
    seed_all(7)
    assert torch.equal(torch.randn(4), first)
    seed_all(8)
    assert not torch.equal(torch.randn(4), first)


def test_run_cost_estimate_scales_with_time_and_gpu_price() -> None:
    a100 = estimate_run_cost_usd("A100-40GB", 100.0)
    assert a100 > 0.0
    assert estimate_run_cost_usd("A100-40GB", 200.0) == pytest.approx(2.0 * a100)
    assert estimate_run_cost_usd("A100-40GB", 0.0) == pytest.approx(0.0)
    assert estimate_run_cost_usd("H100", 100.0) > a100
    with pytest.raises(ValueError, match="non-negative"):
        _ = estimate_run_cost_usd("L4", -1.0)
    with pytest.raises(ValueError, match="Unknown Modal GPU"):
        _ = estimate_run_cost_usd("BOGUS_GPU", 10.0)


def test_job_spec_payload_round_trip_and_model_construction() -> None:
    spec_aro = ModalTrainJobSpec(
        "r1",
        "aro",
        default_coexist_6m_cfg(vocab_size=64),
        precision="fp64",
        gpu="A100-40GB",
    )
    assert ModalTrainJobSpec.from_payload(spec_aro.to_payload()) == spec_aro
    assert isinstance(build_model_from_spec(spec_aro), AROLanguageModel)

    spec_gpt = ModalTrainJobSpec(
        "r2", "gpt", _TINY_GPT_CFG, precision="fp32", use_compile=True, gpu="L4"
    )
    assert ModalTrainJobSpec.from_payload(spec_gpt.to_payload()) == spec_gpt
    gpt_mod = build_model_from_spec(spec_gpt)
    assert isinstance(gpt_mod, StandardGPTBaseline)
    assert gpt_mod.cfg == GPTConfig(**_TINY_GPT_CFG)  # pyright: ignore[reportAny]

    with pytest.raises(ValueError, match="Unsupported model_kind"):
        _ = ModalTrainJobSpec.from_payload(
            {"run_name": "x", "model_kind": "rnn", "model_cfg": {}}
        )
    with pytest.raises(ValueError, match="Unsupported precision"):
        _ = ModalTrainJobSpec.from_payload(
            {"run_name": "x", "model_kind": "aro", "model_cfg": {}, "precision": "bf16"}
        )


def test_modal_image_definition_builds() -> None:
    assert isinstance(build_modal_image(), modal.Image)


@pytest.fixture(scope="module")
def tiny_corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    sample_text = (
        "Once upon a time a little girl named Lily saw a red apple and a sweet banana. "
        + "The big dog ran to the park and found warm soup by the green forest.\n"
    ) * 40
    corpus = write_tiny_corpus(
        tmp_path_factory.mktemp("corpus") / "data",
        sample_text,
        vocab_size=64,
        val_text=sample_text[: len(sample_text) // 2],
    )
    return corpus.train_bin.parent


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


def test_modal_training_is_reproducible_and_checkpoint_round_trips(
    tmp_path: Path,
    tiny_corpus_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = _tiny_aro_spec()
    # The Modal volume is a cloud boundary: record commits instead of contacting Modal.
    commits: list[bool] = []
    monkeypatch.setattr(
        "aro.train.modal_train._runs_vol.commit", lambda: commits.append(True)
    )

    res = run_modal_training_job.local(
        spec.to_payload(),
        data_dir=str(tiny_corpus_dir),
        output_dir=str(tmp_path / "runs"),
        device="cpu",
        commit_volume=True,
    )
    assert commits == [True]
    assert res["actual_dtype"] == "torch.float64"
    assert res["tf32_matmul_enabled"] is False
    assert res["tokens_seen"] == spec.steps * spec.batch_size * spec.seq_len
    assert float(str(res["estimated_train_loop_cost_usd"])) > 0.0

    # Disturb the global RNG: the same seed must still reproduce the run exactly.
    _ = torch.randn(64, 64)
    res_again = run_modal_training_job.local(
        spec.to_payload(),
        data_dir=str(tiny_corpus_dir),
        output_dir=str(tmp_path / "runs2"),
        device="cpu",
        commit_volume=False,
    )
    assert commits == [True]
    assert res_again["final_val_loss"] == res["final_val_loss"]

    ckpt = tmp_path / "runs" / "tiny_fp64.pt"
    loaded64_ckpt = load_checkpoint(ckpt)
    loaded64, kind = loaded64_ckpt.model, loaded64_ckpt.kind
    loaded32 = load_checkpoint(ckpt, dtype=torch.float32).model
    assert kind == "aro"
    assert isinstance(loaded64, AROLanguageModel)
    assert loaded64.token_emb.dtype == torch.float64
    assert loaded32.token_emb.dtype == torch.float32
    ids = torch.tensor([[1, 5, 9, 3, 7]])
    with torch.no_grad():
        assert torch.allclose(
            loaded32.forward(ids).double(), loaded64.forward(ids), atol=1e-4
        )


def test_gpt_fp32_training_job(tmp_path: Path, tiny_corpus_dir: Path) -> None:
    gpt_spec = ModalTrainJobSpec(
        run_name="tiny_gpt",
        model_kind="gpt",
        model_cfg=_TINY_GPT_CFG,
        steps=2,
        batch_size=2,
        seq_len=10,
        eval_every=2,
        eval_batches=1,
        warmup_steps=1,
        precision="fp32",
        gpu="L4",
    )
    res = execute_training_job(
        gpt_spec, data_dir=tiny_corpus_dir, output_dir=tmp_path, device="cpu"
    )
    assert res.actual_dtype == "torch.float32"
    assert res.tokens_seen == 2 * 2 * 10
    assert (tmp_path / "tiny_gpt.pt").is_file()
    loaded_ckpt = load_checkpoint(tmp_path / "tiny_gpt.pt")
    loaded, kind = loaded_ckpt.model, loaded_ckpt.kind
    assert kind == "gpt"
    assert isinstance(loaded, StandardGPTBaseline)


def test_benchmark_reports_data_source_and_cost(tiny_corpus_dir: Path) -> None:
    spec = _tiny_aro_spec()
    with pytest.raises(ValueError, match="positive"):
        _ = benchmark_step_throughput(spec, warmup_steps=0, timed_steps=0, device="cpu")

    synth = run_modal_benchmark_job.local(
        spec.to_payload(), warmup_steps=0, timed_steps=2, device="cpu"
    )
    assert synth["actual_dtype"] == "torch.float64"
    assert synth["data_source"] == "synthetic"
    assert float(str(synth["benchmark_compute_cost_usd"])) > 0.0
    assert float(str(synth["projected_1500_step_cost_usd"])) > 0.0

    real = run_modal_benchmark_job.local(
        spec.to_payload(),
        warmup_steps=1,
        timed_steps=1,
        device="cpu",
        data_dir=str(tiny_corpus_dir),
    )
    assert real["data_source"] == "real"

    table = format_benchmark_table([synth, real]).splitlines()
    assert len(table) == 4
    assert all("A100-40GB (cpu)" in row and "fp64" in row for row in table[2:])


def test_compiled_gpt_benchmark_matches_eager_and_exports_compile_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gpt_spec = ModalTrainJobSpec(
        "tiny_gpt",
        "gpt",
        _TINY_GPT_CFG,
        steps=3,
        batch_size=2,
        seq_len=8,
        warmup_steps=1,
        precision="fp32",
        gpu="L4",
    )
    eager = benchmark_step_throughput(
        gpt_spec, warmup_steps=1, timed_steps=2, device="cpu"
    )
    # A compiled benchmark commits the Modal volume (cloud boundary) to persist compiler caches.
    commits: list[bool] = []
    monkeypatch.setattr(
        "aro.train.modal_train._runs_vol.commit", lambda: commits.append(True)
    )
    compiled = run_modal_benchmark_job.local(
        replace(gpt_spec, use_compile=True).to_payload(),
        warmup_steps=1,
        timed_steps=2,
        device="cpu",
    )
    assert compiled["use_compile"] is True
    assert compiled["final_loss"] == pytest.approx(eager.final_loss, abs=1e-5)
    assert commits == [True]

    # Compiling above populated the Inductor cache, so a portable artifact can be exported and restored.
    art_dir = tmp_path / "artifacts"
    key = portable_compile_cache_key("tiny/gpt", torch.device("cpu"))
    assert load_portable_compile_cache(art_dir, key)["loaded"] is False
    saved = save_portable_compile_cache(art_dir, key)
    assert saved["saved"] is True
    assert (art_dir / f"{key}.bin").stat().st_size == saved["bytes"]
    loaded = load_portable_compile_cache(art_dir, key)
    assert loaded["loaded"] is True
    assert loaded["bytes"] == saved["bytes"]


def test_portable_compile_cache_key_is_deterministic_and_path_safe() -> None:
    cpu = torch.device("cpu")
    key = portable_compile_cache_key("wf-m/32x1", cpu, libdevice_sha="abc")
    assert key == portable_compile_cache_key("wf-m/32x1", cpu, libdevice_sha="abc")
    assert key.startswith("wf-m_32x1_")
    assert "/" not in key
    assert key != portable_compile_cache_key("wf-m/32x2", cpu, libdevice_sha="abc")
    assert key != portable_compile_cache_key("wf-m/32x1", cpu, libdevice_sha="def")


def test_configure_triton_libdevice_pins_first_existing_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bc = tmp_path / "libdevice.10.bc"
    _ = fake_bc.write_bytes(b"fake-libdevice-bitcode-bytes")
    # Register TRITON_LIBDEVICE_PATH with monkeypatch before mutating os.environ so teardown
    # always restores the original state instead of restoring `fake_bc`.
    monkeypatch.setenv("TRITON_LIBDEVICE_PATH", "")
    _ = os.environ.pop("TRITON_LIBDEVICE_PATH", None)

    path, sha = configure_triton_libdevice([tmp_path / "missing.bc", fake_bc])
    assert path == str(fake_bc)
    assert len(sha) == 16
    assert os.environ["TRITON_LIBDEVICE_PATH"] == str(fake_bc)

    # A valid pinned path takes precedence over any candidates.
    assert configure_triton_libdevice([tmp_path / "other.bc"]) == (str(fake_bc), sha)

    _ = os.environ.pop("TRITON_LIBDEVICE_PATH", None)
    assert configure_triton_libdevice([tmp_path / "nope.bc"]) == ("", "none")
    assert "TRITON_LIBDEVICE_PATH" not in os.environ


def test_sample_lm_batch_targets_are_inputs_shifted_by_one() -> None:
    tiny_seq = torch.tensor([0, 1, 2, 3, 4], dtype=torch.uint16)
    xb, yb = sample_lm_batch(
        tiny_seq, batch_size=2, seq_len=4, generator=torch.Generator().manual_seed(0)
    )
    for row in range(2):
        assert torch.equal(xb[row], torch.tensor([0, 1, 2, 3], dtype=torch.long))
        assert torch.equal(yb[row], torch.tensor([1, 2, 3, 4], dtype=torch.long))


def test_alg_gap_nll_matches_reference_loss_and_gradients() -> None:
    d2_vals = [[[0.5, 0.5, 1.2, 2.7], [1.0, 0.2, 0.2, 0.9]]]
    targets = torch.tensor([[1, 3]], dtype=torch.long)
    d2_ref = torch.tensor(d2_vals, dtype=torch.float64, requires_grad=True)
    gamma_ref = torch.tensor(8.5, dtype=torch.float64, requires_grad=True)
    lp_ref = alg_gap_log_probs(d2_ref, gamma_ref, log2_power=5)
    loss_ref = compute_lm_loss(
        lp_ref.reshape(-1, 4), targets.reshape(-1), already_log_probs=True
    )
    g_d2_ref, g_gam_ref = torch.autograd.grad(loss_ref, (d2_ref, gamma_ref))

    d2_opt = torch.tensor(d2_vals, dtype=torch.float64, requires_grad=True)
    gamma_opt = torch.tensor(8.5, dtype=torch.float64, requires_grad=True)
    loss_opt = alg_gap_nll(d2_opt, targets, gamma_opt, log2_power=5)
    g_d2_opt, g_gam_opt = torch.autograd.grad(loss_opt, (d2_opt, gamma_opt))

    assert loss_opt.item() == pytest.approx(loss_ref.item(), abs=1e-14)
    assert torch.allclose(g_d2_opt, g_d2_ref, atol=1e-13, rtol=1e-13)
    assert torch.allclose(g_gam_opt, g_gam_ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("readout_mode", ["alg_gap", "softmax"])
def test_aro_lm_forward_loss_matches_forward_then_loss(
    readout_mode: Literal["alg_gap", "softmax"],
) -> None:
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
        readout_mode=readout_mode,
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=4,
    )
    mod = AROLanguageModel(cfg).to(dtype=torch.float64)
    ids = torch.randint(0, 32, (2, 6), generator=torch.Generator().manual_seed(11))
    tgt = torch.randint(0, 32, (2, 6), generator=torch.Generator().manual_seed(12))
    l_ref = compute_lm_loss(
        mod.forward(ids).reshape(-1, 32),
        tgt.reshape(-1),
        already_log_probs=mod.outputs_log_probs,
    )
    g_ref = torch.autograd.grad(l_ref, tuple(mod.parameters()))
    l_dir = mod.forward_loss(ids, tgt)
    g_dir = torch.autograd.grad(l_dir, tuple(mod.parameters()))
    assert l_dir.item() == pytest.approx(l_ref.item(), abs=1e-13)
    for gr, gd in zip(g_ref, g_dir, strict=True):
        assert torch.allclose(gd, gr, atol=1e-12, rtol=1e-12)


def test_frame_without_axes_and_cached_witness_source_match_full_paths() -> None:
    gen = torch.Generator().manual_seed(21)
    emb = torch.randn(32, 8, 4, dtype=torch.float64, generator=gen)
    contrasts = zero_sum_contrast_matrix(4, 32)
    f_full = build_emergent_spatial_frame(emb, contrasts, compute_axes=True)
    f_fast = build_emergent_spatial_frame(emb, contrasts, compute_axes=False)
    assert f_fast.q_axes.shape == (0, 4)
    assert torch.equal(f_fast.vocab_centroid, f_full.vocab_centroid)
    assert torch.equal(f_fast.vocab_scale, f_full.vocab_scale)
    assert torch.equal(f_fast.coord_scale, f_full.coord_scale)

    seed_all(22)
    wit = GeometricWitnessLayer(
        GeometricWitnessConfig(
            num_channels=8, n_heads=2, match_channels=4, recency_tiebreak=0.0
        )
    ).to(dtype=torch.float64)
    x_q = torch.randn(2, 6, 8, 4, dtype=torch.float64, generator=gen)
    x_src = torch.randn(2, 6, 8, 4, dtype=torch.float64, generator=gen)
    centroid, scale = f_fast.vocab_centroid, f_fast.vocab_scale
    cache = wit.prepare_source_cache(x_src, vocab_centroid=centroid, vocab_scale=scale)
    y_cached, c_cached = wit.forward_with_match(
        x_q, vocab_centroid=centroid, vocab_scale=scale, witness_source=cache
    )
    y_plain, c_plain = wit.forward_with_match(
        x_q, vocab_centroid=centroid, vocab_scale=scale, witness_source=x_src
    )
    assert torch.allclose(y_cached, y_plain, atol=1e-14)
    assert torch.allclose(c_cached, c_plain, atol=1e-14)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA Graph capture requires a CUDA device"
)
def test_cuda_graph_step_runner_matches_eager_step() -> None:
    dev = torch.device("cuda")
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=12,
        num_channels=8,
        spatial_dim=4,
        n_layers=1,
        n_heads=2,
        scalar_dim=0,
    )
    seed_all(5)
    eager = AROLanguageModel(cfg).to(dev)
    graphed = AROLanguageModel(cfg).to(dev)
    _ = graphed.load_state_dict(eager.state_dict())
    gen = torch.Generator().manual_seed(6)
    xb = torch.randint(0, 32, (2, 6), generator=gen).to(dev)
    yb = torch.randint(0, 32, (2, 6), generator=gen).to(dev)

    opt_e = torch.optim.SGD(eager.parameters(), lr=0.1)
    opt_e.zero_grad()
    loss_e = eager.forward_loss(xb, yb)
    backward_loss(loss_e)

    opt_g = torch.optim.SGD(graphed.parameters(), lr=0.1)
    runner = CudaGraphStepRunner(graphed.forward_loss, opt_g, (xb, yb))
    loss_g = runner.forward_backward(xb, yb)
    assert float(loss_g.item()) == pytest.approx(float(loss_e.item()), abs=1e-5)
    for p_e, p_g in zip(eager.parameters(), graphed.parameters(), strict=True):
        assert (p_e.grad is None) == (p_g.grad is None)
        if p_e.grad is not None and p_g.grad is not None:
            assert torch.allclose(p_g.grad, p_e.grad, atol=1e-5)
