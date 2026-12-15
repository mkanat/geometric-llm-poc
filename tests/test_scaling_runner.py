"""Tests for P0 scaling runner, WSD schedule, CUDA Graph grad accum, and N-sweep controls."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, cast, final

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.scaling_corpus import (
    EOD_MARKER,
    PackedCorpusConfig,
    pack_document_corpus,
)
from aro.models.aro_lm import AROLanguageModel
from aro.models.baselines import StandardGPTBaseline
from aro.nn_utils import backward_loss
from aro.train.modal_train import (
    benchmark_scaling_shape,
    run_modal_scaling_segment,
    run_modal_shape_benchmark,
)
from aro.train.scaling_runner import (
    ScalingJobSpec,
    build_scaling_model_cfg,
    check_cost_admission,
    copy_aro_body_weights,
    current_git_revision,
    init_scaling_model,
    isometrically_lift_aro,
    run_scaling_segment,
)
from aro.train.train_lm import (
    CudaGraphStepRunner,
    WsdSchedule,
    build_step_microbatches,
    next_packed_batch,
    next_strided_packed_batch,
    wsd_lr,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import nn


def _make_packed_test_corpus(tmp_path: Path, vocab_size: int = 300) -> tuple[Path, str]:
    txt_path = tmp_path / "seed_text.txt"
    base = (
        "The little dog and big cat walked near the warm river while Mary found a shiny coin. "
        + "Every morning Lily carried a small green basket through the quiet garden.\n"
    )
    _ = txt_path.write_text(base * 20, encoding="utf-8")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOD_MARKER, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train([str(txt_path)], trainer=trainer)
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    subdir = "mini_corpus"
    docs = [f"Doc {idx}: {base}" for idx in range(40)]
    _ = pack_document_corpus(
        docs,
        PackedCorpusConfig(
            output_dir=tmp_path / "data" / subdir,
            corpus_name=subdir,
            tokenizer_path=tok_path,
            seq_len=8,
            max_train_tokens=512,
            dev_tokens=128,
            final_tokens=128,
            min_long_doc_tokens=200,
            max_long_docs=1,
            seed=7,
            shuffle_buffer_docs=8,
        ),
    )
    return tmp_path / "data", subdir


def _tiny_aro_cfg(vocab_size: int = 300, *, spatial_dim: int = 4, use_witness: bool = False) -> dict[str, object]:
    _, cfg = build_scaling_model_cfg(
        "aro_w" if use_witness else "aro_b",
        "xs",
        spatial_dim=spatial_dim,
        n_layers_override=1,
        vocab_size=vocab_size,
    )
    cfg["num_channels"] = 12
    cfg["n_heads"] = 2
    cfg["witness_match_channels"] = 4
    cfg["max_seq_len"] = 8
    return cfg


def test_wsd_lr_next_packed_batch_and_cost_admission() -> None:
    s_no_cd = WsdSchedule(peak_lr=3e-3, min_lr=3e-4, warmup_steps=10)
    s_cd = WsdSchedule(
        peak_lr=3e-3, min_lr=3e-4, warmup_steps=10, cooldown_start_step=20, cooldown_steps=10
    )
    assert wsd_lr(0, s_no_cd) == pytest.approx(3e-4)
    assert wsd_lr(10, s_no_cd) == pytest.approx(3e-3)
    assert wsd_lr(10, s_cd) == pytest.approx(3e-3)
    assert wsd_lr(29, s_cd) == pytest.approx(3e-4)

    data = torch.tensor(list(range(20)), dtype=torch.uint16)
    xb0, yb0, cur1 = next_packed_batch(data, 0, batch_size=2, seq_len=4)
    assert cur1 == 8
    assert torch.equal(xb0[0], torch.tensor([0, 1, 2, 3], dtype=torch.long))
    assert torch.equal(yb0[0], torch.tensor([1, 2, 3, 4], dtype=torch.long))
    # Wrap-around case
    xb_w, yb_w, cur2 = next_packed_batch(data, 15, batch_size=2, seq_len=4)
    assert cur2 == 23
    assert xb_w.shape == (2, 4)
    assert yb_w.shape == (2, 4)
    with pytest.raises(ValueError, match="need at least"):
        _ = next_packed_batch(data[:4], 0, batch_size=2, seq_len=4)

    reserved = check_cost_admission(spent_usd=1.0, running_usd=0.5, est_compute_usd=2.0, budget_ceiling_usd=5.0)
    assert reserved == pytest.approx(2.4)
    with pytest.raises(ValueError, match="non-negative"):
        _ = check_cost_admission(spent_usd=0.0, running_usd=0.0, est_compute_usd=-1.0, budget_ceiling_usd=5.0)
    with pytest.raises(ValueError, match="Cost admission rejected"):
        _ = check_cost_admission(spent_usd=4.0, running_usd=0.0, est_compute_usd=2.0, budget_ceiling_usd=5.0)


def test_strided_packed_batch_microbatch_invariance() -> None:
    big = torch.arange(0, 257, dtype=torch.long).to(torch.uint16)
    mb_4x1, cur_s = build_step_microbatches(big, 1, 0, (4, 1, 4), reader_mode="strided")
    mb_2x2, _ = build_step_microbatches(big, 1, 0, (2, 2, 4), reader_mode="strided")
    mb_1x4, _ = build_step_microbatches(big, 1, 0, (1, 4, 4), reader_mode="strided")
    assert cur_s == 32
    assert torch.equal(mb_4x1[0][0], torch.cat([x for x, _ in mb_2x2], dim=0))
    assert torch.equal(mb_4x1[0][1], torch.cat([y for _, y in mb_1x4], dim=0))
    mb_c, _ = build_step_microbatches(big, 0, 0, (2, 2, 4), reader_mode="contiguous")
    assert len(mb_c) == 2
    with pytest.raises(ValueError, match="Strided dataset has"):
        _ = next_strided_packed_batch(big[:8], 0, effective_batch=4, seq_len=4)


def test_scaling_ladder_payload_and_seed_variation() -> None:
    for fam in ("aro_b", "aro_w", "aro_c"):
        kind, cfg = build_scaling_model_cfg(fam, "s")
        assert kind == "aro"
        assert int(str(cfg["num_channels"])) == 144
    kind_g, cfg_g = build_scaling_model_cfg("gpt", "s_body")
    assert kind_g == "gpt"
    assert int(str(cfg_g["d_model"])) == 108
    kind_v, cfg_v = build_scaling_model_cfg("aro_v04", "s")
    assert kind_v == "aro"
    assert int(str(cfg_v["num_channels"])) == 24
    assert int(str(cfg_v["scalar_dim"])) == 228
    assert int(str(cfg_v["scalar_mult"])) == 4
    with pytest.raises(ValueError, match="Unsupported aro_v04 scale"):
        _ = build_scaling_model_cfg("aro_v04", "xl")
    with pytest.raises(ValueError, match="Unsupported ARO scale"):
        _ = build_scaling_model_cfg("aro_b", "s_body")
    with pytest.raises(ValueError, match="Unsupported GPT scale"):
        _ = build_scaling_model_cfg("gpt", "xl")

    spec_ok = ScalingJobSpec("r", "aro", _tiny_aro_cfg(), "mini", milestone_steps=(2,), cooldown_start_step=1, cooldown_steps=1)
    assert ScalingJobSpec.from_payload(spec_ok.to_payload()) == spec_ok
    bad_payload = spec_ok.to_payload()
    bad_payload["bogus_key"] = 123
    with pytest.raises(ValueError, match="Unknown ScalingJobSpec keys"):
        _ = ScalingJobSpec.from_payload(bad_payload)
    with pytest.raises(ValueError, match="Unsupported model_kind"):
        _ = ScalingJobSpec.from_payload({**spec_ok.to_payload(), "model_kind": "cnn"})
    with pytest.raises(ValueError, match="Unsupported precision"):
        _ = ScalingJobSpec.from_payload({**spec_ok.to_payload(), "precision": "bf16"})
    with pytest.raises(ValueError, match="Unsupported batch_reader_mode"):
        _ = ScalingJobSpec.from_payload({**spec_ok.to_payload(), "batch_reader_mode": "random"})
    spec_exp = ScalingJobSpec(
        "e", "aro", _tiny_aro_cfg(), "mini", min_lr=1e-4, emb_seed=11, body_seed=22, aux_seed=33
    )
    assert ScalingJobSpec.from_payload(spec_exp.to_payload()) == spec_exp
    assert spec_ok.resolved_min_lr == pytest.approx(0.1 * spec_ok.peak_lr)
    assert spec_exp.resolved_min_lr == pytest.approx(1e-4)
    m_s42 = init_scaling_model(ScalingJobSpec("s42", "aro", _tiny_aro_cfg(), "mini", seed=42))
    m_s43 = init_scaling_model(ScalingJobSpec("s43", "aro", _tiny_aro_cfg(), "mini", seed=43))
    assert not torch.equal(m_s42.token_emb, m_s43.token_emb)
    with pytest.raises(ValueError, match="Unknown AROLMConfig keys"):
        _ = init_scaling_model(replace(spec_ok, model_cfg={**spec_ok.model_cfg, "bad": 1}))
    with pytest.raises(ValueError, match="Unknown GPTConfig keys"):
        _ = init_scaling_model(ScalingJobSpec("g", "gpt", {"vocab_size": 32, "bad": 1}, "mini"))


def test_scaling_ladder_pure_frame_and_bipolar() -> None:
    kind_wf, cfg_wf = build_scaling_model_cfg("aro_wf", "s")
    assert kind_wf == "aro"
    assert cfg_wf["attn_kernel"] == "algebraic"
    assert cfg_wf["gate_mode"] == "algebraic"
    assert cfg_wf["readout_mode"] == "alg_gap"
    assert bool(cfg_wf["use_witness"]) is True
    assert bool(cfg_wf["use_spatial_frame"]) is True
    assert bool(cfg_wf["use_bipolar_roles"]) is True
    kind_wb, cfg_wb = build_scaling_model_cfg("aro_wb", "s")
    assert kind_wb == "aro"
    assert int(str(cfg_wb["scalar_dim"])) == 0
    assert bool(cfg_wb["use_bipolar_roles"]) is True
    assert bool(cfg_wb["use_spatial_frame"]) is True


def test_separated_rng_body_copy_and_isometric_lifting() -> None:
    # Separated RNG guarantees bitwise-identical initial body weights across N=3 and N=8!
    m_n3 = init_scaling_model(
        ScalingJobSpec("n3", "aro", _tiny_aro_cfg(spatial_dim=3, use_witness=True), "mini", freeze_embeddings=True)
    )
    m_n8 = init_scaling_model(
        ScalingJobSpec("n8", "aro", _tiny_aro_cfg(spatial_dim=8, use_witness=True), "mini")
    )
    assert isinstance(m_n3, AROLanguageModel)
    assert isinstance(m_n8, AROLanguageModel)
    assert m_n3.token_emb.requires_grad is False
    for (k3, v3), (k8, v8) in zip(
        m_n3.layers.named_parameters(), m_n8.layers.named_parameters(), strict=True
    ):
        assert k3 == k8
        assert torch.equal(v3, v8)
    copy_aro_body_weights(m_n3, m_n8)

    # Exact isometric lifting N=3 -> N=8 preserves outputs to fp64 precision!
    m_n3_64 = m_n3.to(dtype=torch.float64)
    lifted = isometrically_lift_aro(m_n3_64, target_dim=8, seed=19)
    ids = torch.randint(0, 128, (2, 6), generator=torch.Generator().manual_seed(5))
    assert torch.allclose(m_n3_64.forward(ids), lifted.forward(ids), atol=1e-12)
    with pytest.raises(ValueError, match="must be >="):
        _ = isometrically_lift_aro(m_n3_64, target_dim=2)
    bad_rec_cfg = _tiny_aro_cfg(spatial_dim=4)
    bad_rec_cfg["use_recursive_mediator"] = True
    bad_rec_mod = init_scaling_model(ScalingJobSpec("rec", "aro", bad_rec_cfg, "mini"))
    assert isinstance(bad_rec_mod, AROLanguageModel)
    with pytest.raises(ValueError, match="requires role/frame/recursive-disabled"):
        _ = isometrically_lift_aro(bad_rec_mod, target_dim=8)

    # GPT separated init with freeze_embeddings
    g_mod = init_scaling_model(
        ScalingJobSpec("g", "gpt", {"vocab_size": 128, "max_seq_len": 8, "d_model": 16, "n_layers": 1, "n_heads": 2}, "mini", freeze_embeddings=True)
    )
    assert isinstance(g_mod, StandardGPTBaseline)
    assert g_mod.token_emb.requires_grad is False

    # Hybrid v0.4 (use_spatial_frame=True, scalar_dim>0): init succeeds, body + init_s isolated from emb_seed
    _, v04_cfg = build_scaling_model_cfg("aro_v04", "xs", spatial_dim=4, n_layers_override=1, vocab_size=128)
    v04_cfg["num_channels"] = 6
    v04_cfg["n_heads"] = 2
    v04_cfg["scalar_dim"] = 16
    v04_cfg["max_seq_len"] = 8
    v04_a = init_scaling_model(ScalingJobSpec("v4a", "aro", v04_cfg, "mini", emb_seed=11, body_seed=22))
    v04_b = init_scaling_model(ScalingJobSpec("v4b", "aro", v04_cfg, "mini", emb_seed=99, body_seed=22))
    assert isinstance(v04_a, AROLanguageModel)
    assert isinstance(v04_b, AROLanguageModel)
    assert v04_a.init_s is not None
    assert v04_b.init_s is not None
    assert not torch.equal(v04_a.token_emb, v04_b.token_emb)
    for (ka, va), (kb, vb) in zip(v04_a.named_parameters(), v04_b.named_parameters(), strict=True):
        assert ka == kb
        if ka != "token_emb":
            assert torch.equal(va, vb)
    logits_v04 = v04_a.forward(ids)
    assert torch.isfinite(logits_v04).all()
    backward_loss(logits_v04.sum())
    with pytest.raises(ValueError, match="requires role/frame/recursive-disabled"):
        _ = isometrically_lift_aro(v04_a, target_dim=8)


def test_resumable_wsd_segments_and_cooldown(tmp_path: Path) -> None:
    data_root, subdir = _make_packed_test_corpus(tmp_path)
    out_root = tmp_path / "runs"

    base_spec = ScalingJobSpec(
        run_name="aro_full",
        model_kind="aro",
        model_cfg=_tiny_aro_cfg(),
        corpus_subdir=subdir,
        target_steps=5,
        segment_steps=5,
        microbatch_size=2,
        grad_accum_steps=2,
        seq_len=8,
        warmup_steps=2,
        eval_every=4,
        eval_batches=2,
        milestone_steps=(2,),
        precision="fp64",
        use_cuda_graph=False,
    )
    res_full = run_scaling_segment(base_spec, data_root=data_root, output_root=out_root, device="cpu")
    assert res_full.completed is True
    assert len(res_full.saved_milestones) == 2

    seg1_spec = replace(base_spec, run_name="aro_split", segment_steps=2, milestone_steps=(2,))
    res_s1 = run_scaling_segment(seg1_spec, data_root=data_root, output_root=out_root, device="cpu")
    assert res_s1.completed is False
    res_s2 = run_scaling_segment(
        replace(seg1_spec, resume_from="aro_split/resume_latest.pt", segment_steps=3),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert res_s2.completed is True
    assert res_s2.final_dev_nll == pytest.approx(res_full.final_dev_nll, abs=1e-12)
    # 4x1 vs 2x2 strided microbatch invariance (identical training batches AND identical Tier A dev tokens)
    res_4x1 = run_scaling_segment(
        replace(base_spec, run_name="aro_4x1", microbatch_size=4, grad_accum_steps=1),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert res_4x1.final_dev_nll == pytest.approx(res_full.final_dev_nll, abs=1e-11)

    cd_spec = replace(
        seg1_spec,
        run_name="aro_split_cd4",
        resume_from="aro_split/resume_step_000002.pt",
        target_steps=4,
        segment_steps=2,
        cooldown_start_step=2,
        cooldown_steps=2,
        milestone_steps=(),
    )
    res_cd = run_scaling_segment(cd_spec, data_root=data_root, output_root=out_root, device="cpu")
    assert res_cd.history[-1].lr == pytest.approx(cd_spec.resolved_min_lr)

    sb_aro = run_modal_shape_benchmark.local(
        base_spec.to_payload(), warmup_steps=1, timed_steps=1, data_root=str(data_root), device="cpu"
    )
    assert sb_aro["vram_under_40gib"] is True
    assert sb_aro["sim_invariance_error"] is not None


def test_modal_gpt_scaling_and_shape_bench(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, subdir = _make_packed_test_corpus(tmp_path)
    out_root = tmp_path / "runs_gpt"

    def _passthrough_compile(fn_or_mod: object) -> object:
        return fn_or_mod

    monkeypatch.setattr(torch, "compile", _passthrough_compile)
    gpt_spec = ScalingJobSpec(
        run_name="gpt_mini",
        model_kind="gpt",
        model_cfg={"vocab_size": 300, "max_seq_len": 8, "d_model": 16, "n_layers": 1, "n_heads": 2},
        corpus_subdir=subdir,
        target_steps=2,
        segment_steps=2,
        microbatch_size=2,
        grad_accum_steps=1,
        seq_len=8,
        warmup_steps=1,
        eval_every=2,
        eval_batches=2,
        precision="fp32",
        use_compile=True,
        use_cuda_graph=False,
    )
    committed: list[bool] = []
    reloaded: list[bool] = []
    monkeypatch.setattr("aro.train.modal_train._runs_vol.reload", lambda: reloaded.append(True))
    monkeypatch.setattr("aro.train.modal_train._runs_vol.commit", lambda: committed.append(True))
    res_gpt = run_modal_scaling_segment.local(
        gpt_spec.to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert reloaded == []
    assert committed == [True]
    assert res_gpt["completed"] is True

    _ = run_modal_scaling_segment.local(
        replace(gpt_spec, target_steps=3, segment_steps=1, resume_from="gpt_mini/resume_latest.pt").to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert reloaded == []
    assert len(committed) == 2

    def _reload_creates_missing() -> None:
        reloaded.append(True)
        _ = (out_root / "alias_resume.pt").write_bytes((out_root / "gpt_mini" / "resume_latest.pt").read_bytes())

    monkeypatch.setattr("aro.train.modal_train._runs_vol.reload", _reload_creates_missing)
    _ = run_modal_scaling_segment.local(
        replace(gpt_spec, target_steps=4, segment_steps=1, resume_from="alias_resume.pt").to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert reloaded == [True]
    assert len(committed) == 3

    _ = run_modal_scaling_segment.local(
        replace(gpt_spec, run_name="gpt_nocommit", use_compile=False).to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=False,
    )
    assert len(committed) == 3
    sb_gpt = benchmark_scaling_shape(gpt_spec, data_root=data_root, warmup_steps=1, timed_steps=1, device="cpu")
    assert sb_gpt.sim_invariance_error is None
    _ = run_modal_shape_benchmark.local(
        gpt_spec.to_payload(), warmup_steps=1, timed_steps=1, data_root=str(data_root), device="cpu"
    )
    assert len(committed) == 4


def _patch_mock_cuda_for_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    @final
    class _MockStream:
        device: object

        def __init__(self, device: object = None) -> None:
            self.device = device

        def wait_stream(self, _other: object) -> None:
            return None

    @final
    class _MockGraph:
        def replay(self) -> None:
            return None

    def _cur_stream(device: object = None) -> _MockStream:
        return _MockStream(device)

    def _ctx(_obj: object) -> nullcontext[None]:
        return nullcontext()

    def _noop(_d: object) -> None:
        return None

    def _gpu_name(_d: object) -> str:
        return "Mock L40S"

    def _gpu_mem(_d: object) -> int:
        return 1024 * 1024 * 128

    def _mock_rng_get(_d: object = None) -> torch.Tensor:
        return torch.zeros(4, dtype=torch.uint8)

    def _mock_rng_set(_state: torch.Tensor, device: object = None) -> None:
        _ = device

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

    def _passthrough_compile(fn_or_mod: object) -> object:
        return fn_or_mod

    monkeypatch.setattr(torch.cuda, "Stream", _MockStream)
    monkeypatch.setattr(torch.cuda, "current_stream", _cur_stream)
    monkeypatch.setattr(torch.cuda, "stream", _ctx)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _MockGraph)
    monkeypatch.setattr(torch.cuda, "graph", _ctx)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _noop)
    monkeypatch.setattr(torch.cuda, "get_device_name", _gpu_name)
    monkeypatch.setattr(torch.cuda, "synchronize", _noop)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", _gpu_mem)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", _gpu_mem)
    monkeypatch.setattr(torch.cuda, "get_rng_state", _mock_rng_get)
    monkeypatch.setattr(torch.cuda, "set_rng_state", _mock_rng_set)
    monkeypatch.setattr(torch, "zeros", _cpu_zeros)
    monkeypatch.setattr(torch.nn.Module, "to", _cpu_mod_to)
    monkeypatch.setattr(torch.Tensor, "to", _cpu_tensor_to)
    monkeypatch.setattr(torch, "compile", _passthrough_compile)


def test_cuda_graph_accum_and_scaling_cuda_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, subdir = _make_packed_test_corpus(tmp_path)
    out_root = tmp_path / "runs_cuda"
    _patch_mock_cuda_for_scaling(monkeypatch)

    spec = ScalingJobSpec(
        run_name="cuda_accum",
        model_kind="aro",
        model_cfg=_tiny_aro_cfg(),
        corpus_subdir=subdir,
        target_steps=2,
        segment_steps=1,
        microbatch_size=2,
        grad_accum_steps=2,
        seq_len=8,
        warmup_steps=1,
        eval_every=1,
        eval_batches=1,
        use_cuda_graph=True,
        use_compile=True,
    )
    mod = init_scaling_model(spec)
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
    xb = torch.randint(0, 128, (2, 8))
    yb = torch.randint(0, 128, (2, 8))
    assert isinstance(mod, AROLanguageModel)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _ = CudaGraphStepRunner(mod.forward_loss, opt, (xb, yb), grad_accum_steps=0)
    g_single = CudaGraphStepRunner(mod.forward_loss, opt, (xb, yb), grad_accum_steps=1)
    assert g_single.forward_backward_accum([(xb, yb)]).ndim == 0
    g_runner = CudaGraphStepRunner(mod.forward_loss, opt, (xb, yb), grad_accum_steps=2)
    with pytest.raises(ValueError, match="Expected 2 microbatches"):
        _ = g_runner.forward_backward_accum([(xb, yb)])
    assert g_runner.forward_backward_accum([(xb, yb), (xb, yb)]).ndim == 0

    sb_cuda = benchmark_scaling_shape(
        replace(spec, freeze_embeddings=True),
        data_root=data_root,
        warmup_steps=1,
        timed_steps=1,
        device="cuda",
    )
    assert sb_cuda.use_cuda_graph is True
    assert sb_cuda.peak_vram_mib == pytest.approx(128.0)

    r1 = run_scaling_segment(spec, data_root=data_root, output_root=out_root, device="cuda")
    assert r1.end_step == 1
    r2 = run_scaling_segment(
        replace(spec, resume_from="cuda_accum/resume_latest.pt"),
        data_root=data_root,
        output_root=out_root,
        device="cuda",
    )
    assert r2.completed is True


def test_scaling_runner_error_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, subdir = _make_packed_test_corpus(tmp_path)
    out_root = tmp_path / "runs_guards"
    spec = ScalingJobSpec(
        run_name="guard_run",
        model_kind="aro",
        model_cfg=_tiny_aro_cfg(),
        corpus_subdir=subdir,
        target_steps=1,
        segment_steps=1,
        microbatch_size=2,
        grad_accum_steps=1,
        seq_len=8,
        warmup_steps=1,
        eval_every=1,
        eval_batches=1,
        use_cuda_graph=False,
    )
    _ = run_scaling_segment(spec, data_root=data_root, output_root=out_root, device="cpu")
    saved = cast(
        "dict[str, object]",
        torch.load(out_root / "guard_run" / "resume_latest.pt", map_location="cpu", weights_only=False),
    )
    bad_tok_p = out_root / "bad_tok.pt"
    torch.save({**saved, "tokenizer_hash": "bad"}, bad_tok_p)
    with pytest.raises(ValueError, match="tokenizer_hash"):
        _ = run_scaling_segment(replace(spec, resume_from="bad_tok.pt"), data_root=data_root, output_root=out_root, device="cpu")
    bad_corp_p = out_root / "bad_corp.pt"
    torch.save({**saved, "corpus_manifest_hash": "bad"}, bad_corp_p)
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        _ = run_scaling_segment(replace(spec, resume_from="bad_corp.pt"), data_root=data_root, output_root=out_root, device="cpu")
    with pytest.raises(ValueError, match="batch_reader_mode"):
        _ = run_scaling_segment(
            replace(spec, resume_from="guard_run/resume_latest.pt", batch_reader_mode="contiguous"),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )

    def _nan_step(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
        return torch.tensor(float("nan")), torch.tensor(1.0), 1e-3, 16, 0

    monkeypatch.setattr("aro.train.scaling_runner._execute_step_update", _nan_step)
    with pytest.raises(RuntimeError, match="Non-finite training state"):
        _ = run_scaling_segment(replace(spec, run_name="nan_run"), data_root=data_root, output_root=out_root, device="cpu")

    def _ok_git(*_args: object, **_kwargs: object) -> str:
        return "abc1234\n"

    monkeypatch.setattr("aro.train.scaling_runner.subprocess.check_output", _ok_git)
    assert current_git_revision() == "abc1234"

    def _fail_git(*_args: object, **_kwargs: object) -> str:
        raise OSError("no git")

    monkeypatch.setattr("aro.train.scaling_runner.subprocess.check_output", _fail_git)
    assert current_git_revision() == "unknown"
