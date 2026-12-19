"""Tests for the P0 scaling runner, WSD schedule, packed batch readers, and N-sweep controls."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import fields, replace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.scaling_corpus import (
    EOD_MARKER,
    PackedCorpusConfig,
    pack_document_corpus,
    verify_corpus_manifest,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
    HybridMuonAdamW,
    ModelOptimizerConfig,
    build_model_optimizer,
    highest_precision_scope,
)
from aro.qualify import verify_training_parity
from aro.train.modal_train import (
    benchmark_scaling_shape,
    build_scaling_parity_pair,
    estimate_run_cost_usd,
    run_modal_scaling_segment,
    run_modal_shape_benchmark,
    with_launch_gpu,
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
    BlockManifest,
    CudaGraphStepRunner,
    StridedBlock,
    StridedBlockReader,
    WsdSchedule,
    build_step_microbatches,
    load_token_tensor,
    next_packed_batch,
    next_strided_packed_batch,
    wsd_lr,
)
from tests.tiny_corpus import write_tiny_sota_v4_corpus

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from aro.train.scaling_runner import ScalingFamily, ScalingScale

_VOCAB = 300


@pytest.fixture(scope="module")
def packed_corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Return `(data_root, corpus_subdir)` for a tiny packed BPE corpus."""
    root = tmp_path_factory.mktemp("scaling")
    base = (
        "The little dog and big cat walked near the warm river while Mary found a shiny coin. "
        + "Every morning Lily carried a small green basket through the quiet garden.\n"
    )
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=_VOCAB,
        min_frequency=2,
        special_tokens=[EOD_MARKER, "<|pad|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator([base] * 20, trainer=trainer)
    tok_path = root / "tok.json"
    tok.save(str(tok_path))

    subdir = "mini_corpus"
    _ = pack_document_corpus(
        [f"Doc {idx}: {base}" for idx in range(40)],
        PackedCorpusConfig(
            output_dir=root / "data" / subdir,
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
    return root / "data", subdir


def _tiny_aro_cfg(
    *, spatial_dim: int = 4, use_witness: bool = False
) -> dict[str, object]:
    _, cfg = build_scaling_model_cfg(
        "aro_w" if use_witness else "aro_b",
        "xs",
        spatial_dim=spatial_dim,
        n_layers_override=1,
        vocab_size=_VOCAB,
    )
    cfg["num_channels"] = 12
    cfg["n_heads"] = 2
    cfg["witness_match_channels"] = 4
    cfg["max_seq_len"] = 8
    return cfg


_TINY_GPT_CFG: dict[str, object] = {
    "vocab_size": _VOCAB,
    "max_seq_len": 8,
    "d_model": 16,
    "n_layers": 1,
    "n_heads": 2,
}


def _tiny_segment_spec(subdir: str, **overrides: object) -> ScalingJobSpec:
    base = ScalingJobSpec(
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
        precision="fp64",
        use_cuda_graph=False,
    )
    return replace(base, **overrides)


def test_wsd_lr_warmup_stable_and_linear_cooldown() -> None:
    no_cd = WsdSchedule(peak_lr=3e-3, min_lr=3e-4, warmup_steps=10)
    cd = WsdSchedule(
        peak_lr=3e-3,
        min_lr=3e-4,
        warmup_steps=10,
        cooldown_start_step=20,
        cooldown_steps=10,
    )
    assert wsd_lr(0, no_cd) == pytest.approx(3e-4)
    assert wsd_lr(4, no_cd) == pytest.approx(1.5e-3)
    assert wsd_lr(10, no_cd) == pytest.approx(3e-3)
    assert wsd_lr(10_000, no_cd) == pytest.approx(3e-3)
    assert wsd_lr(19, cd) == pytest.approx(3e-3)
    assert wsd_lr(24, cd) == pytest.approx(0.5 * (3e-3 + 3e-4))
    assert wsd_lr(29, cd) == pytest.approx(3e-4)
    assert wsd_lr(500, cd) == pytest.approx(3e-4)


def _rows(t: torch.Tensor) -> list[list[int]]:
    return [[int(v.item()) for v in row] for row in t]


def test_next_packed_batch_reads_sequential_windows_and_wraps() -> None:
    data = torch.arange(20, dtype=torch.long).to(torch.uint16)
    xb, yb, cur = next_packed_batch(data, 0, batch_size=2, seq_len=4)
    assert cur == 8
    assert _rows(xb) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert _rows(yb) == [[1, 2, 3, 4], [5, 6, 7, 8]]

    xb_w, yb_w, cur_w = next_packed_batch(data, 15, batch_size=2, seq_len=4)
    assert cur_w == 23
    assert _rows(xb_w) == [[15, 16, 17, 18], [0, 1, 2, 3]]
    assert _rows(yb_w) == [[16, 17, 18, 0], [1, 2, 3, 4]]
    with pytest.raises(ValueError, match="need at least"):
        _ = next_packed_batch(data[:4], 0, batch_size=2, seq_len=4)


def test_step_microbatches_are_invariant_to_accumulation_split() -> None:
    big = torch.arange(0, 257, dtype=torch.long).to(torch.uint16)
    for mode in ("strided", "contiguous"):
        mb_4x1, cur_4x1 = build_step_microbatches(
            big, 1, 0, (4, 1, 4), reader_mode=mode
        )
        mb_2x2, cur_2x2 = build_step_microbatches(
            big, 1, 0, (2, 2, 4), reader_mode=mode
        )
        mb_1x4, _ = build_step_microbatches(big, 1, 0, (1, 4, 4), reader_mode=mode)
        assert cur_4x1 == cur_2x2
        assert [len(mb_4x1), len(mb_2x2), len(mb_1x4)] == [1, 2, 4]
        for split in (mb_2x2, mb_1x4):
            assert torch.equal(mb_4x1[0][0], torch.cat([x for x, _ in split], dim=0))
            assert torch.equal(mb_4x1[0][1], torch.cat([y for _, y in split], dim=0))
        assert torch.equal(mb_4x1[0][1][:, :-1], mb_4x1[0][0][:, 1:])
    with pytest.raises(ValueError, match="Strided dataset has"):
        _ = next_strided_packed_batch(big[:8], 0, effective_batch=4, seq_len=4)


def test_cost_admission_reserves_twenty_percent_headroom() -> None:
    assert check_cost_admission(
        spent_usd=1.0, running_usd=0.5, est_compute_usd=2.0, budget_ceiling_usd=5.0
    ) == pytest.approx(2.4)
    with pytest.raises(ValueError, match="non-negative"):
        _ = check_cost_admission(
            spent_usd=0.0, running_usd=0.0, est_compute_usd=-1.0, budget_ceiling_usd=5.0
        )
    with pytest.raises(ValueError, match="Cost admission rejected"):
        _ = check_cost_admission(
            spent_usd=4.0, running_usd=0.0, est_compute_usd=1.0, budget_ceiling_usd=5.0
        )


_LADDER = [
    *(
        (fam, scale)
        for fam in ("aro_b", "aro_w", "aro_wb", "aro_c")
        for scale in ("xs", "s", "m", "l", "xl")
    ),
    *((fam, scale) for fam in ("aro_v04", "aro_wf") for scale in ("xs", "s", "m", "l")),
    *(("gpt", scale) for scale in ("xs", "s", "s_body", "m_body")),
]


@pytest.mark.parametrize(("family", "scale"), _LADDER)
def test_scaling_ladder_emits_strictly_valid_configs(family: str, scale: str) -> None:
    kind, cfg = build_scaling_model_cfg(
        cast("ScalingFamily", family),
        cast("ScalingScale", scale),
        spatial_dim=6,
        n_layers_override=2,
        vocab_size=123,
    )
    assert cfg["vocab_size"] == 123
    assert cfg["n_layers"] == 2
    if kind == "gpt":
        assert family == "gpt"
        assert set(cfg) <= {f.name for f in fields(GPTConfig)}
        return
    parsed = AROLMConfig.from_dict(cfg)
    assert parsed.spatial_dim == 6
    assert parsed.use_witness == (family in {"aro_w", "aro_wb", "aro_wf", "aro_c"})
    assert parsed.use_recursive_mediator == (family == "aro_c")


@pytest.mark.parametrize(
    ("family", "scale", "match"),
    [
        ("aro_v04", "xl", "Unsupported aro_v04 scale"),
        ("aro_b", "s_body", "Unsupported ARO scale"),
        ("gpt", "xl", "Unsupported GPT scale"),
    ],
)
def test_scaling_ladder_rejects_unknown_scale(
    family: str, scale: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = build_scaling_model_cfg(
            cast("ScalingFamily", family), cast("ScalingScale", scale)
        )


def test_scaling_job_spec_payload_round_trip() -> None:
    spec = ScalingJobSpec(
        "r",
        "aro",
        _tiny_aro_cfg(),
        "mini",
        milestone_steps=(2,),
        cooldown_start_step=1,
        cooldown_steps=1,
    )
    assert ScalingJobSpec.from_payload(spec.to_payload()) == spec
    spec_exp = ScalingJobSpec(
        "e",
        "aro",
        _tiny_aro_cfg(),
        "mini",
        min_lr=1e-4,
        emb_seed=11,
        body_seed=22,
        aux_seed=33,
    )
    assert ScalingJobSpec.from_payload(spec_exp.to_payload()) == spec_exp
    assert spec.resolved_min_lr == pytest.approx(0.1 * spec.peak_lr)
    assert spec_exp.resolved_min_lr == pytest.approx(1e-4)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"bogus_key": 123}, "Unknown ScalingJobSpec keys"),
        ({"model_kind": "cnn"}, "Unsupported model_kind"),
        ({"precision": "bf16"}, "Unsupported precision"),
        ({"batch_reader_mode": "random"}, "Unsupported batch_reader_mode"),
        ({"optimizer_mode": "sgd"}, "Unsupported optimizer_mode"),
        ({"corpus_phase": "middle"}, "Unsupported corpus_phase"),
    ],
)
def test_scaling_job_spec_rejects_invalid_payload(
    override: dict[str, object], match: str
) -> None:
    payload = ScalingJobSpec("r", "aro", _tiny_aro_cfg(), "mini").to_payload()
    with pytest.raises(ValueError, match=match):
        _ = ScalingJobSpec.from_payload({**payload, **override})


def test_scaling_job_spec_parses_booleans_strictly() -> None:
    payload = ScalingJobSpec("r", "aro", _tiny_aro_cfg(), "mini").to_payload()
    parsed = ScalingJobSpec.from_payload(
        {**payload, "use_cuda_graph": "false", "fast_hopper": "true"}
    )
    assert parsed.use_cuda_graph is False
    assert parsed.fast_hopper is True
    with pytest.raises(TypeError, match="reset_data_cursor must be a boolean"):
        _ = ScalingJobSpec.from_payload({**payload, "reset_data_cursor": 1})


def test_init_scaling_model_seeding_and_config_validation() -> None:
    m_a = init_scaling_model(
        ScalingJobSpec("a", "aro", _tiny_aro_cfg(), "mini", seed=42)
    )
    m_a2 = init_scaling_model(
        ScalingJobSpec("a2", "aro", _tiny_aro_cfg(), "mini", seed=42)
    )
    m_b = init_scaling_model(
        ScalingJobSpec("b", "aro", _tiny_aro_cfg(), "mini", seed=43)
    )
    assert torch.equal(m_a.token_emb, m_a2.token_emb)
    assert not torch.equal(m_a.token_emb, m_b.token_emb)
    with pytest.raises(ValueError, match="Unknown AROLMConfig keys"):
        _ = init_scaling_model(
            ScalingJobSpec("x", "aro", {**_tiny_aro_cfg(), "bad": 1}, "mini")
        )
    with pytest.raises(ValueError, match="Unknown GPTConfig keys"):
        _ = init_scaling_model(
            ScalingJobSpec("g", "gpt", {"vocab_size": 32, "bad": 1}, "mini")
        )


def test_body_init_is_independent_of_spatial_dim() -> None:
    m_n3 = init_scaling_model(
        ScalingJobSpec(
            "n3", "aro", _tiny_aro_cfg(spatial_dim=3, use_witness=True), "mini"
        )
    )
    m_n8 = init_scaling_model(
        ScalingJobSpec(
            "n8", "aro", _tiny_aro_cfg(spatial_dim=8, use_witness=True), "mini"
        )
    )
    assert isinstance(m_n3, AROLanguageModel)
    assert isinstance(m_n8, AROLanguageModel)
    body3, body8 = (
        dict(m_n3.layers.named_parameters()),
        dict(m_n8.layers.named_parameters()),
    )
    assert body3.keys() == body8.keys()
    for name, val in body3.items():
        assert torch.equal(val, body8[name])


def test_copy_aro_body_weights_copies_body_but_not_embeddings() -> None:
    cfg = _tiny_aro_cfg(use_witness=True)
    src = init_scaling_model(
        ScalingJobSpec("s", "aro", cfg, "mini", body_seed=1, emb_seed=1)
    )
    dst = init_scaling_model(
        ScalingJobSpec("d", "aro", cfg, "mini", body_seed=2, emb_seed=2)
    )
    assert isinstance(src, AROLanguageModel)
    assert isinstance(dst, AROLanguageModel)
    emb_before = dst.token_emb.detach().clone()
    copy_aro_body_weights(src, dst)
    for (name, p_src), (_, p_dst) in zip(
        src.named_parameters(), dst.named_parameters(), strict=True
    ):
        if name != "token_emb":
            assert torch.equal(p_src, p_dst), name
    assert torch.equal(dst.token_emb, emb_before)


def test_freeze_embeddings_freezes_only_token_embeddings() -> None:
    aro = init_scaling_model(
        ScalingJobSpec("a", "aro", _tiny_aro_cfg(), "mini", freeze_embeddings=True)
    )
    gpt = init_scaling_model(
        ScalingJobSpec("g", "gpt", _TINY_GPT_CFG, "mini", freeze_embeddings=True)
    )
    assert isinstance(gpt, StandardGPTBaseline)
    for model in (aro, gpt):
        frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
        assert "token_emb" in frozen
        assert any(p.requires_grad for p in model.parameters())


def test_isometric_lift_preserves_outputs_exactly() -> None:
    m_n3 = init_scaling_model(
        ScalingJobSpec(
            "n3", "aro", _tiny_aro_cfg(spatial_dim=3, use_witness=True), "mini"
        )
    )
    assert isinstance(m_n3, AROLanguageModel)
    m64 = m_n3.to(dtype=torch.float64)
    lifted = isometrically_lift_aro(m64, target_dim=8, seed=19)
    assert lifted.cfg.spatial_dim == 8
    ids = torch.randint(0, 128, (2, 6), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        assert torch.allclose(m64.forward(ids), lifted.forward(ids), atol=1e-12)
    with pytest.raises(ValueError, match="must be >="):
        _ = isometrically_lift_aro(m64, target_dim=2)


def test_isometric_lift_rejects_recursive_and_frame_models() -> None:
    rec_cfg = {**_tiny_aro_cfg(), "use_recursive_mediator": True}
    rec = init_scaling_model(ScalingJobSpec("rec", "aro", rec_cfg, "mini"))
    _, v04_cfg = build_scaling_model_cfg(
        "aro_v04", "xs", spatial_dim=4, n_layers_override=1, vocab_size=128
    )
    v04_cfg.update(
        {"num_channels": 6, "n_heads": 2, "scalar_dim": 16, "max_seq_len": 8}
    )
    v04 = init_scaling_model(ScalingJobSpec("v4", "aro", v04_cfg, "mini"))
    for model in (rec, v04):
        assert isinstance(model, AROLanguageModel)
        with pytest.raises(ValueError, match="requires role/frame/recursive-disabled"):
            _ = isometrically_lift_aro(model, target_dim=8)


def test_hybrid_v04_embedding_seed_does_not_shift_body_init() -> None:
    _, v04_cfg = build_scaling_model_cfg(
        "aro_v04", "xs", spatial_dim=4, n_layers_override=1, vocab_size=128
    )
    v04_cfg.update(
        {"num_channels": 6, "n_heads": 2, "scalar_dim": 16, "max_seq_len": 8}
    )
    v04_a = init_scaling_model(
        ScalingJobSpec("v4a", "aro", v04_cfg, "mini", emb_seed=11, body_seed=22)
    )
    v04_b = init_scaling_model(
        ScalingJobSpec("v4b", "aro", v04_cfg, "mini", emb_seed=99, body_seed=22)
    )
    assert isinstance(v04_a, AROLanguageModel)
    assert v04_a.init_s is not None
    assert not torch.equal(v04_a.token_emb, v04_b.token_emb)
    for (ka, va), (kb, vb) in zip(
        v04_a.named_parameters(), v04_b.named_parameters(), strict=True
    ):
        assert ka == kb
        if ka not in {"token_emb", "output_emb"}:
            assert torch.equal(va, vb), ka


def test_resumed_and_reshaped_segments_match_uninterrupted_run(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs"
    base_spec = _tiny_segment_spec(subdir, milestone_steps=(2,))
    res_full = run_scaling_segment(
        base_spec, data_root=data_root, output_root=out_root, device="cpu"
    )
    assert res_full.completed is True
    assert res_full.end_step == 5
    assert len(res_full.saved_milestones) == 2

    seg1 = replace(base_spec, run_name="aro_split", segment_steps=2)
    res_s1 = run_scaling_segment(
        seg1, data_root=data_root, output_root=out_root, device="cpu"
    )
    assert res_s1.completed is False
    assert res_s1.end_step == 2
    res_s2 = run_scaling_segment(
        replace(seg1, resume_from="aro_split/resume_latest.pt", segment_steps=3),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert res_s2.completed is True
    assert res_s2.final_dev_nll == pytest.approx(res_full.final_dev_nll, abs=1e-12)

    # 4x1 vs 2x2 strided microbatching sees identical tokens, so training is identical.
    res_4x1 = run_scaling_segment(
        replace(
            base_spec,
            run_name="aro_4x1",
            microbatch_size=4,
            grad_accum_steps=1,
            milestone_steps=(),
        ),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert res_4x1.final_dev_nll == pytest.approx(res_full.final_dev_nll, abs=1e-11)

    cd_spec = replace(
        seg1,
        run_name="aro_split_cd4",
        resume_from="aro_split/resume_step_000002.pt",
        target_steps=4,
        segment_steps=2,
        cooldown_start_step=2,
        cooldown_steps=2,
        milestone_steps=(),
    )
    res_cd = run_scaling_segment(
        cd_spec, data_root=data_root, output_root=out_root, device="cpu"
    )
    assert res_cd.history[-1].lr == pytest.approx(cd_spec.resolved_min_lr)


def test_shape_benchmark_measures_sim_invariance_for_aro_only(
    packed_corpus: tuple[Path, str],
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(subdir)
    sb_aro = run_modal_shape_benchmark.local(
        spec.to_payload(),
        warmup_steps=1,
        timed_steps=1,
        data_root=str(data_root),
        device="cpu",
    )
    sim_err = sb_aro["sim_invariance_error"]
    assert isinstance(sim_err, float)
    assert sim_err <= 1e-6
    assert sb_aro["num_params"] == cast("int", sb_aro["num_embedding_params"]) + cast(
        "int", sb_aro["num_body_params"]
    )
    assert sb_aro["graph_parity_passed"] is True

    gpt_spec = replace(
        spec, model_kind="gpt", model_cfg=_TINY_GPT_CFG, precision="fp32"
    )
    sb_gpt = benchmark_scaling_shape(
        gpt_spec, data_root=data_root, warmup_steps=1, timed_steps=1, device="cpu"
    )
    assert sb_gpt.sim_invariance_error is None


def test_shape_benchmark_is_labelled_and_priced_by_launch_gpu(
    packed_corpus: tuple[Path, str],
) -> None:
    data_root, subdir = packed_corpus
    stale = _tiny_segment_spec(subdir, gpu="A100-40GB").to_payload()
    (launched,) = with_launch_gpu([stale], "L40S")
    assert stale["gpu"] == "A100-40GB"
    res = run_modal_shape_benchmark.local(
        launched, warmup_steps=0, timed_steps=1, data_root=str(data_root), device="cpu"
    )
    assert res["gpu_requested"] == "L40S"
    secs_per_mtok = 1_000_000.0 / float(str(res["tokens_per_sec"]))
    assert res["cost_per_million_tokens_usd"] == pytest.approx(
        estimate_run_cost_usd("L40S", secs_per_mtok)
    )


def test_parity_gate_candidate_follows_production_training_step(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    model_cfg = {**_tiny_aro_cfg(), "scalar_dim": 8}
    spec = _tiny_segment_spec(
        subdir,
        run_name="gate_vs_prod",
        model_cfg=model_cfg,
        target_steps=2,
        segment_steps=2,
        warmup_steps=0,
        eval_every=1,
        milestone_steps=(),
        optimizer_mode="muon_adamw",
        emb_weight_decay=0.0,
        grad_clip=1e-3,
    )
    prod = run_scaling_segment(
        spec, data_root=data_root, output_root=tmp_path, device="cpu"
    )
    # Every production step clipped, so the gate must reproduce the clipped update.
    assert all(h.grad_norm > spec.grad_clip for h in prod.history)
    prod_state = cast(
        "dict[str, torch.Tensor]",
        torch.load(prod.resume_checkpoint_path, weights_only=True)["model_state"],
    )

    corpus_dir = data_root / subdir
    train = load_token_tensor(
        corpus_dir / verify_corpus_manifest(corpus_dir).train.filename
    )
    shape = (spec.microbatch_size, spec.grad_accum_steps, spec.seq_len)
    b0, cur = build_step_microbatches(train, 0, 0, shape)
    b1, _ = build_step_microbatches(train, 1, cur, shape)
    pair = build_scaling_parity_pair(spec, torch.device("cpu"))
    assert isinstance(pair.cand_opt, HybridMuonAdamW)
    with highest_precision_scope():
        report = verify_training_parity(pair, [b0, b1])
    assert report.passed, report.failures
    for name, param in pair.cand_model.named_parameters():
        assert torch.equal(param.detach(), prod_state[name]), name


def test_modal_segment_commits_volume_and_reloads_missing_resume(
    tmp_path: Path, packed_corpus: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs_gpt"
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    threads_before = torch.get_num_threads()
    # The Modal volume is a cloud boundary: a fake reload "syncs" a checkpoint written elsewhere.
    commits: list[bool] = []
    reloads: list[bool] = []

    def _reload() -> None:
        reloads.append(True)
        _ = (out_root / "synced.pt").write_bytes(
            (out_root / "gpt_mini" / "resume_latest.pt").read_bytes()
        )

    monkeypatch.setattr(
        "aro.train.modal_train._runs_vol.commit", lambda: commits.append(True)
    )
    monkeypatch.setattr("aro.train.modal_train._runs_vol.reload", _reload)
    gpt_spec = _tiny_segment_spec(
        subdir,
        run_name="gpt_mini",
        model_kind="gpt",
        model_cfg=_TINY_GPT_CFG,
        target_steps=2,
        segment_steps=2,
        grad_accum_steps=1,
        eval_every=2,
        precision="fp32",
    )
    res = run_modal_scaling_segment.local(
        gpt_spec.to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert res["completed"] is True
    assert (commits, reloads) == ([True], [])
    assert torch.get_num_threads() == threads_before
    assert "TRITON_LIBDEVICE_PATH" not in os.environ

    # Resuming from a checkpoint already present locally needs no reload.
    _ = run_modal_scaling_segment.local(
        replace(
            gpt_spec,
            target_steps=3,
            segment_steps=1,
            resume_from="gpt_mini/resume_latest.pt",
        ).to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert (len(commits), reloads) == (2, [])

    # A missing resume checkpoint triggers a volume reload before training resumes.
    res_synced = run_modal_scaling_segment.local(
        replace(
            gpt_spec, target_steps=4, segment_steps=1, resume_from="synced.pt"
        ).to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert (len(commits), reloads) == (3, [True])
    assert res_synced["end_step"] == 4

    _ = run_modal_scaling_segment.local(
        replace(gpt_spec, run_name="gpt_nocommit").to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=False,
    )
    assert len(commits) == 3


def test_compiled_modal_segment_persists_portable_compile_cache(
    tmp_path: Path, packed_corpus: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs_compiled"
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    commits: list[bool] = []
    monkeypatch.setattr(
        "aro.train.modal_train._runs_vol.commit", lambda: commits.append(True)
    )
    gpt_spec = _tiny_segment_spec(
        subdir,
        run_name="gpt_compiled",
        model_kind="gpt",
        model_cfg=_TINY_GPT_CFG,
        target_steps=1,
        segment_steps=1,
        grad_accum_steps=1,
        eval_every=1,
        eval_batches=1,
        precision="fp32",
        use_compile=True,
    )
    res = run_modal_scaling_segment.local(
        gpt_spec.to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    eager = run_scaling_segment(
        replace(gpt_spec, run_name="gpt_eager", use_compile=False),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert float(str(res["final_dev_nll"])) == pytest.approx(
        eager.final_dev_nll, abs=1e-5
    )
    artifacts = list((out_root / ".compile_artifacts_strict").glob("*.bin"))
    assert len(artifacts) == 1
    assert artifacts[0].stat().st_size > 0
    assert commits == [True]

    # A compiled shape benchmark also commits the volume to persist compiler caches.
    _ = run_modal_shape_benchmark.local(
        gpt_spec.to_payload(),
        warmup_steps=1,
        timed_steps=1,
        data_root=str(data_root),
        device="cpu",
    )
    assert commits == [True, True]


def test_cuda_graph_runner_rejects_non_positive_accumulation() -> None:
    model = StandardGPTBaseline(
        GPTConfig(vocab_size=16, max_seq_len=8, d_model=8, n_layers=1, n_heads=2)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.zeros((2, 4), dtype=torch.long)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _ = CudaGraphStepRunner(
            lambda x, _y: model.forward(x).sum(), opt, (ids, ids), grad_accum_steps=0
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA Graph capture requires a CUDA device"
)
def test_cuda_graph_accumulation_matches_eager_training(
    packed_corpus: tuple[Path, str],
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(subdir, precision="fp32", use_cuda_graph=True)
    report = benchmark_scaling_shape(
        spec, data_root=data_root, warmup_steps=1, timed_steps=1, device="cuda"
    )
    assert report.use_cuda_graph is True
    assert report.graph_parity_passed is True
    assert report.peak_vram_mib > 0.0


def test_resume_rejects_mismatched_tokenizer_corpus_or_reader(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs_guards"
    spec = _tiny_segment_spec(
        subdir,
        run_name="guard_run",
        target_steps=1,
        segment_steps=1,
        grad_accum_steps=1,
        warmup_steps=1,
        eval_every=1,
        eval_batches=1,
    )
    _ = run_scaling_segment(
        spec, data_root=data_root, output_root=out_root, device="cpu"
    )
    saved = cast(
        "dict[str, object]",
        torch.load(
            out_root / "guard_run" / "resume_latest.pt",
            map_location="cpu",
            weights_only=False,
        ),
    )
    unfinished = replace(spec, target_steps=2)
    for field, match in (
        ("tokenizer_hash", "tokenizer_hash"),
        ("corpus_manifest_hash", "corpus_manifest_hash"),
    ):
        torch.save({**saved, field: "bad"}, out_root / f"bad_{field}.pt")
        with pytest.raises(ValueError, match=match):
            _ = run_scaling_segment(
                replace(unfinished, resume_from=f"bad_{field}.pt"),
                data_root=data_root,
                output_root=out_root,
                device="cpu",
            )
    with pytest.raises(ValueError, match="batch_reader_mode"):
        _ = run_scaling_segment(
            replace(
                unfinished,
                resume_from="guard_run/resume_latest.pt",
                batch_reader_mode="contiguous",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )


def test_divergent_training_fails_loudly(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="nan_run",
        model_kind="gpt",
        model_cfg=_TINY_GPT_CFG,
        target_steps=2,
        segment_steps=2,
        grad_accum_steps=1,
        warmup_steps=1,
        eval_every=2,
        eval_batches=1,
        peak_lr=float("inf"),
        precision="fp32",
    )
    with pytest.raises(RuntimeError, match="Non-finite training state"):
        _ = run_scaling_segment(
            spec, data_root=data_root, output_root=tmp_path, device="cpu"
        )


def test_current_git_revision_outside_and_inside_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert current_git_revision() == "unknown"
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    for cmd in (
        ["init", "-q"],
        [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.com",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "init",
        ],
    ):
        _ = subprocess.run([git, *cmd], check=True, cwd=tmp_path)  # noqa: S603
    expected = subprocess.check_output(  # noqa: S603
        [git, "rev-parse", "--short", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    assert current_git_revision() == expected


@pytest.mark.parametrize("size", [49152, 65536, 65537])
def test_local_large_bpe_roundtrip(tmp_path: Path, size: int) -> None:
    """Use a local tokenizer with a custom nonzero separator and the highest possible ID."""
    vocab = {str(i): i for i in range(size - 2)}
    vocab.update({"<end>": size - 2, "a": size - 1})
    tok = Tokenizer(models.BPE(vocab, []))
    cast("Callable[[int], None]", tok.enable_truncation)(1)
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    cfg = PackedCorpusConfig(
        output_dir=tmp_path,
        corpus_name="local",
        tokenizer_path=path,
        dev_tokens=0,
        final_tokens=0,
        max_train_tokens=9,
        eod_marker="<end>",
    )
    manifest = pack_document_corpus(["aa"] * 3, cfg)
    assert manifest.vocab_size == size
    assert manifest.eod_token_id == size - 2
    data = load_token_tensor(tmp_path / manifest.train.filename)
    assert data.dtype == (torch.uint16 if size <= 65536 else torch.uint32)
    x, y, _ = next_strided_packed_batch(data, 0, 1, 8)
    assert x[(0, 0)].item() == size - 1
    assert y[(0, 1)].item() == size - 2
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_scaling_packed_eod_training(
    packed_corpus: tuple[Path, str], tmp_path: Path
) -> None:
    root, subdir = packed_corpus
    model_cfg = _tiny_aro_cfg() | {"eod_token_id": 0}
    spec = _tiny_segment_spec(subdir, model_cfg=model_cfg, segment_steps=1)
    _ = run_scaling_segment(spec, data_root=root, output_root=tmp_path, device="cpu")
    small_vocab = replace(spec, model_cfg=model_cfg | {"vocab_size": 8})
    with pytest.raises(ValueError, match="does not cover the packed tokenizer"):
        _ = run_scaling_segment(
            small_vocab, data_root=root, output_root=tmp_path, device="cpu"
        )
    wrong = replace(spec, model_cfg=model_cfg | {"eod_token_id": 1})
    with pytest.raises(ValueError, match="EOD"):
        _ = run_scaling_segment(
            wrong, data_root=root, output_root=tmp_path, device="cpu"
        )


def test_gpt_scaling_spec_on_an_eod_corpus_isolates_documents(
    packed_corpus: tuple[Path, str], tmp_path: Path
) -> None:
    root, subdir = packed_corpus
    eod = verify_corpus_manifest(root / subdir).eod_token_id
    kind, gpt_cfg = build_scaling_model_cfg("gpt", "xs", n_layers_override=1, vocab_size=_VOCAB, eod_token_id=eod)
    spec = _tiny_segment_spec(subdir, model_kind=kind, model_cfg=gpt_cfg | {"max_seq_len": 8}, segment_steps=1)
    model = init_scaling_model(spec).double().eval()
    # Changing the first document leaves every prediction in the second document unchanged.
    doc_b = [5, 6, 7]
    ids_a = torch.tensor([[3, 4, eod, *doc_b]])
    ids_c = torch.tensor([[9, 8, eod, *doc_b]])
    with torch.no_grad():
        out_a, out_c = model.forward(ids_a), model.forward(ids_c)
    assert torch.equal(out_a[:, 3:], out_c[:, 3:])
    assert not torch.equal(out_a[:, :2], out_c[:, :2])
    _ = run_scaling_segment(spec, data_root=root, output_root=tmp_path, device="cpu")
    wrong = replace(spec, model_cfg=spec.model_cfg | {"eod_token_id": eod + 1})
    with pytest.raises(ValueError, match="EOD"):
        _ = run_scaling_segment(wrong, data_root=root, output_root=tmp_path, device="cpu")
    with pytest.raises(ValueError, match="flat model"):
        _ = build_scaling_model_cfg("aro_c", "xs", vocab_size=_VOCAB, eod_token_id=eod)


def test_sharded_v4_two_phase_main_to_extension_resume(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "data" / "v4_tiny"
    vocab_size = write_tiny_sota_v4_corpus(corpus_dir)
    out_root = tmp_path / "runs"
    mcfg = _tiny_aro_cfg() | {"vocab_size": vocab_size, "max_seq_len": 16, "eod_token_id": 0}
    main_spec = ScalingJobSpec.from_payload(
        _tiny_segment_spec(
            "v4_tiny",
            run_name="v4_main",
            model_cfg=mcfg,
            target_steps=2,
            segment_steps=2,
            microbatch_size=2,
            grad_accum_steps=2,
            seq_len=8,
            eval_every=2,
            eval_batches=1,
            precision="fp32",
        ).to_payload()
        | {"corpus_phase": "main", "fast_hopper": False}
    )
    r_main = run_scaling_segment(main_spec, data_root=tmp_path / "data", output_root=out_root, device="cpu")
    assert r_main.completed is True
    assert r_main.data_cursor == 2
    assert r_main.distinct_tokens_seen == 64

    # Transition seamlessly to extension phase (`L=16`, `reset_data_cursor=True`) with WSD cooldown.
    ext_spec = replace(
        main_spec,
        run_name="v4_ext",
        corpus_phase="extension",
        target_steps=4,
        segment_steps=2,
        microbatch_size=2,
        grad_accum_steps=1,
        seq_len=16,
        cooldown_start_step=2,
        cooldown_steps=2,
        resume_from="v4_main/resume_latest.pt",
        reset_data_cursor=True,
    )
    r_ext = run_scaling_segment(ext_spec, data_root=tmp_path / "data", output_root=out_root, device="cpu")
    assert r_ext.completed is True
    assert r_ext.end_step == 4
    assert r_ext.data_cursor == 2
    assert r_ext.tokens_seen == 128
    assert r_ext.distinct_tokens_seen == 128

    # Sharded corpora read strided blocks only; a contiguous request is an error, not ignored.
    with pytest.raises(ValueError, match="supports only batch_reader_mode='strided'"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v4_contig", batch_reader_mode="contiguous"),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )

    # Reject unknown corpus_phase or mismatched block shape cleanly.
    with pytest.raises(ValueError, match="corpus_phase"):
        _ = ScalingJobSpec.from_payload(main_spec.to_payload() | {"corpus_phase": "bad"})
    with pytest.raises(ValueError, match="Sharded block batch shape"):
        _ = run_scaling_segment(
            replace(ext_spec, run_name="v4_bad_shape", microbatch_size=1, resume_from=None),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )


_RESUME_PAYLOAD_KEYS = [
    "batch_reader_mode",
    "code_revision",
    "corpus_manifest_hash",
    "data_cursor",
    "data_order_seed",
    "distinct_tokens_seen",
    "global_step",
    "history",
    "model_config",
    "model_state",
    "optimizer_state",
    "precision",
    "python_rng_state",
    "schedule_state",
    "tokenizer_hash",
    "tokens_seen",
    "torch_cpu_rng_state",
    "torch_cuda_rng_state",
    "training_config",
]
_MILESTONE_PAYLOAD_KEYS = [
    "model_cfg",
    "model_kind",
    "precision",
    "state_dict",
    "summary",
    "training_seq_len",
]


def _load_payload(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", torch.load(path, map_location="cpu", weights_only=True))


def test_checkpoint_payloads_keep_their_keys_and_resume_bitwise(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    """Pin the payload layout live runs resume from (`resume_latest.pt`, `step_NNNNNN.pt`)."""
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="pinned",
        model_cfg={**_tiny_aro_cfg(), "scalar_dim": 8},
        optimizer_mode="muon_adamw",
        target_steps=4,
        segment_steps=2,
        milestone_steps=(2, 4),
        eval_every=1,
    )
    first = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cpu")
    run_dir = tmp_path / "pinned"
    resume = _load_payload(run_dir / "resume_latest.pt")
    assert sorted(resume) == _RESUME_PAYLOAD_KEYS
    assert sorted(_load_payload(run_dir / "resume_step_000002.pt")) == _RESUME_PAYLOAD_KEYS
    assert sorted(cast("dict[str, object]", resume["optimizer_state"])) == ["adamw", "muon"]
    assert sorted(cast("dict[str, object]", resume["training_config"])) == sorted(
        f.name for f in fields(ScalingJobSpec)
    )
    milestone = _load_payload(run_dir / "step_000002.pt")
    assert sorted(milestone) == _MILESTONE_PAYLOAD_KEYS
    assert sorted(cast("dict[str, object]", milestone["summary"])) == [
        "corpus_manifest_hash",
        "dev_bpb",
        "dev_nll",
        "distinct_tokens_seen",
        "step",
        "tokenizer_hash",
        "tokens_seen",
    ]
    assert sorted(cast("dict[str, object]", milestone["state_dict"])) == sorted(
        cast("dict[str, object]", resume["model_state"])
    )
    assert first.end_step == 2

    resumed = run_scaling_segment(
        replace(spec, resume_from="pinned/resume_latest.pt"),
        data_root=data_root,
        output_root=tmp_path,
        device="cpu",
    )
    whole = run_scaling_segment(
        replace(spec, run_name="pinned_whole", segment_steps=4),
        data_root=data_root,
        output_root=tmp_path,
        device="cpu",
    )
    assert resumed.end_step == whole.end_step == 4
    assert resumed.final_dev_nll == whole.final_dev_nll
    assert [h.train_loss for h in resumed.history] == [h.train_loss for h in whole.history]


def test_finished_segment_rerun_returns_stored_result_without_rewriting(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(subdir, run_name="done", target_steps=2, segment_steps=2)
    first = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cpu")
    run_dir = tmp_path / "done"
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}

    rerun = replace(spec, resume_from="done/resume_latest.pt")
    again = run_scaling_segment(rerun, data_root=data_root, output_root=tmp_path, device="cpu")
    assert again == first
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before

    result_path = run_dir / "segment_result.json"
    stored = cast("dict[str, object]", json.loads(result_path.read_text(encoding="utf-8")))
    stale = stored | {"end_step": 1}
    _ = result_path.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="Stored segment result ends at step 1"):
        _ = run_scaling_segment(rerun, data_root=data_root, output_root=tmp_path, device="cpu")
    result_path.unlink()
    with pytest.raises(ValueError, match="holds no stored segment result"):
        _ = run_scaling_segment(rerun, data_root=data_root, output_root=tmp_path, device="cpu")


@pytest.mark.parametrize("fast_hopper", [False, True])
def test_shape_benchmark_trains_exactly_like_the_production_segment(
    tmp_path: Path, packed_corpus: tuple[Path, str], *, fast_hopper: bool
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="bench_vs_prod",
        model_cfg={**_tiny_aro_cfg(), "scalar_dim": 8},
        precision="fp32",
        target_steps=2,
        segment_steps=2,
        eval_every=1,
        fast_hopper=fast_hopper,
    )
    prod = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cpu")
    bench = benchmark_scaling_shape(
        spec, data_root=data_root, warmup_steps=1, timed_steps=1, device="cpu"
    )
    assert bench.fast_hopper is fast_hopper
    assert bench.final_loss == prod.history[-1].train_loss


def test_muon_adamw_puts_gpt_hidden_projections_on_muon_and_needs_eligible_params() -> None:
    gpt = StandardGPTBaseline(GPTConfig.from_dict(_TINY_GPT_CFG))
    opt = build_model_optimizer(gpt, ModelOptimizerConfig(optimizer_mode="muon_adamw"))
    assert isinstance(opt, HybridMuonAdamW)
    assert opt.muon is not None
    muon_ids = {id(p) for g in opt.muon.param_groups for p in cast("list[torch.Tensor]", g["params"])}
    on_muon = sorted(name for name, p in gpt.named_parameters() if id(p) in muon_ids)
    assert on_muon == [
        f"layers.0.{proj}.weight" for proj in ("w12", "w3", "w_o", "w_qkv")
    ]

    aro_no_scalar = AROLanguageModel(AROLMConfig.from_dict(_tiny_aro_cfg()))
    with pytest.raises(ValueError, match="found no Muon-eligible parameters"):
        _ = build_model_optimizer(aro_no_scalar, ModelOptimizerConfig(optimizer_mode="muon_adamw"))


_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")


@_NEEDS_CUDA
def test_cuda_shape_benchmark_fast_hopper_follows_production_segment(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="cuda_bench_vs_prod",
        model_cfg={**_tiny_aro_cfg(), "scalar_dim": 8},
        precision="fp32",
        target_steps=4,
        segment_steps=4,
        warmup_steps=1,
        eval_every=1,
        use_cuda_graph=True,
        fast_hopper=True,
    )
    prod = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cuda")
    bench = benchmark_scaling_shape(
        spec, data_root=data_root, warmup_steps=3, timed_steps=1, device="cuda"
    )
    assert bench.use_cuda_graph
    assert bench.fast_hopper
    assert bench.final_loss == pytest.approx(prod.history[-1].train_loss, rel=1e-4)
    assert math.isfinite(bench.graph_vs_eager_loss_diff)


@_NEEDS_CUDA
def test_cuda_gpt_muon_adamw_segment_trains_finitely(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="cuda_gpt_muon",
        model_kind="gpt",
        model_cfg={**_TINY_GPT_CFG, "d_model": 256, "n_heads": 4},
        precision="fp32",
        target_steps=4,
        segment_steps=4,
        warmup_steps=1,
        eval_every=2,
        optimizer_mode="muon_adamw",
        use_cuda_graph=True,
        fast_hopper=True,
    )
    res = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cuda")
    assert res.completed
    assert all(math.isfinite(h.train_loss) for h in res.history)


_SHA = "ab" * 32


def _block(**overrides: object) -> StridedBlock:
    fields_: dict[str, object] = {
        "block_id": 0,
        "filename": "main/shard_000.bin",
        "binary_sha256": _SHA,
        "tokenizer_sha256": _SHA,
        "byte_table_sha256": _SHA,
        "source_revision": "r",
        "document_provenance": "p",
        "deduplication": "d",
        "token_count": 65,
        "streams": 2,
        "seq_len": 4,
    }
    return StridedBlock(**(fields_ | overrides))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"reader_version": "strided_v2"}, "Unsupported reader"),
        ({"token_count": 8}, "insufficient tokens"),
        ({"filename": "../escape.bin"}, "corpus-relative filename"),
        ({"binary_sha256": "xyz"}, "Invalid SHA-256"),
        ({"deduplication": ""}, "Missing block provenance"),
    ],
)
def test_strided_block_rejects_invalid_manifest_entries(
    override: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = _block(**override)


def test_block_manifest_rejects_empty_or_duplicate_chains() -> None:
    with pytest.raises(ValueError, match="nonempty immutable block sequence"):
        _ = BlockManifest(())
    first = _block()
    dup = _block(block_id=1, previous_manifest_sha256=first.manifest_sha256)
    with pytest.raises(ValueError, match="Duplicate training block"):
        _ = BlockManifest((first, dup))


def test_strided_block_reader_rejects_truncated_or_altered_shards(tmp_path: Path) -> None:
    data = torch.arange(65, dtype=torch.int16).numpy().tobytes()
    shard = tmp_path / "main" / "shard_000.bin"
    shard.parent.mkdir(parents=True)
    _ = shard.write_bytes(data[:-2])
    with pytest.raises(ValueError, match="Block 0 length mismatch"):
        _ = StridedBlockReader(tmp_path, BlockManifest((_block(),))).batch(0)
    _ = shard.write_bytes(data)
    with pytest.raises(ValueError, match="Block 0 SHA-256 mismatch"):
        _ = StridedBlockReader(tmp_path, BlockManifest((_block(),))).batch(0)
