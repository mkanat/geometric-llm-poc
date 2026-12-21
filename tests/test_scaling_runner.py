"""Tests for the scaling runner, WSD schedule, packed batch readers, and N-sweep controls."""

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
from torch import nn

from aro.data.scaling_corpus import (
    EOD_MARKER,
    PackedCorpusConfig,
    pack_document_corpus,
    verify_corpus_manifest,
)
from aro.kernels import fast_hopper_mode
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import (
    HybridMuonAdamW,
    ModelOptimizerConfig,
    backward_loss,
    build_model_optimizer,
    ensure_adamw_fused_flag,
    step_optimizer,
)
from aro.train.modal_train import run_modal_scaling_segment
from aro.train.scaling_runner import (
    ScalingJobSpec,
    check_cost_admission,
    copy_aro_body_weights,
    current_git_revision,
    init_scaling_model,
    run_scaling_segment,
)
from aro.train.train_lm import (
    BlockManifest,
    CudaGraphStepRunner,
    StridedBlock,
    StridedBlockReader,
    WsdSchedule,
    build_step_microbatches,
    is_wsd_stable_step,
    load_token_tensor,
    next_packed_batch,
    next_strided_packed_batch,
    wsd_lr,
)
from tests.tiny_corpus import write_tiny_sota_v4_corpus

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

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
    *,
    spatial_dim: int = 4,
    emergent_frame_dim: int | None = None,
    scalar_dim: int = 8,
    eod_token_id: int | None = None,
) -> dict[str, object]:
    return {
        "vocab_size": _VOCAB,
        "max_seq_len": 8,
        "num_channels": 8,
        "spatial_dim": spatial_dim,
        "emergent_frame_dim": (
            spatial_dim if emergent_frame_dim is None else emergent_frame_dim
        ),
        "n_layers": 1,
        "n_heads": 2,
        "scalar_dim": scalar_dim,
        "scalar_mult": 2,
        "eod_token_id": eod_token_id,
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
    assert _rows(xb_w) == [[15, 16, 17, 18], [19, 0, 1, 2]]
    assert _rows(yb_w) == [[16, 17, 18, 19], [0, 1, 2, 3]]
    with pytest.raises(ValueError, match="need at least"):
        _ = next_packed_batch(data[:4], 0, batch_size=2, seq_len=4)


def test_step_microbatches_are_invariant_to_accumulation_split() -> None:
    big = torch.arange(0, 257, dtype=torch.long).to(torch.uint16)
    for mode in ("strided", "contiguous"):
        mb_4x1, cur_4x1 = build_step_microbatches(
            big, 16, (4, 1, 4), reader_mode=mode
        )
        mb_2x2, cur_2x2 = build_step_microbatches(
            big, 16, (2, 2, 4), reader_mode=mode
        )
        mb_1x4, _ = build_step_microbatches(big, 16, (1, 4, 4), reader_mode=mode)
        assert cur_4x1 == cur_2x2
        assert [len(mb_4x1), len(mb_2x2), len(mb_1x4)] == [1, 2, 4]
        for split in (mb_2x2, mb_1x4):
            assert torch.equal(mb_4x1[0][0], torch.cat([x for x, _ in split], dim=0))
            assert torch.equal(mb_4x1[0][1], torch.cat([y for _, y in split], dim=0))
        assert torch.equal(mb_4x1[0][1][:, :-1], mb_4x1[0][0][:, 1:])
    # Resetting cursor to 0 resets strided batching back to step 0 (reset_data_cursor=True).
    mb_step0, cur1 = build_step_microbatches(big, 0, (4, 1, 4), reader_mode="strided")
    mb_step1, _ = build_step_microbatches(big, cur1, (4, 1, 4), reader_mode="strided")
    assert not torch.equal(mb_step0[0][0], mb_step1[0][0])
    mb_reset, _ = build_step_microbatches(big, 0, (4, 1, 4), reader_mode="strided")
    assert torch.equal(mb_step0[0][0], mb_reset[0][0])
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
    )
    assert ScalingJobSpec.from_payload(spec_exp.to_payload()) == spec_exp
    assert spec.resolved_min_lr == pytest.approx(0.1 * spec.peak_lr)
    assert spec_exp.resolved_min_lr == pytest.approx(1e-4)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"bogus_key": 123}, "Unknown ScalingJobSpec keys"),
        ({"model_kind": "cnn"}, "Unsupported model_kind"),
        ({"model_kind": "gpt"}, "Unsupported model_kind"),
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


def test_body_init_is_independent_of_spatial_dim() -> None:
    m_n3 = init_scaling_model(
        ScalingJobSpec(
            "n3",
            "aro",
            _tiny_aro_cfg(spatial_dim=3, emergent_frame_dim=3),
            "mini",
        )
    )
    m_n8 = init_scaling_model(
        ScalingJobSpec(
            "n8",
            "aro",
            _tiny_aro_cfg(spatial_dim=8, emergent_frame_dim=3),
            "mini",
        )
    )
    body3, body8 = (
        dict(m_n3.layers.named_parameters()),
        dict(m_n8.layers.named_parameters()),
    )
    assert body3.keys() == body8.keys()
    for name, val in body3.items():
        assert torch.equal(val, body8[name])


def test_copy_aro_body_weights_copies_body_but_not_embeddings() -> None:
    cfg = _tiny_aro_cfg()
    src = init_scaling_model(
        ScalingJobSpec("s", "aro", cfg, "mini", body_seed=1, emb_seed=1)
    )
    dst = init_scaling_model(
        ScalingJobSpec("d", "aro", cfg, "mini", body_seed=2, emb_seed=2)
    )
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
    frozen = [n for n, p in aro.named_parameters() if not p.requires_grad]
    assert frozen == ["token_emb"]
    assert any(p.requires_grad for p in aro.parameters())


def test_embedding_seed_does_not_shift_body_init() -> None:
    cfg = _tiny_aro_cfg(spatial_dim=4, scalar_dim=16)
    m_a = init_scaling_model(
        ScalingJobSpec("a", "aro", cfg, "mini", emb_seed=11, body_seed=22)
    )
    m_b = init_scaling_model(
        ScalingJobSpec("b", "aro", cfg, "mini", emb_seed=99, body_seed=22)
    )
    assert not torch.equal(m_a.token_emb, m_b.token_emb)
    for (ka, va), (kb, vb) in zip(
        m_a.named_parameters(), m_b.named_parameters(), strict=True
    ):
        assert ka == kb
        if ka != "token_emb":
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


def test_modal_segment_commits_volume_and_reloads_missing_resume(
    tmp_path: Path, packed_corpus: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs_aro"
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    threads_before = torch.get_num_threads()
    # The Modal volume is a cloud boundary: a fake reload "syncs" a checkpoint written elsewhere.
    commits: list[bool] = []
    reloads: list[bool] = []

    def _reload() -> None:
        reloads.append(True)
        _ = (out_root / "synced.pt").write_bytes(
            (out_root / "aro_mini" / "resume_latest.pt").read_bytes()
        )

    monkeypatch.setattr(
        "aro.train.modal_train._runs_vol.commit", lambda: commits.append(True)
    )
    monkeypatch.setattr("aro.train.modal_train._runs_vol.reload", _reload)
    aro_spec = _tiny_segment_spec(
        subdir,
        run_name="aro_mini",
        target_steps=2,
        segment_steps=2,
        grad_accum_steps=1,
        eval_every=2,
        precision="fp32",
    )
    res = run_modal_scaling_segment.local(
        aro_spec.to_payload(),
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
            aro_spec,
            target_steps=3,
            segment_steps=1,
            resume_from="aro_mini/resume_latest.pt",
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
            aro_spec, target_steps=4, segment_steps=1, resume_from="synced.pt"
        ).to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert (len(commits), reloads) == (3, [True])
    assert res_synced["end_step"] == 4

    _ = run_modal_scaling_segment.local(
        replace(aro_spec, run_name="aro_nocommit").to_payload(),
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
    aro_spec = _tiny_segment_spec(
        subdir,
        run_name="aro_compiled",
        target_steps=1,
        segment_steps=1,
        grad_accum_steps=1,
        eval_every=1,
        eval_batches=1,
        precision="fp32",
        use_compile=True,
    )
    res = run_modal_scaling_segment.local(
        aro_spec.to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    eager = run_scaling_segment(
        replace(aro_spec, run_name="aro_eager", use_compile=False),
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

    # A second compiled segment hits the persisted cache artifact cleanly.
    res2 = run_modal_scaling_segment.local(
        replace(aro_spec, run_name="aro_compiled_hit").to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
        commit_volume=True,
    )
    assert float(str(res2["final_dev_nll"])) == pytest.approx(
        eager.final_dev_nll, abs=1e-5
    )
    assert commits == [True, True]


def test_cuda_graph_runner_rejects_non_positive_accumulation() -> None:
    model = AROLanguageModel(AROLMConfig.from_dict(_tiny_aro_cfg()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.zeros((2, 4), dtype=torch.long)
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _ = CudaGraphStepRunner(
            model.forward_loss, opt, (ids, ids), grad_accum_steps=0
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA Graph capture requires a CUDA device"
)
def test_cuda_graph_accumulation_matches_eager_training(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    eager_spec = _tiny_segment_spec(
        subdir,
        run_name="cuda_eager",
        target_steps=2,
        segment_steps=2,
        precision="fp32",
        use_cuda_graph=False,
    )
    graph_spec = replace(eager_spec, run_name="cuda_graph", use_cuda_graph=True)
    eager = run_scaling_segment(
        eager_spec, data_root=data_root, output_root=tmp_path, device="cuda"
    )
    graphed = run_scaling_segment(
        graph_spec, data_root=data_root, output_root=tmp_path, device="cuda"
    )
    assert graphed.peak_vram_mib > 0.0
    assert graphed.final_dev_nll == pytest.approx(eager.final_dev_nll, abs=1e-5)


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
        target_steps=2,
        segment_steps=2,
        grad_accum_steps=1,
        warmup_steps=1,
        eval_every=2,
        eval_batches=1,
        peak_lr=float("inf"),
        precision="fp32",
    )
    with pytest.raises(RuntimeError, match="Non-finite"):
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
            "-c",
            "commit.gpgsign=false",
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


def test_scaling_packed_eod_training_and_document_isolation(
    packed_corpus: tuple[Path, str], tmp_path: Path
) -> None:
    root, subdir = packed_corpus
    eod = verify_corpus_manifest(root / subdir).eod_token_id
    model_cfg = _tiny_aro_cfg(eod_token_id=eod)
    spec = _tiny_segment_spec(subdir, model_cfg=model_cfg, segment_steps=1)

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
    small_vocab = replace(spec, model_cfg=model_cfg | {"vocab_size": 8})
    with pytest.raises(ValueError, match="does not match packed tokenizer"):
        _ = run_scaling_segment(
            small_vocab, data_root=root, output_root=tmp_path, device="cpu"
        )
    wrong = replace(spec, model_cfg=model_cfg | {"eod_token_id": eod + 1})
    with pytest.raises(ValueError, match="EOD"):
        _ = run_scaling_segment(
            wrong, data_root=root, output_root=tmp_path, device="cpu"
        )


def test_sharded_v4_two_phase_main_to_extension_resume(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "data" / "v4_tiny"
    vocab_size = write_tiny_sota_v4_corpus(corpus_dir)
    out_root = tmp_path / "runs"
    mcfg = _tiny_aro_cfg(eod_token_id=0) | {"vocab_size": vocab_size, "max_seq_len": 16}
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
    r_main = run_scaling_segment(
        main_spec, data_root=tmp_path / "data", output_root=out_root, device="cpu"
    )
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
    r_ext = run_scaling_segment(
        ext_spec, data_root=tmp_path / "data", output_root=out_root, device="cpu"
    )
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
    with pytest.raises(ValueError, match="positive multiple of block streams"):
        _ = run_scaling_segment(
            replace(ext_spec, run_name="v4_bad_shape", microbatch_size=1, resume_from=None),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    # Verify multi-read global batch (`2 * block_streams`), adamw_lr_scale, and finished-run lineage validation.
    r_double = run_scaling_segment(
        replace(
            main_spec,
            run_name="v4_double_batch",
            target_steps=1,
            segment_steps=1,
            microbatch_size=4,
            grad_accum_steps=2,
            optimizer_mode="muon_adamw",
            adamw_lr_scale=0.67,
            eval_every=1,
        ),
        data_root=tmp_path / "data",
        output_root=out_root,
        device="cpu",
    )
    assert r_double.completed is True
    assert r_double.data_cursor == 2
    assert r_double.history[-1].dev_bpb_kind == "exact_target_bytes"
    # Finished-run shortcut MUST validate model_config / reader mode before returning cached result!
    with pytest.raises(ValueError, match="batch_reader_mode"):
        _ = run_scaling_segment(
            replace(
                main_spec,
                run_name="v4_main",
                resume_from="v4_main/resume_latest.pt",
                batch_reader_mode="contiguous",
            ),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="model_config"):
        _ = run_scaling_segment(
            replace(
                main_spec,
                run_name="v4_main",
                resume_from="v4_main/resume_latest.pt",
                model_cfg=mcfg | {"n_layers": 2},
            ),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="usable updates"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v4_too_long", target_steps=999, segment_steps=999),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="adamw_lr_scale"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v4_bad_scale", adamw_lr_scale=0.0),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )


_RESUME_PAYLOAD_KEYS = [
    "attempt_id",
    "batch_reader_mode",
    "code_revision",
    "corpus_manifest_hash",
    "cumulative_clipped_steps",
    "data_cursor",
    "data_order_seed",
    "distinct_tokens_seen",
    "global_step",
    "history",
    "lineage_sha256",
    "model_config",
    "model_state",
    "nonfinite_events",
    "optimizer_state",
    "parent_checkpoint_sha256",
    "phase_origin_checkpoint_sha256",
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
        model_cfg=_tiny_aro_cfg(scalar_dim=8),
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
        "attempt_id",
        "corpus_manifest_hash",
        "dev_bpb",
        "dev_nll",
        "dev_scored_targets",
        "dev_scored_utf8_bytes",
        "distinct_tokens_seen",
        "lineage_sha256",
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

    # Stale/missing segment results recover cleanly from checkpoint history without wiping results.
    result_path = run_dir / "segment_result.json"
    step_res = run_dir / "segment_result_step_000002.json"
    stored = cast("dict[str, object]", json.loads(result_path.read_text(encoding="utf-8")))
    stale = stored | {"end_step": 1}
    _ = result_path.write_text(json.dumps(stale), encoding="utf-8")
    repaired = run_scaling_segment(rerun, data_root=data_root, output_root=tmp_path, device="cpu")
    assert repaired == first
    result_path.unlink()
    if step_res.is_file():
        step_res.unlink()
    recovered = run_scaling_segment(rerun, data_root=data_root, output_root=tmp_path, device="cpu")
    assert recovered.completed is True
    assert recovered.end_step == 2
    assert recovered.final_dev_nll == first.final_dev_nll


def test_fast_hopper_cpu_segment_runs_finitely_with_muon_adamw(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="fast_hopper_cpu",
        precision="fp32",
        target_steps=2,
        segment_steps=2,
        eval_every=1,
        optimizer_mode="muon_adamw",
        emb_weight_decay=0.0,
        fast_hopper=True,
    )
    res = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cpu")
    assert res.completed is True
    assert all(math.isfinite(h.train_loss) for h in res.history)


def test_muon_adamw_puts_aro_scalar_projections_on_muon_and_needs_eligible_params() -> None:
    aro = AROLanguageModel(AROLMConfig.from_dict(_tiny_aro_cfg(scalar_dim=8)))
    opt = build_model_optimizer(
        aro, ModelOptimizerConfig(optimizer_mode="muon_adamw", emb_weight_decay=0.0)
    )
    assert isinstance(opt, HybridMuonAdamW)
    assert opt.muon is not None
    muon_ids = {
        id(p) for g in opt.muon.param_groups for p in cast("list[torch.Tensor]", g["params"])
    }
    on_muon = sorted(name for name, p in aro.named_parameters() if id(p) in muon_ids)
    assert on_muon == [
        "layers.0.attn.scalar_branch.w_s_k.weight",
        "layers.0.attn.scalar_branch.w_s_out.weight",
        "layers.0.attn.scalar_branch.w_s_q.weight",
        "layers.0.attn.scalar_branch.w_s_v.weight",
        "layers.0.geom_ffn.scalar_branch.inv_proj.weight",
        "layers.0.geom_ffn.scalar_branch.s_to_gates.weight",
        "layers.0.geom_ffn.scalar_branch.s_w12.weight",
        "layers.0.geom_ffn.scalar_branch.s_w3.weight",
    ]

    # Exercise batched Muon step + state_dict validation/rollback.
    with fast_hopper_mode():
        batched = build_model_optimizer(aro, ModelOptimizerConfig(optimizer_mode="muon_adamw"))
    assert isinstance(batched, HybridMuonAdamW)
    ids = torch.randint(0, _VOCAB, (2, 4))
    backward_loss(aro.forward_loss(ids, ids))
    step_optimizer(batched)
    saved_sd = batched.state_dict()
    batched.load_state_dict(saved_sd)

    # A module without `layers.*.scalar_branch.*` 2D weights is rejected.
    with pytest.raises(ValueError, match="found no Muon-eligible parameters"):
        _ = build_model_optimizer(
            nn.Linear(4, 4), ModelOptimizerConfig(optimizer_mode="muon_adamw")
        )


_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")


@_NEEDS_CUDA
def test_cuda_aro_muon_adamw_segment_trains_finitely(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="cuda_aro_muon",
        model_cfg=_tiny_aro_cfg(scalar_dim=64),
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


def test_717m_cfg_wsd_stable_step_and_fused_capturable_sync() -> None:
    """Verify 717M Arm C config, WSD stable step predicate, implicit frame_dim init, and capturable sync."""
    from aro.train.sota_717m import build_717m_aro_cfg  # noqa: PLC0415

    arm_c = build_717m_aro_cfg("c6")
    assert (arm_c.spatial_dim, arm_c.num_channels, arm_c.n_layers, arm_c.scalar_dim) == (
        128,
        6,
        22,
        1536,
    )
    assert arm_c.resolved_frame_dim == 128

    # init_scaling_model handles omitted emergent_frame_dim via resolved_frame_dim.
    cfg_no_frame = _tiny_aro_cfg()
    _ = cfg_no_frame.pop("emergent_frame_dim", None)
    spec = _tiny_segment_spec("unused", run_name="implicit_frame", model_cfg=cfg_no_frame)
    model = init_scaling_model(spec)
    assert isinstance(model, AROLanguageModel)

    sched = WsdSchedule(
        peak_lr=1e-3, min_lr=1e-4, warmup_steps=2, cooldown_start_step=7, cooldown_steps=3
    )
    assert [is_wsd_stable_step(s, sched) for s in range(10)] == [
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert is_wsd_stable_step(5, WsdSchedule(peak_lr=1e-3, min_lr=1e-4, warmup_steps=2))

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.param_groups[0]["fused"] = True
    opt.param_groups[0]["capturable"] = True
    ensure_adamw_fused_flag(opt, expected_fused=False)
    assert opt.param_groups[0]["fused"] is False
    assert opt.param_groups[0]["capturable"] is False


def test_dev_eval_shape_preserves_total_sequences_and_bounds_chunk() -> None:
    from aro.train.scaling_runner import dev_eval_shape  # noqa: PLC0415

    cases = [
        (128, 1, 512, 8, 16),
        (32, 1, 2048, 8, 4),
        (2, 2, 16, 3, 2),
        (17, 1, 512, 8, 16),
        (34, 1, 512, 8, 16),
        (33, 1, 2048, 8, 4),
        (66, 1, 2048, 8, 4),
    ]
    for mb, ga, seq, eb, cap in cases:
        spec = _tiny_segment_spec(
            "unused", microbatch_size=mb, grad_accum_steps=ga, seq_len=seq, eval_batches=eb
        )
        n_batches, eval_mb = dev_eval_shape(spec)
        assert n_batches * eval_mb == eb * ga * mb
        assert 1 <= eval_mb <= min(cap, mb)
    bad = _tiny_segment_spec(
        "unused", microbatch_size=4, grad_accum_steps=1, seq_len=16, eval_batches=0
    )
    with pytest.raises(ValueError, match="Expected positive"):
        _ = dev_eval_shape(bad)


def test_metrics_jsonl_stream_and_pilot_cooldown_override(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
    """Eval intervals append structured metrics.jsonl rows, and pilot specs accept cooldown overrides."""
    from aro.train.sota_717m import make_717m_phase_spec, resolve_717m_preset  # noqa: PLC0415

    data_root, subdir = packed_corpus
    spec = _tiny_segment_spec(
        subdir,
        run_name="stream_telemetry",
        target_steps=4,
        segment_steps=4,
        warmup_steps=1,
        eval_every=2,
    )
    res = run_scaling_segment(spec, data_root=data_root, output_root=tmp_path, device="cpu")
    assert res.completed
    metrics_file = tmp_path / "stream_telemetry" / "metrics.jsonl"
    assert metrics_file.is_file()
    rows: list[dict[str, object]] = [
        cast("dict[str, object]", json.loads(ln))
        for ln in metrics_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [int(cast("int", r["step"])) for r in rows] == [1, 2, 4]
    assert all("dev_bpb" in r and "tokens_per_sec" in r and "grad_norm" in r for r in rows)

    arch, sched = resolve_717m_preset("717m_pilot_c6")
    pilot_spec = make_717m_phase_spec(
        arch,
        sched,
        run_name="pilot_2500",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="main",
        gpu="H100!:4",
        target_updates_override=2500,
        cooldown_updates_override=250,
    )
    assert pilot_spec.target_steps == 2500
    assert pilot_spec.cooldown_start_step == 2250
    assert pilot_spec.cooldown_steps == 250
