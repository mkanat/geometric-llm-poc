"""Tests for the scaling runner, WSD schedule, packed batch readers, and N-sweep controls."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import MISSING, fields, replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from torch import nn

from aro.data.scaling_corpus import verify_corpus_manifest
from aro.data.v5_recipe import write_v5_complete_marker, write_v5_root_manifest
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
from aro.train.modal_train import (
    configure_triton_libdevice,
    run_scaling_segment_payload,
)
from aro.train.scaling_runner import (
    ScalingJobSpec,
    check_cost_admission,
    compute_run_lineage_sha256,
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
    is_wsd_stable_step,
    load_token_tensor,
    next_strided_packed_batch,
    wsd_lr,
)
from tests.tiny_corpus import write_tiny_v5_corpus

if TYPE_CHECKING:
    from pathlib import Path

_VOCAB = 300


@pytest.fixture(scope="module")
def packed_corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Return `(data_root, corpus_subdir)` for a tiny `sota_v5` sharded corpus."""
    root = tmp_path_factory.mktemp("scaling")
    subdir = "mini_corpus"
    _ = write_tiny_v5_corpus(
        root / "data" / subdir,
        vocab_size=_VOCAB,
        main_updates=16,
        ext_updates=6,
        update_tokens=16,
        seq_len=8,
        ext_seq_len=16,
        dev_tokens=256,
        final_tokens=256,
        seed=7,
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


def test_next_strided_packed_batch_reads_streams_and_guards_short_data() -> None:
    big = torch.arange(0, 257, dtype=torch.long).to(torch.uint16)
    xb0, yb0 = next_strided_packed_batch(big, 0, effective_batch=4, seq_len=4)
    xb1, yb1 = next_strided_packed_batch(big, 1, effective_batch=4, seq_len=4)
    # 256 usable tokens split into 4 streams of stride 64; step k reads window k of each stream.
    starts = torch.arange(4).unsqueeze(1) * 64 + torch.arange(4)
    assert torch.equal(xb0, starts)
    assert torch.equal(yb0, starts + 1)
    assert torch.equal(xb1, starts + 4)
    assert torch.equal(yb1, starts + 5)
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


def test_scaling_job_spec_payload_round_trips_every_field_through_json() -> None:
    spec = ScalingJobSpec(
        run_name="r",
        model_kind="aro",
        model_cfg=_tiny_aro_cfg(),
        corpus_subdir="mini",
        target_steps=7,
        segment_steps=3,
        microbatch_size=5,
        grad_accum_steps=2,
        seq_len=16,
        peak_lr=2e-3,
        min_lr=1e-4,
        warmup_steps=4,
        cooldown_start_step=5,
        cooldown_steps=2,
        cooldown_curve="one_minus_sqrt",
        weight_decay=0.1,
        emb_weight_decay=0.01,
        optimizer_mode="muon_adamw",
        beta2=0.95,
        grad_clip=0.5,
        precision="fp64",
        seed=7,
        emb_seed=11,
        body_seed=22,
        freeze_embeddings=True,
        resume_from="r/resume_latest.pt",
        milestone_steps=(2, 7),
        extra_milestone_steps=(6,),
        eval_every=3,
        eval_batches=2,
        use_cuda_graph=False,
        use_compile=True,
        gpu="H100!:2",
        corpus_phase="extension",
        reset_data_cursor=True,
        fast_hopper=True,
        fp8_mode="safe",
        adamw_lr_scale=0.5,
        eval_tokens=512,
        expected_parent_step=4,
        expected_parent_phase="main",
        world_size=2,
    )
    # Only fields with a single allowed value keep their default.
    single_choice = {"batch_reader_mode"}
    for f in fields(ScalingJobSpec):
        default = cast("object", f.default)
        if default is not MISSING and f.name not in single_choice:
            assert getattr(spec, f.name) != default, f.name
    wire = cast("dict[str, object]", json.loads(json.dumps(spec.to_payload())))
    assert ScalingJobSpec.from_payload(wire) == spec


def test_scaling_job_spec_resolves_min_lr_from_peak_lr_when_unset() -> None:
    assert ScalingJobSpec("r", "aro", _tiny_aro_cfg(), "mini").resolved_min_lr == pytest.approx(3e-4)
    assert ScalingJobSpec("e", "aro", _tiny_aro_cfg(), "mini", min_lr=1e-4).resolved_min_lr == pytest.approx(1e-4)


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
    with torch.no_grad():
        _ = src.log_gamma.add_(0.37)
    assert not torch.equal(src.log_gamma, dst.log_gamma)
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


def test_segment_payload_runs_and_resumes_restoring_process_state(
    tmp_path: Path, packed_corpus: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs_aro"
    # A libdevice the segment will pin, so restoring the unset variable is observable.
    purelib = tmp_path / "purelib"
    libdevice = purelib / "nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc"
    libdevice.parent.mkdir(parents=True)
    _ = libdevice.write_bytes(b"fake libdevice")
    monkeypatch.setattr("aro.train.modal_train.sysconfig.get_paths", lambda: {"purelib": str(purelib)})
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
    pinned, _ = configure_triton_libdevice()
    assert os.environ["TRITON_LIBDEVICE_PATH"] == pinned
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH")
    threads_outer = torch.get_num_threads()
    torch.set_num_threads(3)
    aro_spec = _tiny_segment_spec(
        subdir,
        run_name="aro_mini",
        target_steps=2,
        segment_steps=2,
        grad_accum_steps=1,
        eval_every=2,
        precision="fp32",
    )
    try:
        res = run_scaling_segment_payload(
            aro_spec.to_payload(),
            data_root=str(data_root),
            output_root=str(out_root),
            device="cpu",
        )
        threads_after = torch.get_num_threads()
    finally:
        torch.set_num_threads(threads_outer)
    assert res["completed"] is True
    assert threads_after == 3
    assert "TRITON_LIBDEVICE_PATH" not in os.environ

    res_resumed = run_scaling_segment_payload(
        replace(
            aro_spec,
            target_steps=3,
            segment_steps=1,
            resume_from="aro_mini/resume_latest.pt",
        ).to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
    )
    assert res_resumed["end_step"] == 3


def test_compiled_modal_segment_persists_portable_compile_cache(
    tmp_path: Path, packed_corpus: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, subdir = packed_corpus
    out_root = tmp_path / "runs_compiled"
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH", raising=False)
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
    res = run_scaling_segment_payload(
        aro_spec.to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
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
    artifact_bytes = artifacts[0].read_bytes()

    # A second compiled segment hits the persisted cache artifact cleanly.
    res2 = run_scaling_segment_payload(
        replace(aro_spec, run_name="aro_compiled_hit").to_payload(),
        data_root=str(data_root),
        output_root=str(out_root),
        device="cpu",
    )
    assert float(str(res2["final_dev_nll"])) == pytest.approx(
        eager.final_dev_nll, abs=1e-5
    )
    assert list((out_root / ".compile_artifacts_strict").glob("*.bin")) == artifacts
    assert artifacts[0].read_bytes() == artifact_bytes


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


def test_resume_rejects_mismatched_tokenizer_or_corpus(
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
    telemetry = cast(
        "dict[str, object]",
        json.loads((tmp_path / "nan_run" / "telemetry.json").read_text(encoding="utf-8")),
    )
    assert telemetry["status"] == "failed"
    assert telemetry["error_type"] == "RuntimeError"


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


@pytest.mark.parametrize("size", [49152, 65536])
def test_local_large_vocab_token_tensor_roundtrip(
    tmp_path: Path,
    size: int,
) -> None:
    """Roundtrip highest valid uint16 token IDs through `load_token_tensor` and `next_strided_packed_batch`."""
    eod_id = size - 2
    tok_id = size - 1
    seq = [tok_id, eod_id, tok_id, tok_id, eod_id, tok_id, tok_id, eod_id, tok_id]
    raw_path = tmp_path / "tokens.bin"
    _ = raw_path.write_bytes(np.asarray(seq, dtype=np.uint16).tobytes())
    data = load_token_tensor(raw_path)
    assert data.dtype == torch.uint16
    x, y = next_strided_packed_batch(data, 0, 1, 8)
    assert x[(0, 0)].item() == tok_id
    assert y[(0, 0)].item() == eod_id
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


def test_sharded_v5_two_phase_main_to_extension_resume(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "data" / "v5_tiny"
    vocab_size = 128
    _ = write_tiny_v5_corpus(
        corpus_dir,
        vocab_size=vocab_size,
        main_updates=8,
        ext_updates=4,
        update_tokens=32,
        seq_len=8,
        ext_seq_len=16,
        dev_tokens=256,
        final_tokens=256,
    )
    out_root = tmp_path / "runs"
    mcfg = _tiny_aro_cfg(eod_token_id=0) | {"vocab_size": vocab_size, "max_seq_len": 16}
    main_spec = ScalingJobSpec.from_payload(
        _tiny_segment_spec(
            "v5_tiny",
            run_name="v5_main",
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
        run_name="v5_ext",
        corpus_phase="extension",
        target_steps=4,
        segment_steps=2,
        microbatch_size=2,
        grad_accum_steps=1,
        seq_len=16,
        cooldown_start_step=2,
        cooldown_steps=2,
        resume_from="v5_main/resume_latest.pt",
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

    # Reject non-positive step counts or mismatched block shape cleanly.
    with pytest.raises(ValueError, match="must be positive"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v5_zero_seg", segment_steps=0),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="must be positive"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v5_zero_tgt", target_steps=0),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="positive multiple of block streams"):
        _ = run_scaling_segment(
            replace(ext_spec, run_name="v5_bad_shape", microbatch_size=1, resume_from=None),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    # Verify multi-read global batch (`2 * block_streams`), adamw_lr_scale, and finished-run lineage validation.
    r_double = run_scaling_segment(
        replace(
            main_spec,
            run_name="v5_double_batch",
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
    # Step 1 of a 2-step warmup runs at half the peak LR; AdamW groups run at 0.67 of the Muon LR.
    last = r_double.history[-1]
    assert last.lr == pytest.approx(0.5 * main_spec.peak_lr)
    assert last.optimizer_group_lrs is not None
    assert sorted({round(v / last.lr, 9) for v in last.optimizer_group_lrs.values()}) == [0.67, 1.0]
    # Finished-run shortcut MUST validate model_config before returning cached result!
    with pytest.raises(ValueError, match="model_config"):
        _ = run_scaling_segment(
            replace(
                main_spec,
                run_name="v5_main",
                resume_from="v5_main/resume_latest.pt",
                model_cfg=mcfg | {"n_layers": 2},
            ),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="usable updates"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v5_too_long", target_steps=999, segment_steps=999),
            data_root=tmp_path / "data",
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="adamw_lr_scale"):
        _ = run_scaling_segment(
            replace(main_spec, run_name="v5_bad_scale", adamw_lr_scale=0.0),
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
        "phase",
        "step",
        "tokenizer_hash",
        "tokens_seen",
    ]
    assert cast("dict[str, object]", milestone["summary"])["phase"] == spec.corpus_phase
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
    step_res.unlink()
    recovered = run_scaling_segment(rerun, data_root=data_root, output_root=tmp_path, device="cpu")
    assert recovered.completed is True
    assert recovered.end_step == 2
    assert recovered.final_dev_nll == first.final_dev_nll


def test_fast_hopper_cpu_segment_tracks_strict_muon_adamw_training(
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
    strict = run_scaling_segment(
        replace(spec, run_name="strict_cpu", fast_hopper=False),
        data_root=data_root,
        output_root=tmp_path,
        device="cpu",
    )
    assert res.completed is True
    fast_losses = [h.train_loss for h in res.history]
    strict_losses = [h.train_loss for h in strict.history]
    # Selective BF16 operands perturb, but must not change, the training trajectory.
    assert fast_losses != strict_losses
    assert fast_losses == pytest.approx(strict_losses, abs=5e-3)
    assert res.final_dev_nll == pytest.approx(strict.final_dev_nll, abs=5e-3)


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

    # A batched Muon step updates the Muon weights, and its state reloads into a fresh optimizer.
    with fast_hopper_mode():
        batched = build_model_optimizer(aro, ModelOptimizerConfig(optimizer_mode="muon_adamw"))
    assert isinstance(batched, HybridMuonAdamW)
    assert batched.muon is not None
    muon_params = [p for g in batched.muon.param_groups for p in cast("list[torch.Tensor]", g["params"])]
    before = [p.detach().clone() for p in muon_params]
    ids = torch.randint(0, _VOCAB, (2, 4))
    backward_loss(aro.forward_loss(ids, ids))
    step_optimizer(batched)
    assert all(not torch.equal(p, b) for p, b in zip(muon_params, before, strict=True))
    reloaded = build_model_optimizer(aro, ModelOptimizerConfig(optimizer_mode="muon_adamw"))
    assert isinstance(reloaded, HybridMuonAdamW)
    reloaded.load_state_dict(batched.state_dict())
    assert reloaded.muon is not None
    for p in muon_params:
        torch.testing.assert_close(
            cast("dict[str, torch.Tensor]", reloaded.muon.state[p])["momentum_buffer"],
            cast("dict[str, torch.Tensor]", batched.muon.state[p])["momentum_buffer"],
            rtol=0.0,
            atol=0.0,
        )

    # A module without `layers.*.scalar_branch.*` 2D weights is rejected.
    with pytest.raises(ValueError, match="found no Muon-eligible parameters"):
        _ = build_model_optimizer(
            nn.Linear(4, 4), ModelOptimizerConfig(optimizer_mode="muon_adamw")
        )


_NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")


@_NEEDS_CUDA
def test_cuda_graph_muon_adamw_segment_matches_eager_cuda_segment(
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
    eager = run_scaling_segment(
        replace(spec, run_name="cuda_aro_muon_eager", use_cuda_graph=False),
        data_root=data_root,
        output_root=tmp_path,
        device="cuda",
    )
    assert res.completed
    assert res.end_step == 4
    # CUDA Graph replay runs the same kernels as eager stepping, so the trajectories agree.
    assert [h.train_loss for h in res.history] == pytest.approx(
        [h.train_loss for h in eager.history], abs=1e-4
    )
    assert res.final_dev_nll == pytest.approx(eager.final_dev_nll, abs=1e-4)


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


def test_717m_arm_c_config_dimensions() -> None:
    from aro.train.sota_717m import build_717m_aro_cfg  # noqa: PLC0415

    arm_c = build_717m_aro_cfg("c6")
    assert (arm_c.spatial_dim, arm_c.num_channels, arm_c.n_layers, arm_c.scalar_dim) == (
        128,
        6,
        22,
        1536,
    )
    assert arm_c.resolved_frame_dim == 128


def test_init_scaling_model_defaults_frame_dim_to_spatial_dim() -> None:
    cfg_no_frame = _tiny_aro_cfg()
    _ = cfg_no_frame.pop("emergent_frame_dim", None)
    implicit = init_scaling_model(_tiny_segment_spec("unused", model_cfg=cfg_no_frame))
    explicit = init_scaling_model(_tiny_segment_spec("unused", model_cfg=_tiny_aro_cfg()))
    assert implicit.cfg.resolved_frame_dim == implicit.cfg.spatial_dim
    implicit_state = cast("dict[str, torch.Tensor]", implicit.state_dict())
    explicit_state = cast("dict[str, torch.Tensor]", explicit.state_dict())
    assert implicit_state.keys() == explicit_state.keys()
    for name, tensor in implicit_state.items():
        assert torch.equal(tensor, explicit_state[name]), name


def test_is_wsd_stable_step_excludes_warmup_and_cooldown() -> None:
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


def test_ensure_adamw_fused_flag_clears_fused_and_capturable() -> None:
    model = init_scaling_model(_tiny_segment_spec("unused"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.param_groups[0]["fused"] = True
    opt.param_groups[0]["capturable"] = True
    ensure_adamw_fused_flag(opt, expected_fused=False)
    assert opt.param_groups[0]["fused"] is False
    assert opt.param_groups[0]["capturable"] is False


def test_dev_eval_shape_preserves_total_sequences_and_bounds_chunk() -> None:
    from aro.train.scaling_runner import dev_eval_shape  # noqa: PLC0415

    # Eval chunks hold at most 8192 tokens and at most one microbatch, and divide the
    # eval_batches * grad_accum * microbatch sequences evenly: the largest such divisor is used.
    cases = [
        # (microbatch, grad_accum, seq_len, eval_batches) -> (n_batches, eval_microbatch)
        ((128, 1, 512, 8), (64, 16)),
        ((32, 1, 2048, 8), (64, 4)),
        ((2, 2, 16, 3), (6, 2)),
        ((17, 1, 512, 8), (17, 8)),  # 136 sequences: 16 does not divide, 8 does.
        ((34, 1, 512, 8), (17, 16)),
        ((33, 1, 2048, 8), (66, 4)),
        ((66, 1, 2048, 8), (132, 4)),
    ]
    for (mb, ga, seq, eb), expected in cases:
        spec = _tiny_segment_spec(
            "unused", microbatch_size=mb, grad_accum_steps=ga, seq_len=seq, eval_batches=eb
        )
        assert dev_eval_shape(spec) == expected, (mb, ga, seq, eb)
    # A frozen eval_tokens budget fixes the sequence count regardless of grad accumulation.
    for ga in (4, 8):
        frozen = _tiny_segment_spec(
            "unused", microbatch_size=32, grad_accum_steps=ga, seq_len=512, eval_batches=8, eval_tokens=4096
        )
        assert dev_eval_shape(frozen) == (1, 8)
    bad = _tiny_segment_spec(
        "unused", microbatch_size=4, grad_accum_steps=1, seq_len=16, eval_batches=0
    )
    with pytest.raises(ValueError, match="Expected positive"):
        _ = dev_eval_shape(bad)


def test_eval_intervals_append_metrics_jsonl_rows(
    tmp_path: Path, packed_corpus: tuple[Path, str]
) -> None:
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
    assert all("tokens_per_sec" in r for r in rows)
    assert [r["dev_bpb"] for r in rows] == [round(h.dev_bpb, 6) for h in res.history]
    assert [r["grad_norm"] for r in rows] == [round(h.grad_norm, 6) for h in res.history]


def test_717m_pilot_spec_accepts_target_and_cooldown_overrides() -> None:
    from aro.train.sota_717m import make_717m_phase_spec, resolve_717m_preset  # noqa: PLC0415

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


def _make_child_v5_release(parent_dir: Path, child_dir: Path, *, parent_root_override: str | None = None) -> str:
    """Copy a certified v5 release into a new child directory with declared parent_manifest_root_sha256."""
    _ = shutil.copytree(parent_dir, child_dir)
    raw = cast("dict[str, object]", json.loads((child_dir / "manifest.json").read_text(encoding="utf-8")))
    parent_root = str(raw["manifest_root_sha256"]) if parent_root_override is None else parent_root_override
    fields_map = {k: v for k, v in raw.items() if k != "manifest_root_sha256"}
    fields_map["recipe_sha256"] = "c" * 64
    fields_map["parent_manifest_root_sha256"] = parent_root
    child_root = write_v5_root_manifest(child_dir, fields_map)
    _ = write_v5_complete_marker(child_dir, fields_map, child_root)
    return child_root


def test_cooldown_v2_child_release_transition_lineage_and_strict_same_phase(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Child cooldown release accepts main->extension with new min_lr/curve, enforces strict same-phase resume."""
    data_root = tmp_path / "data"
    parent_dir = data_root / "b01"
    vocab_size = 128
    _ = write_tiny_v5_corpus(
        parent_dir,
        vocab_size=vocab_size,
        main_updates=8,
        ext_updates=8,
        update_tokens=32,
        seq_len=8,
        ext_seq_len=16,
        dev_tokens=256,
        final_tokens=256,
    )
    child_dir = data_root / "cd2_01"
    child_root = _make_child_v5_release(parent_dir, child_dir)
    unrelated_dir = data_root / "unrelated_01"
    _ = _make_child_v5_release(parent_dir, unrelated_dir, parent_root_override="0" * 64)

    parent_manifest = verify_corpus_manifest(parent_dir, phase="main", verify_train=False)
    child_manifest = verify_corpus_manifest(child_dir, phase="extension", verify_train=False)
    assert child_manifest.train.sha256 == child_root
    assert child_manifest.parent_manifest_root_sha256 == parent_manifest.train.sha256
    assert child_root != parent_manifest.train.sha256

    out_root = tmp_path / "runs"
    mcfg = _tiny_aro_cfg(eod_token_id=0) | {"vocab_size": vocab_size, "max_seq_len": 16}
    main_spec = _tiny_segment_spec(
        "b01",
        run_name="b01_main",
        model_cfg=mcfg,
        corpus_phase="main",
        target_steps=2,
        segment_steps=2,
        microbatch_size=2,
        grad_accum_steps=2,
        seq_len=8,
        peak_lr=1e-2,
        min_lr=1e-3,
        warmup_steps=1,
        eval_every=2,
        eval_batches=1,
        precision="fp32",
    )

    # Legacy payloads missing cooldown_curve/extra_milestone_steps default cleanly, and invalid curve fails.
    legacy_payload = main_spec.to_payload()
    _ = legacy_payload.pop("cooldown_curve")
    _ = legacy_payload.pop("extra_milestone_steps")
    assert ScalingJobSpec.from_payload(legacy_payload) == main_spec
    with pytest.raises(ValueError, match="cooldown_curve"):
        _ = ScalingJobSpec.from_payload(main_spec.to_payload() | {"cooldown_curve": "cosine"})

    # Lineage SHA-256 distinguishes the one_minus_sqrt cooldown curve from linear.
    lin_sha = compute_run_lineage_sha256(main_spec, parent_manifest)
    sqrt_sha = compute_run_lineage_sha256(
        replace(main_spec, cooldown_curve="one_minus_sqrt"), parent_manifest
    )
    assert lin_sha != sqrt_sha

    res_main = run_scaling_segment(main_spec, data_root=data_root, output_root=out_root, device="cpu")
    assert res_main.completed is True
    main_inf = _load_payload(out_root / "b01_main" / "step_000002.pt")
    assert cast("dict[str, object]", main_inf["summary"])["phase"] == "main"

    # Transition main -> extension onto declared child release with new min_lr, 1-sqrt curve, and tail extra milestone.
    ext_spec = replace(
        main_spec,
        run_name="cd2_ext",
        corpus_subdir="cd2_01",
        corpus_phase="extension",
        target_steps=5,
        segment_steps=2,
        microbatch_size=2,
        grad_accum_steps=1,
        seq_len=16,
        min_lr=1e-5,
        cooldown_start_step=2,
        cooldown_steps=3,
        cooldown_curve="one_minus_sqrt",
        extra_milestone_steps=(3,),
        resume_from="b01_main/resume_step_000002.pt",
        reset_data_cursor=True,
        expected_parent_step=2,
        expected_parent_phase="main",
    )
    res_ext1 = run_scaling_segment(ext_spec, data_root=data_root, output_root=out_root, device="cpu")
    assert res_ext1.completed is False
    assert res_ext1.end_step == 4
    ext_dir = out_root / "cd2_ext"
    # Extra milestone step 3 saved lightweight inference checkpoint ONLY (no heavy resume checkpoint).
    assert (ext_dir / "step_000003.pt").is_file()
    assert not (ext_dir / "resume_step_000003.pt").is_file()
    step3_inf = _load_payload(ext_dir / "step_000003.pt")
    assert cast("dict[str, object]", step3_inf["summary"])["phase"] == "extension"
    # Segment end step 4 saved both resume and inference checkpoints with cooldown_curve recorded.
    step4_res = _load_payload(ext_dir / "resume_step_000004.pt")
    assert cast("dict[str, object]", step4_res["schedule_state"])["cooldown_curve"] == "one_minus_sqrt"

    # Unrelated child release (wrong parent_manifest_root_sha256) is rejected on main -> extension.
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        _ = run_scaling_segment(
            replace(ext_spec, run_name="bad_parent_ext", corpus_subdir="unrelated_01"),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )

    # Same-phase extension -> extension resume rejects any min_lr, cooldown_curve, or corpus_manifest mismatch!
    ext_seg2 = replace(
        ext_spec,
        resume_from="cd2_ext/resume_step_000004.pt",
        reset_data_cursor=False,
    )
    with pytest.raises(ValueError, match="resolved_min_lr"):
        _ = run_scaling_segment(
            replace(ext_seg2, min_lr=2e-5), data_root=data_root, output_root=out_root, device="cpu"
        )
    with pytest.raises(ValueError, match="cooldown_curve"):
        _ = run_scaling_segment(
            replace(ext_seg2, cooldown_curve="linear"),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        _ = run_scaling_segment(
            replace(ext_seg2, corpus_subdir="b01"),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )

    # Valid same-phase extension -> extension finishes at step 5 with exact min_lr=1e-5.
    res_ext2 = run_scaling_segment(ext_seg2, data_root=data_root, output_root=out_root, device="cpu")
    assert res_ext2.completed is True
    assert res_ext2.end_step == 5
    assert res_ext2.history[-1].lr == pytest.approx(1e-5)

    # Deleting step_000005.pt and re-running reconstructs inference checkpoint with `"phase": "extension"`.
    (ext_dir / "step_000005.pt").unlink()
    _ = run_scaling_segment(
        replace(ext_seg2, resume_from="cd2_ext/resume_step_000005.pt"),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    rebuilt_inf = _load_payload(ext_dir / "step_000005.pt")
    assert cast("dict[str, object]", rebuilt_inf["summary"])["phase"] == "extension"
