"""Tests for Stage 3 reproducible recursive adaptation (`src/aro/train/recursive_adapt.py`)."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.cli import load_lm_checkpoint
from aro.data.deep_reasoning_templates import (
    DEV_ANIMALS,
    RELATION_TEMPLATES,
    TEST_OBJECTS,
    get_lexicon,
)
from aro.data.scaling_corpus import PackedCorpusConfig, pack_document_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import seed_all
from aro.train.modal_train import run_modal_recursive_adapt
from aro.train.recursive_adapt import (
    CurriculumContext,
    RecursiveAdaptSpec,
    SynthBatch,
    attach_recursive_branch,
    build_curriculum_context,
    certify_training_lexicon,
    compute_control_joint_step,
    compute_gate_and_halt_losses,
    compute_hop_and_boundary_losses,
    compute_recursive_lm_loss,
    compute_recursive_synth_metrics,
    frozen_step_schedule,
    generate_synth_example,
    peak_vram_mib,
    prepare_adapt_runtime,
    run_recursive_adaptation,
    sample_synth_batch,
    select_frozen_gen,
)


def _build_training_test_tokenizer(path: Path) -> Tokenizer:
    lex = get_lexicon("id_regression")
    vocab_words = [
        *lex.animals,
        *lex.people,
        *lex.objects,
        *lex.containers,
        *lex.locations,
        *lex.colors,
        *lex.verbs,
        *lex.adjectives,
        "The",
        "the",
        "was",
        "in",
        "that",
        "What",
        "Who",
        "Which",
        "Where",
        "Now",
        "First",
        "It",
        "In",
        "did",
        "carry",
        "carried",
        "color",
        "thing",
        "inside",
        "painted",
        "held",
        "gave",
        "to",
        "matched",
        "go",
        "had",
        "item",
        "ended",
        "up",
        "owner",
        "of",
        "who",
    ]
    base_sents = [f" {w} " for w in vocab_words] + [f"The {w} was in the park." for w in vocab_words]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=1024,
        min_frequency=1,
        special_tokens=["<unk>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(base_sents * 8, trainer=trainer)
    tok.save(str(path))
    return tok


def _prepare_tiny_scaling_dir(tmp_path: Path) -> tuple[Path, Path, Tokenizer]:
    data_root = tmp_path / "data"
    tok_path = data_root / "scaling_v1" / "tok_test.json"
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok = _build_training_test_tokenizer(tok_path)
    docs = [
        "Lily carried the coat to the park and Tom saw the red stone by the river. " * 12
        for _ in range(30)
    ]
    _ = pack_document_corpus(
        docs,
        PackedCorpusConfig(
            output_dir=data_root / "scaling_v1" / "tiny_corpus",
            corpus_name="tiny_corpus",
            tokenizer_path=tok_path,
            seq_len=16,
            max_train_tokens=2048,
            dev_tokens=512,
            final_tokens=512,
            min_long_doc_tokens=100,
            max_long_docs=4,
            seed=7,
            shuffle_buffer_docs=8,
        ),
    )
    return data_root, tok_path, tok


def _save_tiny_parents(runs_root: Path, vocab_size: int) -> tuple[str, str]:
    seed_all(11)
    aro_cfg = AROLMConfig(
        vocab_size=vocab_size,
        max_seq_len=64,
        num_channels=8,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_witness=True,
        witness_hops=1,
        witness_heads=2,
        witness_match_channels=4,
        witness_window=3,
        use_recursive_mediator=False,
    )
    aro_mod = AROLanguageModel(aro_cfg)
    aro_rel = "parent_aro/step_001500.pt"
    (runs_root / aro_rel).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_kind": "aro", "model_cfg": asdict(aro_cfg), "state_dict": aro_mod.state_dict()},
        runs_root / aro_rel,
    )

    gpt_cfg = GPTConfig(
        vocab_size=vocab_size, max_seq_len=64, d_model=16, n_layers=1, n_heads=2, ffn_mult=2
    )
    gpt_mod = StandardGPTBaseline(gpt_cfg)
    gpt_rel = "parent_gpt/step_001500.pt"
    (runs_root / gpt_rel).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_kind": "gpt", "model_cfg": asdict(gpt_cfg), "state_dict": gpt_mod.state_dict()},
        runs_root / gpt_rel,
    )
    return aro_rel, gpt_rel


def _common_spec_fields() -> dict[str, object]:
    return {
        "corpus_subdir": "scaling_v1/tiny_corpus",
        "tokenizer_path": "scaling_v1/tok_test.json",
        "recursive_rounds": 2,
        "recursive_channels": 8,
        "recursive_struct_heads": 2,
        "lm_batch_size": 2,
        "lm_seq_len": 16,
        "synth_batch_size": 8,
        "frozen_warmup_steps": 1,
        "frozen_cooldown_steps": 1,
        "joint_warmup_steps": 1,
        "joint_cooldown_steps": 1,
        "eval_every": 1,
        "eval_batches": 1,
    }


def test_adapt_spec_validation_and_properties() -> None:
    spec = RecursiveAdaptSpec(
        run_name="r_j5",
        parent_checkpoint="p.pt",
        corpus_subdir="c",
        stage="j5",
        aux_seed=999,
        recursive_hops=4,
    )
    assert RecursiveAdaptSpec.from_payload(spec.to_payload()) == spec
    assert spec.resolved_aux_seed == 999
    assert spec.resolved_recursive_hops == 4
    assert spec.use_hop_supervision is True
    assert spec.use_gate_calibration is True
    assert spec.use_addr_pointers is True
    assert spec.use_adaptive_halt is True
    assert spec.supervision_types == ("lm", "synth_ans", "hop", "boundary", "gate", "halt")

    spec_j0 = RecursiveAdaptSpec("r_j0", "p.pt", "c", stage="j0")
    assert spec_j0.resolved_aux_seed == 3042
    assert spec_j0.resolved_recursive_hops == 1
    assert spec_j0.use_hop_supervision is False
    assert spec_j0.use_gate_calibration is False
    assert spec_j0.use_addr_pointers is False
    assert spec_j0.use_adaptive_halt is False
    assert spec_j0.supervision_types == ("lm", "synth_ans")
    spec_j2 = RecursiveAdaptSpec("r_j2", "p.pt", "c", stage="j2")
    assert spec_j2.resolved_recursive_hops == 3
    assert spec_j2.supervision_types == ("lm", "synth_ans", "hop", "boundary")
    assert RecursiveAdaptSpec("r_j3", "p.pt", "c", stage="j3").supervision_types == (
        "lm",
        "synth_ans",
        "hop",
        "boundary",
        "gate",
    )
    assert RecursiveAdaptSpec("r_f", "p.pt", "c", stage="j5", control_mode="flat_aro").supervision_types == (
        "lm",
        "synth_ans",
    )

    with pytest.raises(ValueError, match="Unknown RecursiveAdaptSpec keys"):
        _ = RecursiveAdaptSpec.from_payload({"run_name": "x", "parent_checkpoint": "p", "corpus_subdir": "c", "bogus": 1})
    with pytest.raises(ValueError, match="Unsupported stage"):
        _ = RecursiveAdaptSpec.from_payload({"run_name": "x", "parent_checkpoint": "p", "corpus_subdir": "c", "stage": "j9"})
    with pytest.raises(ValueError, match="Unsupported control_mode"):
        _ = RecursiveAdaptSpec.from_payload({"run_name": "x", "parent_checkpoint": "p", "corpus_subdir": "c", "control_mode": "rnn"})
    with pytest.raises(ValueError, match="Unsupported precision"):
        _ = RecursiveAdaptSpec.from_payload({"run_name": "x", "parent_checkpoint": "p", "corpus_subdir": "c", "precision": "bf16"})


def test_curriculum_disjointness_and_all_stages(tmp_path: Path) -> None:
    tok = _build_training_test_tokenizer(tmp_path / "tok.json")
    ctx = build_curriculum_context(tok)

    with pytest.raises(ValueError, match="held-out DEV/TEST"):
        certify_training_lexicon(replace(ctx.lex, animals=(DEV_ANIMALS[0], *ctx.lex.animals[1:])))
    with pytest.raises(ValueError, match="STEP23_ALL_SEEN_WORDS"):
        certify_training_lexicon(replace(ctx.lex, objects=("zxq_invented_word", *ctx.lex.objects[1:])))

    tiny_tok = Tokenizer(models.BPE())
    tiny_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tiny_tok.train_from_iterator(["hello world"], trainers.BpeTrainer(vocab_size=32, min_frequency=1))
    with pytest.raises(ValueError, match=">=4 single-token"):
        _ = build_curriculum_context(tiny_tok)

    gen = torch.Generator().manual_seed(123)
    heldout_snippets = [
        t.fact_fmt.split("{")[0].strip()
        for rel_t in RELATION_TEMPLATES.values()
        for t in rel_t
        if t.is_heldout and len(t.fact_fmt.split("{")[0].strip()) >= 6
    ]
    j0_exs = [generate_synth_example("j0", ctx, gen) for _ in range(40)]
    assert all(e.task_kind == "atomic" and e.is_answerable and len(e.hop_target_ids) == 1 for e in j0_exs)
    j1_exs = [generate_synth_example("j1", ctx, gen) for _ in range(80)]
    assert all(e.task_kind == "atomic" and e.is_answerable for e in j1_exs)

    j2_exs = [generate_synth_example("j2", ctx, gen) for _ in range(300)]
    assert {e.task_kind for e in j2_exs} == {"atomic", "join2", "join3", "syntax", "state", "unanswerable"}
    assert max(len(e.hop_target_ids) for e in j2_exs) == 3  # P=4 strictly excluded
    for ex in j2_exs:
        decoded = tok.decode(list(ex.prompt_ids))
        for bad_w in (*DEV_ANIMALS, *TEST_OBJECTS):
            assert f" {bad_w} " not in f" {decoded} "
        for h_snip in heldout_snippets:
            assert h_snip not in decoded

    batch = sample_synth_batch("j3", 12, 3, ctx, gen)
    assert batch.input_ids.shape[0] == 12
    assert batch.hop_targets.shape == (12, 3)
    assert batch.n_tokens > 0


def test_attach_branch_errors_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, tok = _prepare_tiny_scaling_dir(tmp_path)
    ctx = build_curriculum_context(tok)
    runs_root = tmp_path / "runs"
    aro_rel, gpt_rel = _save_tiny_parents(runs_root, tok.get_vocab_size())
    aro_parent, _ = load_lm_checkpoint(runs_root / aro_rel)
    gpt_parent, _ = load_lm_checkpoint(runs_root / gpt_rel)
    assert isinstance(aro_parent, AROLanguageModel)
    assert isinstance(gpt_parent, StandardGPTBaseline)

    spec_gpt = RecursiveAdaptSpec("g", gpt_rel, "c", control_mode="gpt")
    spec_flat = RecursiveAdaptSpec("f", aro_rel, "c", control_mode="flat_aro")
    with pytest.raises(TypeError, match="StandardGPTBaseline"):
        _ = attach_recursive_branch(aro_parent, spec_gpt)
    with pytest.raises(TypeError, match="AROLanguageModel"):
        _ = attach_recursive_branch(gpt_parent, spec_flat)
    assert attach_recursive_branch(gpt_parent, spec_gpt) is gpt_parent
    assert attach_recursive_branch(aro_parent, spec_flat) is aro_parent

    bad_sd_model = AROLanguageModel(aro_parent.cfg)
    raw_sd = cast("dict[str, torch.Tensor]", bad_sd_model.state_dict())
    trimmed = {k: v for k, v in raw_sd.items() if k != "token_emb"}

    def _trimmed_sd(*_args: object, **_kwargs: object) -> dict[str, torch.Tensor]:
        return trimmed

    monkeypatch.setattr(bad_sd_model, "state_dict", _trimmed_sd)
    with pytest.raises(ValueError, match="Incompatible parent state transfer"):
        _ = attach_recursive_branch(bad_sd_model, RecursiveAdaptSpec("r", aro_rel, "c", stage="j4"))

    sb = sample_synth_batch("j3", 4, 3, ctx, torch.Generator().manual_seed(5))
    with pytest.raises(ValueError, match="recursive_branch"):
        _ = compute_recursive_synth_metrics(aro_parent, sb, RecursiveAdaptSpec("r", aro_rel, "c"), freeze_backbone=True)
    with pytest.raises(ValueError, match="recursive_branch"):
        _ = compute_recursive_lm_loss(
            aro_parent,
            torch.zeros((2, 6), dtype=torch.long),
            torch.zeros((2, 6), dtype=torch.long),
            RecursiveAdaptSpec("r", aro_rel, "c"),
        )


def test_attach_branch_spatial_dim_invariant_init(tmp_path: Path) -> None:
    _, _, tok = _prepare_tiny_scaling_dir(tmp_path)
    runs_root = tmp_path / "runs"
    aro_rel, _ = _save_tiny_parents(runs_root, tok.get_vocab_size())
    aro_parent, _ = load_lm_checkpoint(runs_root / aro_rel)
    assert isinstance(aro_parent, AROLanguageModel)
    spec_n = RecursiveAdaptSpec("rn", aro_rel, "c", stage="j4", recursive_channels=8, recursive_struct_heads=2)
    rec_n4 = attach_recursive_branch(aro_parent, spec_n)
    rec_n8 = attach_recursive_branch(AROLanguageModel(replace(aro_parent.cfg, spatial_dim=8)), spec_n)
    sd4 = cast("dict[str, torch.Tensor]", rec_n4.state_dict())
    sd8 = cast("dict[str, torch.Tensor]", rec_n8.state_dict())
    rec_keys = [k for k in sd4 if k.startswith("recursive_branch.") or k == "recursive_blend_raw"]
    assert len(rec_keys) > 0
    for k in rec_keys:
        assert torch.equal(sd4[k], sd8[k]), f"Mismatch on {k}"
    # Legacy spatial_dim_invariant_init=False branch + phase_a_steps schedule & extra Phase A generator
    spec_leg = replace(spec_n, spatial_dim_invariant_init=False, staged_curriculum=True, phase_a_steps=600)
    assert isinstance(attach_recursive_branch(aro_parent, spec_leg), AROLanguageModel)
    assert frozen_step_schedule(spec_leg, 600, 3) == ("j1", 1)
    assert frozen_step_schedule(spec_leg, 900, 3) == ("atomic_p2", 2)
    assert frozen_step_schedule(spec_leg, 901, 3) == ("j4", 3)
    g_main = torch.Generator().manual_seed(1)
    g_extra = torch.Generator().manual_seed(2)
    assert select_frozen_gen(300, spec_leg, g_main, g_extra) is g_main
    assert select_frozen_gen(301, spec_leg, g_main, g_extra) is g_extra
    assert select_frozen_gen(601, spec_leg, g_main, g_extra) is g_main


def test_loss_edge_cases_all_unanswerable(tmp_path: Path) -> None:
    _, _, tok = _prepare_tiny_scaling_dir(tmp_path)
    runs_root = tmp_path / "runs"
    aro_rel, gpt_rel = _save_tiny_parents(runs_root, tok.get_vocab_size())
    aro_parent, _ = load_lm_checkpoint(runs_root / aro_rel)
    gpt_parent, _ = load_lm_checkpoint(runs_root / gpt_rel)
    assert isinstance(aro_parent, AROLanguageModel)

    rec_mod = attach_recursive_branch(aro_parent, RecursiveAdaptSpec("r", aro_rel, "c", stage="j5"))
    assert isinstance(rec_mod, AROLanguageModel)
    all_unans = SynthBatch(
        input_ids=torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
        valid_mask=torch.tensor([[True, False], [True, False]], dtype=torch.bool),
        answer_pos=torch.tensor([0, 0], dtype=torch.long),
        fact_prefix_pos=torch.tensor([1, 1], dtype=torch.long),
        hop_targets=torch.full((2, 3), -1, dtype=torch.long),
        path_lens=torch.tensor([0, 0], dtype=torch.long),
        answer_ids=torch.tensor([0, 0], dtype=torch.long),
        is_answerable=torch.tensor([False, False], dtype=torch.bool),
        n_tokens=2,
    )
    m_unans = compute_recursive_synth_metrics(
        rec_mod, all_unans, RecursiveAdaptSpec("r", aro_rel, "c", stage="j5"), freeze_backbone=True
    )
    assert m_unans.synth_ans_loss == pytest.approx(0.0)
    assert m_unans.hop_loss == pytest.approx(0.0)
    assert m_unans.boundary_loss == pytest.approx(0.0)
    assert m_unans.halt_loss == pytest.approx(0.0)

    lm_x = torch.zeros((2, 4), dtype=torch.long)
    c_m = compute_control_joint_step(
        gpt_parent, (lm_x, lm_x), all_unans, RecursiveAdaptSpec("g", gpt_rel, "c", control_mode="gpt")
    )
    assert c_m.synth_ans_loss == pytest.approx(0.0)


def test_loss_edge_cases_no_boundary_and_all_answerable(tmp_path: Path) -> None:
    _, _, tok = _prepare_tiny_scaling_dir(tmp_path)
    runs_root = tmp_path / "runs"
    aro_rel, _ = _save_tiny_parents(runs_root, tok.get_vocab_size())
    aro_parent, _ = load_lm_checkpoint(runs_root / aro_rel)
    assert isinstance(aro_parent, AROLanguageModel)
    rec_mod = attach_recursive_branch(aro_parent, RecursiveAdaptSpec("r", aro_rel, "c", stage="j5"))
    assert isinstance(rec_mod, AROLanguageModel)

    sb = sample_synth_batch("j3", 4, 3, build_curriculum_context(tok), torch.Generator().manual_seed(9))
    no_bnd_mod = AROLanguageModel(replace(rec_mod.cfg, recursive_learned_boundary=False))
    assert no_bnd_mod.recursive_branch is not None
    frame = no_bnd_mod.run_flat_pathway(sb.input_ids)[2]
    tr_nb = no_bnd_mod.recursive_branch.forward_branch_with_trace(
        sb.input_ids, no_bnd_mod.token_emb, frame.vocab_centroid, frame.vocab_scale
    )
    spec_j3 = RecursiveAdaptSpec("r", aro_rel, "c", stage="j3")
    hop_bnd = compute_hop_and_boundary_losses(no_bnd_mod, tr_nb, sb, frame.vocab_scale, spec_j3)
    assert float(hop_bnd[1].item()) == pytest.approx(0.0)
    assert float(hop_bnd[0].item()) >= 0.0

    gate_out = compute_gate_and_halt_losses(
        tr_nb,
        tr_nb.match_conf[(torch.arange(sb.input_ids.shape[0]), sb.answer_pos)],
        replace(sb, is_answerable=torch.ones_like(sb.is_answerable)),
        spec_j3,
    )
    assert float(gate_out[0].item()) >= 0.0
    assert gate_out[2] >= 0.0
    assert gate_out[3] == pytest.approx(0.0)


def test_end_to_end_adaptation_stages_and_controls(tmp_path: Path) -> None:
    data_root, tok_path, tok = _prepare_tiny_scaling_dir(tmp_path)
    runs_root = tmp_path / "runs"
    aro_rel, gpt_rel = _save_tiny_parents(runs_root, tok.get_vocab_size())
    common = _common_spec_fields()

    r_j0 = run_recursive_adaptation(
        RecursiveAdaptSpec.from_payload(
            {**common, "run_name": "run_j0", "parent_checkpoint": aro_rel, "stage": "j0", "frozen_steps": 2, "joint_steps": 2, "grad_clip": 1e-6}
        ),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )
    assert r_j0.after_frozen_checkpoint is not None
    assert r_j0.clipped_steps > 0
    assert r_j0.lm_tokens_seen == 2 * 2 * 16
    assert r_j0.synth_examples_seen == 4 * 8

    r_j5 = run_recursive_adaptation(
        RecursiveAdaptSpec.from_payload(
            {**common, "run_name": "run_j5", "parent_checkpoint": aro_rel, "stage": "j5", "frozen_steps": 3, "joint_steps": 3, "eval_every": 3, "grad_clip": 100.0}
        ),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )
    assert r_j5.clipped_steps == 0
    loaded_j5, kind_j5 = load_lm_checkpoint(runs_root / "run_j5" / "after_joint.pt")
    assert kind_j5 == "aro"
    assert isinstance(loaded_j5, AROLanguageModel)
    assert loaded_j5.cfg.recursive_adaptive_halt is True
    assert loaded_j5.cfg.recursive_use_addr_pointers is True

    r_frz = run_recursive_adaptation(
        RecursiveAdaptSpec.from_payload(
            {**common, "run_name": "run_frz", "parent_checkpoint": aro_rel, "stage": "j3", "frozen_steps": 1, "joint_steps": 0}
        ),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )
    assert r_frz.lm_tokens_seen == 0

    r_flat = run_recursive_adaptation(
        RecursiveAdaptSpec.from_payload(
            {**common, "run_name": "run_flat", "parent_checkpoint": aro_rel, "control_mode": "flat_aro", "stage": "j3", "frozen_steps": 0, "joint_steps": 2}
        ),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )
    assert r_flat.after_frozen_checkpoint is None

    r_gpt = run_recursive_adaptation(
        RecursiveAdaptSpec.from_payload(
            {**common, "run_name": "run_gpt", "parent_checkpoint": str(runs_root / gpt_rel), "tokenizer_path": str(tok_path), "control_mode": "gpt", "stage": "j3", "frozen_steps": 0, "joint_steps": 2, "precision": "fp64"}
        ),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )
    assert r_gpt.model_kind == "gpt"
    assert r_gpt.actual_dtype == "torch.float64"


def test_modal_adapt_wrapper_sha_check_and_cuda_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root, _, tok = _prepare_tiny_scaling_dir(tmp_path)
    runs_root = tmp_path / "runs"
    aro_rel, _ = _save_tiny_parents(runs_root, tok.get_vocab_size())
    common = _common_spec_fields()

    bad_tok = tmp_path / "wrong_tok.json"
    _ = bad_tok.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 does not match"):
        _ = run_recursive_adaptation(
            RecursiveAdaptSpec.from_payload(
                {**common, "run_name": "bad_tok", "parent_checkpoint": aro_rel, "tokenizer_path": str(bad_tok)}
            ),
            data_root=data_root,
            runs_root=runs_root,
            device="cpu",
        )

    events: list[str] = []
    monkeypatch.setattr("aro.train.modal_train._runs_vol.commit", lambda: events.append("commit"))
    monkeypatch.setattr("aro.train.modal_train._runs_vol.reload", lambda: events.append("reload"))
    spec_m = RecursiveAdaptSpec.from_payload(
        {**common, "run_name": "run_modal", "parent_checkpoint": aro_rel, "stage": "j2", "frozen_steps": 1, "joint_steps": 1}
    )
    assert run_modal_recursive_adapt.local(
        spec_m.to_payload(), data_root=str(data_root), runs_root=str(runs_root), device="cpu", commit_volume=True
    )["run_name"] == "run_modal"
    assert run_modal_recursive_adapt.local(
        replace(spec_m, run_name="run_m2", parent_checkpoint=str(runs_root / aro_rel)).to_payload(),
        data_root=str(data_root),
        runs_root=str(runs_root),
        device="cpu",
        commit_volume=False,
    )["run_name"] == "run_m2"

    missing_rel = "late_parent/p.pt"

    def _materialize() -> None:
        events.append("reload_created")
        dst = runs_root / missing_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        _ = dst.write_bytes((runs_root / aro_rel).read_bytes())

    monkeypatch.setattr("aro.train.modal_train._runs_vol.reload", _materialize)
    assert run_modal_recursive_adapt.local(
        replace(spec_m, run_name="run_m3", parent_checkpoint=missing_rel).to_payload(),
        data_root=str(data_root),
        runs_root=str(runs_root),
        device="cpu",
        commit_volume=True,
    )["run_name"] == "run_m3"
    assert events == ["commit", "reload_created", "commit"]

    def _noop(_d: torch.device) -> None:
        return None

    def _mock_gpu_name(_d: torch.device) -> str:
        return "Mock L40S"

    def _mock_alloc(_d: torch.device) -> int:
        return 256 * 1024 * 1024

    def _mock_resv(_d: torch.device) -> int:
        return 512 * 1024 * 1024

    def _mock_cuda_dev(_d: str) -> torch.device:
        return torch.device("cuda")

    def _load_cpu_override(
        p: Path, *, device: str = "cpu", dtype: torch.dtype | None = None
    ) -> tuple[AROLanguageModel | StandardGPTBaseline, str]:
        _ = device
        return load_lm_checkpoint(p, device="cpu", dtype=dtype)

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", _noop)
    monkeypatch.setattr(torch.cuda, "get_device_name", _mock_gpu_name)
    monkeypatch.setattr(torch.cuda, "synchronize", _noop)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", _mock_alloc)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", _mock_resv)
    monkeypatch.setattr("aro.train.recursive_adapt.resolve_device", _mock_cuda_dev)
    monkeypatch.setattr("aro.train.recursive_adapt.load_lm_checkpoint", _load_cpu_override)
    rt_cuda = prepare_adapt_runtime(replace(spec_m, control_mode="flat_aro"), data_root, runs_root, "cuda")
    assert rt_cuda.gpu_actual == "Mock L40S"
    assert peak_vram_mib(torch.device("cuda")) == pytest.approx(512.0)
    assert isinstance(CurriculumContext(get_lexicon("id_regression"), {}, tok), CurriculumContext)


def test_staged_curriculum_phase_a_and_gate_a(tmp_path: Path) -> None:
    data_root, _, tok = _prepare_tiny_scaling_dir(tmp_path)
    runs_root = tmp_path / "runs"
    aro_rel, _ = _save_tiny_parents(runs_root, tok.get_vocab_size())
    spec_staged = RecursiveAdaptSpec.from_payload(
        {
            **_common_spec_fields(),
            "run_name": "run_staged_norel",
            "parent_checkpoint": aro_rel,
            "stage": "j4",
            "use_relation_match": False,
            "staged_curriculum": True,
            "phase_a_steps": 2,
            "spatial_dim_invariant_init": False,
            "frozen_steps": 4,
            "joint_steps": 1,
        }
    )
    res_staged = run_recursive_adaptation(spec_staged, data_root=data_root, runs_root=runs_root, device="cpu")
    assert res_staged.synth_examples_seen == 40
    assert res_staged.gate_a_metrics is not None
    assert res_staged.gate_a_metrics["finite"] == pytest.approx(1.0)
    res_def_st = run_recursive_adaptation(
        replace(spec_staged, run_name="run_staged_def", phase_a_steps=0, joint_steps=0),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )
    assert res_def_st.gate_a_metrics is None
    loaded_staged, _ = load_lm_checkpoint(Path(res_staged.after_joint_checkpoint))
    assert isinstance(loaded_staged, AROLanguageModel)
    assert loaded_staged.cfg.recursive_use_relation_match is False
