"""Tests for Stage 3 reproducible recursive adaptation (`src/aro/train/recursive_adapt.py`)."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.deep_reasoning_templates import (
    DEV_ANIMALS,
    RELATION_TEMPLATES,
    TEST_OBJECTS,
    get_lexicon,
)
from aro.data.scaling_corpus import PackedCorpusConfig, pack_document_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import peak_vram_mib, seed_all
from aro.train.modal_train import run_modal_recursive_adapt
from aro.train.recursive_adapt import (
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
    prepare_adapt_runtime,
    run_recursive_adaptation,
    sample_synth_batch,
    select_frozen_gen,
)
from tests.tiny_corpus import write_tiny_sota_v4_corpus

if TYPE_CHECKING:
    from collections.abc import Callable

    from aro.recursive_mediator import RecursiveBranchTrace
    from aro.train.recursive_adapt import CurriculumContext, RecursiveAdaptResult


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
    base_sents = [f" {w} " for w in vocab_words] + [
        f"The {w} was in the park." for w in vocab_words
    ]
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
        "Lily carried the coat to the park and Tom saw the red stone by the river. "
        * 12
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
        {
            "model_kind": "aro",
            "model_cfg": asdict(aro_cfg),
            "state_dict": aro_mod.state_dict(),
        },
        runs_root / aro_rel,
    )

    gpt_cfg = GPTConfig(
        vocab_size=vocab_size,
        max_seq_len=64,
        d_model=16,
        n_layers=1,
        n_heads=2,
        ffn_mult=2,
    )
    gpt_mod = StandardGPTBaseline(gpt_cfg)
    gpt_rel = "parent_gpt/step_001500.pt"
    (runs_root / gpt_rel).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_kind": "gpt",
            "model_cfg": asdict(gpt_cfg),
            "state_dict": gpt_mod.state_dict(),
        },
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


@pytest.mark.parametrize(
    ("stage", "control_mode", "expected"),
    [
        ("j0", "recursive_aro", ("lm", "synth_ans")),
        ("j1", "recursive_aro", ("lm", "synth_ans")),
        ("j2", "recursive_aro", ("lm", "synth_ans", "hop", "boundary")),
        ("j3", "recursive_aro", ("lm", "synth_ans", "hop", "boundary", "gate")),
        ("j4", "recursive_aro", ("lm", "synth_ans", "hop", "boundary", "gate")),
        ("j5", "recursive_aro", ("lm", "synth_ans", "hop", "boundary", "gate", "halt")),
        ("j5", "flat_aro", ("lm", "synth_ans")),
        ("j5", "gpt", ("lm", "synth_ans")),
    ],
)
def test_stage_selects_supervision_signals(
    stage: str, control_mode: str, expected: tuple[str, ...]
) -> None:
    spec = RecursiveAdaptSpec.from_payload(
        {
            "run_name": "r",
            "parent_checkpoint": "p.pt",
            "corpus_subdir": "c",
            "stage": stage,
            "control_mode": control_mode,
        }
    )
    assert spec.supervision_types == expected
    assert spec.resolved_recursive_hops == (1 if stage in {"j0", "j1"} else 3)


def test_adapt_spec_payload_roundtrip_and_seed_resolution() -> None:
    spec = RecursiveAdaptSpec(
        "r_j5",
        "p.pt",
        "c",
        stage="j5",
        aux_seed=999,
        recursive_hops=4,
        precision="fp64",
    )
    assert RecursiveAdaptSpec.from_payload(spec.to_payload()) == spec
    assert spec.resolved_aux_seed == 999
    assert spec.resolved_recursive_hops == 4
    # Without an explicit aux seed the recursive init seed follows the run seed.
    a = RecursiveAdaptSpec("a", "p.pt", "c", seed=1)
    b = RecursiveAdaptSpec("b", "p.pt", "c", seed=2)
    assert a.resolved_aux_seed != b.resolved_aux_seed
    assert a.resolved_aux_seed != a.seed


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"bogus": 1}, "Unknown RecursiveAdaptSpec keys"),
        ({"stage": "j9"}, "Unsupported stage"),
        ({"control_mode": "rnn"}, "Unsupported control_mode"),
        ({"precision": "bf16"}, "Unsupported precision"),
    ],
)
def test_adapt_spec_rejects_invalid_payloads(
    extra: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = RecursiveAdaptSpec.from_payload(
            {"run_name": "x", "parent_checkpoint": "p", "corpus_subdir": "c", **extra}
        )


def test_adapt_spec_parses_booleans_strictly() -> None:
    base: dict[str, object] = {
        "run_name": "x",
        "parent_checkpoint": "p",
        "corpus_subdir": "c",
    }
    spec = RecursiveAdaptSpec.from_payload({**base, "use_relation_match": "false"})
    assert spec.use_relation_match is False
    with pytest.raises(TypeError, match="staged_curriculum must be a boolean"):
        _ = RecursiveAdaptSpec.from_payload({**base, "staged_curriculum": "no"})


def test_adaptation_rejects_sharded_corpora(tmp_path: Path) -> None:
    _ = write_tiny_sota_v4_corpus(tmp_path / "data" / "v4")
    spec = RecursiveAdaptSpec("r", "parent.pt", "v4")
    with pytest.raises(ValueError, match="needs a monolithic corpus"):
        _ = prepare_adapt_runtime(spec, tmp_path / "data", tmp_path / "runs", "cpu")


def test_frozen_schedule_runs_staged_curriculum_phases() -> None:
    plain = RecursiveAdaptSpec("r", "p.pt", "c", stage="j4", frozen_steps=40)
    assert frozen_step_schedule(plain, 1, 3) == ("j4", 3)
    staged = replace(plain, staged_curriculum=True)
    # Default phases: first quarter atomic J1 at H=1, second quarter 2-hop atomic, then the target stage.
    assert frozen_step_schedule(staged, 10, 3) == ("j1", 1)
    assert frozen_step_schedule(staged, 20, 3) == ("atomic_p2", 2)
    assert frozen_step_schedule(staged, 21, 3) == ("j4", 3)
    explicit = replace(staged, phase_a_steps=600)
    assert frozen_step_schedule(explicit, 600, 3) == ("j1", 1)
    assert frozen_step_schedule(explicit, 900, 3) == ("atomic_p2", 2)
    assert frozen_step_schedule(explicit, 901, 3) == ("j4", 3)
    # Phase A steps beyond 300 draw from an independent stream so later phases see the same data.
    g_main = torch.Generator().manual_seed(1)
    g_extra = torch.Generator().manual_seed(2)
    assert select_frozen_gen(300, explicit, g_main, g_extra) is g_main
    assert select_frozen_gen(301, explicit, g_main, g_extra) is g_extra
    assert select_frozen_gen(601, explicit, g_main, g_extra) is g_main
    assert select_frozen_gen(301, staged, g_main, g_extra) is g_main


@pytest.fixture(scope="module")
def tok(tmp_path_factory: pytest.TempPathFactory) -> Tokenizer:
    return _build_training_test_tokenizer(tmp_path_factory.mktemp("tok") / "tok.json")


@pytest.fixture(scope="module")
def ctx(tok: Tokenizer) -> CurriculumContext:
    return build_curriculum_context(tok)


def test_training_lexicon_certification_rejects_heldout_and_unseen_words(
    ctx: CurriculumContext,
) -> None:
    certify_training_lexicon(ctx.lex)
    with pytest.raises(ValueError, match="held-out DEV/TEST"):
        certify_training_lexicon(
            replace(ctx.lex, animals=(DEV_ANIMALS[0], *ctx.lex.animals[1:]))
        )
    with pytest.raises(ValueError, match="STEP23_ALL_SEEN_WORDS"):
        certify_training_lexicon(
            replace(ctx.lex, objects=("zxq_invented_word", *ctx.lex.objects[1:]))
        )


def test_curriculum_requires_single_token_lexicon() -> None:
    tiny_tok = Tokenizer(models.BPE())
    tiny_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tiny_tok.train_from_iterator(
        ["hello world"], trainers.BpeTrainer(vocab_size=32, min_frequency=1)
    )
    with pytest.raises(ValueError, match=">=4 single-token"):
        _ = build_curriculum_context(tiny_tok)


def test_curriculum_stages_and_heldout_disjointness(
    tok: Tokenizer, ctx: CurriculumContext
) -> None:
    gen = torch.Generator().manual_seed(123)
    heldout_snippets = [
        t.fact_fmt.split("{")[0].strip()
        for rel_t in RELATION_TEMPLATES.values()
        for t in rel_t
        if t.is_heldout and len(t.fact_fmt.split("{")[0].strip()) >= 6
    ]
    j0_exs = [generate_synth_example("j0", ctx, gen) for _ in range(40)]
    assert all(
        e.task_kind == "atomic" and e.is_answerable and len(e.hop_target_ids) == 1
        for e in j0_exs
    )
    j1_exs = [generate_synth_example("j1", ctx, gen) for _ in range(40)]
    assert all(e.task_kind == "atomic" and e.is_answerable for e in j1_exs)

    j2_exs = [generate_synth_example("j2", ctx, gen) for _ in range(300)]
    assert {e.task_kind for e in j2_exs} == {
        "atomic",
        "join2",
        "join3",
        "syntax",
        "state",
        "unanswerable",
    }
    assert max(len(e.hop_target_ids) for e in j2_exs) == 3  # P=4 strictly excluded
    for ex in j2_exs:
        assert ex.is_answerable == (ex.task_kind != "unanswerable")
        assert ex.prompt_ids[ex.fact_prefix_len :]  # a query follows the facts
        decoded = tok.decode(list(ex.prompt_ids))
        for bad_w in (*DEV_ANIMALS, *TEST_OBJECTS):
            assert f" {bad_w} " not in f" {decoded} "
        for h_snip in heldout_snippets:
            assert h_snip not in decoded


def test_synth_batch_is_right_padded_with_hop_targets(ctx: CurriculumContext) -> None:
    batch = sample_synth_batch("j3", 12, 3, ctx, torch.Generator().manual_seed(5))
    assert batch.input_ids.shape[0] == 12
    assert batch.hop_targets.shape == (12, 3)
    assert batch.n_tokens == int(batch.valid_mask.sum().item())
    lengths = batch.valid_mask.sum(dim=1)
    assert torch.equal(
        batch.valid_mask, torch.arange(batch.input_ids.shape[1]) < lengths.unsqueeze(1)
    )
    assert bool((batch.answer_pos < lengths).all())
    assert torch.equal((batch.hop_targets >= 0).sum(dim=1), batch.path_lens)
    answerable = batch.is_answerable
    path_len = batch.path_lens[answerable]
    final_hop = (
        batch.hop_targets[answerable].gather(1, (path_len - 1).unsqueeze(1)).squeeze(1)
    )
    assert torch.equal(final_hop, batch.answer_ids[answerable])
    again = sample_synth_batch("j3", 12, 3, ctx, torch.Generator().manual_seed(5))
    assert torch.equal(again.input_ids, batch.input_ids)


def _tiny_aro_parent(vocab_size: int, *, spatial_dim: int = 4) -> AROLanguageModel:
    seed_all(11)
    return AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            max_seq_len=64,
            num_channels=8,
            spatial_dim=spatial_dim,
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
    )


def _tiny_gpt_parent(vocab_size: int) -> StandardGPTBaseline:
    seed_all(11)
    return StandardGPTBaseline(
        GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=64,
            d_model=16,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
    )


def _rec_state(
    model: AROLanguageModel | StandardGPTBaseline,
) -> dict[str, torch.Tensor]:
    sd = cast("dict[str, torch.Tensor]", model.state_dict())
    return {
        k: v
        for k, v in sd.items()
        if k.startswith("recursive_branch.") or k == "recursive_blend_raw"
    }


def test_attach_branch_type_checks_and_controls_pass_through(tok: Tokenizer) -> None:
    aro_parent = _tiny_aro_parent(tok.get_vocab_size())
    gpt_parent = _tiny_gpt_parent(tok.get_vocab_size())
    spec_gpt = RecursiveAdaptSpec("g", "p", "c", control_mode="gpt")
    spec_flat = RecursiveAdaptSpec("f", "p", "c", control_mode="flat_aro")
    with pytest.raises(TypeError, match="StandardGPTBaseline"):
        _ = attach_recursive_branch(aro_parent, spec_gpt)
    with pytest.raises(TypeError, match="AROLanguageModel"):
        _ = attach_recursive_branch(gpt_parent, spec_flat)
    assert attach_recursive_branch(gpt_parent, spec_gpt) is gpt_parent
    assert attach_recursive_branch(aro_parent, spec_flat) is aro_parent


def test_attach_branch_keeps_parent_weights_and_warm_starts(tok: Tokenizer) -> None:
    parent = _tiny_aro_parent(tok.get_vocab_size())
    spec_j4 = RecursiveAdaptSpec(
        "r", "p", "c", stage="j4", recursive_channels=8, recursive_struct_heads=2
    )
    child = attach_recursive_branch(parent, spec_j4)
    assert isinstance(child, AROLanguageModel)
    assert child.recursive_branch is not None
    assert child.cfg.recursive_use_addr_pointers is True
    child_sd = cast("dict[str, torch.Tensor]", child.state_dict())
    for k, v in cast("dict[str, torch.Tensor]", parent.state_dict()).items():
        assert torch.equal(child_sd[k], v), k
    # Attaching J5 to a (trained) J4 child keeps the J4 recursive weights instead of re-initializing them.
    with torch.no_grad():
        for v in _rec_state(child).values():
            _ = v.add_(0.5)
    grandchild = attach_recursive_branch(child, replace(spec_j4, stage="j5"))
    assert isinstance(grandchild, AROLanguageModel)
    assert grandchild.cfg.recursive_adaptive_halt is True
    for k, v in _rec_state(child).items():
        assert torch.equal(_rec_state(grandchild)[k], v), k


def test_attach_branch_recursive_init_is_spatial_dim_invariant(tok: Tokenizer) -> None:
    spec = RecursiveAdaptSpec(
        "rn", "p", "c", stage="j4", recursive_channels=8, recursive_struct_heads=2
    )
    rec4 = _rec_state(
        attach_recursive_branch(
            _tiny_aro_parent(tok.get_vocab_size(), spatial_dim=4), spec
        )
    )
    rec8 = _rec_state(
        attach_recursive_branch(
            _tiny_aro_parent(tok.get_vocab_size(), spatial_dim=8), spec
        )
    )
    assert rec4
    assert rec4.keys() == rec8.keys()
    for k, v in rec4.items():
        assert torch.equal(v, rec8[k]), f"Mismatch on {k}"
    # Attachment is deterministic given the aux seed, with or without the invariant init.
    legacy = replace(spec, spatial_dim_invariant_init=False)
    parent = _tiny_aro_parent(tok.get_vocab_size())
    first = _rec_state(attach_recursive_branch(parent, legacy))
    second = _rec_state(attach_recursive_branch(parent, legacy))
    assert all(torch.equal(v, second[k]) for k, v in first.items())


def test_recursive_losses_require_a_recursive_branch(
    tok: Tokenizer, ctx: CurriculumContext
) -> None:
    aro_parent = _tiny_aro_parent(tok.get_vocab_size())
    spec = RecursiveAdaptSpec("r", "p", "c")
    sb = sample_synth_batch("j3", 4, 3, ctx, torch.Generator().manual_seed(5))
    with pytest.raises(ValueError, match="recursive_branch"):
        _ = compute_recursive_synth_metrics(aro_parent, sb, spec, freeze_backbone=True)
    zeros = torch.zeros((2, 6), dtype=torch.long)
    with pytest.raises(ValueError, match="recursive_branch"):
        _ = compute_recursive_lm_loss(aro_parent, zeros, zeros, spec)


def _all_unanswerable_batch() -> SynthBatch:
    return SynthBatch(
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


def test_answer_losses_vanish_on_all_unanswerable_batches(tok: Tokenizer) -> None:
    spec = RecursiveAdaptSpec("r", "p", "c", stage="j5")
    rec_mod = attach_recursive_branch(_tiny_aro_parent(tok.get_vocab_size()), spec)
    assert isinstance(rec_mod, AROLanguageModel)
    batch = _all_unanswerable_batch()
    m_unans = compute_recursive_synth_metrics(
        rec_mod, batch, spec, freeze_backbone=True
    )
    assert m_unans.synth_ans_loss == pytest.approx(0.0)
    assert m_unans.hop_loss == pytest.approx(0.0)
    assert m_unans.boundary_loss == pytest.approx(0.0)
    assert m_unans.halt_loss == pytest.approx(0.0)
    assert m_unans.gate_loss > 0.0 or m_unans.unanswerable_gate == pytest.approx(0.0)

    gpt = _tiny_gpt_parent(tok.get_vocab_size())
    lm_x = torch.zeros((2, 4), dtype=torch.long)
    c_m = compute_control_joint_step(
        gpt, (lm_x, lm_x), batch, RecursiveAdaptSpec("g", "p", "c", control_mode="gpt")
    )
    assert c_m.synth_ans_loss == pytest.approx(0.0)
    assert c_m.lm_loss > 0.0


def _no_boundary_trace(
    tok: Tokenizer, ctx: CurriculumContext
) -> tuple[AROLanguageModel, SynthBatch, RecursiveBranchTrace, torch.Tensor]:
    """Recursive model without learned boundary/halting, a J3 batch, and its branch trace."""
    rec_mod = attach_recursive_branch(
        _tiny_aro_parent(tok.get_vocab_size()),
        RecursiveAdaptSpec("r", "p", "c", stage="j5"),
    )
    assert isinstance(rec_mod, AROLanguageModel)
    model = AROLanguageModel(
        replace(
            rec_mod.cfg, recursive_learned_boundary=False, recursive_adaptive_halt=False
        )
    )
    assert model.recursive_branch is not None
    sb = sample_synth_batch("j3", 4, 3, ctx, torch.Generator().manual_seed(9))
    frame = model.run_flat_pathway(sb.input_ids)[2]
    trace = model.recursive_branch.forward_branch_with_trace(
        sb.input_ids, model.token_emb, frame.vocab_centroid, frame.vocab_scale
    )
    return model, sb, trace, frame.vocab_scale


def test_hop_and_boundary_losses_follow_stage_supervision(
    tok: Tokenizer, ctx: CurriculumContext
) -> None:
    model, sb, trace, v_scale = _no_boundary_trace(tok, ctx)
    spec_j3 = RecursiveAdaptSpec("r", "p", "c", stage="j3")
    hop_loss, bnd_loss = compute_hop_and_boundary_losses(
        model, trace, sb, v_scale, spec_j3
    )
    assert float(bnd_loss.item()) == pytest.approx(
        0.0
    )  # no learned boundary to localize
    assert float(hop_loss.item()) > 0.0
    # J1 has no hop supervision at all.
    j1_losses = compute_hop_and_boundary_losses(
        model, trace, sb, v_scale, replace(spec_j3, stage="j1")
    )
    assert all(float(v.item()) == pytest.approx(0.0) for v in j1_losses)


def test_gate_calibration_on_all_answerable_batch(
    tok: Tokenizer, ctx: CurriculumContext
) -> None:
    _, sb, trace, _ = _no_boundary_trace(tok, ctx)
    conf = trace.match_conf[(torch.arange(sb.input_ids.shape[0]), sb.answer_pos)]
    all_ans = replace(sb, is_answerable=torch.ones_like(sb.is_answerable))
    spec_j5 = RecursiveAdaptSpec("r", "p", "c", stage="j5")
    gate_loss, halt_loss, ans_gate, unans_gate = compute_gate_and_halt_losses(
        trace, conf, all_ans, spec_j5
    )
    assert float(gate_loss.item()) > 0.0
    assert ans_gate == pytest.approx(float(conf.mean().item()))
    assert unans_gate == pytest.approx(0.0)
    assert float(halt_loss.item()) == pytest.approx(
        0.0
    )  # no halting head without adaptive halt
    # Without gate calibration (J2) the gate loss is exactly zero.
    no_gate = compute_gate_and_halt_losses(
        trace, conf, all_ans, replace(spec_j5, stage="j2")
    )
    assert float(no_gate[0].item()) == pytest.approx(0.0)


@pytest.fixture(scope="module")
def adapt_env(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path, str, str]:
    """Packed tiny corpus + saved ARO/GPT parents shared by the end-to-end runs (each uses its own run dir)."""
    root = tmp_path_factory.mktemp("adapt")
    data_root, tok_path, tok = _prepare_tiny_scaling_dir(root)
    runs_root = root / "runs"
    aro_rel, gpt_rel = _save_tiny_parents(runs_root, tok.get_vocab_size())
    return data_root, tok_path, runs_root, aro_rel, gpt_rel


def _run(
    adapt_env: tuple[Path, Path, Path, str, str], **fields: object
) -> RecursiveAdaptResult:
    data_root, _, runs_root, aro_rel, _ = adapt_env
    payload: dict[str, object] = {
        **_common_spec_fields(),
        "parent_checkpoint": aro_rel,
        **fields,
    }
    return run_recursive_adaptation(
        RecursiveAdaptSpec.from_payload(payload),
        data_root=data_root,
        runs_root=runs_root,
        device="cpu",
    )


def test_adaptation_counts_tokens_clips_and_saves_checkpoints(
    adapt_env: tuple[Path, Path, Path, str, str],
) -> None:
    runs_root = adapt_env[2]
    r_j0 = _run(
        adapt_env,
        run_name="run_j0",
        stage="j0",
        frozen_steps=2,
        joint_steps=2,
        grad_clip=1e-6,
    )
    assert r_j0.after_frozen_checkpoint is not None
    assert (
        r_j0.clipped_steps == r_j0.frozen_clipped_steps + r_j0.joint_clipped_steps == 4
    )
    assert r_j0.lm_tokens_seen == 2 * 2 * 16  # joint_steps * lm_batch_size * lm_seq_len
    assert r_j0.synth_examples_seen == 4 * 8  # (frozen + joint) * synth_batch_size
    assert r_j0.lm_nll_delta == pytest.approx(
        r_j0.after_joint_dev_lm_nll - r_j0.parent_dev_lm_nll
    )
    assert [(h.phase, h.step) for h in r_j0.history] == [
        ("frozen", 1),
        ("frozen", 2),
        ("joint", 1),
        ("joint", 2),
    ]
    summary = cast(
        "dict[str, object]",
        json.loads(
            (runs_root / "run_j0" / "adapt_summary.json").read_text(encoding="utf-8")
        ),
    )
    assert summary["lm_tokens_seen"] == r_j0.lm_tokens_seen

    r_j5 = _run(
        adapt_env,
        run_name="run_j5",
        stage="j5",
        frozen_steps=3,
        joint_steps=3,
        eval_every=3,
        grad_clip=100.0,
    )
    assert r_j5.clipped_steps == 0
    # Logged at the first step, every `eval_every` steps, and the last step of each phase.
    assert [(h.phase, h.step) for h in r_j5.history] == [
        ("frozen", 1),
        ("frozen", 3),
        ("joint", 1),
        ("joint", 3),
    ]
    loaded_j5_ckpt = load_checkpoint(Path(r_j5.after_joint_checkpoint))
    loaded_j5, kind_j5 = loaded_j5_ckpt.model, loaded_j5_ckpt.kind
    assert kind_j5 == "aro"
    assert isinstance(loaded_j5, AROLanguageModel)
    assert loaded_j5.cfg.recursive_adaptive_halt is True
    assert loaded_j5.cfg.recursive_use_addr_pointers is True


def test_adaptation_restores_global_torch_settings(
    adapt_env: tuple[Path, Path, Path, str, str],
) -> None:
    matmul = torch.backends.cuda.matmul

    def _globals() -> tuple[int, str, bool, bool, bool]:
        return (
            torch.get_num_threads(),
            torch.get_float32_matmul_precision(),
            bool(matmul.allow_tf32),
            torch.backends.cudnn.allow_tf32,
            bool(matmul.allow_bf16_reduced_precision_reduction),
        )

    def _apply(state: tuple[int, str, bool, bool, bool]) -> None:
        torch.set_num_threads(state[0])
        torch.set_float32_matmul_precision(state[1])
        matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = state[2], state[3]
        matmul.allow_bf16_reduced_precision_reduction = state[4]

    original = _globals()
    relaxed = (2, "high", True, True, True)
    _apply(relaxed)
    try:
        res = _run(
            adapt_env, run_name="globals", stage="j0", frozen_steps=1, joint_steps=1
        )
        assert res.tf32_matmul_enabled is False
        assert _globals() == relaxed
    finally:
        _apply(original)


def test_adaptation_is_reproducible(
    adapt_env: tuple[Path, Path, Path, str, str],
) -> None:
    a = _run(adapt_env, run_name="repro_a", stage="j3", frozen_steps=1, joint_steps=1)
    b = _run(adapt_env, run_name="repro_b", stage="j3", frozen_steps=1, joint_steps=1)
    assert [(h.total_loss, h.dev_lm_nll) for h in a.history] == [
        (h.total_loss, h.dev_lm_nll) for h in b.history
    ]
    sd_a = cast(
        "dict[str, torch.Tensor]",
        torch.load(a.after_joint_checkpoint, weights_only=True)["state_dict"],
    )
    sd_b = cast(
        "dict[str, torch.Tensor]",
        torch.load(b.after_joint_checkpoint, weights_only=True)["state_dict"],
    )
    assert all(torch.equal(v, sd_b[k]) for k, v in sd_a.items())


def test_adaptation_phase_selection_and_controls(
    adapt_env: tuple[Path, Path, Path, str, str],
) -> None:
    _, tok_path, runs_root, _, gpt_rel = adapt_env
    r_frz = _run(
        adapt_env, run_name="run_frz", stage="j3", frozen_steps=1, joint_steps=0
    )
    assert r_frz.lm_tokens_seen == 0
    assert r_frz.after_joint_dev_lm_nll == r_frz.after_frozen_dev_lm_nll

    r_flat = _run(
        adapt_env,
        run_name="run_flat",
        control_mode="flat_aro",
        stage="j3",
        frozen_steps=2,
        joint_steps=1,
    )
    assert r_flat.after_frozen_checkpoint is None
    assert r_flat.synth_examples_seen == 8
    flat_model = load_checkpoint(Path(r_flat.after_joint_checkpoint)).model
    assert isinstance(flat_model, AROLanguageModel)
    assert flat_model.recursive_branch is None

    r_gpt = _run(
        adapt_env,
        run_name="run_gpt",
        parent_checkpoint=str(runs_root / gpt_rel),
        tokenizer_path=str(tok_path),
        control_mode="gpt",
        stage="j3",
        frozen_steps=0,
        joint_steps=1,
        precision="fp64",
    )
    assert r_gpt.model_kind == "gpt"
    assert r_gpt.actual_dtype == "torch.float64"


def test_adaptation_rejects_tokenizer_not_matching_corpus(
    adapt_env: tuple[Path, Path, Path, str, str], tmp_path: Path
) -> None:
    bad_tok = tmp_path / "wrong_tok.json"
    _ = bad_tok.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 does not match"):
        _ = _run(adapt_env, run_name="bad_tok", tokenizer_path=str(bad_tok))


def test_staged_curriculum_reports_gate_a_after_phase_a(
    adapt_env: tuple[Path, Path, Path, str, str],
) -> None:
    fields: dict[str, object] = {
        "stage": "j4",
        "use_relation_match": False,
        "staged_curriculum": True,
        "spatial_dim_invariant_init": False,
        "frozen_steps": 3,
    }
    res = _run(
        adapt_env, run_name="run_staged", phase_a_steps=2, joint_steps=1, **fields
    )
    assert res.gate_a_metrics is not None
    assert res.gate_a_metrics["finite"] == pytest.approx(1.0)
    assert 0.0 <= res.gate_a_metrics["ep_acc"] <= 1.0
    assert res.synth_examples_seen == 4 * 8
    loaded = load_checkpoint(Path(res.after_joint_checkpoint)).model
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.recursive_use_relation_match is False
    assert (
        _run(
            adapt_env,
            run_name="run_staged_def",
            phase_a_steps=0,
            joint_steps=0,
            **fields,
        ).gate_a_metrics
        is None
    )


class _FakeRunsVolume:
    """Stand-in for the Modal `aro-runs` volume (an external cloud boundary)."""

    def __init__(self, on_reload: Callable[[], None] | None = None) -> None:
        self.events: list[str] = []
        self._on_reload: Callable[[], None] | None = on_reload

    def reload(self) -> None:
        self.events.append("reload")
        if self._on_reload is not None:
            self._on_reload()

    def commit(self) -> None:
        self.events.append("commit")


@pytest.mark.filterwarnings(
    "ignore:The run_modal_recursive_adapt function is executing locally"
)
def test_modal_wrapper_reloads_missing_parent_and_commits(
    adapt_env: tuple[Path, Path, Path, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, _, runs_root, aro_rel, _ = adapt_env
    missing_rel = "late_parent/p.pt"

    def _materialize() -> None:
        dst = runs_root / missing_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        _ = dst.write_bytes((runs_root / aro_rel).read_bytes())

    vol = _FakeRunsVolume(_materialize)
    monkeypatch.setattr("aro.train.modal_train._runs_vol", vol)
    spec = RecursiveAdaptSpec.from_payload(
        {
            **_common_spec_fields(),
            "run_name": "run_m",
            "parent_checkpoint": missing_rel,
            "stage": "j2",
            "frozen_steps": 1,
            "joint_steps": 0,
        }
    )
    kwargs: dict[str, str] = {
        "data_root": str(data_root),
        "runs_root": str(runs_root),
        "device": "cpu",
    }
    out = run_modal_recursive_adapt.local(
        spec.to_payload(), commit_volume=True, **kwargs
    )
    assert out["run_name"] == "run_m"
    assert vol.events == ["reload", "commit"]
    # Parent now present: no reload; with commit disabled the volume is untouched.
    vol.events.clear()
    out2 = run_modal_recursive_adapt.local(
        replace(spec, run_name="run_m2").to_payload(), commit_volume=False, **kwargs
    )
    assert out2["run_name"] == "run_m2"
    assert (runs_root / "run_m2" / "after_frozen.pt").exists()
    assert vol.events == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_cuda_runtime_reports_gpu_and_peak_memory(
    adapt_env: tuple[Path, Path, Path, str, str],
) -> None:
    data_root, _, runs_root, aro_rel, _ = adapt_env
    spec = RecursiveAdaptSpec.from_payload(
        {
            **_common_spec_fields(),
            "run_name": "cuda",
            "parent_checkpoint": aro_rel,
            "control_mode": "flat_aro",
        }
    )
    rt = prepare_adapt_runtime(spec, data_root, runs_root, "cuda")
    assert rt.gpu_actual == torch.cuda.get_device_name(rt.dev)
    assert peak_vram_mib(rt.dev) > 0.0
