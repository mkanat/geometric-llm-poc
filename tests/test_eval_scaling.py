"""Tests for P0.5 fast Tier B scaling evaluator, doc long-context, and geometric observables."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.scaling_corpus import PackedCorpusConfig, pack_document_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import seed_all
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.eval_deep_reasoning import EvalConditionSpec, evaluate_suite_condition
from aro.train.eval_scaling import (
    FastLMPanelConfig,
    LongContextConfig,
    TierBSnapshotConfig,
    build_tier_b_reasoning_suites,
    evaluate_doc_long_context,
    evaluate_fast_lm_panel,
    evaluate_subspace_pruning,
    evaluate_suite_batched_fast,
    load_scaling_checkpoint,
    main,
    measure_geometric_observables,
    run_tier_b_snapshot,
)
from aro.train.scaling_runner import (
    ScalingJobSpec,
    instantiate_model_from_cfg,
    save_inference_checkpoint,
)
from aro.train.train_lm import load_token_tensor

if TYPE_CHECKING:
    from aro.data.scaling_corpus import PackedCorpusManifest
    from aro.layers import AROLayer

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _tiny_aro(
    vocab_size: int,
    *,
    use_recursive: bool = True,
    attn_kernel: str = "algebraic",
    recursive_evidence_gate: bool = True,
    recursive_hops: int = 1,
) -> AROLanguageModel:
    seed_all(11)
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            spatial_dim=4,
            num_channels=12,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            max_seq_len=32,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic" if attn_kernel == "algebraic" else "exp_rbf",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=use_recursive,
            witness_match_channels=4,
            witness_hops=1,
            use_recursive_mediator=use_recursive,
            recursive_channels=8,
            recursive_rounds=3,
            recursive_hops=recursive_hops,
            recursive_evidence_gate=recursive_evidence_gate,
            recursive_use_contextual_struct=True,
        )
    )
    _ = model.eval()
    return model


def _tiny_gpt(vocab_size: int) -> StandardGPTBaseline:
    seed_all(13)
    model = StandardGPTBaseline(
        GPTConfig(vocab_size=vocab_size, max_seq_len=32, d_model=16, n_layers=1, n_heads=2, ffn_mult=2)
    )
    _ = model.eval()
    return model


def _make_eval_corpus(tmp_path: Path) -> tuple[Path, PackedCorpusManifest]:
    base_sent = "The little dog walked beside the warm river while Mary carried a small green basket. "
    corpus_dir = tmp_path / "corpus"
    docs = [f"Doc {idx}: " + (base_sent * 12) for idx in range(12)]
    manifest = pack_document_corpus(
        docs,
        PackedCorpusConfig(
            output_dir=corpus_dir,
            corpus_name="eval_test",
            tokenizer_path=_TOKENIZER_PATH,
            seq_len=16,
            max_train_tokens=256,
            dev_tokens=256,
            final_tokens=128,
            min_long_doc_tokens=80,
            max_long_docs=4,
            seed=5,
            shuffle_buffer_docs=4,
        ),
    )
    return corpus_dir, manifest


def test_batched_fast_matches_reference_deep_reasoning_exact() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    vocab_size = tok.get_vocab_size()
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            family="compositional_joins",
            split="template_transfer",
            pool_split="dev",
            num_groups=2,
            difficulty=2,
            num_paths=2,
            seed=42,
        ),
        tok,
    )

    aro_c = _tiny_aro(vocab_size, use_recursive=True, recursive_evidence_gate=True).to(dtype=torch.float64)
    fast_res = evaluate_suite_batched_fast(aro_c, tok, suite, batch_size=3, sweep_recursive=True)
    checks: list[tuple[str, RecursiveRunOptions, bool]] = [
        ("T3_H0_recTrue", RecursiveRunOptions(n_rounds=3, n_hops=0, recursive_access=True), False),
        ("T3_H1_recTrue", RecursiveRunOptions(n_rounds=3, n_hops=1, recursive_access=True), True),
        ("T3_H2_recTrue", RecursiveRunOptions(n_rounds=3, n_hops=2, recursive_access=True), True),
        ("T3_H3_recTrue", RecursiveRunOptions(n_rounds=3, n_hops=3, recursive_access=True), True),
        ("T1_H1_recTrue", RecursiveRunOptions(n_rounds=1, n_hops=1, recursive_access=True), True),
        ("T2_H1_recTrue", RecursiveRunOptions(n_rounds=2, n_hops=1, recursive_access=True), True),
        ("T3_H1_recFalse", RecursiveRunOptions(n_rounds=3, n_hops=1, recursive_access=False), True),
    ]
    for cond_name, opt, has_ep in checks:
        ref = evaluate_suite_condition(
            aro_c,
            tok,
            suite,
            EvalConditionSpec("aro", cond_name, options=opt, include_endpoint=has_ep),
        )
        got = fast_res[cond_name]
        assert got.question_acc == pytest.approx(ref.metrics.question_acc, abs=1e-12)
        assert got.candidate_set_acc == pytest.approx(ref.metrics.candidate_set_acc, abs=1e-12)
        assert got.mean_margin == pytest.approx(ref.metrics.mean_margin, abs=1e-11)
        assert got.constituent_acc == pytest.approx(ref.metrics.constituent_acc, abs=1e-12)
        if has_ep:
            assert got.endpoint_acc == pytest.approx(ref.metrics.endpoint_acc, abs=1e-12)

    aro_no_eg = _tiny_aro(vocab_size, use_recursive=True, recursive_evidence_gate=False)
    assert "T3_H3_recTrue" in evaluate_suite_batched_fast(aro_no_eg, tok, suite, batch_size=4)

    gpt = _tiny_gpt(vocab_size).to(dtype=torch.float64)
    fast_gpt = evaluate_suite_batched_fast(gpt, tok, suite, batch_size=3)
    ref_gpt = evaluate_suite_condition(gpt, tok, suite, EvalConditionSpec("gpt", "default"))
    assert fast_gpt["default"].mean_margin == pytest.approx(ref_gpt.metrics.mean_margin, abs=1e-11)
    assert fast_gpt["default"].question_acc == pytest.approx(ref_gpt.metrics.question_acc, abs=1e-12)


def test_fast_lm_panel_and_doc_long_context(tmp_path: Path) -> None:
    vocab_size = Tokenizer.from_file(str(_TOKENIZER_PATH)).get_vocab_size()
    corpus_dir, manifest = _make_eval_corpus(tmp_path)
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)
    aro_c = _tiny_aro(vocab_size, use_recursive=True)

    lm_def = evaluate_fast_lm_panel(aro_c, dev_data, manifest)
    assert lm_def.num_targets > 0
    assert lm_def.rare_token_nll > 0.0
    lm_const = evaluate_fast_lm_panel(
        aro_c,
        torch.zeros(33, dtype=torch.uint16),
        manifest,
        FastLMPanelConfig(num_targets=16, seq_len=16, batch_size=1),
    )
    assert lm_const.rare_token_nll == pytest.approx(0.0)
    rare_dev = torch.cat(
        [
            torch.arange(1, 18, dtype=torch.long).to(torch.uint16),
            torch.arange(100, 600, dtype=torch.long).repeat(5).to(torch.uint16),
        ]
    )
    lm_rare = evaluate_fast_lm_panel(
        aro_c, rare_dev, manifest, FastLMPanelConfig(num_targets=16, seq_len=16, batch_size=1)
    )
    assert lm_rare.freq_token_nll == pytest.approx(0.0)

    long_path = corpus_dir / "long_docs.json"
    assert (
        evaluate_doc_long_context(
            aro_c, long_path, manifest, LongContextConfig(lengths=(16, 32), target_window=8, max_docs=2)
        ).num_docs
        == 2
    )
    assert (
        evaluate_doc_long_context(
            aro_c, long_path, manifest, LongContextConfig(lengths=(16, 32), target_window=8, max_docs=1)
        ).num_docs
        == 1
    )
    orig_docs = cast("list[dict[str, object]]", json.loads(long_path.read_text(encoding="utf-8")))
    mixed_path = tmp_path / "mixed_long.json"
    _ = mixed_path.write_text(
        json.dumps(
            [{"doc_id": 99, "num_tokens": 5, "num_utf8_bytes": 5, "token_ids": [1, 2, 3, 4, 5]}, *orig_docs[:1]]
        ),
        encoding="utf-8",
    )
    assert (
        evaluate_doc_long_context(
            aro_c, mixed_path, manifest, LongContextConfig(lengths=(16, 32), target_window=8, max_docs=2)
        ).num_docs
        == 1
    )
    with pytest.raises(ValueError, match="No documents"):
        _ = evaluate_doc_long_context(aro_c, long_path, manifest)


def test_geometric_observables_and_subspace_pruning(tmp_path: Path) -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    vocab_size = tok.get_vocab_size()
    corpus_dir, manifest = _make_eval_corpus(tmp_path)
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)
    xb = dev_data[:32].view(2, 16).to(torch.long)
    yb = dev_data[1:33].view(2, 16).to(torch.long)

    aro_c = _tiny_aro(vocab_size, use_recursive=True)
    g_c = measure_geometric_observables(aro_c, xb, yb, tokenizer=tok, answerable_prompts=("Mary saw Bob.",))
    assert g_c is not None
    assert g_c.spatial_effective_dim > 0.0
    assert len(g_c.layer_rel_displacement) == 2
    assert len(g_c.time_ruler_coeffs) == 4
    assert measure_geometric_observables(aro_c, xb, yb, tokenizer=None) is not None
    assert measure_geometric_observables(aro_c, xb, yb, tokenizer=tok, answerable_prompts=()) is not None
    assert measure_geometric_observables(_tiny_aro(vocab_size, recursive_hops=0), xb, yb) is not None

    aro_b = _tiny_aro(vocab_size, use_recursive=False)
    for mod in aro_b.layers:
        cast("AROLayer", mod).attn.log_gamma_time = None
    g_b = measure_geometric_observables(aro_b, xb, yb)
    assert g_b is not None
    assert g_b.time_ruler_coeffs == ()
    with pytest.raises(ValueError, match="RecursiveMediatorBranch"):
        _ = aro_b.blend_recursive_output(
            torch.zeros((1, 2, 12, 4)), torch.zeros((1, 2, 12, 4)), torch.zeros((1, 2))
        )

    aro_rbf = _tiny_aro(vocab_size, use_recursive=False, attn_kernel="exp_rbf")
    assert measure_geometric_observables(aro_rbf, xb, yb) is not None
    with torch.no_grad():
        _ = aro_rbf.token_emb.zero_()
    g_zero = measure_geometric_observables(aro_rbf, xb, yb)
    assert g_zero is not None
    assert g_zero.spatial_effective_dim == pytest.approx(0.0)
    assert measure_geometric_observables(_tiny_gpt(vocab_size), xb, yb) is None

    pruned = evaluate_subspace_pruning(aro_b, dev_data, (2, 4), num_windows=2, seq_len=16)
    assert len(pruned) == 2
    assert pruned[1].principal_delta == pytest.approx(0.0, abs=1e-5)
    with pytest.raises(ValueError, match="keep_dim"):
        _ = evaluate_subspace_pruning(aro_b, dev_data, (0,), num_windows=2, seq_len=16)
    with pytest.raises(ValueError, match="keep_dim"):
        _ = evaluate_subspace_pruning(aro_b, dev_data, (99,), num_windows=2, seq_len=16)


def test_tier_b_snapshot_checkpoint_loader_and_cli(tmp_path: Path) -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    vocab_size = tok.get_vocab_size()
    corpus_dir, _ = _make_eval_corpus(tmp_path)
    babi_dir = tmp_path / "babi"
    babi_dir.mkdir()
    _ = (babi_dir / "qa1_single-supporting-fact_train.txt").write_text(
        "1 Mary moved to the kitchen.\n2 Where is Mary?\tkitchen\t1\n", encoding="utf-8"
    )

    aro_c = _tiny_aro(vocab_size, use_recursive=True)
    aro_ckpt = tmp_path / "aro_c.pt"
    save_inference_checkpoint(aro_ckpt, aro_c, ScalingJobSpec("aro_c", "aro", asdict(aro_c.cfg), "c"), {"step": 1})
    out_json = tmp_path / "out" / "snap.json"
    snap_aro = run_tier_b_snapshot(
        aro_ckpt,
        TierBSnapshotConfig(
            corpus_dir=corpus_dir,
            tokenizer_path=_TOKENIZER_PATH,
            num_lm_targets=32,
            lm_seq_len=16,
            lm_batch_size=2,
            long_doc_lengths=(16, 32),
            long_doc_max_docs=1,
            long_doc_target_window=8,
            reasoning_groups=1,
            babi_dir=babi_dir,
            babi_sample_count=4,
        ),
        output_json=out_json,
    )
    assert out_json.exists()
    assert "qa1" in snap_aro.babi
    assert len(snap_aro.reasoning) == 8

    gpt = _tiny_gpt(vocab_size)
    gpt_ckpt = tmp_path / "gpt.pt"
    save_inference_checkpoint(gpt_ckpt, gpt, ScalingJobSpec("gpt", "gpt", asdict(gpt.cfg), "c"), {"step": 1})
    loaded_g, kind_g, _ = load_scaling_checkpoint(gpt_ckpt)
    assert kind_g == "gpt"
    assert isinstance(loaded_g, StandardGPTBaseline)
    no_long_dir = tmp_path / "corpus_nolong"
    _ = pack_document_corpus(
        [f"Doc {idx}: The little dog walked near the warm river every morning. " * 4 for idx in range(12)],
        PackedCorpusConfig(
            output_dir=no_long_dir,
            corpus_name="nolong",
            tokenizer_path=_TOKENIZER_PATH,
            seq_len=16,
            max_train_tokens=256,
            dev_tokens=256,
            final_tokens=128,
            min_long_doc_tokens=9999,
            max_long_docs=0,
            seed=5,
            shuffle_buffer_docs=4,
        ),
    )
    snap_gpt = run_tier_b_snapshot(
        gpt_ckpt,
        TierBSnapshotConfig(
            corpus_dir=no_long_dir,
            tokenizer_path=_TOKENIZER_PATH,
            num_lm_targets=32,
            lm_seq_len=16,
            lm_batch_size=2,
            reasoning_groups=1,
        ),
    )
    assert snap_gpt.long_context is None
    assert snap_gpt.geometric is None
    assert (
        main(
            [
                "--checkpoint",
                str(gpt_ckpt),
                "--corpus-dir",
                str(no_long_dir),
                "--tokenizer",
                str(_TOKENIZER_PATH),
                "--reasoning-groups",
                "1",
                "--num-lm-targets",
                "32",
            ]
        )
        == 0
    )
    with pytest.raises(ValueError, match="Unsupported model_kind"):
        _ = instantiate_model_from_cfg("rnn", {})
    assert set(build_tier_b_reasoning_suites(tok, num_groups=1)) == {
        "A_lex",
        "C_p1_tmpl",
        "C_p2_tmpl",
        "C_p3_tmpl",
        "C_p2_lex",
        "E_d0",
        "E_d2",
        "B_256",
    }
