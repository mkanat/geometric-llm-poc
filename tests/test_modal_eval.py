"""Tests for durable strict-IEEE heavy scaling & Stage 3 evaluator (`src/aro/train/modal_eval.py`)."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import pytest
import torch
from tokenizers import Tokenizer

from aro.cli import load_lm_checkpoint
from aro.data.scaling_corpus import (
    PackedCorpusConfig,
    pack_document_corpus,
    sha256_file,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import seed_all
from aro.train.modal_eval import (
    HeavyEvalConfig,
    Stage3EvalConfig,
    evaluate_full_observables,
    evaluate_heavy_batch,
    evaluate_rolling_long_context,
    evaluate_stage3_batch,
    paired_doc_bootstrap_ci,
    run_modal_heavy_eval,
    run_modal_stage3_eval,
    summarize_distribution,
)

_TOKENIZER_PATH = Path("/home/mkanat/projects/ai/data/scaling_v1/tokenizer_v2_lossless_4096.json")


def _make_tiny_eval_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    data_root = tmp_path / "data"
    tok_dst = data_root / "scaling_v1" / "tok.json"
    tok_dst.parent.mkdir(parents=True, exist_ok=True)
    _ = tok_dst.write_bytes(_TOKENIZER_PATH.read_bytes())

    base_story = (
        "Once upon a time a friendly little rabbit walked down the sunny garden path. "
        + "The gentle wind moved through the tall green trees near the quiet village pond. "
        + "Every morning the children laughed and played together under the warm bright sky. "
    )
    docs = [base_story * 6 for _ in range(28)]
    corpus_dir = data_root / "scaling_v1" / "tiny_fw"
    _ = pack_document_corpus(
        docs,
        PackedCorpusConfig(
            output_dir=corpus_dir,
            corpus_name="tiny_fw",
            tokenizer_path=tok_dst,
            seq_len=16,
            max_train_tokens=2048,
            dev_tokens=2048,
            final_tokens=1024,
            min_long_doc_tokens=40,
            max_long_docs=4,
            seed=7,
            shuffle_buffer_docs=8,
        ),
    )

    # Also write PG-19 eval long_docs + compact bAbI QA1 file
    (data_root / "scaling_v1" / "pg19_eval").mkdir(parents=True, exist_ok=True)
    _ = (data_root / "scaling_v1" / "pg19_eval" / "long_docs.json").write_text(
        (corpus_dir / "long_docs.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (data_root / "scaling_v1" / "babi").mkdir(parents=True, exist_ok=True)
    _ = (data_root / "scaling_v1" / "babi" / "qa1_single-supporting-fact_test.txt").write_text(
        "1 Mary moved to the bathroom.\n"
        + "2 John went to the hallway.\n"
        + "3 Where is Mary? \tbathroom\t1\n"
        + "1 Daniel went back to the kitchen.\n"
        + "2 Sandra journeyed to the garden.\n"
        + "3 Where is Daniel? \tkitchen\t1\n",
        encoding="utf-8",
    )

    # Save 3 tiny checkpoints: pure ARO-WB, softmax ARO-v04 (no witness), J5 recursive ARO, and GPT
    vocab_size = Tokenizer.from_file(str(tok_dst)).get_vocab_size()
    seed_all(13)
    aro_wb = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            max_seq_len=64,
            num_channels=4,
            spatial_dim=3,
            n_layers=1,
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
            witness_match_channels=2,
            witness_window=3,
        )
    )
    aro_v04 = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            max_seq_len=64,
            num_channels=4,
            spatial_dim=3,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
            time_ruler_mode="log",
            use_bipolar_roles=True,
            use_spatial_frame=True,
            attn_kernel="exp_rbf",
            gate_mode="sigmoid_tanh",
            readout_mode="softmax",
            use_witness=False,
        )
    )
    aro_j5 = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab_size,
            max_seq_len=64,
            num_channels=4,
            spatial_dim=3,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_hops=1,
            witness_heads=2,
            witness_match_channels=2,
            use_recursive_mediator=True,
            recursive_rounds=2,
            recursive_hops=3,
            recursive_channels=4,
            recursive_struct_heads=2,
            recursive_learned_boundary=True,
            recursive_evidence_gate=True,
            recursive_use_contextual_struct=True,
            recursive_adaptive_halt=True,
        )
    )
    gpt = StandardGPTBaseline(
        GPTConfig(vocab_size=vocab_size, max_seq_len=64, d_model=8, n_layers=1, n_heads=2, ffn_mult=2)
    )

    runs = tmp_path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, kind, mod in (
        ("wb.pt", "aro", aro_wb),
        ("v04.pt", "aro", aro_v04),
        ("j5.pt", "aro", aro_j5),
        ("gpt.pt", "gpt", gpt),
    ):
        p = runs / name
        torch.save({"model_kind": kind, "model_cfg": asdict(mod.cfg), "state_dict": mod.state_dict()}, p)
        paths.append(p)
    return data_root, paths[0], paths[1], paths[2], paths[3]


def test_distribution_bootstrap_and_error_guards() -> None:
    dist = summarize_distribution([1.0, 2.0, 3.0, 4.0, 5.0])
    assert dist["mean"] == pytest.approx(3.0)
    assert dist["median"] == pytest.approx(3.0)
    assert dist["max"] == pytest.approx(5.0)
    with pytest.raises(ValueError, match="non-empty"):
        _ = summarize_distribution([])

    ci = paired_doc_bootstrap_ci([[10.0, 30.0], [10.0, 20.0]], [[10.0, 20.0], [10.0, 20.0]], num_resamples=100)
    assert ci["diff_nll"] == pytest.approx(0.5)
    assert ci["ci95_lo"] <= ci["diff_nll"] <= ci["ci95_hi"]
    with pytest.raises(ValueError, match="equal length"):
        _ = paired_doc_bootstrap_ci([[1.0, 2.0]], [])

    gpt = StandardGPTBaseline(GPTConfig(vocab_size=32, max_seq_len=32, d_model=8, n_layers=1, n_heads=2, ffn_mult=2))
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_rolling_long_context(gpt, [], torch.device("cpu"))
    assert evaluate_full_observables(gpt, torch.zeros(128, dtype=torch.long), torch.device("cpu"), seq_len=8) is None


def test_heavy_eval_and_modal_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, p_wb, p_v04, _, p_gpt = _make_tiny_eval_workspace(tmp_path)
    cfg = HeavyEvalConfig.from_payload(
        {
            "corpus_subdir": "scaling_v1/tiny_fw",
            "tokenizer_relpath": "scaling_v1/tok.json",
            "split_name": "dev",
            "num_lm_targets": 256,
            "seq_len": 16,
            "long_doc_len": 37,
            "long_doc_max": 3,
            "long_target_window": 4,
            "obs_groups": 1,
            "obs_babi_count": 2,
        }
    )
    jobs: list[dict[str, object]] = [
        {
            "key": "wb",
            "ckpt_path": str(p_wb),
            "run_131k": True,
            "run_lc128": True,
            "ablate_witness": True,
            "run_pg19": True,
            "run_geom": True,
            "run_obs": True,
        },
        {"key": "v04", "ckpt_path": str(p_v04), "run_131k": False, "ablate_witness": True, "run_geom": True},
        {"key": "gpt", "ckpt_path": str(p_gpt), "run_131k": True, "run_lc128": True, "run_local_gpt_ctrl": True, "run_geom": True, "run_obs": True},
    ]
    # Include one multi-token word in _NN_PROBE_WORDS to exercise len(wids) != 1 branch
    monkeypatch.setattr("aro.train.modal_eval._NN_PROBE_WORDS", (" water", " two words"))
    res = run_modal_heavy_eval.local(
        jobs, cfg_payload=asdict(cfg), data_root=str(data_root), device="cpu"
    )
    wb_e = cast("dict[str, object]", res["wb"])
    assert "dev_top1_acc" in wb_e
    assert "dev_freq_nll" in wb_e
    assert "lc128" in wb_e
    assert "lc128_witness_off" in wb_e
    assert "pg19" in wb_e
    geom = cast("dict[str, object]", wb_e["geom"])
    assert "time_ruler_coeffs" in geom
    assert geom["witness_blend_alpha"] is not None
    assert "vocab_hubness_top1_max_share" in geom
    assert "vocab_reciprocal_nn_rate" in geom
    obs = cast("dict[str, object]", wb_e["obs"])
    assert "vocab_nearest_neighbors" in obs
    assert "greedy_samples" in obs

    v04_geom = cast("dict[str, object]", cast("dict[str, object]", res["v04"])["geom"])
    assert v04_geom["witness_blend_alpha"] is None
    assert "geom" not in cast("dict[str, object]", res["gpt"])

    # Exercise final split, partial-window tail scoring, missing tokenizer, missing long_docs/pg19
    cfg_notok = HeavyEvalConfig(
        corpus_subdir="scaling_v1/tiny_fw",
        tokenizer_relpath="scaling_v1/nonexistent.json",
        split_name="final",
        num_lm_targets=70,
        seq_len=16,
        long_doc_len=9999,
        long_doc_max=0,
        obs_babi_count=0,
    )
    res_fin = evaluate_heavy_batch(
        [{"key": "wb_fin", "ckpt_path": str(p_wb), "run_lc128": True, "run_pg19": True, "run_obs": True}],
        data_root=data_root,
        cfg=cfg_notok,
        device="cpu",
    )
    assert cast("dict[str, object]", res_fin["wb_fin"])["scored_targets"] == 70
    assert "dev_nll" in cast("dict[str, object]", res_fin["wb_fin"])
    assert "lc128" not in cast("dict[str, object]", res_fin["wb_fin"])

    # Missing long_docs.json file branch + default cfg=None guard via missing file path
    (data_root / "scaling_v1" / "pg19_eval" / "long_docs.json").unlink()
    res_no_pg = evaluate_heavy_batch(
        [{"key": "wb_np", "ckpt_path": str(p_wb), "run_131k": False, "run_pg19": True}],
        data_root=data_root,
        cfg=HeavyEvalConfig(
            corpus_subdir="scaling_v1/tiny_fw",
            tokenizer_relpath="scaling_v1/tok.json",
            num_lm_targets=64,
            seq_len=16,
            obs_babi_count=0,
        ),
        device="cpu",
    )
    assert "pg19" not in cast("dict[str, object]", res_no_pg["wb_np"])

    _ = (tmp_path / "data" / "scaling_v1" / "tiny_fw" / "long_docs.json").write_text(
        json.dumps([{"token_ids": [1, 2, 3]}]), encoding="utf-8"
    )
    assert HeavyEvalConfig.from_payload({}).seq_len == 128


def test_heavy_eval_trailing_eod_doc_boundary(tmp_path: Path) -> None:
    data_root, p_wb, _, _, _ = _make_tiny_eval_workspace(tmp_path)
    short_dir = data_root / "scaling_v1" / "short_fw"
    _ = pack_document_corpus(
        ["The red cat sat." for _ in range(40)],
        PackedCorpusConfig(
            output_dir=short_dir,
            corpus_name="short_fw",
            tokenizer_path=data_root / "scaling_v1" / "tok.json",
            seq_len=16,
            max_train_tokens=128,
            dev_tokens=128,
            final_tokens=128,
            min_long_doc_tokens=999,
            max_long_docs=1,
            seed=7,
            shuffle_buffer_docs=4,
        ),
    )
    short_dev = short_dir / "dev.bin"
    man = cast("dict[str, object]", json.loads((short_dir / "manifest.json").read_text(encoding="utf-8")))
    arr = torch.from_file(
        str(short_dev), shared=False, size=short_dev.stat().st_size // 2, dtype=torch.uint16
    ).clone()
    arr[16] = int(str(man["eod_token_id"]))
    _ = short_dev.write_bytes(arr.numpy().tobytes())
    cast("dict[str, object]", man["dev"])["sha256"] = sha256_file(short_dev)
    _ = (short_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    out = evaluate_heavy_batch(
        [{"key": "wb_short", "ckpt_path": str(p_wb), "run_131k": True}],
        data_root=data_root,
        cfg=HeavyEvalConfig(
            corpus_subdir="scaling_v1/short_fw",
            tokenizer_relpath="scaling_v1/tok.json",
            num_lm_targets=16,
            seq_len=16,
        ),
        device="cpu",
    )
    assert "docs" in cast("dict[str, object]", out["wb_short"])


def test_stage3_eval_oracle_autonomous_swaps_and_modal_wrapper(tmp_path: Path) -> None:
    data_root, p_wb, _, p_j5, p_gpt = _make_tiny_eval_workspace(tmp_path)
    j5_loaded, _ = load_lm_checkpoint(p_j5)
    assert isinstance(j5_loaded, AROLanguageModel)
    p_j4 = tmp_path / "runs" / "j4.pt"
    p_j1 = tmp_path / "runs" / "j1.pt"
    for p_dst, n_h in ((p_j4, 3), (p_j1, 1)):
        mod = AROLanguageModel(replace(j5_loaded.cfg, recursive_adaptive_halt=False, recursive_hops=n_h))
        torch.save({"model_kind": "aro", "model_cfg": asdict(mod.cfg), "state_dict": mod.state_dict()}, p_dst)

    s3_cfg = Stage3EvalConfig.from_payload(
        {
            "corpus_subdir": "scaling_v1/tiny_fw",
            "tokenizer_relpath": "scaling_v1/tok.json",
            "pool_split": "dev",
            "num_groups": 1,
            "lm_windows": 2,
            "lm_seq_len": 16,
            "babi_max_examples": 0,
            "swap_groups": 1,
        }
    )
    res = run_modal_stage3_eval.local(
        [
            {"key": "j5", "ckpt_path": str(p_j5), "run_swaps": True},
            {"key": "j4", "ckpt_path": str(p_j4), "run_swaps": True},
            {"key": "j1", "ckpt_path": str(p_j1), "run_swaps": False},
            {"key": "wb_flat", "ckpt_path": str(p_wb), "run_swaps": False, "ablate_witness": True},
            {"key": "gpt", "ckpt_path": str(p_gpt), "run_swaps": False},
        ],
        cfg_payload=asdict(s3_cfg),
        data_root=str(data_root),
        device="cpu",
    )
    j5_e = cast("dict[str, object]", res["j5"])
    assert j5_e["halt_mode"] == "learned_depth_weighting"
    assert {
        "p2_lex_counterfactual_donor",
        "p2_lex_unrelated_matched_span",
        "p3_lex_int_counterfactual_donor",
        "p3_lex_int_unrelated_matched_span",
        "p2_lex_auto_counterfactual_donor",
    } <= set(
        cast("dict[str, object]", j5_e["swaps"])
    )
    assert "per_ok" in cast("dict[str, object]", cast("dict[str, object]", j5_e["babi"])["qa1"])
    assert {"p1_vs_p2_lex", "hop_contrasts"} <= set(cast("dict[str, object]", j5_e["depth_interactions"]))
    assert {"D_bal_u2", "D_bal_v2_u3", "D_bal_v2_u5", "D_order_v3_u4", "D_order_v3_u6"} <= set(
        cast("dict[str, object]", cast("dict[str, object]", res["wb_flat"])["witness_off_d_suites"])
    )
    j5_p2 = cast("dict[str, object]", cast("dict[str, object]", j5_e["suites"])["C_p2_tmpl"])
    assert "C_p2_k3_6f" in cast("dict[str, object]", j5_e["suites"])
    assert {"oracle", "auto_h3", "auto_h4", "auto_h3_mean_expected_depth"} <= set(j5_p2)
    assert "group_accs" in cast("dict[str, object]", j5_p2["oracle"])

    j4_e = cast("dict[str, object]", res["j4"])
    assert j4_e["halt_mode"] == "fixed_depth"
    assert "p3_lex_int_counterfactual_donor" in cast("dict[str, object]", j4_e["swaps"])
    assert "p2_lex_auto_counterfactual_donor" not in cast("dict[str, object]", j4_e["swaps"])
    assert "p1_vs_p2" in cast("dict[str, object]", j4_e["depth_interactions"])
    assert "auto_h4" in cast("dict[str, object]", cast("dict[str, object]", j4_e["suites"])["C_p2_tmpl"])
    assert "auto_h4_mean_expected_depth" not in cast(
        "dict[str, object]", cast("dict[str, object]", j4_e["suites"])["C_p2_tmpl"]
    )
    assert "auto_h4" not in cast(
        "dict[str, object]",
        cast("dict[str, object]", cast("dict[str, object]", res["j1"])["suites"])["C_p2_tmpl"],
    )
    assert cast("dict[str, object]", res["gpt"])["halt_mode"] == "none"
    assert "oracle" not in cast(
        "dict[str, object]",
        cast("dict[str, object]", cast("dict[str, object]", res["gpt"])["suites"])["A_lex"],
    )


def test_stage3_strict_official_babi_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, _, _, _, p_gpt = _make_tiny_eval_workspace(tmp_path)
    s3_cfg = Stage3EvalConfig(
        corpus_subdir="scaling_v1/tiny_fw",
        tokenizer_relpath="scaling_v1/tok.json",
        num_groups=1,
        lm_windows=2,
        lm_seq_len=16,
        babi_max_examples=0,
        swap_groups=1,
    )
    with pytest.raises(ValueError, match="official 1000-example bAbI"):
        _ = evaluate_stage3_batch([], data_root=data_root, cfg=replace(s3_cfg, strict_official_babi=True), device="cpu")
    babi_dir = data_root / "scaling_v1" / "babi"
    story_block = ("1 Mary moved to the bathroom.\n2 Where is Mary? \tbathroom\t1\n") * 1000
    for fn in (
        "qa1_single-supporting-fact_test.txt",
        "qa2_two-supporting-facts_test.txt",
        "qa3_three-supporting-facts_test.txt",
    ):
        _ = (babi_dir / fn).write_text(story_block, encoding="utf-8")
    assert evaluate_stage3_batch([], data_root=data_root, cfg=replace(s3_cfg, strict_official_babi=True), device="cpu") == {}

    assert (
        cast(
            "dict[str, object]",
            evaluate_stage3_batch(
                [{"key": "gpt", "ckpt_path": str(p_gpt), "run_swaps": False}],
                data_root=data_root,
                cfg=replace(s3_cfg, babi_max_examples=-1),
                device="cpu",
            )["gpt"],
        )["babi"]
        == {}
    )
    assert Stage3EvalConfig.from_payload({"pool_split": "test"}).pool_split == "test"
    called: list[bool] = []

    def _stub_eval(
        _jobs: object, *, data_root: Path, cfg: object = None, device: str = "auto"
    ) -> dict[str, object]:
        _ = (data_root, cfg, device)
        called.append(True)
        return {}

    monkeypatch.setattr("aro.train.modal_eval.evaluate_heavy_batch", _stub_eval)
    monkeypatch.setattr("aro.train.modal_eval.evaluate_stage3_batch", _stub_eval)
    assert run_modal_heavy_eval.local([], cfg_payload=None, data_root=str(data_root), device="cpu") == {}
    assert run_modal_stage3_eval.local([], cfg_payload=None, data_root=str(data_root), device="cpu") == {}
    assert called == [True, True]
    assert evaluate_stage3_batch([], data_root=data_root, cfg=s3_cfg, device="cpu") == {}
