"""Tests for durable strict-IEEE heavy scaling & Stage 3 evaluator (`src/aro/train/modal_eval.py`)."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer

from aro.data.scaling_corpus import (
    PackedCorpusConfig,
    pack_document_corpus,
    sha256_file,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import seed_all
from aro.train.modal_eval import (
    HeavyEvalConfig,
    HeavyEvalJob,
    Stage3EvalConfig,
    Stage3EvalJob,
    evaluate_full_observables,
    evaluate_heavy_batch,
    evaluate_rolling_long_context,
    evaluate_stage3_batch,
    run_modal_heavy_eval,
    run_modal_stage3_eval,
    summarize_distribution,
)
from tests.tiny_corpus import write_tiny_sota_v4_corpus

if TYPE_CHECKING:
    from aro.data.scaling_corpus import EvalSplitName

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer_v2_lossless_4096.json"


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
    _ = (
        data_root / "scaling_v1" / "babi" / "qa1_single-supporting-fact_test.txt"
    ).write_text(
        "1 Mary moved to the bathroom.\n"
        + "2 John went to the hallway.\n"
        + "3 Where is Mary? \tbathroom\t1\n"
        + "1 Daniel went back to the kitchen.\n"
        + "2 Sandra journeyed to the garden.\n"
        + "3 Where is Daniel? \tkitchen\t1\n",
        encoding="utf-8",
    )

    # Save 4 tiny checkpoints: pure ARO-WB, softmax ARO-v04 (no witness), J5 recursive ARO, and GPT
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
        GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=64,
            d_model=8,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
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
        torch.save(
            {
                "model_kind": kind,
                "model_cfg": asdict(mod.cfg),
                "state_dict": mod.state_dict(),
            },
            p,
        )
        paths.append(p)
    return data_root, paths[0], paths[1], paths[2], paths[3]


@pytest.fixture(scope="module")
def eval_workspace(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path, Path, Path]:
    """Shared read-only workspace: `(data_root, wb_ckpt, v04_ckpt, j5_ckpt, gpt_ckpt)`."""
    return _make_tiny_eval_workspace(tmp_path_factory.mktemp("eval_ws"))


def _private_data_root(
    workspace: tuple[Path, Path, Path, Path, Path], tmp_path: Path
) -> Path:
    """Copy the shared data root so a test can mutate it without affecting other tests."""
    return Path(shutil.copytree(workspace[0], tmp_path / "data"))


def _as_dict(obj: object) -> dict[str, object]:
    assert isinstance(obj, dict)
    return cast("dict[str, object]", obj)


def test_summarize_distribution() -> None:
    dist = summarize_distribution([5.0, 1.0, 4.0, 2.0, 3.0])
    assert dist["mean"] == pytest.approx(3.0)
    assert dist["median"] == pytest.approx(3.0)
    assert dist["max"] == pytest.approx(5.0)
    assert dist["worst_decile_mean"] == pytest.approx(5.0)
    assert dist["median"] <= dist["p90"] <= dist["p95"] <= dist["max"]
    with pytest.raises(ValueError, match="non-empty"):
        _ = summarize_distribution([])


def test_long_context_and_observables_input_guards() -> None:
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=32, max_seq_len=32, d_model=8, n_layers=1, n_heads=2, ffn_mult=2
        )
    )
    # A single document has no distinct donor for the corrupted-context score.
    for docs in ([], [list(range(1, 30))]):
        with pytest.raises(ValueError, match="distinct donor"):
            _ = evaluate_rolling_long_context(
                gpt, docs, torch.device("cpu"), base_and_win=(8, 4)
            )
    with pytest.raises(ValueError, match="cannot fit"):
        _ = evaluate_rolling_long_context(
            gpt,
            [list(range(1, 12)), list(range(2, 13))],
            torch.device("cpu"),
            base_and_win=(8, 4),
        )
    # Geometric observables are only defined for ARO models.
    assert (
        evaluate_full_observables(
            gpt, torch.zeros(128, dtype=torch.long), torch.device("cpu"), seq_len=8
        )
        is None
    )


def _doc_tail_nll(model: StandardGPTBaseline, seq: list[int], window: int) -> float:
    with torch.no_grad():
        lps = torch.log_softmax(
            model.forward(torch.tensor([seq[:-1]])).double(), dim=-1
        )[0, -window:]
    tgt = torch.tensor(seq[-window:]).unsqueeze(-1)
    return float(-lps.gather(-1, tgt).mean())


def test_rolling_long_context_corrupts_from_a_distinct_donor_and_restores_mode() -> (
    None
):
    seed_all(5)
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=32, max_seq_len=32, d_model=8, n_layers=1, n_heads=2, ffn_mult=2
        )
    ).double()
    _ = gpt.train()
    gen = torch.Generator().manual_seed(0)
    docs = [
        [int(t) for t in torch.randint(1, 32, (17,), generator=gen)] for _ in range(2)
    ]
    out = evaluate_rolling_long_context(
        gpt, docs, torch.device("cpu"), base_and_win=(4, 4)
    )
    assert gpt.training
    _ = gpt.eval()
    # Full context is 16 tokens; its oldest 8 come from the other document's same positions.
    corrupt = [
        _doc_tail_nll(gpt, [*docs[1 - i][:8], *docs[i][8:]], 4) for i in range(2)
    ]
    full = [_doc_tail_nll(gpt, d, 4) for d in docs]
    half = [_doc_tail_nll(gpt, d[-9:], 4) for d in docs]
    assert out["context_len"] == 16
    assert cast("list[float]", out["per_doc_corrupt"]) == pytest.approx(
        corrupt, rel=1e-9
    )
    assert cast("list[float]", out["per_doc_full"]) == pytest.approx(full, rel=1e-9)
    assert out["intact_half_nll"] == pytest.approx(sum(half) / 2, rel=1e-9)
    assert out["g_distant"] == pytest.approx((sum(corrupt) - sum(full)) / 2, rel=1e-9)
    lo, hi = cast("list[float]", out["g_distant_ci95"])
    assert lo <= hi


def test_payload_parsers_are_strict() -> None:
    with pytest.raises(ValueError, match="Unknown HeavyEvalConfig keys"):
        _ = HeavyEvalConfig.from_payload({"num_lm_target": 10})
    with pytest.raises(ValueError, match="split_name"):
        _ = HeavyEvalConfig.from_payload({"split_name": "fnial"})
    assert HeavyEvalConfig.from_payload({"split_name": "final"}).split_name == "final"
    with pytest.raises(ValueError, match="Unknown Stage3EvalConfig keys"):
        _ = Stage3EvalConfig.from_payload({"num_group": 4})
    with pytest.raises(ValueError, match="pool_split"):
        _ = Stage3EvalConfig.from_payload({"pool_split": "tset"})
    assert (
        Stage3EvalConfig.from_payload(
            {"strict_official_babi": "false"}
        ).strict_official_babi
        is False
    )
    assert (
        Stage3EvalConfig.from_payload(
            {"strict_official_babi": True}
        ).strict_official_babi
        is True
    )
    with pytest.raises(TypeError, match="strict_official_babi"):
        _ = Stage3EvalConfig.from_payload({"strict_official_babi": 1})

    job = HeavyEvalJob.from_payload(
        {"key": "a", "ckpt_path": "x.pt", "run_lc128": "false", "run_geom": "TRUE"}
    )
    assert (job.run_131k, job.run_lc128, job.run_geom) == (True, False, True)
    with pytest.raises(ValueError, match="Unknown heavy eval job keys"):
        _ = HeavyEvalJob.from_payload(
            {"key": "a", "ckpt_path": "x.pt", "run_lc12": True}
        )
    with pytest.raises(TypeError, match="run_swaps"):
        _ = Stage3EvalJob.from_payload(
            {"key": "a", "ckpt_path": "x.pt", "run_swaps": "yes"}
        )
    with pytest.raises(ValueError, match="Unknown Stage 3 eval job keys"):
        _ = Stage3EvalJob.from_payload(
            {"key": "a", "ckpt_path": "x.pt", "run_swap": True}
        )


def _assert_dev_panel_consistent(entry: dict[str, object], n_targets: int) -> None:
    assert entry["scored_targets"] == n_targets
    dev_nll = float(str(entry["dev_nll"]))
    assert math.isfinite(dev_nll)
    assert dev_nll > 0.0
    assert 0.0 <= float(str(entry["dev_top1_acc"])) <= 1.0
    docs = cast("list[list[float]]", entry["docs"])
    assert sum(cnt for cnt, _ in docs) == n_targets
    assert sum(s for _, s in docs) / n_targets == pytest.approx(dev_nll, rel=1e-9)


def test_heavy_eval_runs_requested_panels(
    eval_workspace: tuple[Path, Path, Path, Path, Path],
) -> None:
    data_root, p_wb, p_v04, _, p_gpt = eval_workspace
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
            "run_lc128": True,
            "ablate_witness": True,
            "run_pg19": True,
            "run_geom": True,
            "run_obs": True,
        },
        {
            "key": "v04",
            "ckpt_path": str(p_v04),
            "run_131k": False,
            "ablate_witness": True,
            "run_geom": True,
        },
        {
            "key": "gpt",
            "ckpt_path": str(p_gpt),
            "run_lc128": True,
            "run_local_gpt_ctrl": True,
            "run_geom": True,
            "run_obs": True,
        },
    ]
    res = run_modal_heavy_eval.local(
        jobs, cfg_payload=asdict(cfg), data_root=str(data_root), device="cpu"
    )
    assert set(res) == {"wb", "v04", "gpt"}

    wb_e = _as_dict(res["wb"])
    _assert_dev_panel_consistent(wb_e, 256)
    assert wb_e["num_params"] == cast("int", wb_e["num_emb_params"]) + cast(
        "int", wb_e["num_body_params"]
    )
    assert {"lc128", "lc128_witness_off", "pg19", "geom", "obs"} <= set(wb_e)
    assert _as_dict(wb_e["geom"])["witness_blend_alpha"] is not None
    assert {"vocab_nearest_neighbors", "greedy_samples", "zero_shot_babi"} <= set(
        _as_dict(wb_e["obs"])
    )

    v04_e = _as_dict(res["v04"])
    assert "scored_targets" not in v04_e
    assert "lc128_witness_off" not in v04_e  # no witness layer to ablate
    assert _as_dict(v04_e["geom"])["witness_blend_alpha"] is None

    gpt_e = _as_dict(res["gpt"])
    _assert_dev_panel_consistent(gpt_e, 256)
    assert "lc128" in gpt_e
    assert "obs" in gpt_e
    assert "geom" not in gpt_e


def test_heavy_eval_scores_partial_tail_and_skips_unavailable_inputs(
    eval_workspace: tuple[Path, Path, Path, Path, Path], tmp_path: Path
) -> None:
    _, p_wb, _, _, _ = eval_workspace
    data_root = _private_data_root(eval_workspace, tmp_path)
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
        [
            {
                "key": "wb",
                "ckpt_path": str(p_wb),
                "run_lc128": True,
                "run_pg19": True,
                "run_obs": True,
            }
        ],
        data_root=data_root,
        cfg=cfg_notok,
        device="cpu",
    )
    wb_fin = _as_dict(res_fin["wb"])
    # 4 full windows of 16 plus a partial 6-token tail.
    _assert_dev_panel_consistent(wb_fin, 70)
    assert not {"lc128", "pg19", "obs"} & set(wb_fin)

    (data_root / "scaling_v1" / "pg19_eval" / "long_docs.json").unlink()
    res_no_pg = evaluate_heavy_batch(
        [{"key": "wb", "ckpt_path": str(p_wb), "run_131k": False, "run_pg19": True}],
        data_root=data_root,
        cfg=HeavyEvalConfig(
            corpus_subdir="scaling_v1/tiny_fw",
            tokenizer_relpath="scaling_v1/tok.json",
            seq_len=16,
            obs_babi_count=0,
        ),
        device="cpu",
    )
    assert "pg19" not in _as_dict(res_no_pg["wb"])

    # One qualifying long document has no corruption donor, so the panel is skipped, not faked.
    res_one = evaluate_heavy_batch(
        [{"key": "wb", "ckpt_path": str(p_wb), "run_131k": False, "run_lc128": True}],
        data_root=data_root,
        cfg=HeavyEvalConfig(
            corpus_subdir="scaling_v1/tiny_fw",
            tokenizer_relpath="scaling_v1/tok.json",
            seq_len=16,
            long_doc_len=37,
            long_doc_max=1,
            long_target_window=4,
            obs_babi_count=0,
        ),
        device="cpu",
    )
    assert "distinct corruption donor" in str(
        _as_dict(_as_dict(res_one["wb"])["lc128"])["skipped"]
    )


def test_heavy_eval_splits_documents_at_eod(
    eval_workspace: tuple[Path, Path, Path, Path, Path], tmp_path: Path
) -> None:
    _, p_wb, _, _, _ = eval_workspace
    data_root = _private_data_root(eval_workspace, tmp_path)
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
    man = cast(
        "dict[str, object]",
        json.loads((short_dir / "manifest.json").read_text(encoding="utf-8")),
    )
    eod = int(str(man["eod_token_id"]))
    arr = torch.from_file(
        str(short_dev),
        shared=False,
        size=short_dev.stat().st_size // 2,
        dtype=torch.uint16,
    ).clone()
    # Scored targets are dev[1..32]: end a document at the 16th target and at the last one.
    filler = int(arr[arr != eod][0].item())
    arr[1:33] = filler
    arr[16] = eod
    arr[32] = eod
    _ = short_dev.write_bytes(arr.numpy().tobytes())
    _as_dict(man["dev"])["sha256"] = sha256_file(short_dev)
    _ = (short_dir / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    saved_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        out = evaluate_heavy_batch(
            [{"key": "wb", "ckpt_path": str(p_wb)}],
            data_root=data_root,
            cfg=HeavyEvalConfig(
                corpus_subdir="scaling_v1/short_fw",
                tokenizer_relpath="scaling_v1/tok.json",
                num_lm_targets=32,
                seq_len=16,
            ),
            device="cpu",
        )
        # Strict precision is scoped to the evaluation; the caller's setting survives it.
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(saved_precision)
    entry = _as_dict(out["wb"])
    _assert_dev_panel_consistent(entry, 32)
    assert [cnt for cnt, _ in cast("list[list[float]]", entry["docs"])] == [16.0, 16.0]


def test_heavy_eval_reads_sharded_v4_corpus_splits_and_long_docs(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    corpus_dir = data_root / "scaling_v4" / "tiny_v4"
    vocab_size = write_tiny_sota_v4_corpus(corpus_dir)
    seed_all(3)
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=32,
            d_model=8,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
    )
    ckpt = tmp_path / "gpt.pt"
    torch.save(
        {
            "model_kind": "gpt",
            "model_cfg": asdict(gpt.cfg),
            "state_dict": gpt.state_dict(),
        },
        ckpt,
    )

    def _run(split_name: EvalSplitName) -> dict[str, object]:
        out = evaluate_heavy_batch(
            [{"key": "gpt", "ckpt_path": str(ckpt), "run_lc128": True}],
            data_root=data_root,
            cfg=HeavyEvalConfig(
                corpus_subdir="scaling_v4/tiny_v4",
                tokenizer_relpath="scaling_v4/tiny_v4/tokenizer.json",
                split_name=split_name,
                num_lm_targets=64,
                seq_len=16,
                long_doc_len=9,
                long_doc_max=4,
                long_target_window=4,
                obs_babi_count=0,
            ),
            device="cpu",
        )
        return _as_dict(out["gpt"])

    dev_e, final_e = _run("dev"), _run("final")
    _assert_dev_panel_consistent(dev_e, 64)
    _assert_dev_panel_consistent(final_e, 64)
    # The two splits hold different held-out documents.
    assert dev_e["dev_nll"] != final_e["dev_nll"]
    # The single long document in eval/long_docs.json was read; it has no corruption donor.
    assert "distinct corruption donor" in str(_as_dict(dev_e["lc128"])["skipped"])


@pytest.fixture(scope="module")
def stage3_results(
    eval_workspace: tuple[Path, Path, Path, Path, Path],
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, object]]:
    """Run one Stage 3 batch over adaptive (J5), fixed-depth (J4, J1), flat ARO and GPT models."""
    data_root, p_wb, _, p_j5, p_gpt = eval_workspace
    j5_loaded = load_checkpoint(p_j5).model
    assert isinstance(j5_loaded, AROLanguageModel)
    ckpt_dir = tmp_path_factory.mktemp("stage3_ckpts")
    fixed_depth: dict[str, Path] = {}
    for key, n_h in (("j4", 3), ("j1", 1)):
        mod = AROLanguageModel(
            replace(j5_loaded.cfg, recursive_adaptive_halt=False, recursive_hops=n_h)
        )
        fixed_depth[key] = ckpt_dir / f"{key}.pt"
        torch.save(
            {
                "model_kind": "aro",
                "model_cfg": asdict(mod.cfg),
                "state_dict": mod.state_dict(),
            },
            fixed_depth[key],
        )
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
            "num_resamples": 8,
        }
    )
    res = run_modal_stage3_eval.local(
        [
            {"key": "j5", "ckpt_path": str(p_j5), "run_swaps": True},
            {"key": "j4", "ckpt_path": str(fixed_depth["j4"]), "run_swaps": True},
            {"key": "j1", "ckpt_path": str(fixed_depth["j1"]), "run_swaps": False},
            {"key": "wb_flat", "ckpt_path": str(p_wb), "ablate_witness": True},
            {"key": "gpt", "ckpt_path": str(p_gpt)},
        ],
        cfg_payload=asdict(s3_cfg),
        data_root=str(data_root),
        device="cpu",
    )
    return {key: _as_dict(val) for key, val in res.items()}


def test_stage3_eval_scores_every_job(
    stage3_results: dict[str, dict[str, object]],
) -> None:
    assert set(stage3_results) == {"j5", "j4", "j1", "wb_flat", "gpt"}
    for entry in stage3_results.values():
        assert math.isfinite(float(str(entry["dev_lm_nll"])))
        # babi_max_examples=0 evaluates every example in the file (two qa1 questions).
        per_ok = cast("list[int]", _as_dict(_as_dict(entry["babi"])["qa1"])["per_ok"])
        assert len(per_ok) == 2


def test_stage3_adaptive_halt_reports_expected_depth_and_auto_swaps(
    stage3_results: dict[str, dict[str, object]],
) -> None:
    j5_e = stage3_results["j5"]
    assert j5_e["halt_mode"] == "learned_depth_weighting"
    assert "p2_lex_auto_counterfactual_donor" in _as_dict(j5_e["swaps"])
    j5_p2 = _as_dict(_as_dict(j5_e["suites"])["C_p2_tmpl"])
    assert {"oracle", "auto_h3", "auto_h4", "auto_h3_mean_expected_depth"} <= set(j5_p2)
    assert _as_dict(j5_e["depth_interactions"])["mode"] == "auto_h3"


def test_stage3_fixed_depth_uses_oracle_mode(
    stage3_results: dict[str, dict[str, object]],
) -> None:
    j4_e = stage3_results["j4"]
    assert j4_e["halt_mode"] == "fixed_depth"
    swaps = _as_dict(j4_e["swaps"])
    assert "p3_lex_int_counterfactual_donor" in swaps
    assert "p2_lex_auto_counterfactual_donor" not in swaps
    assert _as_dict(j4_e["depth_interactions"])["mode"] == "oracle"
    j4_p2 = _as_dict(_as_dict(j4_e["suites"])["C_p2_tmpl"])
    assert "auto_h4" in j4_p2
    assert "auto_h4_mean_expected_depth" not in j4_p2

    # Shallow recursion (H=1) never gets the extended H=4 budget; swaps were not requested.
    j1_e = stage3_results["j1"]
    assert "auto_h4" not in _as_dict(_as_dict(j1_e["suites"])["C_p2_tmpl"])
    assert j1_e["swaps"] == {}


def test_stage3_non_recursive_models_score_autonomously(
    stage3_results: dict[str, dict[str, object]],
) -> None:
    wb_e = stage3_results["wb_flat"]
    assert wb_e["halt_mode"] == "none"
    assert {"D_bal_u2", "D_bal_v2_u3", "D_order_v3_u6"} <= set(
        _as_dict(wb_e["witness_off_d_suites"])
    )
    gpt_e = stage3_results["gpt"]
    assert gpt_e["halt_mode"] == "none"
    assert gpt_e["depth_interactions"] == {}
    assert gpt_e["witness_off_d_suites"] == {}
    assert set(_as_dict(_as_dict(gpt_e["suites"])["A_lex"])) == {
        "autonomous",
        "autonomous_eff_gate",
    }


def test_stage3_strict_babi_requires_official_task_files(
    eval_workspace: tuple[Path, Path, Path, Path, Path], tmp_path: Path
) -> None:
    _, _, _, _, p_gpt = eval_workspace
    data_root = _private_data_root(eval_workspace, tmp_path)
    s3_cfg = Stage3EvalConfig(
        corpus_subdir="scaling_v1/tiny_fw",
        tokenizer_relpath="scaling_v1/tok.json",
        num_groups=1,
        lm_windows=2,
        lm_seq_len=16,
        babi_max_examples=0,
        swap_groups=1,
        num_resamples=8,
    )
    strict = replace(s3_cfg, strict_official_babi=True)
    with pytest.raises(ValueError, match="official 1000-example bAbI"):
        _ = evaluate_stage3_batch([], data_root=data_root, cfg=strict, device="cpu")
    story_block = (
        "1 Mary moved to the bathroom.\n2 Where is Mary? \tbathroom\t1\n" * 1000
    )
    for fn in (
        "qa1_single-supporting-fact_test.txt",
        "qa2_two-supporting-facts_test.txt",
        "qa3_three-supporting-facts_test.txt",
    ):
        _ = (data_root / "scaling_v1" / "babi" / fn).write_text(
            story_block, encoding="utf-8"
        )
    assert (
        evaluate_stage3_batch([], data_root=data_root, cfg=strict, device="cpu") == {}
    )

    # A negative example budget disables bAbI entirely.
    no_babi = evaluate_stage3_batch(
        [{"key": "gpt", "ckpt_path": str(p_gpt)}],
        data_root=data_root,
        cfg=replace(s3_cfg, babi_max_examples=-1),
        device="cpu",
    )
    assert _as_dict(no_babi["gpt"])["babi"] == {}


def test_stage3_records_swap_controls_that_score_no_groups(
    eval_workspace: tuple[Path, Path, Path, Path, Path],
) -> None:
    """An empty swap control is reported as skipped instead of aborting the whole job."""
    data_root, _, _, p_j5, _ = eval_workspace
    s3_cfg = Stage3EvalConfig(
        corpus_subdir="scaling_v1/tiny_fw",
        tokenizer_relpath="scaling_v1/tok.json",
        num_groups=1,
        lm_windows=2,
        lm_seq_len=16,
        babi_max_examples=0,
        swap_groups=0,
        num_resamples=8,
    )
    res = evaluate_stage3_batch(
        [{"key": "j5", "ckpt_path": str(p_j5), "run_swaps": True}],
        data_root=data_root,
        cfg=s3_cfg,
        device="cpu",
    )
    entry = _as_dict(res["j5"])
    assert math.isfinite(float(str(entry["dev_lm_nll"])))
    swaps = _as_dict(entry["swaps"])
    assert "p2_lex_counterfactual_donor" in swaps
    for val in swaps.values():
        assert "skipped all 0 groups" in str(_as_dict(val)["skipped"])
