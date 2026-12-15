from __future__ import annotations

import math
from typing import TYPE_CHECKING

import httpx
import pytest
import torch
from tokenizers import Tokenizer

from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.train.eval_lm_reasoning import (
    CounterbalancedScenario,
    MinimalPair,
    ReasoningEvalConfig,
    build_counterbalanced_role_scenarios,
    compare_checkpoints_reasoning,
    evaluate_balanced_reversal,
    evaluate_context_controls,
    evaluate_counterbalanced_suite,
    evaluate_minimal_pairs,
    evaluate_model_reasoning,
    format_observation_report,
    format_reasoning_comparison,
)
from aro.train.train_lm import LMTrainConfig, load_token_tensor, train_language_model

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def tiny_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    tmp_path = tmp_path_factory.mktemp("eval_lm_reasoning")
    vocab_corpus = (
        "Lily Tom Sam Mia Ben Lucy Max Anna Tim Jack Emma Leo "
        + "red blue green yellow pink white black brown "
        + "dog cat bear bird fish frog duck rabbit lion mouse "
        + "ball hat cup box toy book car boat bag drum kite cake "
        + "happy sad big small tall short fast slow old young "
        + "bigger biggest smaller smallest taller tallest shorter shortest "
        + "faster fastest slower slowest older oldest younger youngest "
        + "food sleep tree sun bright sky chased helped gave made read found hid "
        + "The partner of is the best friend of was not felt very gave some animal ran away other kind "
        + "now belongs to ate listened looked played with had wanted thank you got nice "
        + "warm wind blew softly tall old trees park children laughed afternoon gentle "
        + "clouds moved slowly quiet hills walked path enjoyed sunny day under later back.\n"
    ) * 40
    payload = vocab_corpus.encode("utf-8")
    data_dir = tmp_path / "data"
    art = prepare_corpus(
        CorpusConfig(
            data_dir=data_dir,
            vocab_size=256,
            max_train_bytes=len(payload),
            max_val_bytes=len(payload),
        ),
        transport=httpx.MockTransport(lambda _req: httpx.Response(206, content=payload)),
    )
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=256,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=16,
        )
    )
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=256,
            max_seq_len=16,
            d_model=16,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
    )
    aro_ckpt = tmp_path / "aro.pt"
    gpt_ckpt = tmp_path / "gpt.pt"
    for model, kind, ckpt in ((aro, "aro", aro_ckpt), (gpt, "gpt", gpt_ckpt)):
        _ = train_language_model(
            model,
            "aro" if kind == "aro" else "gpt",
            LMTrainConfig(
                train_bin=art.train_bin,
                val_bin=art.val_bin,
                tokenizer_path=art.tokenizer_path,
                checkpoint_path=ckpt,
                seq_len=12,
                batch_size=2,
                steps=1,
                eval_every=1,
                eval_batches=1,
                warmup_steps=1,
                precision="fp64",
                device="cpu",
                num_threads=2,
            ),
        )
    return aro_ckpt, gpt_ckpt, data_dir


def test_track2b_reasoning_eval_end_to_end(
    tmp_path: Path,
    tiny_checkpoints: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aro_ckpt, gpt_ckpt, data_dir = tiny_checkpoints
    eval_cfg = ReasoningEvalConfig(
        seq_lengths=(8, 16),
        extrap_batches=1,
        extrap_batch_size=2,
        identical_context_lengths=(8, 16),
        identical_target_len=4,
        identical_num_windows=4,
        distant_in_range_repeats=1,
        distant_beyond_repeats=1,
        reversal_steps=6,
        reversal_lr=5e-3,
        num_threads=2,
    )
    out_json = tmp_path / "reasoning.json"
    aro_rep, gpt_rep = compare_checkpoints_reasoning(
        aro_ckpt,
        gpt_ckpt,
        data_dir,
        cfg=eval_cfg,
        output_path=out_json,
    )
    assert out_json.exists()
    assert len(aro_rep.identical_target_context) == 2
    assert len(aro_rep.counterbalanced_suites) == 5

    table = format_reasoning_comparison(aro_rep, gpt_rep)
    assert "Length Extrapolation" in table
    assert "Identical-Target Context Sweep" in table
    assert "Counterbalanced 2x2 Reasoning" in table
    assert "Reversal Curse" in table

    aro_obs_txt = format_observation_report(aro_rep, max_per_bucket=2)
    gpt_obs_txt = format_observation_report(gpt_rep, max_per_bucket=2)
    assert "bipolar poles:" in aro_obs_txt
    assert "[cb_roles]" in aro_obs_txt
    assert "[distant_beyond]" in aro_obs_txt
    assert "black-box dot-product baseline" in gpt_obs_txt

    # Exercise output_path=None and default cfg=None branches cleanly
    fast_cfg = ReasoningEvalConfig(
        seq_lengths=(8,),
        extrap_batches=1,
        extrap_batch_size=2,
        identical_context_lengths=(8,),
        identical_target_len=4,
        identical_num_windows=2,
        distant_in_range_repeats=1,
        distant_beyond_repeats=1,
        reversal_steps=2,
        reversal_lr=5e-3,
        num_threads=2,
    )
    monkeypatch.setattr("aro.train.eval_lm_reasoning.ReasoningEvalConfig", lambda: fast_cfg)
    aro_rep2, _ = compare_checkpoints_reasoning(aro_ckpt, gpt_ckpt, data_dir, output_path=None)
    assert len(aro_rep2.minimal_pairs) == 4
    assert len(aro_rep2.counterbalanced_suites) == 5


def test_counterbalanced_recency_shortcut_impossible(
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    scenarios = build_counterbalanced_role_scenarios()
    assert len(scenarios) == 20
    for scen in scenarios:
        assert len(scen.variations) == 4
        # A pure recency heuristic chooses whichever candidate appears later in the prompt.
        hits = sum(
            1
            for pair in scen.variations
            if pair.prompt.rfind(pair.correct.strip()) > pair.prompt.rfind(pair.wrong.strip())
        )
        assert hits == 2

    # Exercise both all_correct=True and all_correct=False branches in evaluate_counterbalanced_suite
    _, _, data_dir = tiny_checkpoints
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    aro_small = AROLanguageModel(
        AROLMConfig(
            vocab_size=256,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=16,
        )
    )
    probe_pair = MinimalPair(prompt="Lily was very happy", correct=" sad", wrong=" dog")
    probe_res = evaluate_minimal_pairs(aro_small, tok, "probe", [probe_pair])
    win_pair = (
        probe_pair
        if probe_res.observations[0].is_correct
        else MinimalPair(prompt=probe_pair.prompt, correct=probe_pair.wrong, wrong=probe_pair.correct)
    )
    lose_pair = MinimalPair(prompt=win_pair.prompt, correct=win_pair.wrong, wrong=win_pair.correct)
    cb_res = evaluate_counterbalanced_suite(
        aro_small,
        tok,
        "branch_check",
        [
            CounterbalancedScenario("all_pass", (win_pair, win_pair)),
            CounterbalancedScenario("all_fail", (lose_pair, lose_pair)),
        ],
    )
    assert math.isclose(cb_res.all_variations_accuracy, 0.5)
    assert math.isclose(cb_res.question_accuracy, 0.5)


def test_minimal_pair_and_degenerate_geometry_observations(
    tiny_checkpoints: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, data_dir = tiny_checkpoints
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    aro_small = AROLanguageModel(
        AROLMConfig(
            vocab_size=256,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=16,
        )
    )
    sym_pairs = [
        MinimalPair(prompt="Lily was very happy", correct=" sad", wrong=" dog"),
        MinimalPair(prompt="Lily was very happy", correct=" dog", wrong=" sad"),
    ]
    res_sym = evaluate_minimal_pairs(aro_small, tok, "sym_check", sym_pairs)
    assert res_sym.accuracy in {0.0, 0.5, 1.0}
    with torch.no_grad():
        _ = aro_small.token_emb.zero_()
    deg_res = evaluate_minimal_pairs(aro_small, tok, "deg_check", sym_pairs[:1])
    assert deg_res.observations[0].geometry is not None
    assert deg_res.observations[0].geometry.triangle_angle_deg <= 1e-12

    eval_cfg = ReasoningEvalConfig(
        seq_lengths=(8,),
        extrap_batches=1,
        extrap_batch_size=2,
        identical_context_lengths=(8,),
        identical_target_len=4,
        identical_num_windows=2,
        distant_in_range_repeats=1,
        distant_beyond_repeats=1,
        reversal_steps=2,
        num_threads=2,
    )
    monkeypatch.setattr("aro.train.eval_lm_reasoning.ReasoningEvalConfig", lambda: eval_cfg)
    rep = evaluate_model_reasoning(aro_small, "aro", load_token_tensor(data_dir / "val.bin"), tok)
    assert torch.isfinite(torch.tensor(rep.length_extrapolation[0].tail_ppl))


def test_context_controls_and_balanced_reversal(
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    _, _, data_dir = tiny_checkpoints
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    val_data = load_token_tensor(data_dir / "val.bin")
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=256,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=True,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
        )
    )
    cfg = ReasoningEvalConfig(
        extrap_batch_size=2,
        identical_context_lengths=(8, 16),
        identical_target_len=8,
        identical_num_windows=4,
        reversal_steps=2,
        num_threads=2,
    )
    ctrl = evaluate_context_controls(model, val_data, cfg)
    assert ctrl.short_ctx == 8
    assert ctrl.long_ctx == 16
    assert ctrl.rolling_short_ppl > 0.0
    assert ctrl.corrupted_oldest_ppl > 0.0

    bal = evaluate_balanced_reversal(model, tok, cfg)
    assert bal.num_facts == 6
    assert 0.0 <= bal.forward_acc <= 1.0
    assert 0.0 <= bal.reverse_acc <= 1.0
    assert 1.0 <= bal.reverse_mean_rank <= 6.0
