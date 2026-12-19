from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import torch
from tokenizers import Tokenizer

from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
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
    evaluate_identical_target_context,
    evaluate_minimal_pairs,
    format_observation_report,
    format_reasoning_comparison,
)
from aro.train.train_lm import LMTrainConfig, load_token_tensor, train_language_model

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def tiny_checkpoints(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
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
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(206, content=payload)
        ),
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


def _tiny_aro(**overrides: object) -> AROLanguageModel:
    _ = torch.default_generator.manual_seed(3)
    base: dict[str, object] = {
        "vocab_size": 256,
        "max_seq_len": 16,
        "num_channels": 6,
        "spatial_dim": 4,
        "n_layers": 1,
        "n_heads": 2,
        "scalar_dim": 16,
    }
    base.update(overrides)
    return AROLanguageModel(AROLMConfig.from_dict(base))


def _fast_cfg(**overrides: object) -> ReasoningEvalConfig:
    base = ReasoningEvalConfig(
        seq_lengths=(8, 16),
        extrap_batches=1,
        extrap_batch_size=2,
        identical_context_lengths=(8, 16),
        identical_target_len=4,
        identical_num_windows=4,
        distant_in_range_repeats=1,
        distant_beyond_repeats=1,
        reversal_steps=2,
        reversal_lr=5e-3,
        num_threads=2,
    )
    return replace(base, **overrides)


def test_track2b_reasoning_eval_end_to_end(
    tmp_path: Path,
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    aro_ckpt, gpt_ckpt, data_dir = tiny_checkpoints
    out_json = tmp_path / "reasoning.json"
    aro_rep, gpt_rep = compare_checkpoints_reasoning(
        aro_ckpt, gpt_ckpt, data_dir, cfg=_fast_cfg(), output_path=out_json
    )
    saved = cast(
        "dict[str, dict[str, object]]", json.loads(out_json.read_text(encoding="utf-8"))
    )
    assert saved == json.loads(
        json.dumps({"aro": asdict(aro_rep), "gpt": asdict(gpt_rep)})
    )
    for rep in (aro_rep, gpt_rep):
        assert [p.seq_len for p in rep.length_extrapolation] == [8, 16]
        assert [p.context_len for p in rep.identical_target_context] == [8, 16]
        # The shortest context is the reference the others are compared against.
        assert rep.identical_target_context[
            0
        ].improved_over_shortest_frac == pytest.approx(0.0, abs=0.0)
        assert all(math.isfinite(p.tail_ppl) for p in rep.length_extrapolation)

    # The observation report covers every counterbalanced category and both answers of each item.
    aro_obs_txt = format_observation_report(aro_rep, max_per_bucket=2)
    for suite in aro_rep.counterbalanced_suites:
        assert f"[{suite.category}]" in aro_obs_txt
    assert format_reasoning_comparison(aro_rep, gpt_rep)
    assert format_observation_report(gpt_rep, max_per_bucket=2)

    # The output file is optional.
    minimal = _fast_cfg(
        seq_lengths=(8,),
        identical_context_lengths=(8,),
        identical_num_windows=2,
        reversal_steps=1,
    )
    aro_min, _ = compare_checkpoints_reasoning(
        aro_ckpt, gpt_ckpt, data_dir, cfg=minimal
    )
    assert [p.seq_len for p in aro_min.length_extrapolation] == [8]


def test_counterbalanced_recency_shortcut_impossible() -> None:
    scenarios = build_counterbalanced_role_scenarios()
    assert scenarios
    for scen in scenarios:
        assert len(scen.variations) == 4
        # A pure recency heuristic chooses whichever candidate appears later in the prompt.
        hits = sum(
            1
            for pair in scen.variations
            if pair.prompt.rfind(pair.correct.strip())
            > pair.prompt.rfind(pair.wrong.strip())
        )
        assert hits == 2


def test_counterbalanced_suite_counts_all_variation_consistency(
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    _, _, data_dir = tiny_checkpoints
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    aro_small = _tiny_aro()
    probe_pair = MinimalPair(prompt="Lily was very happy", correct=" sad", wrong=" dog")
    probe_res = evaluate_minimal_pairs(aro_small, tok, "probe", [probe_pair])
    win_pair = (
        probe_pair
        if probe_res.observations[0].is_correct
        else MinimalPair(
            prompt=probe_pair.prompt, correct=probe_pair.wrong, wrong=probe_pair.correct
        )
    )
    lose_pair = MinimalPair(
        prompt=win_pair.prompt, correct=win_pair.wrong, wrong=win_pair.correct
    )
    cb_res = evaluate_counterbalanced_suite(
        aro_small,
        tok,
        "branch_check",
        [
            CounterbalancedScenario("all_pass", (win_pair, win_pair)),
            CounterbalancedScenario("mixed", (win_pair, lose_pair)),
        ],
    )
    assert [s.all_correct for s in cb_res.scenarios] == [True, False]
    assert math.isclose(cb_res.all_variations_accuracy, 0.5)
    assert math.isclose(cb_res.question_accuracy, 0.75)
    assert math.isclose(
        cb_res.mean_margin, abs(probe_res.mean_margin) / 2.0, abs_tol=1e-9
    )


def test_minimal_pair_scores_exact_completion_log_probs(
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    _, _, data_dir = tiny_checkpoints
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    aro_small = _tiny_aro()
    prompt = "Lily was very happy"
    sym_pairs = [
        MinimalPair(prompt=prompt, correct=" sad", wrong=" dog"),
        MinimalPair(prompt=prompt, correct=" dog", wrong=" sad"),
    ]
    res = evaluate_minimal_pairs(aro_small, tok, "sym_check", sym_pairs)
    first, second = res.observations
    # Swapping the answers negates the margin, so exactly one of the twins is correct.
    assert first.margin == pytest.approx(-second.margin, abs=1e-9)
    assert abs(first.margin) > 0.0
    assert res.accuracy == pytest.approx(0.5)
    assert res.mean_margin == pytest.approx(0.0, abs=1e-9)

    p_ids = tok.encode(prompt).ids
    c_ids = tok.encode(" sad").ids
    with torch.no_grad():
        lp = to_lm_log_probs(
            aro_small.forward(torch.tensor([p_ids + c_ids])),
            already_log_probs=aro_small.outputs_log_probs,
        )[0]
    expected = sum(float(lp[(len(p_ids) - 1 + i, t)]) for i, t in enumerate(c_ids))
    assert first.log_prob_correct == pytest.approx(expected, abs=1e-6)

    with torch.no_grad():
        _ = aro_small.token_emb.zero_()
    deg_res = evaluate_minimal_pairs(aro_small, tok, "deg_check", sym_pairs[:1])
    assert deg_res.observations[0].geometry is not None
    assert deg_res.observations[0].geometry.triangle_angle_deg <= 1e-12


def test_corrupted_oldest_control_scores_identical_targets(
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    _, _, data_dir = tiny_checkpoints
    val_data = load_token_tensor(data_dir / "val.bin")
    model = _tiny_aro(
        scalar_dim=0,
        use_bipolar_roles=True,
        attn_kernel="algebraic",
        readout_mode="alg_gap",
    )
    cfg = _fast_cfg(
        identical_target_len=8,
        identical_context_lengths=(8, 16),
        identical_num_windows=4,
    )
    # With a constant stream, rotating the oldest half between windows changes nothing, so the
    # corrupted control must reproduce the identical-target score at the long context exactly.
    const_data = torch.full_like(val_data[:200], int(val_data[5]))
    ctrl = evaluate_context_controls(model, const_data, cfg)
    ref = evaluate_identical_target_context(model, const_data, cfg)
    assert ctrl.corrupted_oldest_ppl == pytest.approx(ref[-1].ppl, rel=1e-5)
    assert ctrl.corrupted_oldest_acc == pytest.approx(ref[-1].next_token_acc)

    real = evaluate_context_controls(model, val_data, cfg)
    assert math.isfinite(real.rolling_short_ppl)
    assert 0.0 <= real.rolling_short_acc <= 1.0


def test_balanced_reversal_finetunes_a_clone_without_mutating_the_model(
    tiny_checkpoints: tuple[Path, Path, Path],
) -> None:
    _, _, data_dir = tiny_checkpoints
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    model = _tiny_aro(scalar_dim=0, use_bipolar_roles=True)
    before = [p.detach().clone() for p in model.parameters()]
    bal = evaluate_balanced_reversal(model, tok, _fast_cfg())
    for p, p0 in zip(model.parameters(), before, strict=True):
        assert torch.equal(p, p0)
    # Reverse queries rank the true partner among the six test entities.
    assert 1.0 <= bal.reverse_mean_rank <= float(bal.num_facts)
