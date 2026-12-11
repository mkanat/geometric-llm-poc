from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import torch
from tokenizers import Tokenizer

from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.train.eval_lm_reasoning import (
    MinimalPair,
    ReasoningEvalConfig,
    compare_checkpoints_reasoning,
    evaluate_minimal_pairs,
    evaluate_model_reasoning,
    format_observation_report,
    format_reasoning_comparison,
)
from aro.train.train_lm import LMTrainConfig, load_token_tensor, train_language_model

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _make_tiny_checkpoints(tmp_path: Path) -> tuple[Path, Path, Path]:
    vocab_corpus = (
        "Lily Tom Sam Mia Ben Lucy Max Anna Tim Jack Emma Leo "
        + "red blue green yellow pink white black brown "
        + "dog cat bear bird fish frog duck rabbit lion mouse "
        + "ball hat cup box toy book car boat bag drum kite cake "
        + "happy sad big small tall short fast slow old young "
        + "bigger biggest smaller smallest taller tallest shorter shortest "
        + "faster fastest slower slowest older oldest younger youngest "
        + "food sleep tree sun bright sky chased helped gave made read found "
        + "is the best friend of was not felt very gave some animal ran away "
        + "now belongs to ate listened looked played with had wanted thank you.\n"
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
                use_bf16=False,
                num_threads=2,
            ),
        )
    return aro_ckpt, gpt_ckpt, data_dir


def test_track2b_reasoning_eval_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aro_ckpt, gpt_ckpt, data_dir = _make_tiny_checkpoints(tmp_path)
    eval_cfg = ReasoningEvalConfig(
        seq_lengths=(8, 16),
        extrap_batches=1,
        extrap_batch_size=2,
        reversal_steps=20,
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
    table = format_reasoning_comparison(aro_rep, gpt_rep)
    assert "Length Extrapolation" in table
    assert "Reversal Curse" in table

    aro_obs_txt = format_observation_report(aro_rep, max_per_bucket=2)
    gpt_obs_txt = format_observation_report(gpt_rep, max_per_bucket=2)
    assert "bipolar poles:" in aro_obs_txt
    assert "black-box dot-product baseline" in gpt_obs_txt

    # Exercise output_path=None and default cfg=None branches cleanly
    monkeypatch.setattr("aro.train.eval_lm_reasoning.ReasoningEvalConfig", lambda: eval_cfg)
    aro_rep2, _ = compare_checkpoints_reasoning(aro_ckpt, gpt_ckpt, data_dir, output_path=None)
    assert len(aro_rep2.minimal_pairs) == 4


def test_minimal_pair_and_degenerate_geometry_observations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, data_dir = _make_tiny_checkpoints(tmp_path)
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
        reversal_steps=2,
        num_threads=2,
    )
    monkeypatch.setattr("aro.train.eval_lm_reasoning.ReasoningEvalConfig", lambda: eval_cfg)
    rep = evaluate_model_reasoning(aro_small, "aro", load_token_tensor(data_dir / "val.bin"), tok)
    assert torch.isfinite(torch.tensor(rep.length_extrapolation[0].tail_ppl))
