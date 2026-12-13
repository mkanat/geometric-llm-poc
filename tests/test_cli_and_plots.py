from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
import torch
from tokenizers import Tokenizer

from aro.cli import (
    check_order_premises,
    format_concept_triangle,
    format_workspace_inspection,
    load_lm_checkpoint,
    main,
)
from aro.data.corpus import CorpusConfig, prepare_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.plots import plot_track1_benchmarks, plot_track2_lm_curves
from aro.train.train_benchmarks import BenchmarkSuiteConfig, run_all_benchmarks
from aro.train.train_lm import LMTrainConfig, train_language_model

if TYPE_CHECKING:
    from pathlib import Path


def _prepare_tiny_checkpoints(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    sample_text = (
        "apple banana zebra forest soup water cold hot dog cat river tree. "
        + "Once upon a time Lily saw an apple and a banana near a zebra.\n"
    ) * 50
    payload = sample_text.encode("utf-8")
    transport = httpx.MockTransport(lambda _req: httpx.Response(206, content=payload))
    art = prepare_corpus(
        CorpusConfig(
            data_dir=tmp_path / "data",
            vocab_size=64,
            max_train_bytes=len(payload),
            max_val_bytes=len(payload) // 2,
        ),
        transport=transport,
    )
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=64,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=2,
            n_heads=2,
            scalar_dim=16,
        )
    )
    gpt = StandardGPTBaseline(
        GPTConfig(vocab_size=64, max_seq_len=16, d_model=16, n_layers=2, n_heads=2, ffn_mult=2)
    )
    aro_ckpt, aro_hist = tmp_path / "aro.pt", tmp_path / "aro.json"
    gpt_ckpt, gpt_hist = tmp_path / "gpt.pt", tmp_path / "gpt.json"
    for kind, model, ckpt, hist in (
        ("aro", aro, aro_ckpt, aro_hist),
        ("gpt", gpt, gpt_ckpt, gpt_hist),
    ):
        _ = train_language_model(
            model,
            "aro" if kind == "aro" else "gpt",
            LMTrainConfig(
                train_bin=art.train_bin,
                val_bin=art.val_bin,
                tokenizer_path=art.tokenizer_path,
                checkpoint_path=ckpt,
                history_path=hist,
                seq_len=10,
                batch_size=4,
                steps=3,
                eval_every=2,
                eval_batches=2,
                warmup_steps=1,
                precision="fp64",
                device="cpu",
                num_threads=2,
            ),
        )
    return art.tokenizer_path, aro_ckpt, aro_hist, gpt_ckpt, gpt_hist


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tok_path, aro_ckpt, _, gpt_ckpt, _ = _prepare_tiny_checkpoints(tmp_path)
    loaded_aro, kind_a = load_lm_checkpoint(aro_ckpt)
    loaded_gpt, kind_g = load_lm_checkpoint(gpt_ckpt)
    assert kind_a == "aro"
    assert kind_g == "gpt"
    assert isinstance(loaded_aro, AROLanguageModel)
    assert isinstance(loaded_gpt, StandardGPTBaseline)

    main(
        [
            "generate",
            "--checkpoint",
            str(aro_ckpt),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "apple banana",
            "--max-tokens",
            "4",
        ]
    )
    assert len(capsys.readouterr().out.strip()) > 0

    main(
        [
            "inspect",
            "--checkpoint",
            str(aro_ckpt),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "apple banana",
            "--top-k",
            "3",
        ]
    )
    assert "Nearest vocabulary points" in capsys.readouterr().out

    main(
        [
            "triangle",
            "--checkpoint",
            str(aro_ckpt),
            "--tokenizer",
            str(tok_path),
            "--a",
            "apple",
            "--b",
            "banana",
            "--c",
            "zebra",
        ]
    )
    assert "Concept Triangle" in capsys.readouterr().out

    with pytest.raises(TypeError, match="require an ARO-LM"):
        main(
            [
                "inspect",
                "--checkpoint",
                str(gpt_ckpt),
                "--tokenizer",
                str(tok_path),
                "--prompt",
                "apple",
            ]
        )

    main(["check-order", "--edges", "Alice<Bob, ,Bob<Carol", "--dim", "6", "--steps", "40"])
    assert "CONSISTENT" in capsys.readouterr().out
    assert "CONTRADICTION DETECTED" in check_order_premises(
        "Alice<Bob,Bob<Zed,Zed<Alice", spatial_dim=6, steps=60
    )

    tok = Tokenizer.from_file(str(tok_path))
    assert "Space:" in format_workspace_inspection(loaded_aro, tok, "apple", top_k=2)
    assert "Ordering:" in format_concept_triangle(loaded_aro, tok, "apple", "banana", "zebra")
    assert torch.isfinite(loaded_aro.token_emb).all()


def test_plots_generation(tmp_path: Path) -> None:
    _, _, aro_hist, _, gpt_hist = _prepare_tiny_checkpoints(tmp_path)
    bench_json = tmp_path / "bench.json"
    _ = run_all_benchmarks(
        BenchmarkSuiteConfig(
            kg_steps=2,
            geo_steps=2,
            sf_steps=2,
            bind_steps=2,
            order_relax_steps=5,
            geo_batch_size=16,
            bind_train_size=32,
            bind_val_size=16,
            num_threads=2,
        ),
        output_path=bench_json,
    )
    p1 = tmp_path / "track1.svg"
    p2 = tmp_path / "track2.svg"
    plot_track1_benchmarks(bench_json, p1)
    plot_track2_lm_curves(aro_hist, gpt_hist, p2)
    assert "<svg" in p1.read_text(encoding="utf-8")
    assert "<svg" in p2.read_text(encoding="utf-8")
