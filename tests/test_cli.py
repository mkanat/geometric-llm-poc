"""Tests for the `aro-cli` subcommands."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.cli import check_order_premises, main
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import seed_all

if TYPE_CHECKING:
    from pathlib import Path


def _findall(pattern: str, text: str, flags: int = 0) -> list[str]:
    return cast("list[str]", re.findall(pattern, text, flags=flags))


def _train_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = "apple banana zebra forest soup water cold hot dog cat river tree. Lily saw an apple.\n"
    tok.train_from_iterator(
        [text] * 20, trainer=trainers.BpeTrainer(vocab_size=80, min_frequency=2)
    )
    tok.save(str(path))
    return tok


def _save_checkpoint(
    path: Path, kind: str, model: AROLanguageModel | StandardGPTBaseline
) -> None:
    torch.save(
        {
            "model_kind": kind,
            "model_cfg": asdict(model.cfg),
            "state_dict": model.state_dict(),
        },
        path,
    )


@pytest.fixture(scope="module")
def cli_assets(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """Return `(tokenizer_path, aro_ckpt, gpt_ckpt)` for tiny untrained fp64 models."""
    root = tmp_path_factory.mktemp("cli")
    tok_path = root / "tok.json"
    vocab = _train_tokenizer(tok_path).get_vocab_size()
    seed_all(3)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=vocab,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
        )
    ).double()
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=vocab,
            max_seq_len=16,
            d_model=16,
            n_layers=1,
            n_heads=2,
            ffn_mult=2,
        )
    ).double()
    _save_checkpoint(root / "aro.pt", "aro", aro)
    _save_checkpoint(root / "gpt.pt", "gpt", gpt)
    return tok_path, root / "aro.pt", root / "gpt.pt"


def test_cli_generate_extends_prompt_deterministically(
    cli_assets: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    tok_path, aro_ckpt, gpt_ckpt = cli_assets
    for ckpt in (aro_ckpt, gpt_ckpt):
        args = [
            "generate",
            "--checkpoint",
            str(ckpt),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            "apple banana",
            "--max-tokens",
            "4",
        ]
        main(args)
        first = capsys.readouterr().out
        main(args)
        assert capsys.readouterr().out == first
        assert first.startswith("apple banana")
        assert len(first.rstrip("\n")) > len("apple banana")


def test_cli_generate_samples_at_requested_temperature(
    cli_assets: tuple[Path, Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tok_path = cli_assets[0]
    tok = Tokenizer.from_file(str(tok_path))
    seed_all(4)
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=tok.get_vocab_size(),
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
        )
    ).double()
    ckpt = tmp_path / "alg_gap.pt"
    _save_checkpoint(ckpt, "aro", model)
    prompt = torch.tensor([tok.encode("apple banana").ids], dtype=torch.long)
    for temperature in (0.3, 3.0):
        _ = torch.default_generator.manual_seed(11)
        main(
            [
                "generate",
                "--checkpoint",
                str(ckpt),
                "--tokenizer",
                str(tok_path),
                "--prompt",
                "apple banana",
                "--max-tokens",
                "6",
                "--temperature",
                str(temperature),
            ]
        )
        # Loading initializes a fresh module, which also draws from the global RNG.
        _ = torch.default_generator.manual_seed(11)
        loaded = load_checkpoint(ckpt).model
        expected = loaded.generate(prompt, max_new_tokens=6, temperature=temperature)
        assert (
            capsys.readouterr().out == tok.decode([int(t) for t in expected[0]]) + "\n"
        )


def test_cli_inspect_lists_neighbors_and_every_prompt_token(
    cli_assets: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    tok_path, aro_ckpt, _ = cli_assets
    prompt = "apple banana"
    n_tokens = len(Tokenizer.from_file(str(tok_path)).encode(prompt).ids)
    main(
        [
            "inspect",
            "--checkpoint",
            str(aro_ckpt),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            prompt,
            "--top-k",
            "3",
        ]
    )
    out = capsys.readouterr().out
    assert len(re.findall(r"d/D_vocab = ", out)) == 3
    assert [
        int(m) for m in _findall(r"^  pos\s+(\d+)", out, flags=re.MULTILINE)
    ] == list(range(n_tokens))


def test_cli_triangle_reports_metric_distances(
    cli_assets: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    tok_path, aro_ckpt, _ = cli_assets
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
            "an",
            "--c",
            "e",
        ]
    )
    out = capsys.readouterr().out
    model = load_checkpoint(aro_ckpt).model
    assert isinstance(model, AROLanguageModel)
    tok = Tokenizer.from_file(str(tok_path))
    ia, ib, ic = (tok.encode(w).ids[0] for w in ("apple", "an", "e"))
    d_ab = float(_findall(r"d\(apple, an\) = ([0-9.]+)", out)[0])
    assert d_ab == pytest.approx(model.token_distance(ia, ib), abs=1e-4)
    ordering = [
        float(v)
        for v in _findall(r"\(([0-9.]+)\)", out.split("Ordering:")[1].splitlines()[0])
    ]
    assert ordering == sorted(ordering)
    assert sorted(ordering) == pytest.approx(
        sorted(
            [
                model.token_distance(ia, ib),
                model.token_distance(ib, ic),
                model.token_distance(ia, ic),
            ]
        ),
        abs=1e-4,
    )
    # Distances form a metric triangle, so the gap defect can never be positive.
    defect = float(_findall(r"defect \(d_max - d_mid - d_min\): (-?[0-9.]+)", out)[0])
    assert defect <= 1e-4


def test_cli_inspection_rejects_gpt_checkpoint(
    cli_assets: tuple[Path, Path, Path],
) -> None:
    tok_path, _, gpt_ckpt = cli_assets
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


def test_cli_check_order_infers_chain_and_detects_cycle(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(
        [
            "check-order",
            "--edges",
            "Alice<Bob, Bob < Carol",
            "--dim",
            "6",
            "--steps",
            "40",
        ]
    )
    out = capsys.readouterr().out
    assert "Status: CONSISTENT" in out
    assert "Inferred order: Alice < Bob < Carol" in out
    assert "CONTRADICTION DETECTED" in check_order_premises(
        "Alice<Bob,Bob<Zed,Zed<Alice", spatial_dim=6, steps=60
    )


@pytest.mark.parametrize("edges", ["a<b<c", "a>b", "", "a<b,", "a<", "<b", "a<b,c"])
def test_cli_check_order_rejects_malformed_premises(
    edges: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["check-order", "--edges", edges, "--steps", "1"])
    assert exc.value.code == 2
    assert "expected 'name<name'" in capsys.readouterr().err
    with pytest.raises(ValueError, match="expected 'name<name'"):
        _ = check_order_premises(edges, steps=1)


def test_cli_triangle_rejects_multi_token_words(
    cli_assets: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    tok_path, aro_ckpt, _ = cli_assets
    word = "zebra apple"
    assert len(Tokenizer.from_file(str(tok_path)).encode(word).ids) > 1
    with pytest.raises(SystemExit) as exc:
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
                word,
                "--c",
                "zebra",
            ]
        )
    assert exc.value.code == 2
    assert "must be single tokens" in capsys.readouterr().err
