"""Tests for the `aro-cli` subcommands, checkpoint loading, and SVG plot rendering."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET  # noqa: S405
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.cli import check_order_premises, load_lm_checkpoint, main
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import seed_all
from aro.plots import plot_track1_benchmarks, plot_track2_lm_curves

if TYPE_CHECKING:
    from pathlib import Path

_SVG_NS = "{http://www.w3.org/2000/svg}"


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


@pytest.mark.parametrize(
    ("ckpt_idx", "kind", "cls"),
    [(1, "aro", AROLanguageModel), (2, "gpt", StandardGPTBaseline)],
)
def test_load_lm_checkpoint_restores_model_and_precision(
    cli_assets: tuple[Path, Path, Path],
    ckpt_idx: int,
    kind: str,
    cls: type[torch.nn.Module],
) -> None:
    ckpt = cli_assets[ckpt_idx]
    raw = cast(
        "dict[str, dict[str, torch.Tensor]]",
        torch.load(ckpt, map_location="cpu", weights_only=True),
    )
    model, got_kind = load_lm_checkpoint(ckpt)
    assert got_kind == kind
    assert isinstance(model, cls)
    assert not model.training
    for name, tensor in cast("dict[str, torch.Tensor]", model.state_dict()).items():
        assert tensor.dtype == torch.float64 or not tensor.is_floating_point()
        assert torch.equal(tensor, raw["state_dict"][name])

    model32, _ = load_lm_checkpoint(ckpt, dtype=torch.float32)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        out64, out32 = model.forward(ids), model32.forward(ids)
    assert out32.dtype == torch.float32
    assert torch.allclose(out32.double(), out64, atol=1e-4)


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
            "banana",
            "--c",
            "zebra",
        ]
    )
    out = capsys.readouterr().out
    model, _ = load_lm_checkpoint(aro_ckpt)
    assert isinstance(model, AROLanguageModel)
    tok = Tokenizer.from_file(str(tok_path))
    ia, ib, ic = (tok.encode(w).ids[0] for w in ("apple", "banana", "zebra"))
    d_ab = float(_findall(r"d\(apple, banana\) = ([0-9.]+)", out)[0])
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
            "Alice<Bob, ,Bob<Carol",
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


def _svg_root(path: Path) -> ET.Element:
    return ET.fromstring(path.read_text(encoding="utf-8"))  # noqa: S314


def test_track1_plot_draws_one_bar_per_model_and_metric(tmp_path: Path) -> None:
    report = {
        "reversal": {"aro_reverse_acc": 1.0, "baseline_reverse_acc": 0.0},
        "soup_forests": {
            "aro_distractor_100x_acc": 0.9,
            "baseline_distractor_100x_acc": 0.5,
        },
        "entity_binding": {"aro_val_acc": 0.8, "baseline_val_acc": 0.4},
        "geometric_ood": {
            "aro_val_rel_mse": 1e-6,
            "aro_ood_10x_rel_mse": 1e-5,
            "aro_ood_100x_rot_rel_mse": 1e-4,
            "baseline_val_rel_mse": 1e-3,
            "baseline_ood_10x_rel_mse": 1e-1,
            "baseline_ood_100x_rot_rel_mse": 1.0,
        },
        "bisector": {"aro_mean_drift": 0.0, "baseline_mean_drift": 0.3},
        "transitivity": {
            "consistent_mean_energy": 0.01,
            "contradiction_mean_energy": 1.0,
        },
    }
    report_path = tmp_path / "bench.json"
    _ = report_path.write_text(json.dumps(report), encoding="utf-8")
    out = tmp_path / "nested" / "track1.svg"
    plot_track1_benchmarks(report_path, out)
    root = _svg_root(out)
    blue = [r for r in root.iter(f"{_SVG_NS}rect") if r.get("fill") == "#2563eb"]
    red = [r for r in root.iter(f"{_SVG_NS}rect") if r.get("fill") == "#dc2626"]
    assert len(blue) == len(red) == 8
    # Reversal accuracy 100% vs 0%: the ARO bar is taller than the baseline bar.
    assert float(blue[0].get("height", "0")) > float(red[0].get("height", "0"))


def test_track2_plot_traces_each_history_point(tmp_path: Path) -> None:
    aro_hist = {
        "history": [
            {"step": s, "val_loss": loss, "val_ppl": 2.0**loss}
            for s, loss in ((0, 4.0), (5, 3.0), (10, 2.0))
        ]
    }
    gpt_hist = {
        "history": [
            {"step": s, "val_loss": loss, "val_ppl": 2.0**loss}
            for s, loss in ((0, 4.0), (10, 3.5))
        ]
    }
    aro_p, gpt_p, out = (
        tmp_path / "aro.json",
        tmp_path / "gpt.json",
        tmp_path / "track2.svg",
    )
    _ = aro_p.write_text(json.dumps(aro_hist), encoding="utf-8")
    _ = gpt_p.write_text(json.dumps(gpt_hist), encoding="utf-8")
    plot_track2_lm_curves(aro_p, gpt_p, out)
    lines = list(_svg_root(out).iter(f"{_SVG_NS}polyline"))
    assert len(lines) == 4
    loss_aro = [
        tuple(float(v) for v in pt.split(","))
        for pt in lines[0].get("points", "").split()
    ]
    assert len(loss_aro) == 3
    xs = [p[0] for p in loss_aro]
    ys = [p[1] for p in loss_aro]
    assert xs == sorted(xs)
    # SVG y grows downward, so a decreasing loss is drawn with increasing y.
    assert ys == sorted(ys)
    assert len(lines[1].get("points", "").split()) == 2
