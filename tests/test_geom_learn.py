from __future__ import annotations

import copy
import itertools
import json
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.cli import load_lm_checkpoint
from aro.data.corpus import encode_file_to_bin, train_bpe_tokenizer
from aro.geometry import random_orthogonal
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import sample_from_probs, seed_all
from aro.train.geom_learn import (
    GeomLearnConfig,
    GramHyperparams,
    geom_learn_step,
    gram_channel_update,
    linear_step_scale,
    probe_readout_gamma,
    project_to_centroid_sphere,
    train_pure_geometric,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def restore_torch_threads() -> Iterator[None]:
    """`train_pure_geometric` sets the global torch thread count; keep it from leaking."""
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def _state(model: AROLanguageModel) -> dict[str, torch.Tensor]:
    return cast("dict[str, torch.Tensor]", model.state_dict())


def _pure_cfg(
    vocab_size: int = 32, *, dim: int = 6, bipolar: bool = True
) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=vocab_size,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=dim,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=bipolar,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=5,
        midpoint_refinement=False,
    )


def _step_cfg(tmp_path: Path, **overrides: float | bool) -> GeomLearnConfig:
    unused = tmp_path / "unused"
    base = GeomLearnConfig(
        train_bin=unused,
        val_bin=unused,
        tokenizer_path=unused,
        checkpoint_path=unused,
        steps=10,
        warmup_steps=2,
        nc_pairs=16,
    )
    return copy.replace(base, **overrides)


@pytest.mark.parametrize(
    ("role_lr", "w_proj_lr_scale", "preserve_role_scale"),
    [
        (0.02, 0.25, True),
        (0.02, 0.0, True),
        (0.0, 0.25, True),
        (0.0, 0.0, True),
        (0.02, 0.25, False),
    ],
)
def test_multistep_training_trajectory_is_sim_n_equivariant(
    tmp_path: Path, role_lr: float, w_proj_lr_scale: float, *, preserve_role_scale: bool
) -> None:
    """Training on a similarity-transformed vocabulary transforms the points and leaves every weight unchanged."""
    seed_all(7)
    dim = 6
    model_a = AROLanguageModel(_pure_cfg(32, dim=dim, bipolar=True)).double()
    model_b = copy.deepcopy(model_a)

    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, dim), dtype=torch.float64) * 30.0
    lam = 17.0
    with torch.no_grad():
        _ = model_b.token_emb.copy_((model_a.token_emb * lam) @ rot.T + shift)

    cfg = _step_cfg(
        tmp_path,
        role_lr=role_lr,
        w_proj_lr_scale=w_proj_lr_scale,
        preserve_role_scale=preserve_role_scale,
    )
    gen_a = torch.Generator().manual_seed(101)
    gen_b = torch.Generator().manual_seed(101)
    batches = [
        (torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8))) for _ in range(3)
    ]
    initial = {k: v.clone() for k, v in _state(model_a).items()}

    for step_idx, batch in enumerate(batches):
        _ = geom_learn_step(model_a, batch, step_idx, cfg, gen_a)
        _ = geom_learn_step(model_b, batch, step_idx, cfg, gen_b)

    assert all(p.grad is None for p in model_a.parameters())
    assert all(p.grad is None for p in model_b.parameters())
    # Training actually moved the model.
    assert any(not torch.equal(v, initial[k]) for k, v in _state(model_a).items())

    expected_emb = (model_a.token_emb * lam) @ rot.T + shift
    assert float((model_b.token_emb - expected_emb).abs().max().item()) < 1e-10
    for (name_a, p_a), (_, p_b) in zip(
        model_a.named_parameters(), model_b.named_parameters(), strict=True
    ):
        if name_a == "token_emb":
            continue
        assert float((p_b - p_a).abs().max().item()) < 1e-10, f"Drift in {name_a}"


def test_gram_channel_update_descends_least_squares_error() -> None:
    seed_all(11)
    w = torch.randn(4, 6, dtype=torch.float64) * 0.2
    w_before = w.clone()
    v = torch.randn(16, 6, 5, dtype=torch.float64)
    target = torch.randn(16, 4, 5, dtype=torch.float64)

    def _err(weight: torch.Tensor) -> float:
        return float(((target - torch.matmul(weight, v)) ** 2).mean().item())

    err_before = _err(w)
    hp = GramHyperparams(
        d_scale=torch.tensor(1.0, dtype=torch.float64), lr=0.5, reg=0.2, eps=1e-6
    )
    dw = gram_channel_update(w, target - torch.matmul(w, v), v, hp)
    torch.testing.assert_close(w, w_before + dw)
    assert _err(w) < err_before


def test_gram_channel_update_is_scale_invariant() -> None:
    """Rescaling inputs and residuals by `lam` (with `d_scale`) yields the same update."""
    seed_all(12)
    w1 = torch.randn(4, 6, dtype=torch.float64)
    w2 = w1.clone()
    v = torch.randn(16, 6, 5, dtype=torch.float64)
    delta = torch.randn(16, 4, 5, dtype=torch.float64)
    lam = 37.0
    hp1 = GramHyperparams(
        d_scale=torch.tensor(1.0, dtype=torch.float64), lr=0.5, reg=0.2, eps=1e-6
    )
    hp2 = GramHyperparams(
        d_scale=torch.tensor(lam, dtype=torch.float64), lr=0.5, reg=0.2, eps=1e-6
    )
    dw1 = gram_channel_update(w1, delta, v, hp1)
    dw2 = gram_channel_update(w2, delta * lam, v * lam, hp2)
    torch.testing.assert_close(dw1, dw2)


def test_centroid_sphere_projection_restores_old_rms_radius() -> None:
    seed_all(11)
    emb_old = torch.randn(16, 4, 5, dtype=torch.float64) * 2.0 + 3.0
    emb_new = emb_old * 0.4 + torch.randn_like(emb_old) * 0.1
    emb_proj = project_to_centroid_sphere(emb_new, emb_old)
    r_old = float(
        (
            ((emb_old - emb_old.mean(0, keepdim=True)) ** 2).sum((-2, -1)).mean().sqrt()
        ).item()
    )
    mu_new = emb_new.mean(0, keepdim=True)
    r_proj = ((emb_proj - mu_new) ** 2).sum((-2, -1)).sqrt()
    assert float((r_proj - r_old).abs().max().item()) < 1e-12
    # Each point keeps its direction from the new centroid.
    cos = torch.nn.functional.cosine_similarity(
        (emb_proj - mu_new).flatten(1), (emb_new - mu_new).flatten(1)
    )
    torch.testing.assert_close(cos, torch.ones_like(cos))
    # Degenerate zero-radius vocabulary returns emb_new unchanged without NaNs.
    assert torch.equal(
        project_to_centroid_sphere(emb_new, torch.zeros_like(emb_old)), emb_new
    )


def test_sample_from_probs_respects_greedy_and_top_k() -> None:
    probs = torch.tensor([[0.1, 0.7, 0.2]])
    assert int(sample_from_probs(probs, greedy=True).item()) == 1
    gen = torch.Generator().manual_seed(0)
    top1 = {
        int(sample_from_probs(probs, top_k=1, generator=gen).item()) for _ in range(20)
    }
    assert top1 == {1}
    top2 = {
        int(sample_from_probs(probs, top_k=2, generator=gen).item()) for _ in range(200)
    }
    assert top2 == {1, 2}
    unfiltered = {
        int(sample_from_probs(probs, top_k=0, generator=gen).item()) for _ in range(200)
    }
    assert unfiltered == {0, 1, 2}


def test_linear_step_schedule_warms_up_then_decays_to_min(tmp_path: Path) -> None:
    cfg = _step_cfg(tmp_path, steps=6, warmup_steps=2)
    lrs = [linear_step_scale(s, cfg) for s in range(7)]
    assert lrs[0] < lrs[1] == pytest.approx(cfg.weight_lr)
    assert all(a >= b for a, b in itertools.pairwise(lrs[1:]))
    assert lrs[-1] == pytest.approx(cfg.min_weight_lr)


def test_gamma_probe_moves_toward_lower_brier_error(tmp_path: Path) -> None:
    model = AROLanguageModel(_pure_cfg(8, dim=4, bipolar=False))
    cfg = _step_cfg(tmp_path, gamma_probe_delta=1.0, gamma_probe_step=0.25)
    y = torch.zeros((1, 4), dtype=torch.long)

    # All distances equal: sharpening and flattening give identical Brier error, so gamma stays put.
    before_tie = float(model.log_gamma.item())
    probe_readout_gamma(model, torch.ones((1, 4, 8)), y, cfg)
    assert float(model.log_gamma.item()) == pytest.approx(before_tie, abs=1e-12)

    # Target clearly closest: a sharper readout lowers Brier error.
    d2_good = torch.full((1, 4, 8), 2.0)
    d2_good[:, :, 0] = 0.0
    with torch.no_grad():
        _ = model.log_gamma.fill_(0.0)
    probe_readout_gamma(model, d2_good, y, cfg)
    assert float(model.log_gamma.item()) == pytest.approx(0.25)

    # Wrong token clearly closest: a flatter readout lowers Brier error.
    d2_bad = torch.full((1, 4, 8), 2.0)
    d2_bad[:, :, 1] = 0.0
    with torch.no_grad():
        _ = model.log_gamma.fill_(4.0)
    probe_readout_gamma(model, d2_bad, y, cfg)
    assert float(model.log_gamma.item()) == pytest.approx(3.75)


@pytest.fixture(scope="module")
def tiny_corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """Real BPE tokenizer plus uint16 train/val token binaries built from a tiny text."""
    root = tmp_path_factory.mktemp("geom_corpus")
    text = (
        "Lily saw the red ball. Tom saw the blue hat. "
        + "Lily was happy and Tom was happy. The dog ran to the park.\n"
    ) * 50
    txt = root / "train.txt"
    _ = txt.write_text(text, encoding="utf-8")
    tok_path = root / "tokenizer.json"
    tok = train_bpe_tokenizer([txt], tok_path, vocab_size=96)
    bin_path = root / "train.bin"
    _ = encode_file_to_bin(txt, tok, bin_path)
    return bin_path, bin_path, tok_path


def _train_cfg(
    corpus: tuple[Path, Path, Path], ckpt: Path, **overrides: object
) -> GeomLearnConfig:
    train_bin, val_bin, tok_path = corpus
    base = GeomLearnConfig(
        train_bin=train_bin,
        val_bin=val_bin,
        tokenizer_path=tok_path,
        checkpoint_path=ckpt,
        seq_len=12,
        batch_size=4,
        steps=4,
        eval_every=2,
        eval_batches=1,
        warmup_steps=2,
        nc_pairs=16,
        num_threads=1,
        seed=42,
    )
    return copy.replace(base, **overrides)


@pytest.mark.usefixtures("restore_torch_threads")
def test_train_pure_geometric_end_to_end_and_checkpoint_roundtrip(
    tmp_path: Path, tiny_corpus: tuple[Path, Path, Path]
) -> None:
    model = AROLanguageModel(_pure_cfg(96, dim=4, bipolar=True))
    ckpt = tmp_path / "geom_pure.pt"
    hist = tmp_path / "geom_hist.json"
    summary = train_pure_geometric(
        model,
        _train_cfg(tiny_corpus, ckpt, history_path=hist),
        prompts=["Lily saw the"],
    )
    assert summary.sim_invariance_error < 1e-4
    assert summary.final_eval.readonly_val_ppl >= 1.0
    assert [h.step for h in summary.history] == [1, 2, 4]
    assert summary.tokens_seen == 4 * 4 * 12
    assert len(summary.samples) == 1
    assert all(p.grad is None for p in model.parameters())
    history = cast("dict[str, object]", json.loads(hist.read_text(encoding="utf-8")))
    assert history["tokens_seen"] == summary.tokens_seen

    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    for (name, p), (_, q) in zip(
        _state(model).items(), _state(loaded).items(), strict=True
    ):
        assert torch.equal(p, q), name
    ids = torch.randint(0, 96, (1, 6), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        probs = loaded.forward_pure_probs(ids)
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones((1, 6)), atol=1e-5, rtol=0.0
    )


@pytest.mark.usefixtures("restore_torch_threads")
def test_train_pure_geometric_is_deterministic(
    tmp_path: Path, tiny_corpus: tuple[Path, Path, Path]
) -> None:
    states: list[dict[str, torch.Tensor]] = []
    for name in ("a", "b"):
        seed_all(3)
        model = AROLanguageModel(_pure_cfg(96, dim=4, bipolar=False))
        cfg = _train_cfg(
            tiny_corpus, tmp_path / f"{name}.pt", steps=2, nc_pairs=0, role_lr=0.0
        )
        _ = train_pure_geometric(model, cfg)
        states.append(_state(model))
    for k, v in states[0].items():
        assert torch.equal(v, states[1][k]), k


def test_train_pure_geometric_rejects_non_pure_models(tmp_path: Path) -> None:
    model = AROLanguageModel(
        AROLMConfig(vocab_size=32, num_channels=8, spatial_dim=4, n_layers=1, n_heads=2)
    )
    missing = tmp_path / "missing"
    cfg = GeomLearnConfig(
        train_bin=missing,
        val_bin=missing,
        tokenizer_path=missing,
        checkpoint_path=missing,
        steps=1,
    )
    with pytest.raises(ValueError, match="pure-geometry"):
        _ = train_pure_geometric(model, cfg)
    assert not missing.exists()
