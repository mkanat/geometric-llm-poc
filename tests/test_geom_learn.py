from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import httpx
import pytest
import torch

from aro.cli import load_lm_checkpoint
from aro.data.corpus import CorpusConfig, prepare_corpus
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
    from pathlib import Path


def _pure_cfg(vocab_size: int = 32, *, dim: int = 6, bipolar: bool = True) -> AROLMConfig:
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


def test_multistep_sim_n_training_trajectory_equivariance(tmp_path: Path) -> None:
    seed_all(7)
    dim = 6
    model_a = AROLanguageModel(_pure_cfg(32, dim=dim, bipolar=True)).double()
    model_b = copy.deepcopy(model_a)

    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, dim), dtype=torch.float64) * 30.0
    lam = 17.0
    with torch.no_grad():
        _ = model_b.token_emb.copy_((model_a.token_emb * lam) @ rot.T + shift)

    cfg = GeomLearnConfig(
        train_bin=tmp_path / "unused.bin",
        val_bin=tmp_path / "unused.bin",
        tokenizer_path=tmp_path / "unused.json",
        checkpoint_path=tmp_path / "unused.pt",
        steps=10,
        warmup_steps=2,
        nc_pairs=16,
    )
    gen_a = torch.Generator().manual_seed(101)
    gen_b = torch.Generator().manual_seed(101)
    batches = [
        (torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8))) for _ in range(3)
    ]

    for step_idx, (xb, yb) in enumerate(batches):
        _ = geom_learn_step(model_a, (xb, yb), step_idx, cfg, gen_a)
        _ = geom_learn_step(model_b, (xb, yb), step_idx, cfg, gen_b)

    # Zero autograd anywhere
    assert all(p.grad is None for p in model_a.parameters())
    assert all(p.grad is None for p in model_b.parameters())

    # Points transform strictly equivariantly across all 3 training steps
    expected_emb = (model_a.token_emb * lam) @ rot.T + shift
    assert float((model_b.token_emb - expected_emb).abs().max().item()) < 1e-10

    # Every single learned weight matrix and scalar stays strictly invariant across all 3 steps
    for (name_a, p_a), (_, p_b) in zip(
        model_a.named_parameters(), model_b.named_parameters(), strict=True
    ):
        if name_a == "token_emb":
            continue
        assert float((p_b - p_a).abs().max().item()) < 1e-10, f"Drift in {name_a}"

    # Also exercise bipolar=True with w_proj_lr_scale=0.0 AND decoupled role_lr=0.0 + w_proj_lr > 0
    cfg_no_wproj = GeomLearnConfig(
        train_bin=tmp_path / "unused.bin",
        val_bin=tmp_path / "unused.bin",
        tokenizer_path=tmp_path / "unused.json",
        checkpoint_path=tmp_path / "unused.pt",
        steps=4,
        warmup_steps=1,
        w_proj_lr_scale=0.0,
    )
    _ = geom_learn_step(model_a, batches[0], 0, cfg_no_wproj, gen_a)
    cfg_proj_only = GeomLearnConfig(
        train_bin=tmp_path / "unused.bin",
        val_bin=tmp_path / "unused.bin",
        tokenizer_path=tmp_path / "unused.json",
        checkpoint_path=tmp_path / "unused.pt",
        steps=4,
        warmup_steps=1,
        role_lr=0.0,
        w_proj_lr_scale=0.25,
    )
    _ = geom_learn_step(model_a, batches[0], 0, cfg_proj_only, gen_a)
    cfg_neither = GeomLearnConfig(
        train_bin=tmp_path / "unused.bin",
        val_bin=tmp_path / "unused.bin",
        tokenizer_path=tmp_path / "unused.json",
        checkpoint_path=tmp_path / "unused.pt",
        steps=4,
        warmup_steps=1,
        role_lr=0.0,
        w_proj_lr_scale=0.0,
    )
    _ = geom_learn_step(model_a, batches[0], 0, cfg_neither, gen_a)


def test_gram_descent_and_sphere_projection() -> None:
    seed_all(11)
    w = torch.randn(4, 6, dtype=torch.float64) * 0.2
    v = torch.randn(16, 6, 5, dtype=torch.float64)
    target = torch.randn(16, 4, 5, dtype=torch.float64)
    pred_before = torch.matmul(w, v)
    err_before = float(((target - pred_before) ** 2).mean().item())
    dw = gram_channel_update(
        w,
        target - pred_before,
        v,
        GramHyperparams(d_scale=torch.tensor(1.0, dtype=torch.float64), lr=0.5, reg=0.2, eps=1e-6),
    )
    assert dw.shape == w.shape
    err_after = float(((target - torch.matmul(w, v)) ** 2).mean().item())
    assert err_after < err_before

    # Verify sec. 23 centroid-sphere projection places every point at exact R_rms(emb_old) from mu_new
    emb_old = torch.randn(16, 4, 5, dtype=torch.float64) * 2.0 + 3.0
    emb_new = emb_old * 0.4 + torch.randn_like(emb_old) * 0.1
    emb_proj = project_to_centroid_sphere(emb_new, emb_old)
    r_old = float((((emb_old - emb_old.mean(0, keepdim=True)) ** 2).sum((-2, -1)).mean().sqrt()).item())
    r_proj = ((emb_proj - emb_new.mean(0, keepdim=True)) ** 2).sum((-2, -1)).sqrt()
    assert float((r_proj - r_old).abs().max().item()) < 1e-12
    # Degenerate zero-radius vocabulary returns emb_new unchanged without NaNs
    emb_zero = torch.zeros_like(emb_old)
    assert torch.equal(project_to_centroid_sphere(emb_new, emb_zero), emb_new)

    # Pure-prob sampling branches (greedy, top_k > 0, top_k = 0)
    probs = torch.tensor([[0.1, 0.7, 0.2]])
    assert int(sample_from_probs(probs, greedy=True).item()) == 1
    assert 0 <= int(sample_from_probs(probs, greedy=False, top_k=2).item()) <= 2
    assert 0 <= int(sample_from_probs(probs, greedy=False, top_k=0).item()) <= 2


def test_gamma_probe_and_schedule_branches(tmp_path: Path) -> None:
    # Exercise all 3 probe_readout_gamma branches: hi < lo, lo < hi, and exact tie
    model = AROLanguageModel(_pure_cfg(8, dim=4, bipolar=False))
    cfg = GeomLearnConfig(
        train_bin=tmp_path / "u.bin",
        val_bin=tmp_path / "u.bin",
        tokenizer_path=tmp_path / "u.json",
        checkpoint_path=tmp_path / "u.pt",
        steps=4,
        warmup_steps=2,
        gamma_probe_delta=1.0,
        gamma_probe_step=0.25,
    )
    assert linear_step_scale(0, cfg) < linear_step_scale(1, cfg)
    assert linear_step_scale(3, cfg) < linear_step_scale(2, cfg)

    # 1. Exact tie (all distances equal -> brier identical for hi and lo)
    d2_tie = torch.ones((1, 4, 8))
    y_tie = torch.zeros((1, 4), dtype=torch.long)
    before_tie = float(model.log_gamma.item())
    probe_readout_gamma(model, d2_tie, y_tie, cfg)
    assert abs(float(model.log_gamma.item()) - before_tie) < 1e-12

    # 2. Target clearly closest -> sharper (hi) lowers Brier error
    d2_good = torch.full((1, 4, 8), 2.0)
    d2_good[:, :, 0] = 0.0
    with torch.no_grad():
        _ = model.log_gamma.fill_(0.0)
    probe_readout_gamma(model, d2_good, y_tie, cfg)
    assert float(model.log_gamma.item()) > 0.0

    # 3. Wrong token clearly closest -> flatter (lo) lowers Brier error
    d2_bad = torch.full((1, 4, 8), 2.0)
    d2_bad[:, :, 1] = 0.0
    with torch.no_grad():
        _ = model.log_gamma.fill_(4.0)
    probe_readout_gamma(model, d2_bad, y_tie, cfg)
    assert float(model.log_gamma.item()) < 4.0


def test_train_pure_geometric_end_to_end_and_branches(tmp_path: Path) -> None:
    corpus = (
        "Lily saw the red ball. Tom saw the blue hat. "
        + "Lily was happy and Tom was happy. The dog ran to the park.\n"
    ) * 50
    payload = corpus.encode("utf-8")
    data_dir = tmp_path / "data"
    art = prepare_corpus(
        CorpusConfig(
            data_dir=data_dir,
            vocab_size=96,
            max_train_bytes=len(payload),
            max_val_bytes=len(payload),
        ),
        transport=httpx.MockTransport(lambda _req: httpx.Response(206, content=payload)),
    )

    model = AROLanguageModel(_pure_cfg(96, dim=4, bipolar=True))
    ckpt = tmp_path / "geom_pure.pt"
    hist = tmp_path / "geom_hist.json"
    summary = train_pure_geometric(
        model,
        GeomLearnConfig(
            train_bin=art.train_bin,
            val_bin=art.val_bin,
            tokenizer_path=art.tokenizer_path,
            checkpoint_path=ckpt,
            history_path=hist,
            seq_len=12,
            batch_size=4,
            steps=6,
            eval_every=3,
            eval_batches=2,
            warmup_steps=2,
            nc_pairs=16,
            num_threads=2,
            seed=42,
        ),
        prompts=["Lily saw the"],
    )
    assert ckpt.exists()
    assert hist.exists()
    assert summary.sim_invariance_error < 1e-4
    assert summary.final_eval.readonly_val_ppl > 0.0
    assert all(p.grad is None for p in model.parameters())

    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    # Pure forward probs + greedy & sampled pure generation + non-pure config rejection
    ids = torch.randint(0, 96, (1, 6))
    assert torch.allclose(loaded.forward_pure_probs(ids).sum(dim=-1), torch.ones((1, 6)), atol=1e-5)
    assert loaded.generate(ids, max_new_tokens=2, temperature=0.0).shape == (1, 8)
    assert loaded.generate(ids, max_new_tokens=2, temperature=0.8, top_k=8).shape == (1, 8)
    with pytest.raises(ValueError, match="pure-geometry"):
        _ = train_pure_geometric(
            AROLanguageModel(AROLMConfig(vocab_size=32, num_channels=8, spatial_dim=4, n_layers=1, n_heads=2)),
            GeomLearnConfig(
                train_bin=art.train_bin,
                val_bin=art.val_bin,
                tokenizer_path=art.tokenizer_path,
                checkpoint_path=tmp_path / "bad.pt",
                steps=1,
            ),
        )

    # Also exercise non-bipolar, nc_pairs=0, history_path=None, prompts=None branches
    model_nb = AROLanguageModel(_pure_cfg(96, dim=4, bipolar=False))
    summary_nb = train_pure_geometric(
        model_nb,
        GeomLearnConfig(
            train_bin=art.train_bin,
            val_bin=art.val_bin,
            tokenizer_path=art.tokenizer_path,
            checkpoint_path=tmp_path / "geom_nb.pt",
            history_path=None,
            seq_len=12,
            batch_size=4,
            steps=2,
            eval_every=2,
            eval_batches=1,
            warmup_steps=1,
            nc_pairs=0,
            role_lr=0.0,
            num_threads=2,
            seed=7,
        ),
    )
    assert len(summary_nb.samples) == 2
