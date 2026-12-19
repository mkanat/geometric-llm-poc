from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest
import torch

from aro.geometry import random_orthogonal
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import seed_all
from aro.witness import GeometricWitnessConfig, GeometricWitnessLayer

if TYPE_CHECKING:
    from pathlib import Path


def _pure_witness_lm_cfg(vocab_size: int = 32, *, dim: int = 6) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=vocab_size,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=dim,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=5,
        midpoint_refinement=False,
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=6,
        witness_window=3,
    )


def _witness_layer(tiebreak: float = 0.04) -> GeometricWitnessLayer:
    return GeometricWitnessLayer(
        GeometricWitnessConfig(
            num_channels=8,
            n_heads=2,
            match_channels=6,
            local_window=3,
            recency_tiebreak=tiebreak,
        )
    ).double()


@pytest.mark.parametrize(
    ("tiebreak", "followup", "explicit_src"),
    [(0.04, False, False), (0.0, True, True)],
)
def test_witness_layer_sim_equivariance(
    *, tiebreak: float, followup: bool, explicit_src: bool
) -> None:
    """Exact Sim(8) equivariance T(f(X)) = f(T(X)), with match confidence invariant."""
    seed_all(23)
    dim = 8
    layer = _witness_layer(tiebreak)
    x = torch.randn((2, 7, 8, dim), dtype=torch.float64)
    src = torch.randn_like(x) if explicit_src else None
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    out, conf = layer.forward_with_match(
        x,
        vocab_centroid=mu,
        vocab_scale=scale,
        witness_source=src,
        is_followup_hop=followup,
    )

    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, 1, dim), dtype=torch.float64) * 40.0
    out_t, conf_t = layer.forward_with_match(
        (x * 13.0) @ rot.T + shift,
        vocab_centroid=(mu * 13.0) @ rot.T + shift.squeeze(0).squeeze(0),
        vocab_scale=scale * 13.0,
        witness_source=None if src is None else (src * 13.0) @ rot.T + shift,
        is_followup_hop=followup,
    )
    torch.testing.assert_close(
        out_t, (out * 13.0) @ rot.T + shift, rtol=0.0, atol=1e-12
    )
    torch.testing.assert_close(conf_t, conf, rtol=0.0, atol=1e-12)


def test_witness_layer_entry_points_agree_and_diagnostics_are_distributions() -> None:
    seed_all(24)
    layer = _witness_layer()
    x = torch.randn((2, 7, 8, 8), dtype=torch.float64)
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    out = layer.forward(x, vocab_centroid=mu, vocab_scale=scale)
    out_m, conf = layer.forward_with_match(x, vocab_centroid=mu, vocab_scale=scale)
    out_d, diag = layer.forward_with_diagnostics(
        x, vocab_centroid=mu, vocab_scale=scale
    )
    for other in (out_m, out_d):
        assert torch.equal(out, other)
    assert float(conf.min().item()) >= 0.0
    assert float(conf.max().item()) <= 1.0

    # The output gate is a convex combination over its candidates.
    gate = diag.gate_weights
    assert float(gate.min().item()) >= 0.0
    torch.testing.assert_close(
        gate.sum(dim=-1), torch.ones_like(gate[(..., 0)]), rtol=0.0, atol=1e-12
    )
    # Forward witness attention is a causal distribution over positions.
    alpha = diag.fwd_alpha
    future = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    assert torch.count_nonzero(alpha[(..., future)]) == 0
    torch.testing.assert_close(
        alpha.sum(dim=-1), torch.ones_like(alpha[(..., 0)]), rtol=0.0, atol=1e-12
    )


def test_witness_layer_causality() -> None:
    """Modifying tokens t >= 4 cannot affect positions < 4."""
    seed_all(25)
    layer = _witness_layer()
    x = torch.randn((2, 7, 8, 8), dtype=torch.float64)
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    base = layer.forward(x, vocab_centroid=mu, vocab_scale=scale)
    x_fut = x.clone()
    x_fut[:, 4:, :, :] += 100.0
    fut = layer.forward(x_fut, vocab_centroid=mu, vocab_scale=scale)
    assert torch.equal(fut[:, :4], base[:, :4])


@pytest.fixture(scope="module")
def witness_lm() -> AROLanguageModel:
    seed_all(41)
    return AROLanguageModel(_pure_witness_lm_cfg(32, dim=6)).double().eval()


def test_aro_lm_with_witness_branch_sim_invariance(
    witness_lm: AROLanguageModel,
) -> None:
    model = witness_lm
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)
    probs = model.forward_pure_probs(ids)
    ws = model.forward_with_workspace(ids, include_log_probs=False)
    torch.testing.assert_close(ws.probs, probs, rtol=0.0, atol=1e-13)
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones((1, 6), dtype=torch.float64), rtol=0.0, atol=1e-13
    )

    seed_all(42)
    rot = random_orthogonal(6, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, 6), dtype=torch.float64) * 35.0
    emb_t = (model.token_emb * 19.0) @ rot.T + shift
    torch.testing.assert_close(
        model.forward_pure_probs(ids, emb_override=emb_t), probs, rtol=0.0, atol=1e-11
    )


def test_aro_lm_with_witness_branch_causality(witness_lm: AROLanguageModel) -> None:
    """Both mutating future tokens and appending a suffix leave earlier positions unchanged."""
    model = witness_lm
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)
    probs = model.forward_pure_probs(ids)
    ids_fut = ids.clone()
    ids_fut[(0, 4)] = 22
    ids_fut[(0, 5)] = 23
    torch.testing.assert_close(
        model.forward_pure_probs(ids_fut)[:, :4], probs[:, :4], rtol=0.0, atol=1e-14
    )
    ids_ext = torch.cat(
        [ids, torch.tensor([[3, 8, 11, 15, 20]], dtype=torch.long)], dim=1
    )
    torch.testing.assert_close(
        model.forward_pure_probs(ids_ext)[:, : ids.shape[1]],
        probs,
        rtol=0.0,
        atol=1e-14,
    )


def test_aro_lm_witness_checkpoint_roundtrip(tmp_path: Path) -> None:
    seed_all(43)
    cfg = _pure_witness_lm_cfg(32, dim=6)
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)

    ckpt = tmp_path / "witness_aro.pt"
    torch.save(
        {
            "model_kind": "aro",
            "model_cfg": asdict(cfg),
            "state_dict": model.state_dict(),
        },
        ckpt,
    )
    loaded_ckpt = load_checkpoint(ckpt)
    loaded, kind = loaded_ckpt.model, loaded_ckpt.kind
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg == cfg
    with torch.no_grad():
        assert torch.equal(
            loaded.forward_pure_probs(ids), model.forward_pure_probs(ids)
        )
