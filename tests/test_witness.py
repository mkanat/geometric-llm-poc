from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import torch

from aro.cli import load_lm_checkpoint
from aro.data.relational_curriculum import (
    RelationalVocab,
    build_binding_training_batch,
    build_counterfactual_binding_suite,
    build_counterfactual_inverse_suite,
    build_counterfactual_transitivity_suite,
    build_counterfactual_update_suite,
)
from aro.geometry import random_orthogonal
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.witness import (
    GeometricWitnessConfig,
    GeometricWitnessLayer,
    WitnessAugmentedAROLM,
    WitnessLMConfig,
)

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


def _check_witness_layer_variant(
    *, tiebreak: float, followup: bool, explicit_src: bool
) -> None:
    dim = 8
    layer = GeometricWitnessLayer(
        GeometricWitnessConfig(
            num_channels=8,
            n_heads=2,
            match_channels=6,
            local_window=3,
            recency_tiebreak=tiebreak,
        )
    ).double()
    x = torch.randn((2, 7, 8, dim), dtype=torch.float64)
    src = torch.randn_like(x) if explicit_src else None
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)

    out = layer.forward(
        x, vocab_centroid=mu, vocab_scale=scale, witness_source=src, is_followup_hop=followup
    )
    out_m, conf = layer.forward_with_match(
        x, vocab_centroid=mu, vocab_scale=scale, witness_source=src, is_followup_hop=followup
    )
    out_d, diag = layer.forward_with_diagnostics(
        x, vocab_centroid=mu, vocab_scale=scale, witness_source=src, is_followup_hop=followup
    )
    assert float((out - out_m).abs().max().item()) < 1e-14
    assert float((out - out_d).abs().max().item()) < 1e-14
    assert conf.shape == (2, 7)
    assert diag.gate_weights.shape == (2, 7, 5)
    assert diag.fwd_alpha.shape == (2, 2, 7, 7)

    # Exact Sim(8) equivariance: T(f(X)) = f(T(X))
    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, 1, dim), dtype=torch.float64) * 40.0
    out_t = layer.forward(
        (x * 13.0) @ rot.T + shift,
        vocab_centroid=(mu * 13.0) @ rot.T + shift.squeeze(0).squeeze(0),
        vocab_scale=scale * 13.0,
        witness_source=None if src is None else (src * 13.0) @ rot.T + shift,
        is_followup_hop=followup,
    )
    assert float((out_t - ((out * 13.0) @ rot.T + shift)).abs().max().item()) < 1e-12


def test_witness_layer_sim_equivariance_and_causality() -> None:
    seed_all(23)
    _check_witness_layer_variant(tiebreak=0.04, followup=False, explicit_src=False)
    _check_witness_layer_variant(tiebreak=0.0, followup=True, explicit_src=True)

    # Strict sec. 10 causality: modifying future tokens t >= 4 cannot affect positions < 4
    layer = GeometricWitnessLayer(
        GeometricWitnessConfig(num_channels=8, n_heads=2, match_channels=6, local_window=3)
    ).double()
    x = torch.randn((2, 7, 8, 8), dtype=torch.float64)
    mu = x.mean(dim=(0, 1))
    scale = torch.tensor(3.5, dtype=torch.float64)
    base = layer.forward(x, vocab_centroid=mu, vocab_scale=scale)
    x_fut = x.clone()
    x_fut[:, 4:, :, :] += 100.0
    fut = layer.forward(x_fut, vocab_centroid=mu, vocab_scale=scale)
    assert float((fut[:, :4] - base[:, :4]).abs().max().item()) < 1e-14


def test_witness_augmented_model_sim_invariance_multihop_and_causality() -> None:
    seed_all(31)
    dim = 8
    model = WitnessAugmentedAROLM(
        WitnessLMConfig(
            vocab_size=24,
            num_channels=8,
            spatial_dim=dim,
            n_hops=2,
            n_heads=2,
            match_channels=6,
            local_window=3,
        )
    ).double()
    ids = torch.tensor([[1, 4, 9, 2, 11, 5, 7]], dtype=torch.long)

    probs_default = model.forward_pure_probs(ids)
    probs_3hop = model.forward_pure_probs(ids, n_hops=3)
    assert probs_default.shape == (1, 7, 24)
    assert float((probs_default.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14
    assert float((probs_3hop.sum(dim=-1) - 1.0).abs().max().item()) < 1e-14

    # Exact Sim(8) invariance on standalone iterative witness model (including 3-hop override)
    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, dim), dtype=torch.float64) * 50.0
    emb_t = (model.token_emb * 23.0) @ rot.T + shift
    probs_t = model.forward_pure_probs(ids, emb_override=emb_t, n_hops=3)
    assert float((probs_t - probs_3hop).abs().max().item()) < 1e-12

    # Strict causality on prefix [0..4]
    ids_fut = ids.clone()
    ids_fut[(0, 5)] = 19
    ids_fut[(0, 6)] = 20
    probs_fut = model.forward_pure_probs(ids_fut)
    assert float((probs_fut[:, :5] - probs_default[:, :5]).abs().max().item()) < 1e-14


def test_aro_lm_with_witness_branch_sim_and_causality() -> None:
    seed_all(41)
    dim = 6
    model = AROLanguageModel(_pure_witness_lm_cfg(32, dim=dim)).double()
    _ = model.eval()
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)

    probs = model.forward_pure_probs(ids)
    ws_pure = model.forward_with_workspace(ids, include_log_probs=False)
    assert float((ws_pure.probs - probs).abs().max().item()) < 1e-13
    assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-13

    # Exact Sim(6) invariance for full ARO-Pure + Witness model
    rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    shift = torch.randn((1, 1, dim), dtype=torch.float64) * 35.0
    emb_t = (model.token_emb * 19.0) @ rot.T + shift
    probs_t = model.forward_pure_probs(ids, emb_override=emb_t)
    assert float((probs_t - probs).abs().max().item()) < 1e-11

    # Strict causality (both future mutation AND arbitrary suffix appending)
    ids_fut = ids.clone()
    ids_fut[(0, 4)] = 22
    ids_fut[(0, 5)] = 23
    probs_fut = model.forward_pure_probs(ids_fut)
    assert float((probs_fut[:, :4] - probs[:, :4]).abs().max().item()) < 1e-14
    ids_ext = torch.cat([ids, torch.tensor([[3, 8, 11, 15, 20]], dtype=torch.long)], dim=1)
    probs_ext = model.forward_pure_probs(ids_ext)
    assert float((probs_ext[:, : ids.shape[1]] - probs).abs().max().item()) < 1e-14


def test_aro_lm_witness_checkpoint_roundtrip(tmp_path: Path) -> None:
    seed_all(43)
    cfg = _pure_witness_lm_cfg(32, dim=6)
    model = AROLanguageModel(cfg)
    _ = model.eval()
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)

    ckpt = tmp_path / "witness_aro.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.use_witness
    assert loaded.witness_layer is not None
    assert float((loaded.forward_pure_probs(ids) - model.forward_pure_probs(ids)).abs().max().item()) < 1e-6


def test_relational_curriculum_batches() -> None:
    vocab = RelationalVocab.build()
    assert vocab.size == 55
    assert vocab.pad_id == 0
    sample_toks = ["<bos>", "e0", "has", "red", ".", "e0", "has", "?"]
    assert vocab.decode(vocab.encode(sample_toks)) == sample_toks

    gen = torch.Generator().manual_seed(7)
    x0, y0, m0 = build_binding_training_batch(
        vocab,
        4,
        filler_len=0,
        randomize_filler=False,
        include_inverse_anchors=False,
        include_transitivity=False,
        gen=gen,
    )
    assert x0.shape == y0.shape == m0.shape
    assert int(m0.sum().item()) == 4

    x1, y1, m1 = build_binding_training_batch(
        vocab,
        16,
        filler_len=4,
        randomize_filler=True,
        include_inverse_anchors=True,
        include_transitivity=True,
        gen=gen,
    )
    assert x1.shape == y1.shape == m1.shape
    assert int(m1.sum().item()) == 16


def test_relational_curriculum_counterfactual_suites() -> None:
    vocab = RelationalVocab.build()
    bind_seen = build_counterfactual_binding_suite(
        vocab, num_pairs=4, num_entities=2, filler_len=0, held_out_entities=False, seed=1
    )
    bind_held = build_counterfactual_binding_suite(
        vocab, num_pairs=4, num_entities=4, filler_len=6, held_out_entities=True, seed=2
    )
    assert len(bind_seen) == 4
    assert len(bind_held) == 4
    assert bind_seen[0].target_a == bind_seen[0].foil_b
    assert bind_held[0].target_b == bind_held[0].foil_a

    inv_asym = build_counterfactual_inverse_suite(
        vocab, num_pairs=4, filler_len=2, symmetric=False, held_out_entities=True, seed=3
    )
    inv_sym = build_counterfactual_inverse_suite(
        vocab, num_pairs=4, filler_len=0, symmetric=True, held_out_entities=False, seed=4
    )
    assert inv_asym[0].target_a == inv_asym[0].foil_b
    assert inv_sym[0].target_b == inv_sym[0].foil_a

    trans_fwd = build_counterfactual_transitivity_suite(
        vocab, num_pairs=4, filler_len=2, reverse_query=False, seed=5
    )
    trans_rev = build_counterfactual_transitivity_suite(
        vocab, num_pairs=4, filler_len=0, reverse_query=True, seed=6
    )
    assert trans_fwd[0].target_a != trans_fwd[0].foil_a
    assert trans_rev[0].target_a != trans_rev[0].foil_a

    upd = build_counterfactual_update_suite(vocab, num_pairs=4, filler_len=4, seed=7)
    assert len(upd) == 4
    assert upd[0].target_a == upd[0].foil_b
