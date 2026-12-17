"""Tests for two-geometry `(E, S, R, D)` + occurrence-address `RecursiveMediatorAROLM`."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

import pytest
import torch
from torch.nn import functional as fn

from aro.cli import load_lm_checkpoint
from aro.geometry import (
    alg_gap_weights,
    cached_valid_past_mask,
    pairwise_point_dist_sq,
    random_orthogonal,
    safe_div,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.qualify import audit_pure_forward_ops
from aro.recursive_mediator import (
    RecursiveMediatorAROLM,
    RecursiveMediatorBranch,
    RecursiveMediatorConfig,
    RecursiveRunOptions,
    SwapIntervention,
    exact_pairwise_point_dist_sq,
    exact_weighted_dispersion,
)

if TYPE_CHECKING:
    from pathlib import Path


def _assert_simplex_invariants(u_fin: torch.Tensor, p_fin: torch.Tensor, vp_fin: torch.Tensor) -> None:
    assert torch.allclose(u_fin.sum(dim=-1), torch.ones_like(u_fin.sum(dim=-1)), atol=1e-12)
    assert float(u_fin.min().item()) >= -1e-15
    assert float(torch.triu(u_fin, diagonal=1).abs().max().item()) < 1e-15
    assert float(torch.triu(p_fin, diagonal=0).abs().max().item()) < 1e-15
    assert torch.allclose(p_fin.sum(dim=-1), vp_fin, atol=1e-12)


def _check_dim_invariances(dim: int) -> None:
    anon_ids = (2, 3, 4, 5)
    seed_all(100 + dim)
    cfg = RecursiveMediatorConfig(
        vocab_size=16,
        num_channels=8,
        spatial_dim=dim,
        n_construct_rounds=3,
        n_witness_hops=2,
        n_struct_heads=2,
        match_channels=4,
        gate_channels=4,
        sphere_vocab=True,
        anon_token_ids=() if dim == 5 else anon_ids,
        struct_groups=(anon_ids, (6, 7)) if dim == 5 else (),
        wh_token_ids=(12, 13),
        use_addr_pointers=True,
    )
    model = RecursiveMediatorAROLM(cfg).double()
    _ = model.eval()
    ids = torch.tensor([[1, 2, 6, 3, 7, 12, 6, 3, 14, 15], [1, 4, 7, 5, 6, 13, 4, 7, 14, 15]], dtype=torch.long)

    # 1. Exact Sim(N) invariance under independent similarity transforms on X and Z clouds
    rot_x = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    rot_z = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
    opts = RecursiveRunOptions(n_rounds=5, n_hops=3)
    with torch.no_grad():
        p_base = model.forward_pure_probs(ids, options=opts)
        p_sim = model.forward_pure_probs(
            ids,
            emb_override=(model.token_emb * 13.0) @ rot_x.T + torch.randn((1, 1, dim), dtype=torch.float64) * 25.0,
            struct_emb_override=(model.struct_emb * 7.0) @ rot_z.T
            + torch.randn((1, 1, dim), dtype=torch.float64) * 19.0,
            options=opts,
        )
        assert float((p_base - p_sim).abs().max().item()) < 1e-12
        assert torch.allclose(p_base.sum(dim=-1), torch.ones_like(p_base.sum(dim=-1)), atol=1e-12)

        # 2. Exact zero structural renaming error under arbitrary entity point reassignment
        _, _, _, states_orig = model.forward_with_states(ids, options=RecursiveRunOptions(n_rounds=4))
        emb_renamed = model.token_emb.clone()
        emb_renamed[list(anon_ids)] = torch.randn((len(anon_ids), 8, dim), dtype=torch.float64)
        _, _, _, states_ren = model.forward_with_states(
            ids, emb_override=emb_renamed, options=RecursiveRunOptions(n_rounds=4)
        )
        assert torch.equal(states_orig[-1].description, states_ren[-1].description)
        assert torch.equal(states_orig[-1].active_addr, states_ren[-1].active_addr)
        assert torch.equal(states_orig[-1].parent_addr, states_ren[-1].parent_addr)
        _assert_simplex_invariants(
            states_orig[-1].active_addr, states_orig[-1].parent_addr, states_orig[-1].parent_valid
        )

        # 3. Strict sec. 10 causality: mutating tokens after pos 4 leaves outputs <= 4 identical
        ids_mut = ids.clone()
        ids_mut[:, 5:] = (ids_mut[:, 5:] + 3) % 16
        p_mut = model.forward_pure_probs(ids_mut, options=opts)
        assert float((p_base[:, :5] - p_mut[:, :5]).abs().max().item()) < 1e-13


def test_recursive_mediator_sim_invariance_renaming_invariance_and_causality() -> None:
    """Verify exact float64 Sim(N) invariance (N=5, N=8), exact entity-renaming invariance, and causality."""
    for dim in (5, 8):
        _check_dim_invariances(dim)


def test_recursive_mediator_ablation_branches_and_parent_swap() -> None:
    """Exercise all ablation toggles, partial parent-address swap, and invalid channel config."""
    seed_all(7)
    cfg_alt = RecursiveMediatorConfig(
        vocab_size=14,
        num_channels=8,
        spatial_dim=6,
        n_construct_rounds=2,
        n_witness_hops=2,
        n_struct_heads=2,
        match_channels=4,
        gate_channels=4,
        recency_tiebreak=0.0,
        sphere_vocab=False,
        freeze_identity_emb=False,
        anon_token_ids=(),
        wh_token_ids=(),
        use_addr_pointers=False,
        use_displacement_transport=True,
        allow_null_hop0=True,
    )
    model_alt = RecursiveMediatorAROLM(cfg_alt)
    ids_a = torch.randint(0, 14, (2, 8))
    ids_b = torch.randint(0, 14, (2, 8))
    probs_alt = model_alt.forward_pure_probs(ids_a)
    assert probs_alt.shape == (2, 8, 14)

    with torch.no_grad():
        _, _, _, states_b = model_alt.forward_with_states(
            ids_b, options=RecursiveRunOptions(n_rounds=2, recursive_access=False)
        )
        mask = torch.zeros((2, 8), dtype=torch.bool)
        mask[:, :3] = True
        # Full swap
        p_full = model_alt.forward_pure_probs(
            ids_a,
            options=RecursiveRunOptions(
                n_rounds=2,
                swap=SwapIntervention(round_index=0, donor_state=states_b[0], position_mask=mask),
            ),
        )
        # Parent-address-only swap (leaves referent/partner/relation/description untouched)
        p_parent = model_alt.forward_pure_probs(
            ids_a,
            options=RecursiveRunOptions(
                n_rounds=2,
                swap=SwapIntervention(
                    round_index=1,
                    donor_state=states_b[1],
                    position_mask=mask,
                    fields=("parent_addr", "parent_valid"),
                ),
            ),
        )
        assert torch.isfinite(p_full).all()
        assert torch.isfinite(p_parent).all()

    with pytest.raises(ValueError, match="divisible"):
        _ = RecursiveMediatorAROLM(RecursiveMediatorConfig(vocab_size=14, num_channels=10, n_struct_heads=4))

    # Exact tiny-scale homogeneity and explicit zero-scale degenerate handling in cloud_stats
    tiny = torch.randn((8, 4, 3), dtype=torch.float64) * 1e-9
    _, s_tiny = RecursiveMediatorAROLM.cloud_stats(tiny)
    _, s_unit = RecursiveMediatorAROLM.cloud_stats(tiny * 1e9)
    assert abs(float((s_tiny * 1e9 - s_unit).item())) < 1e-12
    _, s_zero = RecursiveMediatorAROLM.cloud_stats(torch.ones((8, 4, 3), dtype=torch.float64) * 5.0)
    assert abs(float(s_zero.item()) - 1.0) < 1e-12


def _make_branch_fixture() -> tuple[RecursiveMediatorBranch, torch.Tensor, torch.Tensor]:
    seed_all(19)
    cfg = RecursiveMediatorConfig(
        vocab_size=20,
        num_channels=8,
        spatial_dim=5,
        n_construct_rounds=2,
        n_witness_hops=2,
        n_struct_heads=2,
        match_channels=4,
        gate_channels=4,
        use_addr_pointers=True,
        allow_null_hop0=True,
    )
    branch = RecursiveMediatorBranch(16, cfg).double()
    _ = branch.eval()
    return branch, torch.randn((20, 16, 5), dtype=torch.float64), torch.randint(0, 20, (2, 7))


def test_recursive_mediator_branch_sim_equivariance() -> None:
    """Verify full-channel identity `RecursiveMediatorBranch` preserves float64 Sim(N) equivariance."""
    branch, emb, ids = _make_branch_fixture()
    rot = random_orthogonal(5, include_reflection=True, dtype=torch.float64)
    trans = torch.randn((1, 1, 5), dtype=torch.float64) * 15.0
    emb_sim = (emb * 7.5) @ rot.T + trans

    with torch.no_grad():
        pred_base, conf_base, states_base = branch.forward_branch(ids, emb, *RecursiveMediatorAROLM.cloud_stats(emb))
        pred_sim, conf_sim, _ = branch.forward_branch(ids, emb_sim, *RecursiveMediatorAROLM.cloud_stats(emb_sim))
        assert pred_base.shape == (2, 7, 16, 5)
        assert states_base[-1].referent.shape == (2, 7, 16, 5)
        assert states_base[-1].description.shape == (2, 7, 8, 5)
        assert float((pred_sim - ((pred_base * 7.5) @ rot.T + trans.unsqueeze(1))).abs().max().item()) < 1e-11
        assert float((conf_sim - conf_base).abs().max().item()) < 1e-12
        assert float(conf_base.min().item()) >= -1e-15
        assert float(conf_base.max().item()) <= 1.0 + 1e-15


def test_recursive_mediator_branch_causality_and_swap() -> None:
    """Verify strict causality, `recursive_access=False`, and `SwapIntervention` on `RecursiveMediatorBranch`."""
    branch, emb, ids = _make_branch_fixture()
    ids_mut = ids.clone()
    ids_mut[:, 4:] = (ids_mut[:, 4:] + 5) % 20
    with torch.no_grad():
        mu_v, scale_v = RecursiveMediatorAROLM.cloud_stats(emb)
        pred_base, _, _ = branch.forward_branch(ids, emb, mu_v, scale_v)
        pred_mut, _, _ = branch.forward_branch(ids_mut, emb, mu_v, scale_v)
        assert float((pred_base[:, :4] - pred_mut[:, :4]).abs().max().item()) < 1e-12

        _, _, states_mut = branch.forward_branch(
            ids_mut, emb, mu_v, scale_v, options=RecursiveRunOptions(n_rounds=2, recursive_access=False)
        )
        mask = torch.zeros((2, 7), dtype=torch.bool)
        mask[:, :2] = True
        pred_swap, conf_swap, _ = branch.forward_branch(
            ids,
            emb,
            mu_v,
            scale_v,
            options=RecursiveRunOptions(
                n_rounds=2,
                n_hops=1,
                swap=SwapIntervention(round_index=0, donor_state=states_mut[0], position_mask=mask),
            ),
        )
        assert torch.isfinite(pred_swap).all()
        assert torch.isfinite(conf_swap).all()


def _forbid_transcendental(*_args: object, **_kwargs: object) -> None:
    msg = "Forbidden transcendental op called in pure-geometry forward pass"
    raise AssertionError(msg)


def _pure_recursive_lm_cfg(
    vocab_size: int,
    *,
    dim: int = 6,
    coexist_witness: bool = False,
    selective: bool = False,
) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=vocab_size,
        max_seq_len=32,
        num_channels=16,
        spatial_dim=dim,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=True,
        use_spatial_frame=False,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_witness=coexist_witness,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=6,
        witness_window=3,
        use_recursive_mediator=True,
        recursive_rounds=2,
        recursive_hops=2,
        recursive_channels=8,
        recursive_struct_heads=2,
        recursive_use_addr_pointers=not selective,
        recursive_learned_boundary=selective,
        recursive_evidence_gate=selective,
        recursive_use_contextual_struct=selective,
    )


def test_aro_lm_with_recursive_mediator_sim_causality_swap_and_zero_transcendentals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full `AROLanguageModel(use_recursive_mediator=True)` Sim(N), causality, swap, and pure ops."""
    seed_all(51)
    dim = 6
    model = AROLanguageModel(_pure_recursive_lm_cfg(32, dim=dim)).double()
    _ = model.eval()
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)

    for op_name in ("exp", "log", "log1p", "sigmoid", "tanh", "sin", "cos"):
        monkeypatch.setattr(torch, op_name, _forbid_transcendental)
    for fn_name in ("softmax", "log_softmax"):
        monkeypatch.setattr(fn, fn_name, _forbid_transcendental)

    with torch.no_grad():
        probs = model.forward_pure_probs(ids)
        ws = model.forward_with_workspace(ids, include_log_probs=False)
        assert ws.recursive_states is not None
        assert len(ws.recursive_states) == 2
        assert float((ws.probs - probs).abs().max().item()) < 1e-13
        assert float((probs.sum(dim=-1) - 1.0).abs().max().item()) < 1e-13

        rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
        shift = torch.randn((1, 1, dim), dtype=torch.float64) * 35.0
        emb_t = (model.token_emb * 19.0) @ rot.T + shift
        assert float((model.forward_pure_probs(ids, emb_override=emb_t) - probs).abs().max().item()) < 1e-11

        ids_fut = ids.clone()
        ids_fut[(0, 4)] = 22
        ids_fut[(0, 5)] = 23
        assert float((model.forward_pure_probs(ids_fut)[:, :4] - probs[:, :4]).abs().max().item()) < 1e-13

        ws_donor = model.forward_with_workspace(ids_fut, include_log_probs=False)
        assert ws_donor.recursive_states is not None
        mask = torch.zeros((1, 6), dtype=torch.bool)
        mask[:, :2] = True
        p_swap = model.forward_pure_probs(
            ids,
            recursive_options=RecursiveRunOptions(
                swap=SwapIntervention(round_index=0, donor_state=ws_donor.recursive_states[0], position_mask=mask)
            ),
        )
        assert torch.isfinite(p_swap).all()


def test_aro_lm_recursive_mediator_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Verify `load_lm_checkpoint` round-trips all `recursive_*` config fields cleanly."""
    seed_all(53)
    cfg = _pure_recursive_lm_cfg(32, dim=6, coexist_witness=True, selective=True)
    model = AROLanguageModel(cfg)
    _ = model.eval()
    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)

    ckpt = tmp_path / "rec_aro.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.use_witness
    assert loaded.cfg.use_recursive_mediator
    assert loaded.cfg.recursive_learned_boundary
    assert loaded.cfg.recursive_evidence_gate
    assert loaded.cfg.recursive_use_contextual_struct
    assert loaded.recursive_branch is not None
    assert float((loaded.forward_pure_probs(ids) - model.forward_pure_probs(ids)).abs().max().item()) < 1e-6


def test_coexisting_flat_and_selective_recursive_sim_causality_and_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Codex Changes A-E: coexisting Flat + contextual/boundary/evidence Recursive Sim(N) & causality."""
    seed_all(61)
    dim = 5
    cfg = _pure_recursive_lm_cfg(28, dim=dim, coexist_witness=True, selective=True)
    model = AROLanguageModel(cfg).double()
    _ = model.eval()
    assert model.recursive_branch is not None
    ids = torch.tensor([[3, 6, 11, 2, 9, 14]], dtype=torch.long)

    for op_name in ("exp", "log", "log1p", "sigmoid", "tanh", "sin", "cos"):
        monkeypatch.setattr(torch, op_name, _forbid_transcendental)
    for fn_name in ("softmax", "log_softmax"):
        monkeypatch.setattr(fn, fn_name, _forbid_transcendental)

    with torch.no_grad():
        probs = model.forward_pure_probs(ids)
        ws = model.forward_with_workspace(ids, include_log_probs=False)
        assert float((ws.probs - probs).abs().max().item()) < 1e-13

        rot = random_orthogonal(dim, include_reflection=True, dtype=torch.float64)
        shift = torch.randn((1, 1, dim), dtype=torch.float64) * 20.0
        emb_t = (model.token_emb * 11.0) @ rot.T + shift
        assert float((model.forward_pure_probs(ids, emb_override=emb_t) - probs).abs().max().item()) < 1e-11

        # Exact suffix-append causality
        ids_ext = torch.cat([ids, torch.tensor([[4, 10, 17, 21]], dtype=torch.long)], dim=1)
        assert float((model.forward_pure_probs(ids_ext)[:, : ids.shape[1]] - probs).abs().max().item()) < 1e-13

        # Observable trace for boundary supervision, dispersion, and renaming consistency
        tr = model.recursive_branch.forward_branch_with_trace(
            ids, model.token_emb, *RecursiveMediatorAROLM.cloud_stats(model.token_emb)
        )
        assert len(tr.round_traces) == 2
        assert len(tr.hop_traces) == 2
        assert tr.hop_traces[0].boundary_probs is not None
        assert torch.allclose(tr.hop_traces[0].boundary_probs.sum(dim=-1), torch.ones((1, 6), dtype=torch.float64), atol=1e-12)
        assert float(tr.hop_traces[0].dispersion.min().item()) >= -1e-15
        assert float(tr.match_conf[(0, 0)].item()) < 1e-4


def test_adaptive_halt_sim_invariance_zero_transcendentals_and_checkpoint_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify J5 pure-algebraic affine adaptive halting: Sim(N), zero transcendentals, causality, checkpoint."""
    seed_all(67)
    base_cfg = _pure_recursive_lm_cfg(28, dim=5, coexist_witness=True, selective=True)
    cfg = replace(base_cfg, recursive_hops=3, recursive_adaptive_halt=True)
    model = AROLanguageModel(cfg).double()
    _ = model.eval()
    assert model.recursive_branch is not None
    assert model.recursive_branch.adaptive_halt is not None
    ids = torch.tensor([[3, 6, 11, 2, 9, 14]], dtype=torch.long)

    for op_name in ("exp", "log", "log1p", "sigmoid", "tanh", "sin", "cos"):
        monkeypatch.setattr(torch, op_name, _forbid_transcendental)
    for fn_name in ("softmax", "log_softmax", "silu"):
        monkeypatch.setattr(fn, fn_name, _forbid_transcendental)

    with torch.no_grad():
        probs = model.forward_pure_probs(ids)
        tr = model.trace_recursive_branch(ids)[0]
        assert tr.halt_weights is not None
        assert tr.halt_weights.shape == (1, 6, 3)
        assert float((tr.halt_weights.sum(dim=-1) - 1.0).abs().max().item()) < 1e-13
        assert float(tr.halt_weights.min().item()) >= -1e-15

        # Exact Sim(N) invariance of probabilities AND halting weights
        emb_t = (
            (model.token_emb * 13.0) @ random_orthogonal(5, include_reflection=True, dtype=torch.float64).T
            + torch.randn((1, 1, 5), dtype=torch.float64) * 25.0
        )
        assert float((model.forward_pure_probs(ids, emb_override=emb_t) - probs).abs().max().item()) < 1e-10
        tr_t = model.recursive_branch.forward_branch_with_trace(
            ids, emb_t, *RecursiveMediatorAROLM.cloud_stats(emb_t)
        )
        tr_0 = model.recursive_branch.forward_branch_with_trace(
            ids, model.token_emb, *RecursiveMediatorAROLM.cloud_stats(model.token_emb)
        )
        assert tr_t.halt_weights is not None
        assert tr_0.halt_weights is not None
        assert float((tr_t.halt_weights - tr_0.halt_weights).abs().max().item()) < 1e-11

        # Exact suffix-append causality & zero-hop fallback (`halt_weights=None`)
        ids_ext = torch.cat([ids, torch.tensor([[4, 10, 17]], dtype=torch.long)], dim=1)
        assert float((model.forward_pure_probs(ids_ext)[:, :6] - probs).abs().max().item()) < 1e-13
        assert model.trace_recursive_branch(ids, recursive_options=RecursiveRunOptions(n_hops=0))[0].halt_weights is None

    ckpt = tmp_path / "j5_halt.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": model.state_dict()}, ckpt)
    loaded, kind = load_lm_checkpoint(ckpt)
    assert kind == "aro"
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.cfg.recursive_adaptive_halt is True
    assert float((loaded.forward_pure_probs(ids) - probs).abs().max().item()) < 1e-13


def test_recursive_branch_compile_core_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `compile_recursive_core()` compiles all 4 hot regions with exact parity."""
    seed_all(59)
    cfg = _pure_recursive_lm_cfg(32, dim=6, coexist_witness=True, selective=True)
    m_e = AROLanguageModel(cfg).eval()
    seed_all(59)
    m_c = AROLanguageModel(cfg).eval()
    assert m_e.recursive_branch is not None
    assert m_c.recursive_branch is not None

    compiled_count = [0]

    def _passthrough_compile(fn_obj: object) -> object:
        compiled_count[0] += 1
        return fn_obj

    monkeypatch.setattr(torch, "compile", _passthrough_compile)
    m_c.recursive_branch.compile_recursive_core()
    assert compiled_count[0] == 4

    ids = torch.tensor([[2, 5, 9, 1, 14, 7]], dtype=torch.long)
    with torch.no_grad():
        p_e = m_e.forward_pure_probs(ids)
        p_c = m_c.forward_pure_probs(ids)
        assert float((p_e - p_c).abs().max().item()) < 1e-6
        tr_e = m_e.trace_recursive_branch(ids)[0]
        tr_c = m_c.trace_recursive_branch(ids)[0]
        assert float((tr_e.pred_pts - tr_c.pred_pts).abs().max().item()) < 1e-6

    # Adaptive halting compiles the 5th hot region and matches eager in training mode.
    cfg_j5 = replace(cfg, recursive_hops=3, recursive_use_addr_pointers=True, recursive_adaptive_halt=True)
    seed_all(71)
    m_j5_e = AROLanguageModel(cfg_j5).train()
    seed_all(71)
    m_j5_c = AROLanguageModel(cfg_j5).train()
    assert m_j5_c.recursive_branch is not None
    compiled_count[0] = 0
    m_j5_c.recursive_branch.compile_recursive_core()
    assert compiled_count[0] == 5
    with torch.no_grad():
        assert float((m_j5_e.forward_pure_probs(ids) - m_j5_c.forward_pure_probs(ids)).abs().max().item()) < 1e-6


def test_packed_recursive_grad_flow_and_disconnection() -> None:
    """Verify packed 2D/3D gate gradient flow and exact `None` grads for disconnected ablations."""
    ids = torch.tensor([[2, 5, 9, 1, 14, 7], [3, 8, 12, 4, 15, 6]], dtype=torch.long)
    seed_all(73)
    cfg_full = replace(
        _pure_recursive_lm_cfg(24, dim=6, coexist_witness=True, selective=True),
        recursive_hops=3,
        recursive_use_addr_pointers=True,
        recursive_adaptive_halt=True,
        recursive_use_relation_match=True,
    )
    m_full = AROLanguageModel(cfg_full).double()
    assert m_full.recursive_branch is not None
    mu_f, sc_f = RecursiveMediatorAROLM.cloud_stats(m_full.token_emb)
    tr_full = m_full.recursive_branch.forward_branch_with_trace(ids, m_full.token_emb, mu_f, sc_f)
    assert tr_full.halt_weights is not None
    _assert_simplex_invariants(
        tr_full.round_states[-1].active_addr,
        tr_full.round_states[-1].parent_addr,
        tr_full.round_states[-1].parent_valid,
    )
    backward_loss((tr_full.pred_pts**2).mean() + (tr_full.match_conf**2).mean() + (tr_full.halt_weights**2).mean())
    for name, param in m_full.recursive_branch.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Expected grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Nonfinite grad for {name}"

    seed_all(79)
    m_norel = AROLanguageModel(replace(cfg_full, recursive_use_relation_match=False)).double()
    assert m_norel.recursive_branch is not None
    mu_n, sc_n = RecursiveMediatorAROLM.cloud_stats(m_norel.token_emb)
    tr_norel = m_norel.recursive_branch.forward_branch_with_trace(
        ids, m_norel.token_emb, mu_n, sc_n, options=RecursiveRunOptions(recursive_access=False)
    )
    backward_loss((tr_norel.pred_pts**2).mean() + (tr_norel.match_conf**2).mean())
    assert m_norel.recursive_branch.constructor.sel_r.w_z.grad is None
    assert m_norel.recursive_branch.constructor.sel_p is not None
    assert m_norel.recursive_branch.constructor.sel_p.w_z.grad is None

    # Codex Stage 4c regression check: at `n_rounds=1`, all 8 `sel_u`/`sel_p` projection params
    # must stay `None` (exact match to unpacked graph; zero spurious AdamW weight-decay updates).
    seed_all(81)
    m_r1 = AROLanguageModel(replace(cfg_full, recursive_rounds=1)).double()
    assert m_r1.recursive_branch is not None
    mu_1, sc_1 = RecursiveMediatorAROLM.cloud_stats(m_r1.token_emb)
    tr_r1 = m_r1.recursive_branch.forward_branch_with_trace(ids, m_r1.token_emb, mu_1, sc_1)
    backward_loss((tr_r1.pred_pts**2).mean() + (tr_r1.match_conf**2).mean())
    for gate_mod in (m_r1.recursive_branch.constructor.sel_u, m_r1.recursive_branch.constructor.sel_p):
        assert gate_mod is not None
        for pname, pval in gate_mod.named_parameters():
            assert pval.grad is None, f"Expected None grad for {pname} at n_rounds=1"


def test_evidence_write_gate_decompose_matches_precomputed_trig() -> None:
    """Verify `decompose_write_gate` and `write_gate_from_trig` agree to FP64 machine precision."""
    seed_all(83)
    cfg = replace(
        _pure_recursive_lm_cfg(24, dim=6, coexist_witness=True, selective=True),
        recursive_hops=2,
        recursive_use_addr_pointers=True,
    )
    model = AROLanguageModel(cfg).double()
    assert model.recursive_branch is not None
    ev_gate = model.recursive_branch.witness.evidence_gate
    assert ev_gate is not None
    z_c = torch.randn((2, 6, cfg.recursive_channels, 6), dtype=torch.float64)
    d_c = torch.randn((2, 6, cfg.recursive_channels, 6), dtype=torch.float64)
    g_norm = torch.tensor(2.5, dtype=torch.float64)
    d_star = torch.full((2, 6), 0.3, dtype=torch.float64)
    u_disp = torch.full((2, 6), 0.1, dtype=torch.float64)
    with torch.no_grad():
        _, _, trig_pen, _, _, g_decomp = ev_gate.decompose_write_gate(z_c, d_c, g_norm, d_star, u_disp)
        g_fast = ev_gate.write_gate_from_trig(trig_pen, d_star, u_disp)
        assert float((g_decomp - g_fast).abs().max().item()) < 1e-13


def _scaled_exact_disp(
    alpha: torch.Tensor, values: torch.Tensor, y_out: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return safe_div(exact_weighted_dispersion(alpha, values, y_out), scale**2)


def test_exact_endpoint_dispersion_gradcheck_and_fp64_parity() -> None:
    """Verify multi-chunk exact dispersion `gradcheck`, `safe_div` scale grads, and FP64 identity."""
    seed_all(89)
    seq_len = 20  # Exceeds chunk size (16) to exercise multi-chunk forward & backward
    a_raw = torch.softmax(torch.randn((2, seq_len, seq_len), dtype=torch.float64), dim=-1).requires_grad_()
    v_raw = torch.randn((2, seq_len, 16), dtype=torch.float64, requires_grad=True)
    y_raw = torch.randn((2, seq_len, 16), dtype=torch.float64, requires_grad=True)
    sc_raw = torch.tensor(1.75, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(_scaled_exact_disp, (a_raw, v_raw, y_raw, sc_raw))

    with torch.no_grad():
        y_bary = torch.matmul(a_raw, v_raw)
        u_direct = _scaled_exact_disp(a_raw, v_raw, y_bary, sc_raw)
        mu_x = v_raw.mean(dim=(0, 1), keepdim=True)
        v_sq = ((v_raw - mu_x) ** 2).sum(dim=-1)
        y_sq = ((y_bary - mu_x) ** 2).sum(dim=-1)
        u_legacy = safe_div(((a_raw * v_sq.unsqueeze(-2)).sum(dim=-1) - y_sq).clamp_min(0.0), sc_raw**2)
        assert float((u_direct - u_legacy).abs().max().item()) < 1e-14


def test_exact_endpoint_dispersion_sharp_fp32_and_purity() -> None:
    """Verify adversarial sharp algebraic FP32 accuracy and strict FP32 op purity."""
    seed_all(91)
    v64 = torch.randn((2, 32, 512), dtype=torch.float64) * 2.0
    d2_64 = torch.rand((2, 1, 32, 32), dtype=torch.float64) * 0.5 + 0.5
    d2_64[:, :, :, 0] = 0.0
    _ = d2_64.requires_grad_()
    mask_adv = cached_valid_past_mask(32, v64.device)
    sc64 = torch.tensor(float(v64.std().item()), dtype=torch.float64)

    a64 = alg_gap_weights(d2_64, torch.tensor(25.0, dtype=torch.float64), log2_power=4, mask=mask_adv).squeeze(1)
    u64 = _scaled_exact_disp(a64, v64, torch.matmul(a64, v64), sc64)
    backward_loss(u64[:, 2:].sum())

    d2_32 = d2_64.detach().float().requires_grad_()
    a32 = alg_gap_weights(d2_32, torch.tensor(25.0, dtype=torch.float32), log2_power=4, mask=mask_adv).squeeze(1)
    v32, sc32 = v64.detach().float(), sc64.detach().float()
    y32 = torch.matmul(a32, v32)
    _, op_rep = audit_pure_forward_ops(
        lambda: _scaled_exact_disp(a32.detach(), v32, y32.detach(), sc32), expected_dtype=torch.float32
    )
    assert op_rep.transcendental_ops == ()
    assert op_rep.unexpected_dtypes == ()
    u32 = _scaled_exact_disp(a32, v32, y32, sc32)
    backward_loss(u32[:, 2:].sum())
    assert float(u32[:, 2:].min().item()) > 0.0
    assert float((u32[:, 2:].double() - u64[:, 2:]).abs().max().item()) < 1e-6
    assert d2_32.grad is not None
    assert d2_64.grad is not None
    rel_g = float(((d2_32.grad.double() - d2_64.grad) ** 2).sum().item()) / float((d2_64.grad**2).sum().item())
    assert rel_g**0.5 < 1e-5


def test_displacement_transport_preserves_legacy_dispersion() -> None:
    """Verify displacement-transport ablation retains non-barycentric dispersion semantics."""
    seed_all(93)
    ids = torch.tensor([[2, 5, 9, 1, 14, 7], [3, 8, 12, 4, 15, 6]], dtype=torch.long)
    cfg_disp = RecursiveMediatorConfig(
        vocab_size=16,
        num_channels=4,
        spatial_dim=4,
        n_construct_rounds=2,
        n_witness_hops=2,
        n_struct_heads=2,
        gate_channels=2,
        use_displacement_transport=True,
    )
    branch_disp = RecursiveMediatorBranch(model_channels=4, cfg=cfg_disp).double()
    emb = torch.randn((16, 4, 4), dtype=torch.float64)
    mu_e, sc_e = RecursiveMediatorAROLM.cloud_stats(emb)
    tr = branch_disp.forward_branch_with_trace(ids, emb, mu_e, sc_e)
    assert torch.isfinite(tr.hop_traces[0].dispersion).all()
    assert float(tr.hop_traces[0].dispersion.min().item()) >= 0.0


def test_exact_pairwise_point_dist_sq_gradcheck_purity_and_near_match_fp32() -> None:
    """Verify recursive exact pairwise distance gradcheck, FP64 parity, purity, and near-match FP32 accuracy."""
    seed_all(97)
    q64 = torch.randn((2, 2, 20, 4, 4), dtype=torch.float64, requires_grad=True)
    k64 = torch.randn((2, 2, 20, 4, 4), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(exact_pairwise_point_dist_sq, (q64, k64))
    with torch.no_grad():
        assert float((exact_pairwise_point_dist_sq(q64, k64) - pairwise_point_dist_sq(q64, k64)).abs().max().item()) < 1e-13

    # Adversarial near-exact entity match + large translation offset
    k_adv64 = (torch.randn((2, 1, 24, 8, 64), dtype=torch.float64) * 2.0 + 1000.0).requires_grad_()
    q_adv64 = (k_adv64.detach() + 1e-3 * torch.randn_like(k_adv64)).requires_grad_()
    d_adv64 = exact_pairwise_point_dist_sq(q_adv64, k_adv64)
    backward_loss(d_adv64.sum())

    q_adv32 = q_adv64.detach().float().requires_grad_()
    k_adv32 = k_adv64.detach().float().requires_grad_()
    _, op_rep = audit_pure_forward_ops(
        lambda: exact_pairwise_point_dist_sq(q_adv32.detach(), k_adv32.detach()), expected_dtype=torch.float32
    )
    assert op_rep.transcendental_ops == ()
    assert op_rep.unexpected_dtypes == ()
    d_adv32 = exact_pairwise_point_dist_sq(q_adv32, k_adv32)
    backward_loss(d_adv32.sum())
    assert float(d_adv32.diagonal(dim1=-2, dim2=-1).min().item()) > 0.0
    assert float((d_adv32.diagonal(dim1=-2, dim2=-1).double() - d_adv64.diagonal(dim1=-2, dim2=-1)).abs().max().item()) < 1e-5
    assert q_adv32.grad is not None
    assert q_adv64.grad is not None
    rel_q = float(((q_adv32.grad.double() - q_adv64.grad) ** 2).sum().item()) / float((q_adv64.grad**2).sum().item())
    assert rel_q**0.5 < 1e-4
