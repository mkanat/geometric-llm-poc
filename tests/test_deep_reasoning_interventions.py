"""Tests for trace telemetry, contextual trace equivalence, causal donor swaps, and causality."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from tokenizers import Tokenizer

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.deep_reasoning_interventions import (
    InterventionSpec,
    clone_model_with_overrides,
    collect_trace_telemetry,
    run_causal_donor_interventions,
    run_contextual_branch_trace,
)

if TYPE_CHECKING:
    from aro.train.deep_reasoning_interventions import ControlKind

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _tiny_coexist_model(
    vocab_size: int,
    *,
    use_recursive: bool = True,
    use_boundary: bool = True,
    n_rounds: int = 2,
    n_hops: int = 1,
) -> AROLanguageModel:
    cfg = AROLMConfig(
        vocab_size=vocab_size,
        spatial_dim=4,
        num_channels=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=0,
        max_seq_len=128,
        readout_mode="alg_gap",
        attn_kernel="algebraic",
        gate_mode="algebraic",
        time_ruler_mode="linear",
        use_bipolar_roles=False,
        use_spatial_frame=False,
        use_witness=True,
        witness_heads=2,
        witness_match_channels=4,
        witness_hops=1,
        use_recursive_mediator=use_recursive,
        recursive_channels=8,
        recursive_rounds=n_rounds,
        recursive_hops=n_hops,
        recursive_struct_heads=2,
        recursive_use_addr_pointers=True,
        recursive_learned_boundary=use_boundary,
        recursive_evidence_gate=True,
        recursive_use_contextual_struct=True,
    )
    model = AROLanguageModel(cfg)
    _ = model.eval()
    return model


def test_trace_exact_equivalence_and_causality() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    model = _tiny_coexist_model(tok.get_vocab_size())
    ids = torch.tensor([tok.encode("The dog chased the cat. What did the dog chase?").ids], dtype=torch.long)

    # Exact trace-derived final_pts equivalence to forward_with_workspace & forward_pure_probs
    tr_out = run_contextual_branch_trace(model, ids)
    assert tr_out.struct_points is not None
    logp_fwd = to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)
    assert torch.allclose(logp_fwd.exp(), model.forward_pure_probs(ids), atol=1e-5)
    assert torch.allclose(tr_out.final_pts, model.forward_with_workspace(ids).predicted_points, atol=1e-5)

    # Strict causality: mutating future tokens must not change prefix predictions or round states
    ids_mut = ids.clone()
    prefix_len = int(ids.shape[1]) - 3
    ids_mut[:, prefix_len:] = (ids_mut[:, prefix_len:] + 7) % tok.get_vocab_size()
    tr_a = run_contextual_branch_trace(model, ids)
    tr_b = run_contextual_branch_trace(model, ids_mut)
    assert torch.allclose(tr_a.final_pts[:, :prefix_len], tr_b.final_pts[:, :prefix_len], atol=1e-5)
    for st_a, st_b in zip(tr_a.trace.round_states, tr_b.trace.round_states, strict=True):
        assert torch.allclose(st_a.referent[:, :prefix_len], st_b.referent[:, :prefix_len], atol=1e-5)
        assert torch.allclose(st_a.partner[:, :prefix_len], st_b.partner[:, :prefix_len], atol=1e-5)


def test_clone_overrides_and_flat_only_guard() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    model = _tiny_coexist_model(tok.get_vocab_size())
    c_no_flat = clone_model_with_overrides(model, witness_hops=0, use_contextual_struct=False)
    assert model.cfg.witness_hops == 1
    assert model.cfg.recursive_use_contextual_struct is True
    assert c_no_flat.cfg.witness_hops == 0
    assert c_no_flat.cfg.recursive_use_contextual_struct is False
    c_same = clone_model_with_overrides(model)
    assert c_same.cfg.witness_hops == 1
    assert c_same.cfg.recursive_use_contextual_struct is True

    flat_only = _tiny_coexist_model(tok.get_vocab_size(), use_recursive=False)
    ids = torch.tensor([tok.encode("The dog chased the cat.").ids], dtype=torch.long)
    with pytest.raises(ValueError, match="RecursiveMediatorBranch"):
        _ = run_contextual_branch_trace(flat_only, ids)


def test_collect_trace_telemetry_all_branches() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig("compositional_joins", split="template_transfer", num_groups=1, difficulty=2, seed=5),
        tok,
    )
    exs = suite.groups[0].examples

    model = _tiny_coexist_model(tok.get_vocab_size(), use_boundary=True, n_rounds=2, n_hops=2)
    with pytest.raises(ValueError, match="non-empty"):
        _ = collect_trace_telemetry(model, tok, ())

    t_h2 = collect_trace_telemetry(model, tok, exs, options=RecursiveRunOptions(n_rounds=2, n_hops=2))
    assert t_h2.num_examples == len(exs)
    assert 0.0 <= t_h2.immediate_reversal_mass <= 1.0
    assert 0.0 <= t_h2.boundary_start_prob <= 1.0

    t_h1 = collect_trace_telemetry(model, tok, exs, options=RecursiveRunOptions(n_rounds=2, n_hops=1))
    assert t_h1.immediate_reversal_mass == pytest.approx(0.0)
    t_h0 = collect_trace_telemetry(model, tok, exs, options=RecursiveRunOptions(n_rounds=0, n_hops=0))
    assert t_h0.supporting_clause_mass == pytest.approx(0.0)
    assert t_h0.query_referent_identity_acc == pytest.approx(0.0)

    model_no_bnd = _tiny_coexist_model(tok.get_vocab_size(), use_boundary=False, n_rounds=1, n_hops=1)
    ex_mod = replace(
        exs[0],
        supporting_token_spans=(),
        fact_prefix_tokens=9999,
        world=replace(exs[0].world, query=replace(exs[0].world.query, start_entity="two words")),
    )
    t_nb = collect_trace_telemetry(model_no_bnd, tok, (ex_mod,))
    assert t_nb.boundary_start_prob == pytest.approx(0.0)
    assert t_nb.supporting_clause_mass == pytest.approx(0.0)
    assert t_nb.query_referent_identity_acc == pytest.approx(0.0)

    t_oob = collect_trace_telemetry(model, tok, (ex_mod,))
    assert t_oob.boundary_start_prob == pytest.approx(0.0)


def test_causal_donor_interventions_and_all_negative_controls() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    model = _tiny_coexist_model(tok.get_vocab_size(), n_rounds=2, n_hops=1)
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            "distributed_composition",
            split="template_transfer",
            num_groups=2,
            difficulty=2,
            target_length=80,
            seed=9,
        ),
        tok,
    )

    with pytest.raises(ValueError, match="RecursiveMediatorBranch"):
        _ = run_causal_donor_interventions(
            _tiny_coexist_model(tok.get_vocab_size(), use_recursive=False),
            tok,
            suite.groups,
            InterventionSpec("counterfactual_donor", 0, "all_points", "supporting"),
        )

    # Guarantee one group has m_base > 0 and one has m_base <= 0 by pairing g0 with a foil-flipped copy of g0
    g0 = suite.groups[0]
    g0_e0 = g0.examples[0]
    groups = (
        g0,
        replace(
            g0,
            group_id="g0_flipped",
            examples=(
                replace(g0_e0, correct_token_id=g0_e0.foil_token_id, foil_token_id=g0_e0.correct_token_id),
                *g0.examples[1:],
            ),
        ),
    )

    self_res = run_causal_donor_interventions(
        model, tok, groups, InterventionSpec("self_swap", 0, "all_points", "supporting")
    )
    assert self_res.n_total == 2
    assert self_res.mean_donor_margin_shift == pytest.approx(0.0, abs=1e-5)

    controls: tuple[tuple[ControlKind, str, str], ...] = (
        ("counterfactual_donor", "referent_partner", "supporting"),
        ("counterfactual_donor", "all_points", "intermediate"),
        ("counterfactual_donor", "referent", "query"),
        ("irrelevant_clause", "all_points", "supporting"),
        ("same_answer_donor", "all_points", "supporting"),
        ("unrelated_matched_role", "all_points", "supporting"),
        ("unrelated_matched_span", "all_points", "supporting"),
        ("unrelated_matched_span", "all_points", "intermediate"),
    )
    for ck, fields_name, target in controls:
        t_lit = "supporting" if target == "supporting" else ("intermediate" if target == "intermediate" else "query")
        res = run_causal_donor_interventions(model, tok, groups, InterventionSpec(ck, 0, fields_name, t_lit))
        assert 0.0 <= res.unconditional_flip_rate <= 1.0
        assert 0.0 <= res.conditional_flip_rate_given_correct <= 1.0

    # Exercise matched-span fallback branches (same length but different span; and length mismatch fallback)
    g1_diff_span = replace(
        g0,
        group_id="g1_diff_span",
        examples=(
            replace(g0_e0, supporting_token_spans=((0, 1),), intermediate_token_spans=((0, 1),)),
            *g0.examples[1:],
        ),
    )
    g1_diff_len = replace(
        g0,
        group_id="g1_diff_len",
        examples=tuple(replace(e, total_tokens=e.total_tokens + 99) for e in g0.examples),
    )
    _ = run_causal_donor_interventions(
        model,
        tok,
        (g0, replace(g1_diff_span, examples=(g1_diff_span.examples[0],))),
        InterventionSpec("unrelated_matched_span", 0, "all_points", "supporting"),
    )
    _ = run_causal_donor_interventions(
        model,
        tok,
        (g0, g1_diff_len),
        InterventionSpec("unrelated_matched_span", 0, "all_points", "supporting"),
    )


def test_causal_donor_skip_branches() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    model = _tiny_coexist_model(tok.get_vocab_size(), n_rounds=2, n_hops=1)
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig("distributed_composition", split="template_transfer", num_groups=1, difficulty=2, target_length=80, seed=9),
        tok,
    )
    g0 = suite.groups[0]
    assert (
        run_causal_donor_interventions(model, tok, (g0,), InterventionSpec("self_swap", 9, "all_points", "supporting")).n_total
        == 0
    )
    g_no_span = replace(g0, examples=(replace(g0.examples[0], intermediate_token_spans=()), g0.examples[1]))
    assert (
        run_causal_donor_interventions(
            model, tok, (g_no_span,), InterventionSpec("self_swap", 0, "all_points", "intermediate")
        ).n_total
        == 0
    )
    g_len_mismatch = replace(
        g0,
        examples=(g0.examples[0], replace(g0.examples[1], prompt=g0.examples[1].prompt + " extra words here")),
    )
    assert (
        run_causal_donor_interventions(
            model, tok, (g_len_mismatch,), InterventionSpec("unrelated_matched_role", 0, "all_points", "supporting")
        ).n_total
        == 0
    )
