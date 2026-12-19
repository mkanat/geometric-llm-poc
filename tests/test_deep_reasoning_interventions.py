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
    NoScorableGroupsError,
    clone_model_with_overrides,
    collect_trace_telemetry,
    run_causal_donor_interventions,
    run_contextual_branch_trace,
)

if TYPE_CHECKING:
    from aro.data.deep_reasoning_oracle import CounterfactualGroup
    from aro.train.deep_reasoning_interventions import ControlKind, InterventionTarget

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _tiny_coexist_model(
    vocab_size: int,
    *,
    use_recursive: bool = True,
    use_boundary: bool = True,
    n_rounds: int = 2,
    n_hops: int = 1,
) -> AROLanguageModel:
    _ = torch.default_generator.manual_seed(0)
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
    ids = torch.tensor(
        [tok.encode("The dog chased the cat. What did the dog chase?").ids],
        dtype=torch.long,
    )

    # Exact trace-derived final_pts equivalence to forward_with_workspace & forward_pure_probs
    tr_out = run_contextual_branch_trace(model, ids)
    assert tr_out.struct_points is not None
    logp_fwd = to_lm_log_probs(
        model.forward(ids), already_log_probs=model.outputs_log_probs
    )
    assert torch.allclose(logp_fwd.exp(), model.forward_pure_probs(ids), atol=1e-5)
    assert torch.allclose(
        tr_out.final_pts, model.forward_with_workspace(ids).predicted_points, atol=1e-5
    )

    # Strict causality: mutating future tokens must not change prefix predictions or round states
    ids_mut = ids.clone()
    prefix_len = int(ids.shape[1]) - 3
    ids_mut[:, prefix_len:] = (ids_mut[:, prefix_len:] + 7) % tok.get_vocab_size()
    tr_a = run_contextual_branch_trace(model, ids)
    tr_b = run_contextual_branch_trace(model, ids_mut)
    assert torch.allclose(
        tr_a.final_pts[:, :prefix_len], tr_b.final_pts[:, :prefix_len], atol=1e-5
    )
    for st_a, st_b in zip(
        tr_a.trace.round_states, tr_b.trace.round_states, strict=True
    ):
        assert torch.allclose(
            st_a.referent[:, :prefix_len], st_b.referent[:, :prefix_len], atol=1e-5
        )
        assert torch.allclose(
            st_a.partner[:, :prefix_len], st_b.partner[:, :prefix_len], atol=1e-5
        )


def test_clone_overrides_are_independent_of_the_original() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    model = _tiny_coexist_model(tok.get_vocab_size())
    ids = torch.tensor([tok.encode("The dog chased the cat.").ids], dtype=torch.long)
    with torch.no_grad():
        ref_out = model.forward(ids)

    c_same = clone_model_with_overrides(model)
    with torch.no_grad():
        torch.testing.assert_close(c_same.forward(ids), ref_out, rtol=0.0, atol=0.0)
        _ = c_same.token_emb.add_(1.0)
        torch.testing.assert_close(model.forward(ids), ref_out, rtol=0.0, atol=0.0)

    c_no_flat = clone_model_with_overrides(
        model, witness_hops=0, use_contextual_struct=False
    )
    assert (
        c_no_flat.cfg.witness_hops,
        c_no_flat.cfg.recursive_use_contextual_struct,
    ) == (0, False)
    assert (model.cfg.witness_hops, model.cfg.recursive_use_contextual_struct) == (
        1,
        True,
    )

    flat_only = _tiny_coexist_model(tok.get_vocab_size(), use_recursive=False)
    with pytest.raises(ValueError, match="RecursiveMediatorBranch"):
        _ = run_contextual_branch_trace(flat_only, ids)


def test_trace_telemetry_degenerate_depths_report_zero() -> None:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            "compositional_joins",
            split="template_transfer",
            num_groups=1,
            difficulty=2,
            seed=5,
        ),
        tok,
    )
    exs = suite.groups[0].examples

    model = _tiny_coexist_model(
        tok.get_vocab_size(), use_boundary=True, n_rounds=2, n_hops=2
    )
    with pytest.raises(ValueError, match="non-empty"):
        _ = collect_trace_telemetry(model, tok, ())

    t_h2 = collect_trace_telemetry(
        model, tok, exs, options=RecursiveRunOptions(n_rounds=2, n_hops=2)
    )
    assert t_h2.num_examples == len(exs)
    assert t_h2.mean_dir_fwd + t_h2.mean_dir_inv == pytest.approx(1.0, abs=1e-5)

    # Immediate reversal needs two hops.
    t_h1 = collect_trace_telemetry(
        model, tok, exs, options=RecursiveRunOptions(n_rounds=2, n_hops=1)
    )
    assert t_h1.immediate_reversal_mass == pytest.approx(0.0)
    # Without rounds or hops there is no trace to attribute mass or referents to.
    t_h0 = collect_trace_telemetry(
        model, tok, exs, options=RecursiveRunOptions(n_rounds=0, n_hops=0)
    )
    assert t_h0.supporting_clause_mass == pytest.approx(0.0)
    assert t_h0.query_referent_identity_acc == pytest.approx(0.0)

    # Multi-token query entities and out-of-range fact boundaries are scored as misses.
    ex_mod = replace(
        exs[0],
        supporting_token_spans=(),
        fact_prefix_tokens=9999,
        world=replace(
            exs[0].world, query=replace(exs[0].world.query, start_entity="two words")
        ),
    )
    model_no_bnd = _tiny_coexist_model(
        tok.get_vocab_size(), use_boundary=False, n_rounds=1, n_hops=1
    )
    t_nb = collect_trace_telemetry(model_no_bnd, tok, (ex_mod,))
    assert t_nb.boundary_start_prob == pytest.approx(0.0)
    assert t_nb.supporting_clause_mass == pytest.approx(0.0)
    assert t_nb.query_referent_identity_acc == pytest.approx(0.0)
    t_oob = collect_trace_telemetry(model, tok, (ex_mod,))
    assert t_oob.boundary_start_prob == pytest.approx(0.0)


@pytest.fixture(scope="module")
def donor_setup() -> tuple[
    Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]
]:
    tok = Tokenizer.from_file(str(_TOKENIZER_PATH))
    model = _tiny_coexist_model(tok.get_vocab_size(), n_rounds=2, n_hops=1)
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            "distributed_composition",
            split="template_transfer",
            num_groups=2,
            difficulty=3,
            target_length=80,
            seed=9,
        ),
        tok,
    )
    return tok, model, suite.groups


def _with_foil_flipped_twin(
    group: CounterfactualGroup,
) -> tuple[CounterfactualGroup, CounterfactualGroup]:
    """Pair `group` with a copy whose first example has its correct and foil answers swapped."""
    e0 = group.examples[0]
    flipped = replace(
        group,
        group_id=f"{group.group_id}_flipped",
        examples=(
            replace(
                e0, correct_token_id=e0.foil_token_id, foil_token_id=e0.correct_token_id
            ),
            *group.examples[1:],
        ),
    )
    return group, flipped


def test_causal_donor_requires_recursive_branch(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
) -> None:
    tok, _, groups = donor_setup
    with pytest.raises(ValueError, match="RecursiveMediatorBranch"):
        _ = run_causal_donor_interventions(
            _tiny_coexist_model(tok.get_vocab_size(), use_recursive=False),
            tok,
            groups,
            InterventionSpec("counterfactual_donor", 0, "all_points", "supporting"),
        )


def test_self_swap_is_a_no_op_and_counterfactual_donor_moves_margin(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
) -> None:
    tok, model, groups = donor_setup
    # One base margin is positive and the other negative.
    self_res = run_causal_donor_interventions(
        model,
        tok,
        _with_foil_flipped_twin(groups[0]),
        InterventionSpec("self_swap", 0, "all_points", "supporting"),
    )
    assert self_res.n_total == 2
    assert self_res.n_base_correct == 1
    assert self_res.mean_donor_margin_shift == pytest.approx(0.0, abs=1e-5)
    assert self_res.unconditional_flip_rate == pytest.approx(0.5)
    assert self_res.conditional_flip_rate_given_correct == pytest.approx(0.0)

    # When no base example is correct (0/0), the conditional flip rate is undefined (None).
    twin = _with_foil_flipped_twin(groups[0])
    wrong_only = next(
        g
        for g in twin
        if run_causal_donor_interventions(
            model, tok, (g,), InterventionSpec("self_swap", 0, "all_points", "supporting")
        ).n_base_correct
        == 0
    )
    res_none = run_causal_donor_interventions(
        model, tok, (wrong_only,), InterventionSpec("self_swap", 0, "all_points", "supporting")
    )
    assert res_none.n_total == 1
    assert res_none.n_base_correct == 0
    assert res_none.conditional_flip_rate_given_correct is None

    cf_res = run_causal_donor_interventions(
        model,
        tok,
        groups,
        InterventionSpec("counterfactual_donor", 0, "all_points", "supporting"),
    )
    assert cf_res.n_total == len(groups)
    assert abs(cf_res.mean_donor_margin_shift) > 1e-5


@pytest.mark.parametrize(
    ("control", "fields_name", "target", "eff_target"),
    [
        ("counterfactual_donor", "referent_partner", "supporting", "supporting"),
        ("counterfactual_donor", "all_points", "intermediate", "intermediate"),
        ("counterfactual_donor", "referent", "query", "query"),
        ("irrelevant_clause", "all_points", "supporting", "irrelevant"),
        ("same_answer_donor", "all_points", "supporting", "supporting"),
        ("unrelated_matched_role", "all_points", "supporting", "irrelevant"),
        ("unrelated_matched_span", "all_points", "supporting", "supporting"),
        ("unrelated_matched_span", "all_points", "intermediate", "intermediate"),
    ],
)
def test_controls_score_every_group_with_antisymmetric_margin_shift(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
    control: ControlKind,
    fields_name: str,
    target: InterventionTarget,
    eff_target: InterventionTarget,
) -> None:
    tok, model, groups = donor_setup
    pair = _with_foil_flipped_twin(groups[0])
    res = run_causal_donor_interventions(
        model, tok, pair, InterventionSpec(control, 0, fields_name, target)
    )
    assert res.position_target == eff_target
    assert res.n_total == 2
    assert res.n_base_correct == 1
    # Swapping correct and foil negates both margins, so the two shifts cancel exactly.
    assert res.mean_donor_margin_shift == pytest.approx(0.0, abs=1e-6)


def test_matched_span_donor_falls_back_when_no_exact_span_match(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
) -> None:
    tok, model, groups = donor_setup
    g0 = groups[0]
    g0_e0 = g0.examples[0]
    spec = InterventionSpec("unrelated_matched_span", 0, "all_points", "supporting")
    # Same declared length but different spans: the length-matched candidate is used.
    diff_span = replace(
        g0,
        group_id="g1_diff_span",
        examples=(
            replace(
                g0_e0,
                supporting_token_spans=((0, 1),),
                intermediate_token_spans=((0, 1),),
            ),
        ),
    )
    assert (
        run_causal_donor_interventions(model, tok, (g0, diff_span), spec).n_total == 2
    )
    # No declared-length match at all: a donor with a target span is aligned instead.
    diff_len = replace(
        g0,
        group_id="g1_diff_len",
        examples=tuple(
            replace(e, total_tokens=e.total_tokens + 99) for e in g0.examples
        ),
    )
    assert run_causal_donor_interventions(model, tok, (g0, diff_len), spec).n_total == 2


def test_unrelated_controls_score_real_variable_length_suites(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
) -> None:
    tok, model, groups = donor_setup
    # The real `donor_setup` groups have distinct token lengths (81 vs 70); unrelated controls
    # must align donor target spans and score every group instead of skipping all of them.
    assert len({len(tok.encode(g.examples[0].prompt).ids) for g in groups}) == len(
        groups
    )
    cases: tuple[tuple[ControlKind, InterventionTarget], ...] = (
        ("unrelated_matched_role", "supporting"),
        ("unrelated_matched_span", "supporting"),
        ("unrelated_matched_span", "intermediate"),
    )
    for control, target in cases:
        res = run_causal_donor_interventions(
            model, tok, groups, InterventionSpec(control, 0, "all_points", target)
        )
        assert res.n_total == len(groups)
        assert abs(res.mean_donor_margin_shift) > 1e-6


def test_causal_donor_raises_when_all_groups_skipped_and_allows_partial_skips(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
) -> None:
    tok, model, groups = donor_setup
    g0 = groups[0]
    # Empty groups tuple.
    with pytest.raises(ValueError, match="skipped all"):
        _ = run_causal_donor_interventions(
            model,
            tok,
            (),
            InterventionSpec("self_swap", 0, "all_points", "supporting"),
        )
    # Round index beyond the trace depth.
    with pytest.raises(ValueError, match="skipped all"):
        _ = run_causal_donor_interventions(
            model,
            tok,
            (g0,),
            InterventionSpec("self_swap", 9, "all_points", "supporting"),
        )
    # Empty target span on all groups raises, while one valid + one empty still scores the valid one.
    g_no_span = replace(
        g0,
        examples=(replace(g0.examples[0], intermediate_token_spans=()), g0.examples[1]),
    )
    with pytest.raises(ValueError, match="skipped all"):
        _ = run_causal_donor_interventions(
            model,
            tok,
            (g_no_span,),
            InterventionSpec("self_swap", 0, "all_points", "intermediate"),
        )
    partial = run_causal_donor_interventions(
        model,
        tok,
        (g0, g_no_span),
        InterventionSpec("self_swap", 0, "all_points", "intermediate"),
    )
    assert partial.n_total == 1
    # In-group counterfactual donor with a different token length cannot be aligned position-by-position.
    g_len_mismatch = replace(
        g0,
        examples=(
            g0.examples[0],
            replace(g0.examples[1], prompt=g0.examples[1].prompt + " extra words here"),
        ),
    )
    with pytest.raises(ValueError, match="skipped all"):
        _ = run_causal_donor_interventions(
            model,
            tok,
            (g_len_mismatch,),
            InterventionSpec("counterfactual_donor", 0, "all_points", "supporting"),
        )


def test_unrelated_control_without_alignable_donor_span_scores_nothing(
    donor_setup: tuple[Tokenizer, AROLanguageModel, tuple[CounterfactualGroup, ...]],
) -> None:
    tok, model, groups = donor_setup
    g0 = groups[0]
    # The only other group has a different length and no supporting span to align against.
    spanless = replace(
        g0,
        group_id="g1_spanless",
        examples=tuple(
            replace(
                e,
                prompt=e.prompt + " extra words here",
                total_tokens=e.total_tokens + 99,
                supporting_token_spans=(),
            )
            for e in g0.examples
        ),
    )
    with pytest.raises(NoScorableGroupsError, match="skipped all 2 groups"):
        _ = run_causal_donor_interventions(
            model,
            tok,
            (g0, spanless),
            InterventionSpec("unrelated_matched_span", 0, "all_points", "supporting"),
        )
