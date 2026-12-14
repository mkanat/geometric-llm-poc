"""Comprehensive unit and error-branch tests for Phase 3 Step 3B and Step 4 reasoning suites."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest
from tokenizers import Tokenizer

import aro.data.phase3_depth as p3d
import aro.data.phase3_overwrite as p4
from aro.data.phase3_depth import (
    DEPTH_TEMPLATES,
    EQUALIZED_BPE_LENGTHS,
    SURFACE_DEPTH_GATE_MAX,
    DepthEdge,
    DepthSuiteConfig,
    audit_depth_surface_shortcuts,
    certify_depth_inventory,
    generate_atomic_syntax_suite,
    generate_equalized_depth_suite,
    generate_sc_multi_suite,
    generate_variable_unrelated_suite,
    solve_unique_shortest_path,
    verify_single_edge_counterfactual,
)
from aro.data.phase3_overwrite import (
    OverwriteConfig,
    OverwriteEvent,
    certify_phase3_overwrite_inventory,
    evaluate_overwrite_shortcuts,
    generate_noop_overwrite_suite,
    generate_overwrite_suite,
    interpret_last_write,
)

_TINY_TOK_PATH = Path(__file__).resolve().parent.parent / "data/scaling_v1/tokenizer_v2_lossless_4096.json"


@dataclass(frozen=True, slots=True)
class _FakeEnc:
    ids: list[int]


@pytest.fixture(scope="module")
def tiny_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TINY_TOK_PATH))


def test_step3b_inventory_oracle_and_error_paths(tiny_tok: Tokenizer) -> None:
    inv = certify_depth_inventory(tiny_tok)
    assert inv.split_overlap_count == 0
    assert inv.role_overlap_count == 0
    assert inv.dev_animals == 8
    assert inv.test_animals == 9

    edges_cycle = (
        DepthEdge("a", "b", 0),
        DepthEdge("b", "a", 0),
        DepthEdge("b", "loc1", 0),
    )
    ans, path = solve_unique_shortest_path(edges_cycle, "a", frozenset({"loc1", "loc2"}))
    assert ans == "loc1"
    assert path == ("a", "b", "loc1")
    assert verify_single_edge_counterfactual(edges_cycle, "a", frozenset({"loc1", "loc2"}), "loc1")
    assert not verify_single_edge_counterfactual(edges_cycle, "a", frozenset({"loc1"}), "loc1")

    edges_fork = (DepthEdge("a", "loc1", 0), DepthEdge("a", "loc2", 0))
    with pytest.raises(ValueError, match="exactly one valid path"):
        solve_unique_shortest_path(edges_fork, "a", frozenset({"loc1", "loc2"}))
    with pytest.raises(ValueError, match="exactly one valid path"):
        solve_unique_shortest_path((DepthEdge("a", "b", 0),), "a", frozenset({"loc1"}))

    spec_cls = getattr(p3d, "_VariantBuildSpec")  # noqa: B009
    render_fn = getattr(p3d, "_render_depth_example")  # noqa: B009

    bad_depth = spec_cls(
        "e0", "g0", "P2", "dev", "train_fixed", 2, 0, 0,
        (DepthEdge("bunny", "store", 0),), (0,), frozenset(), "bunny", "zoo", ("store", "zoo"),
    )
    with pytest.raises(ValueError, match="Expected depth"):
        render_fn(bad_depth, tiny_tok)

    bad_foil = spec_cls(
        "e1", "g0", "P1", "dev", "train_fixed", 1, 0, 0,
        (DepthEdge("bunny", "store", 0),), (0,), frozenset(), "bunny", "store", ("store", "zoo"),
    )
    with pytest.raises(ValueError, match="Invalid foil"):
        render_fn(bad_foil, tiny_tok)

    bad_foil2 = spec_cls(
        "e2", "g0", "P1", "dev", "train_fixed", 1, 0, 0,
        (DepthEdge("bunny", "store", 0),), (0,), frozenset(), "bunny", "zoo", ("store",),
    )
    with pytest.raises(ValueError, match="Invalid foil"):
        render_fn(bad_foil2, tiny_tok)

    edges_short_alt = (
        DepthEdge("bunny", "box", 0),
        DepthEdge("box", "store", 0),
        DepthEdge("bunny", "bag", 1),
    )
    assert verify_single_edge_counterfactual(edges_short_alt, "bunny", frozenset({"store", "zoo"}), "store")


def test_step3b_render_error_branches_and_overlap(tiny_tok: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    spec_cls = getattr(p3d, "_VariantBuildSpec")  # noqa: B009
    render_fn = getattr(p3d, "_render_depth_example")  # noqa: B009

    monkeypatch.setattr(p3d, "DEV_ANIMALS", ("dog", "bunny"))
    with pytest.raises(ValueError, match="lexical overlap"):
        p3d.certify_depth_inventory(tiny_tok)
    monkeypatch.undo()

    monkeypatch.setattr(p3d, "verify_single_edge_counterfactual", lambda *_a, **_k: False)
    sp = spec_cls(
        "e_nocf", "g0", "P1", "dev", "train_fixed", 1, 0, 0,
        (DepthEdge("bunny", "store", 0),), (0,), frozenset(), "bunny", "zoo", ("store", "zoo"),
    )
    with pytest.raises(ValueError, match="Missing single-edge counterfactual"):
        render_fn(sp, tiny_tok)
    monkeypatch.undo()

    orig_encode = tiny_tok.encode

    def _bad_encode(txt: str) -> object:
        res = orig_encode(txt)
        if txt.startswith(" Now"):
            return _FakeEnc([*res.ids, 999])
        return res

    monkeypatch.setattr(tiny_tok, "encode", _bad_encode)
    with pytest.raises(ValueError, match="BPE boundary merged"):
        render_fn(sp, tiny_tok)
    monkeypatch.undo()

    monkeypatch.setattr(p3d, "EQUALIZED_BPE_LENGTHS", (99, 100, 101))
    with pytest.raises(ValueError, match="Equalized length drift"):
        generate_equalized_depth_suite(DepthSuiteConfig("dev", 1, 4), tiny_tok)
    monkeypatch.undo()


def test_step3b_equalized_sc_multi_var_and_surface_probes(tiny_tok: Tokenizer) -> None:
    with pytest.raises(ValueError, match="depth must be"):
        generate_equalized_depth_suite(DepthSuiteConfig("dev", 4, 4), tiny_tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        generate_equalized_depth_suite(DepthSuiteConfig("dev", 1, 3), tiny_tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        generate_sc_multi_suite("dev", 2, tiny_tok)
    with pytest.raises(ValueError, match="Invalid config"):
        generate_variable_unrelated_suite(DepthSuiteConfig("dev", 4, 2), tiny_tok)
    with pytest.raises(ValueError, match="non-empty"):
        audit_depth_surface_shortcuts((), ())

    tr_exs = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_equalized_depth_suite(DepthSuiteConfig("train", d, 16, "train_fixed", seed=11), tiny_tok)
        for ex in g.examples
    )
    dv_exs = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_equalized_depth_suite(DepthSuiteConfig("dev", d, 16, "train_fixed", seed=12), tiny_tok)
        for ex in g.examples
    )
    for tmpl in DEPTH_TEMPLATES:
        te_g = generate_equalized_depth_suite(DepthSuiteConfig("test", 3, 4, tmpl, seed=13), tiny_tok)
        assert [g.examples[0].total_tokens for g in te_g] == [48, 49, 49, 50]

    aud = audit_depth_surface_shortcuts(tr_exs, dv_exs)
    assert aud.length_histograms_equal
    assert aud.query_lengths_equal
    assert aud.clause_counts_equal
    assert aud.exact_121_proportions
    assert aud.passed_surface_gate
    assert max(aud.length_only_depth_acc, aud.query_only_depth_acc, aud.surface_feature_depth_acc) <= SURFACE_DEPTH_GATE_MAX
    assert tuple(sorted(aud.dev_length_hist_by_depth[1].keys())) == EQUALIZED_BPE_LENGTHS

    tr64 = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_equalized_depth_suite(DepthSuiteConfig("train", d, 64, "train_fixed", seed=10), tiny_tok)
        for ex in g.examples
    )
    dv64 = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_equalized_depth_suite(DepthSuiteConfig("dev", d, 64, "train_fixed", seed=20), tiny_tok)
        for ex in g.examples
    )
    aud_64 = audit_depth_surface_shortcuts(tr64, dv64)
    assert aud_64.passed_surface_gate
    assert aud_64.exact_121_proportions

    var_tr = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_variable_unrelated_suite(DepthSuiteConfig("train", d, 2, unrelated_clauses=2), tiny_tok)
        for ex in g.examples
    )
    var_dv = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_variable_unrelated_suite(DepthSuiteConfig("dev", d, 2, unrelated_clauses=2), tiny_tok)
        for ex in g.examples
    )
    aud_var = audit_depth_surface_shortcuts(var_tr, var_dv)
    assert not aud_var.exact_121_proportions
    assert not aud_var.length_histograms_equal

    sc_groups = generate_sc_multi_suite("test", 4, tiny_tok, template_name="unseen_syn0", seed=7)
    assert len(sc_groups) == 4
    for grp in sc_groups:
        assert len(grp.orig_examples) == 3
        assert len(grp.cf_examples) == 3
        assert {ex.depth for ex in grp.orig_examples} == {1, 2, 3}
        assert all(ex.context_text == grp.context_text for ex in grp.orig_examples)
        assert all(
            o.query_text == c.query_text and o.correct_answer != c.correct_answer
            for o, c in zip(grp.orig_examples, grp.cf_examples, strict=True)
        )

    atom = generate_atomic_syntax_suite("test", 4, tiny_tok, template_name="unseen_syn1")
    assert len(atom) == 4
    assert all(ex.depth == 1 for g in atom for ex in g.examples)


def test_step4_inventory_oracle_and_error_paths(tiny_tok: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    inv = certify_phase3_overwrite_inventory(tiny_tok)
    assert inv.possession_ready
    assert inv.possession_split_overlap_count == 0
    assert inv.possession_role_overlap_count == 0
    assert inv.color_blocked_for_four_candidate_claim
    assert len(inv.strictly_unseen_colors) == 6
    assert "8 required" in inv.color_block_reason

    monkeypatch.setattr(p4, "STRICTLY_UNSEEN_BASIC_COLORS", ("cream", "gray", "gold", "peach", "lime", "olive", "sand", "sky"))
    inv_ok = p4.certify_phase3_overwrite_inventory(tiny_tok)
    assert not inv_ok.color_blocked_for_four_candidate_claim
    assert inv_ok.color_block_reason == ""
    monkeypatch.undo()

    monkeypatch.setattr(p4, "DEV_PEOPLE", ("Lily", "Sue", "Amy", "Jane"))
    with pytest.raises(ValueError, match="overlap detected"):
        p4.certify_phase3_overwrite_inventory(tiny_tok)
    monkeypatch.undo()

    evs = (
        OverwriteEvent(0, "write", "ball", "Sue", "fwd", 3, 0, "Then Sue held the ball."),
        OverwriteEvent(1, "write", "ball", "Amy", "fwd", 3, 0, "Then Amy held the ball."),
        OverwriteEvent(2, "mention", "ball", "Sue", "fwd", 3, 0, "Then Sue saw the ball."),
    )
    assert interpret_last_write(evs, "ball") == "Amy"
    with pytest.raises(ValueError, match="never written"):
        interpret_last_write(evs, "hat")

    with pytest.raises(ValueError, match="offset must be"):
        generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 2, 2, 2, 1), tiny_tok)
    with pytest.raises(ValueError, match="write_depth must be"):
        generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 5, 2, 1), tiny_tok)
    with pytest.raises(ValueError, match="num_distractors must be"):
        generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 2, 3, 1), tiny_tok)
    with pytest.raises(ValueError, match="num_groups must be"):
        generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 2, 2, 0), tiny_tok)
    with pytest.raises(ValueError, match="write_depth >= 2"):
        generate_noop_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 1, 2, 1), tiny_tok)
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_overwrite_shortcuts(())


def test_step4_render_error_branches(tiny_tok: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    evs = (
        OverwriteEvent(0, "write", "ball", "Sue", "fwd", 3, 0, "Then Sue held the ball."),
        OverwriteEvent(1, "write", "ball", "Amy", "fwd", 3, 0, "Then Amy held the ball."),
        OverwriteEvent(2, "mention", "ball", "Sue", "fwd", 3, 0, "Then Sue saw the ball."),
    )
    spec_cls = getattr(p4, "_RenderSpec")  # noqa: B009
    render_fn = getattr(p4, "_render_overwrite_example")  # noqa: B009
    tie_fn = getattr(p4, "_binary_tie_score")  # noqa: B009

    cfg3 = OverwriteConfig("dev", "familiar", "fwd", 3, 2, 2, 1)
    with pytest.raises(ValueError, match="Invalid gold/foil"):
        render_fn(spec_cls("e0", "g0", cfg3, 0, "p", "distractor_ending", evs, "ball", "Amy", ("Amy", "Sue")), tiny_tok)
    cfg4 = OverwriteConfig("dev", "familiar", "fwd", 4, 2, 2, 1)
    with pytest.raises(ValueError, match="Measured offset 3 != expected 4"):
        render_fn(spec_cls("e1", "g0", cfg4, 0, "p", "distractor_ending", evs, "ball", "Sue", ("Amy", "Sue")), tiny_tok)

    monkeypatch.setattr(p4, "SCENE_OPENER", "")
    with pytest.raises(ValueError, match="Boundary binding"):
        render_fn(spec_cls("e2", "g0", cfg3, 0, "p", "distractor_ending", evs, "ball", "Sue", ("Amy", "Sue")), tiny_tok)
    monkeypatch.undo()

    q_tmpls = getattr(p4, "_QUERY_TEMPLATES")  # noqa: B009
    monkeypatch.setitem(q_tmpls, "familiar", "Who has the {o} right now?")
    with pytest.raises(ValueError, match="Query key-to-end offset"):
        render_fn(spec_cls("e3", "g0", cfg3, 0, "p", "distractor_ending", evs, "ball", "Sue", ("Amy", "Sue")), tiny_tok)
    monkeypatch.undo()

    assert tie_fn(2.0, 1.0) == pytest.approx(1.0)
    assert tie_fn(1.0, 2.0) == pytest.approx(0.0)
    assert tie_fn(1.0, 1.0) == pytest.approx(0.5)


def test_step4_full_factorial_multiset_twins_and_shortcuts(tiny_tok: Tokenizer) -> None:
    for split in ("train", "dev", "test"):
        g1 = generate_overwrite_suite(OverwriteConfig(split, "familiar", "fwd", 3, 1, 2, 4), tiny_tok)
        assert len(g1) == 4
        assert g1[0].multi_object_example.queried_object != g1[0].examples[0].queried_object
        for g in g1:
            assert g.examples[0].correct_answer != g.examples[2].correct_answer
            assert g.examples[1].correct_answer != g.examples[3].correct_answer

    for depth, direc, off, nd in itertools.product((2, 3, 4), ("fwd", "rev"), (3, 4, 5, 6), (2, 4)):
        cfg = OverwriteConfig("test", "novel", direc, off, depth, nd, 4, seed=42)
        grps = generate_overwrite_suite(cfg, tiny_tok)
        for grp in grps:
            assert Counter(grp.examples[0].token_ids) == Counter(grp.examples[2].token_ids)
            assert Counter(grp.examples[1].token_ids) == Counter(grp.examples[3].token_ids)
            assert grp.examples[0].correct_answer == grp.examples[1].correct_answer
            assert grp.examples[2].correct_answer == grp.examples[3].correct_answer
            assert grp.examples[0].correct_answer != grp.examples[2].correct_answer
            assert all(
                all(mo == off for mo in ex.measured_write_offsets)
                and ex.query_key_to_end_offset == 1
                and interpret_last_write(ex.events, ex.queried_object) == ex.correct_answer
                for ex in grp.examples
            )
        sh = evaluate_overwrite_shortcuts(grps)
        assert sh.first_binary == pytest.approx(0.5)
        assert sh.first_negation_binary == pytest.approx(0.5)
        assert sh.most_recent_value_binary == pytest.approx(0.5)
        assert sh.first_twin == pytest.approx(0.0)
        assert sh.first_negation_twin == pytest.approx(0.0)
        assert sh.most_recent_value_twin == pytest.approx(0.0)
        assert sh.most_recent_comention_binary <= 0.65
        assert sh.most_recent_comention_twin <= 0.30

    noops = generate_noop_overwrite_suite(OverwriteConfig("dev", "familiar", "rev", 5, 3, 4, 4), tiny_tok)
    assert len(noops) == 4
    assert all(ex.is_noop_order_invariant for ex in noops)
