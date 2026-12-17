"""Comprehensive unit and error-branch tests for Phase 3 Step 3B and Step 4 reasoning suites."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

import aro.data.phase3_depth as p3d
import aro.data.phase3_overwrite as p4
from aro.data.phase3_depth import (
    DEPTH_TEMPLATES,
    EQUALIZED_BPE_LENGTHS,
    FINEWEB_V3_DEPTH_TEMPLATES,
    FINEWEB_V3_NOUNS_BY_SPLIT,
    SPLIT_TOPOLOGY,
    SURFACE_DEPTH_GATE_MAX,
    DepthEdge,
    DepthSuiteConfig,
    audit_depth_surface_shortcuts,
    audit_sc_multi_counterfactuals,
    certify_depth_inventory,
    generate_atomic_syntax_suite,
    generate_equalized_depth_suite,
    generate_sc_multi_suite,
    generate_unanswerable_depth_suite,
    generate_variable_unrelated_suite,
    get_depth_templates,
    solve_unique_shortest_path,
    verify_single_edge_counterfactual,
)
from aro.data.phase3_overwrite import (
    OverwriteConfig,
    OverwriteEvent,
    certify_phase3_overwrite_inventory,
    evaluate_carrier_prefix_lookup,
    evaluate_overwrite_shortcuts,
    generate_noop_overwrite_suite,
    generate_overwrite_suite,
    interpret_last_write,
    summarize_token_lag_by_cell,
)

_TINY_TOK_PATH = Path(__file__).parent / "testdata" / "tokenizer_v2_lossless_4096.json"
_VariantBuildSpec = p3d._VariantBuildSpec  # pyright: ignore[reportPrivateUsage]
_render_depth_example = p3d._render_depth_example  # pyright: ignore[reportPrivateUsage]
_build_sc_multi_edges = p3d._build_sc_multi_edges  # pyright: ignore[reportPrivateUsage]
_queried_clause_role_counts = p3d._queried_clause_role_counts  # pyright: ignore[reportPrivateUsage]
_RenderSpec = p4._RenderSpec  # pyright: ignore[reportPrivateUsage]
_render_overwrite_example = p4._render_overwrite_example  # pyright: ignore[reportPrivateUsage]
_binary_tie_score = p4._binary_tie_score  # pyright: ignore[reportPrivateUsage]
_QUERY_TEMPLATES = p4._QUERY_TEMPLATES  # pyright: ignore[reportPrivateUsage]
_score_prefix_no_final = p4._score_prefix_no_final  # pyright: ignore[reportPrivateUsage]


def _always_false(*_args: object, **_kwargs: object) -> bool:
    return False


@dataclass(frozen=True, slots=True)
class _FakeEnc:
    ids: list[int]


@pytest.fixture(scope="module")
def tiny_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TINY_TOK_PATH))


def test_step3b_inventory_oracle_and_error_paths(tiny_tok: Tokenizer) -> None:
    inv = certify_depth_inventory(tiny_tok)
    assert inv.split_overlap_count == 0
    assert inv.train_nouns == 40
    assert inv.dev_nouns == 34
    assert inv.test_nouns == 35
    assert len(set(SPLIT_TOPOLOGY.values())) == 3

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
        _ = solve_unique_shortest_path(edges_fork, "a", frozenset({"loc1", "loc2"}))
    with pytest.raises(ValueError, match="exactly one valid path"):
        _ = solve_unique_shortest_path((DepthEdge("a", "b", 0),), "a", frozenset({"loc1"}))

    bad_depth = _VariantBuildSpec(
        "e0", "g0", "P2", "dev", "topo_dev_hub_q", "train_fixed", 2, 0, 0,
        (DepthEdge("bunny", "box", 0),), (0,), frozenset(), "bunny", "bag", ("box", "bag"),
    )
    with pytest.raises(ValueError, match="Expected depth"):
        _ = _render_depth_example(bad_depth, tiny_tok)

    bad_foil = _VariantBuildSpec(
        "e1", "g0", "P1", "dev", "topo_dev_hub_q", "train_fixed", 1, 0, 0,
        (DepthEdge("bunny", "box", 0),), (0,), frozenset(), "bunny", "box", ("box", "bag"),
    )
    with pytest.raises(ValueError, match="Invalid foil"):
        _ = _render_depth_example(bad_foil, tiny_tok)

    bad_foil2 = _VariantBuildSpec(
        "e2", "g0", "P1", "dev", "topo_dev_hub_q", "train_fixed", 1, 0, 0,
        (DepthEdge("bunny", "box", 0),), (0,), frozenset(), "bunny", "bag", ("box",),
    )
    with pytest.raises(ValueError, match="Invalid foil"):
        _ = _render_depth_example(bad_foil2, tiny_tok)

    edges_short_alt = (
        DepthEdge("bunny", "box", 0),
        DepthEdge("box", "bag", 0),
        DepthEdge("bunny", "cup", 1),
    )
    assert verify_single_edge_counterfactual(edges_short_alt, "bunny", frozenset({"bag", "pot"}), "bag")


def test_step3b_render_error_branches_and_overlap(tiny_tok: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(p3d, "DEV_ANIMALS", ("dog", "bunny"))
    with pytest.raises(ValueError, match="lexical overlap"):
        _ = p3d.certify_depth_inventory(tiny_tok)
    monkeypatch.undo()

    monkeypatch.setattr(p3d, "DEV_ANIMALS", ("bunny", "bunny"))
    with pytest.raises(ValueError, match="Duplicate token ID"):
        _ = p3d.certify_depth_inventory(tiny_tok)
    monkeypatch.undo()

    monkeypatch.setattr(p3d, "verify_single_edge_counterfactual", _always_false)
    sp = _VariantBuildSpec(
        "e_nocf", "g0", "P1", "dev", "topo_dev_hub_q", "train_fixed", 1, 0, 0,
        (DepthEdge("bunny", "box", 0),), (0,), frozenset(), "bunny", "bag", ("box", "bag"),
    )
    with pytest.raises(ValueError, match="Missing single-edge counterfactual"):
        _ = _render_depth_example(sp, tiny_tok)
    monkeypatch.undo()

    orig_encode = tiny_tok.encode

    def _bad_encode(txt: str) -> object:
        res = orig_encode(txt)
        if txt.startswith(" Then"):
            return _FakeEnc([*res.ids, 999])
        return res

    monkeypatch.setattr(tiny_tok, "encode", _bad_encode)
    with pytest.raises(ValueError, match="BPE boundary merged"):
        _ = _render_depth_example(sp, tiny_tok)
    monkeypatch.undo()

    monkeypatch.setattr(p3d, "EQUALIZED_BPE_LENGTHS", (99, 100, 101))
    with pytest.raises(ValueError, match="Equalized length drift"):
        _ = generate_equalized_depth_suite(DepthSuiteConfig("dev", 1, 4), tiny_tok)
    monkeypatch.undo()

    # Exercise SC_multi >1-clause diff guard
    def _bad_cf(topo: p3d.DepthTopologyName, nodes: list[str], idx: int, d: int) -> tuple[tuple[DepthEdge, ...], str]:
        e_cf, _st, _sk, foils = _build_sc_multi_edges(topo, nodes, idx, flip_depth=d)
        # Mutate a second unrelated Q-edge so 2 clauses change while keeping the queried R-path valid.
        mut = list(e_cf)
        mut[-1] = DepthEdge(mut[-1].head, nodes[0], 0, is_chain=False)
        return tuple(mut), foils[d - 1]

    monkeypatch.setattr(p3d, "_single_clause_cf_edges", _bad_cf)
    with pytest.raises(ValueError, match="changed 2 clauses"):
        _ = generate_sc_multi_suite("train", 4, tiny_tok)
    monkeypatch.undo()


def test_step3b_equalized_sc_multi_var_and_adversarial_probes(tiny_tok: Tokenizer) -> None:
    with pytest.raises(ValueError, match="depth must be"):
        _ = generate_equalized_depth_suite(DepthSuiteConfig("dev", 4, 4), tiny_tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        _ = generate_equalized_depth_suite(DepthSuiteConfig("dev", 1, 3), tiny_tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        _ = generate_sc_multi_suite("dev", 2, tiny_tok)
    with pytest.raises(ValueError, match="Invalid config"):
        _ = generate_variable_unrelated_suite(DepthSuiteConfig("dev", 4, 2), tiny_tok)
    with pytest.raises(ValueError, match="non-empty"):
        _ = audit_depth_surface_shortcuts((), ())

    role_counts_fn = _queried_clause_role_counts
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
    te12 = tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_equalized_depth_suite(DepthSuiteConfig("test", d, 4, "unseen_syn0", seed=30), tiny_tok)
        for ex in g.examples
    )
    for split_exs in (tr64, dv64, te12):
        assert len({role_counts_fn(ex)[0] for ex in split_exs}) == 1
        assert all(role_counts_fn(ex)[1:] == (2.0, 1.0, 1.0) for ex in split_exs)

    for tmpl in DEPTH_TEMPLATES:
        te_g = generate_equalized_depth_suite(DepthSuiteConfig("test", 3, 4, tmpl, seed=13), tiny_tok)
        assert [g.examples[0].total_tokens for g in te_g] == [48, 49, 49, 50]

    aud = audit_depth_surface_shortcuts(tr64, dv64)
    assert aud.length_histograms_equal
    assert aud.query_lengths_equal
    assert aud.clause_counts_equal
    assert aud.exact_121_proportions
    assert aud.passed_surface_gate
    assert aud.dest_role_adversarial_depth_acc == pytest.approx(1.0 / 3.0)
    assert aud.one_hop_rel_deep_depth_acc == pytest.approx(0.5)
    assert aud.terminal_freq_answer_acc == pytest.approx(0.5)
    assert max(aud.length_only_depth_acc, aud.query_only_depth_acc, aud.surface_feature_depth_acc) <= SURFACE_DEPTH_GATE_MAX
    assert tuple(sorted(aud.dev_length_hist_by_depth[1].keys())) == EQUALIZED_BPE_LENGTHS

    # Cover empty deep slice branch in _one_hop_rel_deep_probe
    d1_only = tuple(ex for ex in tr64 if ex.depth == 1)
    assert audit_depth_surface_shortcuts(d1_only, d1_only).one_hop_rel_deep_depth_acc == pytest.approx(0.5)

    # Cover unmatched queried entity branch in _queried_clause_role_counts
    unmatched = p3d.DepthExample(
        "x", "g", "P", "dev", "topo_dev_hub_q", "train_fixed", 1, 0, 0,
        "p", "c", "q", ("The cat met dog.",), "rabbit", "dog", "cat", ("cat", "dog"),
        1, 2, (1, 2), (1, 2), 1, 1, 2, 1, (), (),
    )
    assert role_counts_fn(unmatched) == (0.0, 0.0, 0.0, 0.0)

    # P{d}_var uses the balanced 9-edge core + disjoint Q-edges (`48/58/68` BPE across depths 1-3)!
    var_tr = tuple(
        ex
        for d in (1, 2, 3)
        for u in (0, 2, 4)
        for g in generate_variable_unrelated_suite(DepthSuiteConfig("train", d, 8, unrelated_clauses=u), tiny_tok)
        for ex in g.examples
    )
    var_dv = tuple(
        ex
        for d in (1, 2, 3)
        for u in (0, 2, 4)
        for g in generate_variable_unrelated_suite(DepthSuiteConfig("dev", d, 8, unrelated_clauses=u), tiny_tok)
        for ex in g.examples
    )
    aud_var = audit_depth_surface_shortcuts(var_tr, var_dv)
    assert not aud_var.exact_121_proportions
    assert aud_var.passed_surface_gate
    assert aud_var.length_histograms_equal
    assert aud_var.length_only_depth_acc == pytest.approx(1.0 / 3.0)
    assert aud_var.dest_role_adversarial_depth_acc == pytest.approx(1.0 / 3.0)
    assert aud_var.repeated_noun_depth_acc == pytest.approx(1.0 / 3.0)


def test_step3b_sc_multi_and_atomic_syntax(tiny_tok: Tokenizer) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _ = audit_sc_multi_counterfactuals(())
    tr_fixed = generate_sc_multi_suite("train", 24, tiny_tok, template_name="train_fixed", seed=7)
    topo_invariants: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    for split in ("train", "dev", "test"):
        sc_groups = generate_sc_multi_suite(split, 24, tiny_tok, template_name="unseen_syn0", seed=7)
        assert len(sc_groups) == 24
        sc_aud_self = audit_sc_multi_counterfactuals(sc_groups)
        sc_aud = audit_sc_multi_counterfactuals(sc_groups, train_groups=tr_fixed)
        for aud_item in (sc_aud_self, sc_aud):
            assert aud_item.passed_sc_multi_gate
            assert aud_item.max_total_tokens == 123
            assert aud_item.cf_graph_distributions_equal
            assert aud_item.cf_deep_unique_in2_count == 0
            depth_probes = (
                aud_item.orig_dest_role_depth_probe_acc,
                aud_item.cf_dest_role_depth_probe_acc,
                aud_item.orig_dest_role_cat_depth_probe_acc,
                aud_item.cf_dest_role_cat_depth_probe_acc,
                aud_item.orig_repeated_subj_depth_probe_acc,
                aud_item.cf_repeated_subj_depth_probe_acc,
                aud_item.orig_joint_dest_q_depth_probe_acc,
                aud_item.cf_joint_dest_q_depth_probe_acc,
                aud_item.orig_joint_dest_r_depth_probe_acc,
                aud_item.cf_joint_dest_r_depth_probe_acc,
                aud_item.cf_in3_depth_probe_acc,
                aud_item.combined_in3_depth_probe_acc,
                aud_item.cf_full_in_hist_depth_probe_acc,
                aud_item.combined_full_in_hist_depth_probe_acc,
                aud_item.cf_r_endpoint_pairs_depth_probe_acc,
                aud_item.combined_r_endpoint_pairs_depth_probe_acc,
                aud_item.cf_q_subject_counts_depth_probe_acc,
                aud_item.combined_q_subject_counts_depth_probe_acc,
            )
            assert all(v == pytest.approx(1.0 / 3.0) for v in depth_probes)
            assert max(aud_item.orig_first_pos_depth_probe_acc, aud_item.cf_first_pos_depth_probe_acc) <= SURFACE_DEPTH_GATE_MAX
            if aud_item is sc_aud and split != "train":
                assert aud_item.full_surface_gate_passed
                assert max(
                    aud_item.orig_full_surface_depth_probe_acc,
                    aud_item.cf_full_surface_depth_probe_acc,
                    aud_item.combined_full_surface_depth_probe_acc,
                ) <= SURFACE_DEPTH_GATE_MAX
            chance_half = (
                aud_item.deep_pair_repeated_subj_acc,
                aud_item.deep_pair_joint_dest_r_acc,
                aud_item.cf_deep_q_bridge_acc,
                aud_item.orig_terminal_freq_acc,
                aud_item.cf_deep_terminal_freq_acc,
                aud_item.all_deep_in3_12hop_acc,
                aud_item.all_deep_comp_size_acc,
                aud_item.all_deep_linear_degree_acc,
                aud_item.all_deep_comp_hist_lin_acc,
                aud_item.all_deep_worst_degree_acc,
                aud_item.cf_deep_wl_inf_bayes_acc,
                aud_item.all_deep_wl_inf_bayes_acc,
            )
            assert all(v == pytest.approx(0.5) for v in chance_half)
        topo_invariants.add(sc_aud.topology_invariant)
        for grp in sc_groups:
            assert grp.topology == SPLIT_TOPOLOGY[split]
            assert len(grp.orig_examples) == 3
            assert all(ex.context_text == grp.context_text for ex in grp.orig_examples)
            assert all(
                sum(1 for c1, c2 in zip(o.clauses, c.clauses, strict=True) if c1 != c2) == 1
                and o.query_text == c.query_text
                and o.correct_answer != c.correct_answer
                for o, c in zip(grp.orig_examples, grp.cf_examples, strict=True)
            )
    # Genuine cross-split graph-family holdout: all 3 splits have pairwise distinct graph invariants!
    assert len(topo_invariants) == 3

    atom = generate_atomic_syntax_suite("test", 4, tiny_tok, template_name="unseen_syn1")
    assert len(atom) == 4
    assert all(ex.depth == 1 for g in atom for ex in g.examples)


def test_step4_inventory_oracle_and_config_errors(tiny_tok: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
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
        _ = p4.certify_phase3_overwrite_inventory(tiny_tok)
    monkeypatch.undo()

    evs = (
        OverwriteEvent(0, "write", "ball", "Sue", "fwd", 3, 0, "Then Sue held the ball."),
        OverwriteEvent(1, "write", "ball", "Amy", "fwd", 3, 0, "Then Amy held the ball."),
        OverwriteEvent(2, "mention", "ball", "Sue", "fwd", 3, 0, "Then Sue saw the ball."),
    )
    assert interpret_last_write(evs, "ball") == "Amy"
    with pytest.raises(ValueError, match="never written"):
        _ = interpret_last_write(evs, "hat")

    with pytest.raises(ValueError, match="offset must be"):
        _ = generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 2, 2, 2, 1), tiny_tok)
    with pytest.raises(ValueError, match="write_depth must be"):
        _ = generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 5, 2, 1), tiny_tok)
    with pytest.raises(ValueError, match="num_distractors must be"):
        _ = generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 2, 3, 1), tiny_tok)
    with pytest.raises(ValueError, match="num_groups must be"):
        _ = generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 2, 2, 0), tiny_tok)
    with pytest.raises(ValueError, match="write_depth >= 2"):
        _ = generate_noop_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 3, 1, 2, 1), tiny_tok)
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_overwrite_shortcuts(())


def test_step4_render_error_branches(tiny_tok: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    evs = (
        OverwriteEvent(0, "write", "ball", "Sue", "fwd", 3, 0, "Then Sue held the ball."),
        OverwriteEvent(1, "write", "ball", "Amy", "fwd", 3, 0, "Then Amy held the ball."),
        OverwriteEvent(2, "mention", "ball", "Sue", "fwd", 3, 0, "Then Sue saw the ball."),
    )

    cfg3 = OverwriteConfig("dev", "familiar", "fwd", 3, 2, 2, 1)
    with pytest.raises(ValueError, match="Invalid gold/foil"):
        _ = _render_overwrite_example(
            _RenderSpec("e0", "g0", cfg3, 0, "p", "distractor_ending", evs, "ball", "Amy", ("Amy", "Sue")),
            tiny_tok,
        )
    cfg4 = OverwriteConfig("dev", "familiar", "fwd", 4, 2, 2, 1)
    with pytest.raises(ValueError, match="Measured offset 3 != expected 4"):
        _ = _render_overwrite_example(
            _RenderSpec("e1", "g0", cfg4, 0, "p", "distractor_ending", evs, "ball", "Sue", ("Amy", "Sue")),
            tiny_tok,
        )

    monkeypatch.setattr(p4, "SCENE_OPENER", "")
    with pytest.raises(ValueError, match="Boundary binding"):
        _ = _render_overwrite_example(
            _RenderSpec("e2", "g0", cfg3, 0, "p", "distractor_ending", evs, "ball", "Sue", ("Amy", "Sue")),
            tiny_tok,
        )
    monkeypatch.undo()

    monkeypatch.setitem(_QUERY_TEMPLATES, "familiar", "Who has the {o} right now?")
    with pytest.raises(ValueError, match="Query key-to-end offset"):
        _ = _render_overwrite_example(
            _RenderSpec("e3", "g0", cfg3, 0, "p", "distractor_ending", evs, "ball", "Sue", ("Amy", "Sue")),
            tiny_tok,
        )
    monkeypatch.undo()

    assert _binary_tie_score(2.0, 1.0) == pytest.approx(1.0)
    assert _binary_tie_score(1.0, 2.0) == pytest.approx(0.0)
    assert _binary_tie_score(1.0, 1.0) == pytest.approx(0.5)


def test_step4_full_factorial_multiset_twins_lag_match_and_shortcuts(tiny_tok: Tokenizer) -> None:
    for split in ("train", "dev", "test"):
        for nd in (2, 4):
            g1 = generate_overwrite_suite(OverwriteConfig(split, "familiar", "fwd", 3, 1, nd, 12), tiny_tok)
            assert len(g1) == 12
            assert {0, 1, 2}.issubset({ex.trailing_unrelated_writes for g in g1 for ex in g.examples})
            for g in g1:
                assert g.multi_object_example.queried_object not in {g.examples[0].queried_object, g.examples[1].queried_object}
                assert all(
                    sum(1 for ev in ex.events if ev.kind == "write" and ev.obj != ex.queried_object) == nd
                    for ex in g.examples
                )
                assert g.examples[0].correct_answer != g.examples[2].correct_answer
                assert g.examples[1].correct_answer != g.examples[3].correct_answer

    all_dev_cells: list[p4.OverwriteWorldGroup] = []
    for depth, direc, off, nd in itertools.product((1, 2, 3, 4), ("fwd", "rev"), (3, 4, 5, 6), (2, 4)):
        cfg = OverwriteConfig("test", "novel", direc, off, depth, nd, 8, seed=42)
        grps = generate_overwrite_suite(cfg, tiny_tok)
        assert len({g.world_cluster_id for g in grps}) == 8
        all_dev_cells.extend(grps)
        assert Counter(ex.trailing_unrelated_writes for g in grps for ex in g.examples) == {0: 16, 1: 8, 2: 8}
        if depth >= 2:
            for grp in grps:
                assert Counter(grp.examples[0].token_ids) == Counter(grp.examples[2].token_ids)
                assert Counter(grp.examples[1].token_ids) == Counter(grp.examples[3].token_ids)
                assert grp.examples[0].correct_answer == grp.examples[1].correct_answer
                assert grp.examples[2].correct_answer == grp.examples[3].correct_answer
                assert grp.examples[0].correct_answer != grp.examples[2].correct_answer
                assert all(
                    sum(1 for ev in ex.events if ev.kind == "write" and ev.obj != ex.queried_object) == nd
                    and all(mo == off for mo in ex.measured_write_offsets)
                    and ex.query_key_to_end_offset == 1
                    and interpret_last_write(ex.events, ex.queried_object) == ex.correct_answer
                    for ex in grp.examples
                )
    sh = evaluate_overwrite_shortcuts(tuple(all_dev_cells))
    assert sh.query_blind_positional_twin <= 0.52
    assert sh.query_blind_object_slot_twin <= 0.52
    assert sh.query_blind_most_freq_obj_twin <= 0.52
    assert sh.query_blind_mention_obj_twin <= 0.52
    assert sh.prefix_no_final_twin <= 0.60
    assert sh.prefix_no_final_fourway <= 0.25
    assert sh.most_recent_comention_binary <= 0.65
    assert sh.most_recent_value_binary <= 0.60
    assert abs(sh.majority_binary - 0.5) <= 0.05

    noops = generate_noop_overwrite_suite(OverwriteConfig("dev", "familiar", "rev", 5, 3, 4, 6), tiny_tok)
    assert len(noops) == 6
    assert all(ex.is_noop_order_invariant for ex in noops)

    # Carrier-aware prefix lookup + token-lag uniformity across all 8 cells
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_carrier_prefix_lookup((), tuple(all_dev_cells))
    tr_d34 = tuple(
        g
        for d in (3, 4)
        for nd in (2, 4)
        for g in generate_overwrite_suite(OverwriteConfig("train", "familiar", "fwd", 4, d, nd, 16, seed=42), tiny_tok)
    )
    dv_d34 = tuple(
        g
        for d in (3, 4)
        for nd in (2, 4)
        for g in generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 4, d, nd, 16, seed=42), tiny_tok)
    )
    cpl = evaluate_carrier_prefix_lookup(tr_d34, dv_d34)
    assert cpl.num_ambiguous_train_keys > 0
    assert cpl.twin_acc < 0.65
    # Also cover depth=1 (empty prefix) branch in _carrier_prefix_features_and_label
    g_d1 = generate_overwrite_suite(OverwriteConfig("dev", "familiar", "fwd", 4, 1, 2, 8, seed=42), tiny_tok)
    cpl_d1 = evaluate_carrier_prefix_lookup(g_d1, g_d1)
    assert cpl_d1.num_eval_examples == 32
    tok_lag_cells = tuple(
        g
        for d in (1, 2, 3, 4)
        for nd in (2, 4)
        for g in generate_overwrite_suite(OverwriteConfig("test", "novel", "fwd", 4, d, nd, 32, seed=42), tiny_tok)
    )
    tok_lags = summarize_token_lag_by_cell(tok_lag_cells)
    assert len({(v["mean"], v["min"], v["max"]) for v in tok_lags.values()}) == 1
    # Exercise absent-foil branch in _score_prefix_no_final on a noop example
    assert _score_prefix_no_final(noops[0])[0] == pytest.approx(0.0)


def _make_fineweb_wordlevel_tokenizer() -> Tokenizer:
    unk_label = "<unk>"
    vocab: dict[str, int] = {unk_label: 0, ".": 1}
    words = (
        "The", "When", "After", "soon", "still", "now", "just",
        "met", "saw", "held", "found", "called", "sent", "led", "brought", "followed", "carried",
        *FINEWEB_V3_NOUNS_BY_SPLIT["train"],
        *FINEWEB_V3_NOUNS_BY_SPLIT["dev"],
        *FINEWEB_V3_NOUNS_BY_SPLIT["test"],
    )
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk_label))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


def test_step3b_fineweb_v3_profile_certified_and_shortcut_free() -> None:
    """Certify `fineweb_v3` profile on a lossless word+period tokenizer (plus real FineWeb tokenizer if present)."""
    tok_list = [_make_fineweb_wordlevel_tokenizer()]
    real_fw = Path(__file__).resolve().parents[1] / "data" / "scaling_v3" / "tokenizer_p3_fineweb_4096.json"
    if real_fw.exists():
        tok_list.append(Tokenizer.from_file(str(real_fw)))

    assert get_depth_templates("tinystories") is DEPTH_TEMPLATES
    assert get_depth_templates("fineweb_v3") is FINEWEB_V3_DEPTH_TEMPLATES
    babi_blocked = {"bathroom", "bedroom", "garden", "hallway", "kitchen", "office", "room", "hall"}
    all_fw_nouns = {w for pool in FINEWEB_V3_NOUNS_BY_SPLIT.values() for w in pool}
    assert all_fw_nouns.isdisjoint(babi_blocked)

    for cur_tok in tok_list:
        inv = certify_depth_inventory(cur_tok, lexicon_profile="fineweb_v3")
        assert inv.split_overlap_count == 0
        assert (inv.train_nouns, inv.dev_nouns, inv.test_nouns) == (40, 40, 40)
        tr_eq = tuple(
            ex
            for d in (1, 2, 3)
            for g in generate_equalized_depth_suite(
                DepthSuiteConfig("train", d, 12, "train_fixed", seed=42, lexicon_profile="fineweb_v3"),
                cur_tok,
            )
            for ex in g.examples
        )
        dv_eq = tuple(
            ex
            for d in (1, 2, 3)
            for g in generate_equalized_depth_suite(
                DepthSuiteConfig("dev", d, 12, "train_fixed", seed=42, lexicon_profile="fineweb_v3"),
                cur_tok,
            )
            for ex in g.examples
        )
        surf = audit_depth_surface_shortcuts(tr_eq, dv_eq)
        assert surf.passed_surface_gate
        assert surf.exact_121_proportions
        for tname in FINEWEB_V3_DEPTH_TEMPLATES:
            sc_tr = generate_sc_multi_suite("train", 12, cur_tok, template_name=tname, seed=42, lexicon_profile="fineweb_v3")
            sc_dv = generate_sc_multi_suite("dev", 12, cur_tok, template_name=tname, seed=42, lexicon_profile="fineweb_v3")
            sc_au = audit_sc_multi_counterfactuals(sc_dv, train_groups=sc_tr)
            assert sc_au.passed_sc_multi_gate
            assert sc_au.max_total_tokens <= 123
            assert len(
                generate_variable_unrelated_suite(
                    DepthSuiteConfig("dev", 2, 2, tname, unrelated_clauses=2, seed=42, lexicon_profile="fineweb_v3"),
                    cur_tok,
                )
            ) == 2
            assert len(
                generate_atomic_syntax_suite("test", 2, cur_tok, template_name=tname, seed=42, lexicon_profile="fineweb_v3")
            ) == 2
        for d in (1, 2, 3):
            u_exs = generate_unanswerable_depth_suite(
                DepthSuiteConfig("dev", d, 8, "train_fixed", seed=42, lexicon_profile="fineweb_v3"),
                cur_tok,
                break_mode="mixed",
            )
            assert len(u_exs) == 8
            assert all(
                ex.correct_answer == ""
                and ex.required_path == ()
                and ex.num_clauses == 9
                and ex.total_tokens in EQUALIZED_BPE_LENGTHS
                and sum(1 for e in ex.edges if e.is_chain) == 6
                and any(cl.startswith(f"The {ex.queried_entity} ") for cl in ex.clauses)
                for ex in u_exs
            )
            if d > 1:
                assert {ex.panel for ex in u_exs} == {f"U{d}_first", f"U{d}_down"}
            else:
                assert {ex.panel for ex in u_exs} == {"U1_first"}


def _fake_path(*_args: object, **_kwargs: object) -> tuple[str, tuple[str, ...]]:
    return ("cat", ("dog", "cat"))


def test_step3b_unanswerable_error_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover validation and symbolic-failure branches of `generate_unanswerable_depth_suite`."""
    tok = _make_fineweb_wordlevel_tokenizer()
    with pytest.raises(ValueError, match="depth must be"):
        _ = generate_unanswerable_depth_suite(DepthSuiteConfig("dev", 4, 4, lexicon_profile="fineweb_v3"), tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        _ = generate_unanswerable_depth_suite(DepthSuiteConfig("dev", 2, 3, lexicon_profile="fineweb_v3"), tok)

    monkeypatch.setattr(p3d, "_find_unique_path_or_none", _fake_path)
    with pytest.raises(ValueError, match="valid path"):
        _ = generate_unanswerable_depth_suite(DepthSuiteConfig("dev", 2, 4, lexicon_profile="fineweb_v3"), tok)
    monkeypatch.undo()

    orig_encode = tok.encode

    def _bad_encode(txt: str) -> object:
        res = orig_encode(txt)
        if txt.startswith(" When"):
            return _FakeEnc([*res.ids, 999])
        return res

    monkeypatch.setattr(tok, "encode", _bad_encode)
    with pytest.raises(ValueError, match="length/boundary mismatch"):
        _ = generate_unanswerable_depth_suite(DepthSuiteConfig("dev", 2, 4, lexicon_profile="fineweb_v3"), tok)
