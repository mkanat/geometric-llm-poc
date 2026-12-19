"""Behavioral tests for the Phase 3 Step 3B depth and Step 4 overwrite reasoning suites."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from aro.data.deep_reasoning_templates import (
    DEV_OBJECTS,
    DEV_PEOPLE,
    STEP23_SEEN_NAMES,
    STEP23_SEEN_OBJECTS,
    TEST_OBJECTS,
    TEST_PEOPLE,
)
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
    solve_unique_shortest_path,
    verify_single_edge_counterfactual,
)
from aro.data.phase3_overwrite import (
    STRICTLY_UNSEEN_BASIC_COLORS,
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

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aro.data.phase3_depth import (
        DepthExample,
        DepthSplit,
        DepthTemplateName,
    )
    from aro.data.phase3_overwrite import OverwriteSplit, OverwriteWorldGroup

_TINY_TOK_PATH = Path(__file__).parent / "testdata" / "tokenizer_v2_lossless_4096.json"
_CHANCE_3 = pytest.approx(1.0 / 3.0)
_CHANCE_2 = pytest.approx(0.5)
_UNK = "<unk>"


@pytest.fixture(scope="module")
def tiny_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TINY_TOK_PATH))


def _wordlevel_tokenizer(
    groups: Sequence[Sequence[str]], *, share_ids_across_groups: bool = False
) -> Tokenizer:
    """Lossless word+period tokenizer; optionally gives the k-th word of every group the same ID."""
    vocab: dict[str, int] = {_UNK: 0, ".": 1}
    for group in groups:
        for k, word in enumerate(group):
            if word not in vocab:
                vocab[word] = 2 + k if share_ids_across_groups else len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token=_UNK))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


_FINEWEB_FUNCTION_WORDS = (
    "The",
    "When",
    "After",
    "soon",
    "still",
    "now",
    "just",
    "met",
    "saw",
    "held",
    "found",
    "called",
    "sent",
    "led",
    "brought",
    "followed",
    "carried",
)


@pytest.fixture(scope="module")
def fineweb_tok() -> Tokenizer:
    return _wordlevel_tokenizer(
        [_FINEWEB_FUNCTION_WORDS, *FINEWEB_V3_NOUNS_BY_SPLIT.values()]
    )


def _flatten_equalized(
    tok: Tokenizer, base: DepthSuiteConfig
) -> tuple[DepthExample, ...]:
    """Concatenate the examples of `base` generated at depths 1, 2, and 3."""
    return tuple(
        ex
        for d in (1, 2, 3)
        for g in generate_equalized_depth_suite(replace(base, depth=d), tok)
        for ex in g.examples
    )


# --- Step 3B: symbolic oracle ---------------------------------------------------------------


def test_shortest_path_solver_finds_unique_path_through_cycles() -> None:
    edges = (DepthEdge("a", "b", 0), DepthEdge("b", "a", 0), DepthEdge("b", "loc1", 0))
    assert solve_unique_shortest_path(edges, "a", frozenset({"loc1", "loc2"})) == (
        "loc1",
        ("a", "b", "loc1"),
    )


@pytest.mark.parametrize(
    "edges",
    [
        (
            DepthEdge("a", "loc1", 0),
            DepthEdge("a", "loc2", 0),
        ),  # two equally short answers
        (DepthEdge("a", "b", 0),),  # no terminal reachable
    ],
)
def test_shortest_path_solver_rejects_ambiguous_or_missing_paths(
    edges: tuple[DepthEdge, ...],
) -> None:
    with pytest.raises(ValueError, match="exactly one valid path"):
        _ = solve_unique_shortest_path(edges, "a", frozenset({"loc1", "loc2"}))


def test_single_edge_counterfactual_requires_an_alternative_terminal() -> None:
    edges = (DepthEdge("a", "b", 0), DepthEdge("b", "a", 0), DepthEdge("b", "loc1", 0))
    assert verify_single_edge_counterfactual(
        edges, "a", frozenset({"loc1", "loc2"}), "loc1"
    )
    # With a single terminal there is nothing a one-edge edit could redirect the answer to.
    assert not verify_single_edge_counterfactual(
        edges, "a", frozenset({"loc1"}), "loc1"
    )
    chain = (
        DepthEdge("bunny", "box", 0),
        DepthEdge("box", "bag", 0),
        DepthEdge("bunny", "cup", 1),
    )
    assert verify_single_edge_counterfactual(
        chain, "bunny", frozenset({"bag", "pot"}), "bag"
    )


# --- Step 3B: lexical inventory ---------------------------------------------------------------


def test_depth_inventory_certifies_real_tokenizers(
    tiny_tok: Tokenizer, fineweb_tok: Tokenizer
) -> None:
    assert certify_depth_inventory(tiny_tok).split_overlap_count == 0
    fw = certify_depth_inventory(fineweb_tok, lexicon_profile="fineweb_v3")
    assert fw.split_overlap_count == 0
    assert (fw.train_nouns, fw.dev_nouns, fw.test_nouns) == tuple(
        len(FINEWEB_V3_NOUNS_BY_SPLIT[s]) for s in ("train", "dev", "test")
    )


def test_depth_inventory_rejects_tokenizers_that_conflate_nouns() -> None:
    splits = list(FINEWEB_V3_NOUNS_BY_SPLIT.values())
    shared = _wordlevel_tokenizer(splits, share_ids_across_groups=True)
    with pytest.raises(ValueError, match="lexical overlap"):
        _ = certify_depth_inventory(shared, lexicon_profile="fineweb_v3")
    unk_only = _wordlevel_tokenizer([])
    with pytest.raises(ValueError, match="Duplicate token ID"):
        _ = certify_depth_inventory(unk_only, lexicon_profile="fineweb_v3")


def test_fineweb_nouns_avoid_babi_locations() -> None:
    babi_blocked = {
        "bathroom",
        "bedroom",
        "garden",
        "hallway",
        "kitchen",
        "office",
        "room",
        "hall",
    }
    assert {w for pool in FINEWEB_V3_NOUNS_BY_SPLIT.values() for w in pool}.isdisjoint(
        babi_blocked
    )


# --- Step 3B: suite generation -----------------------------------------------------------------


def test_depth_suite_generators_validate_config(
    tiny_tok: Tokenizer, fineweb_tok: Tokenizer
) -> None:
    with pytest.raises(ValueError, match="depth must be"):
        _ = generate_equalized_depth_suite(DepthSuiteConfig("dev", 4, 4), tiny_tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        _ = generate_equalized_depth_suite(DepthSuiteConfig("dev", 1, 3), tiny_tok)
    with pytest.raises(ValueError, match="multiple of 4"):
        _ = generate_sc_multi_suite("dev", 2, tiny_tok)
    with pytest.raises(ValueError, match="Invalid config"):
        _ = generate_variable_unrelated_suite(DepthSuiteConfig("dev", 4, 2), tiny_tok)
    with pytest.raises(ValueError, match="depth must be"):
        _ = generate_unanswerable_depth_suite(
            DepthSuiteConfig("dev", 4, 4, lexicon_profile="fineweb_v3"), fineweb_tok
        )
    with pytest.raises(ValueError, match="multiple of 4"):
        _ = generate_unanswerable_depth_suite(
            DepthSuiteConfig("dev", 2, 3, lexicon_profile="fineweb_v3"), fineweb_tok
        )
    with pytest.raises(ValueError, match="non-empty"):
        _ = audit_depth_surface_shortcuts((), ())
    with pytest.raises(ValueError, match="non-empty"):
        _ = audit_sc_multi_counterfactuals(())


@pytest.mark.parametrize("template", list(DEPTH_TEMPLATES))
def test_equalized_suite_uses_exact_121_lengths(
    tiny_tok: Tokenizer, template: DepthTemplateName
) -> None:
    groups = generate_equalized_depth_suite(
        DepthSuiteConfig("test", 3, 4, template, seed=13), tiny_tok
    )
    lo, mid, hi = EQUALIZED_BPE_LENGTHS
    assert sorted(g.examples[0].total_tokens for g in groups) == [lo, mid, mid, hi]
    for g in groups:
        assert len({ex.total_tokens for ex in g.examples}) == 1
        for ex in g.examples:
            assert len(ex.required_path) - 1 == ex.depth
            assert ex.correct_answer == ex.required_path[-1]
            assert ex.foil_answer != ex.correct_answer


def test_equalized_suite_has_no_surface_depth_shortcuts(tiny_tok: Tokenizer) -> None:
    train = _flatten_equalized(tiny_tok, DepthSuiteConfig("train", 1, 16, seed=10))
    dev = _flatten_equalized(tiny_tok, DepthSuiteConfig("dev", 1, 16, seed=20))
    aud = audit_depth_surface_shortcuts(train, dev)
    assert aud.length_histograms_equal
    assert aud.query_lengths_equal
    assert aud.clause_counts_equal
    assert aud.exact_121_proportions
    assert aud.passed_surface_gate
    assert aud.dest_role_adversarial_depth_acc == _CHANCE_3
    assert aud.one_hop_rel_deep_depth_acc == _CHANCE_2
    assert aud.terminal_freq_answer_acc == _CHANCE_2
    assert (
        max(
            aud.length_only_depth_acc,
            aud.query_only_depth_acc,
            aud.surface_feature_depth_acc,
        )
        <= SURFACE_DEPTH_GATE_MAX
    )
    assert tuple(sorted(aud.dev_length_hist_by_depth[1])) == EQUALIZED_BPE_LENGTHS
    # With no deep examples the one-hop-relation probe has nothing to separate and sits at chance.
    shallow = tuple(ex for ex in train if ex.depth == 1)
    assert (
        audit_depth_surface_shortcuts(shallow, shallow).one_hop_rel_deep_depth_acc
        == _CHANCE_2
    )


def test_variable_unrelated_suite_has_no_surface_depth_shortcuts(
    tiny_tok: Tokenizer,
) -> None:
    def _suite(split: DepthSplit) -> tuple[DepthExample, ...]:
        return tuple(
            ex
            for d in (1, 2, 3)
            for u in (0, 2, 4)
            for g in generate_variable_unrelated_suite(
                DepthSuiteConfig(split, d, 4, unrelated_clauses=u), tiny_tok
            )
            for ex in g.examples
        )

    aud = audit_depth_surface_shortcuts(_suite("train"), _suite("dev"))
    assert not aud.exact_121_proportions
    assert aud.passed_surface_gate
    assert aud.length_histograms_equal
    assert aud.length_only_depth_acc == _CHANCE_3
    assert aud.dest_role_adversarial_depth_acc == _CHANCE_3
    assert aud.repeated_noun_depth_acc == _CHANCE_3


def test_sc_multi_counterfactuals_flip_one_clause_and_hold_out_topology(
    tiny_tok: Tokenizer,
) -> None:
    train_groups = generate_sc_multi_suite(
        "train", 12, tiny_tok, template_name="train_fixed", seed=7
    )
    invariants: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    for split in ("train", "dev", "test"):
        groups = generate_sc_multi_suite(
            split, 12, tiny_tok, template_name="unseen_syn0", seed=7
        )
        assert len(groups) == 12
        for grp in groups:
            assert grp.topology == SPLIT_TOPOLOGY[split]
            assert len(grp.orig_examples) == 3
            assert {ex.depth for ex in grp.orig_examples} == {1, 2, 3}
            assert all(ex.context_text == grp.context_text for ex in grp.orig_examples)
            for orig, cf in zip(grp.orig_examples, grp.cf_examples, strict=True):
                assert (
                    sum(
                        c1 != c2
                        for c1, c2 in zip(orig.clauses, cf.clauses, strict=True)
                    )
                    == 1
                )
                assert orig.query_text == cf.query_text
                assert orig.correct_answer != cf.correct_answer
        aud = audit_sc_multi_counterfactuals(groups, train_groups=train_groups)
        assert aud.passed_sc_multi_gate
        assert aud.cf_graph_distributions_equal
        assert aud.cf_deep_unique_in2_count == 0
        depth_probes = (
            aud.orig_dest_role_depth_probe_acc,
            aud.cf_dest_role_depth_probe_acc,
            aud.orig_repeated_subj_depth_probe_acc,
            aud.cf_repeated_subj_depth_probe_acc,
            aud.cf_in3_depth_probe_acc,
            aud.combined_full_in_hist_depth_probe_acc,
            aud.combined_q_subject_counts_depth_probe_acc,
        )
        assert all(v == _CHANCE_3 for v in depth_probes)
        deep_pair_probes = (
            aud.deep_pair_repeated_subj_acc,
            aud.cf_deep_q_bridge_acc,
            aud.orig_terminal_freq_acc,
            aud.all_deep_comp_size_acc,
            aud.all_deep_wl_inf_bayes_acc,
        )
        assert all(v == _CHANCE_2 for v in deep_pair_probes)
        if split != "train":
            assert aud.full_surface_gate_passed
        invariants.add(aud.topology_invariant)
    # Each split uses a structurally distinct graph family.
    assert len(invariants) == 3


def test_atomic_syntax_suite_is_single_hop(tiny_tok: Tokenizer) -> None:
    groups = generate_atomic_syntax_suite(
        "test", 4, tiny_tok, template_name="unseen_syn1"
    )
    assert len(groups) == 4
    assert all(
        ex.depth == 1 and len(ex.required_path) == 2
        for g in groups
        for ex in g.examples
    )


@pytest.mark.parametrize("template", list(FINEWEB_V3_DEPTH_TEMPLATES))
def test_fineweb_v3_profile_suites_pass_shortcut_gates(
    fineweb_tok: Tokenizer, template: DepthTemplateName
) -> None:
    surf = audit_depth_surface_shortcuts(
        _flatten_equalized(
            fineweb_tok,
            DepthSuiteConfig("train", 1, 4, template, lexicon_profile="fineweb_v3"),
        ),
        _flatten_equalized(
            fineweb_tok,
            DepthSuiteConfig("dev", 1, 4, template, lexicon_profile="fineweb_v3"),
        ),
    )
    assert surf.passed_surface_gate
    assert surf.exact_121_proportions
    sc_tr = generate_sc_multi_suite(
        "train",
        12,
        fineweb_tok,
        template_name=template,
        seed=42,
        lexicon_profile="fineweb_v3",
    )
    sc_dv = generate_sc_multi_suite(
        "dev",
        12,
        fineweb_tok,
        template_name=template,
        seed=42,
        lexicon_profile="fineweb_v3",
    )
    assert audit_sc_multi_counterfactuals(
        sc_dv, train_groups=sc_tr
    ).passed_sc_multi_gate
    var = generate_variable_unrelated_suite(
        DepthSuiteConfig(
            "dev",
            2,
            2,
            template,
            unrelated_clauses=2,
            seed=42,
            lexicon_profile="fineweb_v3",
        ),
        fineweb_tok,
    )
    assert len(var) == 2
    atom = generate_atomic_syntax_suite(
        "test",
        2,
        fineweb_tok,
        template_name=template,
        seed=42,
        lexicon_profile="fineweb_v3",
    )
    assert all(ex.depth == 1 for g in atom for ex in g.examples)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_unanswerable_suite_breaks_the_path_but_keeps_the_surface(
    fineweb_tok: Tokenizer, depth: int
) -> None:
    cfg = DepthSuiteConfig(
        "dev", depth, 8, "train_fixed", seed=42, lexicon_profile="fineweb_v3"
    )
    examples = generate_unanswerable_depth_suite(cfg, fineweb_tok, break_mode="mixed")
    assert len(examples) == 8
    for ex in examples:
        assert ex.correct_answer == ""
        assert ex.required_path == ()
        with pytest.raises(ValueError, match="exactly one valid path"):
            _ = solve_unique_shortest_path(
                ex.edges, ex.queried_entity, frozenset(ex.candidates)
            )
        assert ex.num_clauses == 9
        assert ex.total_tokens in EQUALIZED_BPE_LENGTHS
        assert sum(e.is_chain for e in ex.edges) == 6
        assert any(cl.startswith(f"The {ex.queried_entity} ") for cl in ex.clauses)
    expected_panels = (
        {f"U{depth}_first", f"U{depth}_down"} if depth > 1 else {"U1_first"}
    )
    assert {ex.panel for ex in examples} == expected_panels


# --- Step 4: overwrite suite -------------------------------------------------------------------


_OVERWRITE_POOLS = (
    STEP23_SEEN_NAMES,
    STEP23_SEEN_OBJECTS,
    DEV_PEOPLE,
    DEV_OBJECTS,
    TEST_PEOPLE,
    TEST_OBJECTS,
    STRICTLY_UNSEEN_BASIC_COLORS,
)


def test_overwrite_inventory_certifies_real_tokenizer(tiny_tok: Tokenizer) -> None:
    inv = certify_phase3_overwrite_inventory(tiny_tok)
    assert inv.possession_ready
    assert inv.possession_split_overlap_count == 0
    assert inv.possession_role_overlap_count == 0
    # Four-candidate color panels need 8 strictly unseen colors (4 for DEV + 4 for TEST).
    assert inv.color_blocked_for_four_candidate_claim == (
        len(inv.strictly_unseen_colors) < 8
    )
    assert inv.color_blocked_for_four_candidate_claim == bool(inv.color_block_reason)


def test_overwrite_inventory_rejects_tokenizers_that_conflate_entities() -> None:
    with pytest.raises(ValueError, match="overlap detected"):
        _ = certify_phase3_overwrite_inventory(
            _wordlevel_tokenizer(_OVERWRITE_POOLS, share_ids_across_groups=True)
        )


def test_last_write_interpreter_ignores_mentions() -> None:
    evs = (
        OverwriteEvent(
            0, "write", "ball", "Sue", "fwd", 3, 0, "Then Sue held the ball."
        ),
        OverwriteEvent(
            1, "write", "ball", "Amy", "fwd", 3, 0, "Then Amy held the ball."
        ),
        OverwriteEvent(
            2, "mention", "ball", "Sue", "fwd", 3, 0, "Then Sue saw the ball."
        ),
    )
    assert interpret_last_write(evs, "ball") == "Amy"
    with pytest.raises(ValueError, match="never written"):
        _ = interpret_last_write(evs, "hat")


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        (OverwriteConfig("dev", "familiar", "fwd", 2, 2, 2, 1), "offset must be"),
        (OverwriteConfig("dev", "familiar", "fwd", 3, 5, 2, 1), "write_depth must be"),
        (
            OverwriteConfig("dev", "familiar", "fwd", 3, 2, 3, 1),
            "num_distractors must be",
        ),
        (OverwriteConfig("dev", "familiar", "fwd", 3, 2, 2, 0), "num_groups must be"),
    ],
)
def test_overwrite_suite_validates_config(
    tiny_tok: Tokenizer, cfg: OverwriteConfig, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = generate_overwrite_suite(cfg, tiny_tok)


def test_overwrite_validation_of_noop_suite_and_shortcut_inputs(
    tiny_tok: Tokenizer,
) -> None:
    with pytest.raises(ValueError, match="write_depth >= 2"):
        _ = generate_noop_overwrite_suite(
            OverwriteConfig("dev", "familiar", "fwd", 3, 1, 2, 1), tiny_tok
        )
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_overwrite_shortcuts(())
    groups = generate_overwrite_suite(
        OverwriteConfig("dev", "familiar", "fwd", 3, 1, 2, 1), tiny_tok
    )
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_carrier_prefix_lookup((), groups)


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_overwrite_groups_have_flipping_answers_and_distractors(
    tiny_tok: Tokenizer, split: OverwriteSplit
) -> None:
    for nd in (2, 4):
        groups = generate_overwrite_suite(
            OverwriteConfig(split, "familiar", "fwd", 3, 1, nd, 12), tiny_tok
        )
        assert len(groups) == 12
        assert {0, 1, 2}.issubset(
            {ex.trailing_unrelated_writes for g in groups for ex in g.examples}
        )
        for g in groups:
            assert g.multi_object_example.queried_object not in {
                ex.queried_object for ex in g.examples[:2]
            }
            for ex in g.examples:
                assert (
                    sum(
                        ev.kind == "write" and ev.obj != ex.queried_object
                        for ev in ex.events
                    )
                    == nd
                )
                assert (
                    interpret_last_write(ex.events, ex.queried_object)
                    == ex.correct_answer
                )
            assert g.examples[0].correct_answer != g.examples[2].correct_answer
            assert g.examples[1].correct_answer != g.examples[3].correct_answer


@pytest.fixture(scope="module")
def novel_factorial_cells(tiny_tok: Tokenizer) -> tuple[OverwriteWorldGroup, ...]:
    cells: list[OverwriteWorldGroup] = []
    for depth, direc, off, nd in itertools.product(
        (1, 2, 3, 4), ("fwd", "rev"), (3, 4, 5, 6), (2, 4)
    ):
        cells.extend(
            generate_overwrite_suite(
                OverwriteConfig("test", "novel", direc, off, depth, nd, 8, seed=42),
                tiny_tok,
            )
        )
    return tuple(cells)


def test_overwrite_factorial_twins_are_multiset_matched(
    novel_factorial_cells: tuple[OverwriteWorldGroup, ...],
) -> None:
    for grp in novel_factorial_cells:
        for ex in grp.examples:
            assert (
                interpret_last_write(ex.events, ex.queried_object) == ex.correct_answer
            )
            assert all(
                mo == ex.measured_write_offsets[0] for mo in ex.measured_write_offsets
            )
            assert ex.query_key_to_end_offset == 1
        if grp.write_depth >= 2:
            # Twins share the exact token multiset but have opposite answers.
            assert Counter(grp.examples[0].token_ids) == Counter(
                grp.examples[2].token_ids
            )
            assert Counter(grp.examples[1].token_ids) == Counter(
                grp.examples[3].token_ids
            )
            assert grp.examples[0].correct_answer == grp.examples[1].correct_answer
            assert grp.examples[0].correct_answer != grp.examples[2].correct_answer
            assert grp.examples[2].correct_answer == grp.examples[3].correct_answer


def test_overwrite_factorial_defeats_shortcut_baselines(
    novel_factorial_cells: tuple[OverwriteWorldGroup, ...],
) -> None:
    sh = evaluate_overwrite_shortcuts(novel_factorial_cells)
    assert sh.query_blind_positional_twin <= 0.52
    assert sh.query_blind_object_slot_twin <= 0.52
    assert sh.query_blind_most_freq_obj_twin <= 0.52
    assert sh.query_blind_mention_obj_twin <= 0.52
    assert sh.prefix_no_final_twin <= 0.60
    assert sh.prefix_no_final_fourway <= 0.25
    assert sh.most_recent_comention_binary <= 0.65
    assert sh.most_recent_value_binary <= 0.60
    assert abs(sh.majority_binary - 0.5) <= 0.05


def test_overwrite_token_lag_is_uniform_across_cells(tiny_tok: Tokenizer) -> None:
    cells = tuple(
        g
        for d in (1, 2, 3, 4)
        for nd in (2, 4)
        for g in generate_overwrite_suite(
            OverwriteConfig("test", "novel", "fwd", 4, d, nd, 32, seed=42), tiny_tok
        )
    )
    lags = summarize_token_lag_by_cell(cells)
    assert len(lags) == 8
    assert len({(v["mean"], v["min"], v["max"]) for v in lags.values()}) == 1


def test_carrier_prefix_lookup_cannot_recover_the_answer(tiny_tok: Tokenizer) -> None:
    def _cells(split: OverwriteSplit) -> tuple[OverwriteWorldGroup, ...]:
        return tuple(
            g
            for d in (3, 4)
            for nd in (2, 4)
            for g in generate_overwrite_suite(
                OverwriteConfig(split, "familiar", "fwd", 4, d, nd, 16, seed=42),
                tiny_tok,
            )
        )

    cpl = evaluate_carrier_prefix_lookup(_cells("train"), _cells("dev"))
    assert cpl.num_ambiguous_train_keys > 0
    assert cpl.twin_acc < 0.65
    single_write = generate_overwrite_suite(
        OverwriteConfig("dev", "familiar", "fwd", 4, 1, 2, 8, seed=42), tiny_tok
    )
    assert (
        evaluate_carrier_prefix_lookup(single_write, single_write).num_eval_examples
        == 32
    )


def test_noop_overwrites_do_not_change_the_answer(tiny_tok: Tokenizer) -> None:
    noops = generate_noop_overwrite_suite(
        OverwriteConfig("dev", "familiar", "rev", 5, 3, 4, 6), tiny_tok
    )
    assert len(noops) == 6
    for ex in noops:
        assert ex.is_noop_order_invariant
        assert interpret_last_write(ex.events, ex.queried_object) == ex.correct_answer
