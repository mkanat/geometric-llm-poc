"""Tests for the symbolic world oracle, validators, and cheap heuristic baselines."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from aro.data.deep_reasoning import DeepSuiteConfig, build_deep_reasoning_suite
from aro.data.deep_reasoning_background import BackgroundExcerpt
from aro.data.deep_reasoning_oracle import (
    CounterfactualGroup,
    evaluate_heuristic_baselines,
    solve_world,
    validate_counterfactual_group,
    validate_rendered_example,
)
from aro.data.deep_reasoning_worlds import (
    OrderedEvent,
    RelationEdge,
    World,
    WorldQuery,
)

_TOKENIZER_PATH = Path(__file__).parent / "testdata" / "tokenizer.json"


def _load_tok() -> Tokenizer:
    return Tokenizer.from_file(str(_TOKENIZER_PATH))


def test_oracle_error_paths_ambiguous_infeasible_and_missing() -> None:
    # Ambiguous duplicate edge
    w_dup = World(
        world_id="dup",
        family="atomic",
        split="template_transfer",
        pool_split="test",
        difficulty=1,
        entities=("a", "b", "c"),
        relations=(
            RelationEdge("e0", "a", "color", "b"),
            RelationEdge("e1", "a", "color", "c"),
        ),
        ordered_events=(),
        query=WorldQuery("direct_edge", "a", ("color",), "forward"),
        correct_answer="b",
        foil_answer="c",
        candidate_answers=("b", "c"),
        supporting_edges=("e0",),
        required_path=("a", "b"),
    )
    with pytest.raises(ValueError, match="Expected unique edge"):
        _ = solve_world(w_dup)

    # Infeasible transfer (wrong actor holds item)
    w_bad_ev = World(
        world_id="bad_ev",
        family="state_updates",
        split="template_transfer",
        pool_split="test",
        difficulty=1,
        entities=("Mary", "Ella", "coin"),
        relations=(),
        ordered_events=(
            OrderedEvent(0, "assign", "Mary", "coin", "Mary"),
            OrderedEvent(1, "transfer", "Ella", "coin", "Mary"),
        ),
        query=WorldQuery("state_owner", "coin", ("possession",), "forward"),
        correct_answer="Mary",
        foil_answer="Ella",
        candidate_answers=("Mary", "Ella"),
        supporting_edges=("ev_0",),
        required_path=("coin", "Mary"),
    )
    with pytest.raises(ValueError, match="Chronologically infeasible transfer"):
        _ = solve_world(w_bad_ev)

    # Uninitialized item in events
    w_uninit = replace(
        w_bad_ev, ordered_events=(OrderedEvent(0, "noop", "Mary", "coin", "hall"),)
    )
    with pytest.raises(ValueError, match="never initialized"):
        _ = solve_world(w_uninit)


def test_validate_rendered_example_and_group_error_branches() -> None:
    tok = _load_tok()
    suite = build_deep_reasoning_suite(
        DeepSuiteConfig(
            "compositional_joins", split="template_transfer", difficulty=3, num_groups=2
        ),
        tok,
    )
    grp = suite.groups[0]
    ex = grp.examples[0]

    # Oracle mismatch
    bad_ans = replace(ex, world=replace(ex.world, correct_answer=ex.world.foil_answer))
    with pytest.raises(ValueError, match="Oracle mismatch"):
        validate_rendered_example(bad_ans, tok)

    # Degenerate foil == correct
    bad_foil = replace(ex, world=replace(ex.world, foil_answer=ex.world.correct_answer))
    with pytest.raises(ValueError, match="Degenerate foil"):
        validate_rendered_example(bad_foil, tok)

    # Candidate ID mismatch
    bad_cids = replace(ex, candidate_token_ids=(999999, 999998))
    with pytest.raises(ValueError, match="candidate_token_ids mismatch"):
        validate_rendered_example(bad_cids, tok)

    # Missing correct token ID
    bad_ok_id = replace(ex, correct_token_id=999999)
    with pytest.raises(ValueError, match="Correct/foil token ID missing"):
        validate_rendered_example(bad_ok_id, tok)

    # Background answer leakage
    leaky_bg = BackgroundExcerpt(
        "neutral_synthetic",
        "test",
        f"The {ex.world.correct_answer} sat there.",
        6,
        (),
        (),
        "abc",
    )
    with pytest.raises(ValueError, match="Accidental entity/answer leak"):
        validate_rendered_example(replace(ex, background=leaky_bg), tok)

    # Group too small
    with pytest.raises(ValueError, match="at least 2 variations"):
        validate_counterfactual_group(replace(grp, examples=(ex,)), tok)

    # Constant answer across group
    with pytest.raises(ValueError, match="constant answer"):
        validate_counterfactual_group(replace(grp, examples=(ex, ex)), tok)

    # Question text drift across twins
    drifted = replace(
        grp.examples[2], question_text=grp.examples[2].question_text + " "
    )
    with pytest.raises(ValueError, match="Question text drifted"):
        validate_counterfactual_group(
            replace(
                grp,
                examples=(grp.examples[0], grp.examples[1], drifted, grp.examples[3]),
            ),
            tok,
        )

    # Counterfactual fails to flip answer (swap 0 and 2 so e0.ans == e2.ans while keeping 2 distinct answers overall)
    bad_flip = CounterfactualGroup(
        group_id=grp.group_id,
        family=grp.family,
        split=grp.split,
        difficulty=grp.difficulty,
        counterfactual_kind=grp.counterfactual_kind,
        examples=(grp.examples[0], grp.examples[1], grp.examples[0], grp.examples[3]),
    )
    with pytest.raises(ValueError, match="failed to flip answer"):
        validate_counterfactual_group(bad_flip, tok)

    # Valid 2-variation counterfactual group covers the non-4-variation branch
    two_var = CounterfactualGroup(
        group_id="two_ok",
        family=grp.family,
        split=grp.split,
        difficulty=grp.difficulty,
        counterfactual_kind=grp.counterfactual_kind,
        examples=(grp.examples[0], grp.examples[2]),
    )
    validate_counterfactual_group(two_var, tok)


@pytest.mark.parametrize(
    "cfg",
    [
        DeepSuiteConfig("atomic", difficulty=1, num_groups=10),
        DeepSuiteConfig("compositional_joins", difficulty=3, num_groups=4),
        DeepSuiteConfig(
            "compositional_joins", difficulty=2, num_groups=4, variant="mixed_direction"
        ),
        DeepSuiteConfig("state_updates", difficulty=2, num_groups=4),
        DeepSuiteConfig(
            "state_updates", difficulty=2, num_groups=4, variant="composed_state"
        ),
        DeepSuiteConfig("recursive_syntax", difficulty=2, num_groups=6),
    ],
)
def test_answers_never_appear_in_question_text(cfg: DeepSuiteConfig) -> None:
    """A nearest-to-question baseline would reduce to `last_candidate`, so none is reported."""
    suite = build_deep_reasoning_suite(cfg, _load_tok())
    for grp in suite.groups:
        for ex in grp.examples:
            q_words = {
                m.group(0).lower() for m in re.finditer(r"[A-Za-z]+", ex.question_text)
            }
            assert ex.world.correct_answer.lower() not in q_words
            assert ex.world.foil_answer.lower() not in q_words


def test_heuristics_on_single_edge_and_no_event_branches() -> None:
    tok = _load_tok()
    s1 = build_deep_reasoning_suite(
        DeepSuiteConfig("compositional_joins", difficulty=1, num_groups=2), tok
    )
    h1 = evaluate_heuristic_baselines(s1.groups)
    assert h1.single_edge_oracle == pytest.approx(1.0)
    assert h1.first_candidate == pytest.approx(0.5)
    assert h1.last_candidate == pytest.approx(0.5)
    assert h1.most_frequent_candidate == pytest.approx(0.5)

    # Equal-score tie branch (0.5) when prompt has neither candidate
    ex = s1.groups[0].examples[0]
    stripped = replace(ex, prompt="Empty neutral prompt.")
    h_tie = evaluate_heuristic_baselines(
        (replace(s1.groups[0], examples=(stripped, stripped)),)
    )
    assert h_tie.first_candidate == pytest.approx(0.5)
    assert h_tie.most_frequent_candidate == pytest.approx(0.5)

    # Latest-relevant fallback on state_updates with empty events
    s_u = build_deep_reasoning_suite(
        DeepSuiteConfig(
            "state_updates", difficulty=0, variant="ownership_transfer", num_groups=2
        ),
        tok,
    )
    ex_u = s_u.groups[0].examples[0]
    empty_ev_ex = replace(ex_u, world=replace(ex_u.world, ordered_events=()))
    h_empty = evaluate_heuristic_baselines(
        (replace(s_u.groups[0], examples=(empty_ev_ex, empty_ev_ex)),)
    )
    assert h_empty.latest_relevant_assignment == pytest.approx(0.0)
