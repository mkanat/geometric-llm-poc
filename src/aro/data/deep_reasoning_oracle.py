"""Independent symbolic world solver, prompt validator, and cheap heuristic baselines.

Guarantees that every rendered example in ARO Deep Reasoning Evaluation v1:
  1. Matches an independent symbolic derivation over `world.relations` / `world.ordered_events`.
  2. Has single-token, distinct, boundary-preserving candidate BPE IDs.
  3. Has zero accidental answer/entity leakage inside clean background passages.
  4. Is audited against 6 cheap non-recursive heuristic baselines (first, last, frequency,
     nearest-to-queried-entity, single-edge oracle, latest relevant clause) so accidental
     shortcuts are caught immediately. (No separate nearest-to-question baseline: the correct and
     foil answers never appear in the question, so it would always equal `last_candidate`.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aro.data.deep_reasoning_background import contains_forbidden_word
from aro.data.deep_reasoning_templates import verify_candidate_tokenization

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.deep_reasoning_background import BackgroundExcerpt
    from aro.data.deep_reasoning_worlds import RelationEdge, World


@dataclass(frozen=True, slots=True)
class RenderedExample:
    """One rendered natural-language prompt paired with its semantic world and span metadata."""

    example_id: str
    world: World
    prompt: str
    question_text: str
    fact_prefix_tokens: int
    total_tokens: int
    correct_token_id: int
    foil_token_id: int
    candidate_token_ids: tuple[int, ...]
    supporting_token_spans: tuple[tuple[int, int], ...]
    intermediate_token_spans: tuple[tuple[int, int], ...]
    distractor_token_spans: tuple[tuple[int, int], ...]
    background: BackgroundExcerpt | None = None


@dataclass(frozen=True, slots=True)
class CounterfactualGroup:
    """Rendered counterbalanced world group + optional rendered constituent single-edge queries."""

    group_id: str
    family: str
    split: str
    difficulty: int
    counterfactual_kind: str
    examples: tuple[RenderedExample, ...]
    constituent_examples: tuple[RenderedExample, ...] = ()


@dataclass(frozen=True, slots=True)
class HeuristicBaselineReport:
    """Accuracy of 6 cheap non-recursive heuristics on a rendered counterfactual suite."""

    num_examples: int
    first_candidate: float
    last_candidate: float
    most_frequent_candidate: float
    nearest_to_queried_entity: float
    single_edge_oracle: float
    latest_relevant_assignment: float


def _match_edge(
    edges: tuple[RelationEdge, ...],
    node: str,
    rel: str,
    direction: str,
    verb: str = "",
) -> RelationEdge:
    matches = [
        e
        for e in edges
        if e.relation == rel
        and (not verb or e.verb == verb)
        and ((e.head == node) if direction == "forward" else (e.tail == node))
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected unique edge for node={node!r} rel={rel!r} dir={direction!r} verb={verb!r}; found {len(matches)}"
        )
    return matches[0]


def solve_world(world: World) -> str:
    """Independently derive the exact answer from `world.relations`, `world.ordered_events`, and `world.query`."""
    q = world.query
    if q.query_kind in {"direct_edge", "syntax_clause"}:
        edge = _match_edge(world.relations, q.start_entity, q.relation_chain[0], q.direction, verb=q.verb)
        return edge.tail if q.direction == "forward" else edge.head

    if q.query_kind == "path_join":
        cur = q.start_entity
        for rel in q.relation_chain:
            edge = _match_edge(world.relations, cur, rel, q.direction)
            cur = edge.tail if q.direction == "forward" else edge.head
        return cur

    # Sequential state execution (`state_value`, `state_owner`, `state_composed`)
    state: dict[str, str] = {}
    for ev in sorted(world.ordered_events, key=lambda e: e.step):
        if ev.event_kind == "assign":
            state[ev.item] = ev.target
        elif ev.event_kind == "transfer":
            if state.get(ev.item) != ev.actor:
                raise ValueError(
                    f"Chronologically infeasible transfer at step {ev.step}: {ev.actor!r} does not hold {ev.item!r}"
                )
            state[ev.item] = ev.target
    if q.start_entity not in state:
        raise ValueError(f"Queried item {q.start_entity!r} never initialized in ordered_events")
    cur_val = state[q.start_entity]
    if q.query_kind == "state_composed":
        loc_edge = _match_edge(world.relations, cur_val, q.relation_chain[-1], "forward")
        return loc_edge.tail
    return cur_val


def validate_rendered_example(example: RenderedExample, tokenizer: Tokenizer) -> None:
    """Assert symbolic oracle agreement, exact BPE tokenization, and clean background integrity."""
    derived = solve_world(example.world)
    if derived != example.world.correct_answer:
        raise ValueError(
            f"Oracle mismatch on {example.example_id}: derived={derived!r} != label={example.world.correct_answer!r}"
        )
    if example.world.foil_answer == example.world.correct_answer:
        raise ValueError(f"Degenerate foil == correct on {example.example_id}: {derived!r}")

    cand_ids = verify_candidate_tokenization(tokenizer, example.prompt, example.world.candidate_answers)
    if cand_ids != example.candidate_token_ids:
        raise ValueError(f"Stored candidate_token_ids mismatch on {example.example_id}")
    if example.correct_token_id not in cand_ids or example.foil_token_id not in cand_ids:
        raise ValueError(f"Correct/foil token ID missing from candidate_token_ids on {example.example_id}")
    if example.background is not None and example.background.text:
        forb = frozenset(w.lower() for w in (*example.world.entities, *example.world.candidate_answers))
        if contains_forbidden_word(example.background.text, forb):
            raise ValueError(f"Accidental entity/answer leak in clean background on {example.example_id}")


def validate_counterfactual_group(group: CounterfactualGroup, tokenizer: Tokenizer) -> None:
    """Validate every example in `group` and verify balanced answer/counterfactual integrity."""
    if len(group.examples) < 2:
        raise ValueError(f"Counterfactual group {group.group_id} must contain at least 2 variations")
    for ex in group.examples:
        validate_rendered_example(ex, tokenizer)
    for ex in group.constituent_examples:
        validate_rendered_example(ex, tokenizer)

    answers = [ex.world.correct_answer for ex in group.examples]
    if len(set(answers)) < 2:
        raise ValueError(f"Counterfactual group {group.group_id} has constant answer {answers[0]!r}")
    # Verify twin pairs share identical question text whenever counterfactual changes the answer
    if len(group.examples) == 4:
        e0, e1, e2, e3 = group.examples
        if e0.question_text != e2.question_text or e1.question_text != e3.question_text:
            raise ValueError(f"Question text drifted across counterfactual twins in {group.group_id}")
        if e0.world.correct_answer == e2.world.correct_answer or e1.world.correct_answer == e3.world.correct_answer:
            raise ValueError(f"Counterfactual swap failed to flip answer in {group.group_id}")


def _word_positions(text: str) -> list[tuple[int, str]]:
    return [(idx, m.group(0).lower()) for idx, m in enumerate(re.finditer(r"[A-Za-z]+", text))]


def _predict_single_edge_oracle(world: World) -> str:
    """Cheap baseline that can only traverse a single direct edge from `start_entity`."""
    q = world.query
    if q.query_kind in {"direct_edge", "syntax_clause"}:
        return solve_world(world)
    if q.query_kind == "path_join" and len(q.relation_chain) == 1:
        return solve_world(world)
    return world.foil_answer


def _predict_latest_relevant(world: World) -> str:
    """Cheap baseline that only reads the last event mentioning `start_entity`."""
    q = world.query
    if q.query_kind in {"state_value", "state_owner"}:
        relevant = [e for e in sorted(world.ordered_events, key=lambda x: x.step) if e.item == q.start_entity and e.event_kind != "noop"]
        return relevant[-1].target if relevant else world.foil_answer
    return world.foil_answer


def _score_binary_heuristic(choice_a: float, choice_b: float) -> float:
    if choice_a < choice_b:
        return 1.0
    if choice_a > choice_b:
        return 0.0
    return 0.5


def _score_one_example_heuristics(ex: RenderedExample) -> tuple[float, float, float, float, float, float]:
    w_pos = _word_positions(ex.prompt)
    c_ok = ex.world.correct_answer.lower()
    c_bad = ex.world.foil_answer.lower()
    ent_lo = ex.world.query.start_entity.lower()

    pos_ok = [p for p, w in w_pos if w == c_ok]
    pos_bad = [p for p, w in w_pos if w == c_bad]
    pos_ent = [p for p, w in w_pos if w == ent_lo]

    f_score = _score_binary_heuristic(float(pos_ok[0]) if pos_ok else 1e9, float(pos_bad[0]) if pos_bad else 1e9)
    l_score = _score_binary_heuristic(float(-pos_ok[-1]) if pos_ok else 1e9, float(-pos_bad[-1]) if pos_bad else 1e9)
    freq_score = _score_binary_heuristic(float(-len(pos_ok)), float(-len(pos_bad)))
    d_ok = min((abs(p - pe) for p in pos_ok for pe in pos_ent), default=10**9)
    d_bad = min((abs(p - pe) for p in pos_bad for pe in pos_ent), default=10**9)
    near_e_score = _score_binary_heuristic(float(d_ok), float(d_bad))
    one_edge = 1.0 if _predict_single_edge_oracle(ex.world) == ex.world.correct_answer else 0.0
    latest = 1.0 if _predict_latest_relevant(ex.world) == ex.world.correct_answer else 0.0
    return f_score, l_score, freq_score, near_e_score, one_edge, latest


def evaluate_heuristic_baselines(groups: tuple[CounterfactualGroup, ...]) -> HeuristicBaselineReport:
    """Evaluate 6 cheap non-recursive heuristics across all primary variations in `groups`."""
    examples = [ex for g in groups for ex in g.examples]
    n = float(max(1, len(examples)))
    totals = [0.0] * 6
    for ex in examples:
        scores = _score_one_example_heuristics(ex)
        for i, val in enumerate(scores):
            totals[i] += val
    return HeuristicBaselineReport(
        num_examples=len(examples),
        first_candidate=totals[0] / n,
        last_candidate=totals[1] / n,
        most_frequent_candidate=totals[2] / n,
        nearest_to_queried_entity=totals[3] / n,
        single_edge_oracle=totals[4] / n,
        latest_relevant_assignment=totals[5] / n,
    )
