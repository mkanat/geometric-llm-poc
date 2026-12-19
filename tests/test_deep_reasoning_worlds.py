"""Tests for typed semantic World generators (`aro.data.deep_reasoning_worlds`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from aro.data.deep_reasoning_oracle import solve_world
from aro.data.deep_reasoning_worlds import (
    WorldGenConfig,
    generate_world_groups,
    pick_distinct,
)

if TYPE_CHECKING:
    from aro.data.deep_reasoning_worlds import FamilyName


def test_pick_distinct_determinism() -> None:
    pool = ("a", "b", "c", "d", "e")
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    assert pick_distinct(pool, 3, g1) == pick_distinct(pool, 3, g2)
    with pytest.raises(ValueError, match="Requested 6"):
        _ = pick_distinct(pool, 6, g1)


@pytest.mark.parametrize(
    ("family", "difficulty", "repeated_verbs", "match"),
    [
        ("atomic", 2, False, "difficulty 1..1"),
        ("long_retrieval", 4, False, "difficulty 1..1"),
        ("compositional_joins", 0, False, "difficulty 1..4"),
        ("compositional_joins", 5, False, "difficulty 1..4"),
        ("distributed_composition", 5, False, "difficulty 1..4"),
        ("recursive_syntax", 5, False, "difficulty 0..4"),
        ("state_updates", -1, False, "difficulty >= 0"),
        ("atomic", 1, True, "repeated_verbs"),
        ("state_updates", 2, True, "repeated_verbs"),
    ],
)
def test_generation_rejects_settings_the_family_would_ignore(
    family: FamilyName, difficulty: int, *, repeated_verbs: bool, match: str
) -> None:
    """Ignored or clamped settings would make the suite name misdescribe the generated prompts."""
    cfg = WorldGenConfig(family=family, num_groups=1, difficulty=difficulty, repeated_verbs=repeated_verbs)
    with pytest.raises(ValueError, match=match):
        _ = generate_world_groups(cfg)


@pytest.mark.parametrize(
    ("family", "difficulty", "variant", "repeated_verbs"),
    [
        ("atomic", 1, "default", False),
        ("atomic", 1, "color", False),
        ("atomic", 1, "possession", False),
        ("atomic", 1, "containment", False),
        ("atomic", 1, "location", False),
        ("atomic", 1, "action", False),
        ("long_retrieval", 1, "color", False),
        ("compositional_joins", 1, "mixed_relation", False),
        ("compositional_joins", 2, "mixed_relation", False),
        ("compositional_joins", 3, "mixed_relation", False),
        ("compositional_joins", 4, "mixed_relation", False),
        ("compositional_joins", 3, "same_relation", False),
        ("compositional_joins", 3, "mixed_direction", False),
        ("distributed_composition", 3, "default", False),
        ("state_updates", 0, "explicit_reassignment", False),
        ("state_updates", 4, "explicit_reassignment", False),
        ("state_updates", 4, "ownership_transfer", False),
        ("state_updates", 4, "pronoun_transfer", False),
        ("state_updates", 4, "composed_state", False),
        ("recursive_syntax", 0, "center_embedded", False),
        ("recursive_syntax", 2, "center_embedded", False),
        ("recursive_syntax", 2, "center_embedded", True),
        ("recursive_syntax", 3, "pp_control", False),
        ("recursive_syntax", 2, "flat_control", False),
        ("recursive_syntax", 2, "right_branching", False),
    ],
)
def test_world_generators_deterministic_and_oracle_exact(
    family: FamilyName,
    difficulty: int,
    variant: str,
    *,
    repeated_verbs: bool,
) -> None:
    cfg = WorldGenConfig(
        family=family,
        split="template_transfer",
        pool_split="test",
        num_groups=4,
        difficulty=difficulty,
        num_paths=2,
        seed=17,
        variant=variant,
        repeated_verbs=repeated_verbs,
    )
    groups_a = generate_world_groups(cfg)
    groups_b = generate_world_groups(cfg)
    assert groups_a == groups_b
    for grp in groups_a:
        assert len(grp.variations) == 4
        for w in grp.variations:
            assert solve_world(w) == w.correct_answer
            assert w.foil_answer != w.correct_answer
        for cw in grp.constituent_worlds:
            assert solve_world(cw) == cw.correct_answer


@pytest.mark.parametrize(
    ("family", "message"),
    [
        ("atomic", "Unknown atomic relation variant"),
        ("long_retrieval", "Unknown atomic relation variant"),
        ("compositional_joins", "Unknown join variant"),
        ("distributed_composition", "Unknown join variant"),
        ("state_updates", "Unknown state-update variant"),
        ("recursive_syntax", "Unknown syntax variant"),
    ],
)
def test_world_generator_rejects_unknown_variant(
    family: FamilyName, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = generate_world_groups(WorldGenConfig(family=family, difficulty=1, variant="bogus"))


def test_intermediate_edge_counterfactual_preserves_first_and_terminal_edges() -> None:
    groups = generate_world_groups(
        WorldGenConfig(
            family="compositional_joins",
            difficulty=3,
            num_paths=2,
            variant="mixed_relation",
            num_groups=2,
        )
    )
    grp = groups[0]
    w0, _, w2, _ = grp.variations
    assert w0.correct_answer != w2.correct_answer
    # Layer 0 (possession) and Layer 2 (color) edges are identical; ONLY Layer 1 (containment) swapped!
    e0_l0 = {(e.head, e.tail) for e in w0.relations if e.depth_level == 0}
    e2_l0 = {(e.head, e.tail) for e in w2.relations if e.depth_level == 0}
    e0_l2 = {(e.head, e.tail) for e in w0.relations if e.depth_level == 2}
    e2_l2 = {(e.head, e.tail) for e in w2.relations if e.depth_level == 2}
    e0_l1 = {(e.head, e.tail) for e in w0.relations if e.depth_level == 1}
    e2_l1 = {(e.head, e.tail) for e in w2.relations if e.depth_level == 1}
    assert e0_l0 == e2_l0
    assert e0_l2 == e2_l2
    assert e0_l1 != e2_l1
