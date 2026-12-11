"""Natural-language reasoning and distant-context benchmark suites for Track 2B.

Preserves the original Track 2B minimal-pair suites for continuity alongside
strengthened counterbalanced 2x2 suites (eliminating recency and frequency
shortcuts) and explicit distant-information retrieval probes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MinimalPair:
    """One natural-language minimal pair `(prompt, correct_cont, wrong_cont)`."""

    prompt: str
    correct: str
    wrong: str


@dataclass(frozen=True, slots=True)
class CounterbalancedScenario:
    """Group of matched variations testing logical consistency under swaps and role flips."""

    scenario_id: str
    variations: tuple[MinimalPair, ...]


def build_contradiction_pairs() -> list[MinimalPair]:
    """Build 24 zero-shot consistency vs. direct contradiction minimal pairs (legacy suite)."""
    names = ("Lily", "Tom", "Sam", "Mia", "Ben", "Lucy")
    templates = (
        ("{n} was very happy, so {n} was not", " sad", " happy"),
        ("{n} lost the red ball, so {n} felt very", " sad", " happy"),
        ("{n} was very hungry, so mom gave {n} some", " food", " sleep"),
        ("The sun was big and bright, and the sky was", " blue", " black"),
    )
    return [
        MinimalPair(prompt=tmpl.format(n=name), correct=good, wrong=bad)
        for name in names
        for tmpl, good, bad in templates
    ]


def build_transitivity_pairs() -> list[MinimalPair]:
    """Build 32 zero-shot 2-hop relational transitivity pairs (legacy suite)."""
    triples = (
        ("bear", "dog", "cat"),
        ("lion", "rabbit", "mouse"),
        ("dog", "duck", "frog"),
        ("bird", "fish", "mouse"),
    )
    relations = (
        ("bigger", "biggest", "smallest"),
        ("taller", "tallest", "shortest"),
        ("faster", "fastest", "slowest"),
        ("older", "oldest", "youngest"),
    )
    pairs: list[MinimalPair] = []
    for a, b, c in triples:
        for comp, sup_hi, sup_lo in relations:
            ctx = f"The {a} was {comp} than the {b}. The {b} was {comp} than the {c}."
            pairs.extend(
                [
                    MinimalPair(
                        prompt=f"{ctx} The {sup_hi} animal was the",
                        correct=f" {a}",
                        wrong=f" {c}",
                    ),
                    MinimalPair(
                        prompt=f"{ctx} The {sup_lo} animal was the",
                        correct=f" {c}",
                        wrong=f" {a}",
                    ),
                ]
            )
    return pairs


def build_entity_binding_pairs() -> list[MinimalPair]:
    """Build 32 multi-entity attribute-binding pairs under 3 distractors (legacy suite)."""
    stories = (
        (
            ("Lily", "red", "ball"),
            ("Tom", "blue", "hat"),
            ("Ben", "green", "cup"),
            ("Max", "yellow", "toy"),
        ),
        (
            ("Mia", "pink", "bag"),
            ("Sam", "white", "boat"),
            ("Anna", "black", "car"),
            ("Tim", "brown", "book"),
        ),
        (
            ("Jack", "green", "kite"),
            ("Lucy", "red", "cake"),
            ("Emma", "blue", "drum"),
            ("Leo", "yellow", "box"),
        ),
        (
            ("Tom", "white", "hat"),
            ("Lily", "brown", "bag"),
            ("Max", "pink", "cup"),
            ("Mia", "green", "ball"),
        ),
    )
    pairs: list[MinimalPair] = []
    for entities in stories:
        ctx = " ".join(f"{name} had a {color} {obj}." for name, color, obj in entities)
        for idx, (name, color, obj) in enumerate(entities):
            wrong_color = entities[(idx + 1) % len(entities)][1]
            wrong_obj = entities[(idx + 2) % len(entities)][2]
            pairs.extend(
                [
                    MinimalPair(
                        prompt=f"{ctx} {name} looked at the {obj}. The {obj} was",
                        correct=f" {color}",
                        wrong=f" {wrong_color}",
                    ),
                    MinimalPair(
                        prompt=f"{ctx} {name} wanted to play with the {color}",
                        correct=f" {obj}",
                        wrong=f" {wrong_obj}",
                    ),
                ]
            )
    return pairs


def build_role_comprehension_pairs() -> list[MinimalPair]:
    """Build 24 asymmetric subject/object role pairs (legacy suite; kept for continuity)."""
    animal_pairs = (
        ("dog", "cat"),
        ("bear", "rabbit"),
        ("lion", "mouse"),
        ("bird", "frog"),
    )
    name_pairs = (
        ("Lily", "Tom", "ball"),
        ("Sam", "Mia", "hat"),
        ("Ben", "Anna", "book"),
        ("Jack", "Lucy", "cake"),
    )
    pairs: list[MinimalPair] = []
    for a, b in animal_pairs:
        pairs.extend(
            [
                MinimalPair(
                    prompt=f"The big {a} chased the little {b}. The animal that ran away was the",
                    correct=f" {b}",
                    wrong=f" {a}",
                ),
                MinimalPair(
                    prompt=f"The big {a} helped the little {b}. The animal that said thank you was the",
                    correct=f" {b}",
                    wrong=f" {a}",
                ),
            ]
        )
    for giver, recv, obj in name_pairs:
        pairs.extend(
            [
                MinimalPair(
                    prompt=f"{giver} gave a red {obj} to {recv}. Now the {obj} belongs to",
                    correct=f" {recv}",
                    wrong=f" {giver}",
                ),
                MinimalPair(
                    prompt=f"{giver} made a warm cake for {recv}. The one who ate the cake was",
                    correct=f" {recv}",
                    wrong=f" {giver}",
                ),
                MinimalPair(
                    prompt=f"{giver} read a funny book to {recv}. The one who listened was",
                    correct=f" {recv}",
                    wrong=f" {giver}",
                ),
                MinimalPair(
                    prompt=f"{giver} found a blue {obj} and gave it to {recv}. Now {recv} has a",
                    correct=f" {obj}",
                    wrong=" tree",
                ),
            ]
        )
    return pairs


def build_counterbalanced_role_scenarios() -> list[CounterbalancedScenario]:
    """Build 20 counterbalanced 2x2 role scenarios (80 questions; zero recency shortcut).

    Each scenario swaps `(A, B) <-> (B, A)` AND queries both the agent/giver and
    patient/receiver roles. Pure recency, earliest-mention, or lexical-frequency
    heuristics score 50% per-question and 0/20 on all-four consistency.
    """
    animal_specs = (
        ("dog", "cat", "chased", "chased the other", "ran away"),
        ("bear", "rabbit", "chased", "chased the other", "ran away"),
        ("lion", "mouse", "chased", "chased the other", "ran away"),
        ("bird", "frog", "chased", "chased the other", "ran away"),
        ("duck", "fish", "chased", "chased the other", "ran away"),
        ("dog", "cat", "helped", "was kind and helped", "said thank you"),
        ("bear", "rabbit", "helped", "was kind and helped", "said thank you"),
        ("lion", "mouse", "helped", "was kind and helped", "said thank you"),
        ("bird", "frog", "helped", "was kind and helped", "said thank you"),
        ("duck", "fish", "helped", "was kind and helped", "said thank you"),
    )
    scenarios: list[CounterbalancedScenario] = []
    for idx, (a, b, verb, q_agent, q_patient) in enumerate(animal_specs):
        variations = (
            MinimalPair(
                prompt=f"The big {a} {verb} the little {b}. The animal that {q_agent} was the",
                correct=f" {a}",
                wrong=f" {b}",
            ),
            MinimalPair(
                prompt=f"The big {a} {verb} the little {b}. The animal that {q_patient} was the",
                correct=f" {b}",
                wrong=f" {a}",
            ),
            MinimalPair(
                prompt=f"The big {b} {verb} the little {a}. The animal that {q_agent} was the",
                correct=f" {b}",
                wrong=f" {a}",
            ),
            MinimalPair(
                prompt=f"The big {b} {verb} the little {a}. The animal that {q_patient} was the",
                correct=f" {a}",
                wrong=f" {b}",
            ),
        )
        scenarios.append(
            CounterbalancedScenario(
                scenario_id=f"role_animal_{idx:02d}_{a}_{b}_{verb}",
                variations=variations,
            )
        )

    person_specs = (
        ("Lily", "Tom", "gave a red ball to", "gave the ball", "now has the ball"),
        ("Sam", "Mia", "gave a blue hat to", "gave the hat", "now has the hat"),
        ("Ben", "Anna", "gave a green book to", "gave the book", "now has the book"),
        ("Jack", "Lucy", "gave a yellow toy to", "gave the toy", "now has the toy"),
        ("Max", "Emma", "made a warm cake for", "made the cake", "ate the cake"),
        ("Tim", "Leo", "made a warm cake for", "made the cake", "ate the cake"),
        ("Lily", "Ben", "read a funny book to", "read the book", "listened to the book"),
        ("Mia", "Jack", "read a funny book to", "read the book", "listened to the book"),
        ("Sam", "Lucy", "found a nice kite for", "found the kite", "got the kite"),
        ("Anna", "Max", "found a nice drum for", "found the drum", "got the drum"),
    )
    for idx, (a, b, action, q_giver, q_recv) in enumerate(person_specs):
        variations = (
            MinimalPair(
                prompt=f"{a} {action} {b}. The one who {q_giver} was",
                correct=f" {a}",
                wrong=f" {b}",
            ),
            MinimalPair(
                prompt=f"{a} {action} {b}. The one who {q_recv} was",
                correct=f" {b}",
                wrong=f" {a}",
            ),
            MinimalPair(
                prompt=f"{b} {action} {a}. The one who {q_giver} was",
                correct=f" {b}",
                wrong=f" {a}",
            ),
            MinimalPair(
                prompt=f"{b} {action} {a}. The one who {q_recv} was",
                correct=f" {a}",
                wrong=f" {b}",
            ),
        )
        scenarios.append(
            CounterbalancedScenario(
                scenario_id=f"role_person_{idx:02d}_{a}_{b}",
                variations=variations,
            )
        )
    return scenarios


def build_counterbalanced_transitivity_scenarios() -> list[CounterbalancedScenario]:
    """Build 16 counterbalanced 2-hop transitivity scenarios (64 questions).

    Swaps `(A > B > C) <-> (C > B > A)` and queries both extremes (`sup_hi`, `sup_lo`),
    eliminating animal-frequency and recency shortcuts.
    """
    triples = (
        ("bear", "dog", "cat"),
        ("lion", "rabbit", "mouse"),
        ("dog", "duck", "frog"),
        ("bird", "fish", "mouse"),
    )
    relations = (
        ("bigger", "biggest", "smallest"),
        ("taller", "tallest", "shortest"),
        ("faster", "fastest", "slowest"),
        ("older", "oldest", "youngest"),
    )
    scenarios: list[CounterbalancedScenario] = []
    for a, b, c in triples:
        for comp, sup_hi, sup_lo in relations:
            fwd = f"The {a} was {comp} than the {b}. The {b} was {comp} than the {c}."
            rev = f"The {c} was {comp} than the {b}. The {b} was {comp} than the {a}."
            variations = (
                MinimalPair(
                    prompt=f"{fwd} The {sup_hi} animal was the",
                    correct=f" {a}",
                    wrong=f" {c}",
                ),
                MinimalPair(
                    prompt=f"{fwd} The {sup_lo} animal was the",
                    correct=f" {c}",
                    wrong=f" {a}",
                ),
                MinimalPair(
                    prompt=f"{rev} The {sup_hi} animal was the",
                    correct=f" {c}",
                    wrong=f" {a}",
                ),
                MinimalPair(
                    prompt=f"{rev} The {sup_lo} animal was the",
                    correct=f" {a}",
                    wrong=f" {c}",
                ),
            )
            scenarios.append(
                CounterbalancedScenario(
                    scenario_id=f"trans_{a}_{b}_{c}_{comp}",
                    variations=variations,
                )
            )
    return scenarios


def build_counterbalanced_binding_scenarios() -> list[CounterbalancedScenario]:
    """Build 16 counterbalanced attribute-binding scenarios (64 questions).

    Swaps colors between two queried entities under two additional distractors so
    color-frequency priors (e.g. preferring 'red') score 0/16 on all-four consistency.
    """
    specs = (
        (("Lily", "ball"), ("Tom", "hat"), ("red", "blue"), ("Ben", "green", "cup"), ("Max", "yellow", "toy")),
        (("Mia", "bag"), ("Sam", "boat"), ("pink", "white"), ("Anna", "black", "car"), ("Tim", "brown", "book")),
        (("Jack", "kite"), ("Lucy", "cake"), ("green", "red"), ("Emma", "blue", "drum"), ("Leo", "yellow", "box")),
        (("Tom", "hat"), ("Lily", "bag"), ("white", "brown"), ("Max", "pink", "cup"), ("Mia", "green", "ball")),
        (("Ben", "cup"), ("Max", "toy"), ("blue", "yellow"), ("Lily", "red", "ball"), ("Tom", "green", "hat")),
        (("Anna", "car"), ("Tim", "book"), ("black", "pink"), ("Mia", "white", "bag"), ("Sam", "brown", "boat")),
        (("Emma", "drum"), ("Leo", "box"), ("yellow", "green"), ("Jack", "red", "kite"), ("Lucy", "blue", "cake")),
        (("Sam", "ball"), ("Ben", "kite"), ("red", "yellow"), ("Anna", "blue", "hat"), ("Emma", "white", "cup")),
        (("Lily", "book"), ("Mia", "cake"), ("blue", "pink"), ("Jack", "brown", "toy"), ("Leo", "green", "bag")),
        (("Max", "boat"), ("Tim", "drum"), ("green", "white"), ("Tom", "black", "car"), ("Lucy", "red", "box")),
        (("Jack", "hat"), ("Anna", "cup"), ("brown", "blue"), ("Sam", "yellow", "ball"), ("Mia", "pink", "kite")),
        (("Lucy", "toy"), ("Emma", "bag"), ("red", "black"), ("Ben", "green", "boat"), ("Tim", "white", "cake")),
        (("Tom", "car"), ("Leo", "ball"), ("pink", "green"), ("Lily", "blue", "drum"), ("Max", "brown", "book")),
        (("Mia", "box"), ("Ben", "hat"), ("white", "red"), ("Anna", "yellow", "toy"), ("Jack", "black", "cup")),
        (("Sam", "cake"), ("Emma", "book"), ("yellow", "brown"), ("Lucy", "pink", "bag"), ("Tim", "blue", "kite")),
        (("Max", "kite"), ("Lily", "drum"), ("black", "blue"), ("Leo", "red", "hat"), ("Tom", "green", "boat")),
    )
    scenarios: list[CounterbalancedScenario] = []
    for idx, ((n1, o1), (n2, o2), (c1, c2), d1, d2) in enumerate(specs):
        distractors = f"{d1[0]} had a {d1[1]} {d1[2]}. {d2[0]} had a {d2[1]} {d2[2]}."
        ctx_a = f"{n1} had a {c1} {o1}. {n2} had a {c2} {o2}. {distractors}"
        ctx_b = f"{n1} had a {c2} {o1}. {n2} had a {c1} {o2}. {distractors}"
        variations = (
            MinimalPair(
                prompt=f"{ctx_a} {n1} looked at the {o1}. The {o1} was",
                correct=f" {c1}",
                wrong=f" {c2}",
            ),
            MinimalPair(
                prompt=f"{ctx_a} {n2} looked at the {o2}. The {o2} was",
                correct=f" {c2}",
                wrong=f" {c1}",
            ),
            MinimalPair(
                prompt=f"{ctx_b} {n1} looked at the {o1}. The {o1} was",
                correct=f" {c2}",
                wrong=f" {c1}",
            ),
            MinimalPair(
                prompt=f"{ctx_b} {n2} looked at the {o2}. The {o2} was",
                correct=f" {c1}",
                wrong=f" {c2}",
            ),
        )
        scenarios.append(
            CounterbalancedScenario(
                scenario_id=f"bind_{idx:02d}_{o1}_{o2}_{c1}_{c2}",
                variations=variations,
            )
        )
    return scenarios


_NEUTRAL_FILLER_BLOCK = (
    "The sun was warm and bright in the sky. "
    "The wind blew softly through the tall old trees in the park. "
    "Many children laughed and played together all afternoon. "
    "The gentle clouds moved slowly across the quiet hills. "
    "Everyone walked along the path and enjoyed the sunny day."
)


def build_distant_retrieval_scenarios(*, filler_repeats: int) -> list[CounterbalancedScenario]:
    """Build 12 counterbalanced 2-way swapped distant-information retrieval scenarios.

    Places a fact at the very beginning of the context followed by `filler_repeats`
    blocks of neutral TinyStories-style prose (zero color/object/name leakage), then
    queries the distant attribute at the end. Swapping the two colors guarantees
    frequency priors score 0/12 on paired consistency.
    """
    specs = (
        ("Lily", "ball", "red", "blue"),
        ("Tom", "hat", "blue", "green"),
        ("Sam", "cup", "green", "yellow"),
        ("Mia", "bag", "pink", "white"),
        ("Ben", "boat", "white", "black"),
        ("Lucy", "car", "black", "brown"),
        ("Max", "book", "brown", "red"),
        ("Anna", "kite", "yellow", "pink"),
        ("Tim", "cake", "red", "green"),
        ("Jack", "drum", "blue", "yellow"),
        ("Emma", "toy", "pink", "black"),
        ("Leo", "box", "white", "brown"),
    )
    filler = " ".join(_NEUTRAL_FILLER_BLOCK for _ in range(max(1, filler_repeats)))
    scenarios: list[CounterbalancedScenario] = []
    for idx, (name, obj, c1, c2) in enumerate(specs):
        variations = (
            MinimalPair(
                prompt=(
                    f"{name} hid a {c1} {obj} under the big tree. {filler} "
                    + f"Later, {name} went back to the big tree to find the {obj}. The {obj} was"
                ),
                correct=f" {c1}",
                wrong=f" {c2}",
            ),
            MinimalPair(
                prompt=(
                    f"{name} hid a {c2} {obj} under the big tree. {filler} "
                    + f"Later, {name} went back to the big tree to find the {obj}. The {obj} was"
                ),
                correct=f" {c2}",
                wrong=f" {c1}",
            ),
        )
        scenarios.append(
            CounterbalancedScenario(
                scenario_id=f"distant_r{filler_repeats}_{idx:02d}_{name}_{obj}",
                variations=variations,
            )
        )
    return scenarios
