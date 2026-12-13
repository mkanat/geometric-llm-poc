"""Frozen training/dev/test lexical manifests and independent template families for Deep Reasoning v1.

Certifies strict disjointness between:
  - All content words used during Step 2 & Step 3 training (`STEP23_SEEN_*`)
  - Held-out development entity pools (`DEV_LEXICON`)
  - Held-out final-test entity pools (`TEST_LEXICON`)
  - Seen (Family 0) versus independently held-out (Families 1 and 2) English relation templates.

Color overlap note: the 10 core TinyStories colors appeared in Step 3 auxiliary binding; `DEV` and
`TEST` split those 10 cleanly while also exposing 4 strictly unseen single-token colors
(`cream`, `gray`, `gold`, `peach`) via `UNSEEN_COLORS` so lexical overlap is always explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from tokenizers import Tokenizer

type GeneralizationSplit = Literal[
    "id_regression",
    "lexical_transfer",
    "template_transfer",
    "structural_extrapolation",
]
type PoolSplit = Literal["dev", "test"]
type RelationKind = Literal["color", "possession", "containment", "location", "action"]

# --- Exact recovered Step 2 & Step 3 training content-word manifests ---
STEP23_SEEN_ANIMALS: tuple[str, ...] = (
    "dog", "cat", "bear", "rabbit", "lion", "mouse", "bird", "frog", "duck", "fish",
    "fox", "wolf", "deer", "goat", "pig", "cow", "owl", "bee", "ant", "bug",
)

STEP23_SEEN_NOUNS: tuple[str, ...] = (
    *STEP23_SEEN_ANIMALS,
    "boy", "girl", "man", "woman", "child", "baby", "kid", "mom", "dad", "friend",
    "brother", "sister", "king", "queen", "prince", "princess", "knight", "fairy",
    "witch", "giant", "dragon", "monster", "robot", "pirate", "farmer", "teacher",
    "doctor", "nurse", "driver", "guard", "ghost", "clown", "hero", "neighbor",
    "stranger", "uncle", "aunt", "grandma", "grandpa", "lady", "person", "animal",
    "creature", "pet", "chick", "swan", "goose", "parrot", "penguin", "dolphin",
    "octopus", "jellyfish", "worm", "spider", "fly", "beetle", "butterfly", "cricket",
    "squirrel", "otter", "zebra", "elephant", "hippo", "kangaroo", "gorilla",
    "leopard", "mule", "bull", "turkey", "pigeon", "dove", "lizard", "alligator",
    "crocodile", "shrimp", "oyster",
)

STEP23_SEEN_NAMES: tuple[str, ...] = (
    "Lily", "Tom", "Sam", "Mia", "Ben", "Lucy", "Max", "Anna", "Tim", "Jack",
    "Emma", "Leo", "Sara", "Bob",
)

STEP23_SEEN_OBJECTS: tuple[str, ...] = (
    "coat", "shoe", "ring", "lamp", "chair", "clock", "spoon", "plate", "stone", "leaf",
    "flower", "shell", "star", "stick", "bell", "sock", "shirt", "dress", "jar", "pan",
)

STEP23_SEEN_LOCATIONS: tuple[str, ...] = (
    "park", "house", "garden", "forest", "yard", "hill", "lake", "river", "pond", "farm",
    "field", "room", "shop", "school", "beach", "wood", "town", "cave", "tent", "barn",
)

STEP23_SEEN_VERBS: tuple[str, ...] = (
    "saw", "helped", "chased", "found", "liked", "loved", "pushed", "pulled",
    "called", "met", "watched", "carried", "thanked", "hugged",
    "owned", "held", "kept", "placed", "left", "picked", "handed", "baked", "told", "lent",
)

STEP23_SEEN_ADJS: tuple[str, ...] = (
    "big", "small", "tall", "little", "fast", "slow", "kind", "brave", "red", "blue",
    "green", "yellow", "white", "black", "brown", "old", "young", "happy", "sad",
    "warm", "soft", "loud", "quiet", "bright", "dark", "clean", "tiny", "huge",
)

STEP23_SEEN_COLORS: tuple[str, ...] = (
    "red", "blue", "green", "yellow", "pink", "white", "black", "brown", "orange", "purple",
)

# Strictly unseen single-token colors (never in Step 2/3 training)
UNSEEN_COLORS: tuple[str, ...] = ("cream", "gray", "gold", "peach")

STEP23_ALL_SEEN_WORDS: frozenset[str] = frozenset(
    STEP23_SEEN_NOUNS
    + STEP23_SEEN_NAMES
    + STEP23_SEEN_OBJECTS
    + STEP23_SEEN_LOCATIONS
    + STEP23_SEEN_VERBS
    + STEP23_SEEN_ADJS
    + STEP23_SEEN_COLORS
)

# --- Certified strictly disjoint DEV and TEST pools (every token verified single-BPE with leading space) ---
DEV_ANIMALS: tuple[str, ...] = ("bunny", "snake", "monkey", "crab", "puppy", "horse", "turtle", "kitten")
TEST_ANIMALS: tuple[str, ...] = ("sheep", "shark", "whale", "tiger", "rat", "pony", "panda", "seal", "bat")

DEV_PEOPLE: tuple[str, ...] = ("Sue", "Amy", "Jane", "John", "Joe", "Fred", "Ann", "Mark")
TEST_PEOPLE: tuple[str, ...] = ("Mary", "Ella", "Jim", "Jake", "Rose", "Toby", "Pete", "Dan", "Kim")

# Disjoint from STEP23_SEEN_OBJECTS and from all containers below!
DEV_OBJECTS: tuple[str, ...] = (
    "ball", "toy", "car", "cake", "boat", "hat", "bed", "book",
    "doll", "key", "blanket", "gift", "button", "bow", "rope", "kite",
)
TEST_OBJECTS: tuple[str, ...] = (
    "coin", "pillow", "whistle", "net", "bone", "map", "pen", "drum",
    "mirror", "rug", "fan", "fork", "card", "mask", "candle", "seed",
)

DEV_CONTAINERS: tuple[str, ...] = (
    "box", "bag", "bowl", "pot", "cup", "bottle", "basket", "sack", "pocket", "bucket",
)
TEST_CONTAINERS: tuple[str, ...] = (
    "vase", "cage", "wagon", "chest", "cart", "pack", "mug", "case", "trunk", "tray",
)

DEV_LOCATIONS: tuple[str, ...] = (
    "store", "kitchen", "tower", "castle", "road", "street",
    "village", "path", "zoo", "gate", "bridge", "corner",
)
TEST_LOCATIONS: tuple[str, ...] = (
    "bathroom", "shore", "market", "bedroom", "island", "roof",
    "stream", "camp", "library", "attic", "hall", "meadow",
)

# Strictly unseen single-token transitive verbs (excluded from STEP23_SEEN_VERBS)
DEV_VERBS: tuple[str, ...] = ("scared", "knew", "heard", "stopped", "grabbed", "noticed", "woke", "touched")
TEST_VERBS: tuple[str, ...] = ("missed", "saved", "kicked", "lifted", "passed", "kissed", "led", "followed")

DEV_ADJS: tuple[str, ...] = ("nice", "sweet", "shiny", "round", "smooth", "cold", "dry", "wet")
TEST_ADJS: tuple[str, ...] = ("heavy", "light", "thick", "thin", "wild", "calm", "neat", "deep")

DEV_COLORS: tuple[str, ...] = ("red", "blue", "green", "yellow", "pink", "cream", "gray")
TEST_COLORS: tuple[str, ...] = ("white", "black", "brown", "orange", "purple", "gold", "peach")

PREPS: tuple[str, ...] = ("near", "by", "in")


@dataclass(frozen=True, slots=True)
class SplitLexicon:
    """Certified lexical pools for one evaluation split."""

    split: GeneralizationSplit
    pool_split: PoolSplit
    animals: tuple[str, ...]
    people: tuple[str, ...]
    objects: tuple[str, ...]
    containers: tuple[str, ...]
    locations: tuple[str, ...]
    colors: tuple[str, ...]
    verbs: tuple[str, ...]
    adjectives: tuple[str, ...]
    preps: tuple[str, ...]
    colors_overlap_step3: bool


def get_lexicon(split: GeneralizationSplit, pool_split: PoolSplit = "test") -> SplitLexicon:
    """Return the certified entity/relation lexicon for `(split, pool_split)`."""
    if split == "id_regression":
        return SplitLexicon(
            split=split,
            pool_split=pool_split,
            animals=STEP23_SEEN_ANIMALS,
            people=STEP23_SEEN_NAMES,
            objects=STEP23_SEEN_OBJECTS[:12],
            containers=STEP23_SEEN_OBJECTS[12:],
            locations=STEP23_SEEN_LOCATIONS[:12],
            colors=STEP23_SEEN_COLORS,
            verbs=STEP23_SEEN_VERBS[:12],
            adjectives=STEP23_SEEN_ADJS[:12],
            preps=PREPS,
            colors_overlap_step3=True,
        )
    if pool_split == "dev":
        return SplitLexicon(
            split=split,
            pool_split=pool_split,
            animals=DEV_ANIMALS,
            people=DEV_PEOPLE,
            objects=DEV_OBJECTS,
            containers=DEV_CONTAINERS,
            locations=DEV_LOCATIONS,
            colors=DEV_COLORS,
            verbs=DEV_VERBS,
            adjectives=DEV_ADJS,
            preps=PREPS,
            colors_overlap_step3=True,
        )
    return SplitLexicon(
        split=split,
        pool_split=pool_split,
        animals=TEST_ANIMALS,
        people=TEST_PEOPLE,
        objects=TEST_OBJECTS,
        containers=TEST_CONTAINERS,
        locations=TEST_LOCATIONS,
        colors=TEST_COLORS,
        verbs=TEST_VERBS,
        adjectives=TEST_ADJS,
        preps=PREPS,
        colors_overlap_step3=True,
    )


@dataclass(frozen=True, slots=True)
class RelationTemplate:
    """One natural-language template family for a binary relation `(head, rel, tail)`."""

    relation: RelationKind
    family_index: int
    is_heldout: bool
    fact_fmt: str
    fwd_query_fmt: str
    inv_query_fmt: str


RELATION_TEMPLATES: dict[RelationKind, tuple[RelationTemplate, ...]] = {
    "color": (
        RelationTemplate(
            relation="color",
            family_index=0,
            is_heldout=False,
            fact_fmt="The {head} was {tail}.",
            fwd_query_fmt="What color was the {head}? It was",
            inv_query_fmt="Which thing was {tail}? The",
        ),
        RelationTemplate(
            relation="color",
            family_index=1,
            is_heldout=True,
            fact_fmt="Everyone noticed a {tail} {head}.",
            fwd_query_fmt="The color of the {head} was",
            inv_query_fmt="The {tail} item was the",
        ),
        RelationTemplate(
            relation="color",
            family_index=2,
            is_heldout=True,
            fact_fmt="A {tail} {head} sat in plain sight.",
            fwd_query_fmt="Looking closely, the {head} looked",
            inv_query_fmt="The item painted {tail} was the",
        ),
    ),
    "possession": (
        RelationTemplate(
            relation="possession",
            family_index=0,
            is_heldout=False,
            fact_fmt="{head} carried the {tail}.",
            fwd_query_fmt="What did {head} carry? The",
            inv_query_fmt="Who carried the {tail}?",
        ),
        RelationTemplate(
            relation="possession",
            family_index=1,
            is_heldout=True,
            fact_fmt="The {tail} belonged to {head}.",
            fwd_query_fmt="The item belonging to {head} was the",
            inv_query_fmt="The owner of the {tail} was",
        ),
        RelationTemplate(
            relation="possession",
            family_index=2,
            is_heldout=True,
            fact_fmt="{head} brought the {tail} along.",
            fwd_query_fmt="{head} brought the",
            inv_query_fmt="The person who brought the {tail} was",
        ),
    ),
    "containment": (
        RelationTemplate(
            relation="containment",
            family_index=0,
            is_heldout=False,
            fact_fmt="The {head} was in the {tail}.",
            fwd_query_fmt="Where was the {head}? In the",
            inv_query_fmt="What was inside the {tail}? The",
        ),
        RelationTemplate(
            relation="containment",
            family_index=1,
            is_heldout=True,
            fact_fmt="Inside the {tail} sat the {head}.",
            fwd_query_fmt="The {head} was tucked inside the",
            inv_query_fmt="The thing resting inside the {tail} was the",
        ),
        RelationTemplate(
            relation="containment",
            family_index=2,
            is_heldout=True,
            fact_fmt="The {tail} held the {head} safely.",
            fwd_query_fmt="The container holding the {head} was the",
            inv_query_fmt="Stored in the {tail} was the",
        ),
    ),
    "location": (
        RelationTemplate(
            relation="location",
            family_index=0,
            is_heldout=False,
            fact_fmt="{head} was in the {tail}.",
            fwd_query_fmt="Where was {head}? In the",
            inv_query_fmt="Who was in the {tail}?",
        ),
        RelationTemplate(
            relation="location",
            family_index=1,
            is_heldout=True,
            fact_fmt="{head} waited by the {tail}.",
            fwd_query_fmt="The place where {head} waited was the",
            inv_query_fmt="The person waiting by the {tail} was",
        ),
        RelationTemplate(
            relation="location",
            family_index=2,
            is_heldout=True,
            fact_fmt="{head} stayed at the {tail}.",
            fwd_query_fmt="{head} stayed at the",
            inv_query_fmt="The one staying at the {tail} was",
        ),
    ),
    "action": (
        RelationTemplate(
            relation="action",
            family_index=0,
            is_heldout=False,
            fact_fmt="The {head} {verb} the {tail}.",
            fwd_query_fmt="The {head} {verb} who? The",
            inv_query_fmt="Who {verb} the {tail}? The",
        ),
        RelationTemplate(
            relation="action",
            family_index=1,
            is_heldout=True,
            fact_fmt="Earlier, the {head} {verb} the {tail}.",
            fwd_query_fmt="The animal that the {head} {verb} was the",
            inv_query_fmt="The animal that {verb} the {tail} was the",
        ),
        RelationTemplate(
            relation="action",
            family_index=2,
            is_heldout=True,
            fact_fmt="That morning, the {head} {verb} the {tail}.",
            fwd_query_fmt="After the {head} {verb} someone, it was the",
            inv_query_fmt="The one who {verb} the {tail} was the",
        ),
    ),
}


def select_templates(relation: RelationKind, split: GeneralizationSplit) -> tuple[RelationTemplate, ...]:
    """Return seen (Family 0) or held-out (Families 1-2) templates according to `split`."""
    all_t = RELATION_TEMPLATES[relation]
    if split in {"id_regression", "lexical_transfer"}:
        return (all_t[0],)
    return (all_t[1], all_t[2])


def single_space_token_id(tokenizer: Tokenizer, word: str) -> int:
    """Return the exact single BPE token ID for `' ' + word`, raising if fragmented."""
    ids = tokenizer.encode(" " + word).ids
    if len(ids) != 1:
        raise ValueError(f"Word {word!r} fragmented into {len(ids)} BPE tokens: {ids}")
    return int(ids[0])


def verify_candidate_tokenization(
    tokenizer: Tokenizer,
    prompt: str,
    candidates: tuple[str, ...],
) -> tuple[int, ...]:
    """Verify every candidate is a single distinct leading-space token with clean BPE boundary."""
    prompt_ids = tokenizer.encode(prompt).ids
    cand_ids: list[int] = []
    for cand in candidates:
        cid = single_space_token_id(tokenizer, cand)
        full_ids = tokenizer.encode(prompt + " " + cand).ids
        if len(full_ids) != len(prompt_ids) + 1 or full_ids[: len(prompt_ids)] != prompt_ids or full_ids[-1] != cid:
            raise ValueError(
                f"Candidate {cand!r} altered prompt BPE boundary: prompt_len={len(prompt_ids)} full_len={len(full_ids)}"
            )
        cand_ids.append(cid)
    if len(set(cand_ids)) != len(cand_ids):
        raise ValueError(f"Duplicate candidate token IDs for {candidates!r}: {cand_ids}")
    return tuple(cand_ids)


def token_frequencies_in_corpus(
    tokenizer: Tokenizer,
    words: tuple[str, ...],
    corpus_ids: torch.Tensor,
) -> dict[str, int]:
    """Count exact occurrences of each single-token word (`' ' + word`) in `corpus_ids`."""
    counts = torch.bincount(corpus_ids.to(torch.long), minlength=tokenizer.get_vocab_size())
    return {w: int(counts[single_space_token_id(tokenizer, w)].item()) for w in words}
