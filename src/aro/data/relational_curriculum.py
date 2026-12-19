"""Controlled randomized relational binding, distractor, inverse, and transitivity curriculum.

Implements Codex Experiment 3 & Experiment 6 benchmarks with zero lexical-prior shortcuts:
  - Freshly sampled random entity/attribute permutations on every episode.
  - Exact single-token vocabulary with identical token identity in subject and object positions.
  - Counterfactual twin evaluation: every test item is paired with a minimal fact-swapped twin
    measuring exact paired consistency (both twins right) and signed counterfactual flip rate.
  - Clean separation of entity splits (disjoint anchor vs. held-out test entities for zero-shot
    inverse traversal) and distractor-length extrapolation (`0 -> 24 -> 64` filler tokens).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ENTITIES: tuple[str, ...] = tuple(f"e{i}" for i in range(16))
ATTRIBUTES: tuple[str, ...] = (
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "orange",
    "silver",
    "gold",
)
RELATIONS: tuple[str, ...] = (
    "has",
    "belongs",
    "north",
    "south",
    "bigger",
    "smaller",
    "partner",
)
FILLERS: tuple[str, ...] = (
    "sun",
    "wind",
    "tree",
    "hill",
    "cloud",
    "path",
    "sky",
    "river",
    "stone",
    "bird",
    "leaf",
    "rain",
    "grass",
    "pond",
    "moon",
    "star",
    "sand",
    "moss",
    "fern",
    "mist",
)
SPECIALS: tuple[str, ...] = ("<pad>", "<bos>", ".", "?")


@dataclass(frozen=True, slots=True)
class RelationalVocab:
    """Exact single-token symbolic vocabulary for controlled relational reasoning experiments."""

    tokens: tuple[str, ...]
    tok_to_id: dict[str, int]

    @classmethod
    def build(cls) -> RelationalVocab:
        """Construct the canonical deterministic vocabulary (`V = 55`)."""
        tokens = SPECIALS + ENTITIES + ATTRIBUTES + RELATIONS + FILLERS
        return cls(tokens=tokens, tok_to_id={tok: idx for idx, tok in enumerate(tokens)})

    @property
    def size(self) -> int:
        """Total vocabulary size."""
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        """Padding token index."""
        return self.tok_to_id["<pad>"]

    def encode(self, seq: list[str]) -> list[int]:
        """Encode a list of vocabulary symbols into exact token IDs."""
        return [self.tok_to_id[tok] for tok in seq]

    def decode(self, ids: list[int]) -> list[str]:
        """Decode token IDs back into vocabulary symbols."""
        return [self.tokens[idx] for idx in ids]


@dataclass(frozen=True, slots=True)
class CounterfactualPair:
    """One test prompt and its minimal fact-swapped counterfactual twin."""

    prompt_a: list[int]
    target_a: int
    foil_a: int
    prompt_b: list[int]
    target_b: int
    foil_b: int
    candidate_ids: tuple[int, ...]


def _sample_permutation(
    items: tuple[str, ...], count: int, gen: torch.Generator
) -> list[str]:
    perm = torch.randperm(len(items), generator=gen)
    return [items[int(perm[i].item())] for i in range(count)]


def _sample_filler(length: int, gen: torch.Generator) -> list[str]:
    if length <= 0:
        return []
    idxs = torch.randint(0, len(FILLERS), (length,), generator=gen)
    return [FILLERS[int(idxs[i].item())] for i in range(length)]


def build_binding_training_batch(
    vocab: RelationalVocab,
    batch_size: int,
    *,
    num_entities: int = 2,
    filler_len: int = 4,
    randomize_filler: bool = False,
    include_inverse_anchors: bool = True,
    include_transitivity: bool = False,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `(xb, yb, answer_mask)` for randomized binding, inverse, and 2-hop training.

    Uses entities `e0..e7` for training so `e8..e15` remain strictly held-out for zero-shot
    entity generalization and inverse-relation tests.
    """
    train_ents = ENTITIES[:8]
    rows: list[list[int]] = []
    masks: list[list[bool]] = []
    for b_idx in range(batch_size):
        cur_fill = (
            int(torch.randint(0, filler_len + 1, (1,), generator=gen).item())
            if randomize_filler
            else filler_len
        )
        fill = _sample_filler(cur_fill, gen)
        if include_transitivity and b_idx % 4 == 3:
            ents = _sample_permutation(train_ents, 3, gen)
            q_rev = b_idx % 8 == 7
            seq = [
                "<bos>",
                ents[0],
                "bigger",
                ents[1],
                ".",
                ents[1],
                "bigger",
                ents[2],
                ".",
                *fill,
                ents[2] if q_rev else ents[0],
                "smaller" if q_rev else "bigger",
                "?",
                ents[0] if q_rev else ents[2],
            ]
        elif include_inverse_anchors and b_idx % 4 == 2:
            # Bidirectional anchor facts teaching `north` <-> `south` and symmetric `partner`
            ents = _sample_permutation(train_ents, 4, gen)
            use_sym = b_idx % 8 == 6
            rel_fwd = "partner" if use_sym else "north"
            rel_inv = "partner" if use_sym else "south"
            # Anchor rows cycle (north rev, partner fwd, north fwd, partner rev) so any batch with
            # two anchor rows already contains both query directions.
            q_rev = (b_idx // 4) % 4 in {0, 3}
            seq = [
                "<bos>",
                ents[0],
                rel_fwd,
                ents[1],
                ".",
                ents[2],
                rel_fwd,
                ents[3],
                ".",
                *fill,
                ents[1] if q_rev else ents[0],
                rel_inv if q_rev else rel_fwd,
                "?",
                ents[0] if q_rev else ents[1],
            ]
        else:
            ents = _sample_permutation(train_ents, num_entities, gen)
            attrs = _sample_permutation(ATTRIBUTES, num_entities, gen)
            q_idx = int(torch.randint(0, num_entities, (1,), generator=gen).item())
            seq = ["<bos>"]
            for ent, attr in zip(ents, attrs, strict=True):
                seq.extend([ent, "has", attr, "."])
            seq.extend(fill)
            seq.extend([ents[q_idx], "has", "?", attrs[q_idx]])
        ids = vocab.encode(seq)
        rows.append(ids)
        mask = [False] * (len(ids) - 2) + [True]
        masks.append(mask)

    max_len = max(len(r) for r in rows)
    pad_id = vocab.pad_id
    x_mat = torch.full((batch_size, max_len - 1), pad_id, dtype=torch.long)
    y_mat = torch.full((batch_size, max_len - 1), pad_id, dtype=torch.long)
    m_mat = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for idx, (row, msk) in enumerate(zip(rows, masks, strict=True)):
        seq_l = len(row) - 1
        x_mat[idx, :seq_l] = torch.tensor(row[:-1], dtype=torch.long)
        y_mat[idx, :seq_l] = torch.tensor(row[1:], dtype=torch.long)
        m_mat[idx, :seq_l] = torch.tensor(msk, dtype=torch.bool)
    return x_mat, y_mat, m_mat


def build_counterfactual_binding_suite(
    vocab: RelationalVocab,
    *,
    num_pairs: int = 32,
    num_entities: int = 2,
    filler_len: int = 0,
    held_out_entities: bool = True,
    seed: int = 101,
) -> list[CounterfactualPair]:
    """Build counterfactual swap pairs testing exact attribute binding and distractor survival."""
    gen = torch.Generator().manual_seed(seed)
    pool = ENTITIES[8:] if held_out_entities else ENTITIES[:8]
    attr_cids = tuple(vocab.tok_to_id[a] for a in ATTRIBUTES)
    pairs: list[CounterfactualPair] = []
    for _ in range(num_pairs):
        ents = _sample_permutation(pool, num_entities, gen)
        attrs = _sample_permutation(ATTRIBUTES, num_entities, gen)
        fill = _sample_filler(filler_len, gen)
        # Build base episode and swapped twin where ents[0] and ents[1] swap attributes
        seq_a = ["<bos>"]
        seq_b = ["<bos>"]
        swapped_attrs = [attrs[1], attrs[0], *attrs[2:]]
        for idx, ent in enumerate(ents):
            seq_a.extend([ent, "has", attrs[idx], "."])
            seq_b.extend([ent, "has", swapped_attrs[idx], "."])
        seq_a.extend([*fill, ents[0], "has", "?"])
        seq_b.extend([*fill, ents[0], "has", "?"])
        pairs.append(
            CounterfactualPair(
                prompt_a=vocab.encode(seq_a),
                target_a=vocab.tok_to_id[attrs[0]],
                foil_a=vocab.tok_to_id[attrs[1]],
                prompt_b=vocab.encode(seq_b),
                target_b=vocab.tok_to_id[attrs[1]],
                foil_b=vocab.tok_to_id[attrs[0]],
                candidate_ids=attr_cids,
            )
        )
    return pairs


def build_counterfactual_inverse_suite(
    vocab: RelationalVocab,
    *,
    num_pairs: int = 32,
    filler_len: int = 0,
    symmetric: bool = False,
    held_out_entities: bool = True,
    seed: int = 202,
) -> list[CounterfactualPair]:
    """Build zero-shot inverse traversal swap pairs (`A north B` -> query `B south ?` -> `A`).

    Every entity appears identically with zero tokenization asymmetry; the counterfactual twin
    swaps the paired subjects (`A <-> C`) so static preferences cannot pass paired consistency.
    """
    gen = torch.Generator().manual_seed(seed)
    pool = ENTITIES[8:] if held_out_entities else ENTITIES[:8]
    ent_cids = tuple(vocab.tok_to_id[e] for e in pool)
    rel_fwd = "partner" if symmetric else "north"
    rel_inv = "partner" if symmetric else "south"
    pairs: list[CounterfactualPair] = []
    for _ in range(num_pairs):
        a, b, c, d = _sample_permutation(pool, 4, gen)
        fill = _sample_filler(filler_len, gen)
        # Twin A: (a rel b, c rel d), query (b rel_inv ?) -> a (foil c)
        # Twin B: (c rel b, a rel d), query (b rel_inv ?) -> c (foil a)
        seq_a = ["<bos>", a, rel_fwd, b, ".", c, rel_fwd, d, ".", *fill, b, rel_inv, "?"]
        seq_b = ["<bos>", c, rel_fwd, b, ".", a, rel_fwd, d, ".", *fill, b, rel_inv, "?"]
        pairs.append(
            CounterfactualPair(
                prompt_a=vocab.encode(seq_a),
                target_a=vocab.tok_to_id[a],
                foil_a=vocab.tok_to_id[c],
                prompt_b=vocab.encode(seq_b),
                target_b=vocab.tok_to_id[c],
                foil_b=vocab.tok_to_id[a],
                candidate_ids=ent_cids,
            )
        )
    return pairs


def build_counterfactual_transitivity_suite(
    vocab: RelationalVocab,
    *,
    num_pairs: int = 32,
    filler_len: int = 0,
    reverse_query: bool = False,
    seed: int = 303,
) -> list[CounterfactualPair]:
    """Build 2-hop transitivity swap pairs (`A bigger B . B bigger C` -> `A bigger ?` / `C smaller ?`)."""
    gen = torch.Generator().manual_seed(seed)
    pool = ENTITIES[8:]
    ent_cids = tuple(vocab.tok_to_id[e] for e in pool)
    pairs: list[CounterfactualPair] = []
    for _ in range(num_pairs):
        a, b, c = _sample_permutation(pool, 3, gen)
        fill = _sample_filler(filler_len, gen)
        # Twin A: a > b > c; Twin B: c > b > a
        if reverse_query:
            seq_a = ["<bos>", a, "bigger", b, ".", b, "bigger", c, ".", *fill, c, "smaller", "?"]
            seq_b = ["<bos>", c, "bigger", b, ".", b, "bigger", a, ".", *fill, a, "smaller", "?"]
            tgt_a, foil_a = vocab.tok_to_id[a], vocab.tok_to_id[b]
            tgt_b, foil_b = vocab.tok_to_id[c], vocab.tok_to_id[b]
        else:
            seq_a = ["<bos>", a, "bigger", b, ".", b, "bigger", c, ".", *fill, a, "bigger", "?"]
            seq_b = ["<bos>", c, "bigger", b, ".", b, "bigger", a, ".", *fill, c, "bigger", "?"]
            tgt_a, foil_a = vocab.tok_to_id[c], vocab.tok_to_id[b]
            tgt_b, foil_b = vocab.tok_to_id[a], vocab.tok_to_id[b]
        pairs.append(
            CounterfactualPair(
                prompt_a=vocab.encode(seq_a),
                target_a=tgt_a,
                foil_a=foil_a,
                prompt_b=vocab.encode(seq_b),
                target_b=tgt_b,
                foil_b=foil_b,
                candidate_ids=ent_cids,
            )
        )
    return pairs


def build_counterfactual_update_suite(
    vocab: RelationalVocab,
    *,
    num_pairs: int = 32,
    filler_len: int = 8,
    seed: int = 404,
) -> list[CounterfactualPair]:
    """Build repeated-entity attribute update pairs (`e8 has a0 . e9 has a1 . e8 has a2 -> a2`)."""
    gen = torch.Generator().manual_seed(seed)
    pool = ENTITIES[8:]
    attr_cids = tuple(vocab.tok_to_id[a] for a in ATTRIBUTES)
    pairs: list[CounterfactualPair] = []
    for _ in range(num_pairs):
        e0, e1 = _sample_permutation(pool, 2, gen)
        a0, a1, a2 = _sample_permutation(ATTRIBUTES, 3, gen)
        fill = _sample_filler(filler_len, gen)
        # Twin A updates e0 from a0 -> a2; Twin B updates e0 from a2 -> a0
        seq_a = ["<bos>", e0, "has", a0, ".", e1, "has", a1, ".", e0, "has", a2, ".", *fill, e0, "has", "?"]
        seq_b = ["<bos>", e0, "has", a2, ".", e1, "has", a1, ".", e0, "has", a0, ".", *fill, e0, "has", "?"]
        pairs.append(
            CounterfactualPair(
                prompt_a=vocab.encode(seq_a),
                target_a=vocab.tok_to_id[a2],
                foil_a=vocab.tok_to_id[a0],
                prompt_b=vocab.encode(seq_b),
                target_b=vocab.tok_to_id[a0],
                foil_b=vocab.tok_to_id[a2],
                candidate_ids=attr_cids,
            )
        )
    return pairs
