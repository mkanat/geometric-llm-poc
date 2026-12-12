"""Controlled nested-clause and variable-depth counterfactual prose benchmark.

Implements Codex Step 1 & Section 5 specifications with zero lexical-prior shortcuts:
  - Strictly disjoint `TRAIN_ENTITIES` (12) vs `HELDOUT_ENTITIES` (12) in single-token prose vocab.
  - Competing same-verb clauses so verb-only shortcuts fail on simple and long-modifier prose.
  - Identical-multiset counterfactual twins (e.g., `"the dog that chased the fox chased the cat"`
    vs `"the dog chased the fox that chased the cat"` -> `"who chased the cat ?"` -> `dog` vs `fox`).
  - Center-embedded LIFO object-relative stacks (`d=1..2` train -> `d=3..4` held-out) with zero
    local-token shortcut.
  - Independent variation of constituent modifier length (`2-5` train -> `6-18` held-out),
    relative-clause construction depth (`0-2` train -> `3-4` held-out), relational traversal depth
    (`1-2` hops train -> `3` hops held-out), competing-referent distractors, and phrase reuse.
  - Exact causal ground-truth constituent-head metadata (`OracleSpanAnnotation`) for Codex's
    oracle constituent-extraction diagnostic (zero answer or forward/inverse direction leakage).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

TRAIN_ENTITIES: tuple[str, ...] = (
    "dog",
    "cat",
    "fox",
    "wolf",
    "bear",
    "lion",
    "deer",
    "duck",
    "frog",
    "goat",
    "hawk",
    "owl",
)
HELDOUT_ENTITIES: tuple[str, ...] = (
    "crab",
    "crow",
    "dove",
    "hare",
    "lynx",
    "mink",
    "mole",
    "mule",
    "newt",
    "seal",
    "swan",
    "toad",
)
VERBS: tuple[str, ...] = (
    "chased",
    "helped",
    "pushed",
    "watched",
    "greeted",
    "followed",
)
ADJECTIVES: tuple[str, ...] = (
    "tall",
    "small",
    "red",
    "blue",
    "old",
    "fast",
    "calm",
    "wild",
    "bright",
    "dark",
    "quiet",
    "loud",
)
INTENSIFIERS: tuple[str, ...] = ("very", "quite")
LOCATIONS: tuple[str, ...] = ("park", "hill", "river", "cave", "lake", "path", "wood", "field")
PREPS: tuple[str, ...] = ("by", "near", "in", "from")
FUNCTION_WORDS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "the",
    "that",
    "who",
    "whom",
    "did",
    "chain",
    ".",
    "?",
)


@dataclass(frozen=True, slots=True)
class NestedProseVocab:
    """Deterministic exact single-token vocabulary for controlled nested-prose experiments."""

    tokens: tuple[str, ...]
    tok_to_id: dict[str, int]

    @classmethod
    def build(cls) -> NestedProseVocab:
        """Build the canonical vocabulary (`V = 66`) with zero subword-splitting confounds."""
        tokens = (
            FUNCTION_WORDS
            + TRAIN_ENTITIES
            + HELDOUT_ENTITIES
            + VERBS
            + ADJECTIVES
            + INTENSIFIERS
            + LOCATIONS
            + PREPS
        )
        return cls(tokens=tokens, tok_to_id={tok: idx for idx, tok in enumerate(tokens)})

    @property
    def size(self) -> int:
        """Total vocabulary size."""
        return len(self.tokens)

    @property
    def pad_id(self) -> int:
        """Padding token ID."""
        return self.tok_to_id["<pad>"]

    def encode(self, seq: list[str]) -> list[int]:
        """Encode word sequence into exact token IDs."""
        return [self.tok_to_id[tok] for tok in seq]

    def decode(self, ids: list[int]) -> list[str]:
        """Decode token IDs back into word sequence."""
        return [self.tokens[idx] for idx in ids]

    def entity_ids(self) -> tuple[int, ...]:
        """Return token IDs of all 24 entity tokens (train + held-out)."""
        return tuple(self.tok_to_id[t] for t in (*TRAIN_ENTITIES, *HELDOUT_ENTITIES))

    def content_noun_ids(self) -> tuple[int, ...]:
        """Return token IDs of all entities plus locations (for broader anonymization ablation)."""
        return tuple(self.tok_to_id[t] for t in (*TRAIN_ENTITIES, *HELDOUT_ENTITIES, *LOCATIONS))

    def pos_struct_groups(self) -> tuple[tuple[int, ...], ...]:
        """Return syntactic category groups `(entities, verbs, adjs, intensifiers, locs, preps)` for `Z`."""
        return (
            self.entity_ids(),
            tuple(self.tok_to_id[t] for t in VERBS),
            tuple(self.tok_to_id[t] for t in ADJECTIVES),
            tuple(self.tok_to_id[t] for t in INTENSIFIERS),
            tuple(self.tok_to_id[t] for t in LOCATIONS),
            tuple(self.tok_to_id[t] for t in PREPS),
        )

    def wh_ids(self) -> tuple[int, ...]:
        """Return observable question-boundary token IDs (`who`, `whom`)."""
        return (self.tok_to_id["who"], self.tok_to_id["whom"])


@dataclass(frozen=True, slots=True)
class OracleTriple:
    """Ground-truth strictly causal constituent-head positions for one observed relation."""

    end_pos: int
    subj_pos: int
    rel_pos: int
    obj_pos: int


@dataclass(frozen=True, slots=True)
class OracleSpanAnnotation:
    """Strictly causal constituent-head metadata for one prompt (zero answer or direction leakage)."""

    triples: tuple[OracleTriple, ...]
    query_pos: int
    query_ent_pos: int
    query_rel_pos: int
    query_wh_pos: int


@dataclass(frozen=True, slots=True)
class NestedProseExample:
    """One prose episode with exact answer token, candidate pool, and oracle span annotations."""

    prompt_ids: list[int]
    target_id: int
    foil_id: int
    candidate_ids: tuple[int, ...]
    oracle: OracleSpanAnnotation


@dataclass(frozen=True, slots=True)
class NestedCounterfactualPair:
    """Counterfactual twin pair testing exact paired consistency and signed flip rate."""

    twin_a: NestedProseExample
    twin_b: NestedProseExample


@dataclass(frozen=True, slots=True)
class _ModifierSpec:
    """Noun-phrase modifier counts."""

    num_adjs: int = 0
    num_pps: int = 0


@dataclass(frozen=True, slots=True)
class _QuerySpec:
    """Literal prose query parameters."""

    verb: str
    entity: str
    ask_subject: bool
    mods: _ModifierSpec
    chain_prefix: bool = False


@dataclass(frozen=True, slots=True)
class _NestedChainSpec:
    """Parameters for one identical-multiset subject/object-attached RC episode."""

    ents: list[str]
    verbs: list[str]
    subject_attached: bool
    ask_subject: bool
    num_adjs: int
    distractors: list[tuple[str, str, str]]
    prefix_distractors: tuple[tuple[str, str, str], ...] = ()
    prefix_rc: tuple[str, str, str, str, str] | None = None


@dataclass(frozen=True, slots=True)
class _CenterEmbedSpec:
    """Parameters for one center-embedded LIFO object-relative episode."""

    ents: list[str]
    verbs: list[str]
    query_level: int
    ask_subject: bool
    num_adjs: int
    prefix_distractors: tuple[tuple[str, str, str], ...] = ()


def _pick_distinct(items: tuple[str, ...], count: int, gen: torch.Generator) -> list[str]:
    perm = torch.randperm(len(items), generator=gen)
    return [items[int(perm[i].item())] for i in range(count)]


def _randint(lo: int, hi_inclusive: int, gen: torch.Generator) -> int:
    if hi_inclusive <= lo:
        return lo
    return int(torch.randint(lo, hi_inclusive + 1, (1,), generator=gen).item())


def _append_np(seq: list[str], entity: str, mods: _ModifierSpec, gen: torch.Generator) -> int:
    """Append `[the, (intensifier), adj..., entity, (prep the adj loc)...]` returning head index."""
    seq.append("the")
    if mods.num_adjs > 0:
        adjs = _pick_distinct(ADJECTIVES, min(mods.num_adjs, len(ADJECTIVES)), gen)
        if mods.num_adjs >= 2 and _randint(0, 1, gen) == 1:
            seq.append(INTENSIFIERS[_randint(0, len(INTENSIFIERS) - 1, gen)])
        seq.extend(adjs)
    head_pos = len(seq)
    seq.append(entity)
    if mods.num_pps > 0:
        preps = _pick_distinct(PREPS, min(mods.num_pps, len(PREPS)), gen)
        locs = _pick_distinct(LOCATIONS, min(mods.num_pps, len(LOCATIONS)), gen)
        pp_adjs = _pick_distinct(ADJECTIVES, min(mods.num_pps, len(ADJECTIVES)), gen)
        for p_idx in range(len(preps)):
            seq.extend([preps[p_idx], "the", pp_adjs[p_idx], locs[p_idx]])
    return head_pos


def _append_clause(
    seq: list[str],
    clause: tuple[str, str, str],
    mods: _ModifierSpec,
    gen: torch.Generator,
) -> OracleTriple:
    """Append one simple `NP verb NP .` clause and return its causal `OracleTriple`."""
    s_ent, v_tok, o_ent = clause
    s_pos = _append_np(seq, s_ent, mods, gen)
    r_pos = len(seq)
    seq.append(v_tok)
    o_pos = _append_np(seq, o_ent, mods, gen)
    triple = OracleTriple(end_pos=len(seq) - 1, subj_pos=s_pos, rel_pos=r_pos, obj_pos=o_pos)
    seq.append(".")
    return triple


def _append_query(seq: list[str], spec: _QuerySpec, gen: torch.Generator) -> tuple[int, int, int, int]:
    """Append literal prose query returning `(query_pos, query_ent_pos, query_rel_pos, query_wh_pos)`."""
    if spec.chain_prefix:
        seq.append("chain")
    wh_pos = len(seq)
    if spec.ask_subject:
        seq.append("who")
        rel_pos = len(seq)
        seq.append(spec.verb)
        ent_pos = _append_np(seq, spec.entity, spec.mods, gen)
    else:
        seq.extend(["whom", "did"])
        ent_pos = _append_np(seq, spec.entity, spec.mods, gen)
        rel_pos = len(seq)
        seq.append(spec.verb)
    q_pos = len(seq)
    seq.append("?")
    return q_pos, ent_pos, rel_pos, wh_pos


def _build_competing_simple_episode(
    vocab: NestedProseVocab,
    pool: tuple[str, ...],
    clauses: list[tuple[str, str, str]],
    q_spec: tuple[str, str, str, str, bool],
    mods: _ModifierSpec,
    gen: torch.Generator,
) -> NestedProseExample:
    """Render competing simple clauses and query (`q_verb, q_ent, target, foil, ask_subject`)."""
    q_verb, q_ent, target_ent, foil_ent, ask_subj = q_spec
    seq: list[str] = ["<bos>"]
    triples = tuple(_append_clause(seq, cl, mods, gen) for cl in clauses)
    q_pos, q_ent_pos, q_rel_pos, q_wh_pos = _append_query(
        seq, _QuerySpec(verb=q_verb, entity=q_ent, ask_subject=ask_subj, mods=mods), gen
    )
    return NestedProseExample(
        prompt_ids=vocab.encode(seq),
        target_id=vocab.tok_to_id[target_ent],
        foil_id=vocab.tok_to_id[foil_ent],
        candidate_ids=tuple(vocab.tok_to_id[e] for e in pool),
        oracle=OracleSpanAnnotation(
            triples=triples,
            query_pos=q_pos,
            query_ent_pos=q_ent_pos,
            query_rel_pos=q_rel_pos,
            query_wh_pos=q_wh_pos,
        ),
    )


def _append_rc_prefix(
    seq: list[str],
    rc: tuple[str, str, str, str, str],
    mods: _ModifierSpec,
    gen: torch.Generator,
) -> tuple[OracleTriple, OracleTriple]:
    """Append a prefix sentence with its own `that` clause (`NP0 that v0 NP1 v1 NP2 .`)."""
    e0, v0, e1, v1, e2 = rc
    p0 = _append_np(seq, e0, mods, gen)
    seq.append("that")
    r0 = len(seq)
    seq.append(v0)
    p1 = _append_np(seq, e1, mods, gen)
    t0 = OracleTriple(end_pos=len(seq) - 1, subj_pos=p0, rel_pos=r0, obj_pos=p1)
    r1 = len(seq)
    seq.append(v1)
    p2 = _append_np(seq, e2, mods, gen)
    t1 = OracleTriple(end_pos=len(seq) - 1, subj_pos=p0, rel_pos=r1, obj_pos=p2)
    seq.append(".")
    return t0, t1


def _build_nested_chain_episode(
    vocab: NestedProseVocab,
    pool: tuple[str, ...],
    spec: _NestedChainSpec,
    gen: torch.Generator,
) -> NestedProseExample:
    """Build identical-multiset depth-`d` nested RC episode (`subject_attached` vs `object_attached`)."""
    depth = len(spec.ents) - 2
    mods = _ModifierSpec(num_adjs=spec.num_adjs)
    seq: list[str] = ["<bos>"]
    triples: list[OracleTriple] = [
        _append_clause(seq, cl, mods, gen) for cl in spec.prefix_distractors
    ]
    if spec.prefix_rc is not None:
        triples.extend(_append_rc_prefix(seq, spec.prefix_rc, mods, gen))

    head_positions: list[int] = [_append_np(seq, spec.ents[0], mods, gen)]
    for k_idx in range(depth + 1):
        if (k_idx < depth) if spec.subject_attached else (k_idx > 0):
            seq.append("that")
        rel_pos = len(seq)
        seq.append(spec.verbs[k_idx])
        obj_pos = _append_np(seq, spec.ents[k_idx + 1], mods, gen)
        head_positions.append(obj_pos)
        subj_pos = head_positions[0] if (spec.subject_attached and k_idx == depth) else head_positions[k_idx]
        triples.append(
            OracleTriple(end_pos=len(seq) - 1, subj_pos=subj_pos, rel_pos=rel_pos, obj_pos=obj_pos)
        )
    seq.append(".")
    triples.extend(_append_clause(seq, cl, mods, gen) for cl in spec.distractors)

    outer_subj = spec.ents[0] if spec.subject_attached else spec.ents[depth]
    outer_foil = spec.ents[depth] if spec.subject_attached else spec.ents[0]
    outer_obj = spec.ents[depth + 1]
    query_ent = outer_obj if spec.ask_subject else outer_subj
    target_ent = outer_subj if spec.ask_subject else outer_obj
    foil_ent = outer_foil if spec.ask_subject else spec.ents[1]
    q_pos, q_ent_pos, q_rel_pos, q_wh_pos = _append_query(
        seq, _QuerySpec(verb=spec.verbs[depth], entity=query_ent, ask_subject=spec.ask_subject, mods=mods), gen
    )
    return NestedProseExample(
        prompt_ids=vocab.encode(seq),
        target_id=vocab.tok_to_id[target_ent],
        foil_id=vocab.tok_to_id[foil_ent],
        candidate_ids=tuple(vocab.tok_to_id[e] for e in pool),
        oracle=OracleSpanAnnotation(
            triples=tuple(triples),
            query_pos=q_pos,
            query_ent_pos=q_ent_pos,
            query_rel_pos=q_rel_pos,
            query_wh_pos=q_wh_pos,
        ),
    )


def _append_center_stack(
    seq: list[str],
    ents: list[str],
    verbs: list[str],
    mods: _ModifierSpec,
    gen: torch.Generator,
) -> list[OracleTriple]:
    """Append one center-embedded LIFO stack `e0 that e1 ... vd ... v0 e_{d+1} .` and return triples."""
    depth = len(ents) - 2
    triples: list[OracleTriple] = []
    head_pos: list[int] = [_append_np(seq, ents[0], mods, gen)]
    for k_idx in range(1, depth + 1):
        seq.append("that")
        head_pos.append(_append_np(seq, ents[k_idx], mods, gen))
    for k_idx in range(depth, 0, -1):
        r_pos = len(seq)
        seq.append(verbs[k_idx])
        triples.append(
            OracleTriple(end_pos=r_pos, subj_pos=head_pos[k_idx], rel_pos=r_pos, obj_pos=head_pos[k_idx - 1])
        )
    r0_pos = len(seq)
    seq.append(verbs[0])
    obj0_pos = _append_np(seq, ents[depth + 1], mods, gen)
    triples.append(OracleTriple(end_pos=len(seq) - 1, subj_pos=head_pos[0], rel_pos=r0_pos, obj_pos=obj0_pos))
    seq.append(".")
    return triples


def _build_center_embedded_episode(
    vocab: NestedProseVocab,
    pool: tuple[str, ...],
    spec: _CenterEmbedSpec,
    gen: torch.Generator,
) -> NestedProseExample:
    """Build exact center-embedded LIFO object-relative sentence (zero local shortcut)."""
    depth = len(spec.ents) - 2
    mods = _ModifierSpec(num_adjs=spec.num_adjs)
    seq: list[str] = ["<bos>"]
    triples: list[OracleTriple] = [
        _append_clause(seq, cl, mods, gen) for cl in spec.prefix_distractors
    ]
    triples.extend(_append_center_stack(seq, spec.ents, spec.verbs, mods, gen))

    lvl = spec.query_level
    t_subj = spec.ents[lvl]
    t_obj = spec.ents[depth + 1] if lvl == 0 else spec.ents[lvl - 1]
    foil = (spec.ents[1] if lvl == 0 else spec.ents[0]) if spec.ask_subject else (
        spec.ents[1] if lvl == 0 else spec.ents[lvl]
    )
    q_ent, target = (t_obj, t_subj) if spec.ask_subject else (t_subj, t_obj)
    q_pos, q_ent_pos, q_rel_pos, q_wh_pos = _append_query(
        seq, _QuerySpec(verb=spec.verbs[lvl], entity=q_ent, ask_subject=spec.ask_subject, mods=mods), gen
    )
    return NestedProseExample(
        prompt_ids=vocab.encode(seq),
        target_id=vocab.tok_to_id[target],
        foil_id=vocab.tok_to_id[foil],
        candidate_ids=tuple(vocab.tok_to_id[e] for e in pool),
        oracle=OracleSpanAnnotation(
            triples=tuple(triples),
            query_pos=q_pos,
            query_ent_pos=q_ent_pos,
            query_rel_pos=q_rel_pos,
            query_wh_pos=q_wh_pos,
        ),
    )


def _build_hop_prose_episode(
    vocab: NestedProseVocab,
    pool: tuple[str, ...],
    ents: list[str],
    q_cfg: tuple[str, bool, int],
    gen: torch.Generator,
) -> NestedProseExample:
    """Build multi-hop relational prose chain (`NP_0 v NP_1 . NP_1 v NP_2 . ...`)."""
    verb, ask_subject, num_adjs = q_cfg
    mods = _ModifierSpec(num_adjs=num_adjs)
    seq: list[str] = ["<bos>"]
    triples = tuple(
        _append_clause(seq, (ents[idx], verb, ents[idx + 1]), mods, gen)
        for idx in range(len(ents) - 1)
    )
    q_ent, target = (ents[-1], ents[0]) if ask_subject else (ents[0], ents[-1])
    q_pos, q_ent_pos, q_rel_pos, q_wh_pos = _append_query(
        seq, _QuerySpec(verb=verb, entity=q_ent, ask_subject=ask_subject, mods=mods, chain_prefix=True), gen
    )
    return NestedProseExample(
        prompt_ids=vocab.encode(seq),
        target_id=vocab.tok_to_id[target],
        foil_id=vocab.tok_to_id[ents[1]],
        candidate_ids=tuple(vocab.tok_to_id[e] for e in pool),
        oracle=OracleSpanAnnotation(
            triples=triples,
            query_pos=q_pos,
            query_ent_pos=q_ent_pos,
            query_rel_pos=q_rel_pos,
            query_wh_pos=q_wh_pos,
        ),
    )


def _sample_simple_training_example(
    vocab: NestedProseVocab,
    mods: _ModifierSpec,
    *,
    ask_subject: bool,
    gen: torch.Generator,
) -> NestedProseExample:
    """Sample a competing same-verb 2-to-3 clause simple prose training episode."""
    n_extra = _randint(0, 1, gen)
    ents = _pick_distinct(TRAIN_ENTITIES, 4 + 2 * n_extra, gen)
    verb = VERBS[_randint(0, len(VERBS) - 1, gen)]
    clauses = [(ents[0], verb, ents[1]), (ents[2], verb, ents[3])]
    if n_extra == 1:
        clauses.append((ents[4], VERBS[_randint(0, len(VERBS) - 1, gen)], ents[5]))
    q_idx = _randint(0, 1, gen)
    s_q, _, o_q = clauses[q_idx]
    s_f, _, o_f = clauses[1 - q_idx]
    q_ent, target, foil = (o_q, s_q, s_f) if ask_subject else (s_q, o_q, o_f)
    return _build_competing_simple_episode(
        vocab, TRAIN_ENTITIES, clauses, (verb, q_ent, target, foil, ask_subject), mods, gen
    )


def _sample_pp_or_reuse_training_example(
    vocab: NestedProseVocab,
    mods: _ModifierSpec,
    *,
    ask_subject: bool,
    gen: torch.Generator,
) -> NestedProseExample:
    """Sample a simple PP-modified or shared-phrase-reuse training episode."""
    if _randint(0, 1, gen) == 0:
        return _sample_simple_training_example(vocab, mods, ask_subject=ask_subject, gen=gen)
    ents = _pick_distinct(TRAIN_ENTITIES, 4, gen)
    v0, v1 = _pick_distinct(VERBS, 2, gen)
    ask_first = _randint(0, 1, gen) == 0
    q_verb = v0 if ask_first else v1
    clauses = [(ents[0], v0, ents[1]), (ents[0], v1, ents[2]), (ents[3], v0, ents[2])]
    target, foil = (ents[1], ents[2]) if ask_first else (ents[2], ents[1])
    return _build_competing_simple_episode(
        vocab, TRAIN_ENTITIES, clauses, (q_verb, ents[0], target, foil, False), mods, gen
    )


def _sample_nested_training_example(
    vocab: NestedProseVocab,
    *,
    max_depth: int,
    subject_attached: bool,
    ask_subject: bool,
    num_adjs: int,
    gen: torch.Generator,
) -> NestedProseExample:
    """Sample a depth `1..max_depth` nested RC episode with 50% `that`-RC prefix & 25% simple prefix."""
    depth = _randint(1, max(1, max_depth), gen)
    mode = _randint(0, 3, gen)
    extra = 3 if mode >= 2 else (2 if mode == 1 else 0)
    all_ents = _pick_distinct(TRAIN_ENTITIES, depth + 2 + extra, gen)
    prefix = (
        ((all_ents[depth + 2], VERBS[_randint(0, len(VERBS) - 1, gen)], all_ents[depth + 3]),)
        if mode == 1
        else ()
    )
    prefix_rc = (
        (
            all_ents[depth + 2],
            VERBS[_randint(0, len(VERBS) - 1, gen)],
            all_ents[depth + 3],
            VERBS[_randint(0, len(VERBS) - 1, gen)],
            all_ents[depth + 4],
        )
        if mode >= 2
        else None
    )
    v_shared = VERBS[_randint(0, len(VERBS) - 1, gen)]
    verbs = [v_shared] * (depth + 1) if _randint(0, 1, gen) == 1 else _pick_distinct(VERBS, depth + 1, gen)
    return _build_nested_chain_episode(
        vocab,
        TRAIN_ENTITIES,
        _NestedChainSpec(
            ents=all_ents[: depth + 2],
            verbs=verbs,
            subject_attached=subject_attached,
            ask_subject=ask_subject,
            num_adjs=num_adjs,
            distractors=[],
            prefix_distractors=prefix,
            prefix_rc=prefix_rc,
        ),
        gen,
    )


def _sample_center_training_example(
    vocab: NestedProseVocab,
    *,
    max_depth: int,
    ask_subject: bool,
    num_adjs: int,
    gen: torch.Generator,
) -> NestedProseExample:
    """Sample a LIFO center-embedded episode with 50% prefix distractor solvable within T<=3."""
    depth = _randint(1, max(1, max_depth), gen)
    use_prefix = _randint(0, 1, gen) == 1
    all_ents = _pick_distinct(TRAIN_ENTITIES, depth + 2 + (2 if use_prefix else 0), gen)
    prefix = (
        ((all_ents[depth + 2], VERBS[_randint(0, len(VERBS) - 1, gen)], all_ents[depth + 3]),)
        if use_prefix
        else ()
    )
    min_lvl = 0 if depth <= 1 else 1
    return _build_center_embedded_episode(
        vocab,
        TRAIN_ENTITIES,
        _CenterEmbedSpec(
            ents=all_ents[: depth + 2],
            verbs=_pick_distinct(VERBS, depth + 1, gen),
            query_level=_randint(min_lvl, depth, gen),
            ask_subject=ask_subject,
            num_adjs=num_adjs,
            prefix_distractors=prefix,
        ),
        gen,
    )


def _build_training_example(
    vocab: NestedProseVocab,
    b_idx: int,
    limits: tuple[int, int, int],
    gen: torch.Generator,
) -> NestedProseExample:
    """Dispatch one balanced training episode across simple, PP/reuse, nested RC, center, and 2-hop."""
    max_depth, max_adjs, max_pps = limits
    bucket = b_idx % 6
    ask_subject = _randint(0, 1, gen) == 1
    adjs = _randint(0, max_adjs, gen)
    if bucket == 0:
        return _sample_simple_training_example(
            vocab, _ModifierSpec(num_adjs=adjs, num_pps=0), ask_subject=ask_subject, gen=gen
        )
    if bucket == 1:
        return _sample_pp_or_reuse_training_example(
            vocab, _ModifierSpec(num_adjs=adjs, num_pps=max_pps), ask_subject=ask_subject, gen=gen
        )
    if bucket in {2, 3}:
        return _sample_nested_training_example(
            vocab,
            max_depth=max_depth,
            subject_attached=bucket == 2,
            ask_subject=ask_subject,
            num_adjs=adjs,
            gen=gen,
        )
    if bucket == 4:
        return _sample_center_training_example(
            vocab, max_depth=max_depth, ask_subject=ask_subject, num_adjs=adjs, gen=gen
        )
    return _build_hop_prose_episode(
        vocab,
        TRAIN_ENTITIES,
        _pick_distinct(TRAIN_ENTITIES, 3, gen),
        (VERBS[_randint(0, len(VERBS) - 1, gen)], ask_subject, adjs),
        gen,
    )


def build_nested_prose_training_batch(
    vocab: NestedProseVocab,
    batch_size: int,
    *,
    max_depth: int = 2,
    max_adjs: int = 2,
    max_pps: int = 1,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[OracleSpanAnnotation]]:
    """Build padded `(xb, yb, answer_mask, oracles)` using strictly `TRAIN_ENTITIES`."""
    examples = [
        _build_training_example(vocab, b_idx, (max_depth, max_adjs, max_pps), gen)
        for b_idx in range(batch_size)
    ]
    rows = [[*ex.prompt_ids, ex.target_id] for ex in examples]
    max_len = max(len(r) for r in rows)
    pad_id = vocab.pad_id
    x_mat = torch.full((batch_size, max_len - 1), pad_id, dtype=torch.long)
    y_mat = torch.full((batch_size, max_len - 1), pad_id, dtype=torch.long)
    m_mat = torch.zeros((batch_size, max_len - 1), dtype=torch.bool)
    for idx, row in enumerate(rows):
        seq_l = len(row) - 1
        x_mat[idx, :seq_l] = torch.tensor(row[:-1], dtype=torch.long)
        y_mat[idx, :seq_l] = torch.tensor(row[1:], dtype=torch.long)
        m_mat[(idx, seq_l - 1)] = True
    return x_mat, y_mat, m_mat, [ex.oracle for ex in examples]


def build_simple_prose_suite(
    vocab: NestedProseVocab,
    *,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    num_adjs: int = 1,
    num_pps: int = 0,
    num_distractors: int = 0,
    seed: int = 101,
) -> list[NestedCounterfactualPair]:
    """Build competing same-verb swapped-entity counterfactual twins on simple literal prose."""
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    mods = _ModifierSpec(num_adjs=num_adjs, num_pps=num_pps)
    pairs: list[NestedCounterfactualPair] = []
    for p_idx in range(num_pairs):
        ask_subj = p_idx % 2 == 0
        ents = _pick_distinct(pool, min(4 + 2 * num_distractors, len(pool)), gen)
        verb = VERBS[_randint(0, len(VERBS) - 1, gen)]
        extras = [
            (ents[4 + 2 * d], VERBS[(d + 1) % len(VERBS)], ents[5 + 2 * d])
            for d in range(num_distractors)
            if 5 + 2 * d < len(ents)
        ]
        cl_a = [(ents[0], verb, ents[1]), (ents[2], verb, ents[3]), *extras]
        cl_b = (
            [(ents[2], verb, ents[1]), (ents[0], verb, ents[3]), *extras]
            if ask_subj
            else [(ents[0], verb, ents[3]), (ents[2], verb, ents[1]), *extras]
        )
        q_ent = ents[1] if ask_subj else ents[0]
        tgt_a, tgt_b = (ents[0], ents[2]) if ask_subj else (ents[1], ents[3])
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_competing_simple_episode(
            vocab, pool, cl_a, (verb, q_ent, tgt_a, tgt_b, ask_subj), mods, torch.Generator().manual_seed(ep_seed)
        )
        twin_b = _build_competing_simple_episode(
            vocab, pool, cl_b, (verb, q_ent, tgt_b, tgt_a, ask_subj), mods, torch.Generator().manual_seed(ep_seed)
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def _make_nested_distractors(
    all_ents: list[str], depth: int, num_dist: int, num_pref: int, *, prefix_with_that: bool
) -> tuple[list[tuple[str, str, str]], tuple[tuple[str, str, str], ...], tuple[str, str, str, str, str] | None]:
    """Slice trailing, simple-prefix, and `that`-RC prefix distractors from `all_ents`."""
    d_clauses = [
        (all_ents[depth + 2 + 2 * d], VERBS[d % len(VERBS)], all_ents[depth + 3 + 2 * d])
        for d in range(num_dist)
        if depth + 3 + 2 * d < len(all_ents)
    ]
    p_off = depth + 2 + 2 * num_dist
    p_clauses = tuple(
        (all_ents[p_off + 2 * p], VERBS[(p + 1) % len(VERBS)], all_ents[p_off + 1 + 2 * p])
        for p in range(num_pref)
        if p_off + 1 + 2 * p < len(all_ents)
    )
    rc_off = p_off + 2 * num_pref
    p_rc = (
        (all_ents[rc_off], VERBS[0], all_ents[rc_off + 1], VERBS[1], all_ents[rc_off + 2])
        if prefix_with_that and rc_off + 2 < len(all_ents)
        else None
    )
    return d_clauses, p_clauses, p_rc


def build_identical_multiset_nested_suite(
    vocab: NestedProseVocab,
    *,
    depth: int = 1,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    same_verb: bool = True,
    num_adjs: int = 0,
    num_distractors: int = 0,
    num_prefix_distractors: int = 0,
    prefix_with_that: bool = False,
    seed: int = 202,
) -> list[NestedCounterfactualPair]:
    """Build identical-multiset counterfactual twins contrasting subject- vs object-attached RCs."""
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    pairs: list[NestedCounterfactualPair] = []
    need = depth + 2 + 2 * (num_distractors + num_prefix_distractors) + (3 if prefix_with_that else 0)
    for _ in range(num_pairs):
        all_ents = _pick_distinct(pool, min(need, len(pool)), gen)
        v_shared = VERBS[_randint(0, len(VERBS) - 1, gen)]
        verbs = [v_shared] * (depth + 1) if same_verb else _pick_distinct(VERBS, depth + 1, gen)
        d_clauses, p_clauses, p_rc = _make_nested_distractors(
            all_ents, depth, num_distractors, num_prefix_distractors, prefix_with_that=prefix_with_that
        )
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_nested_chain_episode(
            vocab,
            pool,
            _NestedChainSpec(all_ents[: depth + 2], verbs, subject_attached=True, ask_subject=True, num_adjs=num_adjs, distractors=d_clauses, prefix_distractors=p_clauses, prefix_rc=p_rc),
            torch.Generator().manual_seed(ep_seed),
        )
        twin_b = _build_nested_chain_episode(
            vocab,
            pool,
            _NestedChainSpec(all_ents[: depth + 2], verbs, subject_attached=False, ask_subject=True, num_adjs=num_adjs, distractors=d_clauses, prefix_distractors=p_clauses, prefix_rc=p_rc),
            torch.Generator().manual_seed(ep_seed),
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def build_center_embedded_suite(
    vocab: NestedProseVocab,
    *,
    depth: int = 2,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    num_adjs: int = 0,
    seed: int = 303,
) -> list[NestedCounterfactualPair]:
    """Build counterfactual entity-swapped twins across ALL depths `0..depth` of LIFO center-embedding."""
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    pairs: list[NestedCounterfactualPair] = []
    for p_idx in range(num_pairs):
        ents = _pick_distinct(pool, depth + 2, gen)
        verbs = _pick_distinct(VERBS, depth + 1, gen)
        lvl = p_idx % (depth + 1)
        ask_subj = (p_idx // (depth + 1)) % 2 == 0
        swapped = list(ents)
        t_idx = lvl if ask_subj else (depth + 1 if lvl == 0 else lvl - 1)
        q_idx = (depth + 1 if lvl == 0 else lvl - 1) if ask_subj else lvl
        other = next(i for i in range(depth + 2) if i not in {t_idx, q_idx})
        swapped[t_idx], swapped[other] = swapped[other], swapped[t_idx]
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_center_embedded_episode(
            vocab,
            pool,
            _CenterEmbedSpec(ents, verbs, query_level=lvl, ask_subject=ask_subj, num_adjs=num_adjs),
            torch.Generator().manual_seed(ep_seed),
        )
        twin_b = _build_center_embedded_episode(
            vocab,
            pool,
            _CenterEmbedSpec(swapped, verbs, query_level=lvl, ask_subject=ask_subj, num_adjs=num_adjs),
            torch.Generator().manual_seed(ep_seed),
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def build_hop_prose_suite(
    vocab: NestedProseVocab,
    *,
    hops: int = 2,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    num_adjs: int = 1,
    seed: int = 404,
) -> list[NestedCounterfactualPair]:
    """Build multi-hop relational prose chains (`hops=2` train -> `hops=3` held-out)."""
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    pairs: list[NestedCounterfactualPair] = []
    for p_idx in range(num_pairs):
        ents = _pick_distinct(pool, hops + 1, gen)
        verb = VERBS[_randint(0, len(VERBS) - 1, gen)]
        ask_subj = p_idx % 2 == 0
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_hop_prose_episode(
            vocab, pool, ents, (verb, ask_subj, num_adjs), torch.Generator().manual_seed(ep_seed)
        )
        twin_b = _build_hop_prose_episode(
            vocab, pool, list(reversed(ents)), (verb, ask_subj, num_adjs), torch.Generator().manual_seed(ep_seed)
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def build_shared_phrase_reuse_suite(
    vocab: NestedProseVocab,
    *,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    num_adjs: int = 2,
    num_pps: int = 1,
    seed: int = 505,
) -> list[NestedCounterfactualPair]:
    """Build twins where the same long NP participates in two independent verbs (`e0 v0 e1 . e0 v1 e2`)."""
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    mods = _ModifierSpec(num_adjs=num_adjs, num_pps=num_pps)
    pairs: list[NestedCounterfactualPair] = []
    for p_idx in range(num_pairs):
        ents = _pick_distinct(pool, 4, gen)
        v0, v1 = _pick_distinct(VERBS, 2, gen)
        ask_first = p_idx % 2 == 0
        q_verb = v0 if ask_first else v1
        cl_a = [(ents[0], v0, ents[1]), (ents[0], v1, ents[2]), (ents[3], v0, ents[2])]
        cl_b = [(ents[0], v0, ents[2]), (ents[0], v1, ents[1]), (ents[3], v0, ents[1])]
        tgt_a, tgt_b = (ents[1], ents[2]) if ask_first else (ents[2], ents[1])
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_competing_simple_episode(
            vocab, pool, cl_a, (q_verb, ents[0], tgt_a, tgt_b, False), mods, torch.Generator().manual_seed(ep_seed)
        )
        twin_b = _build_competing_simple_episode(
            vocab, pool, cl_b, (q_verb, ents[0], tgt_b, tgt_a, False), mods, torch.Generator().manual_seed(ep_seed)
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def _build_latin_four_clauses(
    ents: list[str], verbs: list[str], gen: torch.Generator
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Build randomized Latin-square 4-clause twins (`a v x, a w y, b v y, b w x` vs `x <-> y`)."""
    a_e, b_e, x_e, y_e = ents[0], ents[1], ents[2], ents[3]
    v_t, w_t = verbs[0], verbs[1]
    perm = torch.randperm(4, generator=gen)
    order = [int(perm[i].item()) for i in range(4)]
    base_a = [(a_e, v_t, x_e), (a_e, w_t, y_e), (b_e, v_t, y_e), (b_e, w_t, x_e)]
    base_b = [(a_e, v_t, y_e), (a_e, w_t, x_e), (b_e, v_t, x_e), (b_e, w_t, y_e)]
    return [base_a[i] for i in order], [base_b[i] for i in order]


def _latin_lookups(ents: list[str], verbs: list[str]) -> tuple[tuple[str, str, str, str, bool], ...]:
    a_e, b_e, x_e, y_e = ents[0], ents[1], ents[2], ents[3]
    v_t, w_t = verbs[0], verbs[1]
    return (
        (v_t, a_e, x_e, y_e, False),
        (w_t, a_e, y_e, x_e, False),
        (v_t, b_e, y_e, x_e, False),
        (w_t, b_e, x_e, y_e, False),
        (v_t, x_e, a_e, b_e, True),
        (w_t, x_e, b_e, a_e, True),
        (v_t, y_e, b_e, a_e, True),
        (w_t, y_e, a_e, b_e, True),
    )


def build_balanced_four_clause_suite(
    vocab: NestedProseVocab,
    *,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    num_adjs: int = 1,
    num_pps: int = 0,
    seed: int = 606,
) -> list[NestedCounterfactualPair]:
    """Build Codex's balanced 4-clause Latin-square twins across all 8 directed lookups."""
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    mods = _ModifierSpec(num_adjs=num_adjs, num_pps=num_pps)
    pairs: list[NestedCounterfactualPair] = []
    for p_idx in range(num_pairs):
        ents = _pick_distinct(pool, 4, gen)
        verbs = _pick_distinct(VERBS, 2, gen)
        cl_a, cl_b = _build_latin_four_clauses(ents, verbs, gen)
        v_q, q_e, ta, tb, ask_s = _latin_lookups(ents, verbs)[p_idx % 8]
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_competing_simple_episode(
            vocab, pool, cl_a, (v_q, q_e, ta, tb, ask_s), mods, torch.Generator().manual_seed(ep_seed)
        )
        twin_b = _build_competing_simple_episode(
            vocab, pool, cl_b, (v_q, q_e, tb, ta, ask_s), mods, torch.Generator().manual_seed(ep_seed)
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def _repeated_center_pair_spec(
    pool: tuple[str, ...], depth: int, p_idx: int, gen: torch.Generator
) -> tuple[list[str], list[str], list[str], int, int, bool]:
    """Construct repeated-entity center-embedding entity list and verb-swapped twin."""
    level_pairs = [(lo, hi) for lo in range(depth - 1) for hi in range(lo + 2, depth + 1)]
    l_lo, l_hi = level_pairs[p_idx % len(level_pairs)]
    ask_subj = (p_idx // len(level_pairs)) % 2 == 1
    ents = _pick_distinct(pool, depth + 2, gen)
    if ask_subj:
        obj_lo = depth + 1 if l_lo == 0 else l_lo - 1
        ents[l_hi - 1] = ents[obj_lo]
    else:
        ents[l_hi] = ents[l_lo]
    verbs_a = _pick_distinct(VERBS, depth + 1, gen)
    verbs_b = list(verbs_a)
    verbs_b[l_lo], verbs_b[l_hi] = verbs_b[l_hi], verbs_b[l_lo]
    return ents, verbs_a, verbs_b, l_lo, l_hi, ask_subj


def build_repeated_center_verb_swap_suite(
    vocab: NestedProseVocab,
    *,
    depth: int = 2,
    num_pairs: int = 32,
    held_out_entities: bool = True,
    num_adjs: int = 0,
    seed: int = 707,
) -> list[NestedCounterfactualPair]:
    """Build Codex's repeated-entity verb-swap center-embedding twins (zero circular-neighbor shortcut)."""
    if depth < 2:
        msg = f"depth must be >= 2 for repeated-entity verb-swap twins, got {depth}"
        raise ValueError(msg)
    gen = torch.Generator().manual_seed(seed)
    pool = HELDOUT_ENTITIES if held_out_entities else TRAIN_ENTITIES
    pairs: list[NestedCounterfactualPair] = []
    for p_idx in range(num_pairs):
        ents, verbs_a, verbs_b, l_lo, l_hi, ask_subj = _repeated_center_pair_spec(pool, depth, p_idx, gen)
        ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
        twin_a = _build_center_embedded_episode(
            vocab,
            pool,
            _CenterEmbedSpec(ents, verbs_a, query_level=l_hi, ask_subject=ask_subj, num_adjs=num_adjs),
            torch.Generator().manual_seed(ep_seed),
        )
        twin_b = _build_center_embedded_episode(
            vocab,
            pool,
            _CenterEmbedSpec(ents, verbs_b, query_level=l_lo, ask_subject=ask_subj, num_adjs=num_adjs),
            torch.Generator().manual_seed(ep_seed),
        )
        pairs.append(NestedCounterfactualPair(twin_a=twin_a, twin_b=twin_b))
    return pairs


def _branch_balanced4_examples(
    vocab: NestedProseVocab, mods: _ModifierSpec, gen: torch.Generator
) -> list[NestedProseExample]:
    """Branch one balanced 4-clause Latin-square prefix into all 8 directed questions."""
    ents = _pick_distinct(TRAIN_ENTITIES, 4, gen)
    verbs = _pick_distinct(VERBS, 2, gen)
    clauses, _ = _build_latin_four_clauses(ents, verbs, gen)
    ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
    return [
        _build_competing_simple_episode(
            vocab, TRAIN_ENTITIES, clauses, lk, mods, torch.Generator().manual_seed(ep_seed)
        )
        for lk in _latin_lookups(ents, verbs)
    ]


def _build_two_stack_center_episode(
    vocab: NestedProseVocab,
    stacks: tuple[tuple[list[str], list[str]], tuple[list[str], list[str]]],
    query: tuple[int, int, bool, int],
    gen: torch.Generator,
) -> NestedProseExample:
    """Build two competing reversed center-embedded stacks sharing entities (kills neighbor & first-NP shortcuts)."""
    s_idx, lvl, ask_s, num_adjs = query
    mods = _ModifierSpec(num_adjs=num_adjs)
    seq: list[str] = ["<bos>"]
    triples = _append_center_stack(seq, stacks[0][0], stacks[0][1], mods, gen)
    triples.extend(_append_center_stack(seq, stacks[1][0], stacks[1][1], mods, gen))
    ents_q, verbs_q = stacks[s_idx]
    depth = len(ents_q) - 2
    t_subj = ents_q[lvl]
    t_obj = ents_q[depth + 1] if lvl == 0 else ents_q[lvl - 1]
    q_ent, target = (t_obj, t_subj) if ask_s else (t_subj, t_obj)
    foil = ents_q[0] if target != ents_q[0] else ents_q[1]
    q_pos, q_ent_pos, q_rel_pos, q_wh_pos = _append_query(
        seq, _QuerySpec(verb=verbs_q[lvl], entity=q_ent, ask_subject=ask_s, mods=mods), gen
    )
    return NestedProseExample(
        prompt_ids=vocab.encode(seq),
        target_id=vocab.tok_to_id[target],
        foil_id=vocab.tok_to_id[foil],
        candidate_ids=tuple(vocab.tok_to_id[e] for e in TRAIN_ENTITIES),
        oracle=OracleSpanAnnotation(
            triples=tuple(triples),
            query_pos=q_pos,
            query_ent_pos=q_ent_pos,
            query_rel_pos=q_rel_pos,
            query_wh_pos=q_wh_pos,
        ),
    )


def _branch_center_examples(
    vocab: NestedProseVocab,
    *,
    max_depth: int,
    include_d2_lvl0: bool,
    num_adjs: int,
    gen: torch.Generator,
) -> list[NestedProseExample]:
    """Branch competing two-stack or within-stack repeated center prefixes across reachable levels & both dirs."""
    depth = _randint(1, max(1, max_depth), gen)
    min_lvl = 0 if (depth <= 1 or include_d2_lvl0) else 1
    ep_seed = int(torch.randint(0, 1_000_000, (1,), generator=gen).item())
    if _randint(0, 1, gen) == 0:
        # Codex sec. 0: two competing reversed stacks sharing entities (kills circular-neighbor & first-NP shortcuts).
        ents_pool = _pick_distinct(TRAIN_ENTITIES, depth + 3, gen)
        ents_a = [*ents_pool[: depth + 1], ents_pool[depth + 1]]
        ents_b = [*list(reversed(ents_pool[: depth + 1])), ents_pool[depth + 2]]
        v6 = _pick_distinct(VERBS, 6, gen)
        verbs_a = v6[: depth + 1]
        verbs_b = [v6[4], v6[5], v6[0], v6[1]] if depth == 3 else v6[depth + 1 : 2 * (depth + 1)]
        stacks = ((ents_a, verbs_a), (ents_b, verbs_b))
        return [
            _build_two_stack_center_episode(
                vocab, stacks, (s_idx, lvl, ask_s, num_adjs), torch.Generator().manual_seed(ep_seed)
            )
            for s_idx in (0, 1)
            for lvl in range(min_lvl, depth + 1)
            for ask_s in (False, True)
        ]

    ents = _pick_distinct(TRAIN_ENTITIES, depth + 2, gen)
    if depth >= 2:
        l_lo = _randint(0, depth - 2, gen)
        l_hi = _randint(l_lo + 2, depth, gen)
        if _randint(0, 1, gen) == 0:
            ents[l_hi] = ents[l_lo]
        else:
            obj_lo = depth + 1 if l_lo == 0 else l_lo - 1
            ents[l_hi - 1] = ents[obj_lo]
    verbs = _pick_distinct(VERBS, depth + 1, gen)
    return [
        _build_center_embedded_episode(
            vocab,
            TRAIN_ENTITIES,
            _CenterEmbedSpec(ents, verbs, query_level=lvl, ask_subject=ask_s, num_adjs=num_adjs),
            torch.Generator().manual_seed(ep_seed),
        )
        for lvl in range(min_lvl, depth + 1)
        for ask_s in (False, True)
    ]


def _sample_phase_examples(
    vocab: NestedProseVocab,
    phase: str,
    p_idx: int,
    opts: tuple[int, int, int, bool],
    gen: torch.Generator,
) -> list[NestedProseExample]:
    """Sample multi-query continuations for one declarative prefix under curriculum `phase`."""
    max_depth, max_adjs, max_pps, include_d2_lvl0 = opts
    adjs = _randint(0, max_adjs, gen)
    if phase == "balanced4":
        return _branch_balanced4_examples(vocab, _ModifierSpec(adjs, 0), gen)
    if phase == "balanced4_pp":
        return _branch_balanced4_examples(vocab, _ModifierSpec(adjs, 0 if p_idx % 3 == 0 else max_pps), gen)
    if phase == "center_rep":
        return _branch_center_examples(
            vocab, max_depth=max_depth, include_d2_lvl0=include_d2_lvl0, num_adjs=adjs, gen=gen
        )
    slot = p_idx % 4
    if slot == 0:
        return _branch_balanced4_examples(vocab, _ModifierSpec(adjs, 0 if _randint(0, 1, gen) == 0 else max_pps), gen)
    if slot == 1:
        return _branch_center_examples(
            vocab, max_depth=max_depth, include_d2_lvl0=include_d2_lvl0, num_adjs=adjs, gen=gen
        )
    if slot == 2:
        return [
            _sample_nested_training_example(
                vocab, max_depth=max_depth, subject_attached=sa, ask_subject=True, num_adjs=adjs, gen=gen
            )
            for sa in (True, False)
        ]
    h_ents = _pick_distinct(TRAIN_ENTITIES, 3, gen)
    verb = VERBS[_randint(0, len(VERBS) - 1, gen)]
    return [_build_hop_prose_episode(vocab, TRAIN_ENTITIES, h_ents, (verb, s, adjs), gen) for s in (False, True)]


def build_multi_query_training_batch(
    vocab: NestedProseVocab,
    num_prefixes: int,
    *,
    phase: str = "joint",
    max_depth: int = 2,
    max_adjs: int = 2,
    max_pps: int = 1,
    include_d2_lvl0: bool = False,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build multi-query continuation batch `(xb, yb, answer_mask)` using strictly `TRAIN_ENTITIES`."""
    opts = (max_depth, max_adjs, max_pps, include_d2_lvl0)
    examples: list[NestedProseExample] = []
    for p_idx in range(num_prefixes):
        examples.extend(_sample_phase_examples(vocab, phase, p_idx, opts, gen))
    rows = [[*ex.prompt_ids, ex.target_id] for ex in examples]
    max_len = max(len(r) for r in rows)
    pad_id = vocab.pad_id
    x_mat = torch.full((len(rows), max_len - 1), pad_id, dtype=torch.long)
    y_mat = torch.full((len(rows), max_len - 1), pad_id, dtype=torch.long)
    m_mat = torch.zeros((len(rows), max_len - 1), dtype=torch.bool)
    for idx, row in enumerate(rows):
        sl = len(row) - 1
        x_mat[idx, :sl] = torch.tensor(row[:-1], dtype=torch.long)
        y_mat[idx, :sl] = torch.tensor(row[1:], dtype=torch.long)
        m_mat[(idx, sl - 1)] = True
    return x_mat, y_mat, m_mat
