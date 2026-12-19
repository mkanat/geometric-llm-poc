"""Typed semantic world representations and generators for ARO Deep Reasoning Evaluation v1.

Generates structured, symbolic `World` specifications BEFORE any English rendering so that:
  1. An independent symbolic oracle (`deep_reasoning_oracle.py`) derives ground truth directly
     from `relations` and `ordered_events` without trusting generator labels.
  2. Counterfactual twins (`WorldGroup`) change exactly the intended semantic assignment
     (including intermediate-edge and early-event counterfactuals) while preserving candidate
     frequencies, answer balance, and identical question text.
  3. Every compositional/deep world also emits constituent single-edge atomic `World`s to
     separate atomic retrieval failure from composition failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from aro.data.deep_reasoning_templates import get_lexicon

if TYPE_CHECKING:
    from aro.data.deep_reasoning_templates import (
        GeneralizationSplit,
        PoolSplit,
        RelationKind,
        SplitLexicon,
    )

type FamilyName = Literal[
    "atomic",
    "long_retrieval",
    "compositional_joins",
    "state_updates",
    "recursive_syntax",
    "distributed_composition",
]
type QueryDirection = Literal["forward", "inverse"]
type JoinVariant = Literal["same_relation", "mixed_relation", "mixed_direction"]
type UpdateSubtask = Literal["explicit_reassignment", "ownership_transfer", "composed_state"]
type SyntaxControl = Literal["center_embedded", "pp_control", "flat_control", "right_branching"]
type FactPlacement = Literal["clustered", "distributed", "reverse_ordered"]


@dataclass(frozen=True, slots=True)
class RelationEdge:
    """One static typed binary relation `(head, relation, tail)` in a semantic world."""

    edge_id: str
    head: str
    relation: RelationKind
    tail: str
    verb: str = ""
    group_index: int = 0
    depth_level: int = 0


@dataclass(frozen=True, slots=True)
class OrderedEvent:
    """One chronological state-update event in a sequential world."""

    step: int
    event_kind: Literal["assign", "transfer", "noop"]
    actor: str
    item: str
    target: str
    use_pronoun: bool = False


@dataclass(frozen=True, slots=True)
class WorldQuery:
    """Symbolic query specification solved independently by the oracle."""

    query_kind: Literal["direct_edge", "path_join", "state_value", "state_owner", "state_composed", "syntax_clause"]
    start_entity: str
    relation_chain: tuple[RelationKind, ...]
    direction: QueryDirection
    verb: str = ""
    target_edge_ids: tuple[str, ...] = ()
    queried_depth: int = 0


@dataclass(frozen=True, slots=True)
class World:
    """Complete typed semantic world before English rendering."""

    world_id: str
    family: FamilyName
    split: GeneralizationSplit
    pool_split: PoolSplit
    difficulty: int
    entities: tuple[str, ...]
    relations: tuple[RelationEdge, ...]
    ordered_events: tuple[OrderedEvent, ...]
    query: WorldQuery
    correct_answer: str
    foil_answer: str
    candidate_answers: tuple[str, ...]
    supporting_edges: tuple[str, ...]
    required_path: tuple[str, ...]
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class WorldGroup:
    """Counterbalanced group of matched counterfactual worlds + optional constituent atomic worlds."""

    group_id: str
    family: FamilyName
    split: GeneralizationSplit
    difficulty: int
    variations: tuple[World, ...]
    constituent_worlds: tuple[World, ...] = ()
    counterfactual_kind: str = "role_swap"


@dataclass(frozen=True, slots=True)
class WorldGenConfig:
    """Configuration for generating deterministic counterfactual `WorldGroup`s."""

    family: FamilyName
    split: GeneralizationSplit = "template_transfer"
    pool_split: PoolSplit = "test"
    num_groups: int = 32
    difficulty: int = 2
    num_paths: int = 2
    seed: int = 42
    variant: str = "default"
    repeated_verbs: bool = False


def _randperm_list(n: int, gen: torch.Generator) -> list[int]:
    perm = torch.randperm(n, generator=gen)
    return [int(perm[i].item()) for i in range(n)]


def pick_distinct(items: tuple[str, ...], count: int, gen: torch.Generator) -> tuple[str, ...]:
    """Deterministically sample `count` distinct entries from `items` using `gen`."""
    if count > len(items):
        raise ValueError(f"Requested {count} distinct items from pool of size {len(items)}")
    return tuple(items[idx] for idx in _randperm_list(len(items), gen)[:count])


def _swap_adjacent_pairs(items: tuple[str, ...]) -> tuple[str, ...]:
    out = list(items)
    for i in range(0, len(out) - 1, 2):
        out[i], out[i + 1] = out[i + 1], out[i]
    return tuple(out)


def _atomic_relation_pools(rel: RelationKind, lex: SplitLexicon) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if rel == "color":
        return lex.objects, lex.colors
    if rel == "possession":
        return lex.people, lex.objects
    if rel == "containment":
        return lex.objects, lex.containers
    if rel == "location":
        return lex.people, lex.locations
    return lex.animals, lex.animals


def _parse_rel(name: str) -> RelationKind:
    valid: dict[str, RelationKind] = {
        "color": "color",
        "possession": "possession",
        "containment": "containment",
        "location": "location",
        "action": "action",
    }
    if name not in valid:
        raise ValueError(f"Unknown atomic relation variant: {name!r}")
    return valid[name]


@dataclass(frozen=True, slots=True)
class _AtomicSpec:
    idx: int
    rel: RelationKind
    heads: tuple[str, ...]
    tails: tuple[str, ...]
    verb: str
    direction: QueryDirection
    order: tuple[int, ...]


def _make_atomic_variation(spec: _AtomicSpec, cfg: WorldGenConfig, swap_idx: int, q_slot: int) -> World:
    t_cur = (spec.tails[1], spec.tails[0], *spec.tails[2:]) if swap_idx == 1 else spec.tails
    raw_edges = tuple(
        RelationEdge(f"e{j}", spec.heads[j], spec.rel, t_cur[j], verb=spec.verb, group_index=j)
        for j in range(len(spec.heads))
    )
    edges = tuple(raw_edges[o] for o in spec.order)
    other = 1 - q_slot
    if spec.direction == "forward":
        start, ans, foil, cands, eid = spec.heads[q_slot], t_cur[q_slot], t_cur[other], t_cur, f"e{q_slot}"
    else:
        owner_idx = other if swap_idx == 1 else q_slot
        foil_idx = 1 - owner_idx
        start, ans, foil, cands, eid = spec.tails[q_slot], spec.heads[owner_idx], spec.heads[foil_idx], spec.heads, f"e{owner_idx}"
    return World(
        world_id=f"atomic_{spec.idx:03d}_s{swap_idx}_q{q_slot}",
        family=cfg.family,
        split=cfg.split,
        pool_split=cfg.pool_split,
        difficulty=1,
        entities=spec.heads + spec.tails,
        relations=edges,
        ordered_events=(),
        query=WorldQuery("direct_edge", start, (spec.rel,), spec.direction, verb=spec.verb, target_edge_ids=(eid,)),
        correct_answer=ans,
        foil_answer=foil,
        candidate_answers=cands,
        supporting_edges=(eid,),
        required_path=(start, ans),
        metadata=(("relation", spec.rel), ("swap", str(swap_idx)), ("q_slot", str(q_slot))),
    )


def _build_atomic_group(idx: int, cfg: WorldGenConfig, lex: SplitLexicon, gen: torch.Generator) -> WorldGroup:
    rel_cycle: tuple[RelationKind, ...] = ("color", "possession", "containment", "location", "action")
    rel: RelationKind = rel_cycle[idx % len(rel_cycle)] if cfg.variant == "default" else _parse_rel(cfg.variant)
    k = max(2, cfg.num_paths)
    h_pool, t_pool = _atomic_relation_pools(rel, lex)
    if rel == "action":
        ents = pick_distinct(h_pool, 2 * k, gen)
        heads, tails, verb = ents[:k], ents[k:], pick_distinct(lex.verbs, 1, gen)[0]
    else:
        heads, tails, verb = pick_distinct(h_pool, k, gen), pick_distinct(t_pool, k, gen), ""
    spec = _AtomicSpec(idx, rel, heads, tails, verb, "forward" if (idx % 2 == 0) else "inverse", tuple(_randperm_list(k, gen)))
    variations = tuple(_make_atomic_variation(spec, cfg, s, q) for s in (0, 1) for q in (0, 1))
    return WorldGroup(f"atomic_{rel}_{idx:03d}", cfg.family, cfg.split, 1, variations, (), "assignment_swap")


def _make_constituent_worlds(
    base_id: str,
    cfg: WorldGenConfig,
    edges: tuple[RelationEdge, ...],
    path_edges: tuple[RelationEdge, ...],
    alt_edges: tuple[RelationEdge, ...],
) -> tuple[World, ...]:
    """Emit one direct single-edge atomic `World` for every edge in `path_edges`."""
    entities = tuple(dict.fromkeys(w for e in edges for w in (e.head, e.tail)))
    return tuple(
        World(
            world_id=f"{base_id}_const_{step_idx}",
            family="atomic",
            split=cfg.split,
            pool_split=cfg.pool_split,
            difficulty=1,
            entities=entities,
            relations=edges,
            ordered_events=(),
            query=WorldQuery(
                "direct_edge",
                e_pos.head,
                (e_pos.relation,),
                "forward",
                verb=e_pos.verb,
                target_edge_ids=(e_pos.edge_id,),
            ),
            correct_answer=e_pos.tail,
            foil_answer=e_alt.tail,
            candidate_answers=(e_pos.tail, e_alt.tail),
            supporting_edges=(e_pos.edge_id,),
            required_path=(e_pos.head, e_pos.tail),
            metadata=(("constituent_of", base_id), ("edge_depth", str(step_idx))),
        )
        for step_idx, (e_pos, e_alt) in enumerate(zip(path_edges, alt_edges, strict=True))
    )


def _sample_join_layers(
    depth: int,
    k: int,
    variant: JoinVariant,
    lex: SplitLexicon,
    gen: torch.Generator,
) -> tuple[tuple[tuple[str, ...], ...], tuple[RelationKind, ...]]:
    if variant == "same_relation":
        objs = pick_distinct(lex.objects, k, gen)
        conts = pick_distinct(lex.containers, k * max(1, depth - 1), gen)
        locs = pick_distinct(lex.locations, k, gen)
        layers: list[tuple[str, ...]] = [objs, *(conts[lvl * k : (lvl + 1) * k] for lvl in range(depth - 1)), locs]
        rels: tuple[RelationKind, ...] = tuple("containment" for _ in range(depth))
        return tuple(layers), rels
    people = pick_distinct(lex.people, k, gen)
    objs = pick_distinct(lex.objects, k, gen)
    conts = pick_distinct(lex.containers, k * max(1, depth - 2), gen)
    cols = pick_distinct(lex.colors, k, gen)
    locs = pick_distinct(lex.locations, k, gen)
    if depth == 1:
        return (people, objs), ("possession",)
    if depth == 2:
        return (people, objs, cols), ("possession", "color")
    if depth == 3:
        return (people, objs, conts[:k], cols), ("possession", "containment", "color")
    return (people, objs, conts[:k], locs, cols), ("possession", "containment", "containment", "color")


@dataclass(frozen=True, slots=True)
class _JoinSpec:
    idx: int
    depth: int
    k: int
    variant: JoinVariant
    layers: tuple[tuple[str, ...], ...]
    rels: tuple[RelationKind, ...]
    direction: QueryDirection
    swap_layer: int
    base_perm: tuple[int, ...]


def _build_join_swap_state(spec: _JoinSpec, swap_bit: int) -> tuple[tuple[RelationEdge, ...], list[tuple[RelationEdge, ...]]]:
    raw_edges: list[RelationEdge] = []
    for lvl in range(spec.depth):
        src_lyr, dst_lyr = spec.layers[lvl], spec.layers[lvl + 1]
        for p_idx in range(spec.k):
            dst_idx = (1 - p_idx) if (swap_bit == 1 and lvl == spec.swap_layer and p_idx < 2) else p_idx
            raw_edges.append(RelationEdge(f"L{lvl}_P{p_idx}", src_lyr[p_idx], spec.rels[lvl], dst_lyr[dst_idx], group_index=p_idx, depth_level=lvl))
    shuffled_edges = tuple(raw_edges[o] for o in spec.base_perm)
    edge_lookup = {(e.head, e.relation): e for e in raw_edges}
    true_paths: list[tuple[RelationEdge, ...]] = []
    for p_idx in range(spec.k):
        cur = spec.layers[0][p_idx]
        tr: list[RelationEdge] = []
        for lvl in range(spec.depth):
            e_cur = edge_lookup[(cur, spec.rels[lvl])]
            tr.append(e_cur)
            cur = e_cur.tail
        true_paths.append(tuple(tr))
    return shuffled_edges, true_paths


def _make_join_variation(
    spec: _JoinSpec,
    cfg: WorldGenConfig,
    shuffled_edges: tuple[RelationEdge, ...],
    true_paths: list[tuple[RelationEdge, ...]],
    swap_q: tuple[int, int],
) -> World:
    swap_bit, q_slot = swap_q
    all_ents = tuple(e for lyr in spec.layers for e in lyr)
    if spec.direction == "forward":
        p_edges, o_edges = true_paths[q_slot], true_paths[1 - q_slot]
        start, ans, foil, cands = p_edges[0].head, p_edges[-1].tail, o_edges[-1].tail, spec.layers[-1]
        req_path, rel_chain = (start, *[e.tail for e in p_edges]), spec.rels
    else:
        want_tail, alt_tail = spec.layers[-1][q_slot], spec.layers[-1][1 - q_slot]
        p_edges = next(tp for tp in true_paths if tp[-1].tail == want_tail)
        o_edges = next(tp for tp in true_paths if tp[-1].tail == alt_tail)
        start, ans, foil, cands = want_tail, p_edges[0].head, o_edges[0].head, spec.layers[0]
        req_path, rel_chain = (start, *[e.head for e in reversed(p_edges)]), tuple(reversed(spec.rels))
    return World(
        world_id=f"join_p{spec.depth}_{spec.idx:03d}_s{swap_bit}_q{q_slot}",
        family=cfg.family,
        split=cfg.split,
        pool_split=cfg.pool_split,
        difficulty=spec.depth,
        entities=all_ents,
        relations=shuffled_edges,
        ordered_events=(),
        query=WorldQuery("path_join", start, rel_chain, spec.direction, target_edge_ids=tuple(e.edge_id for e in p_edges)),
        correct_answer=ans,
        foil_answer=foil,
        candidate_answers=cands,
        supporting_edges=tuple(e.edge_id for e in p_edges),
        required_path=req_path,
        metadata=(
            ("join_variant", spec.variant),
            ("swap_layer", str(spec.swap_layer)),
            ("swap_bit", str(swap_bit)),
            ("q_slot", str(q_slot)),
        ),
    )


def _parse_join_variant(name: str) -> JoinVariant:
    valid: dict[str, JoinVariant] = {
        "default": "mixed_relation",
        "mixed_relation": "mixed_relation",
        "same_relation": "same_relation",
        "mixed_direction": "mixed_direction",
    }
    if name not in valid:
        raise ValueError(f"Unknown join variant: {name!r}; expected one of {sorted(valid)}")
    return valid[name]


def _build_join_group(idx: int, cfg: WorldGenConfig, lex: SplitLexicon, gen: torch.Generator) -> WorldGroup:
    depth = cfg.difficulty
    k = max(2, min(4, cfg.num_paths))
    variant = _parse_join_variant(cfg.variant)
    layers, rels = _sample_join_layers(depth, k, variant, lex, gen)
    direction: QueryDirection = "inverse" if (variant == "mixed_direction" and idx % 2 == 1) else "forward"
    swap_layer = 1 if depth >= 3 else 0
    spec = _JoinSpec(idx, depth, k, variant, layers, rels, direction, swap_layer, tuple(_randperm_list(depth * k, gen)))

    variations: list[World] = []
    constituents: list[World] = []
    for swap_bit in (0, 1):
        shuffled_edges, true_paths = _build_join_swap_state(spec, swap_bit)
        for q_slot in (0, 1):
            w = _make_join_variation(spec, cfg, shuffled_edges, true_paths, (swap_bit, q_slot))
            variations.append(w)
            if swap_bit == 0 and q_slot == 0:
                constituents.extend(_make_constituent_worlds(w.world_id, cfg, shuffled_edges, true_paths[0], true_paths[1]))
    cf_kind = "intermediate_edge_swap" if depth >= 3 else "edge_swap"
    return WorldGroup(f"join_{variant}_p{depth}_{idx:03d}", cfg.family, cfg.split, depth, tuple(variations), tuple(constituents), cf_kind)


@dataclass(frozen=True, slots=True)
class _StatePools:
    idx: int
    n_updates: int
    k: int
    subtask: UpdateSubtask
    use_pronoun: bool
    people: tuple[str, ...]
    objs: tuple[str, ...]
    locs: tuple[str, ...]
    cols: tuple[str, ...]
    balanced_seed: int | None = None
    balanced_v2: bool = False
    order_overwrite: bool = False


def _parse_update_subtask(name: str) -> UpdateSubtask:
    valid: dict[str, UpdateSubtask] = {
        "default": "ownership_transfer",
        "explicit_reassignment": "explicit_reassignment",
        "composed_state": "composed_state",
        "ownership_transfer": "ownership_transfer",
        "pronoun_transfer": "ownership_transfer",
        "balanced_transfer": "ownership_transfer",
        "balanced_transfer_v2": "ownership_transfer",
        "order_overwrite": "ownership_transfer",
    }
    if name not in valid:
        raise ValueError(f"Unknown state-update variant: {name!r}; expected one of {sorted(valid)}")
    return valid[name]


def _build_reassignment_swap(sp: _StatePools, cfg: WorldGenConfig, swap_bit: int) -> list[World]:
    c_order = _swap_adjacent_pairs(sp.cols) if swap_bit == 1 else sp.cols
    init_owners = (sp.people[1], sp.people[0], *sp.people[2 : sp.k]) if swap_bit == 1 else sp.people[: sp.k]
    events: list[OrderedEvent] = []
    val_map: dict[str, str] = {}
    for j in range(sp.k):
        events.append(OrderedEvent(j, "assign", init_owners[j], sp.objs[j], c_order[j]))
        val_map[sp.objs[j]] = c_order[j]
    step = sp.k
    for u in range(sp.n_updates):
        item_idx = u % sp.k
        item = sp.objs[item_idx]
        new_c = c_order[(2 + (u // sp.k) * sp.k + item_idx) % len(c_order)]
        events.append(OrderedEvent(step, "assign", sp.people[u % len(sp.people)], item, new_c))
        val_map[item] = new_c
        step += 1
    events.append(OrderedEvent(step, "noop", sp.people[-1], sp.objs[-1], sp.locs[-1]))
    ev_tuple = tuple(events)
    return [
        World(
            world_id=f"state_{sp.subtask}_u{sp.n_updates}_{sp.idx:03d}_s{swap_bit}_q{q_slot}",
            family=cfg.family,
            split=cfg.split,
            pool_split=cfg.pool_split,
            difficulty=sp.n_updates,
            entities=sp.people + sp.objs + sp.cols,
            relations=(),
            ordered_events=ev_tuple,
            query=WorldQuery("state_value", sp.objs[q_slot], ("color",), "forward"),
            correct_answer=val_map[sp.objs[q_slot]],
            foil_answer=val_map[sp.objs[1 - q_slot]],
            candidate_answers=(val_map[sp.objs[q_slot]], val_map[sp.objs[1 - q_slot]]),
            supporting_edges=tuple(f"ev_{e.step}" for e in ev_tuple if e.item == sp.objs[q_slot] and e.event_kind != "noop"),
            required_path=(sp.objs[q_slot], val_map[sp.objs[q_slot]]),
            metadata=(("subtask", sp.subtask), ("swap_bit", str(swap_bit)), ("q_slot", str(q_slot))),
        )
        for q_slot in (0, 1)
    ]


def _balanced_targets(
    p4: tuple[str, ...], counts: tuple[int, int], swap_bit: int, g: torch.Generator
) -> tuple[str, str]:
    c0, c1 = counts
    init0, init1 = p4[0], p4[1]
    if c0 == 1 and c1 == 1:
        flip = int(torch.randint(0, 2, (1,), generator=g).item())
        return (init1, init0) if (swap_bit ^ flip) == 0 else (p4[2], p4[3])
    valid_pairs = [
        (f0, f1)
        for f0 in p4
        for f1 in p4
        if f0 != f1
        and not (c0 == 0 and f0 != init0)
        and not (c1 == 0 and f1 != init1)
        and not (c0 == 1 and (f0 == init0 or f1 == init0))
        and not (c1 == 1 and (f1 == init1 or f0 == init1))
    ]
    if c0 == 0 or c1 == 0:
        pool = [pr for pr in valid_pairs if (pr[0] == init0) != (pr[1] == init1)]
    else:
        ret_p = [pr for pr in valid_pairs if pr[0] == init0 or pr[1] == init1]
        non_p = [pr for pr in valid_pairs if pr[0] != init0 and pr[1] != init1]
        want_ret = int(torch.randint(0, 2, (1,), generator=g).item()) == 1
        pool = ret_p if want_ret else non_p
    fin0, fin1 = pool[int(torch.randint(0, len(pool), (1,), generator=g).item())]
    return (fin1, fin0) if swap_bit == 1 else (fin0, fin1)


def _simulate_balanced_transfer_events(
    sp: _StatePools, swap_bit: int, bal_seed: int
) -> tuple[tuple[OrderedEvent, ...], dict[str, str]]:
    """Shortcut-free state-update schedule with randomized order, unequal counts, and minimal swaps."""
    g = torch.Generator().manual_seed(bal_seed)
    p4 = sp.people[:4]
    init_ord = (0, 1) if ((sp.idx >> 2) & 1) == 0 else (1, 0)
    if sp.n_updates == 2:
        seqs = ((0, 1), (1, 0), (0, 0), (1, 1))
        seq = list(seqs[sp.idx % 4])
    else:
        raw = [0, 1, *(int(torch.randint(0, 2, (1,), generator=g).item()) for _ in range(sp.n_updates - 2))]
        perm_t = torch.randperm(len(raw), generator=g)
        seq = [(raw[int(perm_t[k].item())] ^ (sp.idx & 1)) for k in range(len(raw))]
    c0, c1 = seq.count(0), seq.count(1)
    fin0, fin1 = _balanced_targets(p4, (c0, c1), swap_bit, g)
    owner = {
        sp.objs[0]: fin0 if c0 == 0 else p4[0],
        sp.objs[1]: fin1 if c1 == 0 else p4[1],
    }
    events = [OrderedEvent(pos, "assign", owner[sp.objs[j]], sp.objs[j], owner[sp.objs[j]]) for pos, j in enumerate(init_ord)]
    by_item = {j: [i for i, x in enumerate(seq) if x == j] for j in (0, 1)}
    target = {0: fin0, 1: fin1}
    step = 2
    for idx_u, it_i in enumerate(seq):
        it = sp.objs[it_i]
        cur = owner[it]
        if idx_u == by_item[it_i][-1]:
            nxt = target[it_i]
        else:
            is_penult = len(by_item[it_i]) >= 2 and idx_u == by_item[it_i][-2]
            forb = {cur, fin0, fin1} if is_penult else {cur}
            cands = [p for p in p4 if p not in forb]
            nxt = cands[int(torch.randint(0, len(cands), (1,), generator=g).item())]
        events.append(OrderedEvent(step, "transfer", cur, it, nxt, use_pronoun=sp.use_pronoun))
        owner[it] = nxt
        step += 1
    noop_p = p4[int(torch.randint(0, 4, (1,), generator=g).item())]
    noop_o = sp.objs[int(torch.randint(0, 2, (1,), generator=g).item())]
    events.append(OrderedEvent(step, "noop", noop_p, noop_o, sp.locs[-1]))
    return tuple(events), owner


_PERM3: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def _sample_balanced_v2_targets(
    sp: _StatePools, seq: list[int], swap_bit: int, g: torch.Generator
) -> dict[int, str]:
    p5 = sp.people[:5]
    c0, c1 = seq.count(0), seq.count(1)
    valid_01 = [
        (f0, f1)
        for f0 in p5
        for f1 in p5
        if f0 != f1
        and not (c0 == 1 and (f0 == p5[0] or f1 == p5[0]))
        and not (c1 == 1 and (f1 == p5[1] or f0 == p5[1]))
    ]
    ret_p = [pr for pr in valid_01 if pr[0] == p5[0] or pr[1] == p5[1]]
    non_p = [pr for pr in valid_01 if pr[0] != p5[0] and pr[1] != p5[1]]
    pool = ret_p if (ret_p and (sp.idx & 2) == 0) else non_p
    f0, f1 = pool[int(torch.randint(0, len(pool), (1,), generator=g).item())]
    f2_cands = [p for p in p5 if p not in (f0, f1, p5[2])]
    f2 = f2_cands[int(torch.randint(0, len(f2_cands), (1,), generator=g).item())]
    return {0: f1, 1: f0, 2: f2} if swap_bit == 1 else {0: f0, 1: f1, 2: f2}


def _simulate_balanced_v2_events(
    sp: _StatePools, swap_bit: int, bal_seed: int
) -> tuple[tuple[OrderedEvent, ...], dict[str, str]]:
    """3-object, 5-person transfer schedule preserving the final transfer across counterfactuals."""
    g = torch.Generator().manual_seed(bal_seed)
    p5 = sp.people[:5]
    rem = max(2, sp.n_updates - 1)
    raw = [0, 1, *(int(torch.randint(0, 3, (1,), generator=g).item()) for _ in range(rem - 2))]
    perm_t = torch.randperm(rem, generator=g)
    flip = (sp.idx // 6) & 1
    seq = [
        ((raw[int(perm_t[k].item())] ^ flip) if raw[int(perm_t[k].item())] < 2 else 2)
        for k in range(rem)
    ] + [2]
    target = _sample_balanced_v2_targets(sp, seq, swap_bit, g)
    owner = {sp.objs[0]: p5[0], sp.objs[1]: p5[1], sp.objs[2]: p5[2]}
    events = [
        OrderedEvent(pos, "assign", owner[sp.objs[j]], sp.objs[j], owner[sp.objs[j]])
        for pos, j in enumerate(_PERM3[sp.idx % 6])
    ]
    by_item = {j: [i for i, x in enumerate(seq) if x == j] for j in (0, 1, 2)}
    for idx_u, it_i in enumerate(seq):
        it = sp.objs[it_i]
        cur = owner[it]
        if idx_u == by_item[it_i][-1]:
            nxt = target[it_i]
        else:
            forb = (
                {cur, *target.values()}
                if len(by_item[it_i]) >= 2 and idx_u == by_item[it_i][-2]
                else {cur}
            )
            cands = [p for p in p5 if p not in forb]
            nxt = cands[int(torch.randint(0, len(cands), (1,), generator=g).item())]
        events.append(OrderedEvent(idx_u + 3, "transfer", cur, it, nxt, use_pronoun=sp.use_pronoun))
        owner[it] = nxt
    events.append(
        OrderedEvent(
            len(seq) + 3,
            "noop",
            p5[int(torch.randint(0, 5, (1,), generator=g).item())],
            sp.objs[int(torch.randint(0, 3, (1,), generator=g).item())],
            sp.locs[-1],
        )
    )
    return tuple(events), owner


def _simulate_order_overwrite_events(
    sp: _StatePools, swap_bit: int, bal_seed: int
) -> tuple[tuple[OrderedEvent, ...], dict[str, str]]:
    """Source-free chronological overwrite with identical unordered sentence multisets across twins."""
    g = torch.Generator().manual_seed(bal_seed)
    p_a, p_b = sp.people[0], sp.people[1]
    p_d = sp.people[2:5]
    n_extra = max(0, sp.n_updates - 4)
    slots_raw = [0, 0, 1, 1, *([2] * n_extra)]
    perm = torch.randperm(len(slots_raw), generator=g)
    slots = [slots_raw[int(perm[k].item())] for k in range(len(slots_raw))]
    flip = (sp.idx & 1) ^ swap_bit
    queues: dict[int, list[str]] = {
        0: [p_b, p_a] if flip == 1 else [p_a, p_b],
        1: [p_a, p_b] if flip == 1 else [p_b, p_a],
    }
    events: list[OrderedEvent] = []
    owner: dict[str, str] = {}
    d_cnt = 0
    for step, obj_i in enumerate(slots):
        if obj_i < 2:
            nxt = queues[obj_i].pop(0)
        else:
            nxt = p_d[1 + (d_cnt % 2)]
            d_cnt += 1
        it = sp.objs[obj_i]
        events.append(OrderedEvent(step, "assign", "given", it, nxt))
        owner[it] = nxt
    fin_step = len(slots)
    events.append(OrderedEvent(fin_step, "assign", "given", sp.objs[2], p_d[0]))
    owner[sp.objs[2]] = p_d[0]
    events.append(OrderedEvent(fin_step + 1, "noop", p_d[1], sp.objs[2], sp.locs[-1]))
    return tuple(events), owner


def _simulate_transfer_events(sp: _StatePools, swap_bit: int) -> tuple[tuple[OrderedEvent, ...], dict[str, str]]:
    if sp.balanced_seed is not None:
        if sp.order_overwrite:
            return _simulate_order_overwrite_events(sp, swap_bit, sp.balanced_seed)
        return (
            _simulate_balanced_v2_events(sp, swap_bit, sp.balanced_seed)
            if sp.balanced_v2
            else _simulate_balanced_transfer_events(sp, swap_bit, sp.balanced_seed)
        )
    p_order = _swap_adjacent_pairs(sp.people) if swap_bit == 1 else sp.people
    events: list[OrderedEvent] = []
    owner: dict[str, str] = {}
    for j in range(sp.k):
        events.append(OrderedEvent(j, "assign", p_order[j], sp.objs[j], p_order[j]))
        owner[sp.objs[j]] = p_order[j]
    step = sp.k
    for u in range(sp.n_updates):
        item = sp.objs[u % sp.k]
        cur_own = owner[item]
        nxt = (
            p_order[u % sp.k]
            if (u >= 2 and u % 3 == 2 and p_order[u % sp.k] != cur_own)
            else p_order[(p_order.index(cur_own) + 1) % len(p_order)]
        )
        if nxt == owner[sp.objs[1 - (u % sp.k)]]:
            nxt = p_order[(p_order.index(nxt) + 1) % len(p_order)]
        events.append(OrderedEvent(step, "transfer", cur_own, item, nxt, use_pronoun=sp.use_pronoun))
        owner[item] = nxt
        step += 1
    events.append(OrderedEvent(step, "noop", sp.people[-1], sp.objs[1], sp.locs[-1]))
    return tuple(events), owner


def _build_transfer_swap(sp: _StatePools, cfg: WorldGenConfig, swap_bit: int) -> tuple[list[World], list[World]]:
    ev_tuple, owner = _simulate_transfer_events(sp, swap_bit)
    static_edges = tuple(RelationEdge(f"loc_{i}", p_n, "location", sp.locs[i]) for i, p_n in enumerate(sp.people))
    loc_of = {e.head: e.tail for e in static_edges}
    variations: list[World] = []
    constituents: list[World] = []
    for q_slot in (0, 1):
        q_item = sp.objs[q_slot]
        own_q, own_alt = owner[q_item], owner[sp.objs[1 - q_slot]]
        if sp.subtask == "composed_state":
            ans, foil, cands = loc_of[own_q], loc_of[own_alt], sp.locs[: len(sp.people)]
            q_obj = WorldQuery("state_composed", q_item, ("possession", "location"), "forward")
            req_path = (q_item, own_q, ans)
            if swap_bit == 0 and q_slot == 0:
                constituents.extend(
                    _make_constituent_worlds(
                        f"state_{sp.subtask}_u{sp.n_updates}_{sp.idx:03d}",
                        cfg,
                        static_edges,
                        (next(e for e in static_edges if e.head == own_q),),
                        (next(e for e in static_edges if e.head == own_alt),),
                    )
                )
        else:
            ans, foil, cands = own_q, own_alt, sp.people
            q_obj = WorldQuery("state_owner", q_item, ("possession",), "forward")
            req_path = (q_item, ans)
        variations.append(
            World(
                world_id=f"state_{sp.subtask}_u{sp.n_updates}_{sp.idx:03d}_s{swap_bit}_q{q_slot}",
                family=cfg.family,
                split=cfg.split,
                pool_split=cfg.pool_split,
                difficulty=sp.n_updates,
                entities=sp.people + sp.objs + sp.locs,
                relations=static_edges if sp.subtask == "composed_state" else (),
                ordered_events=ev_tuple,
                query=q_obj,
                correct_answer=ans,
                foil_answer=foil,
                candidate_answers=cands,
                supporting_edges=tuple(f"ev_{e.step}" for e in ev_tuple if e.item == q_item and e.event_kind != "noop"),
                required_path=req_path,
                metadata=(("subtask", sp.subtask), ("use_pronoun", str(sp.use_pronoun)), ("swap_bit", str(swap_bit))),
            )
        )
    return variations, constituents


def _build_state_update_group(idx: int, cfg: WorldGenConfig, lex: SplitLexicon, gen: torch.Generator) -> WorldGroup:
    n_updates = cfg.difficulty
    is_v2 = cfg.variant == "balanced_transfer_v2"
    is_ov3 = cfg.variant == "order_overwrite"
    needs_3 = is_v2 or is_ov3
    k = max(3, min(4, cfg.num_paths)) if needs_3 else max(2, min(4, cfg.num_paths))
    subtask = _parse_update_subtask(cfg.variant)
    sp = _StatePools(
        idx=idx,
        n_updates=n_updates,
        k=k,
        subtask=subtask,
        use_pronoun=cfg.variant == "pronoun_transfer",
        people=pick_distinct(lex.people, max(5 if needs_3 else 4, k + 2), gen),
        objs=pick_distinct(lex.objects, k, gen),
        locs=pick_distinct(lex.locations, max(4, k + 2), gen),
        cols=pick_distinct(lex.colors, max(4, k + 2), gen),
        balanced_seed=(
            int(torch.randint(1, 2**30, (1,), generator=gen).item())
            if cfg.variant in {"balanced_transfer", "balanced_transfer_v2", "order_overwrite"}
            else None
        ),
        balanced_v2=is_v2,
        order_overwrite=is_ov3,
    )
    variations: list[World] = []
    constituents: list[World] = []
    for swap_bit in (0, 1):
        if subtask == "explicit_reassignment":
            variations.extend(_build_reassignment_swap(sp, cfg, swap_bit))
        else:
            vs, cs = _build_transfer_swap(sp, cfg, swap_bit)
            variations.extend(vs)
            constituents.extend(cs)
    return WorldGroup(f"state_{subtask}_u{n_updates}_{idx:03d}", cfg.family, cfg.split, n_updates, tuple(variations), tuple(constituents), "early_event_swap")


@dataclass(frozen=True, slots=True)
class _SyntaxSpec:
    idx: int
    depth: int
    ctrl: SyntaxControl
    s0_ents: tuple[str, ...]
    s1_ents: tuple[str, ...]
    verbs: tuple[str, ...]
    locs: tuple[str, ...]
    prep: str
    q_depth: int
    direction: QueryDirection


def _parse_syntax_ctrl(name: str) -> SyntaxControl:
    valid: dict[str, SyntaxControl] = {
        "default": "center_embedded",
        "center_embedded": "center_embedded",
        "pp_control": "pp_control",
        "flat_control": "flat_control",
        "right_branching": "right_branching",
    }
    if name not in valid:
        raise ValueError(f"Unknown syntax variant: {name!r}; expected one of {sorted(valid)}")
    return valid[name]


def _stack_edges(stack_ents: tuple[str, ...], verbs: tuple[str, ...], g_idx: int) -> tuple[RelationEdge, ...]:
    depth = len(verbs) - 1
    out: list[RelationEdge] = [RelationEdge(f"g{g_idx}_d0", stack_ents[0], "action", stack_ents[-1], verb=verbs[0], group_index=g_idx, depth_level=0)]
    for lvl in range(1, depth + 1):
        out.append(RelationEdge(f"g{g_idx}_d{lvl}", stack_ents[lvl], "action", stack_ents[lvl - 1], verb=verbs[lvl], group_index=g_idx, depth_level=lvl))
    return tuple(out)


def _make_syntax_variation(spec: _SyntaxSpec, cfg: WorldGenConfig, swap_bit: int, q_stack: int) -> World:
    if swap_bit == 1:
        if spec.direction == "forward":
            idx_swap = (len(spec.s0_ents) - 1) if spec.q_depth == 0 else (spec.q_depth - 1)
        else:
            idx_swap = 0 if spec.q_depth == 0 else spec.q_depth
        e0, e1 = list(spec.s0_ents), list(spec.s1_ents)
        e0[idx_swap], e1[idx_swap] = e1[idx_swap], e0[idx_swap]
        a_ents, b_ents = tuple(e0), tuple(e1)
    else:
        a_ents, b_ents = spec.s0_ents, spec.s1_ents
    edges_a = _stack_edges(a_ents, spec.verbs, 0)
    edges_b = _stack_edges(b_ents, spec.verbs, 1)
    e_pos = (edges_a if q_stack == 0 else edges_b)[spec.q_depth]
    e_alt = (edges_b if q_stack == 0 else edges_a)[spec.q_depth]
    start, ans, foil = (e_pos.head, e_pos.tail, e_alt.tail) if spec.direction == "forward" else (e_pos.tail, e_pos.head, e_alt.head)
    return World(
        world_id=f"syn_{spec.ctrl}_d{spec.depth}_{spec.idx:03d}_s{swap_bit}_q{q_stack}",
        family=cfg.family,
        split=cfg.split,
        pool_split=cfg.pool_split,
        difficulty=spec.depth,
        entities=a_ents + b_ents,
        relations=edges_a + edges_b,
        ordered_events=(),
        query=WorldQuery("syntax_clause", start, ("action",), spec.direction, verb=e_pos.verb, target_edge_ids=(e_pos.edge_id,), queried_depth=spec.q_depth),
        correct_answer=ans,
        foil_answer=foil,
        candidate_answers=tuple(dict.fromkeys((ans, foil, *a_ents, *b_ents))),
        supporting_edges=(e_pos.edge_id,),
        required_path=(start, ans),
        metadata=(
            ("syntax_control", spec.ctrl),
            ("repeated_verbs", str(cfg.repeated_verbs)),
            ("queried_depth", str(spec.q_depth)),
            ("stack0", ",".join(a_ents)),
            ("stack1", ",".join(b_ents)),
            ("verbs", ",".join(spec.verbs)),
            ("locs", ",".join(spec.locs)),
            ("prep", spec.prep),
        ),
    )


def _build_syntax_group(idx: int, cfg: WorldGenConfig, lex: SplitLexicon, gen: torch.Generator) -> WorldGroup:
    depth = cfg.difficulty
    ctrl = _parse_syntax_ctrl(cfg.variant)
    n_per = depth + 2
    combined = tuple(dict.fromkeys((*lex.animals, *lex.people)))
    ents = pick_distinct(combined, 2 * n_per, gen)
    verbs = (pick_distinct(lex.verbs, 1, gen)[0],) * (depth + 1) if cfg.repeated_verbs else pick_distinct(lex.verbs, depth + 1, gen)
    spec = _SyntaxSpec(
        idx=idx,
        depth=depth,
        ctrl=ctrl,
        s0_ents=ents[:n_per],
        s1_ents=ents[n_per:],
        verbs=verbs,
        locs=pick_distinct(lex.locations, 2, gen),
        prep=pick_distinct(lex.preps, 1, gen)[0],
        q_depth=(idx % (depth + 1)) if depth > 0 else 0,
        direction="forward" if ((idx // max(1, depth + 1)) % 2 == 0) else "inverse",
    )
    variations = tuple(_make_syntax_variation(spec, cfg, s, q) for s in (0, 1) for q in (0, 1))
    return WorldGroup(f"syn_{ctrl}_d{depth}_{idx:03d}", cfg.family, cfg.split, depth, variations, (), "cross_stack_swap")


# Inclusive difficulty range each family generates (None: unbounded); atomic worlds ignore difficulty.
_DIFFICULTY_RANGE: dict[str, tuple[int, int | None]] = {
    "atomic": (1, 1),
    "long_retrieval": (1, 1),
    "compositional_joins": (1, 4),
    "distributed_composition": (1, 4),
    "state_updates": (0, None),
    "recursive_syntax": (0, 4),
}


def _validate_world_gen_config(cfg: WorldGenConfig) -> None:
    """Reject settings the family would silently ignore or clamp, so suite names match generation."""
    lo, hi = _DIFFICULTY_RANGE[cfg.family]
    if cfg.difficulty < lo or (hi is not None and cfg.difficulty > hi):
        bound = f"{lo}..{hi}" if hi is not None else f">= {lo}"
        raise ValueError(f"{cfg.family} generates difficulty {bound}, got {cfg.difficulty}")
    if cfg.repeated_verbs and cfg.family != "recursive_syntax":
        raise ValueError(f"repeated_verbs only applies to recursive_syntax, not {cfg.family}")


def generate_world_groups(cfg: WorldGenConfig) -> tuple[WorldGroup, ...]:
    """Deterministically generate `cfg.num_groups` counterbalanced semantic `WorldGroup`s.

    Raises `ValueError` for a difficulty outside the family's range or `repeated_verbs` outside
    `recursive_syntax`.
    """
    _validate_world_gen_config(cfg)
    lex = get_lexicon(cfg.split, cfg.pool_split)
    gen = torch.Generator().manual_seed(cfg.seed)
    groups: list[WorldGroup] = []
    for idx in range(cfg.num_groups):
        if cfg.family in {"atomic", "long_retrieval"}:
            groups.append(_build_atomic_group(idx, cfg, lex, gen))
        elif cfg.family in {"compositional_joins", "distributed_composition"}:
            groups.append(_build_join_group(idx, cfg, lex, gen))
        elif cfg.family == "state_updates":
            groups.append(_build_state_update_group(idx, cfg, lex, gen))
        else:
            groups.append(_build_syntax_group(idx, cfg, lex, gen))
    return tuple(groups)
