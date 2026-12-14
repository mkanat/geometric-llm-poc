"""Phase 3 Step 3B length-controlled depth reasoning suites, symbolic oracle, and shortcut probes.

Implements the pre-registered Step 3B controls in `src/aro/PHASE3.md`:
  - Three pairwise non-isomorphic 9-edge graph topologies strictly held out across splits:
      * `train` (`topo_train_distinct_q`): 12 nodes, 3 chain sinks + 3 distinct Q-leaves.
      * `dev` (`topo_dev_hub_q`): 10 nodes, 3 chain sinks + 1 shared Q-hub `u0`.
      * `test` (`topo_test_mid_hub_q`): 9 nodes, 3 chain sinks + 3 Q-edges into internal node `m3b`.
  - Unified split-disjoint noun pools (no start/mid/sink vocabulary partition) and exact directed
    grammatical-role balance: for ALL depths 1-3, the queried clause's destination word AND all
    three candidate sinks `L1, L2, L3` have identical `(total_occ=2, clause_initial_occ=1,
    clause_final_occ=1)` and identical Q-edge degree, keeping depth and candidate role probes
    strictly at exact chance (33.33% <= 38 1/3% and 50.0% candidate chance).
  - `P1_eq / P2_eq / P3_eq`: exact 48:49:50 BPE lengths in 1:2:1 proportions, equalized jointly
    with query length (3 BPE tokens) and clause count (9 genuine exchangeable clauses), zero fillers.
  - `SC_multi`: byte-identical 9-clause contexts queried at depths 1-3 with equal-length queries,
    counterbalanced entity-to-depth assignments, varied query order, and strictly single-clause
    rendered counterfactuals (`diff_clauses == 1`) preserving `(2, 1, 1)` on depths 2-3.
  - `P{d}_var`: crossed variable-unrelated-fact panel varying depth `d in {1,2,3}` and unrelated
    off-path clauses `u in {0,2,4}` independently.
  - `atomic_syntax`: direct 1-hop counterfactual atomic suite per syntax family.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch

from aro.data.deep_reasoning_templates import (
    DEV_ANIMALS,
    DEV_CONTAINERS,
    DEV_OBJECTS,
    STEP23_SEEN_ANIMALS,
    STEP23_SEEN_OBJECTS,
    TEST_ANIMALS,
    TEST_CONTAINERS,
    TEST_OBJECTS,
    single_space_token_id,
    verify_candidate_tokenization,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tokenizers import Tokenizer

type DepthSplit = Literal["train", "dev", "test"]
type DepthTopologyName = Literal["topo_train_distinct_q", "topo_dev_hub_q", "topo_test_mid_hub_q"]
type DepthTemplateName = Literal["train_fixed", "train_div1", "train_div2", "unseen_syn0", "unseen_syn1"]

SURFACE_DEPTH_GATE_MAX: float = 1.0 / 3.0 + 0.05  # Exact 38 1/3% balanced 3-class threshold
EQUALIZED_BPE_LENGTHS: tuple[int, int, int] = (48, 49, 50)
_LENGTH_PATTERN: tuple[int, int, int, int] = (0, 1, 1, 2)  # Exact 1:2:1 for 48:49:50

SPLIT_TOPOLOGY: dict[DepthSplit, DepthTopologyName] = {
    "train": "topo_train_distinct_q",
    "dev": "topo_dev_hub_q",
    "test": "topo_test_mid_hub_q",
}


@dataclass(frozen=True, slots=True)
class DepthTemplateFamily:
    """Natural-language chain (R) and non-chain (Q) relation family with invariant 5/6/3 BPE lengths."""

    name: DepthTemplateName
    is_unseen_syntax: bool
    base_clause_fmt: str
    mod_clause_fmt: str
    nonchain_base_fmt: str
    nonchain_mod_fmt: str
    query_fmt: str


DEPTH_TEMPLATES: dict[DepthTemplateName, DepthTemplateFamily] = {
    "train_fixed": DepthTemplateFamily(
        name="train_fixed",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} met {y}.",
        mod_clause_fmt="The {x} soon met {y}.",
        nonchain_base_fmt="The {x} saw {y}.",
        nonchain_mod_fmt="The {x} soon saw {y}.",
        query_fmt="Then {x} met",
    ),
    "train_div1": DepthTemplateFamily(
        name="train_div1",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} kept {y}.",
        mod_clause_fmt="The {x} still kept {y}.",
        nonchain_base_fmt="The {x} watched {y}.",
        nonchain_mod_fmt="The {x} still watched {y}.",
        query_fmt="Then {x} kept",
    ),
    "train_div2": DepthTemplateFamily(
        name="train_div2",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} held {y}.",
        mod_clause_fmt="The {x} now held {y}.",
        nonchain_base_fmt="The {x} noticed {y}.",
        nonchain_mod_fmt="The {x} now noticed {y}.",
        query_fmt="Then {x} held",
    ),
    "unseen_syn0": DepthTemplateFamily(
        name="unseen_syn0",
        is_unseen_syntax=True,
        base_clause_fmt="The {x} led {y}.",
        mod_clause_fmt="The {x} soon led {y}.",
        nonchain_base_fmt="The {x} liked {y}.",
        nonchain_mod_fmt="The {x} soon liked {y}.",
        query_fmt="Now {x} led",
    ),
    "unseen_syn1": DepthTemplateFamily(
        name="unseen_syn1",
        is_unseen_syntax=True,
        base_clause_fmt="The {x} followed {y}.",
        mod_clause_fmt="The {x} just followed {y}.",
        nonchain_base_fmt="The {x} heard {y}.",
        nonchain_mod_fmt="The {x} just heard {y}.",
        query_fmt="Now {x} followed",
    ),
}

TRAIN_DIVERSE_TEMPLATES: tuple[DepthTemplateName, ...] = ("train_fixed", "train_div1", "train_div2")
UNSEEN_SYNTAX_TEMPLATES: tuple[DepthTemplateName, ...] = ("unseen_syn0", "unseen_syn1")


@dataclass(frozen=True, slots=True)
class DepthEdge:
    """Directed world edge `head -> tail` (`is_chain=True` for target relation R, False for Q)."""

    head: str
    tail: str
    path_id: int
    is_chain: bool = True


@dataclass(frozen=True, slots=True)
class DepthExample:
    """One verified, BPE-exact Step 3B reasoning prompt."""

    example_id: str
    group_id: str
    panel: str
    split: DepthSplit
    topology: DepthTopologyName
    template_family: DepthTemplateName
    depth: int
    unrelated_clauses: int
    variant_index: int
    prompt: str
    context_text: str
    query_text: str
    clauses: tuple[str, ...]
    queried_entity: str
    correct_answer: str
    foil_answer: str
    candidates: tuple[str, ...]
    correct_token_id: int
    foil_token_id: int
    candidate_token_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    context_tokens: int
    query_tokens: int
    total_tokens: int
    num_clauses: int
    edges: tuple[DepthEdge, ...]
    required_path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DepthWorldGroup:
    """Four-variant counterbalanced counterfactual group for one Step 3B world."""

    group_id: str
    panel: str
    split: DepthSplit
    topology: DepthTopologyName
    template_family: DepthTemplateName
    depth: int
    examples: tuple[DepthExample, ...]


@dataclass(frozen=True, slots=True)
class SCMultiGroup:
    """Byte-identical multi-depth context group bundling depths 1-3 and 1-clause counterfactuals."""

    group_id: str
    split: DepthSplit
    topology: DepthTopologyName
    template_family: DepthTemplateName
    context_text: str
    query_order: tuple[int, int, int]
    orig_examples: tuple[DepthExample, ...]
    cf_examples: tuple[DepthExample, ...]


@dataclass(frozen=True, slots=True)
class DepthInventoryAudit:
    """Certified pairwise token-ID disjointness audit for unified Step 3B noun pools."""

    train_nouns: int
    dev_nouns: int
    test_nouns: int
    split_overlap_count: int
    split_topologies: dict[DepthSplit, DepthTopologyName]


@dataclass(frozen=True, slots=True)
class DepthSurfaceAudit:
    """Length-histogram and adversarial role/degree balanced depth-probe audit for Step 3B panels."""

    train_length_hist_by_depth: dict[int, dict[int, int]]
    dev_length_hist_by_depth: dict[int, dict[int, int]]
    length_histograms_equal: bool
    query_lengths_equal: bool
    clause_counts_equal: bool
    exact_121_proportions: bool
    length_only_depth_acc: float
    query_only_depth_acc: float
    surface_feature_depth_acc: float
    dest_role_adversarial_depth_acc: float
    query_only_answer_acc: float
    recency_answer_acc: float
    passed_surface_gate: bool


@dataclass(frozen=True, slots=True)
class DepthSuiteConfig:
    """Configuration for generating an equalized or variable-unrelated Step 3B suite."""

    split: DepthSplit
    depth: int
    num_groups: int
    template_name: DepthTemplateName = "train_fixed"
    unrelated_clauses: int = 0
    seed: int = 42


@dataclass(frozen=True, slots=True)
class _VariantBuildSpec:
    example_id: str
    group_id: str
    panel: str
    split: DepthSplit
    topology: DepthTopologyName
    template_name: DepthTemplateName
    depth: int
    unrelated_clauses: int
    variant_index: int
    edges: tuple[DepthEdge, ...]
    order: tuple[int, ...]
    mod_indices: frozenset[int]
    queried_entity: str
    foil_answer: str
    candidates: tuple[str, ...]


def _unified_nouns_for_split(split: DepthSplit) -> tuple[str, ...]:
    if split == "train":
        return (*STEP23_SEEN_ANIMALS, *STEP23_SEEN_OBJECTS)
    if split == "dev":
        return (*DEV_ANIMALS, *DEV_OBJECTS, *DEV_CONTAINERS)
    return (*TEST_ANIMALS, *TEST_OBJECTS, *TEST_CONTAINERS)


def certify_depth_inventory(tokenizer: Tokenizer) -> DepthInventoryAudit:
    """Verify every Step 3B noun is a single BPE token with zero cross-split overlap."""
    split_ids: dict[DepthSplit, set[int]] = {}
    for split in ("train", "dev", "test"):
        words = _unified_nouns_for_split(split)
        ids = {single_space_token_id(tokenizer, w) for w in words}
        if len(ids) != len(words):
            raise ValueError(f"Duplicate token ID inside split={split}")
        split_ids[split] = ids
    split_ov = (
        len(split_ids["train"] & split_ids["dev"])
        + len(split_ids["train"] & split_ids["test"])
        + len(split_ids["dev"] & split_ids["test"])
    )
    if split_ov > 0:
        raise ValueError(f"Step 3B lexical overlap detected: split_ov={split_ov}")
    return DepthInventoryAudit(
        train_nouns=len(split_ids["train"]),
        dev_nouns=len(split_ids["dev"]),
        test_nouns=len(split_ids["test"]),
        split_overlap_count=split_ov,
        split_topologies=dict(SPLIT_TOPOLOGY),
    )


def _seeded_gen(*parts: object) -> torch.Generator:
    digest = hashlib.sha256("|".join(str(p) for p in ("aro-p3-depth-v3", *parts)).encode()).digest()
    gen = torch.Generator()
    _ = gen.manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return gen


def _sample_items[T](items: Sequence[T], count: int, gen: torch.Generator) -> list[T]:
    perm = torch.randperm(len(items), generator=gen)
    return [items[int(perm[k].item())] for k in range(count)]


def _perm_indices(count: int, gen: torch.Generator) -> tuple[int, ...]:
    perm = torch.randperm(count, generator=gen)
    return tuple(int(perm[k].item()) for k in range(count))


def _find_unique_path_or_none(
    edges: tuple[DepthEdge, ...],
    start: str,
    terminals: frozenset[str],
) -> tuple[str, tuple[str, ...]] | None:
    adj: dict[str, list[str]] = {}
    for edge in edges:
        if edge.is_chain:
            adj.setdefault(edge.head, []).append(edge.tail)
    queue: deque[tuple[str, tuple[str, ...]]] = deque([(start, (start,))])
    found_paths: list[tuple[str, ...]] = []
    while queue:
        node, path = queue.popleft()
        if node in terminals:
            found_paths.append(path)
            continue
        for nxt in adj.get(node, ()):
            if nxt not in path:
                queue.append((nxt, (*path, nxt)))
    if len(found_paths) != 1:
        return None
    return found_paths[0][-1], found_paths[0]


def solve_unique_shortest_path(
    edges: tuple[DepthEdge, ...],
    start: str,
    terminals: frozenset[str],
) -> tuple[str, tuple[str, ...]]:
    """Symbolically find the unique valid chain-relation path from `start` to `terminals`."""
    res = _find_unique_path_or_none(edges, start, terminals)
    if res is None:
        raise ValueError(f"Expected exactly one valid path from {start!r} to terminals")
    return res


def verify_single_edge_counterfactual(
    edges: tuple[DepthEdge, ...],
    start: str,
    terminals: frozenset[str],
    original_answer: str,
) -> bool:
    """Return True iff redirecting a single chain edge on the path yields a unique same-depth flip."""
    _, orig_path = solve_unique_shortest_path(edges, start, terminals)
    orig_depth = len(orig_path) - 1
    path_edges = set(itertools.pairwise(orig_path))
    alt_targets = sorted(terminals - {original_answer})
    for idx, edge in enumerate(edges):
        if not edge.is_chain or (edge.head, edge.tail) not in path_edges:
            continue
        for alt in alt_targets:
            mutated = list(edges)
            mutated[idx] = DepthEdge(head=edge.head, tail=alt, path_id=edge.path_id, is_chain=True)
            res = _find_unique_path_or_none(tuple(mutated), start, terminals)
            if res is not None and res[0] != original_answer and len(res[1]) - 1 == orig_depth:
                return True
    return False


def _format_edge_clause(edge: DepthEdge, tmpl: DepthTemplateFamily, *, modified: bool) -> str:
    if edge.is_chain:
        fmt = tmpl.mod_clause_fmt if modified else tmpl.base_clause_fmt
    else:
        fmt = tmpl.nonchain_mod_fmt if modified else tmpl.nonchain_base_fmt
    return fmt.format(x=edge.head, y=edge.tail)


def _render_depth_example(spec: _VariantBuildSpec, tokenizer: Tokenizer) -> DepthExample:
    tmpl = DEPTH_TEMPLATES[spec.template_name]
    terminals = frozenset(spec.candidates)
    correct_ans, req_path = solve_unique_shortest_path(spec.edges, spec.queried_entity, terminals)
    if len(req_path) - 1 != spec.depth:
        raise ValueError(f"Expected depth {spec.depth}, got {len(req_path) - 1} for {spec.example_id}")
    if correct_ans == spec.foil_answer or spec.foil_answer not in terminals:
        raise ValueError(f"Invalid foil {spec.foil_answer!r} for correct {correct_ans!r}")
    if not verify_single_edge_counterfactual(spec.edges, spec.queried_entity, terminals, correct_ans):
        raise ValueError(f"Missing single-edge counterfactual for {spec.example_id}")

    clauses = tuple(
        _format_edge_clause(spec.edges[e_idx], tmpl, modified=(pos in spec.mod_indices))
        for pos, e_idx in enumerate(spec.order)
    )
    context_text = " ".join(clauses)
    query_text = tmpl.query_fmt.format(x=spec.queried_entity)
    prompt = f"{context_text} {query_text}"
    cand_ids = verify_candidate_tokenization(tokenizer, prompt, spec.candidates)
    ctx_ids = tokenizer.encode(context_text).ids
    full_ids = tokenizer.encode(prompt).ids
    q_ids = tokenizer.encode(" " + query_text).ids
    if len(full_ids) != len(ctx_ids) + len(q_ids):
        raise ValueError(f"Context/query BPE boundary merged on {spec.example_id}")
    ans_map = dict(zip(spec.candidates, cand_ids, strict=True))
    return DepthExample(
        example_id=spec.example_id,
        group_id=spec.group_id,
        panel=spec.panel,
        split=spec.split,
        topology=spec.topology,
        template_family=spec.template_name,
        depth=spec.depth,
        unrelated_clauses=spec.unrelated_clauses,
        variant_index=spec.variant_index,
        prompt=prompt,
        context_text=context_text,
        query_text=query_text,
        clauses=clauses,
        queried_entity=spec.queried_entity,
        correct_answer=correct_ans,
        foil_answer=spec.foil_answer,
        candidates=spec.candidates,
        correct_token_id=ans_map[correct_ans],
        foil_token_id=ans_map[spec.foil_answer],
        candidate_token_ids=cand_ids,
        token_ids=tuple(int(t) for t in full_ids),
        context_tokens=len(ctx_ids),
        query_tokens=len(q_ids),
        total_tokens=len(full_ids),
        num_clauses=len(clauses),
        edges=spec.edges,
        required_path=req_path,
    )


def _topology_node_count(topo: DepthTopologyName) -> int:
    if topo == "topo_train_distinct_q":
        return 12
    if topo == "topo_dev_hub_q":
        return 10
    return 9


def _build_topology_edges(
    topo: DepthTopologyName,
    nodes: Sequence[str],
) -> tuple[tuple[DepthEdge, ...], tuple[str, str, str], tuple[str, str, str]]:
    """Build 9-edge world where `dest(s_d)` AND all sinks `L1,L2,L3` share exact `(2, 1, 1)` counts."""
    s1, s2, s3, m2, m3a, m3b, l1, l2, l3 = nodes[:9]
    if topo == "topo_train_distinct_q":
        q_targets = (nodes[9], nodes[10], nodes[11])
    elif topo == "topo_dev_hub_q":
        q_targets = (nodes[9], nodes[9], nodes[9])
    else:
        q_targets = (m3b, m3b, m3b)
    edges = (
        DepthEdge(s1, l1, 1, is_chain=True),
        DepthEdge(s2, m2, 2, is_chain=True),
        DepthEdge(m2, l2, 2, is_chain=True),
        DepthEdge(s3, m3a, 3, is_chain=True),
        DepthEdge(m3a, m3b, 3, is_chain=True),
        DepthEdge(m3b, l3, 3, is_chain=True),
        DepthEdge(l1, q_targets[0], 0, is_chain=False),
        DepthEdge(l2, q_targets[1], 0, is_chain=False),
        DepthEdge(l3, q_targets[2], 0, is_chain=False),
    )
    return edges, (s1, s2, s3), (l1, l2, l3)


def _degree_preserving_swap(
    edges: tuple[DepthEdge, ...],
    depth: int,
) -> tuple[DepthEdge, ...]:
    """Counterfactual edit preserving `(2, 1, 1)` on `dest(s_d)` AND all sinks across all depths."""
    e0, e1, e2, e3, e4, e5, e6, e7, e8 = edges
    if depth == 1:
        # Swap s1->L1 and m2->L2; every sink L1,L2,L3 already carries an outgoing Q-edge.
        return (
            DepthEdge(e0.head, e2.tail, 1, is_chain=True),
            e1,
            DepthEdge(e2.head, e0.tail, 2, is_chain=True),
            e3,
            e4,
            e5,
            e6,
            e7,
            e8,
        )
    # Swap m2->L2 and m3b->L3; flips both d=2 (L2->L3) and d=3 (L3->L2) while preserving every degree.
    return (
        e0,
        e1,
        DepthEdge(e2.head, e5.tail, 2, is_chain=True),
        e3,
        e4,
        DepthEdge(e5.head, e2.tail, 3, is_chain=True),
        e6,
        e7,
        e8,
    )


def _single_clause_cf_edges(edges: tuple[DepthEdge, ...], depth: int) -> tuple[DepthEdge, ...]:
    """Strict 1-clause counterfactual edit for `SC_multi` preserving `(2, 1, 1)` on depths 2-3."""
    e0, e1, e2, e3, e4, e5, e6, e7, e8 = edges
    if depth == 1:
        return (DepthEdge(e0.head, e5.tail, 1, is_chain=True), e1, e2, e3, e4, e5, e6, e7, e8)
    if depth == 2:
        return (e0, e1, DepthEdge(e2.head, e5.tail, 2, is_chain=True), e3, e4, e5, e6, e7, e8)
    return (e0, e1, e2, e3, e4, DepthEdge(e5.head, e2.tail, 3, is_chain=True), e6, e7, e8)


def _foils_for_depth(sinks: tuple[str, str, str], depth: int, *, sc_multi: bool = False) -> tuple[str, str]:
    l1, l2, l3 = sinks
    if depth == 1:
        return (l3, l1) if sc_multi else (l2, l1)
    if depth == 2:
        return l3, l2
    return l2, l3


def _make_eq_specs(
    cfg: DepthSuiteConfig,
    gid: str,
    group_idx: int,
    gen: torch.Generator,
) -> tuple[tuple[_VariantBuildSpec, ...], DepthTopologyName, int]:
    topo = SPLIT_TOPOLOGY[cfg.split]
    nodes_a = _sample_items(_unified_nouns_for_split(cfg.split), _topology_node_count(topo), gen)
    nodes_b = list(nodes_a)
    nodes_b[0], nodes_b[1], nodes_b[2] = nodes_a[1], nodes_a[2], nodes_a[0]
    if cfg.depth == 1:
        nodes_b[6], nodes_b[7] = nodes_a[7], nodes_a[6]
    else:
        nodes_b[7], nodes_b[8] = nodes_a[8], nodes_a[7]
    edges_a, starts_a, sinks_a = _build_topology_edges(topo, nodes_a)
    edges_b, starts_b, sinks_b = _build_topology_edges(topo, nodes_b)
    n_mods = _LENGTH_PATTERN[group_idx % 4]
    ord_a, ord_b = _perm_indices(9, gen), _perm_indices(9, gen)
    mod_a = frozenset(_sample_items(list(range(9)), n_mods, gen))
    mod_b = frozenset(_sample_items(list(range(9)), n_mods, gen))
    cands = tuple(sorted(sinks_a))
    return (
        (
            _VariantBuildSpec(f"{gid}_v0", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 0, edges_a, ord_a, mod_a, starts_a[cfg.depth - 1], _foils_for_depth(sinks_a, cfg.depth)[0], cands),
            _VariantBuildSpec(f"{gid}_v1", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 1, edges_b, ord_b, mod_b, starts_b[cfg.depth - 1], _foils_for_depth(sinks_b, cfg.depth)[0], cands),
            _VariantBuildSpec(f"{gid}_v2", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 2, _degree_preserving_swap(edges_a, cfg.depth), ord_a, mod_a, starts_a[cfg.depth - 1], _foils_for_depth(sinks_a, cfg.depth)[1], cands),
            _VariantBuildSpec(f"{gid}_v3", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 3, _degree_preserving_swap(edges_b, cfg.depth), ord_b, mod_b, starts_b[cfg.depth - 1], _foils_for_depth(sinks_b, cfg.depth)[1], cands),
        ),
        topo,
        EQUALIZED_BPE_LENGTHS[n_mods],
    )


def generate_equalized_depth_suite(cfg: DepthSuiteConfig, tokenizer: Tokenizer) -> tuple[DepthWorldGroup, ...]:
    """Generate `P1_eq`, `P2_eq`, or `P3_eq` with exact 48:49:50 (1:2:1) BPE lengths."""
    if cfg.depth not in {1, 2, 3}:
        raise ValueError(f"depth must be in {{1, 2, 3}}, got {cfg.depth}")
    if cfg.num_groups < 4 or cfg.num_groups % 4 != 0:
        raise ValueError(f"num_groups must be a positive multiple of 4 for exact 1:2:1 lengths, got {cfg.num_groups}")
    groups: list[DepthWorldGroup] = []
    panel = f"P{cfg.depth}_eq"
    for idx in range(cfg.num_groups):
        gid = f"{panel}_{cfg.split}_{cfg.template_name}_g{idx:04d}"
        gen = _seeded_gen("eq", cfg.split, cfg.template_name, cfg.depth, cfg.seed, idx)
        specs, topo, expected_len = _make_eq_specs(cfg, gid, idx, gen)
        examples = tuple(_render_depth_example(sp, tokenizer) for sp in specs)
        if any(ex.total_tokens != expected_len for ex in examples):
            raise ValueError(f"Equalized length drift in {gid}: got {[ex.total_tokens for ex in examples]}")
        groups.append(DepthWorldGroup(gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, examples))
    return tuple(groups)


def _build_one_sc_multi_group(
    split: DepthSplit,
    template_name: DepthTemplateName,
    seed: int,
    idx: int,
    tokenizer: Tokenizer,
) -> SCMultiGroup:
    topo = SPLIT_TOPOLOGY[split]
    gen = _seeded_gen("sc_multi", split, template_name, seed, idx)
    nodes = _sample_items(_unified_nouns_for_split(split), _topology_node_count(topo), gen)
    edges, starts, sinks = _build_topology_edges(topo, nodes)
    order_t = _perm_indices(9, gen)
    mods = frozenset(_sample_items(list(range(9)), _LENGTH_PATTERN[idx % 4], gen))
    q_perm = _sample_items((1, 2, 3), 3, gen)
    q_order = (q_perm[0], q_perm[1], q_perm[2])
    gid = f"SC_multi_{split}_{template_name}_g{idx:04d}"
    cands = tuple(sorted(sinks))

    orig_exs = tuple(
        _render_depth_example(
            _VariantBuildSpec(
                f"{gid}_orig_d{d}", gid, "SC_multi", split, topo, template_name, d, 9 - d, pos,
                edges, order_t, mods, starts[d - 1], _foils_for_depth(sinks, d, sc_multi=True)[0], cands,
            ),
            tokenizer,
        )
        for pos, d in enumerate(q_order)
    )
    cf_exs = tuple(
        _render_depth_example(
            _VariantBuildSpec(
                f"{gid}_cf_d{d}", gid, "SC_multi", split, topo, template_name, d, 9 - d, pos + 3,
                _single_clause_cf_edges(edges, d), order_t, mods, starts[d - 1],
                _foils_for_depth(sinks, d, sc_multi=True)[1], cands,
            ),
            tokenizer,
        )
        for pos, d in enumerate(q_order)
    )
    for orig, cf in zip(orig_exs, cf_exs, strict=True):
        diff_n = sum(1 for c1, c2 in zip(orig.clauses, cf.clauses, strict=True) if c1 != c2)
        if diff_n != 1:
            raise ValueError(f"SC_multi counterfactual {cf.example_id} changed {diff_n} clauses (expected 1)")
    return SCMultiGroup(gid, split, topo, template_name, orig_exs[0].context_text, q_order, orig_exs, cf_exs)


def generate_sc_multi_suite(
    split: DepthSplit,
    num_groups: int,
    tokenizer: Tokenizer,
    *,
    template_name: DepthTemplateName = "train_fixed",
    seed: int = 42,
) -> tuple[SCMultiGroup, ...]:
    """Generate `SC_multi`: byte-identical 7-clause contexts with strict 1-clause counterfactuals."""
    if num_groups < 4 or num_groups % 4 != 0:
        raise ValueError(f"num_groups must be a positive multiple of 4, got {num_groups}")
    return tuple(_build_one_sc_multi_group(split, template_name, seed, idx, tokenizer) for idx in range(num_groups))


def _build_two_path_edges(nodes: Sequence[str], depth: int, unrelated: int) -> tuple[DepthEdge, ...]:
    p0 = (nodes[0], *nodes[2 : 2 + depth - 1], nodes[2 + 2 * (depth - 1)])
    p1 = (nodes[1], *nodes[2 + depth - 1 : 2 + 2 * (depth - 1)], nodes[3 + 2 * (depth - 1)])
    base_u = 4 + 2 * (depth - 1)
    extra = [DepthEdge(nodes[base_u + 2 * k], nodes[base_u + 2 * k + 1], 10 + k) for k in range(unrelated)]
    return (
        *[DepthEdge(p0[i], p0[i + 1], 0) for i in range(depth)],
        *[DepthEdge(p1[i], p1[i + 1], 1) for i in range(depth)],
        *extra,
    )


def _swap_two_path_edges(edges: tuple[DepthEdge, ...], depth: int) -> tuple[DepthEdge, ...]:
    swap_idx = 1 if depth == 3 else depth - 1
    mut = list(edges)
    e0, e1 = mut[swap_idx], mut[depth + swap_idx]
    mut[swap_idx] = DepthEdge(e0.head, e1.tail, 0)
    mut[depth + swap_idx] = DepthEdge(e1.head, e0.tail, 1)
    return tuple(mut)


def generate_variable_unrelated_suite(cfg: DepthSuiteConfig, tokenizer: Tokenizer) -> tuple[DepthWorldGroup, ...]:
    """Crossed panel varying depth `d in {1,2,3}` and unrelated off-path facts independently."""
    if cfg.depth not in {1, 2, 3} or cfg.unrelated_clauses < 0 or cfg.num_groups < 1:
        raise ValueError(f"Invalid config: {cfg}")
    topo = SPLIT_TOPOLOGY[cfg.split]
    pool = _unified_nouns_for_split(cfg.split)
    need = 4 + 2 * (cfg.depth - 1) + 2 * cfg.unrelated_clauses
    panel = f"P{cfg.depth}_var_u{cfg.unrelated_clauses}"
    groups: list[DepthWorldGroup] = []
    for idx in range(cfg.num_groups):
        gen = _seeded_gen("var", cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, cfg.seed, idx)
        nodes = _sample_items(pool, need, gen)
        e_orig = _build_two_path_edges(nodes, cfg.depth, cfg.unrelated_clauses)
        e_cf = _swap_two_path_edges(e_orig, cfg.depth)
        order_t = _perm_indices(len(e_orig), gen)
        l0, l1 = nodes[2 + 2 * (cfg.depth - 1)], nodes[3 + 2 * (cfg.depth - 1)]
        gid = f"{panel}_{cfg.split}_{cfg.template_name}_g{idx:04d}"
        cands = tuple(sorted((l0, l1)))
        specs = (
            _VariantBuildSpec(f"{gid}_v0", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 0, e_orig, order_t, frozenset(), nodes[0], l1, cands),
            _VariantBuildSpec(f"{gid}_v1", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 1, e_orig, order_t, frozenset(), nodes[1], l0, cands),
            _VariantBuildSpec(f"{gid}_v2", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 2, e_cf, order_t, frozenset(), nodes[0], l0, cands),
            _VariantBuildSpec(f"{gid}_v3", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 3, e_cf, order_t, frozenset(), nodes[1], l1, cands),
        )
        groups.append(
            DepthWorldGroup(gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, tuple(_render_depth_example(sp, tokenizer) for sp in specs))
        )
    return tuple(groups)


def generate_atomic_syntax_suite(
    split: DepthSplit,
    num_groups: int,
    tokenizer: Tokenizer,
    *,
    template_name: DepthTemplateName = "train_fixed",
    seed: int = 42,
) -> tuple[DepthWorldGroup, ...]:
    """Generate direct 1-hop counterfactual atomic suite in `template_name` for transfer checks."""
    return generate_variable_unrelated_suite(
        DepthSuiteConfig(split=split, depth=1, num_groups=num_groups, template_name=template_name, unrelated_clauses=0, seed=seed),
        tokenizer,
    )


def _length_hist_by_depth(examples: tuple[DepthExample, ...]) -> dict[int, dict[int, int]]:
    out: dict[int, dict[int, int]] = {}
    for ex in examples:
        d_map = out.setdefault(ex.depth, {})
        d_map[ex.total_tokens] = d_map.get(ex.total_tokens, 0) + 1
    return {d: dict(sorted(m.items())) for d, m in sorted(out.items())}


def _fit_eval_ridge_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_dev: torch.Tensor,
    y_dev: torch.Tensor,
    *,
    ridge: float = 1.0,
) -> float:
    num_classes = 3
    n_tr, feat_dim = x_train.shape
    xa = torch.cat([x_train.to(torch.float64), torch.ones((n_tr, 1), dtype=torch.float64)], dim=1)
    xb = torch.cat([x_dev.to(torch.float64), torch.ones((x_dev.shape[0], 1), dtype=torch.float64)], dim=1)
    y_oh = torch.zeros((n_tr, num_classes), dtype=torch.float64)
    _ = y_oh.scatter_(1, y_train.to(torch.long).unsqueeze(1), 1.0)
    reg = torch.eye(feat_dim + 1, dtype=torch.float64) * ridge
    reg[(-1, -1)] = 0.0
    solve_fn = cast("Callable[[torch.Tensor, torch.Tensor], torch.Tensor]", torch.linalg.solve)
    weights = solve_fn(xa.T @ xa + reg, xa.T @ y_oh)
    preds: torch.Tensor = (xb @ weights).argmax(dim=1)
    recalls = [
        float((preds[mask] == cls).to(torch.float64).mean().item())
        for cls in range(num_classes)
        if bool((mask := (y_dev == cls)).any())
    ]
    return sum(recalls) / float(len(recalls))


def _queried_clause_role_counts(ex: DepthExample) -> tuple[float, float, float, float]:
    """Return `(head_total, dest_total, dest_clause_initial, dest_clause_final)` counts."""
    init_words = [cl.split()[1] for cl in ex.clauses]
    final_words = [cl.rstrip(".").split()[-1] for cl in ex.clauses]
    total_counts = Counter([*init_words, *final_words])
    init_counts = Counter(init_words)
    final_counts = Counter(final_words)
    dest_word = ""
    prefix = f"The {ex.queried_entity} "
    for cl in ex.clauses:
        if cl.startswith(prefix):
            dest_word = cl.rstrip(".").split()[-1]
            break
    if not dest_word:
        return float(total_counts[ex.queried_entity]), 0.0, 0.0, 0.0
    return (
        float(total_counts[ex.queried_entity]),
        float(total_counts[dest_word]),
        float(init_counts[dest_word]),
        float(final_counts[dest_word]),
    )


def _build_depth_probe_features(
    examples: tuple[DepthExample, ...],
    vocab_index: dict[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    v = len(vocab_index)
    n = len(examples)
    x_len = torch.zeros((n, 7), dtype=torch.float64)
    x_qry = torch.zeros((n, v), dtype=torch.float64)
    x_surf = torch.zeros((n, 7 + 2 * v + 8), dtype=torch.float64)
    x_adv = torch.zeros((n, 11), dtype=torch.float64)
    for row, ex in enumerate(examples):
        x_len[(row, 0)] = float(ex.total_tokens)
        x_len[(row, 1)] = float(ex.context_tokens)
        x_len[(row, 2)] = float(ex.query_tokens)
        x_len[(row, 3)] = float(ex.num_clauses)
        for k, target_l in enumerate(EQUALIZED_BPE_LENGTHS):
            if ex.total_tokens == target_l:
                x_len[(row, 4 + k)] = 1.0
        ctx_toks = ex.token_ids[: ex.context_tokens]
        qry_toks = ex.token_ids[ex.context_tokens :]
        for tid in qry_toks:
            x_qry[(row, vocab_index[tid])] += 1.0
        x_surf[row, :7] = x_len[row]
        x_surf[row, 7 : 7 + v] = x_qry[row]
        for tid in ctx_toks:
            x_surf[(row, 7 + v + vocab_index[tid])] += 1.0
        q_ent_tok = qry_toks[1] if len(qry_toks) >= 2 else -1
        first_pos = ctx_toks.index(q_ent_tok) if q_ent_tok in ctx_toks else -1
        h_tot, d_tot, d_init, d_fin = _queried_clause_role_counts(ex)
        base = 7 + 2 * v
        x_surf[(row, base)] = float(first_pos)
        x_surf[(row, base + 1)] = float(ex.context_tokens - first_pos) if first_pos >= 0 else -1.0
        x_surf[(row, base + 2)] = float(ex.context_text.count("."))
        x_surf[(row, base + 3)] = float(sum(1 for cl in ex.clauses if len(cl.split()) == 5))
        x_surf[(row, base + 4)] = h_tot
        x_surf[(row, base + 5)] = d_tot
        x_surf[(row, base + 6)] = d_init
        x_surf[(row, base + 7)] = d_fin
        x_adv[row, :7] = x_len[row]
        x_adv[(row, 7)] = h_tot
        x_adv[(row, 8)] = d_tot
        x_adv[(row, 9)] = d_init
        x_adv[(row, 10)] = d_fin
    return x_len, x_qry, x_surf, x_adv


def _query_and_recency_answer_baselines(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> tuple[float, float]:
    prior: dict[str, Counter[str]] = {}
    for ex in train_examples:
        prior.setdefault(ex.queried_entity, Counter())[ex.correct_answer] += 1
    q_hits = 0.0
    r_hits = 0.0
    for ex in dev_examples:
        counts = prior.get(ex.queried_entity, Counter())
        c_ok, c_bad = counts[ex.correct_answer], counts[ex.foil_answer]
        q_hits += 1.0 if c_ok > c_bad else (0.5 if c_ok == c_bad else 0.0)
        p_ok = ex.context_text.rfind(f" {ex.correct_answer}.")
        p_bad = ex.context_text.rfind(f" {ex.foil_answer}.")
        r_hits += 1.0 if p_ok > p_bad else (0.5 if p_ok == p_bad else 0.0)
    denom = float(len(dev_examples))
    return q_hits / denom, r_hits / denom


def _is_121_histogram(hist: dict[int, int]) -> bool:
    if tuple(sorted(hist.keys())) != EQUALIZED_BPE_LENGTHS:
        return False
    c48, c49, c50 = hist[48], hist[49], hist[50]
    return c48 > 0 and c48 == c50 and c49 == 2 * c48


def _score_all_depth_probes(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> tuple[float, float, float, float]:
    vocab_tokens = sorted({tid for ex in (*train_examples, *dev_examples) for tid in ex.token_ids})
    vocab_index = {tid: idx for idx, tid in enumerate(vocab_tokens)}
    tr_len, tr_qry, tr_surf, tr_adv = _build_depth_probe_features(train_examples, vocab_index)
    dv_len, dv_qry, dv_surf, dv_adv = _build_depth_probe_features(dev_examples, vocab_index)
    y_tr = torch.tensor([ex.depth - 1 for ex in train_examples], dtype=torch.long)
    y_dv = torch.tensor([ex.depth - 1 for ex in dev_examples], dtype=torch.long)
    return (
        _fit_eval_ridge_probe(tr_len, y_tr, dv_len, y_dv),
        _fit_eval_ridge_probe(tr_qry, y_tr, dv_qry, y_dv),
        _fit_eval_ridge_probe(tr_surf, y_tr, dv_surf, y_dv),
        _fit_eval_ridge_probe(tr_adv, y_tr, dv_adv, y_dv),
    )


def audit_depth_surface_shortcuts(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> DepthSurfaceAudit:
    """Certify exact length equalization and `<= 38 1/3%` adversarial role/degree probes on DEV."""
    if not train_examples or not dev_examples:
        raise ValueError("train_examples and dev_examples must be non-empty")
    tr_hist = _length_hist_by_depth(train_examples)
    dv_hist = _length_hist_by_depth(dev_examples)
    tr_vals, dv_vals = list(tr_hist.values()), list(dv_hist.values())
    len_eq = all(h == tr_vals[0] for h in tr_vals) and all(h == dv_vals[0] for h in dv_vals)
    q_eq = len({ex.query_tokens for ex in (*train_examples, *dev_examples)}) == 1
    c_eq = len({ex.num_clauses for ex in (*train_examples, *dev_examples)}) == 1
    len_acc, qry_acc, surf_acc, adv_acc = _score_all_depth_probes(train_examples, dev_examples)
    q_ans_acc, rec_ans_acc = _query_and_recency_answer_baselines(train_examples, dev_examples)

    passed = (
        len_eq
        and q_eq
        and c_eq
        and max(len_acc, qry_acc, surf_acc, adv_acc) <= SURFACE_DEPTH_GATE_MAX + 1e-12
        and math.isfinite(surf_acc)
    )
    return DepthSurfaceAudit(
        train_length_hist_by_depth=tr_hist,
        dev_length_hist_by_depth=dv_hist,
        length_histograms_equal=len_eq,
        query_lengths_equal=q_eq,
        clause_counts_equal=c_eq,
        exact_121_proportions=all(_is_121_histogram(h) for h in (*tr_vals, *dv_vals)),
        length_only_depth_acc=len_acc,
        query_only_depth_acc=qry_acc,
        surface_feature_depth_acc=surf_acc,
        dest_role_adversarial_depth_acc=adv_acc,
        query_only_answer_acc=q_ans_acc,
        recency_answer_acc=rec_ans_acc,
        passed_surface_gate=passed,
    )
