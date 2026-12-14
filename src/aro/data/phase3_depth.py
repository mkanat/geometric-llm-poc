"""Phase 3 Step 3B length-controlled depth reasoning suites, symbolic oracle, and shortcut probes.

Implements the pre-registered Step 3B controls in `src/aro/PHASE3.md`:
  - `P1_eq / P2_eq / P3_eq`: exact 48:49:50 BPE lengths in 1:2:1 proportions, equalized jointly
    with query length (6 BPE tokens) and clause count (6 genuine exchangeable world clauses) using
    an invariant 1+2+3 graph topology and zero filler markers.
  - `SC_multi`: byte-identical 6-clause contexts queried at depths 1, 2, and 3 with equal-length
    queries of identical syntactic form, counterbalanced entity-to-depth assignments, varied query
    order, and paired single-edge counterfactuals bundled inside one bootstrap world group.
  - `P{d}_var`: crossed variable-unrelated-fact panel varying path depth `d in {1, 2, 3}` and
    unrelated off-path clause count `u in {0, 2, 4}` independently.
  - `atomic_syntax`: direct 1-hop counterfactual atomic suite rendered in each template family
    (familiar and unseen syntax) for separate lexical vs. template transfer certification.
  - Symbolic BFS unique-shortest-path & single-edge counterfactual verifier.
  - Deterministic length-only, query-only, and full surface-feature balanced depth probes enforcing
    exact length-histogram equality and `<= 38 1/3%` balanced depth accuracy on independent DEV.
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
    DEV_LOCATIONS,
    DEV_OBJECTS,
    STEP23_SEEN_ANIMALS,
    STEP23_SEEN_LOCATIONS,
    STEP23_SEEN_OBJECTS,
    TEST_ANIMALS,
    TEST_CONTAINERS,
    TEST_LOCATIONS,
    TEST_OBJECTS,
    single_space_token_id,
    verify_candidate_tokenization,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tokenizers import Tokenizer

type DepthSplit = Literal["train", "dev", "test"]
type DepthTemplateName = Literal["train_fixed", "train_div1", "train_div2", "unseen_syn0", "unseen_syn1"]

SURFACE_DEPTH_GATE_MAX: float = 1.0 / 3.0 + 0.05  # Exact 38 1/3% balanced 3-class threshold
EQUALIZED_BPE_LENGTHS: tuple[int, int, int] = (48, 49, 50)
_LENGTH_PATTERN: tuple[int, int, int, int] = (0, 1, 1, 2)  # Exact 1:2:1 for 48:49:50


@dataclass(frozen=True, slots=True)
class DepthTemplateFamily:
    """Natural-language relation and query family with verified invariant BPE token lengths."""

    name: DepthTemplateName
    is_unseen_syntax: bool
    base_clause_fmt: str
    mod_clause_fmt: str
    query_fmt: str


DEPTH_TEMPLATES: dict[DepthTemplateName, DepthTemplateFamily] = {
    "train_fixed": DepthTemplateFamily(
        name="train_fixed",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} is in the {y}.",
        mod_clause_fmt="The {x} is right in the {y}.",
        query_fmt="Now the {x} is at the",
    ),
    "train_div1": DepthTemplateFamily(
        name="train_div1",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} was in the {y}.",
        mod_clause_fmt="The {x} was right in the {y}.",
        query_fmt="So the {x} was at the",
    ),
    "train_div2": DepthTemplateFamily(
        name="train_div2",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} stayed in the {y}.",
        mod_clause_fmt="The {x} stayed right in the {y}.",
        query_fmt="Then the {x} stayed at the",
    ),
    "unseen_syn0": DepthTemplateFamily(
        name="unseen_syn0",
        is_unseen_syntax=True,
        base_clause_fmt="The {x} hid near the {y}.",
        mod_clause_fmt="The {x} hid right near the {y}.",
        query_fmt="Look for the {x} near the",
    ),
    "unseen_syn1": DepthTemplateFamily(
        name="unseen_syn1",
        is_unseen_syntax=True,
        base_clause_fmt="The {x} sat by the {y}.",
        mod_clause_fmt="The {x} sat right by the {y}.",
        query_fmt="Look for the {x} by the",
    ),
}

TRAIN_DIVERSE_TEMPLATES: tuple[DepthTemplateName, ...] = ("train_fixed", "train_div1", "train_div2")
UNSEEN_SYNTAX_TEMPLATES: tuple[DepthTemplateName, ...] = ("unseen_syn0", "unseen_syn1")


@dataclass(frozen=True, slots=True)
class DepthEdge:
    """Directed world edge `head -> tail` belonging to logical path `path_id`."""

    head: str
    tail: str
    path_id: int


@dataclass(frozen=True, slots=True)
class DepthExample:
    """One verified, BPE-exact Step 3B reasoning prompt."""

    example_id: str
    group_id: str
    panel: str
    split: DepthSplit
    template_family: DepthTemplateName
    depth: int
    unrelated_clauses: int
    variant_index: int
    prompt: str
    context_text: str
    query_text: str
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
    template_family: DepthTemplateName
    depth: int
    examples: tuple[DepthExample, ...]


@dataclass(frozen=True, slots=True)
class SCMultiGroup:
    """Byte-identical multi-depth context group bundling depths 1-3 and counterfactual twins."""

    group_id: str
    split: DepthSplit
    template_family: DepthTemplateName
    context_text: str
    query_order: tuple[int, int, int]
    orig_examples: tuple[DepthExample, ...]
    cf_examples: tuple[DepthExample, ...]


@dataclass(frozen=True, slots=True)
class DepthInventoryAudit:
    """Certified pairwise token-ID disjointness audit for Step 3B lexical pools."""

    train_animals: int
    dev_animals: int
    test_animals: int
    train_intermediates: int
    dev_intermediates: int
    test_intermediates: int
    train_locations: int
    dev_locations: int
    test_locations: int
    split_overlap_count: int
    role_overlap_count: int


@dataclass(frozen=True, slots=True)
class DepthSurfaceAudit:
    """Length-histogram and balanced depth-probe audit for Step 3B panels."""

    train_length_hist_by_depth: dict[int, dict[int, int]]
    dev_length_hist_by_depth: dict[int, dict[int, int]]
    length_histograms_equal: bool
    query_lengths_equal: bool
    clause_counts_equal: bool
    exact_121_proportions: bool
    length_only_depth_acc: float
    query_only_depth_acc: float
    surface_feature_depth_acc: float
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
class _DepthPools:
    animals: tuple[str, ...]
    intermediates: tuple[str, ...]
    locations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _VariantBuildSpec:
    example_id: str
    group_id: str
    panel: str
    split: DepthSplit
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


def _pools_for_split(split: DepthSplit) -> _DepthPools:
    if split == "train":
        return _DepthPools(
            animals=STEP23_SEEN_ANIMALS,
            intermediates=STEP23_SEEN_OBJECTS,
            locations=STEP23_SEEN_LOCATIONS,
        )
    if split == "dev":
        return _DepthPools(
            animals=DEV_ANIMALS,
            intermediates=(*DEV_CONTAINERS, *DEV_OBJECTS),
            locations=DEV_LOCATIONS,
        )
    return _DepthPools(
        animals=TEST_ANIMALS,
        intermediates=(*TEST_CONTAINERS, *TEST_OBJECTS),
        locations=TEST_LOCATIONS,
    )


def certify_depth_inventory(tokenizer: Tokenizer) -> DepthInventoryAudit:
    """Verify every Step 3B word is a single BPE token with zero cross-split or cross-role overlap."""
    split_ids: dict[DepthSplit, set[int]] = {}
    role_ids: dict[str, set[int]] = {"animals": set(), "intermediates": set(), "locations": set()}
    for split in ("train", "dev", "test"):
        pools = _pools_for_split(split)
        a_ids = {single_space_token_id(tokenizer, w) for w in pools.animals}
        m_ids = {single_space_token_id(tokenizer, w) for w in pools.intermediates}
        l_ids = {single_space_token_id(tokenizer, w) for w in pools.locations}
        split_ids[split] = a_ids | m_ids | l_ids
        role_ids["animals"].update(a_ids)
        role_ids["intermediates"].update(m_ids)
        role_ids["locations"].update(l_ids)
    split_ov = (
        len(split_ids["train"] & split_ids["dev"])
        + len(split_ids["train"] & split_ids["test"])
        + len(split_ids["dev"] & split_ids["test"])
    )
    role_ov = (
        len(role_ids["animals"] & role_ids["intermediates"])
        + len(role_ids["animals"] & role_ids["locations"])
        + len(role_ids["intermediates"] & role_ids["locations"])
    )
    if split_ov > 0 or role_ov > 0:
        raise ValueError(f"Step 3B lexical overlap detected: split_ov={split_ov}, role_ov={role_ov}")
    tr, dv, te = _pools_for_split("train"), _pools_for_split("dev"), _pools_for_split("test")
    return DepthInventoryAudit(
        train_animals=len(tr.animals),
        dev_animals=len(dv.animals),
        test_animals=len(te.animals),
        train_intermediates=len(tr.intermediates),
        dev_intermediates=len(dv.intermediates),
        test_intermediates=len(te.intermediates),
        train_locations=len(tr.locations),
        dev_locations=len(dv.locations),
        test_locations=len(te.locations),
        split_overlap_count=split_ov,
        role_overlap_count=role_ov,
    )


def _seeded_gen(*parts: object) -> torch.Generator:
    digest = hashlib.sha256("|".join(str(p) for p in ("aro-p3-depth-v1", *parts)).encode()).digest()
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
    """Symbolically find the unique valid path from `start` to `terminals`, rejecting ties or forks."""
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
    """Return True iff redirecting a single edge on the path yields a unique same-depth flipped answer."""
    _, orig_path = solve_unique_shortest_path(edges, start, terminals)
    orig_depth = len(orig_path) - 1
    path_edges = set(itertools.pairwise(orig_path))
    alt_targets = sorted(terminals - {original_answer})
    for idx, edge in enumerate(edges):
        if (edge.head, edge.tail) not in path_edges:
            continue
        for alt in alt_targets:
            mutated = list(edges)
            mutated[idx] = DepthEdge(head=edge.head, tail=alt, path_id=edge.path_id)
            res = _find_unique_path_or_none(tuple(mutated), start, terminals)
            if res is not None and res[0] != original_answer and len(res[1]) - 1 == orig_depth:
                return True
    return False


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

    clauses = [
        (
            tmpl.mod_clause_fmt.format(x=spec.edges[e_idx].head, y=spec.edges[e_idx].tail)
            if pos in spec.mod_indices
            else tmpl.base_clause_fmt.format(x=spec.edges[e_idx].head, y=spec.edges[e_idx].tail)
        )
        for pos, e_idx in enumerate(spec.order)
    ]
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
        template_family=spec.template_name,
        depth=spec.depth,
        unrelated_clauses=spec.unrelated_clauses,
        variant_index=spec.variant_index,
        prompt=prompt,
        context_text=context_text,
        query_text=query_text,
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


def _build_123_edges(
    starts: tuple[str, str, str],
    mids: tuple[str, str, str],
    locs: tuple[str, str, str],
) -> tuple[DepthEdge, ...]:
    s1, s2, s3 = starts
    m2, m3a, m3b = mids
    l1, l2, l3 = locs
    return (
        DepthEdge(head=s1, tail=l1, path_id=1),
        DepthEdge(head=s2, tail=m2, path_id=2),
        DepthEdge(head=m2, tail=l2, path_id=2),
        DepthEdge(head=s3, tail=m3a, path_id=3),
        DepthEdge(head=m3a, tail=m3b, path_id=3),
        DepthEdge(head=m3b, tail=l3, path_id=3),
    )


def _swap_123_edges_for_depth(edges: tuple[DepthEdge, ...], depth: int) -> tuple[DepthEdge, ...]:
    e0, e1, e2, e3, e4, e5 = edges
    if depth == 1:
        return (
            DepthEdge(head=e0.head, tail=e2.tail, path_id=1),
            e1,
            DepthEdge(head=e2.head, tail=e0.tail, path_id=2),
            e3,
            e4,
            e5,
        )
    return (
        e0,
        DepthEdge(head=e1.head, tail=e4.tail, path_id=2),
        e2,
        e3,
        DepthEdge(head=e4.head, tail=e1.tail, path_id=3),
        e5,
    )


def _sample_123_entities(
    pools: _DepthPools,
    gen: torch.Generator,
    group_idx: int,
) -> tuple[tuple[str, str, str], tuple[str, str, str], tuple[str, str, str]]:
    starts_raw = _sample_items(pools.animals, 3, gen)
    rot = group_idx % 3
    starts = (starts_raw[rot], starts_raw[(rot + 1) % 3], starts_raw[(rot + 2) % 3])
    mids_list = _sample_items(pools.intermediates, 3, gen)
    locs_list = _sample_items(pools.locations, 3, gen)
    return starts, (mids_list[0], mids_list[1], mids_list[2]), (locs_list[0], locs_list[1], locs_list[2])


def _foils_for_depth(locs: tuple[str, str, str], depth: int) -> tuple[str, str]:
    if depth == 1:
        return locs[1], locs[0]
    if depth == 2:
        return locs[2], locs[1]
    return locs[1], locs[2]


def _make_eq_specs(
    cfg: DepthSuiteConfig,
    gid: str,
    group_idx: int,
    gen: torch.Generator,
) -> tuple[tuple[_VariantBuildSpec, ...], int]:
    starts, mids, locs = _sample_123_entities(_pools_for_split(cfg.split), gen, group_idx)
    n_mods = _LENGTH_PATTERN[group_idx % 4]
    order_a, order_b = _perm_indices(6, gen), _perm_indices(6, gen)
    mods_a = frozenset(_sample_items(list(range(6)), n_mods, gen))
    mods_b = frozenset(_sample_items(list(range(6)), n_mods, gen))
    edges_a = _build_123_edges(starts, mids, locs)
    locs_b = (locs[1], locs[0], locs[2]) if cfg.depth == 1 else (locs[0], locs[2], locs[1])
    starts_b = (starts[1], starts[2], starts[0])
    edges_b = _build_123_edges(starts_b, mids, locs_b)
    cands = tuple(sorted(locs))
    panel = f"P{cfg.depth}_eq"
    return (
        (
            _VariantBuildSpec(f"{gid}_v0", gid, panel, cfg.split, cfg.template_name, cfg.depth, 6 - cfg.depth, 0, edges_a, order_a, mods_a, starts[cfg.depth - 1], _foils_for_depth(locs, cfg.depth)[0], cands),
            _VariantBuildSpec(f"{gid}_v1", gid, panel, cfg.split, cfg.template_name, cfg.depth, 6 - cfg.depth, 1, edges_b, order_b, mods_b, starts_b[cfg.depth - 1], _foils_for_depth(locs_b, cfg.depth)[0], cands),
            _VariantBuildSpec(f"{gid}_v2", gid, panel, cfg.split, cfg.template_name, cfg.depth, 6 - cfg.depth, 2, _swap_123_edges_for_depth(edges_a, cfg.depth), order_a, mods_a, starts[cfg.depth - 1], _foils_for_depth(locs, cfg.depth)[1], cands),
            _VariantBuildSpec(f"{gid}_v3", gid, panel, cfg.split, cfg.template_name, cfg.depth, 6 - cfg.depth, 3, _swap_123_edges_for_depth(edges_b, cfg.depth), order_b, mods_b, starts_b[cfg.depth - 1], _foils_for_depth(locs_b, cfg.depth)[1], cands),
        ),
        EQUALIZED_BPE_LENGTHS[n_mods],
    )


def _equalized_group_variants(
    cfg: DepthSuiteConfig,
    group_idx: int,
    tokenizer: Tokenizer,
) -> DepthWorldGroup:
    panel = f"P{cfg.depth}_eq"
    gid = f"{panel}_{cfg.split}_{cfg.template_name}_g{group_idx:04d}"
    gen = _seeded_gen("eq", cfg.split, cfg.template_name, cfg.depth, cfg.seed, group_idx)
    specs, expected_len = _make_eq_specs(cfg, gid, group_idx, gen)
    examples = tuple(_render_depth_example(sp, tokenizer) for sp in specs)
    if any(ex.total_tokens != expected_len for ex in examples):
        raise ValueError(f"Equalized length drift in {gid}: got {[ex.total_tokens for ex in examples]}")
    return DepthWorldGroup(
        group_id=gid,
        panel=panel,
        split=cfg.split,
        template_family=cfg.template_name,
        depth=cfg.depth,
        examples=examples,
    )


def generate_equalized_depth_suite(cfg: DepthSuiteConfig, tokenizer: Tokenizer) -> tuple[DepthWorldGroup, ...]:
    """Generate `P1_eq`, `P2_eq`, or `P3_eq` with exact 48:49:50 (1:2:1) BPE lengths."""
    if cfg.depth not in {1, 2, 3}:
        raise ValueError(f"depth must be in {{1, 2, 3}}, got {cfg.depth}")
    if cfg.num_groups < 4 or cfg.num_groups % 4 != 0:
        raise ValueError(f"num_groups must be a positive multiple of 4 for exact 1:2:1 lengths, got {cfg.num_groups}")
    return tuple(_equalized_group_variants(cfg, idx, tokenizer) for idx in range(cfg.num_groups))


def _build_one_sc_multi_group(
    split: DepthSplit,
    template_name: DepthTemplateName,
    seed: int,
    idx: int,
    tokenizer: Tokenizer,
) -> SCMultiGroup:
    gen = _seeded_gen("sc_multi", split, template_name, seed, idx)
    starts, mids, locs = _sample_123_entities(_pools_for_split(split), gen, idx)
    edges = _build_123_edges(starts, mids, locs)
    order_t = _perm_indices(6, gen)
    mods = frozenset(_sample_items(list(range(6)), _LENGTH_PATTERN[idx % 4], gen))
    q_perm = _sample_items((1, 2, 3), 3, gen)
    q_order = (q_perm[0], q_perm[1], q_perm[2])
    gid = f"SC_multi_{split}_{template_name}_g{idx:04d}"
    cands = tuple(sorted(locs))

    orig_exs = tuple(
        _render_depth_example(
            _VariantBuildSpec(
                f"{gid}_orig_d{d}", gid, "SC_multi", split, template_name, d, 6 - d, pos,
                edges, order_t, mods, starts[d - 1], _foils_for_depth(locs, d)[0], cands,
            ),
            tokenizer,
        )
        for pos, d in enumerate(q_order)
    )
    cf_exs = tuple(
        _render_depth_example(
            _VariantBuildSpec(
                f"{gid}_cf_d{d}", gid, "SC_multi", split, template_name, d, 6 - d, pos + 3,
                _swap_123_edges_for_depth(edges, d), order_t, mods, starts[d - 1], _foils_for_depth(locs, d)[1], cands,
            ),
            tokenizer,
        )
        for pos, d in enumerate(q_order)
    )
    return SCMultiGroup(
        group_id=gid,
        split=split,
        template_family=template_name,
        context_text=orig_exs[0].context_text,
        query_order=q_order,
        orig_examples=orig_exs,
        cf_examples=cf_exs,
    )


def generate_sc_multi_suite(
    split: DepthSplit,
    num_groups: int,
    tokenizer: Tokenizer,
    *,
    template_name: DepthTemplateName = "train_fixed",
    seed: int = 42,
) -> tuple[SCMultiGroup, ...]:
    """Generate `SC_multi`: byte-identical 6-clause contexts queried at depths 1, 2, and 3."""
    if num_groups < 4 or num_groups % 4 != 0:
        raise ValueError(f"num_groups must be a positive multiple of 4, got {num_groups}")
    return tuple(_build_one_sc_multi_group(split, template_name, seed, idx, tokenizer) for idx in range(num_groups))


def _build_two_path_edges(
    starts: tuple[str, str],
    mids: tuple[str, ...],
    locs: tuple[str, str],
    depth: int,
    extra_edges: tuple[DepthEdge, ...],
) -> tuple[DepthEdge, ...]:
    p0_nodes = (starts[0], *mids[: depth - 1], locs[0])
    p1_nodes = (starts[1], *mids[depth - 1 : 2 * (depth - 1)], locs[1])
    edges = [
        *[DepthEdge(p0_nodes[i], p0_nodes[i + 1], 0) for i in range(depth)],
        *[DepthEdge(p1_nodes[i], p1_nodes[i + 1], 1) for i in range(depth)],
        *extra_edges,
    ]
    return tuple(edges)


def _swap_two_path_edges(edges: tuple[DepthEdge, ...], depth: int) -> tuple[DepthEdge, ...]:
    swap_idx = 1 if depth == 3 else depth - 1
    mut = list(edges)
    e0 = mut[swap_idx]
    e1 = mut[depth + swap_idx]
    mut[swap_idx] = DepthEdge(head=e0.head, tail=e1.tail, path_id=0)
    mut[depth + swap_idx] = DepthEdge(head=e1.head, tail=e0.tail, path_id=1)
    return tuple(mut)


def generate_variable_unrelated_suite(cfg: DepthSuiteConfig, tokenizer: Tokenizer) -> tuple[DepthWorldGroup, ...]:
    """Crossed panel varying depth `d in {1,2,3}` and unrelated off-path facts independently."""
    if cfg.depth not in {1, 2, 3} or cfg.unrelated_clauses < 0 or cfg.num_groups < 1:
        raise ValueError(f"Invalid config: {cfg}")
    pools = _pools_for_split(cfg.split)
    panel = f"P{cfg.depth}_var_u{cfg.unrelated_clauses}"
    groups: list[DepthWorldGroup] = []
    for idx in range(cfg.num_groups):
        gen = _seeded_gen("var", cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, cfg.seed, idx)
        animals = _sample_items(pools.animals, 2 + cfg.unrelated_clauses, gen)
        mids = tuple(_sample_items(pools.intermediates, 2 * (cfg.depth - 1), gen))
        locs = _sample_items(pools.locations, 2 + cfg.unrelated_clauses, gen)
        extra = tuple(DepthEdge(animals[2 + k], locs[2 + k], 10 + k) for k in range(cfg.unrelated_clauses))
        e_orig = _build_two_path_edges((animals[0], animals[1]), mids, (locs[0], locs[1]), cfg.depth, extra)
        e_cf = _swap_two_path_edges(e_orig, cfg.depth)
        order_t = _perm_indices(len(e_orig), gen)
        gid = f"{panel}_{cfg.split}_{cfg.template_name}_g{idx:04d}"
        cands = tuple(sorted((locs[0], locs[1])))
        specs = (
            _VariantBuildSpec(
                f"{gid}_v0", gid, panel, cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 0,
                e_orig, order_t, frozenset(), animals[0], locs[1], cands,
            ),
            _VariantBuildSpec(
                f"{gid}_v1", gid, panel, cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 1,
                e_orig, order_t, frozenset(), animals[1], locs[0], cands,
            ),
            _VariantBuildSpec(
                f"{gid}_v2", gid, panel, cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 2,
                e_cf, order_t, frozenset(), animals[0], locs[0], cands,
            ),
            _VariantBuildSpec(
                f"{gid}_v3", gid, panel, cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, 3,
                e_cf, order_t, frozenset(), animals[1], locs[1], cands,
            ),
        )
        groups.append(
            DepthWorldGroup(
                group_id=gid,
                panel=panel,
                split=cfg.split,
                template_family=cfg.template_name,
                depth=cfg.depth,
                examples=tuple(_render_depth_example(sp, tokenizer) for sp in specs),
            )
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
        DepthSuiteConfig(
            split=split,
            depth=1,
            num_groups=num_groups,
            template_name=template_name,
            unrelated_clauses=0,
            seed=seed,
        ),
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
    """Fit closed-form L2-regularized 3-class linear probe in FP64 and return balanced DEV accuracy."""
    num_classes = 3
    n_tr, feat_dim = x_train.shape
    ones_tr = torch.ones((n_tr, 1), dtype=torch.float64)
    ones_dv = torch.ones((x_dev.shape[0], 1), dtype=torch.float64)
    xa = torch.cat([x_train.to(torch.float64), ones_tr], dim=1)
    xb = torch.cat([x_dev.to(torch.float64), ones_dv], dim=1)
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


def _build_depth_probe_features(
    examples: tuple[DepthExample, ...],
    vocab_index: dict[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v = len(vocab_index)
    n = len(examples)
    x_len = torch.zeros((n, 7), dtype=torch.float64)
    x_qry = torch.zeros((n, v), dtype=torch.float64)
    x_surf = torch.zeros((n, 7 + 2 * v + 4), dtype=torch.float64)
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
        q_ent_tok = qry_toks[2] if len(qry_toks) >= 3 else -1
        first_pos = ctx_toks.index(q_ent_tok) if q_ent_tok in ctx_toks else -1
        base = 7 + 2 * v
        x_surf[(row, base)] = float(first_pos)
        x_surf[(row, base + 1)] = float(ex.context_tokens - first_pos) if first_pos >= 0 else -1.0
        x_surf[(row, base + 2)] = float(ex.context_text.count("."))
        x_surf[(row, base + 3)] = float(ex.context_text.count(" right "))
    return x_len, x_qry, x_surf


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
        c_ok = counts[ex.correct_answer]
        c_bad = counts[ex.foil_answer]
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
) -> tuple[float, float, float]:
    vocab_tokens = sorted({tid for ex in (*train_examples, *dev_examples) for tid in ex.token_ids})
    vocab_index = {tid: idx for idx, tid in enumerate(vocab_tokens)}
    tr_len, tr_qry, tr_surf = _build_depth_probe_features(train_examples, vocab_index)
    dv_len, dv_qry, dv_surf = _build_depth_probe_features(dev_examples, vocab_index)
    y_tr = torch.tensor([ex.depth - 1 for ex in train_examples], dtype=torch.long)
    y_dv = torch.tensor([ex.depth - 1 for ex in dev_examples], dtype=torch.long)
    return (
        _fit_eval_ridge_probe(tr_len, y_tr, dv_len, y_dv),
        _fit_eval_ridge_probe(tr_qry, y_tr, dv_qry, y_dv),
        _fit_eval_ridge_probe(tr_surf, y_tr, dv_surf, y_dv),
    )


def audit_depth_surface_shortcuts(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> DepthSurfaceAudit:
    """Certify exact length equalization and `<= 38 1/3%` balanced depth probes on balanced DEV."""
    if not train_examples or not dev_examples:
        raise ValueError("train_examples and dev_examples must be non-empty")
    tr_hist = _length_hist_by_depth(train_examples)
    dv_hist = _length_hist_by_depth(dev_examples)
    tr_vals, dv_vals = list(tr_hist.values()), list(dv_hist.values())
    len_eq = all(h == tr_vals[0] for h in tr_vals) and all(h == dv_vals[0] for h in dv_vals)
    q_eq = len({ex.query_tokens for ex in (*train_examples, *dev_examples)}) == 1
    c_eq = len({ex.num_clauses for ex in (*train_examples, *dev_examples)}) == 1
    len_acc, qry_acc, surf_acc = _score_all_depth_probes(train_examples, dev_examples)
    q_ans_acc, rec_ans_acc = _query_and_recency_answer_baselines(train_examples, dev_examples)

    passed = (
        len_eq
        and q_eq
        and c_eq
        and max(len_acc, qry_acc, surf_acc) <= SURFACE_DEPTH_GATE_MAX + 1e-12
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
        query_only_answer_acc=q_ans_acc,
        recency_answer_acc=rec_ans_acc,
        passed_surface_gate=passed,
    )
