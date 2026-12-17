"""Phase 3 Step 3B length-controlled depth reasoning suites, symbolic oracle, and shortcut probes.

Implements the pre-registered Step 3B controls in `src/aro/PHASE3.md`:
  - Three pairwise non-isomorphic 9-edge graph topologies strictly held out across splits:
      * `train` (`topo_train_distinct_q`): 12 nodes, 3 chain sinks + 3 distinct Q-leaves.
      * `dev` (`topo_dev_hub_q`): 10 nodes, 3 chain sinks + 1 shared Q-hub `u0`.
      * `test` (`topo_test_start_cycle_q`): 9 nodes, 3 chain sinks + Q-cycle `L1->s2, L2->s3, L3->s1`.
  - Unified split-disjoint noun pools (no start/mid/sink vocabulary partition) and exact directed
    grammatical-role balance: for ALL depths 1-3, `dest(s_d)`, all three candidate sinks `L1,L2,L3`,
    and deep 2-hop nodes `L2, m3b` share identical `(total_occ=2, clause_initial_occ=1,
    clause_final_occ=1)` and identical Q-edge degree, keeping 0-hop surface/role depth probes at
    exact 33.33% (`<= 38 1/3%`), terminal-frequency answer baselines at exact 50.0%, and deep-only
    1-hop `outdeg_R(dest_R(s))` on `{d=2, d=3}` at exact 50.0%.
  - `P1_eq / P2_eq / P3_eq`: exact 48:49:50 BPE lengths in 1:2:1 proportions, equalized jointly
    with query length (3 BPE tokens) and clause count (9 genuine exchangeable clauses), zero fillers.
  - `SC_multi`: byte-identical 24-clause contexts (`123 <= 128` BPE tokens across all 5 templates)
    built from three decoupled depth-1/2/3 three-branch automorphic-foil subgraphs (`P_1`, `P_2`,
    `P_3`) over three genuinely non-isomorphic split topologies (`topo_train_distinct_q`: 9 Q-leaves,
    `topo_dev_hub_q`: 1 shared Q-hub, `topo_test_start_cycle_q`: 3 depth-grouped Q-hubs) with
    strictly single-clause rendered counterfactuals (`diff_clauses == 1`). On every world `idx`,
    each depth `d` has two automorphic active `d`-hop chains (`s_d -> ... -> L_da` correct,
    `y_d -> ... -> L_dc` foil) plus one standby branch (`L_db`) swapped in by editing `s_d`'s single
    outgoing clause (`a -> b`), guaranteeing:
      * Exact graph automorphism `G(orig) ~= G(cf_d1) ~= G(cf_d2) ~= G(cf_d3)` on EVERY world.
      * Constant `dest_role(s_d) = (1, 2, 1, 1)` and constant relation-blind `repeated_subj(s_d) = 0`
        across all depths 1-3, originals, and counterfactuals -> exact `33.33%` (zero mutual
        information) on ALL single and joint surface/graph depth probes (`dest_role` raw/cat,
        `repeated_subj`, `in3`, `full_in_hist`, `r_endpoint_pairs`, `q_subject_counts`,
        `dest_role + q_subject_counts`, `dest_role + r_endpoint_pairs`, and `50.0%` on `{2, 3}`).
      * Exact `50.0%` query-blind `(correct, foil)` accuracy across ALL 16 degree/component rules,
        16-feature ridge, exhaustive `{-1, 0, 1}^5` histogram search, AND full `(R, Q)` WL-6 /
        exact tree isomorphism on `orig`, `cf`, `all`, and every depth `d in {1, 2, 3}` separately.
  - `P{d}_var`: crossed variable-unrelated-fact panel varying `extra_unrelated in {0,2,4}` on a
    6-clause base (`total_clauses in {6,8,10}`, exact BPE lengths `33, 43, 53` equal across all
    depths `d in {1,2,3}` so length varies equally by depth).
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
type DepthTopologyName = Literal["topo_train_distinct_q", "topo_dev_hub_q", "topo_test_start_cycle_q"]
type DepthTemplateName = Literal["train_fixed", "train_div1", "train_div2", "unseen_syn0", "unseen_syn1"]
type DepthLexiconProfile = Literal["tinystories", "fineweb_v3"]
type UnanswerableBreakMode = Literal["missing_first", "missing_downstream", "mixed"]

SURFACE_DEPTH_GATE_MAX: float = 1.0 / 3.0 + 0.05  # Exact 38 1/3% balanced 3-class threshold
EQUALIZED_BPE_LENGTHS: tuple[int, int, int] = (48, 49, 50)
_LENGTH_PATTERN: tuple[int, int, int, int] = (0, 1, 1, 2)  # Exact 1:2:1 for 48:49:50

SPLIT_TOPOLOGY: dict[DepthSplit, DepthTopologyName] = {
    "train": "topo_train_distinct_q",
    "dev": "topo_dev_hub_q",
    "test": "topo_test_start_cycle_q",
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

# FineWeb-Edu `V=4,096` byte-BPE invariant 5/6/3 template families and 40/40/40 split-disjoint concrete nouns
# (zero overlap with official bAbI QA1-3 location answers or their subwords).
FINEWEB_V3_DEPTH_TEMPLATES: dict[DepthTemplateName, DepthTemplateFamily] = {
    "train_fixed": DepthTemplateFamily(
        name="train_fixed",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} met {y}.",
        mod_clause_fmt="The {x} soon met {y}.",
        nonchain_base_fmt="The {x} saw {y}.",
        nonchain_mod_fmt="The {x} soon saw {y}.",
        query_fmt="When {x} met",
    ),
    "train_div1": DepthTemplateFamily(
        name="train_div1",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} held {y}.",
        mod_clause_fmt="The {x} still held {y}.",
        nonchain_base_fmt="The {x} found {y}.",
        nonchain_mod_fmt="The {x} still found {y}.",
        query_fmt="When {x} held",
    ),
    "train_div2": DepthTemplateFamily(
        name="train_div2",
        is_unseen_syntax=False,
        base_clause_fmt="The {x} called {y}.",
        mod_clause_fmt="The {x} now called {y}.",
        nonchain_base_fmt="The {x} sent {y}.",
        nonchain_mod_fmt="The {x} now sent {y}.",
        query_fmt="When {x} called",
    ),
    "unseen_syn0": DepthTemplateFamily(
        name="unseen_syn0",
        is_unseen_syntax=True,
        base_clause_fmt="The {x} led {y}.",
        mod_clause_fmt="The {x} soon led {y}.",
        nonchain_base_fmt="The {x} brought {y}.",
        nonchain_mod_fmt="The {x} soon brought {y}.",
        query_fmt="After {x} led",
    ),
    "unseen_syn1": DepthTemplateFamily(
        name="unseen_syn1",
        is_unseen_syntax=True,
        base_clause_fmt="The {x} followed {y}.",
        mod_clause_fmt="The {x} just followed {y}.",
        nonchain_base_fmt="The {x} carried {y}.",
        nonchain_mod_fmt="The {x} just carried {y}.",
        query_fmt="After {x} followed",
    ),
}

FINEWEB_V3_NOUNS_BY_SPLIT: dict[DepthSplit, tuple[str, ...]] = {
    "train": (
        "dog", "man", "king", "friend", "mother", "student", "person", "animal",
        "book", "house", "ball", "key", "wall", "paper", "forest", "planet",
        "fire", "earth", "iron", "rock", "plant", "sugar", "gas", "sign",
        "light", "engine", "device", "model", "track", "path", "church", "market",
        "field", "city", "port", "team", "pan", "film", "letter", "name",
    ),
    "dev": (
        "cat", "woman", "baby", "teacher", "father", "author", "human", "tree",
        "car", "box", "pen", "table", "card", "river", "wind", "water",
        "wood", "gold", "soil", "fruit", "oil", "tool", "mark", "screen",
        "machine", "system", "stage", "road", "school", "court", "farm", "town",
        "camp", "center", "pot", "game", "page", "word", "code", "plan",
    ),
    "test": (
        "fish", "child", "doctor", "member", "son", "adult", "host", "sun",
        "sea", "bus", "bar", "group", "class", "egg", "rain", "heat",
        "story", "play", "show", "step", "base", "post", "site", "area",
        "region", "state", "nation", "world", "cap", "mat", "net", "web",
        "case", "pack", "block", "spring", "point", "heart", "brain", "hand",
    ),
}


def get_depth_templates(
    lexicon_profile: DepthLexiconProfile = "tinystories",
) -> dict[DepthTemplateName, DepthTemplateFamily]:
    """Return the certified 5/6/3 template dictionary for `lexicon_profile`."""
    return FINEWEB_V3_DEPTH_TEMPLATES if lexicon_profile == "fineweb_v3" else DEPTH_TEMPLATES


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
class SCMultiAudit:
    """Adversarial shortcut audit for `SC_multi` original and 1-clause counterfactuals."""

    num_groups: int
    max_total_tokens: int
    topology_invariant: tuple[int, tuple[int, ...], tuple[int, ...]]
    cf_graph_distributions_equal: bool
    orig_dest_role_depth_probe_acc: float
    cf_dest_role_depth_probe_acc: float
    orig_dest_role_cat_depth_probe_acc: float
    cf_dest_role_cat_depth_probe_acc: float
    orig_repeated_subj_depth_probe_acc: float
    cf_repeated_subj_depth_probe_acc: float
    orig_joint_dest_q_depth_probe_acc: float
    cf_joint_dest_q_depth_probe_acc: float
    orig_joint_dest_r_depth_probe_acc: float
    cf_joint_dest_r_depth_probe_acc: float
    orig_first_pos_depth_probe_acc: float
    cf_first_pos_depth_probe_acc: float
    orig_full_surface_depth_probe_acc: float
    cf_full_surface_depth_probe_acc: float
    combined_full_surface_depth_probe_acc: float
    full_surface_gate_passed: bool
    deep_pair_repeated_subj_acc: float
    deep_pair_joint_dest_r_acc: float
    cf_in3_depth_probe_acc: float
    combined_in3_depth_probe_acc: float
    cf_full_in_hist_depth_probe_acc: float
    combined_full_in_hist_depth_probe_acc: float
    cf_r_endpoint_pairs_depth_probe_acc: float
    combined_r_endpoint_pairs_depth_probe_acc: float
    cf_q_subject_counts_depth_probe_acc: float
    combined_q_subject_counts_depth_probe_acc: float
    cf_deep_q_bridge_acc: float
    cf_deep_unique_in2_count: int
    orig_terminal_freq_acc: float
    cf_deep_terminal_freq_acc: float
    cf_deep_in2_all_acc: float
    cf_deep_in2_r_acc: float
    all_deep_in3_12hop_acc: float
    all_deep_comp_size_acc: float
    all_deep_linear_degree_acc: float
    all_deep_comp_hist_lin_acc: float
    cf_deep_wl_inf_bayes_acc: float
    all_deep_wl_inf_bayes_acc: float
    all_deep_worst_degree_acc: float
    passed_sc_multi_gate: bool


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
    repeated_noun_depth_acc: float
    one_hop_rel_deep_depth_acc: float
    query_only_answer_acc: float
    recency_answer_acc: float
    terminal_freq_answer_acc: float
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
    lexicon_profile: DepthLexiconProfile = "tinystories"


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
    lexicon_profile: DepthLexiconProfile = "tinystories"


def _unified_nouns_for_split(
    split: DepthSplit,
    lexicon_profile: DepthLexiconProfile = "tinystories",
) -> tuple[str, ...]:
    if lexicon_profile == "fineweb_v3":
        return FINEWEB_V3_NOUNS_BY_SPLIT[split]
    if split == "train":
        return (*STEP23_SEEN_ANIMALS, *STEP23_SEEN_OBJECTS)
    if split == "dev":
        return (*DEV_ANIMALS, *DEV_OBJECTS, *DEV_CONTAINERS)
    return (*TEST_ANIMALS, *TEST_OBJECTS, *TEST_CONTAINERS)


def certify_depth_inventory(
    tokenizer: Tokenizer,
    *,
    lexicon_profile: DepthLexiconProfile = "tinystories",
) -> DepthInventoryAudit:
    """Verify every Step 3B noun is a single BPE token with zero cross-split overlap."""
    split_ids: dict[DepthSplit, set[int]] = {}
    for split in ("train", "dev", "test"):
        words = _unified_nouns_for_split(split, lexicon_profile)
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
    tmpl = get_depth_templates(spec.lexicon_profile)[spec.template_name]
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
        q_targets = (s2, s3, s1)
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


_SC_BRANCH_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (0, 2, 1),
    (2, 1, 0),
    (1, 0, 2),
)


def _sc_multi_node_count(topo: DepthTopologyName) -> int:
    if topo == "topo_train_distinct_q":
        return 33
    if topo == "topo_dev_hub_q":
        return 25
    return 27


def _sc_q_edges(topo: DepthTopologyName, nodes: Sequence[str]) -> tuple[DepthEdge, ...]:
    sinks = (nodes[2], nodes[3], nodes[4], nodes[10], nodes[11], nodes[12], nodes[21], nodes[22], nodes[23])
    if topo == "topo_train_distinct_q":
        targets = tuple(nodes[24 + i] for i in range(9))
    elif topo == "topo_dev_hub_q":
        targets = (nodes[24],) * 9
    else:
        targets = (nodes[24], nodes[24], nodes[24], nodes[25], nodes[25], nodes[25], nodes[26], nodes[26], nodes[26])
    return tuple(DepthEdge(s, t, 0, is_chain=False) for s, t in zip(sinks, targets, strict=True))


def _build_sc_multi_edges(
    topo: DepthTopologyName,
    nodes: Sequence[str],
    idx: int,
    *,
    flip_depth: int = 0,
) -> tuple[tuple[DepthEdge, ...], tuple[str, str, str], tuple[str, ...], tuple[str, str, str]]:
    """Build 24-clause 3-branch automorphic-foil decoupled depth-1/2/3 `SC_multi` graph."""
    # Core indices (24):
    #   d=1: 0..1 = s1, y1; 2..4 = L1[0..2]
    #   d=2: 5..6 = s2, y2; 7..9 = m2[0..2]; 10..12 = L2[0..2]
    #   d=3: 13..14 = s3, y3; 15..17 = m3[0..2]; 18..20 = n3[0..2]; 21..23 = L3[0..2]
    # Q-targets: train=24..32 (9 leaves), dev=24 (1 shared hub), test=24..26 (3 depth hubs).
    p1 = _SC_BRANCH_PERMS[idx % 6]
    p2 = _SC_BRANCH_PERMS[(idx // 6) % 6]
    p3 = _SC_BRANCH_PERMS[(idx // 36) % 6]
    t1 = p1[1] if flip_depth == 1 else p1[0]
    t2 = p2[1] if flip_depth == 2 else p2[0]
    t3 = p3[1] if flip_depth == 3 else p3[0]
    edges = (
        DepthEdge(nodes[0], nodes[2 + t1], 1, is_chain=True),
        DepthEdge(nodes[1], nodes[2 + p1[2]], 11, is_chain=True),
        DepthEdge(nodes[5], nodes[7 + t2], 2, is_chain=True),
        DepthEdge(nodes[6], nodes[7 + p2[2]], 12, is_chain=True),
        DepthEdge(nodes[7], nodes[10], 2, is_chain=True),
        DepthEdge(nodes[8], nodes[11], 2, is_chain=True),
        DepthEdge(nodes[9], nodes[12], 2, is_chain=True),
        DepthEdge(nodes[13], nodes[15 + t3], 3, is_chain=True),
        DepthEdge(nodes[14], nodes[15 + p3[2]], 13, is_chain=True),
        DepthEdge(nodes[15], nodes[18], 3, is_chain=True),
        DepthEdge(nodes[16], nodes[19], 3, is_chain=True),
        DepthEdge(nodes[17], nodes[20], 3, is_chain=True),
        DepthEdge(nodes[18], nodes[21], 3, is_chain=True),
        DepthEdge(nodes[19], nodes[22], 3, is_chain=True),
        DepthEdge(nodes[20], nodes[23], 3, is_chain=True),
        *_sc_q_edges(topo, nodes),
    )
    starts = (nodes[0], nodes[5], nodes[13])
    all_sinks = (nodes[2], nodes[3], nodes[4], nodes[10], nodes[11], nodes[12], nodes[21], nodes[22], nodes[23])
    foils = (nodes[2 + p1[2]], nodes[10 + p2[2]], nodes[21 + p3[2]])
    return edges, starts, all_sinks, foils


def _single_clause_cf_edges(
    topo: DepthTopologyName,
    nodes: Sequence[str],
    idx: int,
    depth: int,
) -> tuple[tuple[DepthEdge, ...], str]:
    """Strict 1-clause automorphic counterfactual editing `s_d`'s single outgoing clause."""
    cf_edges, _starts, _sinks, cf_foils = _build_sc_multi_edges(topo, nodes, idx, flip_depth=depth)
    return cf_edges, cf_foils[depth - 1]


def _foils_for_depth(sinks: tuple[str, str, str], depth: int) -> tuple[str, str]:
    l1, l2, l3 = sinks
    if depth == 1:
        return l2, l1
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
    nodes_a = _sample_items(
        _unified_nouns_for_split(cfg.split, cfg.lexicon_profile), _topology_node_count(topo), gen
    )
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
            _VariantBuildSpec(f"{gid}_v0", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 0, edges_a, ord_a, mod_a, starts_a[cfg.depth - 1], _foils_for_depth(sinks_a, cfg.depth)[0], cands, cfg.lexicon_profile),
            _VariantBuildSpec(f"{gid}_v1", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 1, edges_b, ord_b, mod_b, starts_b[cfg.depth - 1], _foils_for_depth(sinks_b, cfg.depth)[0], cands, cfg.lexicon_profile),
            _VariantBuildSpec(f"{gid}_v2", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 2, _degree_preserving_swap(edges_a, cfg.depth), ord_a, mod_a, starts_a[cfg.depth - 1], _foils_for_depth(sinks_a, cfg.depth)[1], cands, cfg.lexicon_profile),
            _VariantBuildSpec(f"{gid}_v3", gid, f"P{cfg.depth}_eq", cfg.split, topo, cfg.template_name, cfg.depth, 9 - cfg.depth, 3, _degree_preserving_swap(edges_b, cfg.depth), ord_b, mod_b, starts_b[cfg.depth - 1], _foils_for_depth(sinks_b, cfg.depth)[1], cands, cfg.lexicon_profile),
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


def _sc_balanced_clause_order(
    split: DepthSplit,
    template_name: DepthTemplateName,
    seed: int,
    idx: int,
    gen: torch.Generator,
) -> tuple[int, ...]:
    """Counterbalance queried-clause slots across every 3-group Latin-square block."""
    blk_gen = _seeded_gen("sc_multi_slots", split, template_name, seed, idx // 3)
    trio = _sample_items(list(range(24)), 3, blk_gen)
    shift = idx % 3
    q_slots = (trio[shift], trio[(shift + 1) % 3], trio[(shift + 2) % 3])
    q_edges = (0, 2, 7)
    other_edges = [e_idx for e_idx in range(24) if e_idx not in q_edges]
    other_perm = _sample_items(other_edges, len(other_edges), gen)
    slots = [-1] * 24
    for slot_pos, e_idx in zip(q_slots, q_edges, strict=True):
        slots[slot_pos] = e_idx
    it = iter(other_perm)
    return tuple(next(it) if v < 0 else v for v in slots)


def _build_one_sc_multi_group(
    split: DepthSplit,
    template_name: DepthTemplateName,
    seed: int,
    idx: int,
    tokenizer: Tokenizer,
    *,
    lexicon_profile: DepthLexiconProfile = "tinystories",
) -> SCMultiGroup:
    topo = SPLIT_TOPOLOGY[split]
    gen = _seeded_gen("sc_multi", split, template_name, seed, idx)
    nodes = _sample_items(
        _unified_nouns_for_split(split, lexicon_profile), _sc_multi_node_count(topo), gen
    )
    edges, starts, sinks, orig_foils = _build_sc_multi_edges(topo, nodes, idx)
    order_t = _sc_balanced_clause_order(split, template_name, seed, idx, gen)
    q_perm = _sample_items((1, 2, 3), 3, gen)
    q_order = (q_perm[0], q_perm[1], q_perm[2])
    gid = f"SC_multi_{split}_{template_name}_g{idx:04d}"
    cands = tuple(sorted(sinks))

    orig_exs = tuple(
        _render_depth_example(
            _VariantBuildSpec(
                f"{gid}_orig_d{d}", gid, "SC_multi", split, topo, template_name, d, len(edges) - d, pos,
                edges, order_t, frozenset(), starts[d - 1], orig_foils[d - 1], cands, lexicon_profile,
            ),
            tokenizer,
        )
        for pos, d in enumerate(q_order)
    )
    cf_exs = tuple(
        _render_depth_example(
            _VariantBuildSpec(
                f"{gid}_cf_d{d}", gid, "SC_multi", split, topo, template_name, d, len(edges) - d, pos + 3,
                cf_pair[0], order_t, frozenset(), starts[d - 1], cf_pair[1], cands, lexicon_profile,
            ),
            tokenizer,
        )
        for pos, d in enumerate(q_order)
        for cf_pair in (_single_clause_cf_edges(topo, nodes, idx, d),)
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
    lexicon_profile: DepthLexiconProfile = "tinystories",
) -> tuple[SCMultiGroup, ...]:
    """Generate `SC_multi`: byte-identical 24-clause split-topology 3-branch automorphic-foil contexts."""
    if num_groups < 4 or num_groups % 4 != 0:
        raise ValueError(f"num_groups must be a positive multiple of 4, got {num_groups}")
    return tuple(
        _build_one_sc_multi_group(
            split, template_name, seed, idx, tokenizer, lexicon_profile=lexicon_profile
        )
        for idx in range(num_groups)
    )


def _build_atomic_edges(nodes: Sequence[str]) -> tuple[DepthEdge, ...]:
    return (DepthEdge(nodes[0], nodes[2], 0), DepthEdge(nodes[1], nodes[3], 1))


def _swap_atomic_edges(edges: tuple[DepthEdge, ...]) -> tuple[DepthEdge, ...]:
    return (DepthEdge(edges[0].head, edges[1].tail, 0), DepthEdge(edges[1].head, edges[0].tail, 1))


def _build_one_var_group(
    cfg: DepthSuiteConfig,
    idx: int,
    topo: DepthTopologyName,
    tokenizer: Tokenizer,
) -> DepthWorldGroup:
    core_n = _topology_node_count(topo)
    panel = f"P{cfg.depth}_var_u{cfg.unrelated_clauses}"
    gen = _seeded_gen("var", cfg.split, cfg.template_name, cfg.depth, cfg.unrelated_clauses, cfg.seed, idx)
    na = _sample_items(
        _unified_nouns_for_split(cfg.split, cfg.lexicon_profile),
        core_n + 2 * cfg.unrelated_clauses,
        gen,
    )
    nb = list(na)
    nb[0], nb[1], nb[2] = na[1], na[2], na[0]
    nb[6 if cfg.depth == 1 else 7], nb[7 if cfg.depth == 1 else 8] = na[7 if cfg.depth == 1 else 8], na[6 if cfg.depth == 1 else 7]
    ca, sa, ka = _build_topology_edges(topo, na[:core_n])
    cb, sb, kb = _build_topology_edges(topo, nb[:core_n])
    eq = tuple(DepthEdge(na[core_n + 2 * k], na[core_n + 2 * k + 1], 0, is_chain=False) for k in range(cfg.unrelated_clauses))
    ords = (_perm_indices(9 + cfg.unrelated_clauses, gen), _perm_indices(9 + cfg.unrelated_clauses, gen))
    gid = f"{panel}_{cfg.split}_{cfg.template_name}_g{idx:04d}"
    specs = (
        _VariantBuildSpec(f"{gid}_v0", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, 9 + cfg.unrelated_clauses - cfg.depth, 0, (*ca, *eq), ords[0], frozenset(), sa[cfg.depth - 1], _foils_for_depth(ka, cfg.depth)[0], tuple(sorted(ka)), cfg.lexicon_profile),
        _VariantBuildSpec(f"{gid}_v1", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, 9 + cfg.unrelated_clauses - cfg.depth, 1, (*cb, *eq), ords[1], frozenset(), sb[cfg.depth - 1], _foils_for_depth(kb, cfg.depth)[0], tuple(sorted(ka)), cfg.lexicon_profile),
        _VariantBuildSpec(f"{gid}_v2", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, 9 + cfg.unrelated_clauses - cfg.depth, 2, (*_degree_preserving_swap(ca, cfg.depth), *eq), ords[0], frozenset(), sa[cfg.depth - 1], _foils_for_depth(ka, cfg.depth)[1], tuple(sorted(ka)), cfg.lexicon_profile),
        _VariantBuildSpec(f"{gid}_v3", gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, 9 + cfg.unrelated_clauses - cfg.depth, 3, (*_degree_preserving_swap(cb, cfg.depth), *eq), ords[1], frozenset(), sb[cfg.depth - 1], _foils_for_depth(kb, cfg.depth)[1], tuple(sorted(ka)), cfg.lexicon_profile),
    )
    return DepthWorldGroup(gid, panel, cfg.split, topo, cfg.template_name, cfg.depth, tuple(_render_depth_example(sp, tokenizer) for sp in specs))


def generate_variable_unrelated_suite(cfg: DepthSuiteConfig, tokenizer: Tokenizer) -> tuple[DepthWorldGroup, ...]:
    """Crossed panel appending `unrelated_clauses` disjoint `Q`-edges to the balanced 9-edge core."""
    if cfg.depth not in {1, 2, 3} or cfg.unrelated_clauses < 0 or cfg.num_groups < 1:
        raise ValueError(f"Invalid config: {cfg}")
    topo = SPLIT_TOPOLOGY[cfg.split]
    return tuple(_build_one_var_group(cfg, idx, topo, tokenizer) for idx in range(cfg.num_groups))


def generate_atomic_syntax_suite(
    split: DepthSplit,
    num_groups: int,
    tokenizer: Tokenizer,
    *,
    template_name: DepthTemplateName = "train_fixed",
    seed: int = 42,
    lexicon_profile: DepthLexiconProfile = "tinystories",
) -> tuple[DepthWorldGroup, ...]:
    """Generate direct 1-hop counterfactual atomic suite in `template_name` for transfer checks."""
    topo = SPLIT_TOPOLOGY[split]
    pool = _unified_nouns_for_split(split, lexicon_profile)
    groups: list[DepthWorldGroup] = []
    for idx in range(num_groups):
        gen = _seeded_gen("atomic", split, template_name, seed, idx)
        nodes = _sample_items(pool, 4, gen)
        e_orig = _build_atomic_edges(nodes)
        e_cf = _swap_atomic_edges(e_orig)
        order_t = _perm_indices(2, gen)
        gid = f"atomic_{split}_{template_name}_g{idx:04d}"
        cands = tuple(sorted((nodes[2], nodes[3])))
        specs = (
            _VariantBuildSpec(f"{gid}_v0", gid, "atomic", split, topo, template_name, 1, 0, 0, e_orig, order_t, frozenset(), nodes[0], nodes[3], cands, lexicon_profile),
            _VariantBuildSpec(f"{gid}_v1", gid, "atomic", split, topo, template_name, 1, 0, 1, e_orig, order_t, frozenset(), nodes[1], nodes[2], cands, lexicon_profile),
            _VariantBuildSpec(f"{gid}_v2", gid, "atomic", split, topo, template_name, 1, 0, 2, e_cf, order_t, frozenset(), nodes[0], nodes[2], cands, lexicon_profile),
            _VariantBuildSpec(f"{gid}_v3", gid, "atomic", split, topo, template_name, 1, 0, 3, e_cf, order_t, frozenset(), nodes[1], nodes[3], cands, lexicon_profile),
        )
        groups.append(
            DepthWorldGroup(gid, "atomic", split, topo, template_name, 1, tuple(_render_depth_example(sp, tokenizer) for sp in specs))
        )
    return tuple(groups)


def _break_required_path_edges(
    edges: tuple[DepthEdge, ...],
    req_path: tuple[str, ...],
    *,
    break_downstream: bool,
    step_offset: int,
) -> tuple[DepthEdge, ...]:
    """Break one edge on `req_path` (`R -> Q`) and flip one sink `Q -> R` to keep exact (6R, 3Q)."""
    path_edges = list(itertools.pairwise(req_path))
    if break_downstream and len(path_edges) > 1:
        target_pair = path_edges[1 + (step_offset % (len(path_edges) - 1))]
    else:
        target_pair = path_edges[0]
    q_indices = [i for i, e in enumerate(edges) if not e.is_chain]
    flip_q_idx = q_indices[step_offset % len(q_indices)]
    out: list[DepthEdge] = []
    for i, e in enumerate(edges):
        if e.is_chain and (e.head, e.tail) == target_pair:
            out.append(DepthEdge(e.head, e.tail, 0, is_chain=False))
        elif i == flip_q_idx:
            out.append(DepthEdge(e.head, e.tail, 99, is_chain=True))
        else:
            out.append(e)
    return tuple(out)


def _render_unanswerable_example(
    sp: _VariantBuildSpec,
    tokenizer: Tokenizer,
    *,
    break_downstream: bool,
    step_offset: int,
    expected_len: int,
) -> DepthExample:
    tmpl = get_depth_templates(sp.lexicon_profile)[sp.template_name]
    terminals = frozenset(sp.candidates)
    _, req_path = solve_unique_shortest_path(sp.edges, sp.queried_entity, terminals)
    broken = _break_required_path_edges(
        sp.edges, req_path, break_downstream=break_downstream, step_offset=step_offset
    )
    if _find_unique_path_or_none(broken, sp.queried_entity, terminals) is not None:
        raise ValueError(f"Unanswerable break still left a valid path for {sp.example_id}")
    clauses = tuple(
        _format_edge_clause(broken[e_idx], tmpl, modified=(pos in sp.mod_indices))
        for pos, e_idx in enumerate(sp.order)
    )
    context_text = " ".join(clauses)
    query_text = tmpl.query_fmt.format(x=sp.queried_entity)
    prompt = f"{context_text} {query_text}"
    cand_ids = verify_candidate_tokenization(tokenizer, prompt, sp.candidates)
    ctx_ids = tokenizer.encode(context_text).ids
    full_ids = tokenizer.encode(prompt).ids
    q_ids = tokenizer.encode(" " + query_text).ids
    if len(full_ids) != len(ctx_ids) + len(q_ids) or len(full_ids) != expected_len:
        raise ValueError(f"Unanswerable length/boundary mismatch on {sp.example_id}: got {len(full_ids)}")
    mode_tag = "down" if (break_downstream and sp.depth > 1) else "first"
    return DepthExample(
        example_id=f"{sp.example_id}_unans_{mode_tag}",
        group_id=sp.group_id,
        panel=f"U{sp.depth}_{mode_tag}",
        split=sp.split,
        topology=sp.topology,
        template_family=sp.template_name,
        depth=sp.depth,
        unrelated_clauses=sp.unrelated_clauses,
        variant_index=sp.variant_index,
        prompt=prompt,
        context_text=context_text,
        query_text=query_text,
        clauses=clauses,
        queried_entity=sp.queried_entity,
        correct_answer="",
        foil_answer="",
        candidates=sp.candidates,
        correct_token_id=0,
        foil_token_id=0,
        candidate_token_ids=cand_ids,
        token_ids=tuple(int(t) for t in full_ids),
        context_tokens=len(ctx_ids),
        query_tokens=len(q_ids),
        total_tokens=len(full_ids),
        num_clauses=len(clauses),
        edges=broken,
        required_path=(),
    )


def generate_unanswerable_depth_suite(
    cfg: DepthSuiteConfig,
    tokenizer: Tokenizer,
    *,
    break_mode: UnanswerableBreakMode = "mixed",
) -> tuple[DepthExample, ...]:
    """Generate path-broken unanswerable worlds preserving queried entity, 48/49/50 lengths, and (6R, 3Q)."""
    if cfg.depth not in {1, 2, 3}:
        raise ValueError(f"depth must be in {{1, 2, 3}}, got {cfg.depth}")
    if cfg.num_groups < 4 or cfg.num_groups % 4 != 0:
        raise ValueError(f"num_groups must be a positive multiple of 4, got {cfg.num_groups}")
    out: list[DepthExample] = []
    for idx in range(cfg.num_groups):
        gid = f"U{cfg.depth}_{cfg.split}_{cfg.template_name}_g{idx:04d}"
        gen = _seeded_gen("unans_eq", cfg.split, cfg.template_name, cfg.depth, cfg.seed, idx)
        specs, _topo, expected_len = _make_eq_specs(cfg, gid, idx, gen)
        sp = specs[0]
        use_down = (
            break_mode == "missing_downstream"
            or (break_mode == "mixed" and cfg.depth > 1 and (idx % 2 == 1))
        )
        out.append(
            _render_unanswerable_example(
                sp, tokenizer, break_downstream=use_down, step_offset=idx, expected_len=expected_len
            )
        )
    return tuple(out)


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


def _query_recency_and_freq_baselines(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> tuple[float, float, float]:
    prior: dict[str, Counter[str]] = {}
    for ex in train_examples:
        prior.setdefault(ex.queried_entity, Counter())[ex.correct_answer] += 1
    q_hits = r_hits = f_hits = 0.0
    for ex in dev_examples:
        counts = prior.get(ex.queried_entity, Counter())
        c_ok, c_bad = counts[ex.correct_answer], counts[ex.foil_answer]
        q_hits += 1.0 if c_ok > c_bad else (0.5 if c_ok == c_bad else 0.0)
        p_ok = ex.context_text.rfind(f" {ex.correct_answer}.")
        p_bad = ex.context_text.rfind(f" {ex.foil_answer}.")
        r_hits += 1.0 if p_ok > p_bad else (0.5 if p_ok == p_bad else 0.0)
        fin = Counter(cl.rstrip(".").split()[-1] for cl in ex.clauses)
        f_ok, f_bad = fin[ex.correct_answer], fin[ex.foil_answer]
        f_hits += 1.0 if f_ok > f_bad else (0.5 if f_ok == f_bad else 0.0)
    denom = float(len(dev_examples))
    return q_hits / denom, r_hits / denom, f_hits / denom


def _one_hop_rel_deep_probe(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> float:
    """Measure 1-hop `I[outdeg_R(dest_R(s)) > 0]` probe balanced accuracy on deep depths `{2, 3}`."""
    def _feat_and_y(exs: tuple[DepthExample, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        deep = [ex for ex in exs if ex.depth in {2, 3}]
        feats = torch.zeros((len(deep), 1), dtype=torch.float64)
        ys = torch.tensor([ex.depth - 2 for ex in deep], dtype=torch.long)
        for row, ex in enumerate(deep):
            q_verb = ex.query_text.split()[-1]
            parsed = [(cl.split()[1], cl.rstrip(".").split()[-2], cl.rstrip(".").split()[-1]) for cl in ex.clauses]
            dest = next((o for s, v, o in parsed if s == ex.queried_entity and v == q_verb), "")
            feats[(row, 0)] = 1.0 if any(s == dest and v == q_verb for s, v, _ in parsed) else 0.0
        return feats, ys

    x_tr, y_tr = _feat_and_y(train_examples)
    x_dv, y_dv = _feat_and_y(dev_examples)
    if x_tr.shape[0] == 0 or x_dv.shape[0] == 0:
        return 0.5
    return _fit_eval_ridge_probe(x_tr, y_tr, x_dv, y_dv)


def _is_121_histogram(hist: dict[int, int]) -> bool:
    if tuple(sorted(hist.keys())) != EQUALIZED_BPE_LENGTHS:
        return False
    c48, c49, c50 = hist[48], hist[49], hist[50]
    return c48 > 0 and c48 == c50 and c49 == 2 * c48


def _repeated_noun_count(ex: DepthExample) -> int:
    """Count distinct entity nouns occurring exactly twice in the rendered clauses."""
    counts = Counter(
        noun
        for cl in ex.clauses
        for noun in (cl.split()[1], cl.rstrip(".").split()[-1])
    )
    return sum(1 for c in counts.values() if c == 2)


def _repeated_noun_probe(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
    y_tr: torch.Tensor,
    y_dv: torch.Tensor,
) -> float:
    rep_vals = sorted({_repeated_noun_count(ex) for ex in (*train_examples, *dev_examples)})
    rep_idx = {v: i for i, v in enumerate(rep_vals)}
    tr_rep = torch.zeros((len(train_examples), len(rep_vals)), dtype=torch.float64)
    dv_rep = torch.zeros((len(dev_examples), len(rep_vals)), dtype=torch.float64)
    for r, ex in enumerate(train_examples):
        tr_rep[(r, rep_idx[_repeated_noun_count(ex)])] = 1.0
    for r, ex in enumerate(dev_examples):
        dv_rep[(r, rep_idx[_repeated_noun_count(ex)])] = 1.0
    return _fit_eval_ridge_probe(tr_rep, y_tr, dv_rep, y_dv)


def _score_all_depth_probes(
    train_examples: tuple[DepthExample, ...],
    dev_examples: tuple[DepthExample, ...],
) -> tuple[float, float, float, float, float]:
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
        _repeated_noun_probe(train_examples, dev_examples, y_tr, y_dv),
    )


def _clause_hist_by_depth(examples: tuple[DepthExample, ...]) -> dict[int, dict[int, int]]:
    out: dict[int, dict[int, int]] = {}
    for ex in examples:
        d_map = out.setdefault(ex.depth, {})
        d_map[ex.num_clauses] = d_map.get(ex.num_clauses, 0) + 1
    return {d: dict(sorted(m.items())) for d, m in sorted(out.items())}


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
    tr_ch = list(_clause_hist_by_depth(train_examples).values())
    dv_ch = list(_clause_hist_by_depth(dev_examples).values())
    c_hist_eq = all(h == tr_ch[0] for h in tr_ch) and all(h == dv_ch[0] for h in dv_ch)
    c_eq = len({ex.num_clauses for ex in (*train_examples, *dev_examples)}) == 1
    probes = _score_all_depth_probes(train_examples, dev_examples)
    deep_1hop_acc = _one_hop_rel_deep_probe(train_examples, dev_examples)
    ans_base = _query_recency_and_freq_baselines(train_examples, dev_examples)

    passed = (
        len_eq
        and q_eq
        and c_hist_eq
        and max(probes) <= SURFACE_DEPTH_GATE_MAX + 1e-12
        and abs(ans_base[2] - 0.5) <= 0.05
        and deep_1hop_acc <= 0.55
        and math.isfinite(probes[2])
    )
    return DepthSurfaceAudit(
        train_length_hist_by_depth=tr_hist,
        dev_length_hist_by_depth=dv_hist,
        length_histograms_equal=len_eq,
        query_lengths_equal=q_eq,
        clause_counts_equal=c_eq,
        exact_121_proportions=all(_is_121_histogram(h) for h in (*tr_vals, *dv_vals)),
        length_only_depth_acc=probes[0],
        query_only_depth_acc=probes[1],
        surface_feature_depth_acc=probes[2],
        dest_role_adversarial_depth_acc=probes[3],
        repeated_noun_depth_acc=probes[4],
        one_hop_rel_deep_depth_acc=deep_1hop_acc,
        query_only_answer_acc=ans_base[0],
        recency_answer_acc=ans_base[1],
        terminal_freq_answer_acc=ans_base[2],
        passed_surface_gate=passed,
    )


def _parse_sc_clauses(ex: DepthExample) -> list[tuple[str, str, str]]:
    return [(cl.split()[1], cl.rstrip(".").split()[-2], cl.rstrip(".").split()[-1]) for cl in ex.clauses]


def _sc_wl_node_colors(ex: DepthExample, *, rounds: int = 6) -> dict[str, int]:
    parsed = _parse_sc_clauses(ex)
    qv = ex.query_text.split()[-1]
    nodes = sorted({n for s, _v, o in parsed for n in (s, o)})
    in_r: dict[str, list[str]] = {n: [] for n in nodes}
    out_r: dict[str, list[str]] = {n: [] for n in nodes}
    in_q: dict[str, list[str]] = {n: [] for n in nodes}
    out_q: dict[str, list[str]] = {n: [] for n in nodes}
    for s, v, o in parsed:
        if v == qv:
            out_r[s].append(o)
            in_r[o].append(s)
        else:
            out_q[s].append(o)
            in_q[o].append(s)
    col: dict[str, int] = {
        n: hash((len(in_r[n]), len(out_r[n]), len(in_q[n]), len(out_q[n]))) for n in nodes
    }
    for _ in range(rounds):
        col = {
            n: hash(
                (
                    col[n],
                    tuple(sorted(col[u] for u in in_r[n])),
                    tuple(sorted(col[u] for u in out_r[n])),
                    tuple(sorted(col[u] for u in in_q[n])),
                    tuple(sorted(col[u] for u in out_q[n])),
                )
            )
            for n in nodes
        }
    return col


def _sc_topology_invariant(ex: DepthExample) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    parsed = _parse_sc_clauses(ex)
    qv = ex.query_text.split()[-1]
    nodes = {n for s, _v, o in parsed for n in (s, o)}
    q_edges = [(s, o) for s, v, o in parsed if v != qv]
    r_out = Counter(s for s, v, _o in parsed if v == qv)
    q_in_hist = tuple(sorted(Counter(o for _s, o in q_edges).values()))
    q_target_out_r = tuple(sorted(r_out[o] for _s, o in q_edges))
    return len(nodes), q_in_hist, q_target_out_r


def _sc_cat_depth_probe(
    tr_exs: Sequence[DepthExample],
    ev_exs: Sequence[DepthExample],
    feat_fn: Callable[[DepthExample], tuple[int, ...]],
) -> float:
    all_feats = sorted({feat_fn(ex) for ex in (*tr_exs, *ev_exs)})
    f_idx = {f: i for i, f in enumerate(all_feats)}
    x_tr = torch.zeros((len(tr_exs), len(all_feats)), dtype=torch.float64)
    x_ev = torch.zeros((len(ev_exs), len(all_feats)), dtype=torch.float64)
    for r, ex in enumerate(tr_exs):
        x_tr[(r, f_idx[feat_fn(ex)])] = 1.0
    for r, ex in enumerate(ev_exs):
        x_ev[(r, f_idx[feat_fn(ex)])] = 1.0
    y_tr = torch.tensor([ex.depth - 1 for ex in tr_exs], dtype=torch.long)
    y_ev = torch.tensor([ex.depth - 1 for ex in ev_exs], dtype=torch.long)
    return _fit_eval_ridge_probe(x_tr, y_tr, x_ev, y_ev)


def _sc_vec_depth_probe(
    tr_exs: Sequence[DepthExample],
    ev_exs: Sequence[DepthExample],
    vec_fn: Callable[[DepthExample], list[float]],
) -> float:
    x_tr = torch.tensor([vec_fn(ex) for ex in tr_exs], dtype=torch.float64)
    x_ev = torch.tensor([vec_fn(ex) for ex in ev_exs], dtype=torch.float64)
    y_tr = torch.tensor([ex.depth - 1 for ex in tr_exs], dtype=torch.long)
    y_ev = torch.tensor([ex.depth - 1 for ex in ev_exs], dtype=torch.long)
    return _fit_eval_ridge_probe(x_tr, y_tr, x_ev, y_ev)


def _sc_feat_in3(ex: DepthExample) -> tuple[int, ...]:
    inc = Counter(cl.rstrip(".").split()[-1] for cl in ex.clauses)
    return (sum(int(c == 3) for c in inc.values()),)


def _sc_feat_full_in_hist(ex: DepthExample) -> tuple[int, ...]:
    inc = Counter(cl.rstrip(".").split()[-1] for cl in ex.clauses)
    return tuple(sum(int(c == k) for c in inc.values()) for k in range(1, 7))


def _sc_feat_r_endpoint_pairs(ex: DepthExample) -> list[float]:
    parsed = _parse_sc_clauses(ex)
    r_verb = Counter(v for _s, v, _o in parsed).most_common(1)[0][0]
    rin = Counter(o for _s, v, o in parsed if v == r_verb)
    pairs = Counter((rin[s], rin[o]) for s, v, o in parsed if v == r_verb)
    return [float(pairs[(a, b)]) for a in range(6) for b in range(1, 6)]


def _sc_feat_q_subject_counts(ex: DepthExample) -> tuple[int, ...]:
    parsed = _parse_sc_clauses(ex)
    q_verb = Counter(v for _s, v, _o in parsed).most_common()[-1][0]
    inc = Counter(o for _s, _v, o in parsed)
    return tuple(sorted(inc[s] for s, v, _o in parsed if v == q_verb))


def _sc_feat_dest_role(ex: DepthExample) -> list[float]:
    return list(_queried_clause_role_counts(ex))


def _sc_feat_dest_role_cat(ex: DepthExample) -> tuple[int, ...]:
    return tuple(int(v) for v in _queried_clause_role_counts(ex))


def _sc_feat_repeated_subj(ex: DepthExample) -> tuple[int, ...]:
    pairs = [(cl.split()[1], cl.rstrip(".").split()[-1]) for cl in ex.clauses]
    dest = next((y for x, y in pairs if x == ex.queried_entity), "")
    fin = Counter(y for _x, y in pairs)
    return (sum(int(fin[x] > 0) for x, y in pairs if y == dest),)


def _sc_feat_joint_dest_q(ex: DepthExample) -> tuple[int, ...]:
    return (*_sc_feat_dest_role_cat(ex), *_sc_feat_q_subject_counts(ex))


def _sc_feat_joint_dest_r(ex: DepthExample) -> tuple[int, ...]:
    return (*_sc_feat_dest_role_cat(ex), *(int(v) for v in _sc_feat_r_endpoint_pairs(ex)))


def _sc_feat_first_pos(ex: DepthExample) -> list[float]:
    ctx_toks = ex.token_ids[: ex.context_tokens]
    q_tok = ex.token_ids[ex.context_tokens + 1]
    return [float(ctx_toks.index(q_tok))]


def _sc_wl_rq_bayes_acc(examples: Sequence[DepthExample], *, rounds: int = 6) -> float:
    """Compute exact Bayes-optimal query-blind accuracy using `rounds`-step `(R, Q)` WL refinement."""
    by_pair: dict[tuple[int, int], Counter[int]] = {}
    for ex in examples:
        col = _sc_wl_node_colors(ex, rounds=rounds)
        ca, cf = col[ex.correct_answer], col[ex.foil_answer]
        pair_key = (min(ca, cf), max(ca, cf))
        by_pair.setdefault(pair_key, Counter())[ca] += 1
    hits = sum(
        0.5 * sum(cnt.values()) if pair_key[0] == pair_key[1] else float(max(cnt.values()))
        for pair_key, cnt in by_pair.items()
    )
    return hits / float(len(examples))


def _score_sc_degree_rule(
    examples: Sequence[DepthExample],
    scorer: Callable[[list[tuple[str, str, str]], str, str], int],
) -> float:
    total = 0.0
    for ex in examples:
        q_verb = ex.query_text.split()[-1]
        parsed = _parse_sc_clauses(ex)
        va = scorer(parsed, q_verb, ex.correct_answer)
        vf = scorer(parsed, q_verb, ex.foil_answer)
        total += 1.0 if va > vf else (0.5 if va == vf else 0.0)
    return total / float(len(examples))


def _sc_rule_tf(parsed: list[tuple[str, str, str]], _qv: str, leaf: str) -> int:
    return sum(int(o == leaf) for _s, _v, o in parsed)


def _sc_rule_in2_all(parsed: list[tuple[str, str, str]], _qv: str, leaf: str) -> int:
    inc = Counter(o for _s, _v, o in parsed)
    return sum(int(o == leaf and inc[s] == 2) for s, _v, o in parsed)


def _sc_rule_in2_r(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    inc = Counter(o for _s, v, o in parsed if v == qv)
    return sum(int(o == leaf and v == qv and inc[s] == 2) for s, v, o in parsed)


def _sc_rule_in3_r(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    inc = Counter(o for _s, v, o in parsed if v == qv)
    return sum(int(o == leaf and v == qv and inc[s] == 3) for s, v, o in parsed)


def _sc_rule_sum_in_r(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    inc = Counter(o for _s, v, o in parsed if v == qv)
    return sum(inc[s] for s, v, o in parsed if o == leaf and v == qv)


def _sc_rule_max_in_all(parsed: list[tuple[str, str, str]], _qv: str, leaf: str) -> int:
    inc = Counter(o for _s, _v, o in parsed)
    return max((inc[s] for s, _v, o in parsed if o == leaf), default=0)


def _sc_rule_q_bridge(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin = Counter(o for _s, v, o in parsed if v == qv)
    return sum(
        int(
            v == qv
            and o == leaf
            and any(v2 != qv and y2 == s and rin[x2] >= 2 and rin[y2] >= 2 for x2, v2, y2 in parsed)
        )
        for s, v, o in parsed
    )


def _sc_r_weak_component(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> tuple[Counter[str], set[str]]:
    r_edges = [(s, o) for s, v, o in parsed if v == qv]
    rin = Counter(o for _s, o in r_edges)
    adj: dict[str, list[str]] = {}
    for s, o in r_edges:
        adj.setdefault(s, []).append(o)
        adj.setdefault(o, []).append(s)
    comp: set[str] = {leaf}
    queue = deque([leaf])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in comp:
                comp.add(nxt)
                queue.append(nxt)
    return rin, comp


def _sc_rule_in3_12hop(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin = Counter(o for _s, v, o in parsed if v == qv)
    return sum(
        int(rin[s] == 3) + sum(int(v2 == qv and y2 == s and rin[z] == 3) for z, v2, y2 in parsed)
        for s, v, o in parsed
        if v == qv and o == leaf
    )


def _sc_rule_comp_size(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    _rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return len(comp)


def _sc_rule_comp_minus_inc(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return len(comp) - rin[leaf]


def _sc_rule_comp_h3_ex(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return sum(int(n != leaf and rin[n] == 3) for n in comp)


def _sc_rule_comp_h3_inc(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return sum(int(rin[n] == 3) for n in comp)


def _sc_rule_comp_h1(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return sum(int(n != leaf and rin[n] == 1) for n in comp)


def _sc_rule_comp_h2(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return sum(int(n != leaf and rin[n] == 2) for n in comp)


def _sc_rule_comp_h4(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return sum(int(n != leaf and rin[n] == 4) for n in comp)


def _sc_rule_comp_h5(parsed: list[tuple[str, str, str]], qv: str, leaf: str) -> int:
    rin, comp = _sc_r_weak_component(parsed, qv, leaf)
    return sum(int(n != leaf and rin[n] == 5) for n in comp)


_SC_ALL_DEGREE_RULES: tuple[Callable[[list[tuple[str, str, str]], str, str], int], ...] = (
    _sc_rule_tf,
    _sc_rule_in2_all,
    _sc_rule_in2_r,
    _sc_rule_in3_r,
    _sc_rule_sum_in_r,
    _sc_rule_max_in_all,
    _sc_rule_q_bridge,
    _sc_rule_in3_12hop,
    _sc_rule_comp_size,
    _sc_rule_comp_minus_inc,
    _sc_rule_comp_h3_ex,
    _sc_rule_comp_h3_inc,
    _sc_rule_comp_h1,
    _sc_rule_comp_h2,
    _sc_rule_comp_h4,
    _sc_rule_comp_h5,
)


def _sc_degree_diff_matrix(examples: Sequence[DepthExample]) -> torch.Tensor:
    rows: list[list[float]] = []
    for ex in examples:
        qv = ex.query_text.split()[-1]
        parsed = _parse_sc_clauses(ex)
        rows.append(
            [
                float(fn(parsed, qv, ex.correct_answer) - fn(parsed, qv, ex.foil_answer))
                for fn in _SC_ALL_DEGREE_RULES
            ]
        )
    return torch.tensor(rows, dtype=torch.float64)


def _sc_score_linear_vec(scores: torch.Tensor) -> float:
    acc = float(((scores > 1e-9).to(torch.float64) + 0.5 * (scores.abs() <= 1e-9).to(torch.float64)).mean().item())
    return max(acc, 1.0 - acc)


def _sc_comp_hist_linear_acc(h_tr: torch.Tensor, h_ev: torch.Tensor) -> float:
    best_tr_score = -1.0
    best_w = torch.zeros(5, dtype=torch.float64)
    for w_tuple in itertools.product((-1.0, 0.0, 1.0), repeat=5):
        wt = torch.tensor(w_tuple, dtype=torch.float64)
        sc = h_tr @ wt
        acc = float(((sc > 1e-9).to(torch.float64) + 0.5 * (sc.abs() <= 1e-9).to(torch.float64)).mean().item())
        if acc > best_tr_score:
            best_tr_score = acc
            best_w = wt
    return _sc_score_linear_vec(h_ev @ best_w)


def _sc_train_selected_linear_baselines(
    train_deep: Sequence[DepthExample],
    eval_deep: Sequence[DepthExample],
) -> tuple[float, float]:
    """Fit train-selected 16-feature ridge AND `{-1, 0, 1}^5` component-histogram linear baselines."""
    x_tr = _sc_degree_diff_matrix(train_deep)
    x_ev = _sc_degree_diff_matrix(eval_deep)
    x_sym = torch.cat((x_tr, -x_tr), dim=0)
    y_sym = torch.cat(
        (torch.ones(x_tr.shape[0], dtype=torch.float64), -torch.ones(x_tr.shape[0], dtype=torch.float64)),
        dim=0,
    )
    eye = torch.eye(x_tr.shape[1], dtype=torch.float64) * 1e-4
    solve_fn = cast("Callable[[torch.Tensor, torch.Tensor], torch.Tensor]", torch.linalg.solve)
    w_ridge = solve_fn(x_sym.T @ x_sym + eye, x_sym.T @ y_sym)
    h_idx = (12, 13, 10, 14, 15)
    return _sc_score_linear_vec(x_ev @ w_ridge), _sc_comp_hist_linear_acc(x_tr[:, h_idx], x_ev[:, h_idx])


def _score_sc_degree_suite(
    orig_deep: Sequence[DepthExample],
    cf_deep: Sequence[DepthExample],
    train_deep: Sequence[DepthExample],
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    all_deep = [*orig_deep, *cf_deep]
    indiv_worst = max(
        max(sc, 1.0 - sc)
        for fn in _SC_ALL_DEGREE_RULES
        for sc in (_score_sc_degree_rule(all_deep, fn),)
    )
    ridge_lin_acc, comp_lin_acc = _sc_train_selected_linear_baselines(train_deep, all_deep)
    return (
        _score_sc_degree_rule(orig_deep, _sc_rule_tf),
        _score_sc_degree_rule(cf_deep, _sc_rule_tf),
        _score_sc_degree_rule(cf_deep, _sc_rule_in2_all),
        _score_sc_degree_rule(cf_deep, _sc_rule_in2_r),
        _score_sc_degree_rule(cf_deep, _sc_rule_q_bridge),
        _score_sc_degree_rule(all_deep, _sc_rule_in3_12hop),
        _score_sc_degree_rule(all_deep, _sc_rule_comp_size),
        ridge_lin_acc,
        comp_lin_acc,
        _sc_wl_rq_bayes_acc(cf_deep),
        _sc_wl_rq_bayes_acc(all_deep),
        max(indiv_worst, ridge_lin_acc, comp_lin_acc),
    )


def _sc_depth_probes(
    fit_groups: tuple[SCMultiGroup, ...],
    groups: tuple[SCMultiGroup, ...],
) -> tuple[tuple[float, ...], float, float, tuple[float, float, float, bool]]:
    orig_all = tuple(ex for g in groups for ex in g.orig_examples)
    cf_all = tuple(ex for g in groups for ex in g.cf_examples)
    all_exs = (*orig_all, *cf_all)
    tr_orig = tuple(ex for g in fit_groups for ex in g.orig_examples)
    tr_cf = tuple(ex for g in fit_groups for ex in g.cf_examples)
    tr_all = (*tr_orig, *tr_cf)
    tr_deep = tuple(ex for ex in tr_all if ex.depth in {2, 3})
    ev_deep = tuple(ex for ex in all_exs if ex.depth in {2, 3})
    three_class = (
        _sc_vec_depth_probe(tr_orig, orig_all, _sc_feat_dest_role),
        _sc_vec_depth_probe(tr_cf, cf_all, _sc_feat_dest_role),
        _sc_cat_depth_probe(tr_orig, orig_all, _sc_feat_dest_role_cat),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_dest_role_cat),
        _sc_cat_depth_probe(tr_orig, orig_all, _sc_feat_repeated_subj),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_repeated_subj),
        _sc_cat_depth_probe(tr_orig, orig_all, _sc_feat_joint_dest_q),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_joint_dest_q),
        _sc_cat_depth_probe(tr_orig, orig_all, _sc_feat_joint_dest_r),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_joint_dest_r),
        _sc_vec_depth_probe(tr_orig, orig_all, _sc_feat_first_pos),
        _sc_vec_depth_probe(tr_cf, cf_all, _sc_feat_first_pos),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_in3),
        _sc_cat_depth_probe(tr_all, all_exs, _sc_feat_in3),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_full_in_hist),
        _sc_cat_depth_probe(tr_all, all_exs, _sc_feat_full_in_hist),
        _sc_vec_depth_probe(tr_cf, cf_all, _sc_feat_r_endpoint_pairs),
        _sc_vec_depth_probe(tr_all, all_exs, _sc_feat_r_endpoint_pairs),
        _sc_cat_depth_probe(tr_cf, cf_all, _sc_feat_q_subject_counts),
        _sc_cat_depth_probe(tr_all, all_exs, _sc_feat_q_subject_counts),
    )
    deep_rep = _sc_cat_depth_probe(tr_deep, ev_deep, _sc_feat_repeated_subj)
    deep_jr = _sc_cat_depth_probe(tr_deep, ev_deep, _sc_feat_joint_dest_r)
    surf_o = audit_depth_surface_shortcuts(tr_orig, orig_all)
    surf_c = audit_depth_surface_shortcuts(tr_cf, cf_all)
    surf_a = audit_depth_surface_shortcuts(tr_all, all_exs)
    surf_tuple = (
        surf_o.surface_feature_depth_acc,
        surf_c.surface_feature_depth_acc,
        surf_a.surface_feature_depth_acc,
        surf_o.passed_surface_gate and surf_c.passed_surface_gate and surf_a.passed_surface_gate,
    )
    return three_class, deep_rep, deep_jr, surf_tuple


def _sc_cf_graph_distributions_equal(groups: tuple[SCMultiGroup, ...]) -> bool:
    by_d: dict[int, Counter[tuple[int, ...]]] = {1: Counter(), 2: Counter(), 3: Counter()}
    for grp in groups:
        for ex in grp.cf_examples:
            by_d[ex.depth][tuple(sorted(_sc_wl_node_colors(ex, rounds=6).values()))] += 1
    return by_d[1] == by_d[2] == by_d[3]


def audit_sc_multi_counterfactuals(
    groups: tuple[SCMultiGroup, ...],
    *,
    train_groups: tuple[SCMultiGroup, ...] | None = None,
) -> SCMultiAudit:
    """Audit `SC_multi` against graph-dist, full-surface, positional, joint, degree, and WL shortcuts."""
    if not groups:
        raise ValueError("groups must be non-empty")
    orig_deep = [ex for g in groups for ex in g.orig_examples if ex.depth in {2, 3}]
    cf_deep = [ex for g in groups for ex in g.cf_examples if ex.depth in {2, 3}]
    max_toks = max(ex.total_tokens for g in groups for ex in (*g.orig_examples, *g.cf_examples))
    cf_dist_eq = _sc_cf_graph_distributions_equal(groups)
    fit_groups = groups if train_groups is None else train_groups
    train_deep = [ex for g in fit_groups for ex in (*g.orig_examples, *g.cf_examples) if ex.depth in {2, 3}]
    probes, deep_rep, deep_jr, surf = _sc_depth_probes(fit_groups, groups)
    cross_split = fit_groups[0].split != groups[0].split
    unique_in2_n = sum(
        int(sum(int(c == 2) for c in Counter(o for _s, _v, o in _parse_sc_clauses(ex)).values()) == 1)
        for ex in cf_deep
    )
    deg = _score_sc_degree_suite(orig_deep, cf_deep, train_deep)
    passed = (
        max_toks <= 128
        and cf_dist_eq
        and max(probes) <= SURFACE_DEPTH_GATE_MAX + 1e-12
        and (surf[3] or not cross_split)
        and max(deep_rep, deep_jr) <= 0.55 + 1e-12
        and abs(deg[4] - 0.5) <= 1e-6
        and unique_in2_n == 0
        and abs(deg[0] - 0.5) <= 1e-6
        and abs(deg[1] - 0.5) <= 1e-6
        and abs(deg[2] - 0.5) <= 1e-6
        and abs(deg[3] - 0.5) <= 1e-6
        and max(deg[5], 1.0 - deg[5]) <= 0.65
        and max(deg[6], 1.0 - deg[6]) <= 0.65
        and deg[7] <= 0.65
        and deg[8] <= 0.65
        and deg[9] <= 0.75 + 1e-6
        and deg[10] <= 0.75 + 1e-6
        and deg[11] <= 0.65
    )
    return SCMultiAudit(
        num_groups=len(groups),
        max_total_tokens=max_toks,
        topology_invariant=_sc_topology_invariant(groups[0].orig_examples[0]),
        cf_graph_distributions_equal=cf_dist_eq,
        orig_dest_role_depth_probe_acc=probes[0],
        cf_dest_role_depth_probe_acc=probes[1],
        orig_dest_role_cat_depth_probe_acc=probes[2],
        cf_dest_role_cat_depth_probe_acc=probes[3],
        orig_repeated_subj_depth_probe_acc=probes[4],
        cf_repeated_subj_depth_probe_acc=probes[5],
        orig_joint_dest_q_depth_probe_acc=probes[6],
        cf_joint_dest_q_depth_probe_acc=probes[7],
        orig_joint_dest_r_depth_probe_acc=probes[8],
        cf_joint_dest_r_depth_probe_acc=probes[9],
        orig_first_pos_depth_probe_acc=probes[10],
        cf_first_pos_depth_probe_acc=probes[11],
        orig_full_surface_depth_probe_acc=surf[0],
        cf_full_surface_depth_probe_acc=surf[1],
        combined_full_surface_depth_probe_acc=surf[2],
        full_surface_gate_passed=surf[3],
        deep_pair_repeated_subj_acc=deep_rep,
        deep_pair_joint_dest_r_acc=deep_jr,
        cf_in3_depth_probe_acc=probes[12],
        combined_in3_depth_probe_acc=probes[13],
        cf_full_in_hist_depth_probe_acc=probes[14],
        combined_full_in_hist_depth_probe_acc=probes[15],
        cf_r_endpoint_pairs_depth_probe_acc=probes[16],
        combined_r_endpoint_pairs_depth_probe_acc=probes[17],
        cf_q_subject_counts_depth_probe_acc=probes[18],
        combined_q_subject_counts_depth_probe_acc=probes[19],
        cf_deep_q_bridge_acc=deg[4],
        cf_deep_unique_in2_count=unique_in2_n,
        orig_terminal_freq_acc=deg[0],
        cf_deep_terminal_freq_acc=deg[1],
        cf_deep_in2_all_acc=deg[2],
        cf_deep_in2_r_acc=deg[3],
        all_deep_in3_12hop_acc=deg[5],
        all_deep_comp_size_acc=deg[6],
        all_deep_linear_degree_acc=deg[7],
        all_deep_comp_hist_lin_acc=deg[8],
        cf_deep_wl_inf_bayes_acc=deg[9],
        all_deep_wl_inf_bayes_acc=deg[10],
        all_deep_worst_degree_acc=deg[11],
        passed_sc_multi_gate=passed,
    )
