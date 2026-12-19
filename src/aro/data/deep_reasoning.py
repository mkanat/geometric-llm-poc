"""Public suite builder and grammatical English renderer for ARO Deep Reasoning Evaluation v1.

Converts typed semantic `WorldGroup`s (`deep_reasoning_worlds.py`) into verified, BPE-clean,
span-annotated `CounterfactualGroup`s across all six families:
  - Family A (`atomic`): Direct color, possession, containment, location, and action bindings
  - Family B (`long_retrieval`): BABILong/RULER-style long-context retrieval (`L=64..1024`,
    `K=2..16`, fixed-distance vs. fixed-length sweeps, with or without clean `val.bin` background)
  - Family C (`compositional_joins`): Multi-edge joins (`P=1..4`, `K=2,4`) with intermediate-edge
    counterfactuals and per-edge constituent atomic queries
  - Family D (`state_updates`): Sequential state updates (`U=0,1,2,4,8`) covering explicit
    reassignment, explicit/pronoun ownership transfer, and composed state tracking
  - Family E (`recursive_syntax`): Center-embedded object-relative clauses (`D=0..4`) with
    PP, flat, and right-branching controls plus repeated-verb stress tests
  - Family F (`distributed_composition`): Multi-edge joins embedded inside real `val.bin` prose
    under `clustered`, `distributed`, and `reverse_ordered` supporting-fact placements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from aro.data.deep_reasoning_background import (
    BackgroundRequest,
    build_clean_background,
)
from aro.data.deep_reasoning_oracle import (
    CounterfactualGroup,
    RenderedExample,
    evaluate_heuristic_baselines,
    validate_counterfactual_group,
)
from aro.data.deep_reasoning_templates import (
    select_templates,
    single_space_token_id,
    verify_candidate_tokenization,
)
from aro.data.deep_reasoning_worlds import (
    WorldGenConfig,
    generate_world_groups,
)

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.deep_reasoning_background import (
        BackgroundExcerpt,
        BackgroundSource,
        StoryDocument,
    )
    from aro.data.deep_reasoning_oracle import HeuristicBaselineReport
    from aro.data.deep_reasoning_templates import GeneralizationSplit, PoolSplit
    from aro.data.deep_reasoning_worlds import (
        FactPlacement,
        FamilyName,
        OrderedEvent,
        RelationEdge,
        World,
        WorldGroup,
    )

# Families B/F only: `none` renders the bare facts; `unrelated_narrative` embeds them in clean background
# prose that never mentions any world entity or candidate answer.
type DistractorMode = Literal["none", "unrelated_narrative"]
_BACKGROUND_FAMILIES: frozenset[str] = frozenset({"long_retrieval", "distributed_composition"})


@dataclass(frozen=True, slots=True)
class DeepSuiteConfig:
    """Configuration for building one validated ARO Deep Reasoning v1 evaluation suite."""

    family: FamilyName
    split: GeneralizationSplit = "template_transfer"
    pool_split: PoolSplit = "test"
    num_groups: int = 32
    difficulty: int = 2
    num_paths: int = 2
    target_length: int = 128
    seed: int = 42
    variant: str = "default"
    repeated_verbs: bool = False
    background_source: BackgroundSource = "neutral_synthetic"
    distractor_mode: DistractorMode = "unrelated_narrative"
    relevant_pos_frac: float = 0.5
    fact_placement: FactPlacement = "clustered"
    template_index: int = 0


@dataclass(frozen=True, slots=True)
class DeepReasoningSuite:
    """One verified, deterministic evaluation suite with heuristic audit report."""

    suite_name: str
    config: DeepSuiteConfig
    groups: tuple[CounterfactualGroup, ...]
    heuristics: HeuristicBaselineReport


def _meta_dict(world: World) -> dict[str, str]:
    return dict(world.metadata)


def _render_edge(edge: RelationEdge, split: GeneralizationSplit, tmpl_idx: int) -> str:
    tmpls = select_templates(edge.relation, split)
    tmpl = tmpls[tmpl_idx % len(tmpls)]
    return tmpl.fact_fmt.format(head=edge.head, tail=edge.tail, verb=edge.verb)


def _render_direct_query(world: World, tmpl_idx: int) -> str:
    q = world.query
    tmpls = select_templates(q.relation_chain[0], world.split)
    tmpl = tmpls[tmpl_idx % len(tmpls)]
    if q.direction == "forward":
        return tmpl.fwd_query_fmt.format(head=q.start_entity, tail=q.start_entity, verb=q.verb)
    return tmpl.inv_query_fmt.format(head=q.start_entity, tail=q.start_entity, verb=q.verb)


def _render_join_query(world: World, tmpl_idx: int) -> str:
    q = world.query
    if len(q.relation_chain) == 1:
        return _render_direct_query(world, tmpl_idx)
    last_rel = q.relation_chain[-1]
    if q.direction == "inverse":
        return f"Who ended up with the {q.start_entity} thing?"
    if last_rel == "color":
        variants = (
            f"What color was the thing connected to {q.start_entity}? It was",
            f"Following {q.start_entity}'s item, the final color was",
        )
        return variants[tmpl_idx % len(variants)]
    variants = (
        f"Where did the {q.start_entity} end up? In the",
        f"The final place holding the {q.start_entity} was the",
    )
    return variants[tmpl_idx % len(variants)]


def _render_event(ev: OrderedEvent) -> str:
    if ev.event_kind == "noop":
        return f"{ev.actor} smiled and looked toward the {ev.target}."
    if ev.event_kind == "assign":
        if ev.actor == ev.target:
            return f"First, {ev.actor} held the {ev.item}."
        if ev.actor == "given":
            return f"The {ev.item} was given to {ev.target}."
        return f"The {ev.item} was painted {ev.target}."
    if ev.use_pronoun:
        return f"{ev.actor} passed it to {ev.target}."
    return f"{ev.actor} passed the {ev.item} to {ev.target}."


def _render_state_query(world: World, tmpl_idx: int) -> str:
    q = world.query
    if q.query_kind == "state_value":
        qs = (f"In the end, the {q.start_entity} was", f"At the end, what color was the {q.start_entity}? It was")
        return qs[tmpl_idx % len(qs)]
    if q.query_kind == "state_owner":
        qs = (f"In the end, who held the {q.start_entity}?", f"At the end, the {q.start_entity} was held by")
        return qs[tmpl_idx % len(qs)]
    qs = (
        f"Where was the person holding the {q.start_entity}? In the",
        f"The final owner of the {q.start_entity} stayed in the",
    )
    return qs[tmpl_idx % len(qs)]


def _render_one_syntax_stack(
    ents: tuple[str, ...],
    verbs: tuple[str, ...],
    ctrl: str,
    loc: str,
    prep: str,
) -> str:
    depth = len(verbs) - 1
    if ctrl == "pp_control":
        return f"The {ents[0]} {prep} the {loc} {verbs[0]} the {ents[-1]}."
    if ctrl == "flat_control":
        parts = [f"The {ents[0]} {verbs[0]} the {ents[-1]}."]
        for lvl in range(1, depth + 1):
            parts.append(f"The {ents[lvl]} {verbs[lvl]} the {ents[lvl - 1]}.")
        return " ".join(parts)
    if ctrl == "right_branching":
        parts = [f"The {ents[0]} {verbs[0]} the {ents[-1]}"]
        for lvl in range(1, depth + 1):
            parts.append(f"while the {ents[lvl]} {verbs[lvl]} the {ents[lvl - 1]}")
        return " ".join(parts) + "."
    # Canonical center-embedded object-relative stack:
    # "The n0 that the n1 that the n2 v2 v1 v0 the n3."
    if depth == 0:
        return f"The {ents[0]} {verbs[0]} the {ents[1]}."
    head_chain = [f"The {ents[0]}"]
    for lvl in range(1, depth + 1):
        head_chain.append(f"that the {ents[lvl]}")
    verb_tail = [verbs[lvl] for lvl in range(depth, -1, -1)]
    return " ".join([*head_chain, *verb_tail, f"the {ents[-1]}."])


def _render_syntax_clauses(world: World) -> list[tuple[str, bool, bool]]:
    meta = _meta_dict(world)
    ctrl = meta["syntax_control"]
    s0 = tuple(meta["stack0"].split(","))
    s1 = tuple(meta["stack1"].split(","))
    verbs = tuple(meta["verbs"].split(","))
    locs = tuple(meta["locs"].split(","))
    prep = meta["prep"]
    target_stack = 0 if world.supporting_edges[0].startswith("g0_") else 1
    c0 = _render_one_syntax_stack(s0, verbs, ctrl, locs[0], prep)
    c1 = _render_one_syntax_stack(s1, verbs, ctrl, locs[1], prep)
    return [(c0, target_stack == 0, False), (c1, target_stack == 1, False)]


def _render_world_clauses(world: World, tmpl_idx: int) -> tuple[list[tuple[str, bool, bool]], str]:
    """Return `(tagged_clauses, query_text)` where each clause is `(text, is_support, is_intermediate)`."""
    if world.family == "recursive_syntax":
        return _render_syntax_clauses(world), _render_direct_query(world, tmpl_idx)
    if world.family == "state_updates":
        supp = set(world.supporting_edges)
        clauses: list[tuple[str, bool, bool]] = []
        for edge in world.relations:
            is_s = edge.head in world.required_path and edge.tail in world.required_path
            clauses.append((_render_edge(edge, world.split, tmpl_idx), is_s, False))
        for ev in world.ordered_events:
            eid = f"ev_{ev.step}"
            is_s = eid in supp
            is_inter = is_s and ev.step < max(e.step for e in world.ordered_events if f"ev_{e.step}" in supp)
            clauses.append((_render_event(ev), is_s, is_inter))
        return clauses, _render_state_query(world, tmpl_idx)
    supp = set(world.supporting_edges)
    inter_ids: set[str] = set(world.supporting_edges[1:-1]) if len(world.supporting_edges) >= 3 else set()
    clauses = [
        (_render_edge(e, world.split, tmpl_idx), e.edge_id in supp, e.edge_id in inter_ids)
        for e in world.relations
    ]
    q_txt = _render_join_query(world, tmpl_idx) if world.query.query_kind == "path_join" else _render_direct_query(world, tmpl_idx)
    return clauses, q_txt


def _assemble_with_spans(
    chunks: list[tuple[str, str]],
    question_text: str,
    tokenizer: Tokenizer,
) -> tuple[str, int, int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Join `(text, role)` chunks + `question_text` and compute exact BPE token spans."""
    non_empty = [(txt.strip(), role) for txt, role in chunks if txt.strip()]
    support_spans: list[tuple[int, int]] = []
    inter_spans: list[tuple[int, int]] = []
    dist_spans: list[tuple[int, int]] = []
    prefix_parts: list[str] = []
    cur_len = 0
    for txt, role in non_empty:
        prefix_parts.append(txt)
        new_len = len(tokenizer.encode(" ".join(prefix_parts)).ids)
        span = (cur_len, new_len)
        if role == "support":
            support_spans.append(span)
        elif role == "intermediate":
            support_spans.append(span)
            inter_spans.append(span)
        elif role == "distractor":
            dist_spans.append(span)
        cur_len = new_len
    facts_str = " ".join(prefix_parts)
    prompt = f"{facts_str} {question_text}" if facts_str else question_text
    total_len = len(tokenizer.encode(prompt).ids)
    return prompt, cur_len, total_len, tuple(support_spans), tuple(inter_spans), tuple(dist_spans)


@dataclass(frozen=True, slots=True)
class _RenderContext:
    cfg: DeepSuiteConfig
    tokenizer: Tokenizer
    val_docs: tuple[StoryDocument, ...]


def _insert_background_chunks(
    clauses: list[tuple[str, bool, bool]],
    world: World,
    rctx: _RenderContext,
    cursor: int,
) -> tuple[list[tuple[str, str]], BackgroundExcerpt | None]:
    """Embed `clauses` inside clean background text according to `rctx.cfg` (Families B and F)."""
    cfg = rctx.cfg
    tagged: list[tuple[str, str]] = [
        (txt, "intermediate" if is_i else ("support" if is_s else "distractor"))
        for txt, is_s, is_i in clauses
    ]
    if cfg.family not in _BACKGROUND_FAMILIES:
        return tagged, None
    if cfg.distractor_mode == "none":
        if cfg.family == "distributed_composition" and cfg.fact_placement != "clustered":
            raise ValueError(f"fact_placement={cfg.fact_placement!r} needs background; distractor_mode='none' has none")
        return tagged, None

    if cfg.family == "distributed_composition" and cfg.fact_placement == "reverse_ordered":
        tagged.reverse()

    base_text = " ".join(t for t, _ in tagged)
    base_toks = len(rctx.tokenizer.encode(base_text).ids)
    need_bg = max(0, cfg.target_length - base_toks - 18)
    forb = frozenset((*world.entities, *world.candidate_answers))

    bg = build_clean_background(
        BackgroundRequest(cfg.background_source, cfg.pool_split, need_bg, forb, cursor),
        rctx.tokenizer,
        val_docs=rctx.val_docs,
    )
    bg_sents = [s.strip() for s in bg.text.split(". ") if s.strip()]
    bg_sents = [s if s.endswith((".", "!", "?")) else s + "." for s in bg_sents]
    distributed = cfg.family == "distributed_composition" and cfg.fact_placement == "distributed"
    if distributed and len(bg_sents) < len(tagged):
        msg = f"fact_placement='distributed' needs >= {len(tagged)} background sentences for {world.world_id}"
        raise ValueError(f"{msg}, got {len(bg_sents)}; raise target_length (now {cfg.target_length})")
    if not bg.text:
        return tagged, bg
    if distributed:
        step = max(1, len(bg_sents) // (len(tagged) + 1))
        merged: list[tuple[str, str]] = []
        bg_i = 0
        for cl in tagged:
            merged.extend((s, "bg") for s in bg_sents[bg_i : bg_i + step])
            bg_i += step
            merged.append(cl)
        merged.extend((s, "bg") for s in bg_sents[bg_i:])
        return merged, bg

    split_at = round(max(0.0, min(1.0, cfg.relevant_pos_frac)) * float(len(bg_sents)))
    before = [(s, "bg") for s in bg_sents[:split_at]]
    after = [(s, "bg") for s in bg_sents[split_at:]]
    return [*before, *tagged, *after], bg


def _render_single_world(world: World, rctx: _RenderContext, cursor: int) -> RenderedExample:
    clauses, q_txt = _render_world_clauses(world, rctx.cfg.template_index)
    chunks, bg = _insert_background_chunks(clauses, world, rctx, cursor)
    prompt, f_toks, t_toks, s_spans, i_spans, d_spans = _assemble_with_spans(chunks, q_txt, rctx.tokenizer)
    cand_ids = verify_candidate_tokenization(rctx.tokenizer, prompt, world.candidate_answers)
    return RenderedExample(
        example_id=world.world_id,
        world=world,
        prompt=prompt,
        question_text=q_txt,
        fact_prefix_tokens=f_toks,
        total_tokens=t_toks,
        correct_token_id=single_space_token_id(rctx.tokenizer, world.correct_answer),
        foil_token_id=single_space_token_id(rctx.tokenizer, world.foil_answer),
        candidate_token_ids=cand_ids,
        supporting_token_spans=s_spans,
        intermediate_token_spans=i_spans,
        distractor_token_spans=d_spans,
        background=bg,
    )


def render_world_group(
    group: WorldGroup,
    cfg: DeepSuiteConfig,
    tokenizer: Tokenizer,
    *,
    val_docs: tuple[StoryDocument, ...] = (),
    cursor: int = 0,
) -> CounterfactualGroup:
    """Render and validate one semantic `WorldGroup` + its constituent atomic worlds."""
    rctx = _RenderContext(cfg=cfg, tokenizer=tokenizer, val_docs=val_docs)
    rendered = tuple(_render_single_world(w, rctx, cursor) for w in group.variations)
    const_cfg = DeepSuiteConfig(
        family="atomic",
        split=cfg.split,
        pool_split=cfg.pool_split,
        template_index=cfg.template_index,
    )
    const_rctx = _RenderContext(cfg=const_cfg, tokenizer=tokenizer, val_docs=())
    rendered_const = tuple(_render_single_world(w, const_rctx, 0) for w in group.constituent_worlds)
    cg = CounterfactualGroup(
        group_id=group.group_id,
        family=group.family,
        split=group.split,
        difficulty=group.difficulty,
        counterfactual_kind=group.counterfactual_kind,
        examples=rendered,
        constituent_examples=rendered_const,
    )
    validate_counterfactual_group(cg, tokenizer)
    return cg


def build_deep_reasoning_suite(
    cfg: DeepSuiteConfig,
    tokenizer: Tokenizer,
    *,
    val_docs: tuple[StoryDocument, ...] = (),
) -> DeepReasoningSuite:
    """Build, validate, and heuristic-audit a complete ARO Deep Reasoning v1 suite."""
    wcfg = WorldGenConfig(
        family=cfg.family,
        split=cfg.split,
        pool_split=cfg.pool_split,
        num_groups=cfg.num_groups,
        difficulty=cfg.difficulty,
        num_paths=cfg.num_paths,
        seed=cfg.seed,
        variant=cfg.variant,
        repeated_verbs=cfg.repeated_verbs,
    )
    world_groups = generate_world_groups(wcfg)
    rendered_groups = tuple(
        render_world_group(wg, cfg, tokenizer, val_docs=val_docs, cursor=idx * 7)
        for idx, wg in enumerate(world_groups)
    )
    heuristics = evaluate_heuristic_baselines(rendered_groups)
    name = f"{cfg.family}_{cfg.variant}_d{cfg.difficulty}_k{cfg.num_paths}_L{cfg.target_length}_{cfg.split}"
    if cfg.family in _BACKGROUND_FAMILIES:
        name += f"_{cfg.distractor_mode}"
    if cfg.family == "distributed_composition":
        name += f"_{cfg.fact_placement}"
    return DeepReasoningSuite(suite_name=name, config=cfg, groups=rendered_groups, heuristics=heuristics)
