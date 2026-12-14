"""Phase 3 Step 4 factorialized local-binding and chronological-overwrite benchmark generator.

Implements the pre-registered Step 4 protocol in `src/aro/PHASE3.md`:
  - Strict pairwise token-ID disjointness certification across `STEP23 / TRAIN / DEV / TEST`
    for `possession`, and explicit block certification for `color` (fewer than 8 strictly unseen
    single-token colors exist outside `STEP23_SEEN_COLORS` for 4-candidate DEV+TEST panels).
  - Crossed factorial design over surface direction (`fwd`, `rev`), exact measured BPE argument
    offset `{3, 4, 5, 6}`, write depth `{1, 2, 3, 4}`, exact unrelated-object write count `{2, 4}`,
    lexical split (`train`, `dev`, `test`), and syntax split (`familiar`, `novel`) with
    counterbalanced carriers of identical clause length `offset + 3`.
  - Uniformly varied trailing-write lag `t_trail in {0, 1, 2}` strictly independent of ending type
    (`non_updating_mention`, `mention_then_distractor`, `distractor_ending`) and matched across
    depths 1-4 (including depth-1 object-swap controls with exact 2 or 4 unrelated writes), plus
    multi-write distractor objects so neither query-blind positional rules nor object-count
    shortcuts can identify the queried object without reading the question.
  - Independent symbolic last-write interpreter + exact BPE offset/boundary verification + all 5
    pre-registered shortcut baselines plus an adversarial query-blind positional oracle.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from aro.data.deep_reasoning_templates import (
    DEV_OBJECTS,
    DEV_PEOPLE,
    STEP23_ALL_SEEN_WORDS,
    STEP23_SEEN_COLORS,
    STEP23_SEEN_NAMES,
    STEP23_SEEN_OBJECTS,
    TEST_OBJECTS,
    TEST_PEOPLE,
    single_space_token_id,
    verify_candidate_tokenization,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tokenizers import Tokenizer

type OverwriteSplit = Literal["train", "dev", "test"]
type OverwriteTemplateFamily = Literal["familiar", "novel"]
type OverwriteDirection = Literal["fwd", "rev"]
type EventKind = Literal["write", "mention"]
type EndingKind = Literal["non_updating_mention", "mention_then_distractor", "distractor_ending"]

SCENE_OPENER: str = "Here is the list."
SUPPORTED_OFFSETS: tuple[int, ...] = (3, 4, 5, 6)
SUPPORTED_WRITE_DEPTHS: tuple[int, ...] = (1, 2, 3, 4)
SUPPORTED_DISTRACTORS: tuple[int, ...] = (2, 4)
TRAILING_LAG_SUPPORT: tuple[int, int, int] = (0, 1, 2)
STRICTLY_UNSEEN_BASIC_COLORS: tuple[str, ...] = ("cream", "gray", "gold", "peach", "lime", "olive")

_ENDING_CYCLE: tuple[EndingKind, ...] = (
    "non_updating_mention",
    "mention_then_distractor",
    "non_updating_mention",
    "distractor_ending",
)

_WRITE_TEMPLATES: dict[tuple[OverwriteTemplateFamily, OverwriteDirection, int], tuple[str, str]] = {
    ("familiar", "fwd", 3): ("Then {p} held the {o}.", "So {p} kept the {o}."),
    ("familiar", "fwd", 4): ("Then {p} now held the {o}.", "So {p} now kept the {o}."),
    ("familiar", "fwd", 5): ("Then {p} just now held the {o}.", "So {p} just now kept the {o}."),
    ("familiar", "fwd", 6): ("Then {p} right here now held the {o}.", "So {p} right here now kept the {o}."),
    ("familiar", "rev", 3): ("The {o} went to {p}.", "The {o} stayed with {p}."),
    ("familiar", "rev", 4): ("The {o} now went to {p}.", "The {o} now stayed with {p}."),
    ("familiar", "rev", 5): ("The {o} just now went to {p}.", "The {o} just now stayed with {p}."),
    ("familiar", "rev", 6): ("The {o} right here now went to {p}.", "The {o} right here now stayed with {p}."),
    ("novel", "fwd", 3): ("Now {p} took the {o}.", "Soon {p} got the {o}."),
    ("novel", "fwd", 4): ("Now {p} then took the {o}.", "Soon {p} then got the {o}."),
    ("novel", "fwd", 5): ("Now {p} once more took the {o}.", "Soon {p} once more got the {o}."),
    ("novel", "fwd", 6): ("Now {p} once more then took the {o}.", "Soon {p} once more then got the {o}."),
    ("novel", "rev", 3): ("The {o} came to {p}.", "The {o} moved to {p}."),
    ("novel", "rev", 4): ("The {o} then came to {p}.", "The {o} then moved to {p}."),
    ("novel", "rev", 5): ("The {o} once more came to {p}.", "The {o} once more moved to {p}."),
    ("novel", "rev", 6): ("The {o} once more then came to {p}.", "The {o} once more then moved to {p}."),
}

_MENTION_TEMPLATES: dict[OverwriteDirection, str] = {
    "fwd": "Then {p} saw the {o}.",
    "rev": "The {o} was near {p}.",
}

_QUERY_TEMPLATES: dict[OverwriteTemplateFamily, str] = {
    "familiar": "Who has the {o}?",
    "novel": "Who holds the {o}?",
}


@dataclass(frozen=True, slots=True)
class OverwriteInventoryAudit:
    """Certified disjointness inventory for Step 4 relations (`possession` and `color`)."""

    train_people: int
    dev_people: int
    test_people: int
    train_objects: int
    dev_objects: int
    test_objects: int
    possession_split_overlap_count: int
    possession_role_overlap_count: int
    possession_ready: bool
    seen_colors_count: int
    strictly_unseen_colors: tuple[str, ...]
    strictly_unseen_color_token_ids: tuple[int, ...]
    color_blocked_for_four_candidate_claim: bool
    color_block_reason: str


@dataclass(frozen=True, slots=True)
class OverwriteEvent:
    """One chronological event (updating write or non-updating mention) in a Step 4 world."""

    step: int
    kind: EventKind
    obj: str
    person: str
    direction: OverwriteDirection
    offset: int
    carrier_index: int
    text: str


@dataclass(frozen=True, slots=True)
class OverwriteExample:
    """One verified, exact-offset Step 4 prompt with complete BPE and symbolic metadata."""

    example_id: str
    group_id: str
    split: OverwriteSplit
    template_family: OverwriteTemplateFamily
    direction: OverwriteDirection
    offset: int
    write_depth: int
    num_distractors: int
    trailing_unrelated_writes: int
    variant_index: int
    pattern_tag: str
    ending_kind: EndingKind
    is_noop_order_invariant: bool
    prompt: str
    context_text: str
    query_text: str
    queried_object: str
    correct_answer: str
    foil_answer: str
    candidates: tuple[str, ...]
    correct_token_id: int
    foil_token_id: int
    candidate_token_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    measured_write_offsets: tuple[int, ...]
    query_key_to_end_offset: int
    last_write_to_query_tokens: int
    events: tuple[OverwriteEvent, ...]


@dataclass(frozen=True, slots=True)
class OverwriteWorldGroup:
    """Four balanced variants of one Step 4 world plus an extra multi-object query example."""

    group_id: str
    split: OverwriteSplit
    template_family: OverwriteTemplateFamily
    direction: OverwriteDirection
    offset: int
    write_depth: int
    num_distractors: int
    trailing_unrelated_writes: int
    pattern_tag: str
    examples: tuple[OverwriteExample, ...]
    multi_object_example: OverwriteExample


@dataclass(frozen=True, slots=True)
class OverwriteConfig:
    """Configuration for generating one factorial cell of the Step 4 overwrite suite."""

    split: OverwriteSplit
    template_family: OverwriteTemplateFamily
    direction: OverwriteDirection
    offset: int
    write_depth: int
    num_distractors: int
    num_groups: int
    seed: int = 42


@dataclass(frozen=True, slots=True)
class OverwriteShortcutReport:
    """Binary and order-flip twin accuracies of all 5 shortcuts + query-blind positional oracle."""

    num_examples: int
    num_twin_pairs: int
    first_binary: float
    first_negation_binary: float
    majority_binary: float
    most_recent_value_binary: float
    most_recent_comention_binary: float
    query_blind_positional_binary: float
    first_twin: float
    first_negation_twin: float
    majority_twin: float
    most_recent_value_twin: float
    most_recent_comention_twin: float
    query_blind_positional_twin: float


@dataclass(frozen=True, slots=True)
class _RenderSpec:
    example_id: str
    group_id: str
    cfg: OverwriteConfig
    variant_index: int
    pattern_tag: str
    ending_kind: EndingKind
    events: tuple[OverwriteEvent, ...]
    queried_object: str
    foil_answer: str
    candidates: tuple[str, ...]
    is_noop_order_invariant: bool = False


@dataclass(frozen=True, slots=True)
class _InterleavePlan:
    q_writers: tuple[str, ...]
    q_carriers: tuple[int, ...]
    q_obj: str
    dist_pairs: tuple[tuple[str, str, int], ...]
    trailing_count: int
    ending_kind: EndingKind
    mention_person: str


def _pools_for_split(split: OverwriteSplit) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if split == "train":
        return STEP23_SEEN_NAMES, STEP23_SEEN_OBJECTS
    if split == "dev":
        return DEV_PEOPLE, DEV_OBJECTS
    return TEST_PEOPLE, TEST_OBJECTS


def certify_phase3_overwrite_inventory(tokenizer: Tokenizer) -> OverwriteInventoryAudit:
    """Certify pairwise token-ID disjointness for `possession` and audit `color` capacity."""
    split_ids: dict[OverwriteSplit, set[int]] = {}
    all_p_ids: set[int] = set()
    all_o_ids: set[int] = set()
    for split in ("train", "dev", "test"):
        people, objects = _pools_for_split(split)
        p_ids = {single_space_token_id(tokenizer, w) for w in people}
        o_ids = {single_space_token_id(tokenizer, w) for w in objects}
        split_ids[split] = p_ids | o_ids
        all_p_ids.update(p_ids)
        all_o_ids.update(o_ids)
    split_ov = (
        len(split_ids["train"] & split_ids["dev"])
        + len(split_ids["train"] & split_ids["test"])
        + len(split_ids["dev"] & split_ids["test"])
    )
    role_ov = len(all_p_ids & all_o_ids)
    if split_ov > 0 or role_ov > 0:
        raise ValueError(f"Possession token-ID overlap detected: split_ov={split_ov}, role_ov={role_ov}")

    seen_lo = {w.lower() for w in STEP23_ALL_SEEN_WORDS} | {w.lower() for w in (*DEV_PEOPLE, *TEST_PEOPLE)}
    unseen_colors = tuple(w for w in STRICTLY_UNSEEN_BASIC_COLORS if w.lower() not in seen_lo)
    unseen_color_ids = tuple(single_space_token_id(tokenizer, w) for w in unseen_colors)
    color_blocked = len(unseen_color_ids) < 8
    reason = (
        f"Only {len(unseen_color_ids)} strictly unseen single-token basic colors outside STEP23_SEEN_COLORS "
        + "and person names; 8 required for 4-candidate disjoint DEV+TEST panels."
        if color_blocked
        else ""
    )
    return OverwriteInventoryAudit(
        train_people=len(STEP23_SEEN_NAMES),
        dev_people=len(DEV_PEOPLE),
        test_people=len(TEST_PEOPLE),
        train_objects=len(STEP23_SEEN_OBJECTS),
        dev_objects=len(DEV_OBJECTS),
        test_objects=len(TEST_OBJECTS),
        possession_split_overlap_count=split_ov,
        possession_role_overlap_count=role_ov,
        possession_ready=True,
        seen_colors_count=len(STEP23_SEEN_COLORS),
        strictly_unseen_colors=unseen_colors,
        strictly_unseen_color_token_ids=unseen_color_ids,
        color_blocked_for_four_candidate_claim=color_blocked,
        color_block_reason=reason,
    )


def interpret_last_write(events: tuple[OverwriteEvent, ...], queried_object: str) -> str:
    """Independent symbolic last-write interpreter ignoring non-updating mentions."""
    state: dict[str, str] = {}
    for ev in sorted(events, key=lambda e: e.step):
        if ev.kind == "write":
            state[ev.obj] = ev.person
    if queried_object not in state:
        raise ValueError(f"Queried object {queried_object!r} was never written in events")
    return state[queried_object]


def _seeded_gen(*parts: object) -> torch.Generator:
    digest = hashlib.sha256("|".join(str(p) for p in ("aro-p3-overwrite-v2", *parts)).encode()).digest()
    gen = torch.Generator()
    _ = gen.manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return gen


def _sample_items[T](items: Sequence[T], count: int, gen: torch.Generator) -> tuple[T, ...]:
    perm = torch.randperm(len(items), generator=gen)
    return tuple(items[int(perm[k].item())] for k in range(count))


def _make_write_event(
    step: int,
    obj: str,
    person: str,
    cfg: OverwriteConfig,
    carrier_index: int,
) -> OverwriteEvent:
    fmt = _WRITE_TEMPLATES[(cfg.template_family, cfg.direction, cfg.offset)][carrier_index % 2]
    return OverwriteEvent(
        step=step,
        kind="write",
        obj=obj,
        person=person,
        direction=cfg.direction,
        offset=cfg.offset,
        carrier_index=carrier_index % 2,
        text=fmt.format(p=person, o=obj),
    )


def _make_mention_event(
    step: int,
    obj: str,
    person: str,
    direction: OverwriteDirection,
) -> OverwriteEvent:
    return OverwriteEvent(
        step=step,
        kind="mention",
        obj=obj,
        person=person,
        direction=direction,
        offset=3,
        carrier_index=0,
        text=_MENTION_TEMPLATES[direction].format(p=person, o=obj),
    )


def _measure_event_offsets(
    ordered_events: tuple[OverwriteEvent, ...],
    full_ids: tuple[int, ...],
    spec: _RenderSpec,
    tokenizer: Tokenizer,
) -> tuple[tuple[int, ...], int, int]:
    opener_len = len(tokenizer.encode(SCENE_OPENER).ids)
    prefix_text = SCENE_OPENER
    measured: list[int] = []
    last_q_write_end = -1
    last_q_write_idx = -1
    write_count = 0
    for ev in ordered_events:
        start_tok = len(tokenizer.encode(prefix_text).ids)
        prefix_text = f"{prefix_text} {ev.text}"
        end_tok = len(tokenizer.encode(prefix_text).ids)
        clause_ids = full_ids[start_tok:end_tok]
        p_idx = start_tok + clause_ids.index(single_space_token_id(tokenizer, ev.person))
        o_idx = start_tok + clause_ids.index(single_space_token_id(tokenizer, ev.obj))
        if opener_len == 0 or p_idx < opener_len or o_idx < opener_len:
            raise ValueError(f"Boundary binding inside scene opener on {spec.example_id}")
        if ev.kind == "write":
            dist = abs(p_idx - o_idx)
            if dist != spec.cfg.offset:
                raise ValueError(f"Measured offset {dist} != expected {spec.cfg.offset} on {spec.example_id}")
            measured.append(dist)
            if ev.obj == spec.queried_object:
                last_q_write_end = end_tok
                last_q_write_idx = write_count
            write_count += 1
    trailing_unrelated = (write_count - 1) - last_q_write_idx
    return tuple(measured), last_q_write_end, trailing_unrelated


def _render_overwrite_example(spec: _RenderSpec, tokenizer: Tokenizer) -> OverwriteExample:
    correct_ans = interpret_last_write(spec.events, spec.queried_object)
    if correct_ans == spec.foil_answer or spec.foil_answer not in spec.candidates or correct_ans not in spec.candidates:
        raise ValueError(f"Invalid gold/foil ({correct_ans!r}, {spec.foil_answer!r}) in {spec.example_id}")

    ordered_events = tuple(sorted(spec.events, key=lambda e: e.step))
    context_text = " ".join([SCENE_OPENER, *(ev.text for ev in ordered_events)])
    query_text = _QUERY_TEMPLATES[spec.cfg.template_family].format(o=spec.queried_object)
    prompt = f"{context_text} {query_text}"
    cand_ids = verify_candidate_tokenization(tokenizer, prompt, spec.candidates)
    full_ids = tuple(int(t) for t in tokenizer.encode(prompt).ids)
    measured_offsets, last_q_write_end, trailing_u = _measure_event_offsets(ordered_events, full_ids, spec, tokenizer)

    q_ids = full_ids[len(tokenizer.encode(context_text).ids) :]
    q_key_offset = (len(q_ids) - 1) - q_ids.index(single_space_token_id(tokenizer, spec.queried_object))
    if q_key_offset != 1:
        raise ValueError(f"Query key-to-end offset {q_key_offset} != 1 on {spec.example_id}")
    ans_map = dict(zip(spec.candidates, cand_ids, strict=True))
    return OverwriteExample(
        example_id=spec.example_id,
        group_id=spec.group_id,
        split=spec.cfg.split,
        template_family=spec.cfg.template_family,
        direction=spec.cfg.direction,
        offset=spec.cfg.offset,
        write_depth=spec.cfg.write_depth,
        num_distractors=spec.cfg.num_distractors,
        trailing_unrelated_writes=trailing_u,
        variant_index=spec.variant_index,
        pattern_tag=spec.pattern_tag,
        ending_kind=spec.ending_kind,
        is_noop_order_invariant=spec.is_noop_order_invariant,
        prompt=prompt,
        context_text=context_text,
        query_text=query_text,
        queried_object=spec.queried_object,
        correct_answer=correct_ans,
        foil_answer=spec.foil_answer,
        candidates=spec.candidates,
        correct_token_id=ans_map[correct_ans],
        foil_token_id=ans_map[spec.foil_answer],
        candidate_token_ids=cand_ids,
        token_ids=full_ids,
        measured_write_offsets=measured_offsets,
        query_key_to_end_offset=q_key_offset,
        last_write_to_query_tokens=len(full_ids) - last_q_write_end,
        events=ordered_events,
    )


def _interleave_events(plan: _InterleavePlan, cfg: OverwriteConfig) -> tuple[OverwriteEvent, ...]:
    """Interleave `q_writers` with `dist_pairs`, placing exactly `trailing_count` writes after final q-write."""
    events: list[OverwriteEvent] = []
    step = 0
    t_cnt = plan.trailing_count
    pre_dist = plan.dist_pairs[: len(plan.dist_pairs) - t_cnt]
    post_dist = plan.dist_pairs[len(plan.dist_pairs) - t_cnt :]

    # Place one leading distractor BEFORE O_q's first write whenever `pre_dist` is non-empty
    if pre_dist:
        lead = pre_dist[0]
        events.append(_make_write_event(step, lead[0], lead[1], cfg, lead[2]))
        step += 1
        middle = pre_dist[1:]
    else:
        middle = ()

    n_q = len(plan.q_writers)
    d_idx = 0
    for q_idx, writer in enumerate(plan.q_writers):
        events.append(_make_write_event(step, plan.q_obj, writer, cfg, plan.q_carriers[q_idx]))
        step += 1
        if q_idx < n_q - 1:
            target_d = ((q_idx + 1) * len(middle)) // max(1, n_q - 1)
            while d_idx < target_d:
                d_obj, d_p, d_car = middle[d_idx]
                events.append(_make_write_event(step, d_obj, d_p, cfg, d_car))
                step += 1
                d_idx += 1

    if plan.ending_kind == "mention_then_distractor":
        events.append(_make_mention_event(step, plan.q_obj, plan.mention_person, cfg.direction))
        step += 1
    for d_obj, d_p, d_car in post_dist:
        events.append(_make_write_event(step, d_obj, d_p, cfg, d_car))
        step += 1
    if plan.ending_kind == "non_updating_mention":
        events.append(_make_mention_event(step, plan.q_obj, plan.mention_person, cfg.direction))
    return tuple(events)


def _write_sequences_for_depth(
    depth: int,
    people: tuple[str, str, str, str],
    group_idx: int,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    p0, p1, p2, p3 = people
    if depth == 2:
        return (p0, p1), (p1, p0), "distinct_2"
    if depth == 3:
        if group_idx % 2 == 0:
            return (p2, p0, p1), (p1, p0, p2), "distinct_3"
        return (p0, p1, p0), (p0, p0, p1), "return_aba_vs_repeat"
    if group_idx % 2 == 0:
        return (p2, p3, p0, p1), (p1, p0, p3, p2), "distinct_4"
    return (p2, p0, p1, p0), (p2, p0, p0, p1), "return_caba_vs_repeat"


def _match_flipped_carriers(
    orig_seq: tuple[str, ...],
    orig_carriers: tuple[int, ...],
    flip_seq: tuple[str, ...],
) -> tuple[int, ...]:
    remaining = list(zip(orig_seq, orig_carriers, strict=True))
    out: list[int] = []
    for person in flip_seq:
        match_idx = next(i for i, (p_val, _) in enumerate(remaining) if p_val == person)
        out.append(remaining.pop(match_idx)[1])
    return tuple(out)


def _build_depth1_events(
    cfg: OverwriteConfig,
    group_idx: int,
    cands: tuple[str, str, str, str],
    objs: tuple[str, ...],
    ending: EndingKind,
) -> tuple[tuple[OverwriteEvent, ...], tuple[OverwriteEvent, ...], int]:
    """Build exact-(1 + u) write worlds with matched trailing lag `t_trail in {0, 1, 2}`."""
    n_writes = 1 + cfg.num_distractors
    t_a = TRAILING_LAG_SUPPORT[group_idx % 3]
    t_b = TRAILING_LAG_SUPPORT[(group_idx + 1) % 3]
    pos_a = n_writes - 1 - t_a
    pos_b = n_writes - 1 - t_b
    other_slots = [idx for idx in range(n_writes) if idx not in {pos_a, pos_b}]
    p_a, p_b, p_c, p_d = cands
    other_people = (p_c, p_d, p_a, p_b)

    def _assemble(owner_a: str, owner_b: str) -> tuple[OverwriteEvent, ...]:
        slots: list[tuple[str, str]] = [("", "")] * n_writes
        slots[pos_a] = (objs[0], owner_a)
        slots[pos_b] = (objs[1], owner_b)
        for k, slot_idx in enumerate(other_slots):
            slots[slot_idx] = (objs[2 + k], other_people[k % 4])
        evs = [_make_write_event(s, o, p, cfg, (group_idx + s) % 2) for s, (o, p) in enumerate(slots)]
        if ending != "distractor_ending":
            evs.append(_make_mention_event(len(evs), objs[0], p_b, cfg.direction))
        return tuple(evs)

    return _assemble(p_a, p_b), _assemble(p_b, p_a), t_a


def _build_depth1_group(cfg: OverwriteConfig, group_idx: int, tokenizer: Tokenizer) -> OverwriteWorldGroup:
    people_pool, objects_pool = _pools_for_split(cfg.split)
    gen = _seeded_gen("ow", cfg.split, cfg.template_family, cfg.direction, cfg.offset, 1, cfg.num_distractors, cfg.seed, group_idx)
    c4 = _sample_items(people_pool, 4, gen)
    cands = (c4[0], c4[1], c4[2], c4[3])
    objs = _sample_items(objects_pool, 1 + cfg.num_distractors, gen)
    ending = _ENDING_CYCLE[(group_idx // 3) % 4]
    ev_orig, ev_swap, t_a = _build_depth1_events(cfg, group_idx, cands, objs, ending)
    gid = f"ow_{cfg.split}_{cfg.template_family}_{cfg.direction}_o{cfg.offset}_d1_n{cfg.num_distractors}_g{group_idx:04d}"
    s_cands = tuple(sorted(cands))
    specs = (
        _RenderSpec(f"{gid}_v0", gid, cfg, 0, "depth1_swap", ending, ev_orig, objs[0], cands[1], s_cands),
        _RenderSpec(f"{gid}_v1", gid, cfg, 1, "depth1_swap", ending, ev_orig, objs[1], cands[0], s_cands),
        _RenderSpec(f"{gid}_v2", gid, cfg, 2, "depth1_swap", ending, ev_swap, objs[0], cands[0], s_cands),
        _RenderSpec(f"{gid}_v3", gid, cfg, 3, "depth1_swap", ending, ev_swap, objs[1], cands[1], s_cands),
    )
    multi_foil = cands[0] if cands[2] != cands[0] else cands[1]
    multi_ex = _render_overwrite_example(
        _RenderSpec(f"{gid}_multi", gid, cfg, 4, "depth1_multi_obj", ending, ev_orig, objs[2], multi_foil, s_cands),
        tokenizer,
    )
    return OverwriteWorldGroup(
        group_id=gid,
        split=cfg.split,
        template_family=cfg.template_family,
        direction=cfg.direction,
        offset=cfg.offset,
        write_depth=1,
        num_distractors=cfg.num_distractors,
        trailing_unrelated_writes=t_a,
        pattern_tag="depth1_swap",
        examples=tuple(_render_overwrite_example(sp, tokenizer) for sp in specs),
        multi_object_example=multi_ex,
    )


def _symmetric_distractors(
    objs: tuple[str, ...],
    cands: tuple[str, str, str, str],
    golds: tuple[str, str],
    cfg: OverwriteConfig,
    group_idx: int,
) -> tuple[tuple[tuple[str, str, int], ...], tuple[tuple[str, str, int], ...]]:
    """Build exact-`u` unrelated-object writes with repeated distractor objects matching `write_depth`."""
    gold_orig, gold_flip = golds
    o_d1, o_d2 = objs[1], objs[2]
    if cfg.num_distractors == 2:
        d0: tuple[tuple[str, str, int], ...] = (
            (o_d1, gold_orig, group_idx % 2),
            (o_d1, gold_flip, (group_idx + 1) % 2),
        )
    elif cfg.write_depth == 2:
        d0 = (
            (o_d1, gold_orig, group_idx % 2),
            (o_d2, cands[2], (group_idx + 1) % 2),
            (o_d2, cands[3], group_idx % 2),
            (o_d1, gold_flip, (group_idx + 1) % 2),
        )
    elif cfg.write_depth == 3:
        d0 = (
            (o_d1, gold_orig, group_idx % 2),
            (o_d2, cands[2], (group_idx + 1) % 2),
            (o_d1, cands[3], group_idx % 2),
            (o_d1, gold_flip, (group_idx + 1) % 2),
        )
    else:
        d0 = (
            (o_d1, gold_orig, group_idx % 2),
            (o_d1, cands[2], (group_idx + 1) % 2),
            (o_d1, cands[3], group_idx % 2),
            (o_d1, gold_flip, (group_idx + 1) % 2),
        )
    return d0, tuple(reversed(d0))


def _build_ge2_events(
    cfg: OverwriteConfig,
    group_idx: int,
    cands: tuple[str, str, str, str],
    objs: tuple[str, ...],
) -> tuple[tuple[tuple[OverwriteEvent, ...], ...], tuple[str, str, str], EndingKind, int, str]:
    orig_seq, flip_seq, pat = _write_sequences_for_depth(cfg.write_depth, cands, group_idx)
    orig_car = tuple((group_idx + k) % 2 for k in range(cfg.write_depth))
    flip_car = _match_flipped_carriers(orig_seq, orig_car, flip_seq)
    t_trail = TRAILING_LAG_SUPPORT[group_idx % 3]
    ending = _ENDING_CYCLE[(group_idx // 3) % 4]
    gold_orig, gold_flip = orig_seq[-1], flip_seq[-1]
    dist_0, dist_1 = _symmetric_distractors(objs, cands, (gold_orig, gold_flip), cfg, group_idx)
    evs = (
        _interleave_events(_InterleavePlan(orig_seq, orig_car, objs[0], dist_0, t_trail, ending, gold_flip), cfg),
        _interleave_events(_InterleavePlan(orig_seq, orig_car, objs[0], dist_1, t_trail, ending, gold_orig), cfg),
        _interleave_events(_InterleavePlan(flip_seq, flip_car, objs[0], dist_0, t_trail, ending, gold_flip), cfg),
        _interleave_events(_InterleavePlan(flip_seq, flip_car, objs[0], dist_1, t_trail, ending, gold_orig), cfg),
    )
    return evs, (gold_orig, gold_flip, pat), ending, t_trail, objs[1]


def _build_depth_ge2_group(cfg: OverwriteConfig, group_idx: int, tokenizer: Tokenizer) -> OverwriteWorldGroup:
    people_pool, objects_pool = _pools_for_split(cfg.split)
    gen = _seeded_gen(
        "ow", cfg.split, cfg.template_family, cfg.direction, cfg.offset, cfg.write_depth, cfg.num_distractors, cfg.seed, group_idx
    )
    c4 = _sample_items(people_pool, 4, gen)
    objs = _sample_items(objects_pool, 3, gen)
    evs, meta, ending, t_trail, multi_obj = _build_ge2_events(cfg, group_idx, (c4[0], c4[1], c4[2], c4[3]), objs)
    gid = (
        f"ow_{cfg.split}_{cfg.template_family}_{cfg.direction}"
        + f"_o{cfg.offset}_d{cfg.write_depth}_n{cfg.num_distractors}_g{group_idx:04d}"
    )
    s_cands = tuple(sorted(c4))
    foils = (meta[1], meta[1], meta[0], meta[0])
    m_gold = interpret_last_write(evs[0], multi_obj)
    return OverwriteWorldGroup(
        group_id=gid,
        split=cfg.split,
        template_family=cfg.template_family,
        direction=cfg.direction,
        offset=cfg.offset,
        write_depth=cfg.write_depth,
        num_distractors=cfg.num_distractors,
        trailing_unrelated_writes=t_trail,
        pattern_tag=meta[2],
        examples=tuple(
            _render_overwrite_example(
                _RenderSpec(f"{gid}_v{v}", gid, cfg, v, meta[2], ending, evs[v], objs[0], foils[v], s_cands),
                tokenizer,
            )
            for v in range(4)
        ),
        multi_object_example=_render_overwrite_example(
            _RenderSpec(
                f"{gid}_multi", gid, cfg, 4, f"{meta[2]}_multi_obj", ending, evs[0],
                multi_obj, meta[0] if m_gold != meta[0] else meta[1], s_cands,
            ),
            tokenizer,
        ),
    )


def generate_overwrite_suite(cfg: OverwriteConfig, tokenizer: Tokenizer) -> tuple[OverwriteWorldGroup, ...]:
    """Generate one factorial cell of verified 4-variant chronological-overwrite world groups."""
    if cfg.offset not in SUPPORTED_OFFSETS:
        raise ValueError(f"offset must be in {SUPPORTED_OFFSETS}, got {cfg.offset}")
    if cfg.write_depth not in SUPPORTED_WRITE_DEPTHS:
        raise ValueError(f"write_depth must be in {SUPPORTED_WRITE_DEPTHS}, got {cfg.write_depth}")
    if cfg.num_distractors not in SUPPORTED_DISTRACTORS:
        raise ValueError(f"num_distractors must be in {SUPPORTED_DISTRACTORS}, got {cfg.num_distractors}")
    if cfg.num_groups < 1:
        raise ValueError(f"num_groups must be >= 1, got {cfg.num_groups}")
    builder = _build_depth1_group if cfg.write_depth == 1 else _build_depth_ge2_group
    return tuple(builder(cfg, idx, tokenizer) for idx in range(cfg.num_groups))


def generate_noop_overwrite_suite(cfg: OverwriteConfig, tokenizer: Tokenizer) -> tuple[OverwriteExample, ...]:
    """Generate separate pure no-op repeated-write examples (`A -> A`) scored outside order-flip cells."""
    if cfg.write_depth < 2:
        raise ValueError("No-op repeated-write suite requires write_depth >= 2")
    people_pool, objects_pool = _pools_for_split(cfg.split)
    out: list[OverwriteExample] = []
    for idx in range(cfg.num_groups):
        gen = _seeded_gen(
            "noop", cfg.split, cfg.template_family, cfg.direction, cfg.offset, cfg.write_depth, cfg.num_distractors, cfg.seed, idx
        )
        cands = _sample_items(people_pool, 4, gen)
        objs = _sample_items(objects_pool, 3, gen)
        q_seq = tuple(cands[0] for _ in range(cfg.write_depth))
        q_car = tuple((idx + k) % 2 for k in range(cfg.write_depth))
        dist = tuple((objs[1], cands[1 + (k % 3)], (idx + k) % 2) for k in range(cfg.num_distractors))
        ending = _ENDING_CYCLE[(idx // 3) % 4]
        t_trail = TRAILING_LAG_SUPPORT[idx % 3]
        evs = _interleave_events(_InterleavePlan(q_seq, q_car, objs[0], dist, t_trail, ending, cands[1]), cfg)
        gid = f"noop_{cfg.split}_{cfg.template_family}_{cfg.direction}_o{cfg.offset}_d{cfg.write_depth}_g{idx:04d}"
        out.append(
            _render_overwrite_example(
                _RenderSpec(
                    f"{gid}_v0", gid, cfg, 0, "noop_repeat", ending, evs, objs[0], cands[1], tuple(sorted(cands)),
                    is_noop_order_invariant=True,
                ),
                tokenizer,
            )
        )
    return tuple(out)


def _binary_tie_score(ok_val: float, bad_val: float) -> float:
    if ok_val > bad_val:
        return 1.0
    if ok_val < bad_val:
        return 0.0
    return 0.5


def _first_last_positions(seq: list[str], target: str) -> tuple[int, int]:
    first = seq.index(target) if target in seq else 10**6
    last = max((i for i, p in enumerate(seq) if p == target), default=-1)
    return first, last


def _score_one_overwrite_shortcuts(ex: OverwriteExample) -> tuple[float, float, float, float, float]:
    all_mentions = [ev.person for ev in ex.events]
    q_mentions = [ev.person for ev in ex.events if ev.obj == ex.queried_object]
    f_ok, l_ok = _first_last_positions(all_mentions, ex.correct_answer)
    f_bad, l_bad = _first_last_positions(all_mentions, ex.foil_answer)
    _, co_ok = _first_last_positions(q_mentions, ex.correct_answer)
    _, co_bad = _first_last_positions(q_mentions, ex.foil_answer)
    first_sc = _binary_tie_score(float(-f_ok), float(-f_bad))
    counts = Counter(all_mentions)
    return (
        first_sc,
        1.0 - first_sc,
        _binary_tie_score(float(counts[ex.correct_answer]), float(counts[ex.foil_answer])),
        _binary_tie_score(float(l_ok), float(l_bad)),
        _binary_tie_score(float(co_ok), float(co_bad)),
    )


def _score_query_blind_positional_oracle(groups: tuple[OverwriteWorldGroup, ...]) -> tuple[float, float]:
    """Evaluate oracle query-blind write-slot predictor conditioned on `(n_writes, n_objs, has_mention)`."""
    by_sig: dict[tuple[int, int, bool], list[OverwriteExample]] = {}
    for grp in groups:
        for ex in grp.examples:
            writes = [ev for ev in ex.events if ev.kind == "write"]
            sig = (len(writes), len({ev.obj for ev in writes}), any(ev.kind == "mention" for ev in ex.events))
            by_sig.setdefault(sig, []).append(ex)

    best_slot: dict[tuple[int, int, bool], int] = {}
    for sig, exs in by_sig.items():
        n_w = sig[0]
        best_k, best_acc = 0, -1.0
        for k in range(n_w):
            sc = 0.0
            for ex in exs:
                pred = [ev for ev in ex.events if ev.kind == "write"][k].person
                sc += 1.0 if pred == ex.correct_answer else (0.0 if pred == ex.foil_answer else 0.5)
            if sc > best_acc:
                best_k, best_acc = k, sc
        best_slot[sig] = best_k

    def _pred_score(ex: OverwriteExample) -> float:
        writes = [ev for ev in ex.events if ev.kind == "write"]
        sig = (len(writes), len({ev.obj for ev in writes}), any(ev.kind == "mention" for ev in ex.events))
        pred = writes[best_slot[sig]].person
        return 1.0 if pred == ex.correct_answer else (0.0 if pred == ex.foil_answer else 0.5)

    bin_sum = 0.0
    twin_sum = 0.0
    n_ex = 0
    n_twins = 0
    for grp in groups:
        scs = [_pred_score(ex) for ex in grp.examples]
        bin_sum += sum(scs)
        n_ex += len(scs)
        for a, b in ((0, 2), (1, 3)):
            twin_sum += scs[a] * scs[b]
            n_twins += 1
    return bin_sum / float(n_ex), twin_sum / float(n_twins)


def evaluate_overwrite_shortcuts(groups: tuple[OverwriteWorldGroup, ...]) -> OverwriteShortcutReport:
    """Evaluate all 5 shortcuts + adversarial query-blind positional oracle on binary & twin accuracy."""
    if not groups:
        raise ValueError("groups must be non-empty")
    bin_sums = [0.0] * 5
    twin_sums = [0.0] * 5
    n_ex = 0
    n_twins = 0
    for grp in groups:
        ex_scores = [_score_one_overwrite_shortcuts(ex) for ex in grp.examples]
        for sc in ex_scores:
            for k in range(5):
                bin_sums[k] += sc[k]
            n_ex += 1
        for a, b in ((0, 2), (1, 3)):
            for k in range(5):
                twin_sums[k] += ex_scores[a][k] * ex_scores[b][k]
            n_twins += 1
    qb_bin, qb_twin = _score_query_blind_positional_oracle(groups)
    return OverwriteShortcutReport(
        num_examples=n_ex,
        num_twin_pairs=n_twins,
        first_binary=bin_sums[0] / float(n_ex),
        first_negation_binary=bin_sums[1] / float(n_ex),
        majority_binary=bin_sums[2] / float(n_ex),
        most_recent_value_binary=bin_sums[3] / float(n_ex),
        most_recent_comention_binary=bin_sums[4] / float(n_ex),
        query_blind_positional_binary=qb_bin,
        first_twin=twin_sums[0] / float(n_twins),
        first_negation_twin=twin_sums[1] / float(n_twins),
        majority_twin=twin_sums[2] / float(n_twins),
        most_recent_value_twin=twin_sums[3] / float(n_twins),
        most_recent_comention_twin=twin_sums[4] / float(n_twins),
        query_blind_positional_twin=qb_twin,
    )
