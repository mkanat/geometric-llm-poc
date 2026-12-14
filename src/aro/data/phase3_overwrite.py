"""Phase 3 Step 4 factorialized local-binding and chronological-overwrite benchmark generator.

Implements the pre-registered Step 4 protocol in `src/aro/PHASE3.md`:
  - Strict pairwise token-ID disjointness certification across `STEP23 / TRAIN / DEV / TEST`
    for `possession`, and explicit block certification for `color` (fewer than 8 strictly unseen
    single-token colors exist outside `STEP23_SEEN_COLORS` for 4-candidate DEV+TEST panels).
  - Crossed factorial design over surface direction (`fwd`, `rev`), exact measured BPE argument
    offset `{3, 4, 5, 6}`, write depth `{1, 2, 3, 4}`, exact unrelated-object write count `{2, 4}`,
    lexical split (`train`, `dev`, `test`), and syntax split (`familiar`, `novel`) with
    counterbalanced carriers of identical clause length `offset + 3`.
  - Uniformly randomized interleaving over all `C(d + u, d)` chronological schedules with
    counterbalanced multi-object queries on byte-identical shared contexts across all 8 `(d, u)`
    cells (`(1,1,1)`, `(2,2)`, shared `(3,1,1)` for `(3,2)+(1,4)`, shared `(4,2)` for `(4,2)+(2,4)`,
    `(3,3,1)` for `(3,4)`, `(4,4)` for `(4,4)`), symmetric non-updating mentions across active
    objects, and independent ending types so no query-blind positional, object-slot,
    most-frequent-object, or mention-object rule can solve the suite without reading the question.
  - Independent symbolic last-write interpreter + exact BPE offset/boundary verification + all 5
    pre-registered shortcut baselines plus all 4 query-blind oracles.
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
    world_cluster_id: str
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
    """Binary and twin accuracies of all 5 shortcuts + prefix-only + 4 query-blind oracles."""

    num_examples: int
    num_twin_pairs: int
    num_independent_world_clusters: int
    first_binary: float
    first_negation_binary: float
    majority_binary: float
    most_recent_value_binary: float
    most_recent_comention_binary: float
    prefix_no_final_binary: float
    prefix_no_final_fourway: float
    query_blind_positional_binary: float
    query_blind_object_slot_binary: float
    query_blind_most_freq_obj_binary: float
    query_blind_mention_obj_binary: float
    first_twin: float
    first_negation_twin: float
    majority_twin: float
    most_recent_value_twin: float
    most_recent_comention_twin: float
    prefix_no_final_twin: float
    query_blind_positional_twin: float
    query_blind_object_slot_twin: float
    query_blind_most_freq_obj_twin: float
    query_blind_mention_obj_twin: float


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
class _SharedWorldQuad:
    """Four byte-identical shared contexts `(e00, e01, e10, e11)` with counterbalanced object queries."""

    world_cluster_id: str
    cands: tuple[str, str, str, str]
    objs: tuple[str, str, str]
    events: tuple[tuple[OverwriteEvent, ...], ...]
    golds: tuple[tuple[str, str], tuple[str, str]]
    patterns: tuple[str, str]
    ending: EndingKind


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
    digest = hashlib.sha256("|".join(str(p) for p in ("aro-p3-overwrite-v4", *parts)).encode()).digest()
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


def _assemble_multi_object_events(
    write_items: Sequence[tuple[str, str, int]],
    mentions: Sequence[tuple[str, str]],
    ending_kind: EndingKind,
    cfg: OverwriteConfig,
) -> tuple[OverwriteEvent, ...]:
    """Assemble chronological writes plus symmetric non-updating mentions per ending kind."""
    last_slot_by_obj: dict[str, int] = {}
    for slot, (obj, _, _) in enumerate(write_items):
        last_slot_by_obj[obj] = slot
    mention_map = dict(mentions)
    events: list[OverwriteEvent] = []
    step = 0
    for slot, (obj, person, carrier) in enumerate(write_items):
        events.append(_make_write_event(step, obj, person, cfg, carrier))
        step += 1
        if ending_kind == "mention_then_distractor" and obj in mention_map and slot == last_slot_by_obj[obj]:
            events.append(_make_mention_event(step, obj, mention_map[obj], cfg.direction))
            step += 1
    if ending_kind == "non_updating_mention":
        for m_obj, m_person in mentions:
            events.append(_make_mention_event(step, m_obj, m_person, cfg.direction))
            step += 1
    return tuple(events)


def _write_sequences_for_depth(
    depth: int,
    people: tuple[str, str, str, str],
    variant_parity: int,
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    p0, p1, p2, _ = people
    if depth == 2:
        return (p0, p1), (p1, p0), "distinct_2"
    if depth == 3:
        table3: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
            ((p0, p1, p0), (p0, p0, p1), "return_aba_vs_aab"),
            ((p0, p1, p1), (p1, p1, p0), "stay_abb_vs_bba"),
            ((p1, p0, p0), (p0, p0, p1), "stay_baa_vs_aab"),
            ((p1, p0, p1), (p1, p1, p0), "return_bab_vs_bba"),
        )
        return table3[variant_parity % 4]
    table4: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
        ((p0, p1, p0, p1), (p1, p0, p1, p0), "alt_abab_vs_baba"),
        ((p0, p1, p0, p0), (p0, p0, p0, p1), "return_abaa_vs_aaab"),
        ((p2, p0, p1, p1), (p2, p1, p1, p0), "tri_cabb_vs_cbba"),
        ((p2, p0, p1, p0), (p2, p0, p0, p1), "tri_caba_vs_caab"),
    )
    return table4[variant_parity % 4]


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


@dataclass(frozen=True, slots=True)
class _ObjTrack:
    obj: str
    orig: tuple[str, ...]
    flip: tuple[str, ...]
    car: tuple[int, ...]
    fcar: tuple[int, ...]
    slots: tuple[int, ...]
    pattern: str


def _rand_int(gen: torch.Generator, high: int) -> int:
    return int(torch.randint(0, high, (1,), generator=gen).item())


def _make_obj_track(
    obj: str,
    depth: int,
    people: tuple[str, str, str, str],
    slots: tuple[int, ...],
    gen: torch.Generator,
) -> _ObjTrack:
    orig, flip, pat = _write_sequences_for_depth(depth, people, _rand_int(gen, 4))
    car = tuple(_rand_int(gen, 2) for _ in range(depth))
    return _ObjTrack(obj, orig, flip, car, _match_flipped_carriers(orig, car, flip), slots, pat)


def _fill_track_slots(
    slots: list[tuple[str, str, int]],
    track: _ObjTrack,
    *,
    flipped: bool,
) -> None:
    writers = track.flip if flipped else track.orig
    carriers = track.fcar if flipped else track.car
    for idx_k, sl in enumerate(track.slots):
        slots[sl] = (track.obj, writers[idx_k], carriers[idx_k])


def _sample_world_entities(
    cfg: OverwriteConfig,
    part_tag: str,
    seed_idx: int,
) -> tuple[tuple[str, str, str, str], tuple[str, str, str], torch.Generator]:
    people_pool, objects_pool = _pools_for_split(cfg.split)
    gen = _seeded_gen("ow_quad", part_tag, cfg.split, cfg.template_family, cfg.direction, cfg.offset, cfg.seed, seed_idx)
    c4 = _sample_items(people_pool, 4, gen)
    o3 = _sample_items(objects_pool, 3, gen)
    return (c4[0], c4[1], c4[2], c4[3]), (o3[0], o3[1], o3[2]), gen


def _balanced_two_obj_slots(
    depths: tuple[int, int],
    seed_idx: int,
    gen: torch.Generator,
    *,
    has_extra_obj: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Assign lag-balanced `(50% t=0, 25% t=1, 25% t=2)` final slots + randomized prefix interleaving."""
    d0, d1 = depths
    total_w = d0 + d1 + (1 if has_extra_obj else 0)
    lag_mode = seed_idx % 4
    if lag_mode == 0:
        fixed0: tuple[int, ...] = (total_w - 1,)
        fixed1: tuple[int, ...] = (total_w - 2,)
        pool_end = total_w - 2
    elif lag_mode == 1:
        fixed0 = (total_w - 2,)
        fixed1 = (total_w - 1,)
        pool_end = total_w - 2
    elif lag_mode == 2:
        fixed0 = (total_w - 2, total_w - 1)
        fixed1 = (total_w - 3,)
        pool_end = total_w - 3
    else:
        fixed0 = (total_w - 3,)
        fixed1 = (total_w - 2, total_w - 1)
        pool_end = total_w - 3
    rem0 = d0 - len(fixed0)
    rem1 = d1 - len(fixed1)
    perm = _sample_items(tuple(range(pool_end)), pool_end, gen)
    s0 = tuple(sorted((*perm[:rem0], *fixed0)))
    s1 = tuple(sorted((*perm[rem0 : rem0 + rem1], *fixed1)))
    extra = perm[rem0 + rem1] if has_extra_obj else -1
    return s0, s1, extra


def _build_two_flip_quad(
    cfg: OverwriteConfig,
    part_tag: str,
    depths: tuple[int, int],
    seed_idx: int,
    *,
    has_extra_obj: bool,
) -> _SharedWorldQuad:
    """Build 4 byte-identical contexts `(E00, E01, E10, E11)` with balanced `(50/25/25)` lag & decoupled carriers."""
    cands, objs, gen = _sample_world_entities(cfg, part_tag, seed_idx)
    total_w = depths[0] + depths[1] + (1 if has_extra_obj else 0)
    s0, s1, extra_slot = _balanced_two_obj_slots(depths, seed_idx, gen, has_extra_obj=has_extra_obj)
    t0 = _make_obj_track(objs[0], depths[0], cands, s0, gen)
    t1 = _make_obj_track(objs[1], depths[1], (cands[1], cands[0], cands[3], cands[2]), s1, gen)
    ending = _ENDING_CYCLE[(seed_idx + (seed_idx // 8)) % 4]
    m_pair = (t0.flip[-1], t1.flip[-1]) if _rand_int(gen, 2) == 0 else (t0.orig[-1], t1.orig[-1])
    ordered_m = tuple(((objs[0], m_pair[0]), (objs[1], m_pair[1]))[i] for i in _sample_items((0, 1), 2, gen))
    extra_car = _rand_int(gen, 2)

    def _ctx(fl0: int, fl1: int) -> tuple[OverwriteEvent, ...]:
        slots: list[tuple[str, str, int]] = [("", "", 0)] * total_w
        _fill_track_slots(slots, t0, flipped=bool(fl0))
        _fill_track_slots(slots, t1, flipped=bool(fl1))
        if extra_slot >= 0:
            slots[extra_slot] = (objs[2], cands[2], extra_car)
        return _assemble_multi_object_events(slots, ordered_m, ending, cfg)

    wcid = f"wc_{part_tag}_{cfg.split}_{cfg.template_family}_{cfg.direction}_o{cfg.offset}_g{seed_idx:04d}"
    return _SharedWorldQuad(
        wcid, cands, objs, (_ctx(0, 0), _ctx(0, 1), _ctx(1, 0), _ctx(1, 1)),
        ((t0.orig[-1], t0.flip[-1]), (t1.orig[-1], t1.flip[-1])), (t0.pattern, t1.pattern), ending,
    )


def _part311_slots(seed_idx: int) -> tuple[tuple[int, ...], int, int]:
    """Assign 5-write slots giving exact `(50/25/25%)` trailing lag for BOTH `O_0 (d=3)` and `O_1 (d=1)`."""
    lag_mode = seed_idx % 4
    if lag_mode == 0:
        return (0, 1, 4), 3, 2
    if lag_mode == 1:
        return (0, 1, 4), 2, 3
    if lag_mode == 2:
        return (0, 1, 3), 4, 2
    return (0, 1, 2), 4, 3


def _build_part311_quad(cfg: OverwriteConfig, seed_idx: int) -> _SharedWorldQuad:
    """Build 4 shared 5-write `(3, 1, 1)` contexts with 2 mentions, exact `(50/25/25%)` lag, decoupled carriers."""
    cands, objs, gen = _sample_world_entities(cfg, "part311", seed_idx)
    s0_t, sl1, sl2 = _part311_slots(seed_idx)
    t0 = _make_obj_track(objs[0], 3, cands, s0_t, gen)
    g0, f0 = t0.orig[-1], t0.flip[-1]
    ending = _ENDING_CYCLE[(seed_idx + (seed_idx // 8)) % 4]
    m_pair = (f0, g0) if _rand_int(gen, 2) == 0 else (g0, f0)
    ordered_m = tuple(((objs[0], m_pair[0]), (objs[1], m_pair[1]))[i] for i in _sample_items((0, 1), 2, gen))
    cars_12 = (_rand_int(gen, 2), _rand_int(gen, 2))

    def _ctx(fl0: int, sw1: int) -> tuple[OverwriteEvent, ...]:
        slots: list[tuple[str, str, int]] = [("", "", 0)] * 5
        _fill_track_slots(slots, t0, flipped=bool(fl0))
        slots[sl1] = (objs[1], g0 if sw1 else f0, cars_12[0])
        slots[sl2] = (objs[2], f0 if sw1 else g0, cars_12[1])
        return _assemble_multi_object_events(slots, ordered_m, ending, cfg)

    wcid = f"wc_part311_{cfg.split}_{cfg.template_family}_{cfg.direction}_o{cfg.offset}_g{seed_idx:04d}"
    return _SharedWorldQuad(
        wcid, cands, objs, (_ctx(0, 0), _ctx(0, 1), _ctx(1, 0), _ctx(1, 1)),
        ((g0, f0), (f0, g0)), (t0.pattern, "depth1_swap"), ending,
    )


def _build_depth1_u2_group(cfg: OverwriteConfig, group_idx: int, tokenizer: Tokenizer) -> OverwriteWorldGroup:
    """Build 3-write `(1, 1, 1)` worlds for `(d=1, u=2)` with exact `(50/25/25)` lag and decoupled carriers."""
    cands, objs, gen = _sample_world_entities(cfg, "part111", group_idx)
    slot_order = ((2, 1, 0), (1, 2, 0), (2, 0, 1), (0, 2, 1))[group_idx % 4]
    m_order = _sample_items((0, 1), 2, gen)
    ending = _ENDING_CYCLE[(group_idx + (group_idx // 8)) % 4]
    m_flip = int(torch.randint(0, 2, (1,), generator=gen).item())
    m_tag = (cands[1], cands[0]) if m_flip == 0 else (cands[0], cands[1])
    cars = tuple(int(torch.randint(0, 2, (1,), generator=gen).item()) for _ in range(3))

    def _assemble(owner0: str, owner1: str) -> tuple[OverwriteEvent, ...]:
        slots: list[tuple[str, str, int]] = [("", "", 0)] * 3
        slots[slot_order[0]] = (objs[0], owner0, cars[0])
        slots[slot_order[1]] = (objs[1], owner1, cars[1])
        slots[slot_order[2]] = (objs[2], cands[2], cars[2])
        m_pairs = ((objs[0], m_tag[0]), (objs[1], m_tag[1]))
        return _assemble_multi_object_events(slots, tuple(m_pairs[i] for i in m_order), ending, cfg)

    ev_orig, ev_swap = _assemble(cands[0], cands[1]), _assemble(cands[1], cands[0])
    gid = f"ow_{cfg.split}_{cfg.template_family}_{cfg.direction}_o{cfg.offset}_d1_n2_g{group_idx:04d}"
    s_cands = tuple(sorted(cands))
    exs = tuple(
        _render_overwrite_example(sp, tokenizer)
        for sp in (
            _RenderSpec(f"{gid}_v0", gid, cfg, 0, "depth1_swap", ending, ev_orig, objs[0], cands[1], s_cands),
            _RenderSpec(f"{gid}_v1", gid, cfg, 1, "depth1_swap", ending, ev_orig, objs[1], cands[0], s_cands),
            _RenderSpec(f"{gid}_v2", gid, cfg, 2, "depth1_swap", ending, ev_swap, objs[0], cands[0], s_cands),
            _RenderSpec(f"{gid}_v3", gid, cfg, 3, "depth1_swap", ending, ev_swap, objs[1], cands[1], s_cands),
        )
    )
    multi_ex = _render_overwrite_example(
        _RenderSpec(f"{gid}_multi", gid, cfg, 4, "depth1_multi_obj", ending, ev_orig, objs[2], cands[0], s_cands),
        tokenizer,
    )
    return OverwriteWorldGroup(
        gid, f"wc_part111_{cfg.split}_{cfg.template_family}_{cfg.direction}_o{cfg.offset}_g{group_idx:04d}",
        cfg.split, cfg.template_family, cfg.direction, cfg.offset, 1, 2,
        exs[0].trailing_unrelated_writes, "depth1_swap", exs, multi_ex,
    )


def _quad_specs_d1u4(
    cfg: OverwriteConfig,
    gid: str,
    quad: _SharedWorldQuad,
    s_cands: tuple[str, ...],
) -> tuple[tuple[_RenderSpec, ...], _RenderSpec, str]:
    """Query `O_1` across ALL 4 `(3,1,1)` contexts `(E00, E10, E01, E11)` for 100% sharing + exact `50/25/25%` lag."""
    e00, e01, e10, e11 = quad.events
    p_x, p_y = quad.golds[1]
    specs = (
        _RenderSpec(f"{gid}_v0", gid, cfg, 0, "depth1_swap", quad.ending, e00, quad.objs[1], p_y, s_cands),
        _RenderSpec(f"{gid}_v1", gid, cfg, 1, "depth1_swap", quad.ending, e10, quad.objs[1], p_y, s_cands),
        _RenderSpec(f"{gid}_v2", gid, cfg, 2, "depth1_swap", quad.ending, e01, quad.objs[1], p_x, s_cands),
        _RenderSpec(f"{gid}_v3", gid, cfg, 3, "depth1_swap", quad.ending, e11, quad.objs[1], p_x, s_cands),
    )
    m_gold = interpret_last_write(e00, quad.objs[0])
    m_foil = quad.golds[0][1] if m_gold == quad.golds[0][0] else quad.golds[0][0]
    multi_sp = _RenderSpec(f"{gid}_multi", gid, cfg, 4, "depth1_multi_obj", quad.ending, e00, quad.objs[0], m_foil, s_cands)
    return specs, multi_sp, "depth1_swap"


def _quad_specs_ge2(
    cfg: OverwriteConfig,
    gid: str,
    quad: _SharedWorldQuad,
    query_slot: int,
    s_cands: tuple[str, ...],
) -> tuple[tuple[_RenderSpec, ...], _RenderSpec, str]:
    ev_order = (0, 1, 2, 3) if query_slot == 0 else (0, 2, 1, 3)
    q_obj, m_obj = quad.objs[query_slot], quad.objs[1 - query_slot]
    g_orig, g_flip = quad.golds[query_slot]
    pat = quad.patterns[query_slot]
    foils = (g_flip, g_flip, g_orig, g_orig)
    specs = tuple(
        _RenderSpec(f"{gid}_v{v}", gid, cfg, v, pat, quad.ending, quad.events[ev_order[v]], q_obj, foils[v], s_cands)
        for v in range(4)
    )
    m_gold = interpret_last_write(quad.events[0], m_obj)
    m_foil = g_orig if m_gold != g_orig else g_flip
    multi_sp = _RenderSpec(f"{gid}_multi", gid, cfg, 4, f"{pat}_multi_obj", quad.ending, quad.events[0], m_obj, m_foil, s_cands)
    return specs, multi_sp, pat


def _render_quad_group(
    cfg: OverwriteConfig,
    group_idx: int,
    quad: _SharedWorldQuad,
    *,
    query_slot: int,
    tokenizer: Tokenizer,
) -> OverwriteWorldGroup:
    gid = (
        f"ow_{cfg.split}_{cfg.template_family}_{cfg.direction}"
        + f"_o{cfg.offset}_d{cfg.write_depth}_n{cfg.num_distractors}_g{group_idx:04d}"
    )
    s_cands = tuple(sorted(quad.cands))
    if cfg.write_depth == 1:
        specs, multi_sp, pat = _quad_specs_d1u4(cfg, gid, quad, s_cands)
    else:
        specs, multi_sp, pat = _quad_specs_ge2(cfg, gid, quad, query_slot, s_cands)
    exs = tuple(_render_overwrite_example(sp, tokenizer) for sp in specs)
    return OverwriteWorldGroup(
        gid, quad.world_cluster_id, cfg.split, cfg.template_family, cfg.direction, cfg.offset,
        cfg.write_depth, cfg.num_distractors, exs[0].trailing_unrelated_writes, pat, exs,
        _render_overwrite_example(multi_sp, tokenizer),
    )


def _build_group_for_cell(cfg: OverwriteConfig, group_idx: int, tokenizer: Tokenizer) -> OverwriteWorldGroup:
    d, u = cfg.write_depth, cfg.num_distractors
    if d == 1 and u == 2:
        return _build_depth1_u2_group(cfg, group_idx, tokenizer)
    if (d, u) in {(3, 2), (1, 4)}:
        return _render_quad_group(cfg, group_idx, _build_part311_quad(cfg, group_idx), query_slot=0, tokenizer=tokenizer)
    if (d, u) == (4, 2):
        quad = _build_two_flip_quad(cfg, "part42", (4, 2), group_idx, has_extra_obj=False)
        return _render_quad_group(cfg, group_idx, quad, query_slot=0, tokenizer=tokenizer)
    if (d, u) == (2, 4):
        quad = _build_two_flip_quad(cfg, "part42", (4, 2), group_idx, has_extra_obj=False)
        return _render_quad_group(cfg, group_idx, quad, query_slot=1, tokenizer=tokenizer)
    # Every `group_idx` gets its own independent world (`seed_idx = group_idx`), with `q_slot`
    # orthogonal to the 4-cycle lag schedule so `t_trail` is exact `(50% 0, 25% 1, 25% 2)`!
    q_slot = (group_idx // 4) % 2
    if (d, u) == (2, 2):
        quad = _build_two_flip_quad(cfg, "part22", (2, 2), group_idx, has_extra_obj=False)
    elif (d, u) == (3, 4):
        quad = _build_two_flip_quad(cfg, "part331", (3, 3), group_idx, has_extra_obj=True)
    else:
        quad = _build_two_flip_quad(cfg, "part44", (4, 4), group_idx, has_extra_obj=False)
    return _render_quad_group(cfg, group_idx, quad, query_slot=q_slot, tokenizer=tokenizer)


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
    return tuple(_build_group_for_cell(cfg, idx, tokenizer) for idx in range(cfg.num_groups))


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
        total_w = cfg.write_depth + cfg.num_distractors
        slot_perm = _sample_items(tuple(range(total_w)), total_w, gen)
        slots: list[tuple[str, str, int]] = [("", "", 0)] * total_w
        for k, sl in enumerate(sorted(slot_perm[: cfg.write_depth])):
            slots[sl] = (objs[0], cands[0], (idx + k) % 2)
        for k, sl in enumerate(sorted(slot_perm[cfg.write_depth :])):
            slots[sl] = (objs[1], cands[1 + (k % 3)], (idx + k) % 2)
        ending = _ENDING_CYCLE[idx % 4]
        evs = _assemble_multi_object_events(slots, ((objs[0], cands[1]), (objs[1], cands[0])), ending, cfg)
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


def _score_pred_against_example(pred: str, ex: OverwriteExample) -> float:
    if pred == ex.correct_answer:
        return 1.0
    if pred == ex.foil_answer:
        return 0.0
    return 0.5


def _score_query_blind_oracle(
    groups: tuple[OverwriteWorldGroup, ...],
    mode: Literal["positional", "object_slot", "most_freq_obj", "mention_obj"],
) -> tuple[float, float]:
    """Evaluate a query-blind oracle conditioned only on context structure `(n_writes, obj_counts, has_mention)`."""
    by_sig: dict[tuple[int, tuple[int, ...], bool], list[OverwriteExample]] = {}

    def _sig(ex: OverwriteExample) -> tuple[int, tuple[int, ...], bool]:
        writes = [ev for ev in ex.events if ev.kind == "write"]
        counts = tuple(sorted(Counter(ev.obj for ev in writes).values(), reverse=True))
        return (len(writes), counts, any(ev.kind == "mention" for ev in ex.events))

    for grp in groups:
        for ex in grp.examples:
            by_sig.setdefault(_sig(ex), []).append(ex)

    def _pred(ex: OverwriteExample, k: int) -> str:
        writes = [ev for ev in ex.events if ev.kind == "write"]
        if mode == "positional":
            return writes[k].person
        if mode == "object_slot":
            return interpret_last_write(ex.events, writes[k].obj)
        if mode == "most_freq_obj":
            counts = Counter(ev.obj for ev in writes)
            ranked = sorted(counts.keys(), key=lambda o: (-counts[o], next(i for i, e in enumerate(writes) if e.obj == o)))
            return interpret_last_write(ex.events, ranked[min(k, len(ranked) - 1)])
        mentions = [ev for ev in ex.events if ev.kind == "mention"]
        if mentions:
            return interpret_last_write(ex.events, mentions[min(k, len(mentions) - 1)].obj)
        return interpret_last_write(ex.events, writes[min(k, len(writes) - 1)].obj)

    best_k: dict[tuple[int, tuple[int, ...], bool], int] = {}
    for sig, exs in by_sig.items():
        n_choices = sig[0] if mode in {"positional", "object_slot"} else len(sig[1])
        best_idx, best_sc = 0, -1.0
        for k in range(n_choices):
            sc = sum(_score_pred_against_example(_pred(ex, k), ex) for ex in exs)
            if sc > best_sc:
                best_idx, best_sc = k, sc
        best_k[sig] = best_idx

    bin_sum = twin_sum = 0.0
    n_ex = n_twins = 0
    for grp in groups:
        scs = [_score_pred_against_example(_pred(ex, best_k[_sig(ex)]), ex) for ex in grp.examples]
        bin_sum += sum(scs)
        n_ex += len(scs)
        for a, b in ((0, 2), (1, 3)):
            twin_sum += scs[a] * scs[b]
            n_twins += 1
    return bin_sum / float(n_ex), twin_sum / float(n_twins)


def _score_prefix_no_final(ex: OverwriteExample) -> tuple[float, float]:
    """Evaluate query-aware prefix-only baseline discarding the final write of `O_q`."""
    q_writes = [ev.person for ev in ex.events if ev.kind == "write" and ev.obj == ex.queried_object]
    prefix = q_writes[:-1]
    pair = (ex.correct_answer, ex.foil_answer)
    in_pref = [p for p in prefix if p in pair]
    absent = [c for c in pair if c not in in_pref]
    if len(absent) == 1:
        bin_sc = 1.0 if absent[0] == ex.correct_answer else 0.0
    elif in_pref:
        bin_sc = 1.0 if in_pref[0] == ex.correct_answer else 0.0
    else:
        bin_sc = 0.5
    abs4 = [c for c in ex.candidates if c not in prefix]
    fw_sc = (1.0 / float(len(abs4))) if ex.correct_answer in abs4 else 0.0
    return bin_sc, fw_sc


def evaluate_overwrite_shortcuts(groups: tuple[OverwriteWorldGroup, ...]) -> OverwriteShortcutReport:
    """Evaluate all 5 shortcuts + prefix-only baseline + all 4 query-blind adversarial oracles."""
    if not groups:
        raise ValueError("groups must be non-empty")
    bin_sums = [0.0] * 6
    twin_sums = [0.0] * 6
    fw_pref_sum = 0.0
    n_ex = 0
    n_twins = 0
    for grp in groups:
        ex_scores = [_score_one_overwrite_shortcuts(ex) for ex in grp.examples]
        pref_scores = [_score_prefix_no_final(ex) for ex in grp.examples]
        for sc, psc in zip(ex_scores, pref_scores, strict=True):
            for k in range(5):
                bin_sums[k] += sc[k]
            bin_sums[5] += psc[0]
            fw_pref_sum += psc[1]
            n_ex += 1
        for a, b in ((0, 2), (1, 3)):
            for k in range(5):
                twin_sums[k] += ex_scores[a][k] * ex_scores[b][k]
            twin_sums[5] += pref_scores[a][0] * pref_scores[b][0]
            n_twins += 1
    qb_pos_b, qb_pos_t = _score_query_blind_oracle(groups, "positional")
    qb_obj_b, qb_obj_t = _score_query_blind_oracle(groups, "object_slot")
    qb_freq_b, qb_freq_t = _score_query_blind_oracle(groups, "most_freq_obj")
    qb_ment_b, qb_ment_t = _score_query_blind_oracle(groups, "mention_obj")
    return OverwriteShortcutReport(
        num_examples=n_ex,
        num_twin_pairs=n_twins,
        num_independent_world_clusters=len({g.world_cluster_id for g in groups}),
        first_binary=bin_sums[0] / float(n_ex),
        first_negation_binary=bin_sums[1] / float(n_ex),
        majority_binary=bin_sums[2] / float(n_ex),
        most_recent_value_binary=bin_sums[3] / float(n_ex),
        most_recent_comention_binary=bin_sums[4] / float(n_ex),
        prefix_no_final_binary=bin_sums[5] / float(n_ex),
        prefix_no_final_fourway=fw_pref_sum / float(n_ex),
        query_blind_positional_binary=qb_pos_b,
        query_blind_object_slot_binary=qb_obj_b,
        query_blind_most_freq_obj_binary=qb_freq_b,
        query_blind_mention_obj_binary=qb_ment_b,
        first_twin=twin_sums[0] / float(n_twins),
        first_negation_twin=twin_sums[1] / float(n_twins),
        majority_twin=twin_sums[2] / float(n_twins),
        most_recent_value_twin=twin_sums[3] / float(n_twins),
        most_recent_comention_twin=twin_sums[4] / float(n_twins),
        prefix_no_final_twin=twin_sums[5] / float(n_twins),
        query_blind_positional_twin=qb_pos_t,
        query_blind_object_slot_twin=qb_obj_t,
        query_blind_most_freq_obj_twin=qb_freq_t,
        query_blind_mention_obj_twin=qb_ment_t,
    )


@dataclass(frozen=True, slots=True)
class CarrierPrefixLookupReport:
    """Adversarial carrier-aware prefix lookup baseline (never reads the final write of `O_q`)."""

    num_train_keys: int
    num_ambiguous_train_keys: int
    num_eval_examples: int
    binary_acc: float
    twin_acc: float
    all_four_acc: float


type _CarrierPrefixKey = tuple[int, tuple[int, ...], tuple[int, ...], tuple[bool, ...], tuple[int, ...]]


def _carrier_id_from_clause(text: str) -> int:
    return 0 if any(v in text for v in (" held ", " went ", " took ", " came ")) else 1


def _carrier_prefix_features_and_label(ex: OverwriteExample) -> tuple[_CarrierPrefixKey, int]:
    writes = [ev for ev in ex.events if ev.kind == "write"]
    obj_counts = Counter(ev.obj for ev in writes)
    q_writes = [ev for ev in writes if ev.obj == ex.queried_object]
    prefix_evs = q_writes[:-1]
    pair = (ex.correct_answer, ex.foil_answer)
    first_in_pref = next((ev.person for ev in prefix_evs if ev.person in pair), None)
    if first_in_pref is not None:
        c0 = first_in_pref
        c1 = pair[1] if pair[0] == c0 else pair[0]
    else:
        c0, c1 = sorted(pair)
    rel_pref = tuple(0 if ev.person == c0 else (1 if ev.person == c1 else 2) for ev in prefix_evs)
    pref_cars = tuple(_carrier_id_from_clause(ev.text) for ev in prefix_evs)
    last3_occ = tuple(ev.obj == ex.queried_object for ev in writes[-3:])
    sing_cars = tuple(_carrier_id_from_clause(ev.text) for ev in writes if obj_counts[ev.obj] == 1)
    key: _CarrierPrefixKey = (len(writes), rel_pref, pref_cars, last3_occ, sing_cars)
    label = 0 if ex.correct_answer == c0 else 1
    return key, label


def evaluate_carrier_prefix_lookup(
    train_groups: tuple[OverwriteWorldGroup, ...],
    eval_groups: tuple[OverwriteWorldGroup, ...],
) -> CarrierPrefixLookupReport:
    """Fit carrier-aware prefix lookup strictly on `train_groups` and evaluate on `eval_groups`."""
    if not train_groups or not eval_groups:
        raise ValueError("train_groups and eval_groups must be non-empty")
    counts: dict[_CarrierPrefixKey, list[int]] = {}
    for grp in train_groups:
        for ex in grp.examples:
            key, lbl = _carrier_prefix_features_and_label(ex)
            bucket = counts.setdefault(key, [0, 0])
            bucket[lbl] += 1

    ambig = sum(1 for c0, c1 in counts.values() if c0 > 0 and c1 > 0)
    bin_sum = twin_sum = all4_sum = 0.0
    n_ex = n_twins = 0
    for grp in eval_groups:
        scs: list[float] = []
        for ex in grp.examples:
            key, lbl = _carrier_prefix_features_and_label(ex)
            c0, c1 = counts.get(key, [0, 0])
            sc = 0.5 if c0 == c1 else (1.0 if (0 if c0 > c1 else 1) == lbl else 0.0)
            scs.append(sc)
            bin_sum += sc
            n_ex += 1
        for a, b in ((0, 2), (1, 3)):
            twin_sum += scs[a] * scs[b]
            n_twins += 1
        all4_sum += scs[0] * scs[1] * scs[2] * scs[3]
    return CarrierPrefixLookupReport(
        num_train_keys=len(counts),
        num_ambiguous_train_keys=ambig,
        num_eval_examples=n_ex,
        binary_acc=bin_sum / float(n_ex),
        twin_acc=twin_sum / float(n_twins),
        all_four_acc=all4_sum / float(len(eval_groups)),
    )


def summarize_token_lag_by_cell(
    groups: tuple[OverwriteWorldGroup, ...],
) -> dict[str, dict[str, float]]:
    """Summarize actual token lag `last_write_to_query_tokens` mean/min/max per `(d, u)` cell."""
    by_cell: dict[str, list[int]] = {}
    for grp in groups:
        ckey = f"d{grp.write_depth}_u{grp.num_distractors}"
        by_cell.setdefault(ckey, []).extend(ex.last_write_to_query_tokens for ex in grp.examples)
    return {
        ckey: {
            "mean": round(sum(vals) / float(len(vals)), 3),
            "min": float(min(vals)),
            "max": float(max(vals)),
        }
        for ckey, vals in sorted(by_cell.items())
    }
