"""Stage 3 reproducible recursive geometric specialization & joint adaptation runner (P1).

Implements the Codex-reviewed Stage 3 protocol (`src/aro/SCALING.md` sec. 2.5):
  - Strictly training-only synthetic reasoning curriculum (`J0` through `J5`) using ONLY
    `STEP23_SEEN_*` vocabulary and Family-0 (`is_heldout=False`) templates, with `P=4`,
    `D>=3`, `U>=4`, and all `DEV_*` / `TEST_*` pools certified strictly excluded.
  - Sequential ablation ladder (`J0` fwd atomic -> `J1` bidir multi-rel -> `J2` P=1..3 +
    matched hop/boundary supervision -> `J3` + write-gate calibration -> `J4` + occurrence-
    address pointers -> `J5` + pure-algebraic Sim(N)-equivariant adaptive halting).
  - Two-phase adaptation from any pretrained `ARO-W`, `ARO-WB`, `ARO-C`, or `GPT` parent:
      Phase A: frozen-backbone specialization (`after_frozen.pt`)
      Phase B: joint LM + synthetic adaptation (`after_joint.pt`)
    with separate LM, synthetic, intermediate-hop, boundary, write-gate, and halting loss
    accounting plus strict IEEE FP32/FP64 precision and exact `load_lm_checkpoint` artifacts.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch
from tokenizers import Tokenizer

from aro.cli import load_lm_checkpoint
from aro.data.deep_reasoning_templates import (
    DEV_ADJS,
    DEV_ANIMALS,
    DEV_CONTAINERS,
    DEV_LOCATIONS,
    DEV_OBJECTS,
    DEV_PEOPLE,
    DEV_VERBS,
    PREPS,
    RELATION_TEMPLATES,
    STEP23_ALL_SEEN_WORDS,
    TEST_ADJS,
    TEST_ANIMALS,
    TEST_CONTAINERS,
    TEST_LOCATIONS,
    TEST_OBJECTS,
    TEST_PEOPLE,
    TEST_VERBS,
    UNSEEN_COLORS,
    SplitLexicon,
    get_lexicon,
)
from aro.data.scaling_corpus import sha256_file, verify_corpus_manifest
from aro.geometry import (
    alg_gap_log_z,
    alg_gap_nll,
    alg_positive,
    safe_div,
    work_float_dtype,
)
from aro.models.aro_lm import AROLanguageModel, compute_lm_loss
from aro.models.baselines import StandardGPTBaseline
from aro.nn_utils import (
    backward_loss,
    build_adamw,
    build_adamw_groups,
    configure_cpu_threads,
    configure_highest_precision,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
    step_optimizer,
)
from aro.recursive_mediator import RecursiveRunOptions
from aro.train.train_lm import WsdSchedule, load_token_tensor, next_packed_batch, wsd_lr

if TYPE_CHECKING:
    from torch import Tensor

    from aro.data.deep_reasoning_templates import RelationKind
    from aro.geometry import EmergentSpatialFrame
    from aro.nn_utils import PrecisionMode
    from aro.recursive_mediator import RecursiveBranchTrace

type AdaptStage = Literal["j0", "j1", "j2", "j3", "j4", "j5"]
type AdaptControlMode = Literal["recursive_aro", "flat_aro", "gpt"]

_VALID_STAGES: frozenset[str] = frozenset({"j0", "j1", "j2", "j3", "j4", "j5"})
_VALID_CONTROLS: frozenset[str] = frozenset({"recursive_aro", "flat_aro", "gpt"})
_HELD_OUT_EVAL_WORDS: frozenset[str] = frozenset(
    DEV_ANIMALS
    + DEV_PEOPLE
    + DEV_OBJECTS
    + DEV_CONTAINERS
    + DEV_LOCATIONS
    + DEV_VERBS
    + DEV_ADJS
    + TEST_ANIMALS
    + TEST_PEOPLE
    + TEST_OBJECTS
    + TEST_CONTAINERS
    + TEST_LOCATIONS
    + TEST_VERBS
    + TEST_ADJS
    + UNSEEN_COLORS
)


@dataclass(frozen=True, slots=True)
class RecursiveAdaptSpec:
    """Strictly validated JSON-serializable specification for one Stage 3 adaptation run."""

    run_name: str
    parent_checkpoint: str
    corpus_subdir: str
    tokenizer_path: str = "scaling_v1/tokenizer_v2_lossless_4096.json"
    stage: AdaptStage = "j3"
    control_mode: AdaptControlMode = "recursive_aro"
    seed: int = 42
    aux_seed: int | None = None
    recursive_rounds: int = 3
    recursive_hops: int | None = None
    recursive_channels: int = 24
    recursive_struct_heads: int = 4
    use_relation_match: bool = True
    recursive_ctx_norm: bool = False
    staged_curriculum: bool = False
    phase_a_steps: int = 0
    spatial_dim_invariant_init: bool = True
    frozen_steps: int = 750
    joint_steps: int = 450
    lm_batch_size: int = 32
    lm_seq_len: int = 128
    synth_batch_size: int = 16
    frozen_lr: float = 3e-3
    frozen_warmup_steps: int = 50
    frozen_cooldown_steps: int = 75
    joint_backbone_lr: float = 3e-4
    joint_recursive_lr: float = 1e-3
    joint_warmup_steps: int = 30
    joint_cooldown_steps: int = 45
    weight_decay: float = 0.05
    beta2: float = 0.999
    grad_clip: float = 1.0
    synth_loss_weight: float = 1.0
    hop_loss_weight: float = 0.5
    boundary_loss_weight: float = 0.25
    gate_loss_weight: float = 0.5
    halt_loss_weight: float = 0.25
    prose_gate_weight: float = 0.5
    eval_every: int = 150
    eval_batches: int = 8
    precision: PrecisionMode = "fp32"
    gpu: str = "L40S"

    @property
    def resolved_aux_seed(self) -> int:
        """Deterministic seed for freshly initialized recursive parameters."""
        return 3000 + self.seed if self.aux_seed is None else self.aux_seed

    @property
    def resolved_recursive_hops(self) -> int:
        """Default hop budget: `1` for atomic `J0/J1`, `3` for multi-hop `J2..J5`."""
        if self.recursive_hops is not None:
            return self.recursive_hops
        return 1 if self.stage in {"j0", "j1"} else 3

    @property
    def use_hop_supervision(self) -> bool:
        """Whether matched intermediate-hop and query-boundary losses are active (`J2..J5`)."""
        return self.stage in {"j2", "j3", "j4", "j5"}

    @property
    def use_gate_calibration(self) -> bool:
        """Whether explicit prose/unanswerable/answerable write-gate calibration is active (`J3..J5`)."""
        return self.stage in {"j3", "j4", "j5"}

    @property
    def use_addr_pointers(self) -> bool:
        """Whether occurrence-simplex address pointers are enabled (`J4..J5`)."""
        return self.stage in {"j4", "j5"}

    @property
    def use_adaptive_halt(self) -> bool:
        """Whether pure-algebraic affine adaptive halting is enabled (`J5`)."""
        return self.stage == "j5"

    @property
    def supervision_types(self) -> tuple[str, ...]:
        """Exact list of active supervision signals for transparent control comparisons."""
        if self.control_mode != "recursive_aro":
            return ("lm", "synth_ans")
        tags = ["lm", "synth_ans"]
        if self.use_hop_supervision:
            tags.extend(("hop", "boundary"))
        if self.use_gate_calibration:
            tags.append("gate")
        if self.use_adaptive_halt:
            tags.append("halt")
        return tuple(tags)

    def to_payload(self) -> dict[str, object]:
        """Serialize this specification to a plain JSON-safe dictionary."""
        return asdict(self)

    @staticmethod
    def from_payload(raw: dict[str, object]) -> RecursiveAdaptSpec:
        """Reconstruct a validated `RecursiveAdaptSpec`, rejecting unknown keys and bad enums."""
        allowed = {f.name for f in fields(RecursiveAdaptSpec)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"Unknown RecursiveAdaptSpec keys: {unknown}")
        stage_raw = str(raw.get("stage", "j3"))
        if stage_raw not in _VALID_STAGES:
            raise ValueError(f"Unsupported stage {stage_raw!r}; expected {sorted(_VALID_STAGES)}")
        ctrl_raw = str(raw.get("control_mode", "recursive_aro"))
        if ctrl_raw not in _VALID_CONTROLS:
            raise ValueError(
                f"Unsupported control_mode {ctrl_raw!r}; expected {sorted(_VALID_CONTROLS)}"
            )
        prec_raw = str(raw.get("precision", "fp32"))
        if prec_raw not in {"fp64", "fp32"}:
            raise ValueError(f"Unsupported precision {prec_raw!r}; expected 'fp64' or 'fp32'")
        aux_raw = raw.get("aux_seed")
        hops_raw = raw.get("recursive_hops")
        return RecursiveAdaptSpec(
            run_name=str(raw["run_name"]),
            parent_checkpoint=str(raw["parent_checkpoint"]),
            corpus_subdir=str(raw["corpus_subdir"]),
            tokenizer_path=str(raw.get("tokenizer_path", "scaling_v1/tokenizer_v2_lossless_4096.json")),
            stage=cast("AdaptStage", stage_raw),
            control_mode=cast("AdaptControlMode", ctrl_raw),
            seed=int(str(raw.get("seed", 42))),
            aux_seed=int(str(aux_raw)) if aux_raw is not None else None,
            recursive_rounds=int(str(raw.get("recursive_rounds", 3))),
            recursive_hops=int(str(hops_raw)) if hops_raw is not None else None,
            recursive_channels=int(str(raw.get("recursive_channels", 24))),
            recursive_struct_heads=int(str(raw.get("recursive_struct_heads", 4))),
            use_relation_match=bool(raw.get("use_relation_match", True)),
            recursive_ctx_norm=bool(raw.get("recursive_ctx_norm")),
            staged_curriculum=bool(raw.get("staged_curriculum")),
            phase_a_steps=int(str(raw.get("phase_a_steps", 0))),
            spatial_dim_invariant_init=bool(raw.get("spatial_dim_invariant_init", True)),
            frozen_steps=int(str(raw.get("frozen_steps", 750))),
            joint_steps=int(str(raw.get("joint_steps", 450))),
            lm_batch_size=int(str(raw.get("lm_batch_size", 32))),
            lm_seq_len=int(str(raw.get("lm_seq_len", 128))),
            synth_batch_size=int(str(raw.get("synth_batch_size", 16))),
            frozen_lr=float(str(raw.get("frozen_lr", 3e-3))),
            frozen_warmup_steps=int(str(raw.get("frozen_warmup_steps", 50))),
            frozen_cooldown_steps=int(str(raw.get("frozen_cooldown_steps", 75))),
            joint_backbone_lr=float(str(raw.get("joint_backbone_lr", 3e-4))),
            joint_recursive_lr=float(str(raw.get("joint_recursive_lr", 1e-3))),
            joint_warmup_steps=int(str(raw.get("joint_warmup_steps", 30))),
            joint_cooldown_steps=int(str(raw.get("joint_cooldown_steps", 45))),
            weight_decay=float(str(raw.get("weight_decay", 0.05))),
            beta2=float(str(raw.get("beta2", 0.999))),
            grad_clip=float(str(raw.get("grad_clip", 1.0))),
            synth_loss_weight=float(str(raw.get("synth_loss_weight", 1.0))),
            hop_loss_weight=float(str(raw.get("hop_loss_weight", 0.5))),
            boundary_loss_weight=float(str(raw.get("boundary_loss_weight", 0.25))),
            gate_loss_weight=float(str(raw.get("gate_loss_weight", 0.5))),
            halt_loss_weight=float(str(raw.get("halt_loss_weight", 0.25))),
            prose_gate_weight=float(str(raw.get("prose_gate_weight", 0.5))),
            eval_every=int(str(raw.get("eval_every", 150))),
            eval_batches=int(str(raw.get("eval_batches", 8))),
            precision="fp64" if prec_raw == "fp64" else "fp32",
            gpu=str(raw.get("gpu", "L40S")),
        )


@dataclass(frozen=True, slots=True)
class CurriculumContext:
    """Bundled certified training-only lexicon, token map, and tokenizer."""

    lex: SplitLexicon
    word_to_id: dict[str, int]
    tokenizer: Tokenizer


@dataclass(frozen=True, slots=True)
class SynthExample:
    """One tokenized training-only synthetic reasoning episode with exact hop & boundary labels."""

    prompt_ids: tuple[int, ...]
    fact_prefix_len: int
    hop_target_ids: tuple[int, ...]
    answer_token_id: int
    is_answerable: bool
    task_kind: str


@dataclass(frozen=True, slots=True)
class SynthBatch:
    """Right-padded batch of synthetic episodes ready for strictly causal scoring."""

    input_ids: Tensor  # (B, S)
    valid_mask: Tensor  # (B, S)
    answer_pos: Tensor  # (B,)
    fact_prefix_pos: Tensor  # (B,)
    hop_targets: Tensor  # (B, max_hops), -1 where inactive
    path_lens: Tensor  # (B,)
    answer_ids: Tensor  # (B,)
    is_answerable: Tensor  # (B,) bool
    n_tokens: int


@dataclass(frozen=True, slots=True)
class AdaptLogEntry:
    """Separate LM, synthetic, hop, boundary, write-gate, and halting telemetry record."""

    phase: Literal["frozen", "joint"]
    step: int
    lm_tokens_seen: int
    synth_tokens_seen: int
    synth_examples_seen: int
    lr_backbone: float
    lr_recursive: float
    lm_loss: float
    synth_ans_loss: float
    hop_loss: float
    boundary_loss: float
    gate_loss: float
    halt_loss: float
    total_loss: float
    grad_norm: float
    dev_lm_nll: float
    mean_prose_gate: float
    mean_answerable_gate: float
    mean_unanswerable_gate: float
    ema_synth_ans_loss: float = 0.0
    ema_hop_loss: float = 0.0


@dataclass(frozen=True, slots=True)
class RecursiveAdaptResult:
    """Complete structured summary returned after Stage 3 adaptation."""

    run_name: str
    stage: AdaptStage
    control_mode: AdaptControlMode
    model_kind: Literal["aro", "gpt"]
    gpu_requested: str
    gpu_actual: str
    precision: PrecisionMode
    actual_dtype: str
    tf32_matmul_enabled: bool
    num_params: int
    parent_dev_lm_nll: float
    after_frozen_dev_lm_nll: float
    after_joint_dev_lm_nll: float
    lm_nll_delta: float
    lm_tokens_seen: int
    synth_tokens_seen: int
    synth_examples_seen: int
    supervision_types: tuple[str, ...]
    clipped_steps: int
    frozen_clipped_steps: int
    joint_clipped_steps: int
    elapsed_seconds: float
    peak_vram_mib: float
    after_frozen_checkpoint: str | None
    after_joint_checkpoint: str
    history: tuple[AdaptLogEntry, ...]
    gate_a_metrics: dict[str, float] | None = None


def certify_training_lexicon(lex: SplitLexicon) -> None:
    """Assert that every word in `lex` belongs strictly to `STEP23_ALL_SEEN_WORDS` and zero eval pools."""
    all_words = set(
        lex.animals
        + lex.people
        + lex.objects
        + lex.containers
        + lex.locations
        + lex.colors
        + lex.verbs
        + lex.adjectives
    )
    leaked = sorted(all_words & _HELD_OUT_EVAL_WORDS)
    if leaked:
        raise ValueError(f"Training lexicon overlaps held-out DEV/TEST eval words: {leaked}")
    unseen = sorted(all_words - STEP23_ALL_SEEN_WORDS)
    if unseen:
        raise ValueError(f"Training lexicon contains words outside STEP23_ALL_SEEN_WORDS: {unseen}")


def build_curriculum_context(tokenizer: Tokenizer) -> CurriculumContext:
    """Build and certify the training-only lexicon, mapping every single-BPE word to its ID."""
    base = get_lexicon("id_regression")
    certify_training_lexicon(base)
    word_to_id: dict[str, int] = {}

    def _filter_pool(words: tuple[str, ...]) -> tuple[str, ...]:
        kept: list[str] = []
        for w in words:
            ids = tokenizer.encode(" " + w).ids
            if len(ids) == 1:
                kept.append(w)
                word_to_id[w] = int(ids[0])
        return tuple(kept)

    filtered = SplitLexicon(
        split="id_regression",
        pool_split="dev",
        animals=_filter_pool(base.animals),
        people=_filter_pool(base.people),
        objects=_filter_pool(base.objects),
        containers=_filter_pool(base.containers),
        locations=_filter_pool(base.locations),
        colors=_filter_pool(base.colors),
        verbs=_filter_pool(base.verbs),
        adjectives=_filter_pool(base.adjectives),
        preps=PREPS,
        colors_overlap_step3=True,
    )
    min_sizes = {
        "animals": len(filtered.animals),
        "people": len(filtered.people),
        "objects": len(filtered.objects),
        "containers": len(filtered.containers),
        "locations": len(filtered.locations),
        "colors": len(filtered.colors),
        "verbs": len(filtered.verbs),
    }
    too_small = {k: v for k, v in min_sizes.items() if v < 4}
    if too_small:
        raise ValueError(f"Tokenizer lacks >=4 single-token training words in pools: {too_small}")
    return CurriculumContext(lex=filtered, word_to_id=word_to_id, tokenizer=tokenizer)


def _pick(pool: tuple[str, ...], count: int, gen: torch.Generator) -> tuple[str, ...]:
    perm = torch.randperm(len(pool), generator=gen)
    return tuple(pool[int(perm[i].item())] for i in range(count))


def _rand_int(high: int, gen: torch.Generator) -> int:
    return int(torch.randint(0, high, (1,), generator=gen).item())


def _randperm_indices(n: int, gen: torch.Generator) -> list[int]:
    perm = torch.randperm(n, generator=gen)
    return [int(perm[i].item()) for i in range(n)]


def _encode_episode(
    ctx: CurriculumContext,
    clauses: list[str],
    question: str,
    hop_words: tuple[str, ...],
    task_kind: str,
) -> SynthExample:
    facts_str = " ".join(clauses)
    fact_ids = ctx.tokenizer.encode(facts_str).ids
    full_ids = ctx.tokenizer.encode(f"{facts_str} {question}").ids
    hop_ids = tuple(ctx.word_to_id[w] for w in hop_words)
    return SynthExample(
        prompt_ids=tuple(int(i) for i in full_ids),
        fact_prefix_len=len(fact_ids),
        hop_target_ids=hop_ids,
        answer_token_id=hop_ids[-1] if hop_ids else 0,
        is_answerable=bool(hop_ids),
        task_kind=task_kind,
    )


def _sample_atomic_pairs(
    lex: SplitLexicon, rel: RelationKind, k: int, gen: torch.Generator
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    if rel == "color":
        return _pick(lex.objects, k, gen), _pick(lex.colors, k, gen), ""
    if rel == "possession":
        return _pick(lex.people, k, gen), _pick(lex.objects, k, gen), ""
    if rel == "containment":
        return _pick(lex.objects, k, gen), _pick(lex.containers, k, gen), ""
    if rel == "location":
        return _pick(lex.people, k, gen), _pick(lex.locations, k, gen), ""
    ents = _pick(lex.animals, 2 * k, gen)
    return ents[:k], ents[k:], _pick(lex.verbs, 1, gen)[0]


def _gen_atomic(
    ctx: CurriculumContext,
    gen: torch.Generator,
    *,
    bidirectional: bool,
    multi_rel: bool,
) -> SynthExample:
    rels: tuple[RelationKind, ...] = (
        ("color", "possession", "containment", "location", "action")
        if multi_rel
        else ("color", "action")
    )
    rel = rels[_rand_int(len(rels), gen)]
    k = 2 + _rand_int(2, gen)
    heads, tails, verb = _sample_atomic_pairs(ctx.lex, rel, k, gen)
    tmpl = RELATION_TEMPLATES[rel][0]  # Family-0 seen template ONLY (`is_heldout=False`)
    clauses = [
        tmpl.fact_fmt.format(head=heads[i], tail=tails[i], verb=verb)
        for i in _randperm_indices(k, gen)
    ]
    q_idx = _rand_int(k, gen)
    is_inv = bidirectional and (_rand_int(2, gen) == 1)
    q_fmt = tmpl.inv_query_fmt if is_inv else tmpl.fwd_query_fmt
    ans = heads[q_idx] if is_inv else tails[q_idx]
    return _encode_episode(
        ctx, clauses, q_fmt.format(head=heads[q_idx], tail=tails[q_idx], verb=verb), (ans,), "atomic"
    )


def _sample_join_spec(
    lex: SplitLexicon,
    depth: int,
    gen: torch.Generator,
) -> tuple[list[tuple[str, ...]], tuple[RelationKind, ...], bool]:
    k = 2
    same_rel = _rand_int(2, gen) == 0
    if same_rel:
        objs, locs = _pick(lex.objects, k, gen), _pick(lex.locations, k, gen)
        conts = _pick(lex.containers, k * (depth - 1), gen)
        layers = [objs, *(conts[lvl * k : (lvl + 1) * k] for lvl in range(depth - 1)), locs]
        return layers, tuple("containment" for _ in range(depth)), True
    if depth == 2:
        return (
            [_pick(lex.people, k, gen), _pick(lex.objects, k, gen), _pick(lex.colors, k, gen)],
            ("possession", "color"),
            False,
        )
    return (
        [
            _pick(lex.people, k, gen),
            _pick(lex.objects, k, gen),
            _pick(lex.containers, k, gen),
            _pick(lex.colors, k, gen),
        ],
        ("possession", "containment", "color"),
        False,
    )


def _gen_join(ctx: CurriculumContext, gen: torch.Generator, *, depth: int) -> SynthExample:
    layers, rels, same_rel = _sample_join_spec(ctx.lex, depth, gen)
    clauses = [
        RELATION_TEMPLATES[rel][0].fact_fmt.format(
            head=layers[lvl][p], tail=layers[lvl + 1][p], verb=""
        )
        for lvl, rel in enumerate(rels)
        for p in range(2)
    ]
    shuffled = [clauses[i] for i in _randperm_indices(len(clauses), gen)]
    q_path = _rand_int(2, gen)
    if _rand_int(2, gen) == 1:
        start = layers[-1][q_path]
        hops = tuple(layers[lvl][q_path] for lvl in range(depth - 1, -1, -1))
        q = f"Which item ended up in the {start}? The" if same_rel else f"Who had the {start} thing?"
    else:
        start = layers[0][q_path]
        hops = tuple(layers[lvl][q_path] for lvl in range(1, depth + 1))
        q = f"Where did the {start} go? In the" if same_rel else f"What color matched {start}? It was"
    return _encode_episode(ctx, shuffled, q, hops, f"join{depth}")


def _render_syntax_stack(
    st: tuple[str, ...], verbs: tuple[str, ...], depth: int, *, is_flat: bool
) -> str:
    if is_flat or depth == 0:
        parts = [f"The {st[0]} {verbs[0]} the {st[-1]}."]
        for lvl in range(1, depth + 1):
            parts.append(f"The {st[lvl]} {verbs[lvl]} the {st[lvl - 1]}.")
        return " ".join(parts)
    head_chain = [f"The {st[0]}", *(f"that the {st[lvl]}" for lvl in range(1, depth + 1))]
    verb_tail = [verbs[lvl] for lvl in range(depth, -1, -1)]
    return " ".join([*head_chain, *verb_tail, f"the {st[-1]}."])


def _gen_syntax(ctx: CurriculumContext, gen: torch.Generator) -> SynthExample:
    # Strictly D in {0, 1, 2} (`D>=3` held out for structural extrapolation).
    depth = _rand_int(3, gen)
    n_per = depth + 2
    ents = _pick(ctx.lex.animals, 2 * n_per, gen)
    stacks = (ents[:n_per], ents[n_per:])
    verbs = _pick(ctx.lex.verbs, depth + 1, gen)
    is_flat = _rand_int(2, gen) == 1
    clauses = [_render_syntax_stack(st, verbs, depth, is_flat=is_flat) for st in stacks]

    st_q = stacks[_rand_int(2, gen)]
    q_depth = _rand_int(depth + 1, gen)
    subj = st_q[0] if q_depth == 0 else st_q[q_depth]
    obj = st_q[-1] if q_depth == 0 else st_q[q_depth - 1]
    tmpl = RELATION_TEMPLATES["action"][0]
    is_inv = _rand_int(2, gen) == 1
    q_fmt = tmpl.inv_query_fmt if is_inv else tmpl.fwd_query_fmt
    ans = subj if is_inv else obj
    return _encode_episode(
        ctx, clauses, q_fmt.format(head=subj, tail=obj, verb=verbs[q_depth]), (ans,), "syntax"
    )


def _gen_state_reassignment(
    ctx: CurriculumContext, n_updates: int, gen: torch.Generator
) -> SynthExample:
    objs = _pick(ctx.lex.objects, 2, gen)
    cols = _pick(ctx.lex.colors, 4, gen)
    clauses = [f"The {objs[0]} was painted {cols[0]}.", f"The {objs[1]} was painted {cols[1]}."]
    val_map = {objs[0]: cols[0], objs[1]: cols[1]}
    same_target = n_updates == 2 and _rand_int(2, gen) == 1
    first_idx = _rand_int(2, gen)
    for u in range(n_updates):
        it = objs[first_idx] if same_target else objs[(first_idx + u) % 2]
        nc = cols[2 + u]
        clauses.append(f"The {it} was painted {nc}.")
        val_map[it] = nc
    q_item = objs[first_idx] if same_target else objs[_rand_int(2, gen)]
    return _encode_episode(ctx, clauses, f"Now the {q_item} was", (val_map[q_item],), "state")


def _gen_state(ctx: CurriculumContext, gen: torch.Generator) -> SynthExample:
    # Strictly U in {0, 1, 2} (`U>=4` held out for structural extrapolation); includes
    # repeated same-entity overwrites when `n_updates == 2`.
    n_updates = _rand_int(3, gen)
    subtask = _rand_int(3, gen)
    if subtask == 0:
        return _gen_state_reassignment(ctx, n_updates, gen)

    people = _pick(ctx.lex.people, 4, gen)
    objs = _pick(ctx.lex.objects, 2, gen)
    locs = _pick(ctx.lex.locations, 4, gen)
    clauses: list[str] = []
    if subtask == 2:
        loc_t = RELATION_TEMPLATES["location"][0]
        clauses.extend(loc_t.fact_fmt.format(head=people[i], tail=locs[i], verb="") for i in range(4))
    clauses.extend([f"First, {people[0]} held the {objs[0]}.", f"First, {people[1]} held the {objs[1]}."])
    owners = {objs[0]: people[0], objs[1]: people[1]}
    same_target = n_updates == 2 and _rand_int(2, gen) == 1
    first_idx = _rand_int(2, gen)
    for u in range(n_updates):
        it = objs[first_idx] if same_target else objs[(first_idx + u) % 2]
        nxt_p = people[2 + u]
        clauses.append(f"{owners[it]} gave the {it} to {nxt_p}.")
        owners[it] = nxt_p
    q_item = objs[first_idx] if same_target else objs[_rand_int(2, gen)]
    fin_owner = owners[q_item]
    if subtask == 2:
        return _encode_episode(
            ctx,
            clauses,
            f"Now where was the owner of the {q_item}? In the",
            (fin_owner, locs[people.index(fin_owner)]),
            "state",
        )
    return _encode_episode(ctx, clauses, f"Now who held the {q_item}?", (fin_owner,), "state")


def _gen_unanswerable(ctx: CurriculumContext, gen: torch.Generator) -> SynthExample:
    objs = _pick(ctx.lex.objects, 3, gen)
    cols = _pick(ctx.lex.colors, 2, gen)
    tmpl = RELATION_TEMPLATES["color"][0]
    clauses = [
        tmpl.fact_fmt.format(head=objs[0], tail=cols[0], verb=""),
        tmpl.fact_fmt.format(head=objs[1], tail=cols[1], verb=""),
    ]
    question = tmpl.fwd_query_fmt.format(head=objs[2], tail=cols[0], verb="")
    return _encode_episode(ctx, clauses, question, (), "unanswerable")


def generate_synth_example(
    stage: AdaptStage | Literal["atomic_p2"],
    ctx: CurriculumContext,
    gen: torch.Generator,
) -> SynthExample:
    """Sample one strictly training-only synthetic reasoning episode for `stage` (`J0..J5`)."""
    if stage == "atomic_p2":
        return (
            _gen_atomic(ctx, gen, bidirectional=True, multi_rel=True)
            if _rand_int(2, gen) == 0
            else _gen_join(ctx, gen, depth=2)
        )
    if stage == "j0":
        return _gen_atomic(ctx, gen, bidirectional=False, multi_rel=False)
    if stage == "j1":
        return _gen_atomic(ctx, gen, bidirectional=True, multi_rel=True)
    u = float(torch.rand((), generator=gen).item())
    if u < 0.25:
        ex = _gen_atomic(ctx, gen, bidirectional=True, multi_rel=True)
    elif u < 0.50:
        ex = _gen_join(ctx, gen, depth=2)
    elif u < 0.70:
        ex = _gen_join(ctx, gen, depth=3)
    elif u < 0.85:
        ex = _gen_syntax(ctx, gen)
    elif u < 0.95:
        ex = _gen_state(ctx, gen)
    else:
        ex = _gen_unanswerable(ctx, gen)
    return ex


_SYNTH_SEQ_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 160, 192, 256)


def bucket_synth_seq_len(raw_len: int) -> int:
    """Round `raw_len` up to the smallest fixed synthetic length bucket (overflow passes through)."""
    for bucket in _SYNTH_SEQ_BUCKETS:
        if raw_len <= bucket:
            return bucket
    return raw_len


def sample_synth_batch(
    stage: AdaptStage | Literal["atomic_p2"],
    batch_size: int,
    max_hops: int,
    ctx: CurriculumContext,
    gen: torch.Generator,
) -> SynthBatch:
    """Build one bucket-padded `SynthBatch` of `batch_size` training-only reasoning episodes."""
    examples = [generate_synth_example(stage, ctx, gen) for _ in range(batch_size)]
    max_len = bucket_synth_seq_len(max(len(ex.prompt_ids) for ex in examples))
    input_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    valid_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    answer_pos = torch.zeros((batch_size,), dtype=torch.long)
    fact_prefix_pos = torch.zeros((batch_size,), dtype=torch.long)
    hop_targets = torch.full((batch_size, max_hops), -1, dtype=torch.long)
    path_lens = torch.zeros((batch_size,), dtype=torch.long)
    answer_ids = torch.zeros((batch_size,), dtype=torch.long)
    is_answerable = torch.zeros((batch_size,), dtype=torch.bool)
    n_tokens = 0
    for idx, ex in enumerate(examples):
        seq_l = len(ex.prompt_ids)
        n_tokens += seq_l
        input_ids[idx, :seq_l] = torch.tensor(ex.prompt_ids, dtype=torch.long)
        valid_mask[idx, :seq_l] = True
        answer_pos[idx] = seq_l - 1
        fact_prefix_pos[idx] = min(ex.fact_prefix_len, seq_l - 1)
        answer_ids[idx] = ex.answer_token_id
        is_answerable[idx] = ex.is_answerable
        path_lens[idx] = len(ex.hop_target_ids)
        for h_i, tid in enumerate(ex.hop_target_ids[:max_hops]):
            hop_targets[(idx, h_i)] = tid
    return SynthBatch(
        input_ids=input_ids,
        valid_mask=valid_mask,
        answer_pos=answer_pos,
        fact_prefix_pos=fact_prefix_pos,
        hop_targets=hop_targets,
        path_lens=path_lens,
        answer_ids=answer_ids,
        is_answerable=is_answerable,
        n_tokens=n_tokens,
    )


def attach_recursive_branch(
    parent: AROLanguageModel | StandardGPTBaseline,
    spec: RecursiveAdaptSpec,
) -> AROLanguageModel | StandardGPTBaseline:
    """Attach (or preserve) a `RecursiveMediatorBranch` on `parent`, or pass through controls."""
    if spec.control_mode == "gpt":
        if not isinstance(parent, StandardGPTBaseline):
            raise TypeError("control_mode='gpt' requires a StandardGPTBaseline parent checkpoint")
        return parent
    if not isinstance(parent, AROLanguageModel):
        raise TypeError(f"control_mode={spec.control_mode!r} requires an AROLanguageModel parent")
    if spec.control_mode == "flat_aro":
        return parent

    new_cfg = replace(
        parent.cfg,
        use_recursive_mediator=True,
        recursive_rounds=spec.recursive_rounds,
        recursive_hops=spec.resolved_recursive_hops,
        recursive_channels=spec.recursive_channels,
        recursive_struct_heads=spec.recursive_struct_heads,
        recursive_use_addr_pointers=spec.use_addr_pointers,
        recursive_learned_boundary=True,
        recursive_evidence_gate=True,
        recursive_use_contextual_struct=True,
        recursive_adaptive_halt=spec.use_adaptive_halt,
        recursive_use_relation_match=spec.use_relation_match,
        recursive_ctx_norm=spec.recursive_ctx_norm,
    )
    # Initialize recursive parameters via a spatial_dim=1 reference when `spatial_dim_invariant_init`
    # is enabled so changing `N` (e.g. 8 -> 16) preserves bitwise-identical shared recursive weights.
    ref_rec_state: dict[str, Tensor] = {}
    if spec.spatial_dim_invariant_init:
        ref_cfg = replace(new_cfg, spatial_dim=1)
        seed_all(spec.resolved_aux_seed)
        ref_mod = AROLanguageModel(ref_cfg)
        ref_rec_state = {
            k: v
            for k, v in cast("dict[str, Tensor]", ref_mod.state_dict()).items()
            if k.startswith("recursive_branch.") or k == "recursive_blend_raw"
        }

    seed_all(spec.resolved_aux_seed)
    upgraded = AROLanguageModel(new_cfg).to(
        device=parent.token_emb.device, dtype=parent.token_emb.dtype
    )
    parent_state = cast("dict[str, Tensor]", parent.state_dict())
    upgraded_state = cast("dict[str, Tensor]", upgraded.state_dict())
    compatible = {
        k: v
        for k, v in parent_state.items()
        if k in upgraded_state and upgraded_state[k].shape == v.shape
    }
    bad_missing = [
        k
        for k in upgraded_state
        if k not in compatible
        and not (k.startswith("recursive_branch.") or k == "recursive_blend_raw")
    ]
    if bad_missing:
        raise ValueError(f"Incompatible parent state transfer: missing={bad_missing}")
    rec_transfer = {
        k: v.to(device=parent.token_emb.device, dtype=parent.token_emb.dtype)
        for k, v in ref_rec_state.items()
        if k in upgraded_state and upgraded_state[k].shape == v.shape
    }
    # Parent weights (`compatible`) take precedence over fresh `rec_transfer` so warm-starting
    # J5 from a trained J4 checkpoint preserves trained recursive weights instead of overwriting them!
    _ = upgraded.load_state_dict({**rec_transfer, **compatible}, strict=False)
    return upgraded


def _split_param_groups(
    model: AROLanguageModel | StandardGPTBaseline,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    backbone: list[torch.nn.Parameter] = []
    recursive: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if name.startswith("recursive_branch.") or name == "recursive_blend_raw":
            recursive.append(param)
        else:
            backbone.append(param)
    return backbone, recursive


def _set_grad_flags(params: list[torch.nn.Parameter], *, enabled: bool) -> None:
    for param in params:
        param.requires_grad = enabled


def _save_adapt_checkpoint(
    path: Path,
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: Literal["aro", "gpt"],
    metadata: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_state = cast("dict[str, Tensor]", model.state_dict())
    cpu_state = {k: v.detach().cpu() for k, v in raw_state.items()}
    torch.save(
        {
            "model_kind": model_kind,
            "model_cfg": asdict(model.cfg),
            "state_dict": cpu_state,
            "adapt_metadata": metadata,
        },
        path,
    )


@dataclass(frozen=True, slots=True)
class _VocabNllStats:
    """Shared centered vocabulary tensors for zero-redundancy `_points_nll` calls."""

    origin: Tensor
    e_w: Tensor
    e_sq: Tensor
    denom_sq: Tensor


def _build_vocab_nll_stats(
    model: AROLanguageModel,
    vocab_scale: Tensor,
    *,
    frame: EmergentSpatialFrame | None = None,
) -> _VocabNllStats:
    work_dtype = work_float_dtype(model.token_emb.dtype)
    denom_sq = (vocab_scale * vocab_scale).to(work_dtype)
    if frame is not None:
        return _VocabNllStats(
            origin=frame.vocab_centroid.to(work_dtype),
            e_w=frame.vocab_centered_flat,
            e_sq=frame.vocab_sq_norms.view(1, 1, -1),
            denom_sq=denom_sq,
        )
    origin = model.token_emb.mean(dim=0).to(work_dtype)
    e_w = (model.token_emb.to(work_dtype) - origin).flatten(-2)
    e_sq = (e_w * e_w).sum(dim=-1).view(1, 1, -1)
    return _VocabNllStats(origin=origin, e_w=e_w, e_sq=e_sq, denom_sq=denom_sq)


def _d2_hat_from_stats(pred_pts: Tensor, stats: _VocabNllStats) -> Tensor:
    work_dtype = work_float_dtype(pred_pts.dtype)
    p_w = (pred_pts.to(work_dtype) - stats.origin).flatten(-2)
    dot = torch.matmul(p_w, stats.e_w.transpose(0, 1))
    p_sq = (p_w * p_w).sum(dim=-1, keepdim=True)
    dist_sq = (p_sq + stats.e_sq - 2.0 * dot).clamp_min(0.0)
    return safe_div(dist_sq, stats.denom_sq)


def _points_nll(
    model: AROLanguageModel,
    pred_pts: Tensor,
    targets: Tensor,
    stats: _VocabNllStats,
) -> Tensor:
    d2_hat = _d2_hat_from_stats(pred_pts, stats)
    gamma = alg_positive(model.log_gamma.to(d2_hat.dtype))
    return alg_gap_nll(d2_hat, targets, gamma, log2_power=model.cfg.readout_log2_power)


def _points_nll_masked_mean(
    model: AROLanguageModel,
    pred_pts: Tensor,
    mask_spec: tuple[Tensor, Tensor, int],
    stats: _VocabNllStats,
) -> Tensor:
    """Fixed-shape masked NLL mean (no variable-size GPU boolean indexing)."""
    raw_targets, mask, active_count = mask_spec
    d2_hat = _d2_hat_from_stats(pred_pts, stats)
    gamma = alg_positive(model.log_gamma.to(d2_hat.dtype))
    d2_min = d2_hat.amin(dim=-1, keepdim=True)
    gap = (d2_hat - d2_min).clamp_min(0.0)
    p_log2 = model.cfg.readout_log2_power
    power = float(1 << p_log2)
    scaled_gap = gap * (gamma / power)
    log_z = alg_gap_log_z(scaled_gap, log2_power=p_log2).squeeze(-1)
    safe_tgts = torch.where(mask.unsqueeze(-1), raw_targets, 0)
    target_scaled_gap = scaled_gap.gather(-1, safe_tgts.unsqueeze(-1)).squeeze(-1)
    per_row = (power * torch.log1p(target_scaled_gap) + log_z).squeeze(-1)
    return torch.where(mask, per_row, 0.0).sum() / float(active_count)


@dataclass(frozen=True, slots=True)
class _StepMetrics:
    total_loss: Tensor
    lm_loss: float
    synth_ans_loss: float
    hop_loss: float
    boundary_loss: float
    gate_loss: float
    halt_loss: float
    prose_gate: float
    answerable_gate: float
    unanswerable_gate: float


@dataclass(slots=True)
class _AdaptRuntime:
    model: AROLanguageModel | StandardGPTBaseline
    model_kind: Literal["aro", "gpt"]
    spec: RecursiveAdaptSpec
    ctx: CurriculumContext
    train_data: Tensor
    dev_data: Tensor
    dev: torch.device
    gpu_actual: str
    frozen_gen: torch.Generator
    joint_gen: torch.Generator
    lm_tokens: int = 0
    synth_tokens: int = 0
    synth_examples: int = 0
    clipped_steps: int = 0
    frozen_clipped_steps: int = 0
    joint_clipped_steps: int = 0
    lm_cursor: int = 0
    synth_win: list[float] = field(default_factory=list)
    hop_win: list[float] = field(default_factory=list)
    history: list[AdaptLogEntry] = field(default_factory=list)


def _gather_matched_hop(
    tr: RecursiveBranchTrace,
    ans_pos: Tensor,
    path_lens: Tensor,
    *,
    use_adaptive_halt: bool,
) -> tuple[Tensor, Tensor]:
    row_idx = torch.arange(ans_pos.shape[0], device=ans_pos.device)
    if use_adaptive_halt:
        return tr.pred_pts[(row_idx, ans_pos)], tr.match_conf[(row_idx, ans_pos)]
    chosen_h = (path_lens - 1).clamp(0, len(tr.hop_traces) - 1)
    all_pts = torch.stack([ht.pred_pts[(row_idx, ans_pos)] for ht in tr.hop_traces], dim=1)
    all_conf = torch.stack([ht.match_conf[(row_idx, ans_pos)] for ht in tr.hop_traces], dim=1)
    return all_pts[(row_idx, chosen_h)], all_conf[(row_idx, chosen_h)]


def _compute_hop_nll_loss(
    model: AROLanguageModel,
    tr: RecursiveBranchTrace,
    batch: SynthBatch,
    stats: _VocabNllStats,
    zero: Tensor,
) -> Tensor:
    dev = zero.device
    ans_pos = batch.answer_pos.to(dev)
    hop_tgts = batch.hop_targets.to(dev)
    row_idx = torch.arange(ans_pos.shape[0], device=dev)
    hop_terms: list[Tensor] = []
    for h_idx, ht in enumerate(tr.hop_traces):
        h_cnt = int((batch.hop_targets[:, h_idx] >= 0).sum().item())
        if h_cnt > 0:
            h_mask = hop_tgts[:, h_idx] >= 0
            h_pts = ht.pred_pts[(row_idx, ans_pos)].unsqueeze(1)
            hop_terms.append(
                _points_nll_masked_mean(
                    model, h_pts, (hop_tgts[:, h_idx].unsqueeze(1), h_mask, h_cnt), stats
                )
            )
    return torch.stack(hop_terms).mean() if hop_terms else zero


def _compute_boundary_loc_loss(
    tr: RecursiveBranchTrace,
    batch: SynthBatch,
    zero: Tensor,
) -> Tensor:
    first_bnd = tr.hop_traces[0].boundary_probs
    bnd_cnt = int((batch.is_answerable & (batch.fact_prefix_pos < batch.answer_pos)).sum().item())
    if first_bnd is None or bnd_cnt <= 0:
        return zero
    dev = zero.device
    ans_pos = batch.answer_pos.to(dev)
    bnd_pos = batch.fact_prefix_pos.to(dev)
    bnd_ok = batch.is_answerable.to(dev) & (bnd_pos < ans_pos)
    row_idx = torch.arange(ans_pos.shape[0], device=dev)
    p_b = first_bnd[(row_idx, ans_pos, torch.where(bnd_ok, bnd_pos, 0))]
    return torch.where(bnd_ok, -torch.log(p_b.clamp_min(1e-6)), 0.0).sum() / float(bnd_cnt)


def compute_hop_and_boundary_losses(
    model: AROLanguageModel,
    tr: RecursiveBranchTrace,
    batch: SynthBatch,
    v_scale: Tensor | _VocabNllStats,
    spec: RecursiveAdaptSpec,
) -> tuple[Tensor, Tensor]:
    """Compute matched intermediate-hop NLL and query-boundary localization losses (fixed-shape)."""
    dev = v_scale.e_w.device if isinstance(v_scale, _VocabNllStats) else v_scale.device
    zero = torch.zeros((), device=dev, dtype=work_float_dtype(tr.pred_pts.dtype))
    if not spec.use_hop_supervision:
        return zero, zero
    stats = v_scale if isinstance(v_scale, _VocabNllStats) else _build_vocab_nll_stats(model, v_scale)
    return (
        _compute_hop_nll_loss(model, tr, batch, stats, zero),
        _compute_boundary_loc_loss(tr, batch, zero),
    )


def _compute_halt_loss(
    tr: RecursiveBranchTrace,
    batch: SynthBatch,
    ans_mask: Tensor,
    spec: RecursiveAdaptSpec,
) -> Tensor:
    dev = ans_mask.device
    zero = torch.zeros((), device=dev, dtype=work_float_dtype(tr.pred_pts.dtype))
    ans_cnt = int(batch.is_answerable.sum().item())
    if not (spec.use_adaptive_halt and tr.halt_weights is not None and ans_cnt > 0):
        return zero
    row_idx = torch.arange(ans_mask.shape[0], device=dev)
    w_h = tr.halt_weights[(row_idx, batch.answer_pos.to(dev))]
    n_h = w_h.shape[-1]
    t_idx = (batch.path_lens.to(dev) - 1).clamp(0, n_h - 1)
    w_tgt = w_h.gather(1, t_idx.unsqueeze(1)).squeeze(1)
    depth_axis = torch.arange(1, n_h + 1, device=dev, dtype=w_h.dtype).unsqueeze(0)
    e_depth = (w_h * depth_axis).sum(dim=-1)
    per_row = (1.0 - w_tgt) ** 2 + 0.25 * ((e_depth - (t_idx + 1).to(w_h.dtype)) ** 2)
    return torch.where(ans_mask, per_row, 0.0).sum() / float(ans_cnt)


def compute_gate_and_halt_losses(
    tr: RecursiveBranchTrace,
    conf_ans: Tensor,
    batch: SynthBatch,
    spec: RecursiveAdaptSpec,
) -> tuple[Tensor, Tensor, float, float]:
    """Compute write-gate calibration and adaptive-halting depth losses plus gate means."""
    dev = conf_ans.device
    ans_cnt = int(batch.is_answerable.sum().item())
    unans_cnt = int((~batch.is_answerable).sum().item())
    ans_mask = batch.is_answerable.to(dev)
    unans_mask = ~ans_mask
    ans_gate = (
        float((torch.where(ans_mask, conf_ans.detach(), 0.0).sum() / float(ans_cnt)).item())
        if ans_cnt > 0
        else 0.0
    )
    unans_gate = (
        float((torch.where(unans_mask, conf_ans.detach(), 0.0).sum() / float(unans_cnt)).item())
        if unans_cnt > 0
        else 0.0
    )
    gate_loss = torch.zeros((), device=dev, dtype=work_float_dtype(conf_ans.dtype))
    if spec.use_gate_calibration:
        g_terms: list[Tensor] = []
        if ans_cnt > 0:
            g_terms.append(torch.where(ans_mask, (conf_ans - 1.0) ** 2, 0.0).sum() / float(ans_cnt))
        if unans_cnt > 0:
            g_terms.append(torch.where(unans_mask, conf_ans**2, 0.0).sum() / float(unans_cnt))
        pos_grid_cpu = torch.arange(batch.input_ids.shape[1]).unsqueeze(0)
        prefix_cpu = batch.valid_mask & (pos_grid_cpu < batch.answer_pos.unsqueeze(1))
        pref_cnt = int(prefix_cpu.sum().item())
        if pref_cnt > 0:
            pref_dev = prefix_cpu.to(dev)
            g_terms.append(torch.where(pref_dev, tr.match_conf**2, 0.0).sum() / float(pref_cnt))
        gate_loss = torch.stack(g_terms).mean()
    return gate_loss, _compute_halt_loss(tr, batch, ans_mask, spec), ans_gate, unans_gate


def _synth_answer_loss(
    model: AROLanguageModel,
    p_rec_ans: Tensor,
    p_fin_ans: Tensor,
    batch: SynthBatch,
    stats: _VocabNllStats,
) -> Tensor:
    dev = p_fin_ans.device
    ans_cnt = int(batch.is_answerable.sum().item())
    if ans_cnt <= 0:
        return torch.zeros((), device=dev, dtype=work_float_dtype(p_fin_ans.dtype))
    ans_mask = batch.is_answerable.to(dev)
    tgts = batch.answer_ids.to(dev).unsqueeze(1)
    ep_nll = _points_nll_masked_mean(
        model, p_rec_ans.unsqueeze(1), (tgts, ans_mask, ans_cnt), stats
    )
    fin_nll = _points_nll_masked_mean(model, p_fin_ans, (tgts, ans_mask, ans_cnt), stats)
    return 0.5 * ep_nll + 0.5 * fin_nll


def _trace_recursive_for_synth(
    model: AROLanguageModel,
    ids: Tensor,
    *,
    freeze_backbone: bool,
    n_hops: int | None = None,
) -> tuple[Tensor, RecursiveBranchTrace, EmergentSpatialFrame]:
    if freeze_backbone:
        with torch.no_grad():
            pred_flat, struct_x, frame = model.run_flat_pathway(ids)
    else:
        pred_flat, struct_x, frame = model.run_flat_pathway(ids)
    branch = model.recursive_branch
    if branch is None:
        raise ValueError("Recursive adaptation requires model.recursive_branch to be attached")
    tr = branch.forward_branch_with_trace(
        ids,
        model.token_emb,
        frame.vocab_centroid,
        frame.vocab_scale,
        options=RecursiveRunOptions(n_hops=n_hops, struct_points=struct_x),
    )
    return pred_flat, tr, frame


def compute_recursive_synth_metrics(
    model: AROLanguageModel,
    batch: SynthBatch,
    spec: RecursiveAdaptSpec,
    *,
    freeze_backbone: bool,
    n_hops: int | None = None,
) -> _StepMetrics:
    """Compute all synthetic-batch losses and gate diagnostics for a recursive ARO model."""
    dev = model.token_emb.device
    ids = batch.input_ids.to(dev)
    ans_pos = batch.answer_pos.to(dev)
    pred_flat, tr, frame = _trace_recursive_for_synth(
        model, ids, freeze_backbone=freeze_backbone, n_hops=n_hops
    )
    vocab_stats = _build_vocab_nll_stats(model, frame.vocab_scale, frame=frame)
    p_rec_ans, conf_ans = _gather_matched_hop(
        tr, ans_pos, batch.path_lens.to(dev), use_adaptive_halt=spec.use_adaptive_halt
    )
    p_fin_ans, _ = model.blend_recursive_output(
        pred_flat[(torch.arange(ids.shape[0], device=dev), ans_pos)].unsqueeze(1),
        p_rec_ans.unsqueeze(1),
        conf_ans.unsqueeze(1),
    )
    s_loss = _synth_answer_loss(model, p_rec_ans, p_fin_ans, batch, vocab_stats)
    hop_bnd = compute_hop_and_boundary_losses(model, tr, batch, vocab_stats, spec)
    gate_halt = compute_gate_and_halt_losses(tr, conf_ans, batch, spec)
    total = (
        spec.synth_loss_weight * s_loss
        + spec.hop_loss_weight * hop_bnd[0]
        + spec.boundary_loss_weight * hop_bnd[1]
        + spec.gate_loss_weight * gate_halt[0]
        + spec.halt_loss_weight * gate_halt[1]
    )
    return _StepMetrics(
        total_loss=total,
        lm_loss=0.0,
        synth_ans_loss=float(s_loss.detach().item()),
        hop_loss=float(hop_bnd[0].detach().item()),
        boundary_loss=float(hop_bnd[1].detach().item()),
        gate_loss=float(gate_halt[0].detach().item()),
        halt_loss=float(gate_halt[1].detach().item()),
        prose_gate=0.0,
        answerable_gate=gate_halt[2],
        unanswerable_gate=gate_halt[3],
    )


def compute_recursive_lm_loss(
    model: AROLanguageModel,
    xb: Tensor,
    yb: Tensor,
    spec: RecursiveAdaptSpec,
) -> tuple[Tensor, float, float]:
    """Compute LM NLL plus optional prose write-gate calibration penalty for recursive ARO."""
    dev = model.token_emb.device
    xb_d, yb_d = xb.to(dev), yb.to(dev)
    pred_flat, struct_x, frame = model.run_flat_pathway(xb_d)
    branch = model.recursive_branch
    if branch is None:
        raise ValueError("Recursive LM step requires model.recursive_branch to be attached")
    rec_pts, match_conf, _ = branch.forward_branch(
        xb_d,
        model.token_emb,
        frame.vocab_centroid,
        frame.vocab_scale,
        options=RecursiveRunOptions(struct_points=struct_x),
    )
    blended, eff_alpha = model.blend_recursive_output(pred_flat, rec_pts, match_conf)
    lm_loss = _points_nll(
        model,
        blended,
        yb_d,
        _build_vocab_nll_stats(model, frame.vocab_scale, frame=frame),
    )
    prose_gate = float(eff_alpha.detach().mean().item())
    if spec.use_gate_calibration:
        gate_pen = (eff_alpha.to(work_float_dtype(eff_alpha.dtype)) ** 2).mean()
        return lm_loss + spec.prose_gate_weight * gate_pen, float(lm_loss.detach().item()), prose_gate
    return lm_loss, float(lm_loss.detach().item()), prose_gate


def compute_control_joint_step(
    model: AROLanguageModel | StandardGPTBaseline,
    lm_pair: tuple[Tensor, Tensor],
    batch: SynthBatch,
    spec: RecursiveAdaptSpec,
) -> _StepMetrics:
    """Compute matched LM + synthetic-answer losses for `flat_aro` and `gpt` controls."""
    dev = next(model.parameters()).device
    xb_lm, yb_lm = lm_pair[0].to(dev), lm_pair[1].to(dev)
    if isinstance(model, AROLanguageModel):
        lm_loss = model.forward_loss(xb_lm, yb_lm)
    else:
        logits_lm = model.forward(xb_lm)
        lm_loss = compute_lm_loss(
            logits_lm.reshape(-1, logits_lm.shape[-1]), yb_lm.reshape(-1), already_log_probs=False
        )

    ans_mask = batch.is_answerable.to(dev)
    synth_loss = torch.zeros((), device=dev, dtype=lm_loss.dtype)
    if bool(ans_mask.any().item()):
        ids = batch.input_ids.to(dev)[ans_mask]
        a_pos = batch.answer_pos.to(dev)[ans_mask]
        a_tgts = batch.answer_ids.to(dev)[ans_mask]
        out_s = model.forward(ids)
        rows = torch.arange(ids.shape[0], device=dev)
        already_lp = isinstance(model, AROLanguageModel) and model.outputs_log_probs
        synth_loss = compute_lm_loss(out_s[(rows, a_pos)], a_tgts, already_log_probs=already_lp)

    return _StepMetrics(
        total_loss=lm_loss + spec.synth_loss_weight * synth_loss,
        lm_loss=float(lm_loss.detach().item()),
        synth_ans_loss=float(synth_loss.detach().item()),
        hop_loss=0.0,
        boundary_loss=0.0,
        gate_loss=0.0,
        halt_loss=0.0,
        prose_gate=0.0,
        answerable_gate=0.0,
        unanswerable_gate=0.0,
    )


@torch.no_grad()
def _eval_dev_lm_nll(rt: _AdaptRuntime) -> float:
    _ = rt.model.eval()
    total_t = torch.zeros((), device=rt.dev, dtype=resolve_precision_dtype(rt.spec.precision))
    cursor = 0
    for _ in range(rt.spec.eval_batches):
        xb, yb, cursor = next_packed_batch(
            rt.dev_data, cursor, rt.spec.lm_batch_size, rt.spec.lm_seq_len
        )
        xb_d, yb_d = xb.to(rt.dev), yb.to(rt.dev)
        if isinstance(rt.model, AROLanguageModel):
            loss = rt.model.forward_loss(xb_d, yb_d)
        else:
            logits = rt.model.forward(xb_d)
            loss = compute_lm_loss(
                logits.reshape(-1, logits.shape[-1]), yb_d.reshape(-1), already_log_probs=False
            )
        total_t += loss.detach()
    _ = rt.model.train(mode=True)
    return float(total_t.item()) / float(rt.spec.eval_batches)


def _record_log(
    rt: _AdaptRuntime,
    phase_step: tuple[Literal["frozen", "joint"], int],
    lrs: tuple[float, float],
    step_m: _StepMetrics,
    grad_norm: float,
) -> float:
    phase, step = phase_step
    dev_nll = _eval_dev_lm_nll(rt)
    rt.history.append(
        AdaptLogEntry(
            phase=phase,
            step=step,
            lm_tokens_seen=rt.lm_tokens,
            synth_tokens_seen=rt.synth_tokens,
            synth_examples_seen=rt.synth_examples,
            lr_backbone=lrs[0],
            lr_recursive=lrs[1],
            lm_loss=step_m.lm_loss,
            synth_ans_loss=step_m.synth_ans_loss,
            hop_loss=step_m.hop_loss,
            boundary_loss=step_m.boundary_loss,
            gate_loss=step_m.gate_loss,
            halt_loss=step_m.halt_loss,
            total_loss=float(step_m.total_loss.detach().item()),
            grad_norm=grad_norm,
            dev_lm_nll=dev_nll,
            mean_prose_gate=step_m.prose_gate,
            mean_answerable_gate=step_m.answerable_gate,
            mean_unanswerable_gate=step_m.unanswerable_gate,
            ema_synth_ans_loss=sum(rt.synth_win[-100:]) / float(max(1, len(rt.synth_win[-100:]))),
            ema_hop_loss=sum(rt.hop_win[-100:]) / float(max(1, len(rt.hop_win[-100:]))),
        )
    )
    return dev_nll


def frozen_step_schedule(
    spec: RecursiveAdaptSpec, step: int, max_hops: int
) -> tuple[AdaptStage | Literal["atomic_p2"], int]:
    """Return `(sample_stage, active_hops)` for frozen step `step` (1-indexed)."""
    if not spec.staged_curriculum:
        return spec.stage, max_hops
    q1 = spec.phase_a_steps if spec.phase_a_steps > 0 else max(1, spec.frozen_steps // 4)
    q2 = q1 + 300 if spec.phase_a_steps > 0 else max(q1 + 1, spec.frozen_steps // 2)
    if step <= q1:
        return "j1", 1
    if step <= q2:
        return "atomic_p2", min(2, max_hops)
    return spec.stage, max_hops


def select_frozen_gen(
    step: int,
    spec: RecursiveAdaptSpec,
    frozen_gen: torch.Generator,
    extra_phase_a_gen: torch.Generator,
) -> torch.Generator:
    """Use independent stream for extra Phase A steps (>300) to preserve Phase B/C sequence."""
    if spec.staged_curriculum and spec.phase_a_steps > 300 and 300 < step <= spec.phase_a_steps:
        return extra_phase_a_gen
    return frozen_gen


def _score_gate_a_query(
    model: AROLanguageModel,
    rt: _AdaptRuntime,
    rel: RelationKind,
    g: torch.Generator,
    *,
    is_inv: bool,
) -> tuple[int, int, float, bool]:
    heads, tails, verb = _sample_atomic_pairs(rt.ctx.lex, rel, 2, g)
    tmpl = RELATION_TEMPLATES[rel][0]
    prompt = (
        " ".join(
            tmpl.fact_fmt.format(head=heads[j], tail=tails[j], verb=verb)
            for j in _randperm_indices(2, g)
        )
        + " "
        + (tmpl.inv_query_fmt if is_inv else tmpl.fwd_query_fmt).format(
            head=heads[0], tail=tails[0], verb=verb
        )
    )
    ans_id = rt.ctx.word_to_id[heads[0] if is_inv else tails[0]]
    foil_id = rt.ctx.word_to_id[heads[1] if is_inv else tails[1]]
    ids = torch.tensor([rt.ctx.tokenizer.encode(prompt).ids], dtype=torch.long, device=rt.dev)
    tr, _, p_fin, _, v_scale, _ = model.trace_recursive_branch(
        ids, recursive_options=RecursiveRunOptions(n_hops=1)
    )
    d2_ep = model.normalized_vocab_dist_sq(tr.pred_pts[:, -1:], model.token_emb, v_scale)[(0, 0)]
    d2_fin = model.normalized_vocab_dist_sq(p_fin[:, -1:], model.token_emb, v_scale)[(0, 0)]
    return (
        int(float(d2_ep[ans_id].item()) < float(d2_ep[foil_id].item())),
        int(float(d2_fin[ans_id].item()) < float(d2_fin[foil_id].item())),
        float(tr.match_conf[(0, -1)].item()),
        bool(torch.isfinite(d2_ep).all().item()) and bool(torch.isfinite(d2_fin).all().item()),
    )


@torch.no_grad()
def _eval_gate_a_atomic(model: AROLanguageModel, rt: _AdaptRuntime) -> dict[str, float]:
    """Evaluate Gate A on 32 independent training-vocab binary atomic queries (H=1)."""
    _ = model.eval()
    g = torch.Generator(device="cpu").manual_seed(rt.spec.seed + 77_000)
    rels: tuple[RelationKind, ...] = ("color", "possession", "containment", "location", "action")
    ep_ok = fin_ok = 0
    gate_sum = 0.0
    all_finite = True
    for i in range(32):
        e_hit, f_hit, g_val, ok_fin = _score_gate_a_query(
            model, rt, rels[i % len(rels)], g, is_inv=(i & 1) == 1
        )
        ep_ok += e_hit
        fin_ok += f_hit
        gate_sum += g_val
        all_finite = all_finite and ok_fin
    _ = model.train(mode=True)
    return {
        "ep_acc": float(ep_ok) / 32.0,
        "fin_acc": float(fin_ok) / 32.0,
        "hop_ema": sum(rt.hop_win[-100:]) / float(max(1, len(rt.hop_win[-100:]))),
        "ans_gate": gate_sum / 32.0,
        "finite": 1.0 if all_finite else 0.0,
    }


def _run_frozen_phase(
    rt: _AdaptRuntime, model: AROLanguageModel
) -> tuple[float, dict[str, float] | None]:
    spec = rt.spec
    backbone_params, rec_params = _split_param_groups(model)
    _set_grad_flags(backbone_params, enabled=False)
    _set_grad_flags(rec_params, enabled=True)
    opt = build_adamw(
        rec_params, lr=spec.frozen_lr, betas=(0.9, spec.beta2), weight_decay=spec.weight_decay
    )
    sched = WsdSchedule(
        peak_lr=spec.frozen_lr,
        min_lr=0.1 * spec.frozen_lr,
        warmup_steps=spec.frozen_warmup_steps,
        cooldown_start_step=max(0, spec.frozen_steps - spec.frozen_cooldown_steps),
        cooldown_steps=spec.frozen_cooldown_steps,
    )
    extra_gen = torch.Generator(device="cpu").manual_seed(spec.seed + 50_000)
    gate_a_metrics: dict[str, float] | None = None
    dev_nll = _eval_dev_lm_nll(rt)
    for step in range(1, spec.frozen_steps + 1):
        lr_now = wsd_lr(step - 1, sched)
        opt.param_groups[0]["lr"] = lr_now
        s_stage, act_hops = frozen_step_schedule(spec, step, spec.resolved_recursive_hops)
        batch = sample_synth_batch(
            s_stage, spec.synth_batch_size, act_hops, rt.ctx, select_frozen_gen(step, spec, rt.frozen_gen, extra_gen)
        )
        rt.synth_tokens += batch.n_tokens
        rt.synth_examples += spec.synth_batch_size
        opt.zero_grad()
        step_m = compute_recursive_synth_metrics(
            model, batch, spec, freeze_backbone=True, n_hops=act_hops
        )
        rt.synth_win.append(step_m.synth_ans_loss)
        rt.hop_win.append(step_m.hop_loss)
        backward_loss(step_m.total_loss)
        gn = float(torch.nn.utils.clip_grad_norm_(rec_params, spec.grad_clip).item())
        if gn > spec.grad_clip:
            rt.clipped_steps += 1
            rt.frozen_clipped_steps += 1
        step_optimizer(opt)
        if spec.staged_curriculum and spec.phase_a_steps > 0 and step == spec.phase_a_steps:
            gate_a_metrics = _eval_gate_a_atomic(model, rt)
        if step == 1 or step % spec.eval_every == 0 or step == spec.frozen_steps:
            dev_nll = _record_log(rt, ("frozen", step), (0.0, lr_now), step_m, gn)
    _set_grad_flags(backbone_params, enabled=True)
    return dev_nll, gate_a_metrics


def _compute_joint_step_metrics(
    rt: _AdaptRuntime,
    lm_pair: tuple[Tensor, Tensor],
    batch: SynthBatch,
) -> _StepMetrics:
    if rt.spec.control_mode == "recursive_aro" and isinstance(rt.model, AROLanguageModel):
        lm_tot, lm_l, p_gate = compute_recursive_lm_loss(rt.model, lm_pair[0], lm_pair[1], rt.spec)
        s_m = compute_recursive_synth_metrics(rt.model, batch, rt.spec, freeze_backbone=False)
        return replace(s_m, total_loss=lm_tot + s_m.total_loss, lm_loss=lm_l, prose_gate=p_gate)
    return compute_control_joint_step(rt.model, lm_pair, batch, rt.spec)


def _build_joint_optimizer(
    model: AROLanguageModel | StandardGPTBaseline, spec: RecursiveAdaptSpec
) -> tuple[torch.optim.AdamW, list[torch.nn.Parameter], bool]:
    backbone_params, rec_params = _split_param_groups(model)
    _set_grad_flags(backbone_params, enabled=True)
    _set_grad_flags(rec_params, enabled=True)
    groups: list[dict[str, object]] = [{"params": backbone_params, "lr": spec.joint_backbone_lr}]
    if rec_params:
        groups.append({"params": rec_params, "lr": spec.joint_recursive_lr})
    opt = build_adamw_groups(groups, betas=(0.9, spec.beta2), weight_decay=spec.weight_decay)
    return opt, backbone_params + rec_params, bool(rec_params)


def _run_joint_phase(rt: _AdaptRuntime) -> float:
    spec = rt.spec
    opt, all_params, has_rec = _build_joint_optimizer(rt.model, spec)
    sched = WsdSchedule(
        peak_lr=1.0,
        min_lr=0.1,
        warmup_steps=spec.joint_warmup_steps,
        cooldown_start_step=max(0, spec.joint_steps - spec.joint_cooldown_steps),
        cooldown_steps=spec.joint_cooldown_steps,
    )
    max_hops = spec.resolved_recursive_hops
    dev_nll = _eval_dev_lm_nll(rt)
    for step in range(1, spec.joint_steps + 1):
        scale = wsd_lr(step - 1, sched)
        lrs = (spec.joint_backbone_lr * scale, spec.joint_recursive_lr * scale if has_rec else 0.0)
        opt.param_groups[0]["lr"] = lrs[0]
        if has_rec:
            opt.param_groups[1]["lr"] = lrs[1]
        xb_lm, yb_lm, rt.lm_cursor = next_packed_batch(
            rt.train_data, rt.lm_cursor, spec.lm_batch_size, spec.lm_seq_len
        )
        batch = sample_synth_batch(
            spec.stage, spec.synth_batch_size, max_hops, rt.ctx, rt.joint_gen
        )
        rt.lm_tokens += spec.lm_batch_size * spec.lm_seq_len
        rt.synth_tokens += batch.n_tokens
        rt.synth_examples += spec.synth_batch_size
        opt.zero_grad()
        step_m = _compute_joint_step_metrics(rt, (xb_lm, yb_lm), batch)
        rt.synth_win.append(step_m.synth_ans_loss)
        rt.hop_win.append(step_m.hop_loss)
        backward_loss(step_m.total_loss)
        gn = float(torch.nn.utils.clip_grad_norm_(all_params, spec.grad_clip).item())
        if gn > spec.grad_clip:
            rt.clipped_steps += 1
            rt.joint_clipped_steps += 1
        step_optimizer(opt)
        if step == 1 or step % spec.eval_every == 0 or step == spec.joint_steps:
            dev_nll = _record_log(rt, ("joint", step), lrs, step_m, gn)
    return dev_nll


def prepare_adapt_runtime(
    spec: RecursiveAdaptSpec,
    data_root: Path,
    runs_root: Path,
    device: str,
) -> _AdaptRuntime:
    """Initialize precision, device, certified curriculum, corpus tensors, and adapted model."""
    configure_highest_precision()
    dev = resolve_device(device)
    configure_cpu_threads(dev, 16)
    gpu_actual = "cpu"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        gpu_actual = str(torch.cuda.get_device_name(dev))

    corpus_dir = data_root / spec.corpus_subdir
    manifest = verify_corpus_manifest(corpus_dir)
    tok_p = Path(spec.tokenizer_path)
    resolved_tok = tok_p if tok_p.is_absolute() else data_root / tok_p
    if sha256_file(resolved_tok) != manifest.tokenizer_sha256:
        raise ValueError(
            f"Tokenizer {resolved_tok} sha256 does not match corpus manifest {manifest.tokenizer_sha256}"
        )
    ctx = build_curriculum_context(Tokenizer.from_file(str(resolved_tok)))
    train_data = load_token_tensor(corpus_dir / manifest.train.filename)
    dev_data = load_token_tensor(corpus_dir / manifest.dev.filename)

    parent_path = Path(spec.parent_checkpoint)
    resolved_parent = parent_path if parent_path.is_absolute() else runs_root / parent_path
    parent_model, raw_kind = load_lm_checkpoint(
        resolved_parent, device=str(dev), dtype=resolve_precision_dtype(spec.precision)
    )
    model = attach_recursive_branch(parent_model, spec)
    _ = model.train(mode=True)
    seed_all(spec.seed)
    return _AdaptRuntime(
        model=model,
        model_kind="aro" if raw_kind == "aro" else "gpt",
        spec=spec,
        ctx=ctx,
        train_data=train_data,
        dev_data=dev_data,
        dev=dev,
        gpu_actual=gpu_actual,
        frozen_gen=torch.Generator(device="cpu").manual_seed(spec.seed + 10_000),
        joint_gen=torch.Generator(device="cpu").manual_seed(spec.seed + 20_000),
    )


def peak_vram_mib(dev: torch.device) -> float:
    """Return synchronized peak CUDA VRAM in MiB (0.0 on CPU)."""
    if dev.type != "cuda":
        return 0.0
    torch.cuda.synchronize(dev)
    return float(
        max(torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev))
    ) / (1024.0 * 1024.0)


def run_recursive_adaptation(
    spec: RecursiveAdaptSpec,
    *,
    data_root: Path,
    runs_root: Path,
    device: str = "auto",
) -> RecursiveAdaptResult:
    """Execute reproducible two-phase Stage 3 adaptation locally or inside a Modal container."""
    rt = prepare_adapt_runtime(spec, data_root, runs_root, device)
    run_dir = runs_root / spec.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    parent_dev_nll = _eval_dev_lm_nll(rt)
    after_frozen_nll = parent_dev_nll
    after_frozen_path: Path | None = None
    gate_a_metrics: dict[str, float] | None = None
    if (
        spec.control_mode == "recursive_aro"
        and spec.frozen_steps > 0
        and isinstance(rt.model, AROLanguageModel)
    ):
        after_frozen_nll, gate_a_metrics = _run_frozen_phase(rt, rt.model)
        after_frozen_path = run_dir / "after_frozen.pt"
        _save_adapt_checkpoint(
            after_frozen_path,
            rt.model,
            rt.model_kind,
            {"phase": "after_frozen", "spec": spec.to_payload(), "dev_lm_nll": after_frozen_nll},
        )

    after_joint_nll = _run_joint_phase(rt) if spec.joint_steps > 0 else after_frozen_nll
    after_joint_path = run_dir / "after_joint.pt"
    _save_adapt_checkpoint(
        after_joint_path,
        rt.model,
        rt.model_kind,
        {"phase": "after_joint", "spec": spec.to_payload(), "dev_lm_nll": after_joint_nll},
    )

    result = RecursiveAdaptResult(
        run_name=spec.run_name,
        stage=spec.stage,
        control_mode=spec.control_mode,
        model_kind=rt.model_kind,
        gpu_requested=spec.gpu,
        gpu_actual=rt.gpu_actual,
        precision=spec.precision,
        actual_dtype=str(next(rt.model.parameters()).dtype),
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        num_params=sum(p.numel() for p in rt.model.parameters()),
        parent_dev_lm_nll=parent_dev_nll,
        after_frozen_dev_lm_nll=after_frozen_nll,
        after_joint_dev_lm_nll=after_joint_nll,
        lm_nll_delta=after_joint_nll - parent_dev_nll,
        lm_tokens_seen=rt.lm_tokens,
        synth_tokens_seen=rt.synth_tokens,
        synth_examples_seen=rt.synth_examples,
        supervision_types=spec.supervision_types,
        clipped_steps=rt.clipped_steps,
        frozen_clipped_steps=rt.frozen_clipped_steps,
        joint_clipped_steps=rt.joint_clipped_steps,
        elapsed_seconds=max(1e-6, time.perf_counter() - t0),
        peak_vram_mib=peak_vram_mib(rt.dev),
        after_frozen_checkpoint=str(after_frozen_path) if after_frozen_path is not None else None,
        after_joint_checkpoint=str(after_joint_path),
        history=tuple(rt.history),
        gate_a_metrics=gate_a_metrics,
    )
    _ = (run_dir / "adapt_summary.json").write_text(
        json.dumps(asdict(result), indent=2), encoding="utf-8"
    )
    return result
