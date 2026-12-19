"""Read-only architectural ablations, contextualized trace telemetry, and causal donor swaps.

Implements Codex Section 5 mechanisms without mutating any checkpoint weights:
  - `clone_model_with_overrides`: builds an independent evaluation copy for `witness_hops` or
    `recursive_use_contextual_struct` controls while leaving the original model untouched.
  - `run_contextual_branch_trace`: executes `model.trace_recursive_branch` with the exact
    contextual `L5` structural points when enabled.
  - `collect_trace_telemetry`: aggregates supporting-clause mass, intermediate-edge mass,
    query-internal mass, direction weights, immediate reversal mass, boundary probability & token
    error, dispersion `U_i`, raw `match_conf`, effective post-blend coefficient, endpoint vs.
    final accuracy, and query referent identity accuracy.
  - `run_causal_donor_interventions`: swaps per-round / per-field (`referent`, `partner`,
    `relation`, `description`, pairs, all four) at supporting, intermediate, and query spans
    alongside four matched negative controls, reporting both unconditional and conditional flip rates.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import torch

from aro.models.aro_lm import AROLanguageModel, to_lm_log_probs
from aro.recursive_mediator import MediatorState, RecursiveRunOptions, SwapIntervention

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from aro.data.deep_reasoning_oracle import CounterfactualGroup, RenderedExample
    from aro.recursive_mediator import RecursiveBranchTrace

type InterventionTarget = Literal["supporting", "intermediate", "query", "irrelevant"]
type ControlKind = Literal[
    "counterfactual_donor",
    "self_swap",
    "irrelevant_clause",
    "same_answer_donor",
    "unrelated_matched_role",
    "unrelated_matched_span",
]

FIELD_PRESETS: dict[str, tuple[str, ...]] = {
    "referent": ("referent",),
    "partner": ("partner",),
    "relation": ("relation",),
    "description": ("description",),
    "referent_partner": ("referent", "partner"),
    "all_points": ("referent", "partner", "relation", "description"),
}


@dataclass(frozen=True, slots=True)
class ContextualTraceOutput:
    """Exact trace + unblended endpoint + final blended prediction from one forward pass."""

    trace: RecursiveBranchTrace
    flat_pts: torch.Tensor
    final_pts: torch.Tensor
    effective_alpha: torch.Tensor
    vocab_scale: torch.Tensor
    struct_points: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class TraceTelemetrySummary:
    """Aggregated round/hop mechanistic telemetry over a suite of rendered examples."""

    num_examples: int
    supporting_clause_mass: float
    intermediate_edge_mass: float
    query_internal_mass: float
    mean_dir_fwd: float
    mean_dir_inv: float
    immediate_reversal_mass: float
    boundary_start_prob: float
    boundary_pos_abs_error: float
    mean_dispersion: float
    mean_raw_gate: float
    mean_effective_alpha: float
    endpoint_binary_acc: float
    final_binary_acc: float
    query_referent_identity_acc: float


class NoScorableGroupsError(ValueError):
    """Raised when a causal donor control cannot score any group (every swap was skipped)."""


@dataclass(frozen=True, slots=True)
class InterventionResult:
    """Causal donor intervention summary reporting unconditional and conditional flip rates."""

    control_kind: ControlKind
    round_index: int
    fields_name: str
    position_target: InterventionTarget
    n_total: int
    n_base_correct: int
    unconditional_flip_rate: float
    conditional_flip_rate_given_correct: float
    mean_donor_margin_shift: float


@dataclass(frozen=True, slots=True)
class InterventionSpec:
    """Specification for one causal donor swap condition."""

    control_kind: ControlKind
    round_index: int
    fields_name: str
    position_target: InterventionTarget
    n_hops: int | None = None


def clone_model_with_overrides(
    model: AROLanguageModel,
    *,
    witness_hops: int | None = None,
    use_contextual_struct: bool | None = None,
) -> AROLanguageModel:
    """Return an independent evaluation-only copy of `model` with config overrides applied."""
    new_cfg = replace(
        model.cfg,
        witness_hops=model.cfg.witness_hops if witness_hops is None else witness_hops,
        recursive_use_contextual_struct=(
            model.cfg.recursive_use_contextual_struct
            if use_contextual_struct is None
            else use_contextual_struct
        ),
    )
    cloned = AROLanguageModel(new_cfg).to(device=model.token_emb.device, dtype=model.token_emb.dtype)
    _ = cloned.load_state_dict(copy.deepcopy(model.state_dict()))
    _ = cloned.eval()
    return cloned


@torch.no_grad()
def run_contextual_branch_trace(
    model: AROLanguageModel,
    token_ids: torch.Tensor,
    *,
    options: RecursiveRunOptions | None = None,
) -> ContextualTraceOutput:
    """Run the exact `AROLanguageModel` stack and trace `recursive_branch` with contextual `struct_points`."""
    tr, p_flat, p_final, eff_alpha, v_scale, struct_x = model.trace_recursive_branch(
        token_ids, recursive_options=options
    )
    return ContextualTraceOutput(
        trace=tr,
        flat_pts=p_flat,
        final_pts=p_final,
        effective_alpha=eff_alpha,
        vocab_scale=v_scale,
        struct_points=struct_x,
    )


def _span_mass(weights: torch.Tensor, spans: tuple[tuple[int, int], ...]) -> float:
    seq_len = int(weights.numel())
    mask = torch.zeros(seq_len, dtype=torch.bool, device=weights.device)
    for s0, s1 in spans:
        lo = max(0, min(seq_len, s0))
        hi = max(lo, min(seq_len, s1))
        mask[lo:hi] = True
    return float(weights[mask].sum().item()) if bool(mask.any().item()) else 0.0


def _immediate_reversal_mass(tr: RecursiveBranchTrace) -> float:
    if len(tr.hop_traces) < 2:
        return 0.0
    h0, h1 = tr.hop_traces[0], tr.hop_traces[1]
    a0_f, a0_i = h0.alpha_fwd[(0, 0, -1)], h0.alpha_inv[(0, 0, -1)]
    a1_f, a1_i = h1.alpha_fwd[(0, 0, -1)], h1.alpha_inv[(0, 0, -1)]
    return float(((a0_f * a1_i).sum() + (a0_i * a1_f).sum()).clamp(0.0, 1.0).item())


def _hop_metrics(tr: RecursiveBranchTrace, out: ContextualTraceOutput, ex: RenderedExample) -> tuple[float, ...]:
    if not tr.hop_traces:
        return (0.0,) * 11
    ht = tr.hop_traces[-1]
    dw = ht.dir_weights[(0, -1)]
    a_win = dw[0] * ht.alpha_fwd[(0, 0, -1)] + dw[1] * ht.alpha_inv[(0, 0, -1)]
    bnd_p = 0.0
    bnd_err = 0.0
    if ht.boundary_probs is not None:
        bp_row = ht.boundary_probs[(0, -1)]
        if 0 <= ex.fact_prefix_tokens < int(bp_row.numel()):
            bnd_p = float(bp_row[ex.fact_prefix_tokens].item())
        bnd_err = float(abs(int(bp_row.argmax().item()) - ex.fact_prefix_tokens))
    return (
        _span_mass(a_win, ex.supporting_token_spans),
        _span_mass(a_win, ex.intermediate_token_spans),
        float(a_win[ex.fact_prefix_tokens :].sum().item()),
        float(dw[0].item()),
        float(dw[1].item()),
        _immediate_reversal_mass(tr),
        bnd_p,
        bnd_err,
        float(ht.dispersion[(0, -1)].item()),
        float(tr.match_conf[(0, -1)].item()),
        float(out.effective_alpha[(0, -1)].item()),
    )


def _score_one_telemetry(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    ex: RenderedExample,
    options: RecursiveRunOptions | None,
) -> tuple[float, ...]:
    ids = torch.tensor([tokenizer.encode(ex.prompt).ids], dtype=torch.long, device=model.token_emb.device)
    out = run_contextual_branch_trace(model, ids, options=options)
    tr = out.trace
    emb = model.token_emb
    d2_ep = model.normalized_vocab_dist_sq(tr.pred_pts[:, -1:], emb, out.vocab_scale)[(0, 0)]
    d2_fin = model.normalized_vocab_dist_sq(out.final_pts[:, -1:], emb, out.vocab_scale)[(0, 0)]
    ep_ok = 1.0 if float(d2_ep[ex.correct_token_id].item()) < float(d2_ep[ex.foil_token_id].item()) else 0.0
    fin_ok = 1.0 if float(d2_fin[ex.correct_token_id].item()) < float(d2_fin[ex.foil_token_id].item()) else 0.0
    q_ent_ids = tokenizer.encode(" " + ex.world.query.start_entity).ids
    ref_ok = 0.0
    if tr.round_states and len(q_ent_ids) == 1:
        d2_ref = model.normalized_vocab_dist_sq(tr.round_states[-1].referent[:, -1:], emb, out.vocab_scale)[(0, 0)]
        ref_ok = 1.0 if int(d2_ref.argmin().item()) == int(q_ent_ids[0]) else 0.0
    return (*_hop_metrics(tr, out, ex), ep_ok, fin_ok, ref_ok)


@torch.no_grad()
def collect_trace_telemetry(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    examples: tuple[RenderedExample, ...],
    *,
    options: RecursiveRunOptions | None = None,
) -> TraceTelemetrySummary:
    """Aggregate mechanistic round/hop telemetry over `examples` immediately releasing each trace."""
    if not examples:
        raise ValueError("examples must be non-empty")
    totals = [0.0] * 14
    for ex in examples:
        vals = _score_one_telemetry(model, tokenizer, ex, options)
        for i, v in enumerate(vals):
            totals[i] += v
    n = float(len(examples))
    return TraceTelemetrySummary(
        num_examples=len(examples),
        supporting_clause_mass=totals[0] / n,
        intermediate_edge_mass=totals[1] / n,
        query_internal_mass=totals[2] / n,
        mean_dir_fwd=totals[3] / n,
        mean_dir_inv=totals[4] / n,
        immediate_reversal_mass=totals[5] / n,
        boundary_start_prob=totals[6] / n,
        boundary_pos_abs_error=totals[7] / n,
        mean_dispersion=totals[8] / n,
        mean_raw_gate=totals[9] / n,
        mean_effective_alpha=totals[10] / n,
        endpoint_binary_acc=totals[11] / n,
        final_binary_acc=totals[12] / n,
        query_referent_identity_acc=totals[13] / n,
    )


def _position_mask_for_target(
    ex: RenderedExample,
    seq_len: int,
    target: InterventionTarget,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
    if target == "query":
        mask[:, min(seq_len - 1, ex.fact_prefix_tokens) :] = True
        return mask
    spans = (
        ex.supporting_token_spans
        if target == "supporting"
        else (ex.intermediate_token_spans if target == "intermediate" else ex.distractor_token_spans)
    )
    for s0, s1 in spans:
        lo = max(0, min(seq_len, s0))
        hi = max(lo, min(seq_len, s1))
        mask[:, lo:hi] = True
    return mask


def _binary_logp_margin(
    model: AROLanguageModel,
    token_ids: torch.Tensor,
    pos_neg: tuple[int, int],
    options: RecursiveRunOptions | None = None,
) -> float:
    out = model.forward(token_ids, recursive_options=options)
    lp = to_lm_log_probs(out[:, -1:], already_log_probs=model.outputs_log_probs)[(0, 0)]
    return float((lp[pos_neg[0]] - lp[pos_neg[1]]).item())


def _target_spans(ex: RenderedExample, target: InterventionTarget) -> tuple[tuple[int, int], ...]:
    if target == "intermediate":
        return ex.intermediate_token_spans
    if target == "irrelevant":
        return ex.distractor_token_spans
    return ex.supporting_token_spans


def _select_unrelated_donor(
    groups: tuple[CounterfactualGroup, ...],
    g_idx: int,
    eff_target: InterventionTarget,
) -> RenderedExample:
    base = groups[g_idx].examples[0]
    b_spans = _target_spans(base, eff_target)
    len_fallback: RenderedExample | None = None
    span_fallback: RenderedExample | None = None
    for off in range(1, len(groups)):
        for cand in groups[(g_idx + off) % len(groups)].examples:
            c_spans = _target_spans(cand, eff_target)
            if cand.total_tokens == base.total_tokens:
                if c_spans == b_spans:
                    return cand
                if len_fallback is None:
                    len_fallback = cand
            elif span_fallback is None and (eff_target == "query" or bool(c_spans)):
                span_fallback = cand
    if len_fallback is not None:
        return len_fallback
    if span_fallback is not None:
        return span_fallback
    return groups[(g_idx + 1) % len(groups)].examples[0]


def _select_donor_example(
    groups: tuple[CounterfactualGroup, ...],
    g_idx: int,
    spec: InterventionSpec,
    eff_target: InterventionTarget,
) -> tuple[RenderedExample, RenderedExample]:
    group = groups[g_idx]
    base = group.examples[0]
    if spec.control_kind == "self_swap":
        return base, base
    if spec.control_kind == "same_answer_donor":
        same = next((e for e in group.examples[1:] if e.world.correct_answer == base.world.correct_answer), base)
        return base, same
    if spec.control_kind in {"unrelated_matched_span", "unrelated_matched_role"} and len(groups) > 1:
        return base, _select_unrelated_donor(groups, g_idx, eff_target)
    donor = group.examples[2] if len(group.examples) == 4 else group.examples[1]
    return base, donor


def _align_donor_state_to_mask(
    donor_state: MediatorState,
    base_mask: torch.Tensor,
    donor_mask: torch.Tensor,
    fields: tuple[str, ...],
) -> MediatorState | None:
    if any(f not in {"referent", "partner", "relation", "description"} for f in fields):
        return None
    base_idx = base_mask[0].nonzero(as_tuple=False).squeeze(-1)
    donor_idx = donor_mask[0].nonzero(as_tuple=False).squeeze(-1)
    n_base = int(base_idx.numel())
    n_donor = int(donor_idx.numel())
    if n_base == 0 or n_donor == 0:
        return None
    mapped_donor_idx = donor_idx[
        (torch.arange(n_base, device=donor_idx.device) * n_donor) // n_base
    ]
    seq_len = int(base_mask.shape[1])

    def _scatter_points(src: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(
            (src.shape[0], seq_len, src.shape[2], src.shape[3]),
            dtype=src.dtype,
            device=src.device,
        )
        out[:, base_idx] = src[:, mapped_donor_idx]
        return out

    bsz = int(donor_state.active_addr.shape[0])
    addr_dtype = donor_state.active_addr.dtype
    addr_dev = donor_state.active_addr.device
    empty_addr = torch.zeros((bsz, seq_len, seq_len), dtype=addr_dtype, device=addr_dev)
    empty_valid = torch.zeros((bsz, seq_len), dtype=addr_dtype, device=addr_dev)
    return MediatorState(
        referent=_scatter_points(donor_state.referent),
        partner=_scatter_points(donor_state.partner),
        relation=_scatter_points(donor_state.relation),
        description=_scatter_points(donor_state.description),
        active_addr=empty_addr,
        parent_addr=empty_addr,
        parent_valid=empty_valid,
    )


def _eval_one_swap(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    pair: tuple[RenderedExample, RenderedExample],
    spec: InterventionSpec,
    eff_target: InterventionTarget,
) -> tuple[float, float] | None:
    base, donor = pair
    dev = model.token_emb.device
    base_ids = torch.tensor([tokenizer.encode(base.prompt).ids], dtype=torch.long, device=dev)
    donor_ids = torch.tensor([tokenizer.encode(donor.prompt).ids], dtype=torch.long, device=dev)
    allow_span_align = spec.control_kind in {"unrelated_matched_role", "unrelated_matched_span"}
    if base_ids.shape[1] != donor_ids.shape[1] and not allow_span_align:
        return None
    mask = _position_mask_for_target(base, int(base_ids.shape[1]), eff_target, dev)
    if not bool(mask.any().item()):
        return None
    donor_tr = run_contextual_branch_trace(model, donor_ids)
    if spec.round_index >= len(donor_tr.trace.round_states):
        return None
    fields = FIELD_PRESETS[spec.fields_name]
    donor_state = donor_tr.trace.round_states[spec.round_index]
    if base_ids.shape[1] != donor_ids.shape[1]:
        donor_mask = _position_mask_for_target(donor, int(donor_ids.shape[1]), eff_target, dev)
        aligned = _align_donor_state_to_mask(donor_state, mask, donor_mask, fields)
        if aligned is None:
            return None
        donor_state = aligned
    swap = SwapIntervention(
        round_index=spec.round_index,
        donor_state=donor_state,
        position_mask=mask,
        fields=fields,
    )
    pn = (base.correct_token_id, base.foil_token_id)
    base_opt = RecursiveRunOptions(n_hops=spec.n_hops) if spec.n_hops is not None else None
    return _binary_logp_margin(model, base_ids, pn, options=base_opt), _binary_logp_margin(
        model, base_ids, pn, options=RecursiveRunOptions(n_hops=spec.n_hops, swap=swap)
    )


@torch.no_grad()
def run_causal_donor_interventions(
    model: AROLanguageModel,
    tokenizer: Tokenizer,
    groups: tuple[CounterfactualGroup, ...],
    spec: InterventionSpec,
) -> InterventionResult:
    """Run one causal donor intervention condition (or matched negative control) across `groups`."""
    if model.recursive_branch is None:
        raise ValueError("Model does not have a RecursiveMediatorBranch attached")
    eff_target: InterventionTarget = (
        "irrelevant" if spec.control_kind in {"irrelevant_clause", "unrelated_matched_role"} else spec.position_target
    )
    n_total = n_base_ok = n_flip_all = n_flip_ok = 0
    shift_sum = 0.0
    for g_idx in range(len(groups)):
        pair = _select_donor_example(groups, g_idx, spec, eff_target)
        res = _eval_one_swap(model, tokenizer, pair, spec, eff_target)
        if res is None:
            continue
        m_base, m_swap = res
        n_total += 1
        flipped = m_swap < 0.0
        n_flip_all += int(flipped)
        if m_base > 0.0:
            n_base_ok += 1
            n_flip_ok += int(flipped)
        shift_sum += m_base - m_swap

    if n_total == 0:
        msg = (
            f"run_causal_donor_interventions skipped all {len(groups)} groups for "
            + f"control={spec.control_kind!r}, target={eff_target!r}, round_index={spec.round_index}"
        )
        raise NoScorableGroupsError(msg)

    return InterventionResult(
        control_kind=spec.control_kind,
        round_index=spec.round_index,
        fields_name=spec.fields_name,
        position_target=eff_target,
        n_total=n_total,
        n_base_correct=n_base_ok,
        unconditional_flip_rate=float(n_flip_all) / float(n_total),
        conditional_flip_rate_given_correct=float(n_flip_ok) / float(max(1, n_base_ok)),
        mean_donor_margin_shift=shift_sum / float(n_total),
    )
