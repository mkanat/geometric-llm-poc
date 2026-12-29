"""Post-training evaluation, paired cluster bootstrap, and stage promotion gates (`POST_TRAINING.md` §6).

Enforces strict FP32 greedy unconstrained evaluation under `highest_precision_scope`, exact
denominator accounting, matched case subsets, group-paired 10,000-resample bootstrap CIs
(keeping changed-fact twins together), contamination rejection, and stage promotion rules.
"""

from __future__ import annotations

import math
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch

from aro.data.benchmark_registry import stable_json_sha256
from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.nn_utils import highest_precision_scope, module_device
from aro.train.posttrain_rollouts import chunk_by_capacity
from aro.train.public_eval import score_long_context

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from concurrent.futures import Future

    from numpy.typing import NDArray

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.public_eval import LongContextScores

_EVAL_POOL_WORKERS = 8
CD2_DECODE_ROWS = 64

type EvalDomain = Literal[
    "math",
    "code",
    "tools",
    "python_tool",
    "grounding",
    "chat",
    "preference",
    "preference_generation",
    "chat_broad",
    "code_broad",
]
type StageName = Literal["long_extension", "sft", "pref", "rl"]

PRIMARY_METRIC_BY_STAGE: dict[StageName, str] = {
    "long_extension": "grounding",
    "sft": "sft_core",
    "pref": "preference_generation",
    "rl": "macro_verified",
}
SFT_CORE_CELLS: tuple[str, ...] = (
    "math",
    "grounding_answerable",
    "tools",
)
VERIFIED_RL_DOMAINS: tuple[EvalDomain, ...] = (
    "math",
    "code",
    "tools",
    "python_tool",
    "grounding",
    "chat_broad",
    "code_broad",
)
MAX_PUBLIC_MACRO_REGRESSION = 0.01
MAX_PROTECTED_DOMAIN_REGRESSION = 0.02
MIN_PREFERENCE_GAIN = 0.02
MAX_RAW_BPB_REL_RISE = 0.02
SFT_MIN_VALID_STOP_RATE = 0.95
SFT_MIN_PASS_RATE_BY_DOMAIN: dict[EvalDomain, float] = {
    "chat": 0.95,
    "chat_broad": 0.80,
    "code": 0.95,
    "code_broad": 0.85,
    "preference": 0.95,
    "python_tool": 0.95,
    "math": 0.10,
    "grounding": 0.35,
    "tools": 0.15,
}
SFT_REQUIRED_DOMAINS: tuple[EvalDomain, ...] = tuple(SFT_MIN_PASS_RATE_BY_DOMAIN)
SFT_MIN_GROUNDING_MISSING_PASS_RATE = 0.95
SFT_MIN_GROUNDING_ANSWERABLE_PASS_RATE = 0.15
SFT_MATH_LEVELS: tuple[str, ...] = ("math_l1", "math_l2", "math_l3")
SFT_MIN_TOOLS_CHAIN_PASS_RATE = 0.98


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One frozen generative, preference-likelihood, or multi-turn tool evaluation case."""

    case_id: str
    group_id: str
    domain: EvalDomain
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: tuple[int, ...] = (2, 0)
    chosen_ids: tuple[int, ...] | None = None
    rejected_ids: tuple[int, ...] | None = None
    max_turns: int = 1
    private_digest: str = ""
    context_budget: int = 0


@dataclass(frozen=True, slots=True)
class EvalPanel:
    """Frozen evaluation panel specification shared across parent and candidate runs."""

    panel_id: str
    panel_kind: Literal["dev", "locked"]
    cases: tuple[EvalCase, ...]
    raw_windows: tuple[tuple[int, ...], ...] = ()
    raw_window_utf8_bytes: tuple[int, ...] = ()
    long_docs: tuple[tuple[int, ...], ...] = ()
    long_context_lens: tuple[int, ...] = ()
    long_target_window: int = 32
    contamination_hits: int = 0
    verifier_version: str = "v1"

    def sha256(self) -> str:
        """Return deterministic SHA-256 over ALL frozen panel cases, private task digests, raw windows, and long docs."""
        payload = {
            "panel_id": self.panel_id,
            "panel_kind": self.panel_kind,
            "verifier_version": self.verifier_version,
            "cases": [
                {
                    "case_id": c.case_id,
                    "group_id": c.group_id,
                    "domain": c.domain,
                    "prompt_ids": list(c.prompt_ids),
                    "max_new_tokens": c.max_new_tokens,
                    "stop_token_ids": list(c.stop_token_ids),
                    "chosen_ids": None if c.chosen_ids is None else list(c.chosen_ids),
                    "rejected_ids": None if c.rejected_ids is None else list(c.rejected_ids),
                    "max_turns": c.max_turns,
                    "private_digest": c.private_digest,
                    "context_budget": c.context_budget,
                }
                for c in self.cases
            ],
            "raw_windows": [list(w) for w in self.raw_windows],
            "raw_window_utf8_bytes": list(self.raw_window_utf8_bytes),
            "long_docs": [list(d) for d in self.long_docs],
            "long_context_lens": list(self.long_context_lens),
            "long_target_window": self.long_target_window,
        }
        return stable_json_sha256(payload)


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    """Typed outcome returned by a domain verifier for one generated completion."""

    passed: bool
    score: float
    valid_stop: bool
    failure_reason: str | None = None
    content_passed: bool | None = None


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    """Scored result for one evaluation case."""

    case_id: str
    group_id: str
    domain: EvalDomain
    passed: bool
    score: float
    valid_stop: bool
    output_tokens: int
    failure_reason: str | None = None
    context_budget: int = 0
    chosen_sum: float | None = None
    rejected_sum: float | None = None


@dataclass(frozen=True, slots=True)
class DomainMetrics:
    """Exact aggregate metrics for one evaluation domain."""

    domain: str
    eligible: int  # Number of scored cases.
    passed: int
    pass_rate: float
    mean_score: float
    valid_stop_rate: float
    mean_output_tokens: float


@dataclass(frozen=True, slots=True)
class StageEvalReport:
    """Complete evaluation artifact for one checkpoint on a frozen `EvalPanel`."""

    stage: str
    checkpoint_sha256: str
    panel_id: str
    panel_sha256: str
    panel_kind: Literal["dev", "locked"]
    domains: dict[str, DomainMetrics]
    cases: tuple[EvalCaseResult, ...]
    public_macro: float | None = None
    raw_bpb: float | None = None
    raw_nll_sum: float = 0.0
    raw_scored_targets: int = 0
    raw_scored_utf8_bytes: int = 0
    long_context_intact_nll: dict[int, float] | None = None
    long_context_corrupted_nll: dict[int, float] | None = None
    long_context_doc_count: int = 0
    contamination_hits: int = 0
    truncated_by_deadline: bool = False
    raw_window_nll_sums: tuple[float, ...] = ()
    long_window_nll_sums: dict[str, tuple[float, ...]] | None = None
    retention_sha256: str = ""

    @property
    def exploratory(self) -> bool:
        """Quick dev screens are exploratory; only locked panels support release claims."""
        return self.panel_kind != "locked"


@dataclass(frozen=True, slots=True)
class PairedDelta:
    """Paired difference `child - parent` with cluster-bootstrap 95% CI."""

    metric: str
    parent_mean: float
    child_mean: float
    delta: float
    ci95_low: float
    ci95_high: float
    n_cases: int
    n_groups: int
    n_resamples: int


@dataclass(frozen=True, slots=True)
class PreferenceChange:
    """Paired correctness changes and uncertainty when resampling task families."""

    by_family: dict[str, dict[str, int]]
    clustered_delta: PairedDelta
    net_without_best_family: int


@dataclass(frozen=True, slots=True)
class PromotionReport:
    """Structured promotion decision comparing `child` against `parent`."""

    stage: StageName
    primary_metric: str
    primary_delta: PairedDelta
    domain_deltas: dict[str, PairedDelta]
    public_macro_delta: float | None
    raw_bpb_rel_change: float | None
    promote: bool
    confirmed_claim: bool
    reasons: tuple[str, ...]
    reference_primary_delta: PairedDelta | None = None
    preference_change: PreferenceChange | None = None


def is_tools_chain_ok(case: EvalCaseResult) -> bool:
    """Return True when a warehouse `tools` case completed its multi-turn tool chain without chain errors."""
    if not case.valid_stop:
        return False
    fr = case.failure_reason
    if fr is None:
        return True
    return not (
        fr in {"invalid_intermediate_tool_call", "expected_final_answer"}
        or fr.startswith(("invalid_intermediate_tool_call:", "transition_sequence_mismatch", "bad_stop:"))
    )


def summarize_domain(
    domain: str,
    results: Sequence[EvalCaseResult],
) -> DomainMetrics:
    """Compute exact aggregate metrics for one evaluation domain with at least one scored case."""
    n = len(results)
    passed = sum(1 for r in results if r.passed)
    return DomainMetrics(
        domain=domain,
        eligible=n,
        passed=passed,
        pass_rate=passed / float(n),
        mean_score=sum(r.score for r in results) / float(n),
        valid_stop_rate=sum(1 for r in results if r.valid_stop) / float(n),
        mean_output_tokens=sum(r.output_tokens for r in results) / float(n),
    )


def score_raw_windows(
    model: AROLanguageModel,
    windows: Sequence[Sequence[int]],
    utf8_bytes: Sequence[int],
) -> tuple[float, int, int, float, tuple[float, ...]]:
    """Return unrounded FP64 losses and exact denominators for the ordered raw windows."""
    if not windows:
        if utf8_bytes:
            raise ValueError("Raw byte counts without evaluation windows")
        return 0.0, 0, 0, 0.0, ()
    dev = module_device(model)
    sums: list[float] = []
    total_targets = 0
    total_bytes = 0
    for win, n_bytes in zip(windows, utf8_bytes, strict=True):
        if len(win) < 2:
            raise ValueError("Each raw eval window must contain at least 2 tokens")
        if n_bytes <= 0:
            raise ValueError("Each raw eval window requires positive exact target bytes")
        ids = torch.tensor([win[:-1]], dtype=torch.long, device=dev)
        targets = torch.tensor([win[1:]], dtype=torch.long, device=dev)
        token_nll = model.forward_token_nll(ids, targets).to(torch.float64)
        if token_nll.shape != targets.shape or not bool(torch.all(token_nll >= 0).item()):
            raise ValueError("Invalid raw token NLL")
        sums.append(float(token_nll.sum().item()))
        total_targets += len(win) - 1
        total_bytes += int(n_bytes)
    nll_sum = math.fsum(sums)
    if not math.isfinite(nll_sum):
        raise ValueError("Nonfinite raw token NLL")
    bpb = nll_sum / (math.log(2.0) * float(total_bytes))
    return nll_sum, total_targets, total_bytes, bpb, tuple(sums)


def _score_branch_sum_lp(
    model: AROLanguageModel,
    prompt_len: int,
    full_ids: Sequence[int],
    dev: torch.device,
) -> float:
    ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=dev)
    targets = torch.tensor([full_ids[1:]], dtype=torch.long, device=dev)
    nll = model.forward_token_nll(ids, targets).to(torch.float64)[0]
    branch_nll = nll[prompt_len - 1 :]
    value = float(-branch_nll.sum().item())
    if not math.isfinite(value) or value > 0:
        raise ValueError("Invalid preference log probability sum")
    return value


def _preference_branches(case: EvalCase) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if case.chosen_ids is None or case.rejected_ids is None:
        raise ValueError("Preference case requires both branches")
    if not case.prompt_ids or min(len(case.chosen_ids), len(case.rejected_ids)) <= len(case.prompt_ids):
        raise ValueError("Preference branch must extend non-empty prompt_ids")
    if any(ids[:len(case.prompt_ids)] != case.prompt_ids for ids in (case.chosen_ids, case.rejected_ids)):
        raise ValueError("Preference case has inconsistent prompts")
    return case.chosen_ids, case.rejected_ids


def score_preference_case(model: AROLanguageModel, case: EvalCase, dev: torch.device) -> EvalCaseResult:
    """Rank two complete continuations, including their stops, using the same prefix."""
    chosen, rejected = _preference_branches(case)
    prefix = len(case.prompt_ids)
    c_lp = _score_branch_sum_lp(model, prefix, chosen, dev)
    r_lp = _score_branch_sum_lp(model, prefix, rejected, dev)
    passed = c_lp / (len(chosen) - prefix) > r_lp / (len(rejected) - prefix)
    return EvalCaseResult(
        case_id=case.case_id,
        group_id=case.group_id,
        domain=case.domain,
        passed=passed,
        score=1.0 if passed else 0.0,
        valid_stop=True,
        output_tokens=len(chosen) - prefix,
        failure_reason=None if passed else "rejected_preferred",
        context_budget=case.context_budget,
        chosen_sum=c_lp,
        rejected_sum=r_lp,
    )


def _kv_stop_id(case: EvalCase, eod_id: int | None, max_seq_len: int) -> int | None:
    if eod_id is None or case.max_new_tokens <= 0:
        return None
    if len(case.prompt_ids) + case.max_new_tokens > max_seq_len:
        return None
    non_eod = [t for t in case.stop_token_ids if t != eod_id]
    return non_eod[0] if len(non_eod) == 1 else None


def _eval_one_case(
    model: AROLanguageModel,
    session: StaticInferenceSession,
    case: EvalCase,
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    dev: torch.device,
) -> EvalCaseResult:
    if case.chosen_ids is not None and case.rejected_ids is not None:
        return score_preference_case(model, case, dev)
    prompt_t = torch.tensor([case.prompt_ids], dtype=torch.long, device=dev)
    full_out = session.generate(
        prompt_t,
        max_new_tokens=case.max_new_tokens,
        temperature=0.0,
        top_k=0,
        stop_token_ids=case.stop_token_ids,
    )
    gen_slice = full_out[0, len(case.prompt_ids) :].cpu()
    gen_ids = tuple(cast("list[int]", gen_slice.tolist()))  # pyright: ignore[reportUnknownMemberType]
    verdict = verifier(case, gen_ids)
    return EvalCaseResult(
        case_id=case.case_id,
        group_id=case.group_id,
        domain=case.domain,
        passed=verdict.passed,
        score=float(verdict.score),
        valid_stop=verdict.valid_stop,
        output_tokens=len(gen_ids),
        failure_reason=verdict.failure_reason,
        context_budget=case.context_budget,
    )


@dataclass(slots=True)
class _LiveEvalToolCase:
    c_idx: int
    case: EvalCase
    running: list[int]
    total_out: int = 0
    last_turn: tuple[int, ...] = ()


def _eval_multiturn_batched(  # noqa: PLR0913
    session: StaticInferenceSession,
    cases_with_idx: Sequence[tuple[int, EvalCase]],
    *,
    im_end_id: int,
    max_seq_len: int,
    eval_batch_size: int,
    pool: ThreadPoolExecutor,
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[int, ...] | None],
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    verify_futs: dict[int, tuple[EvalCase, int, Future[VerificationVerdict]]],
    stop_deadline_unix: float | None,
) -> bool:
    """Batch multi-turn KV-compatible eval cases in lockstep turns with parallel tool execution."""
    active = [
        _LiveEvalToolCase(c_idx=c_idx, case=case, running=list(case.prompt_ids))
        for c_idx, case in cases_with_idx
    ]
    turn_idx = 0
    while active:
        round_items: list[tuple[_LiveEvalToolCase, int]] = []
        for live in active:
            kv_budget = min(live.case.max_new_tokens - live.total_out, max_seq_len - len(live.running))
            if turn_idx >= live.case.max_turns or kv_budget <= 0:
                verify_futs[live.c_idx] = (live.case, live.total_out, pool.submit(verifier, live.case, live.last_turn))
            else:
                round_items.append((live, kv_budget))
        chunks = chunk_by_capacity(
            round_items,
            prompt_len_fn=lambda it: len(it[0].running),
            budget_fn=operator.itemgetter(1),
            rows_per_item=1,
            max_seq_len=max_seq_len,
            max_rows=eval_batch_size,
        )
        stepped: list[_LiveEvalToolCase] = []
        for chunk in chunks:
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                return True
            prompts = [live.running for live, _ in chunk]
            budgets = [bud for _, bud in chunk]
            act_batch = session.sample_actions(
                prompts,
                max_new_tokens=max(budgets),
                max_new_tokens_per_prompt=budgets,
                group_size=1,
                temperature=0.0,
                top_k=0,
                im_end_token_id=im_end_id,
            )
            for row_i, (live, _bud) in enumerate(chunk):
                turn_ids = act_batch.action_ids[row_i]
                live.running.extend(turn_ids)
                live.total_out += len(turn_ids)
                live.last_turn = turn_ids
                stepped.append(live)

        resp_futs = [pool.submit(tool_responder, live.case, live.last_turn, turn_idx) for live in stepped]
        next_active: list[_LiveEvalToolCase] = []
        for live, fut in zip(stepped, resp_futs, strict=True):
            host_ids = fut.result()
            if host_ids is None:
                verify_futs[live.c_idx] = (live.case, live.total_out, pool.submit(verifier, live.case, live.last_turn))
            else:
                live.running.extend(host_ids)
                next_active.append(live)
        active = next_active
        turn_idx += 1
    return False


def _evaluate_cases_in_pool(  # noqa: PLR0912, PLR0913
    model: AROLanguageModel,
    session: StaticInferenceSession,
    panel: EvalPanel,
    *,
    dev: torch.device,
    pool: ThreadPoolExecutor,
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[int, ...] | None] | None,
    stop_deadline_unix: float | None,
) -> tuple[dict[int, EvalCaseResult], bool]:
    results_by_idx: dict[int, EvalCaseResult] = {}
    verify_futs: dict[int, tuple[EvalCase, int, Future[VerificationVerdict]]] = {}
    eod_id = model.cfg.eod_token_id
    max_seq_len = model.cfg.max_seq_len
    kv_groups: dict[tuple[int, int], list[tuple[int, EvalCase]]] = {}
    multi_tool_groups: dict[int, list[tuple[int, EvalCase]]] = {}
    serial_cases: list[tuple[int, EvalCase]] = []

    for c_idx, case in enumerate(panel.cases):
        is_pref = case.chosen_ids is not None and case.rejected_ids is not None
        is_multi_tool = case.domain in {"tools", "python_tool"} and tool_responder is not None and case.max_turns > 1
        if is_multi_tool:
            (kv_im_end,) = (t for t in case.stop_token_ids if t != eod_id)
            multi_tool_groups.setdefault(kv_im_end, []).append((c_idx, case))
            continue
        im_end_id = None if is_pref else _kv_stop_id(case, eod_id, max_seq_len)
        if im_end_id is not None:
            kv_groups.setdefault((case.max_new_tokens, im_end_id), []).append((c_idx, case))
        else:
            serial_cases.append((c_idx, case))

    eval_batch_size = CD2_DECODE_ROWS if session.graph_decode else (32 if dev.type == "cuda" else 8)
    for (m_tok, im_end_id), grp in kv_groups.items():
        for off in range(0, len(grp), eval_batch_size):
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                return results_by_idx, True
            chunk = grp[off : off + eval_batch_size]
            act_batch = session.sample_actions(
                [c.prompt_ids for _, c in chunk],
                max_new_tokens=m_tok,
                group_size=1,
                temperature=0.0,
                top_k=0,
                im_end_token_id=im_end_id,
            )
            for row_i, (c_idx, case) in enumerate(chunk):
                gen_ids = act_batch.action_ids[row_i]
                verify_futs[c_idx] = (case, len(gen_ids), pool.submit(verifier, case, gen_ids))

    if tool_responder is not None:
        for im_end_id, mt_cases in multi_tool_groups.items():
            if _eval_multiturn_batched(
                session,
                mt_cases,
                im_end_id=im_end_id,
                max_seq_len=max_seq_len,
                eval_batch_size=eval_batch_size,
                pool=pool,
                tool_responder=tool_responder,
                verifier=verifier,
                verify_futs=verify_futs,
                stop_deadline_unix=stop_deadline_unix,
            ):
                return results_by_idx, True

    for c_idx, case in serial_cases:
        if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
            return results_by_idx, True
        results_by_idx[c_idx] = _eval_one_case(model, session, case, verifier, dev)

    for c_idx, (case, out_len, fut) in verify_futs.items():
        verdict = fut.result()
        results_by_idx[c_idx] = EvalCaseResult(
            case_id=case.case_id,
            group_id=case.group_id,
            domain=case.domain,
            passed=verdict.passed,
            score=float(verdict.score),
            valid_stop=verdict.valid_stop,
            output_tokens=out_len,
            failure_reason=verdict.failure_reason,
            context_budget=case.context_budget,
        )
    return results_by_idx, False


def _long_window_sums(scored: Sequence[LongContextScores]) -> dict[str, tuple[float, ...]]:
    long_sums: dict[str, tuple[float, ...]] = {}
    for scores in scored:
        long_sums[f"intact_{scores.context_len}"] = tuple(cast("list[float]", scores.intact.tolist()))
        if scores.corrupted is not None:
            long_sums[f"corrupted_{scores.context_len}"] = tuple(cast("list[float]", scores.corrupted.tolist()))
    if any(not math.isfinite(x) or x < 0 for sums in long_sums.values() for x in sums):
        raise ValueError("Invalid long-context NLL")
    return long_sums


def evaluate_stage(  # noqa: PLR0913, PLR0914
    model: AROLanguageModel,
    panel: EvalPanel,
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    *,
    stage: str,
    checkpoint_sha256: str,
    public_macro: float | None = None,
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[int, ...] | None]
    | None = None,
    stop_deadline_unix: float | None = None,
    panel_sha256: str | None = None,
    use_compile: bool = False,
    graph_decode: bool = False,
) -> StageEvalReport:
    """Evaluate `model` on `panel` using strict FP32: generative, preference-likelihood, and multi-turn tools."""
    was_training = model.training
    dev = module_device(model)
    results_by_idx: dict[int, EvalCaseResult] = {}
    truncated = False
    raw_nll_sum = 0.0
    raw_targets = 0
    raw_bytes = 0
    raw_bpb = 0.0
    raw_sums: tuple[float, ...] = ()
    long_sums: dict[str, tuple[float, ...]] = {}
    long_intact: dict[int, float] | None = None
    long_corrupt: dict[int, float] | None = None

    with highest_precision_scope(), torch.no_grad():
        _ = model.eval()
        pool = ThreadPoolExecutor(max_workers=_EVAL_POOL_WORKERS)
        try:
            compiled_decode = compile_decode_layers(model) if use_compile else None
            session = StaticInferenceSession(model, compiled_decode_layers=compiled_decode, graph_decode=graph_decode)
            results_by_idx, truncated = _evaluate_cases_in_pool(
                model,
                session,
                panel,
                dev=dev,
                pool=pool,
                verifier=verifier,
                tool_responder=tool_responder,
                stop_deadline_unix=stop_deadline_unix,
            )

            if not truncated:
                raw_nll_sum, raw_targets, raw_bytes, raw_bpb, raw_sums = score_raw_windows(
                    model, panel.raw_windows, panel.raw_window_utf8_bytes
                )
            if not truncated and panel.long_docs and panel.long_context_lens:
                if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                    truncated = True
                else:
                    lc_trunc: list[bool] = []
                    lc_scores = score_long_context(
                        session,
                        panel.long_docs,
                        panel.long_context_lens,
                        panel.long_target_window,
                        corrupt=len(panel.long_docs) >= 2,
                        stop_deadline_unix=stop_deadline_unix,
                        truncated_out=lc_trunc,
                    )
                    if lc_trunc:
                        truncated = True
                    else:
                        long_sums = _long_window_sums(lc_scores)
                        long_intact = {
                            s.context_len: float(np.mean(s.intact)) / float(panel.long_target_window)
                            for s in lc_scores
                        }
                        long_corrupt = {
                            s.context_len: float(np.mean(s.corrupted)) / float(panel.long_target_window)
                            for s in lc_scores
                            if s.corrupted is not None
                        }
        finally:
            pool.shutdown(wait=not truncated, cancel_futures=truncated)
            if was_training:
                _ = model.train()

    results = [results_by_idx[i] for i in sorted(results_by_idx)]
    return StageEvalReport(
        stage=stage,
        checkpoint_sha256=checkpoint_sha256,
        panel_id=panel.panel_id,
        panel_sha256=panel.sha256() if panel_sha256 is None else panel_sha256,
        panel_kind=panel.panel_kind,
        domains=summarize_cases(results),
        cases=tuple(results),
        public_macro=public_macro,
        raw_bpb=raw_bpb if raw_targets > 0 else None,
        raw_nll_sum=raw_nll_sum,
        raw_scored_targets=raw_targets,
        raw_scored_utf8_bytes=raw_bytes,
        long_context_intact_nll=long_intact,
        long_context_corrupted_nll=long_corrupt,
        long_context_doc_count=len(panel.long_docs) if long_intact is not None else 0,
        raw_window_nll_sums=raw_sums,
        long_window_nll_sums=long_sums or None,
        contamination_hits=panel.contamination_hits,
        truncated_by_deadline=truncated,
    )


type _GroupArrays = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int]


def _to_group_arrays(
    parent_vals: Mapping[str, list[float]],
    child_vals: Mapping[str, list[float]],
) -> _GroupArrays:
    groups = sorted(parent_vals.keys())
    p_sums = np.array([sum(parent_vals[g]) for g in groups], dtype=np.float64)
    c_sums = np.array([sum(child_vals[g]) for g in groups], dtype=np.float64)
    counts = np.array([len(parent_vals[g]) for g in groups], dtype=np.float64)
    return p_sums, c_sums, counts, int(counts.sum())


def _bootstrap_group_arrays(
    arrays: _GroupArrays,
    *,
    metric: str,
    n_resamples: int,
    seed: int,
) -> PairedDelta:
    p_sums, c_sums, counts, total_cases = arrays
    parent_mean = float(p_sums.sum() / total_cases)
    child_mean = float(c_sums.sum() / total_cases)
    delta = child_mean - parent_mean

    rng = np.random.default_rng(seed)
    n_g = len(p_sums)
    idx = rng.integers(0, n_g, size=(n_resamples, n_g))
    diff_sums = (c_sums - p_sums)[idx].sum(axis=1)
    boot_counts = counts[idx].sum(axis=1)
    boot_deltas = diff_sums / boot_counts
    lo = float(np.percentile(boot_deltas, 2.5))
    hi = float(np.percentile(boot_deltas, 97.5))
    return PairedDelta(
        metric=metric,
        parent_mean=parent_mean,
        child_mean=child_mean,
        delta=delta,
        ci95_low=lo,
        ci95_high=hi,
        n_cases=total_cases,
        n_groups=n_g,
        n_resamples=n_resamples,
    )


def summarize_cases(results: Sequence[EvalCaseResult]) -> dict[str, DomainMetrics]:
    """Summarize `results` per domain, in sorted domain order."""
    by_domain: dict[str, list[EvalCaseResult]] = {}
    for res in results:
        by_domain.setdefault(res.domain, []).append(res)
    return {dom: summarize_domain(dom, by_domain[dom]) for dom in sorted(by_domain)}


def _validate_summaries(report: StageEvalReport) -> None:
    if report.domains != summarize_cases(report.cases):
        raise ValueError("Evaluation roster and domain summaries disagree")


def _index_cases_strict(cases: Sequence[EvalCaseResult]) -> dict[str, EvalCaseResult]:
    out: dict[str, EvalCaseResult] = {}
    for c in cases:
        if c.case_id in out:
            raise ValueError(f"Duplicate case_id {c.case_id!r} in evaluation report")
        if not 0 <= c.score <= 1 or c.passed != (c.score > 0) or (c.passed and c.failure_reason is not None):
            raise ValueError(f"Invalid evaluation verdict on {c.case_id}")
        if c.passed and not c.valid_stop:
            raise ValueError(f"Case {c.case_id} passed without a valid stop")
        if c.output_tokens < 0 or (c.valid_stop and not c.output_tokens):
            raise ValueError(f"Invalid output token count on {c.case_id}")
        out[c.case_id] = c
    return out


def _validate_case_output(case: EvalCase, row: EvalCaseResult) -> None:
    if case.domain != "preference":
        if row.output_tokens > case.max_new_tokens:
            raise ValueError(f"Output exceeds generation budget on {case.case_id}")
        if row.chosen_sum is not None or row.rejected_sum is not None:
            raise ValueError(f"Unexpected ranking evidence on {case.case_id}")
        return

    chosen, rejected = _preference_branches(case)
    n_chosen = len(chosen) - len(case.prompt_ids)
    n_rejected = len(rejected) - len(case.prompt_ids)
    if row.chosen_sum is None or row.rejected_sum is None or any(
        not math.isfinite(lp) or lp > 0 for lp in (row.chosen_sum, row.rejected_sum)
    ):
        raise ValueError(f"Invalid preference log probability sums on {case.case_id}")
    passed = row.chosen_sum / n_chosen > row.rejected_sum / n_rejected
    if not row.valid_stop or row.output_tokens != n_chosen or row.passed != passed or row.score not in {0.0, 1.0}:
        raise ValueError(f"Inconsistent preference result on {case.case_id}")


def validate_eval_roster(panel: EvalPanel, report: StageEvalReport) -> None:
    """Require one result per case, with the original grouping."""
    if report.panel_id != panel.panel_id or report.panel_kind != panel.panel_kind:
        raise ValueError("Evaluation roster belongs to a different panel")
    if report.panel_sha256 != panel.sha256() or report.contamination_hits != panel.contamination_hits:
        raise ValueError("Evaluation roster disagrees with frozen panel digest or contamination count")
    expected = {c.case_id: c for c in panel.cases}
    if len(expected) != len(panel.cases):
        raise ValueError("Duplicate case_id in frozen evaluation panel")
    actual = _index_cases_strict(report.cases)
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    if extra or (missing and not report.truncated_by_deadline):
        raise ValueError(f"Evaluation roster mismatch: {len(missing)} missing, {len(extra)} unexpected")
    for case in panel.cases:
        row = actual.get(case.case_id)
        if row is None:
            continue
        if (case.group_id, case.domain, case.context_budget) != (row.group_id, row.domain, row.context_budget):
            raise ValueError(f"Evaluation roster metadata mismatch on {case.case_id}")
        _validate_case_output(case, row)
    _validate_summaries(report)


def _pair_cases_by_cell(
    parent: StageEvalReport,
    child: StageEvalReport,
) -> dict[str, _GroupArrays]:
    if parent.panel_kind != child.panel_kind or parent.panel_id != child.panel_id:
        raise ValueError("Mismatched evaluation panel kind or ID")
    p_map = _index_cases_strict(parent.cases)
    c_map = _index_cases_strict(child.cases)
    if p_map.keys() != c_map.keys():
        raise ValueError("Parent and child scored different case subsets")
    _validate_summaries(parent)
    _validate_summaries(child)
    shared_ids = sorted(p_map)

    p_by_cell: dict[str, dict[str, list[float]]] = {}
    c_by_cell: dict[str, dict[str, list[float]]] = {}
    for cid in shared_ids:
        pc = p_map[cid]
        cc = c_map[cid]
        if pc.group_id != cc.group_id or pc.domain != cc.domain or pc.context_budget != cc.context_budget:
            raise ValueError(f"Group ID or domain mismatch on case {cid!r}: {pc.group_id!r} vs {cc.group_id!r}")
        p_val = 1.0 if pc.passed else 0.0
        c_val = 1.0 if cc.passed else 0.0
        p_by_cell.setdefault(pc.domain, {}).setdefault(pc.group_id, []).append(p_val)
        c_by_cell.setdefault(pc.domain, {}).setdefault(cc.group_id, []).append(c_val)
        if pc.domain == "grounding":
            if pc.context_budget > 0:
                sub_cell = "grounding_short" if pc.context_budget < 4096 else "grounding_long"
                p_by_cell.setdefault(sub_cell, {}).setdefault(pc.group_id, []).append(p_val)
                c_by_cell.setdefault(sub_cell, {}).setdefault(cc.group_id, []).append(c_val)
            ans_cell = "grounding_missing" if pc.case_id.endswith("_missing") else "grounding_answerable"
            p_by_cell.setdefault(ans_cell, {}).setdefault(pc.group_id, []).append(p_val)
            c_by_cell.setdefault(ans_cell, {}).setdefault(cc.group_id, []).append(c_val)

    return {cell: _to_group_arrays(p_by_cell[cell], c_by_cell[cell]) for cell in sorted(p_by_cell)}


def _macro_cells_delta_from_arrays(
    arrays_by_cell: Mapping[str, _GroupArrays],
    cells: Sequence[str],
    *,
    metric_name: str,
    n_resamples: int,
    seed: int,
) -> PairedDelta:
    present = sorted(c for c in cells if c in arrays_by_cell)
    if not present:
        raise ValueError(f"No matched cases for primary metric {metric_name!r}")
    rng = np.random.default_rng(seed)
    boot_total = np.zeros(n_resamples, dtype=np.float64)
    p_macro = 0.0
    c_macro = 0.0
    total_cases = 0
    total_groups = 0
    for cell in present:
        p_sums, c_sums, counts, n_cases = arrays_by_cell[cell]
        n_g = len(p_sums)
        total_cases += n_cases
        total_groups += n_g
        p_macro += float(p_sums.sum() / n_cases)
        c_macro += float(c_sums.sum() / n_cases)
        idx = rng.integers(0, n_g, size=(n_resamples, n_g))
        boot_total += (c_sums - p_sums)[idx].sum(axis=1) / counts[idx].sum(axis=1)
    p_macro /= float(len(present))
    c_macro /= float(len(present))
    boot_macro = boot_total / float(len(present))
    return PairedDelta(
        metric=metric_name,
        parent_mean=p_macro,
        child_mean=c_macro,
        delta=c_macro - p_macro,
        ci95_low=float(np.percentile(boot_macro, 2.5)),
        ci95_high=float(np.percentile(boot_macro, 97.5)),
        n_cases=total_cases,
        n_groups=total_groups,
        n_resamples=n_resamples,
    )


def _select_primary_delta(
    stage: StageName,
    arrays_by_cell: Mapping[str, _GroupArrays],
    *,
    domain_deltas: Mapping[str, PairedDelta] | None = None,
    n_resamples: int,
    seed: int,
) -> PairedDelta:
    primary_metric = PRIMARY_METRIC_BY_STAGE[stage]
    if primary_metric == "macro_verified":
        return _macro_cells_delta_from_arrays(
            arrays_by_cell,
            VERIFIED_RL_DOMAINS,
            metric_name="macro_verified",
            n_resamples=n_resamples,
            seed=seed,
        )
    if primary_metric == "sft_core":
        return _macro_cells_delta_from_arrays(
            arrays_by_cell,
            SFT_CORE_CELLS,
            metric_name="sft_core",
            n_resamples=n_resamples,
            seed=seed,
        )
    if primary_metric not in arrays_by_cell:
        raise ValueError(f"Primary metric {primary_metric!r} for stage {stage!r} missing from evaluated domains")
    if domain_deltas is not None:
        return domain_deltas[primary_metric]
    return _bootstrap_group_arrays(
        arrays_by_cell[primary_metric],
        metric=primary_metric,
        n_resamples=n_resamples,
        seed=seed,
    )


def _check_sft_promotion_floors(  # noqa: PLR0912
    child: StageEvalReport,
    domain_deltas: Mapping[str, PairedDelta],
    reasons: list[str],
) -> None:
    missing_sft_doms = [
        d
        for d in SFT_REQUIRED_DOMAINS
        if d not in child.domains
    ]
    if missing_sft_doms:
        reasons.append(f"{child.panel_kind} SFT promotion missing required domains: {missing_sft_doms}")
    missing_core = [c for c in SFT_CORE_CELLS if c not in domain_deltas]
    if missing_core:
        reasons.append(f"sft promotion missing required core cells: {missing_core}")
    if "grounding" in domain_deltas and "grounding_missing" not in domain_deltas:
        reasons.append("sft promotion missing required grounding subcell: 'grounding_missing'")
    for dom_name, min_pass in (
        *SFT_MIN_PASS_RATE_BY_DOMAIN.items(),
        ("grounding_missing", SFT_MIN_GROUNDING_MISSING_PASS_RATE),
        ("grounding_answerable", SFT_MIN_GROUNDING_ANSWERABLE_PASS_RATE),
    ):
        cell_delta = domain_deltas.get(dom_name)
        if cell_delta is not None and cell_delta.child_mean + 1e-12 < min_pass:
            reasons.append(
                f"sft {dom_name!r} pass_rate {cell_delta.child_mean:.4f} < required {min_pass:.2f}"
            )
    for dom_name, dm in sorted(child.domains.items()):
        if dom_name == "preference":
            continue
        if dm.valid_stop_rate + 1e-12 < SFT_MIN_VALID_STOP_RATE:
            reasons.append(
                f"sft {dom_name!r} valid_stop_rate {dm.valid_stop_rate:.4f} < required {SFT_MIN_VALID_STOP_RATE:.2f}"
            )
    math_cases = [c for c in child.cases if c.domain == "math"]
    math_by_level = {
        lvl: [c for c in math_cases if c.case_id.startswith(f"{lvl}_")]
        for lvl in SFT_MATH_LEVELS
    }
    if any(math_by_level.values()):
        for lvl, lvl_cases in math_by_level.items():
            if not lvl_cases:
                reasons.append(f"sft {lvl!r} missing from math evaluation panel")
            elif not any(c.passed for c in lvl_cases):
                reasons.append(f"sft {lvl!r} pass_rate 0.0000 must be > 0.0")
    tools_cases = [c for c in child.cases if c.domain == "tools"]
    if tools_cases:
        chain_ok = sum(1 for c in tools_cases if is_tools_chain_ok(c))
        chain_rate = chain_ok / float(len(tools_cases))
        if chain_rate + 1e-12 < SFT_MIN_TOOLS_CHAIN_PASS_RATE:
            reasons.append(
                f"sft 'tools' chain_pass_rate {chain_rate:.4f} < required {SFT_MIN_TOOLS_CHAIN_PASS_RATE:.2f}"
            )


def _check_reference_promotion(  # noqa: PLR0913
    stage: StageName,
    reference_report: StageEvalReport,
    child: StageEvalReport,
    *,
    n_resamples: int,
    seed: int,
    reasons: list[str],
) -> tuple[PairedDelta, bool]:
    if reference_report.panel_sha256 != child.panel_sha256:
        raise ValueError("Reference and child reports must come from the exact same frozen panel")
    ref_arrays = _pair_cases_by_cell(reference_report, child)
    ref_primary_delta = _select_primary_delta(
        stage,
        ref_arrays,
        n_resamples=n_resamples,
        seed=seed,
    )
    if reference_report.truncated_by_deadline:
        reasons.append("reference evaluation truncated by wall-clock deadline")
    if reference_report.contamination_hits > 0:
        reasons.append(f"contamination detected on reference: {reference_report.contamination_hits}")
    if ref_primary_delta.delta <= 0.0:
        reasons.append(
            f"primary metric {ref_primary_delta.metric!r} did not improve vs reference ({ref_primary_delta.delta:+.4f})"
        )
    ref_positive_ci = ref_primary_delta.ci95_low > 0.0
    if child.panel_kind == "locked" and not ref_positive_ci:
        reasons.append(
            f"locked primary 95% CI lower bound vs reference {ref_primary_delta.ci95_low:+.4f} is not positive"
        )
    return ref_primary_delta, ref_positive_ci


def _check_preference_generations(report: StageEvalReport, reasons: list[str]) -> None:
    """Require one independently generated answer for each ranked prompt."""
    ranks = {c.case_id for c in report.cases if c.domain == "preference"}
    generations = [c for c in report.cases if c.domain == "preference_generation"]
    if len(generations) != len(ranks) or {c.group_id for c in generations} != ranks:
        reasons.append("preference promotion requires a generation for every ranked prompt")


def _preference_change(  # noqa: PLR0913
    parent: StageEvalReport,
    child: StageEvalReport,
    families: Mapping[str, str] | None,
    reasons: list[str],
    *,
    n_resamples: int,
    seed: int,
) -> PreferenceChange | None:
    """Count gains and losses on matched prompts. Keep task families intact in the second bootstrap."""
    _check_preference_generations(parent, reasons)
    _check_preference_generations(child, reasons)
    if reasons:
        return None
    prior = {c.case_id: c for c in parent.cases}
    after = {c.case_id: c for c in child.cases}
    before_by_family: dict[str, list[float]] = {}
    after_by_family: dict[str, list[float]] = {}
    counts: dict[str, dict[str, int]] = {}
    for c in child.cases:
        if c.domain != "preference_generation":
            continue
        family = families.get(c.case_id) if families else None
        if not family or not families or family != families.get(c.group_id):
            reasons.append("preference promotion requires matched task families for all ranked and generated answers")
            return None
        p = prior[c.case_id]
        before_by_family.setdefault(family, []).append(float(p.passed))
        after_by_family.setdefault(family, []).append(float(c.passed))
        row = counts.setdefault(family, {})
        for name, value in (
            ("eligible", True), ("parent", p.passed), ("child", c.passed),
            ("gains", c.passed and not p.passed), ("losses", p.passed and not c.passed),
            ("ranking_gains", after[c.group_id].passed and not prior[c.group_id].passed),
            ("ranking_losses", prior[c.group_id].passed and not after[c.group_id].passed),
        ):
            row[name] = row.get(name, 0) + int(value)
    clustered = _bootstrap_group_arrays(
        _to_group_arrays(before_by_family, after_by_family),
        metric="preference_generation", n_resamples=n_resamples, seed=seed,
    )
    nets = [row["gains"] - row["losses"] for row in counts.values()]
    remaining = sum(nets) - max(nets)
    if 0 < clustered.delta < MIN_PREFERENCE_GAIN - 1e-12:
        reasons.append("preference generation gain is below two percentage points")
    if clustered.delta > 0 and remaining <= 0:
        reasons.append("preference generation gain disappears without the strongest task family")
    if child.panel_kind == "locked" and clustered.ci95_low <= 0:
        reasons.append("locked preference generation family bootstrap lower bound is not positive")
    cell = "preference_generation"
    if parent.domains[cell].valid_stop_rate - child.domains[cell].valid_stop_rate > MAX_PROTECTED_DOMAIN_REGRESSION + 1e-12:
        reasons.append("preference generation valid stops regressed by more than two percentage points")
    return PreferenceChange(counts, clustered, remaining)


def promotion_report(  # noqa: PLR0912, PLR0913, PLR0915
    stage: StageName,
    parent: StageEvalReport,
    child: StageEvalReport,
    *,
    reference_report: StageEvalReport | None = None,
    preference_families: Mapping[str, str] | None = None,
    require_reference: bool,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> PromotionReport:
    """Apply `POST_TRAINING.md` §6 promotion and unconditional locked confirmation quotas to `child` vs `parent`."""
    if parent.panel_sha256 != child.panel_sha256:
        raise ValueError("Parent and child reports must come from the exact same frozen panel")
    if n_resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {n_resamples}")
    primary_metric = PRIMARY_METRIC_BY_STAGE[stage]
    arrays_by_cell = _pair_cases_by_cell(parent, child)
    domain_deltas: dict[str, PairedDelta] = {
        cell: _bootstrap_group_arrays(arr, metric=cell, n_resamples=n_resamples, seed=seed)
        for cell, arr in arrays_by_cell.items()
    }
    primary_delta = _select_primary_delta(
        stage,
        arrays_by_cell,
        domain_deltas=domain_deltas,
        n_resamples=n_resamples,
        seed=seed,
    )

    reasons: list[str] = []
    if parent.truncated_by_deadline or child.truncated_by_deadline:
        reasons.append("evaluation truncated by wall-clock deadline")
    preference_change = None
    if stage == "pref":
        preference_change = _preference_change(
            parent, child, preference_families, reasons, n_resamples=n_resamples, seed=seed,
        )
    if child.panel_kind == "locked":
        if parent.raw_scored_targets < 131_072:
            reasons.append(f"locked parent raw_scored_targets {parent.raw_scored_targets} < required 131072")
        if child.raw_scored_targets < 131_072:
            reasons.append(f"locked child raw_scored_targets {child.raw_scored_targets} < required 131072")
        if primary_metric == "macro_verified":
            missing_rl = [d for d in VERIFIED_RL_DOMAINS if d not in domain_deltas]
            if missing_rl:
                reasons.append(f"locked RL promotion missing verified domains: {missing_rl}")
            for d_name in VERIFIED_RL_DOMAINS:
                if d_name in domain_deltas and domain_deltas[d_name].n_groups < 128:
                    reasons.append(
                        f"locked cell {d_name!r} independent groups {domain_deltas[d_name].n_groups} < required 128"
                    )
        elif primary_metric == "sft_core":
            for d_name in SFT_CORE_CELLS:
                if d_name in domain_deltas and domain_deltas[d_name].n_groups < 128:
                    reasons.append(
                        f"locked cell {d_name!r} independent groups {domain_deltas[d_name].n_groups} < required 128"
                    )
        elif primary_delta.n_groups < 128:
            reasons.append(
                f"locked primary cell {primary_metric!r} independent groups {primary_delta.n_groups} < required 128"
            )
        if parent.long_context_doc_count < 64 or child.long_context_doc_count < 64:
            reasons.append(
                f"locked {stage} requires >=64 matched long windows on parent ({parent.long_context_doc_count}) "
                + f"and child ({child.long_context_doc_count})"
            )
        if stage == "long_extension" and "grounding_long" in domain_deltas and "grounding_short" not in domain_deltas:
            reasons.append("locked long_extension requires matched short grounding control cell")
        if n_resamples < 10_000:
            reasons.append(f"locked bootstrap resamples {n_resamples} < required 10000")
    if parent.contamination_hits > 0 or child.contamination_hits > 0:
        reasons.append(
            f"contamination detected: parent={parent.contamination_hits}, child={child.contamination_hits}"
        )

    require_retention = child.panel_kind == "locked" or stage in {"sft", "pref"}
    public_delta: float | None = None
    if any(v is not None and not 0 <= v <= 1 for v in (parent.public_macro, child.public_macro)):
        reasons.append("public_macro must be in [0, 1]")
    elif parent.public_macro is not None and child.public_macro is not None:
        public_delta = child.public_macro - parent.public_macro
        if public_delta < -MAX_PUBLIC_MACRO_REGRESSION - 1e-12:
            reasons.append(
                f"public macro regression {public_delta:+.4f} exceeds -{MAX_PUBLIC_MACRO_REGRESSION:.2f}"
            )
    elif require_retention:
        reasons.append(f"{child.panel_kind} promotion requires public_macro on both parent and child")

    raw_bpb_rel: float | None = None
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in (parent.raw_bpb, child.raw_bpb)):
        reasons.append("raw_bpb must be finite and positive")
    elif parent.raw_bpb is not None and child.raw_bpb is not None:
        raw_bpb_rel = (child.raw_bpb - parent.raw_bpb) / parent.raw_bpb
        if raw_bpb_rel > MAX_RAW_BPB_REL_RISE + 1e-12:
            reasons.append(
                f"raw BPB rose by {raw_bpb_rel * 100.0:.2f}% (> {MAX_RAW_BPB_REL_RISE * 100.0:.1f}%)"
            )
    elif require_retention:
        reasons.append(f"{child.panel_kind} promotion requires raw_bpb on both parent and child")

    for dom, d in domain_deltas.items():
        if d.delta < -MAX_PROTECTED_DOMAIN_REGRESSION - 1e-12:
            reasons.append(
                f"protected domain {dom!r} regressed by {d.delta:+.4f} (> 0.02 loss)"
            )

    if stage == "long_extension" and "grounding_long" in domain_deltas and domain_deltas["grounding_long"].delta <= 0.0:
        reasons.append(
            f"long_extension grounding_long did not improve ({domain_deltas['grounding_long'].delta:+.4f})"
        )

    if stage == "sft":
        _check_sft_promotion_floors(child, domain_deltas, reasons)

    if primary_delta.delta <= 0.0:
        reasons.append(f"primary metric {primary_metric!r} did not improve ({primary_delta.delta:+.4f})")

    positive_ci = primary_delta.ci95_low > 0.0
    if child.panel_kind == "locked" and not positive_ci:
        reasons.append(
            f"locked primary 95% CI lower bound {primary_delta.ci95_low:+.4f} is not positive"
        )

    ref_primary_delta: PairedDelta | None = None
    ref_positive_ci = True
    if reference_report is not None:
        ref_primary_delta, ref_positive_ci = _check_reference_promotion(
            stage,
            reference_report,
            child,
            n_resamples=n_resamples,
            seed=seed,
            reasons=reasons,
        )
    elif require_reference:
        ref_positive_ci = False
        reasons.append(f"{stage} promotion requires reference_report for comparison")

    promote = len(reasons) == 0
    confirmed_claim = promote and positive_ci and ref_positive_ci and not child.exploratory

    return PromotionReport(
        stage=stage,
        primary_metric=primary_metric,
        primary_delta=primary_delta,
        domain_deltas=domain_deltas,
        public_macro_delta=public_delta,
        raw_bpb_rel_change=raw_bpb_rel,
        promote=promote,
        confirmed_claim=confirmed_claim,
        reasons=tuple(reasons),
        reference_primary_delta=ref_primary_delta,
        preference_change=preference_change,
    )
