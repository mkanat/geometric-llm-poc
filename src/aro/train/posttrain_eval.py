"""Post-training evaluation, paired cluster bootstrap, and stage promotion gates (`POST_TRAINING.md` §6).

Enforces strict FP32 greedy unconstrained evaluation under `highest_precision_scope`, exact
denominator accounting, matched eligible subsets, group-paired 10,000-resample bootstrap CIs
(keeping changed-fact twins together), contamination rejection, and stage promotion rules.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch

from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.nn_utils import highest_precision_scope, module_device
from aro.train.public_eval import score_long_context, stable_digest

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from concurrent.futures import Future

    from numpy.typing import NDArray

    from aro.models.aro_lm import AROLanguageModel

_EVAL_POOL_WORKERS = 8

type EvalDomain = Literal[
    "math",
    "code",
    "tools",
    "python_tool",
    "grounding",
    "chat",
    "preference",
    "chat_broad",
    "code_broad",
]
type StageName = Literal["long_extension", "sft", "pref", "rl"]

PRIMARY_METRIC_BY_STAGE: dict[StageName, str] = {
    "long_extension": "grounding",
    "sft": "chat",
    "pref": "preference",
    "rl": "macro_verified",
}
VERIFIED_RL_DOMAINS_V1: tuple[EvalDomain, ...] = ("math", "code", "tools", "grounding")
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
MAX_RAW_BPB_REL_RISE = 0.02
SFT_MIN_VALID_STOP_RATE = 0.90
SFT_MIN_PASS_RATE_BY_DOMAIN: dict[str, float] = {
    "chat": 0.50,
    "chat_broad": 0.50,
    "code_broad": 0.25,
}


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One frozen generative, preference-likelihood, or multi-turn tool evaluation case."""

    case_id: str
    group_id: str
    domain: EvalDomain
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: tuple[int, ...] = (2, 0)
    eligible: bool = True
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
                    "eligible": c.eligible,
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
        return stable_digest(payload)


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    """Typed outcome returned by a domain verifier for one generated completion."""

    passed: bool
    score: float
    valid_stop: bool
    failure_reason: str | None = None


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    """Scored result for one eligible evaluation case."""

    case_id: str
    group_id: str
    domain: EvalDomain
    passed: bool
    score: float
    valid_stop: bool
    output_tokens: int
    failure_reason: str | None = None
    context_budget: int = 0


@dataclass(frozen=True, slots=True)
class DomainMetrics:
    """Exact aggregate metrics for one evaluation domain."""

    domain: str
    eligible: int
    excluded: int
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
class PromotionReport:
    """Structured promotion decision comparing `child` against `parent` (and optional `base`)."""

    stage: StageName
    primary_metric: str
    primary_delta: PairedDelta
    domain_deltas: dict[str, PairedDelta]
    public_macro_delta: float | None
    raw_bpb_rel_change: float | None
    cumulative_vs_base: dict[str, float]
    promote: bool
    confirmed_claim: bool
    reasons: tuple[str, ...]


def summarize_domain(
    domain: str,
    results: Sequence[EvalCaseResult],
    excluded: int,
) -> DomainMetrics:
    """Compute exact aggregate metrics for one evaluation domain."""
    n = len(results)
    if n == 0:
        return DomainMetrics(
            domain=domain,
            eligible=0,
            excluded=excluded,
            passed=0,
            pass_rate=0.0,
            mean_score=0.0,
            valid_stop_rate=0.0,
            mean_output_tokens=0.0,
        )
    passed = sum(1 for r in results if r.passed)
    return DomainMetrics(
        domain=domain,
        eligible=n,
        excluded=excluded,
        passed=passed,
        pass_rate=passed / float(n),
        mean_score=sum(r.score for r in results) / float(n),
        valid_stop_rate=sum(1 for r in results if r.valid_stop) / float(n),
        mean_output_tokens=sum(r.output_tokens for r in results) / float(n),
    )


def _score_raw_windows_fp64(
    model: AROLanguageModel,
    windows: Sequence[Sequence[int]],
    utf8_bytes: Sequence[int],
) -> tuple[float, int, int, float]:
    if not windows:
        return 0.0, 0, 0, 0.0
    if len(windows) != len(utf8_bytes):
        raise ValueError("raw_window_utf8_bytes length must match raw_windows")
    dev = module_device(model)
    nll_sum = 0.0
    total_targets = 0
    total_bytes = 0
    for win, n_bytes in zip(windows, utf8_bytes, strict=True):
        if len(win) < 2:
            raise ValueError("Each raw eval window must contain at least 2 tokens")
        ids = torch.tensor([win[:-1]], dtype=torch.long, device=dev)
        targets = torch.tensor([win[1:]], dtype=torch.long, device=dev)
        token_nll = model.forward_token_nll(ids, targets).to(torch.float64)
        nll_sum += float(token_nll.sum().item())
        total_targets += len(win) - 1
        total_bytes += int(n_bytes)
    bpb = nll_sum / (math.log(2.0) * float(total_bytes))
    return nll_sum, total_targets, total_bytes, bpb


def _score_branch_mean_lp(
    model: AROLanguageModel,
    prompt_len: int,
    full_ids: Sequence[int],
    dev: torch.device,
) -> float:
    if len(full_ids) <= prompt_len or prompt_len < 1:
        raise ValueError("Preference branch must extend non-empty prompt_ids")
    ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=dev)
    targets = torch.tensor([full_ids[1:]], dtype=torch.long, device=dev)
    nll = model.forward_token_nll(ids, targets).to(torch.float64)[0]
    branch_nll = nll[prompt_len - 1 :]
    return float(-branch_nll.mean().item())


def _kv_stop_id(case: EvalCase, eod_id: int | None, max_seq_len: int) -> int | None:
    if eod_id is None or case.max_new_tokens <= 0:
        return None
    if len(case.prompt_ids) + case.max_new_tokens > max_seq_len:
        return None
    non_eod = [t for t in case.stop_token_ids if t != eod_id]
    return non_eod[0] if len(non_eod) == 1 else None


def _eval_one_case(  # noqa: PLR0913, PLR0914, PLR0917
    model: AROLanguageModel,
    session: StaticInferenceSession,
    case: EvalCase,
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    dev: torch.device,
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[tuple[int, ...] | None, bool]]
    | None,
) -> EvalCaseResult:
    if case.chosen_ids is not None and case.rejected_ids is not None:
        c_lp = _score_branch_mean_lp(model, len(case.prompt_ids), case.chosen_ids, dev)
        r_lp = _score_branch_mean_lp(model, len(case.prompt_ids), case.rejected_ids, dev)
        passed = c_lp > r_lp
        return EvalCaseResult(
            case_id=case.case_id,
            group_id=case.group_id,
            domain=case.domain,
            passed=passed,
            score=1.0 if passed else 0.0,
            valid_stop=True,
            output_tokens=len(case.chosen_ids) - len(case.prompt_ids),
            failure_reason=None if passed else "rejected_preferred",
            context_budget=case.context_budget,
        )
    eod_id = model.cfg.eod_token_id
    if case.domain in {"tools", "python_tool"} and tool_responder is not None and case.max_turns > 1:
        running = list(case.prompt_ids)
        total_out_tokens = 0
        last_turn_ids: tuple[int, ...] = ()
        remaining = case.max_new_tokens
        non_eod = [t for t in case.stop_token_ids if t != eod_id] if eod_id is not None else []
        kv_im_end = non_eod[0] if len(non_eod) == 1 else None
        for turn_idx in range(case.max_turns):
            if remaining <= 0:
                break
            kv_budget = min(remaining, model.cfg.max_seq_len - len(running))
            if kv_im_end is not None and kv_budget > 0:
                turn_ids = session.sample_actions(
                    [running],
                    max_new_tokens=kv_budget,
                    group_size=1,
                    temperature=0.0,
                    top_k=0,
                    im_end_token_id=kv_im_end,
                ).action_ids[0]
            else:
                prompt_t = torch.tensor([running], dtype=torch.long, device=dev)
                full_out = session.generate(
                    prompt_t,
                    max_new_tokens=remaining,
                    temperature=0.0,
                    top_k=0,
                    stop_token_ids=case.stop_token_ids,
                )
                turn_slice = full_out[0, len(running) :].cpu()
                turn_ids = tuple(cast("list[int]", turn_slice.tolist()))
            running.extend(turn_ids)
            total_out_tokens += len(turn_ids)
            last_turn_ids = turn_ids
            remaining -= len(turn_ids)
            host_ids, done = tool_responder(case, turn_ids, turn_idx)
            if done or host_ids is None:
                break
            running.extend(host_ids)
        verdict = verifier(case, last_turn_ids)
        return EvalCaseResult(
            case_id=case.case_id,
            group_id=case.group_id,
            domain=case.domain,
            passed=verdict.passed,
            score=float(verdict.score),
            valid_stop=verdict.valid_stop,
            output_tokens=total_out_tokens,
            failure_reason=verdict.failure_reason,
            context_budget=case.context_budget,
        )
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
    remaining: int
    total_out: int = 0
    last_turn: tuple[int, ...] = ()


def _chunk_eval_by_capacity(
    items: Sequence[tuple[_LiveEvalToolCase, int]],
    *,
    max_seq_len: int,
    max_batch: int,
) -> list[list[tuple[_LiveEvalToolCase, int]]]:
    chunks: list[list[tuple[_LiveEvalToolCase, int]]] = []
    meta: list[tuple[int, int, int]] = []
    for item in items:
        p_len = len(item[0].running)
        bud = item[1]
        placed = False
        for idx, (cnt, cur_p, cur_b) in enumerate(meta):
            new_p = max(cur_p, p_len)
            new_b = max(cur_b, bud)
            if cnt + 1 <= max_batch and new_p + new_b <= max_seq_len:
                chunks[idx].append(item)
                meta[idx] = (cnt + 1, new_p, new_b)
                placed = True
                break
        if not placed:
            chunks.append([item])
            meta.append((1, p_len, bud))
    return chunks


def _eval_multiturn_batched(  # noqa: PLR0912, PLR0913
    session: StaticInferenceSession,
    cases_with_idx: Sequence[tuple[int, EvalCase]],
    *,
    im_end_id: int,
    max_seq_len: int,
    eval_batch_size: int,
    pool: ThreadPoolExecutor,
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[tuple[int, ...] | None, bool]],
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    verify_futs: dict[int, tuple[EvalCase, int, Future[VerificationVerdict]]],
    stop_deadline_unix: float | None,
) -> bool:
    """Batch multi-turn KV-compatible eval cases in lockstep turns with parallel tool execution."""
    active = [
        _LiveEvalToolCase(c_idx=c_idx, case=case, running=list(case.prompt_ids), remaining=case.max_new_tokens)
        for c_idx, case in cases_with_idx
    ]
    turn_idx = 0
    while active:
        round_items: list[tuple[_LiveEvalToolCase, int]] = []
        for live in active:
            kv_budget = min(live.remaining, max_seq_len - len(live.running))
            if turn_idx >= live.case.max_turns or kv_budget <= 0:
                verify_futs[live.c_idx] = (live.case, live.total_out, pool.submit(verifier, live.case, live.last_turn))
            else:
                round_items.append((live, kv_budget))
        if not round_items:
            break

        chunks = _chunk_eval_by_capacity(round_items, max_seq_len=max_seq_len, max_batch=eval_batch_size)
        stepped: list[_LiveEvalToolCase] = []
        for chunk in chunks:
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                return True
            prompts = [live.running for live, _ in chunk]
            budgets = [bud for _, bud in chunk]
            if len(set(budgets)) == 1:
                act_batch = session.sample_actions(
                    prompts,
                    max_new_tokens=budgets[0],
                    group_size=1,
                    temperature=0.0,
                    top_k=0,
                    im_end_token_id=im_end_id,
                )
            else:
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
                live.remaining -= len(turn_ids)
                stepped.append(live)

        resp_futs = [pool.submit(tool_responder, live.case, live.last_turn, turn_idx) for live in stepped]
        next_active: list[_LiveEvalToolCase] = []
        for live, fut in zip(stepped, resp_futs, strict=True):
            host_ids, done = fut.result()
            if done or host_ids is None:
                verify_futs[live.c_idx] = (live.case, live.total_out, pool.submit(verifier, live.case, live.last_turn))
            else:
                live.running.extend(host_ids)
                next_active.append(live)
        active = next_active
        turn_idx += 1
    return False


def _evaluate_cases_in_pool(  # noqa: PLR0912, PLR0913, PLR0914
    model: AROLanguageModel,
    session: StaticInferenceSession,
    panel: EvalPanel,
    *,
    dev: torch.device,
    pool: ThreadPoolExecutor,
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[tuple[int, ...] | None, bool]] | None,
    stop_deadline_unix: float | None,
) -> tuple[dict[int, EvalCaseResult], dict[str, int], bool]:
    results_by_idx: dict[int, EvalCaseResult] = {}
    excluded_by_domain: dict[str, int] = {}
    verify_futs: dict[int, tuple[EvalCase, int, Future[VerificationVerdict]]] = {}
    eod_id = model.cfg.eod_token_id
    max_seq_len = model.cfg.max_seq_len
    kv_groups: dict[tuple[int, int], list[tuple[int, EvalCase]]] = {}
    multi_tool_groups: dict[int, list[tuple[int, EvalCase]]] = {}
    serial_cases: list[tuple[int, EvalCase]] = []

    for c_idx, case in enumerate(panel.cases):
        if not case.eligible:
            excluded_by_domain[case.domain] = excluded_by_domain.get(case.domain, 0) + 1
            continue
        is_pref = case.chosen_ids is not None and case.rejected_ids is not None
        is_multi_tool = case.domain in {"tools", "python_tool"} and tool_responder is not None and case.max_turns > 1
        if is_multi_tool:
            non_eod = [t for t in case.stop_token_ids if t != eod_id] if eod_id is not None else []
            kv_im_end = non_eod[0] if len(non_eod) == 1 else None
            if kv_im_end is not None and case.max_new_tokens > 0 and len(case.prompt_ids) < max_seq_len:
                multi_tool_groups.setdefault(kv_im_end, []).append((c_idx, case))
            else:
                serial_cases.append((c_idx, case))
            continue
        im_end_id = None if is_pref else _kv_stop_id(case, eod_id, max_seq_len)
        if im_end_id is not None:
            kv_groups.setdefault((case.max_new_tokens, im_end_id), []).append((c_idx, case))
        else:
            serial_cases.append((c_idx, case))

    eval_batch_size = 32 if dev.type == "cuda" else 8
    for (m_tok, im_end_id), grp in kv_groups.items():
        for off in range(0, len(grp), eval_batch_size):
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                return results_by_idx, excluded_by_domain, True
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
                return results_by_idx, excluded_by_domain, True

    for c_idx, case in serial_cases:
        if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
            return results_by_idx, excluded_by_domain, True
        results_by_idx[c_idx] = _eval_one_case(model, session, case, verifier, dev, tool_responder)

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
    return results_by_idx, excluded_by_domain, False


def evaluate_stage(  # noqa: PLR0913, PLR0914
    model: AROLanguageModel,
    panel: EvalPanel,
    verifier: Callable[[EvalCase, tuple[int, ...]], VerificationVerdict],
    *,
    stage: str,
    checkpoint_sha256: str,
    public_macro: float | None = None,
    tool_responder: Callable[[EvalCase, tuple[int, ...], int], tuple[tuple[int, ...] | None, bool]]
    | None = None,
    stop_deadline_unix: float | None = None,
    panel_sha256: str | None = None,
    use_compile: bool = False,
) -> StageEvalReport:
    """Evaluate `model` on `panel` using strict FP32: generative, preference-likelihood, and multi-turn tools."""
    was_training = model.training
    dev = module_device(model)
    results_by_idx: dict[int, EvalCaseResult] = {}
    excluded_by_domain: dict[str, int] = {}
    truncated = False
    raw_nll_sum = 0.0
    raw_targets = 0
    raw_bytes = 0
    raw_bpb = 0.0
    long_intact: dict[int, float] | None = None
    long_corrupt: dict[int, float] | None = None

    with highest_precision_scope(enabled=True), torch.no_grad():
        _ = model.eval()
        pool = ThreadPoolExecutor(max_workers=_EVAL_POOL_WORKERS)
        try:
            compiled_decode = compile_decode_layers(model) if use_compile else None
            session = StaticInferenceSession(model, compiled_decode_layers=compiled_decode)
            results_by_idx, excluded_by_domain, truncated = _evaluate_cases_in_pool(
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
                raw_nll_sum, raw_targets, raw_bytes, raw_bpb = _score_raw_windows_fp64(
                    model, panel.raw_windows, panel.raw_window_utf8_bytes
                )
            if not truncated and panel.long_docs and panel.long_context_lens:
                if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                    truncated = True
                else:
                    lc_trunc: list[bool] = []
                    lc_scores = score_long_context(
                        model,
                        panel.long_docs,
                        panel.long_context_lens,
                        panel.long_target_window,
                        session=session,
                        corrupt=len(panel.long_docs) >= 2,
                        require_fp32=True,
                        stop_deadline_unix=stop_deadline_unix,
                        truncated_out=lc_trunc,
                    )
                    if lc_trunc:
                        truncated = True
                    else:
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

    by_domain: dict[str, list[EvalCaseResult]] = {}
    for res in results:
        by_domain.setdefault(res.domain, []).append(res)
    all_domains = sorted(set(by_domain) | set(excluded_by_domain))
    domain_metrics = {
        dom: summarize_domain(dom, by_domain.get(dom, ()), excluded_by_domain.get(dom, 0))
        for dom in all_domains
    }
    return StageEvalReport(
        stage=stage,
        checkpoint_sha256=checkpoint_sha256,
        panel_id=panel.panel_id,
        panel_sha256=panel.sha256() if panel_sha256 is None else panel_sha256,
        panel_kind=panel.panel_kind,
        domains=domain_metrics,
        cases=tuple(results),
        public_macro=public_macro,
        raw_bpb=raw_bpb if raw_targets > 0 else None,
        raw_nll_sum=raw_nll_sum,
        raw_scored_targets=raw_targets,
        raw_scored_utf8_bytes=raw_bytes,
        long_context_intact_nll=long_intact,
        long_context_corrupted_nll=long_corrupt,
        long_context_doc_count=len(panel.long_docs) if long_intact is not None else 0,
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


def _index_cases_strict(cases: Sequence[EvalCaseResult]) -> dict[str, EvalCaseResult]:
    out: dict[str, EvalCaseResult] = {}
    for c in cases:
        if c.case_id in out:
            raise ValueError(f"Duplicate case_id {c.case_id!r} in evaluation report")
        out[c.case_id] = c
    return out


def _pair_cases_by_cell(
    parent: StageEvalReport,
    child: StageEvalReport,
) -> dict[str, _GroupArrays]:
    p_map = _index_cases_strict(parent.cases)
    c_map = _index_cases_strict(child.cases)
    if p_map.keys() != c_map.keys():
        raise ValueError("Parent and child scored different eligible subsets")
    shared_ids = sorted(p_map)
    if not shared_ids:
        return {}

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
        if pc.domain == "grounding" and pc.context_budget > 0:
            sub_cell = "grounding_short" if pc.context_budget < 4096 else "grounding_long"
            p_by_cell.setdefault(sub_cell, {}).setdefault(pc.group_id, []).append(p_val)
            c_by_cell.setdefault(sub_cell, {}).setdefault(cc.group_id, []).append(c_val)

    return {cell: _to_group_arrays(p_by_cell[cell], c_by_cell[cell]) for cell in sorted(p_by_cell)}


def _macro_verified_delta_from_arrays(
    arrays_by_cell: Mapping[str, _GroupArrays],
    *,
    n_resamples: int,
    seed: int,
    domains: Sequence[EvalDomain] = VERIFIED_RL_DOMAINS,
    metric_name: str = "macro_verified",
) -> PairedDelta:
    doms = sorted(d for d in domains if d in arrays_by_cell)
    if not doms:
        raise ValueError(f"No matched verified RL cases for {metric_name}")
    rng = np.random.default_rng(seed)
    boot_total = np.zeros(n_resamples, dtype=np.float64)
    p_macro = 0.0
    c_macro = 0.0
    total_cases = 0
    total_groups = 0
    for dom in doms:
        p_sums, c_sums, counts, n_cases = arrays_by_cell[dom]
        n_g = len(p_sums)
        total_cases += n_cases
        total_groups += n_g
        p_macro += float(p_sums.sum() / n_cases)
        c_macro += float(c_sums.sum() / n_cases)
        idx = rng.integers(0, n_g, size=(n_resamples, n_g))
        boot_total += (c_sums - p_sums)[idx].sum(axis=1) / counts[idx].sum(axis=1)
    p_macro /= float(len(doms))
    c_macro /= float(len(doms))
    boot_macro = boot_total / float(len(doms))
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


def promotion_report(  # noqa: PLR0912, PLR0913, PLR0915
    stage: StageName,
    parent: StageEvalReport,
    child: StageEvalReport,
    *,
    base: StageEvalReport | None = None,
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

    if primary_metric == "macro_verified":
        primary_delta = _macro_verified_delta_from_arrays(
            arrays_by_cell, n_resamples=n_resamples, seed=seed
        )
    else:
        if primary_metric not in domain_deltas:
            raise ValueError(
                f"Primary metric {primary_metric!r} for stage {stage!r} missing from evaluated domains"
            )
        primary_delta = domain_deltas[primary_metric]

    reasons: list[str] = []
    if parent.truncated_by_deadline or child.truncated_by_deadline:
        reasons.append("evaluation truncated by wall-clock deadline")
    if child.panel_kind == "locked":
        if set(parent.domains.keys()) != set(child.domains.keys()):
            reasons.append("locked promotion has mismatched evaluated domains between parent and child")
        if parent.raw_scored_targets < 131_072:
            reasons.append(f"locked parent raw_scored_targets {parent.raw_scored_targets} < required 131072")
        if child.raw_scored_targets < 131_072:
            reasons.append(f"locked child raw_scored_targets {child.raw_scored_targets} < required 131072")
        if primary_metric == "macro_verified":
            missing_rl = [d for d in VERIFIED_RL_DOMAINS_V1 if d not in domain_deltas]
            if missing_rl:
                reasons.append(f"locked RL promotion missing verified domains: {missing_rl}")
            for d_name in VERIFIED_RL_DOMAINS:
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

    public_delta: float | None = None
    if parent.public_macro is not None and child.public_macro is not None:
        public_delta = child.public_macro - parent.public_macro
        if public_delta < -MAX_PUBLIC_MACRO_REGRESSION - 1e-12:
            reasons.append(
                f"public macro regression {public_delta:+.4f} exceeds -{MAX_PUBLIC_MACRO_REGRESSION:.2f}"
            )
    elif child.panel_kind == "locked":
        reasons.append("locked promotion requires public_macro on both parent and child")

    raw_bpb_rel: float | None = None
    if parent.raw_bpb is not None and child.raw_bpb is not None and parent.raw_bpb > 0.0:
        raw_bpb_rel = (child.raw_bpb - parent.raw_bpb) / parent.raw_bpb
        if raw_bpb_rel > MAX_RAW_BPB_REL_RISE + 1e-12:
            reasons.append(
                f"raw BPB rose by {raw_bpb_rel * 100.0:.2f}% (> {MAX_RAW_BPB_REL_RISE * 100.0:.1f}%)"
            )
    elif child.panel_kind == "locked":
        reasons.append("locked promotion requires raw_bpb on both parent and child")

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
        for dom_name, min_pass in SFT_MIN_PASS_RATE_BY_DOMAIN.items():
            dm = child.domains.get(dom_name)
            if dm is None or dm.eligible <= 0:
                continue
            if dm.pass_rate + 1e-12 < min_pass:
                reasons.append(
                    f"sft {dom_name!r} pass_rate {dm.pass_rate:.4f} < required {min_pass:.2f}"
                )
        for dom_name, dm in sorted(child.domains.items()):
            if dom_name == "preference" or dm.eligible <= 0:
                continue
            if dm.valid_stop_rate + 1e-12 < SFT_MIN_VALID_STOP_RATE:
                reasons.append(
                    f"sft {dom_name!r} valid_stop_rate {dm.valid_stop_rate:.4f} < required {SFT_MIN_VALID_STOP_RATE:.2f}"
                )

    if primary_delta.delta <= 0.0:
        reasons.append(f"primary metric {primary_metric!r} did not improve ({primary_delta.delta:+.4f})")

    positive_ci = primary_delta.ci95_low > 0.0
    if child.panel_kind == "locked" and not positive_ci:
        reasons.append(
            f"locked primary 95% CI lower bound {primary_delta.ci95_low:+.4f} is not positive"
        )

    promote = len(reasons) == 0
    confirmed_claim = promote and positive_ci and not child.exploratory

    cum_vs_base: dict[str, float] = {}
    if base is not None:
        shared_domains = sorted(set(parent.domains) & set(child.domains))
        for dom in shared_domains:
            if dom in base.domains and base.domains[dom].eligible > 0 and child.domains[dom].eligible > 0:
                cum_vs_base[dom] = child.domains[dom].mean_score - base.domains[dom].mean_score
        if base.public_macro is not None and child.public_macro is not None:
            cum_vs_base["public_macro"] = child.public_macro - base.public_macro
        if (
            base.raw_bpb is not None
            and child.raw_bpb is not None
            and math.isfinite(base.raw_bpb)
            and base.raw_bpb > 0.0
        ):
            cum_vs_base["raw_bpb_rel"] = (child.raw_bpb - base.raw_bpb) / base.raw_bpb

    return PromotionReport(
        stage=stage,
        primary_metric=primary_metric,
        primary_delta=primary_delta,
        domain_deltas=domain_deltas,
        public_macro_delta=public_delta,
        raw_bpb_rel_change=raw_bpb_rel,
        cumulative_vs_base=cum_vs_base,
        promote=promote,
        confirmed_claim=confirmed_claim,
        reasons=tuple(reasons),
    )


def summarize_posttrain_diagnostics(report: StageEvalReport) -> dict[str, object]:
    """Break down grounding (answerable vs missing), tool protocol vs final-answer, and math by level."""
    g_missing = [c for c in report.cases if c.domain == "grounding" and "_missing" in c.case_id]
    g_answerable = [c for c in report.cases if c.domain == "grounding" and "_missing" not in c.case_id]

    def _slice_stats(items: Sequence[EvalCaseResult]) -> dict[str, object]:
        n = len(items)
        passed = sum(1 for c in items if c.passed)
        fails: dict[str, int] = {}
        for c in items:
            if not c.passed:
                reason = c.failure_reason or "unknown"
                fails[reason] = fails.get(reason, 0) + 1
        return {
            "eligible": n,
            "passed": passed,
            "pass_rate": (passed / float(n)) if n > 0 else 0.0,
            "valid_stop_rate": (sum(1 for c in items if c.valid_stop) / float(n)) if n > 0 else 0.0,
            "failure_reasons": fails,
        }

    tool_cases = [c for c in report.cases if c.domain == "tools"]
    tool_protocol_ok = sum(
        1 for c in tool_cases if c.passed or c.failure_reason == "final_json_mismatch"
    )
    tool_stats = _slice_stats(tool_cases)
    tool_stats["protocol_valid"] = tool_protocol_ok
    tool_stats["protocol_valid_rate"] = (
        (tool_protocol_ok / float(len(tool_cases))) if tool_cases else 0.0
    )

    math_by_level: dict[str, dict[str, object]] = {}
    for lvl in ("l1", "l2", "l3"):
        lvl_cases = [c for c in report.cases if c.domain == "math" and f"math_{lvl}_" in c.case_id]
        if lvl_cases:
            math_by_level[lvl] = _slice_stats(lvl_cases)

    return {
        "grounding_missing": _slice_stats(g_missing),
        "grounding_answerable": _slice_stats(g_answerable),
        "tools_warehouse": tool_stats,
        "math_by_level": math_by_level,
    }
