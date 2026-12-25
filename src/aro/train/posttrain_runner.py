"""Post-training optimizer groups, reference pair cache, global-denominator updates, and SFT/Pref/RL runners.

Implements exact global masked-denominator gradient reduction via `CoalescedGradAllReducer.allreduce_sum_`,
collective zero-signal skip, WSD schedule (3% warmup, 10% cooldown), optional slower LR on tied
embeddings and radial-metric parameters, cached DPO reference scalars with strict invalidation,
and RL divergence guards (`POST_TRAINING.md` §2.6, §3, §4, §7).
"""

from __future__ import annotations

import faulthandler
import hashlib
import json
import math
import operator
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.distributed as dist

from aro.data.scaling_corpus import sha256_file
from aro.nn_utils import (
    backward_loss,
    build_adamw_groups,
    module_device,
)
from aro.train.distributed import (
    CoalescedGradAllReducer,
    allreduce_any_bool_,
    allreduce_sum_tensor_,
    barrier,
)
from aro.train.posttrain_losses import (
    PairLossConfig,
    PairScores,
    PolicyLossConfig,
    ReferencePairScores,
    advantages,
    masked_nll,
    pair_loss,
    selected_policy_loss,
)
from aro.train.posttrain_state import (
    BoundarySnapshot,
    capture_local_rng_state,
    record_interval,
    resume_boundary,
    save_boundary,
    save_recovery_fork_record,
)
from aro.train.train_lm import WsdSchedule, wsd_lr

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.distributed import DistributedContext
    from aro.train.posttrain_losses import LossTerms

_RADIAL_PARAM_SUFFIXES: tuple[str, ...] = (".beta_raw", ".log_gamma_time", ".time_ruler_tau_raw")
_EMBEDDING_PARAM_NAMES: frozenset[str] = frozenset({"token_emb"})
_RES_ALPHA_SUFFIX = ".res_alpha_s"
_ROLE_PAIRS_SUFFIX = ".w_role_pairs"


@dataclass(frozen=True, slots=True)
class StepResult:
    """Per-step outcome returned by `step_update`."""

    stepped: bool
    skipped_reason: str | None
    loss: float
    global_count: float
    grad_norm: float
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class ReferenceCacheHeader:
    """Strict identity key preventing stale DPO reference score reuse."""

    sft_sha256: str
    tokenizer_sha256: str
    pairs_sha256: str
    reduction: Literal["sum_and_count"] = "sum_and_count"

    def digest(self) -> str:
        """Return canonical SHA-256 of the cache key."""
        blob = json.dumps(
            {
                "sft_sha256": self.sft_sha256,
                "tokenizer_sha256": self.tokenizer_sha256,
                "pairs_sha256": self.pairs_sha256,
                "reduction": self.reduction,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class ReferenceScoreCache:
    """Cached frozen reference scalars `(chosen_sum, chosen_count, rejected_sum, rejected_count)`."""

    header: ReferenceCacheHeader
    chosen_sums: tuple[float, ...]
    chosen_counts: tuple[int, ...]
    rejected_sums: tuple[float, ...]
    rejected_counts: tuple[int, ...]

    def digest(self) -> str:
        """Bind the ordered branch scores to their frozen header for disk and resume checks."""
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def slice_batch(self, indices: Sequence[int], device: torch.device, dtype: torch.dtype) -> ReferencePairScores:
        """Materialize a `ReferencePairScores` tensor batch for `indices`."""
        return ReferencePairScores(
            chosen_sum=torch.tensor([self.chosen_sums[i] for i in indices], device=device, dtype=dtype),
            chosen_count=torch.tensor([float(self.chosen_counts[i]) for i in indices], device=device, dtype=dtype),
            rejected_sum=torch.tensor([self.rejected_sums[i] for i in indices], device=device, dtype=dtype),
            rejected_count=torch.tensor([float(self.rejected_counts[i]) for i in indices], device=device, dtype=dtype),
        )


def build_posttrain_optimizer(  # noqa: PLR0913
    model: AROLanguageModel,
    *,
    lr: float,
    weight_decay: float = 0.01,
    emb_lr_scale: float = 1.0,
    radial_lr_scale: float = 1.0,
    res_alpha_lr_scale: float = 1.0,
    role_pairs_lr_scale: float = 1.0,
    betas: tuple[float, float] = (0.9, 0.95),
    use_fused: bool = False,
) -> torch.optim.AdamW:
    """Build fresh AdamW with separate decay, embedding, res_alpha, role_pairs, radial-metric, and no-decay groups."""
    decay_params: list[torch.nn.Parameter] = []
    emb_params: list[torch.nn.Parameter] = []
    res_alpha_params: list[torch.nn.Parameter] = []
    role_pairs_params: list[torch.nn.Parameter] = []
    radial_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name in _EMBEDDING_PARAM_NAMES:
            emb_params.append(param)
        elif name.endswith(_RES_ALPHA_SUFFIX):
            res_alpha_params.append(param)
        elif name.endswith(_ROLE_PAIRS_SUFFIX):
            role_pairs_params.append(param)
        elif name.endswith(_RADIAL_PARAM_SUFFIXES):
            radial_params.append(param)
        elif param.ndim == 2 and (".scalar_branch." in name or name.startswith("readout.scalar_branch.") or name == "init_s.weight"):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    candidates: tuple[tuple[str, list[torch.nn.Parameter], float, float], ...] = (
        ("decay", decay_params, weight_decay, 1.0),
        ("embedding", emb_params, 0.0, emb_lr_scale),
        ("res_alpha", res_alpha_params, 0.0, res_alpha_lr_scale),
        ("role_pairs", role_pairs_params, 0.0, role_pairs_lr_scale),
        ("radial_metric", radial_params, 0.0, radial_lr_scale),
        ("no_decay", no_decay_params, 0.0, 1.0),
    )
    groups: list[dict[str, object]] = [
        {"name": g_name, "params": g_params, "lr": lr * scale, "weight_decay": wd, "lr_scale": scale}
        for g_name, g_params, wd, scale in candidates
        if g_params
    ]
    return build_adamw_groups(groups, betas=betas, weight_decay=0.0, use_fused=use_fused)


def set_optimizer_lr(opt: torch.optim.Optimizer, base_lr: float) -> None:
    """Update every parameter group's learning rate preserving its `lr_scale` multiplier."""
    for grp in opt.param_groups:
        scale = float(cast("float", grp.get("lr_scale", 1.0)))
        grp["lr"] = base_lr * scale


def make_posttrain_wsd(peak_lr: float, total_steps: int) -> WsdSchedule:
    """Build 3% warmup + 10% cooldown WSD schedule to `0.1 * peak_lr` (`POST_TRAINING.md` §3)."""
    warmup = max(1, round(0.03 * total_steps)) if total_steps >= 2 else 1
    cooldown = max(1, round(0.10 * total_steps)) if total_steps >= 4 else 0
    cd_start = total_steps - cooldown if cooldown > 0 else None
    return WsdSchedule(
        peak_lr=peak_lr,
        min_lr=0.1 * peak_lr,
        warmup_steps=warmup,
        cooldown_start_step=cd_start,
        cooldown_steps=cooldown,
    )


def preference_log_probs(  # noqa: PLR0913
    model: AROLanguageModel,
    x: Tensor,
    y: Tensor,
    chosen: Tensor,
    rejected: Tensor,
    *,
    mode: str,
    chunk_size: int,
) -> Tensor:
    """Score both responses with full context and full-vocabulary normalization.

    SimPO needs the readout only at scored positions. Scatter back into the
    packed layout to preserve the per-row reductions. DPO keeps the same dense
    readout shape and chunk boundaries as the frozen reference cache.
    """
    if mode != "simpo":
        return model.forward_action_log_probs(x, y, None, chunk_size=chunk_size)
    mask = chosen | rejected
    selected = model.forward_action_log_probs(x, y, mask, chunk_size=chunk_size)
    return selected.new_zeros(x.shape).masked_scatter(mask, selected)


def _pair_scores(lp: Tensor, chosen: Tensor, rejected: Tensor) -> PairScores:
    # Use the same accumulator and reduction order for cached and live DPO scores.
    return PairScores(
        chosen_sum=(lp * chosen).sum(dim=-1),
        chosen_count=chosen.sum(dim=-1),
        rejected_sum=(lp * rejected).sum(dim=-1),
        rejected_count=rejected.sum(dim=-1),
    )


@torch.no_grad()
def build_reference_score_cache(
    ref_model: AROLanguageModel,
    batches: Sequence[tuple[Tensor, Tensor, Tensor, Tensor]],
    header: ReferenceCacheHeader,
    *,
    chunk_size: int = 256,
) -> ReferenceScoreCache:
    """Precompute two frozen reference log-prob scalars per pair so DPO needs no resident ref model."""
    was_training = ref_model.training
    # ARO has no dropout. Its compiled training regions and grad-enabled kernels
    # must match the policy forward even when the reference weights are identical.
    _ = ref_model.train()
    c_sums: list[float] = []
    c_cnts: list[int] = []
    r_sums: list[float] = []
    r_cnts: list[int] = []
    try:
        for x, y, c_mask, r_mask in batches:
            with torch.enable_grad():
                lp = ref_model.forward_action_log_probs(x, y, None, chunk_size=chunk_size).detach().to(torch.float64)
            scores = _pair_scores(lp, c_mask, r_mask)
            cs, cc = scores.chosen_sum, scores.chosen_count
            rs, rc = scores.rejected_sum, scores.rejected_count
            for i in range(int(x.shape[0])):
                c_sums.append(float(cs[i].item()))
                c_cnts.append(int(cc[i].item()))
                r_sums.append(float(rs[i].item()))
                r_cnts.append(int(rc[i].item()))
    finally:
        _ = ref_model.train(was_training)
    return ReferenceScoreCache(
        header=header,
        chosen_sums=tuple(c_sums),
        chosen_counts=tuple(c_cnts),
        rejected_sums=tuple(r_sums),
        rejected_counts=tuple(r_cnts),
    )


def verify_reference_cache(cache: ReferenceScoreCache, expected: ReferenceCacheHeader) -> None:
    """Reject a reference pair cache on any SFT SHA, tokenizer SHA, or pair digest mismatch."""
    n = len(cache.chosen_sums)
    if not n or not n == len(cache.rejected_sums) == len(cache.chosen_counts) == len(cache.rejected_counts):
        raise ValueError("Invalid DPO cache cardinality")
    if any(not math.isfinite(x) for x in (*cache.chosen_sums, *cache.rejected_sums)):
        raise ValueError("Nonfinite DPO reference scores")
    if any(x <= 0 for x in (*cache.chosen_counts, *cache.rejected_counts)):
        raise ValueError("Invalid DPO response counts")
    if cache.header != expected:
        raise ValueError(
            f"Stale reference score cache: got {cache.header.digest()[:12]}, expected {expected.digest()[:12]}"
        )


def _gather_per_rank_rng(ctx: DistributedContext, dev: torch.device) -> dict[str, dict[str, object]]:
    local_rng = capture_local_rng_state(dev)
    if ctx.world_size <= 1 or not dist.is_initialized():
        return {str(ctx.rank): local_rng}
    gathered: list[dict[str, object] | None] = [None] * ctx.world_size
    dist.all_gather_object(gathered, local_rng)
    return {
        str(r): item
        for r, item in enumerate(gathered)
        if item is not None
    }


def _overflow_safe_grad_norm(grads: Sequence[Tensor]) -> tuple[float, bool]:
    """Compute overflow-safe aggregate L2 norm in FP64; reject nonfinite or FP32-overflowing norms."""
    if not grads:
        return 0.0, True
    max_abs = 0.0
    for g in grads:
        if not bool(torch.isfinite(g).all().item()):
            return float("inf"), False
        max_abs = max(max_abs, float(g.detach().abs().max().item()))
    if max_abs <= 0.0:
        return 0.0, True
    inv_scale = 1.0 / max_abs
    sum_sq = sum(
        float(((g.detach().to(torch.float64) * inv_scale) ** 2).sum().item())
        for g in grads
    )
    norm = max_abs * math.sqrt(sum_sq)
    if norm > float(torch.finfo(torch.float32).max):
        return float("inf"), False
    return norm, True


def step_update(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
    model: AROLanguageModel,
    opt: torch.optim.Optimizer,
    reducer: CoalescedGradAllReducer,
    ctx: DistributedContext,
    microbatches: Sequence[object],
    compute_terms: Callable[[object], LossTerms],
    *,
    grad_clip: float = 1.0,
    params: Sequence[torch.nn.Parameter] | None = None,
) -> StepResult:
    """Accumulate local numerators, all-reduce sums globally, divide by global denominator, clip, step.

    Empty ranks participate cleanly in all-reduce with zero gradients; all-zero unregularized
    batches or non-finite values skip the optimizer step collectively across all ranks.
    """
    dev = module_device(model)
    active_params = [p for p in model.parameters() if p.requires_grad] if params is None else params
    opt.zero_grad(set_to_none=True)

    local_num = 0.0
    local_cnt = 0.0
    local_clipped = 0.0
    local_kl_sum = 0.0
    local_actions = 0.0
    local_nll_sum = 0.0
    local_scored_toks = 0.0
    local_c_nll_sum = 0.0
    local_r_nll_sum = 0.0
    local_margin_sum = 0.0
    local_win_sum = 0.0
    local_len_bias_sum = 0.0
    local_pair_cnt = 0.0
    local_consumed_toks = 0.0
    local_has_signal = False
    local_nonfinite = False

    for mb in microbatches:
        terms = compute_terms(mb)
        num_val = float(terms.numerator.detach().item())
        cnt_val = float(terms.count.detach().item())
        if not math.isfinite(num_val) or not math.isfinite(cnt_val):
            local_nonfinite = True
            continue
        # Always include finite positive denominators (including constant-reward RL groups!).
        if cnt_val > 0.0:
            local_cnt += cnt_val
        local_clipped += terms.metrics.get("clipped_actions", 0.0)
        local_kl_sum += terms.metrics.get("kl_sum", 0.0)
        local_actions += terms.metrics.get("action_tokens", 0.0)
        local_nll_sum += terms.metrics.get("nll_sum", 0.0)
        local_scored_toks += terms.metrics.get("scored_tokens", 0.0)
        local_c_nll_sum += terms.metrics.get("chosen_nll_sum", 0.0)
        local_r_nll_sum += terms.metrics.get("rejected_nll_sum", 0.0)
        local_margin_sum += terms.metrics.get("margin_sum", 0.0)
        local_win_sum += terms.metrics.get("win_sum", 0.0)
        local_len_bias_sum += terms.metrics.get("length_bias_sum", 0.0)
        local_pair_cnt += terms.metrics.get("pair_count", 0.0)
        local_consumed_toks += terms.metrics.get("consumed_tokens", 0.0)
        if terms.has_signal and cnt_val > 0.0:
            backward_loss(terms.numerator)
            local_num += num_val
            local_has_signal = True

    stats = torch.tensor(
        [
            local_num,
            local_cnt,
            local_clipped,
            local_kl_sum,
            local_actions,
            local_nll_sum,
            local_scored_toks,
            local_c_nll_sum,
            local_r_nll_sum,
            local_margin_sum,
            local_win_sum,
            local_len_bias_sum,
            local_pair_cnt,
            local_consumed_toks,
            1.0 if local_nonfinite else 0.0,
            1.0 if local_has_signal else 0.0,
        ],
        device=dev,
        dtype=torch.float64,
    )
    _ = allreduce_sum_tensor_(stats, ctx)
    (
        global_num,
        global_cnt,
        global_clipped,
        global_kl_sum,
        global_actions,
        global_nll_sum,
        global_scored_toks,
        global_c_nll_sum,
        global_r_nll_sum,
        global_margin_sum,
        global_win_sum,
        global_len_bias_sum,
        global_pair_cnt,
        global_consumed_toks,
        global_nonfinite,
        global_has_signal_cnt,
    ) = cast("list[float]", stats.tolist())  # pyright: ignore[reportUnknownMemberType]

    if global_nonfinite > 0.0:
        opt.zero_grad(set_to_none=True)
        return StepResult(
            stepped=False, skipped_reason="nonfinite", loss=0.0, global_count=global_cnt, grad_norm=0.0, metrics={}
        )

    global_metrics: dict[str, float] = {}
    if global_actions > 0.0:
        global_metrics["clip_frac"] = global_clipped / global_actions
        global_metrics["sampled_kl"] = global_kl_sum / global_actions
        global_metrics["action_tokens"] = global_actions
    if global_scored_toks > 0.0:
        if global_pair_cnt <= 0.0:
            global_metrics["masked_nll"] = global_nll_sum / global_scored_toks
        global_metrics["scored_tokens"] = global_scored_toks
    if global_pair_cnt > 0.0:
        global_metrics["chosen_nll"] = global_c_nll_sum / global_pair_cnt
        global_metrics["rejected_nll"] = global_r_nll_sum / global_pair_cnt
        global_metrics["margin"] = global_margin_sum / global_pair_cnt
        global_metrics["win_rate"] = global_win_sum / global_pair_cnt
        global_metrics["length_bias"] = global_len_bias_sum / global_pair_cnt
        global_metrics["pair_count"] = global_pair_cnt
    if global_consumed_toks > 0.0:
        global_metrics["consumed_tokens"] = global_consumed_toks

    if global_has_signal_cnt <= 0.0 or global_cnt <= 0.0:
        opt.zero_grad(set_to_none=True)
        return StepResult(
            stepped=False,
            skipped_reason="no_signal",
            loss=0.0,
            global_count=global_cnt,
            grad_norm=0.0,
            metrics=global_metrics,
        )

    reducer.allreduce_sum_(active_params, ctx)
    grads = [p.grad for p in active_params if p.grad is not None]
    if grads:
        with torch.no_grad():
            _ = torch._foreach_div_(grads, global_cnt)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
        grad_norm, norm_finite = _overflow_safe_grad_norm(grads)
        if not norm_finite:
            local_nonfinite = True
    else:
        grad_norm = 0.0

    nf_t = allreduce_any_bool_(torch.tensor(local_nonfinite, device=dev, dtype=torch.bool), ctx)
    if bool(nf_t.item()):
        opt.zero_grad(set_to_none=True)
        return StepResult(
            stepped=False, skipped_reason="nonfinite", loss=0.0, global_count=global_cnt, grad_norm=0.0, metrics={}
        )

    # Clip cleanly using overflow-safe FP64 factor BEFORE calling opt.step()!
    if grads and grad_clip > 0.0 and grad_norm > grad_clip:
        clip_coef = grad_clip / (grad_norm + 1e-12)
        with torch.no_grad():
            _ = torch._foreach_mul_(grads, clip_coef)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]

    _ = opt.step()
    return StepResult(
        stepped=True,
        skipped_reason=None,
        loss=global_num / global_cnt,
        global_count=global_cnt,
        grad_norm=grad_norm,
        metrics=global_metrics,
    )


@dataclass(frozen=True, slots=True)
class StageRunConfig:
    """Configuration for executing an SFT or Preference training stage."""

    stage: Literal["sft", "pref"]
    total_steps: int
    peak_lr: float
    segment_end_step: int | None = None
    grad_clip: float = 1.0
    weight_decay: float = 0.01
    emb_lr_scale: float = 1.0
    radial_lr_scale: float = 1.0
    res_alpha_lr_scale: float = 1.0
    role_pairs_lr_scale: float = 1.0
    save_every: int = 0
    chunk_size: int = 256
    parent_sha256: str = ""
    input_sha256: str = ""
    lineage_sha256: str = ""
    tokenizer_sha256: str = ""
    corpus_sha256: str = ""
    pair_cfg: PairLossConfig | None = None
    stop_deadline_unix: float | None = None
    checkpoint_interval_s: float = 600.0
    hourly_usd_rate: float = 0.0


@dataclass(frozen=True, slots=True)
class StageRunResult:
    """Structured telemetry returned after `run_stage` or `train_online`."""

    stage: str
    steps_completed: int
    skipped_steps: int
    final_loss: float
    losses: tuple[float, ...]
    consumed_tokens: int = 0
    scored_tokens: int = 0
    sampled_tokens: int = 0
    stopped_early_reason: str | None = None
    last_boundary_path: str | None = None
    final_infer_checkpoint_path: str | None = None
    final_infer_sha256: str = ""
    recommended_lr_scale: float = 1.0


def run_stage(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    cfg: StageRunConfig,
    ctx: DistributedContext,
    batch_fn: Callable[[int, int], Sequence[object]],
    *,
    attempt_dir: Path,
    resume_from: Path | None = None,
    ref_cache: ReferenceScoreCache | None = None,
    expected_ref_header: ReferenceCacheHeader | None = None,
    runs_root: Path | None = None,
) -> StageRunResult:
    """Run resumable SFT or Preference stage with WSD LR, global-denominator steps, and boundary saves."""
    if ref_cache is not None and expected_ref_header is not None:
        verify_reference_cache(ref_cache, expected_ref_header)
    dev = module_device(model)
    params = [p for p in model.parameters() if p.requires_grad]
    reducer = CoalescedGradAllReducer(params, dev)
    opt = build_posttrain_optimizer(
        model,
        lr=cfg.peak_lr,
        weight_decay=cfg.weight_decay,
        emb_lr_scale=cfg.emb_lr_scale,
        radial_lr_scale=cfg.radial_lr_scale,
        res_alpha_lr_scale=cfg.res_alpha_lr_scale,
        role_pairs_lr_scale=cfg.role_pairs_lr_scale,
    )
    sched = make_posttrain_wsd(cfg.peak_lr, cfg.total_steps)
    start_step = 0
    consumed = 0
    scored = 0
    if resume_from is not None:
        snap = resume_boundary(
            resume_from,
            model,
            opt,
            dev=dev,
            expected_stage=cfg.stage,
            expected_lineage_sha256=cfg.lineage_sha256 or None,
            expected_parent_sha256=cfg.parent_sha256 or None,
            expected_input_sha256=cfg.input_sha256 or None,
            expected_reference_sha256=(
                ref_cache.digest() if ref_cache is not None else None
            ),
            rank=ctx.rank,
        )
        start_step = snap.step
        consumed = snap.consumed_tokens
        scored = snap.scored_tokens
        prior_spend = snap.spend_usd
    else:
        prior_spend = 0.0

    def _compute(mb: object) -> LossTerms:
        if cfg.stage == "sft":
            x, y, mask = cast("tuple[Tensor, Tensor, Tensor]", mb)
            lp = model.forward_action_log_probs(x.to(dev), y.to(dev), mask.to(dev), chunk_size=cfg.chunk_size)
            terms = masked_nll(lp)
            terms.metrics["consumed_tokens"] = float(x.numel())
            return terms
        x, y, c_mask, r_mask, pair_idxs = cast(
            "tuple[Tensor, Tensor, Tensor, Tensor, Sequence[int]]", mb
        )
        pair_cfg = cfg.pair_cfg or PairLossConfig()
        cm, rm = c_mask.to(dev), r_mask.to(dev)
        lp = preference_log_probs(
            model, x.to(dev), y.to(dev), cm, rm, mode=pair_cfg.mode, chunk_size=cfg.chunk_size
        )
        if ref_cache is not None:
            lp = lp.to(torch.float64)
        scores = _pair_scores(lp, cm, rm)
        ref_scores = None if ref_cache is None else ref_cache.slice_batch(pair_idxs, dev, lp.dtype)
        terms = pair_loss(scores, ref_scores, pair_cfg)
        terms.metrics["consumed_tokens"] = float(x.numel())
        return terms

    losses: list[float] = []
    skipped = 0
    stopped_reason: str | None = None
    last_boundary: Path | None = resume_from
    last_infer: Path | None = (
        resume_from.parent / f"checkpoint_step_{start_step:06d}.pt"
        if resume_from is not None and (resume_from.parent / f"checkpoint_step_{start_step:06d}.pt").is_file()
        else None
    )
    last_infer_sha = ""
    log_path = attempt_dir / "telemetry.jsonl"
    ref_sha = ref_cache.digest() if ref_cache is not None else ""
    _ = model.train()

    end_step = cfg.total_steps if cfg.segment_end_step is None else min(cfg.total_steps, cfg.segment_end_step)
    committed_step = start_step
    t_start = time.monotonic()
    last_save_t = t_start
    for step in range(start_step, end_step):
        p0_pre_dl = ctx.is_primary and cfg.stop_deadline_unix is not None and time.time() >= cfg.stop_deadline_unix
        if bool(allreduce_any_bool_(torch.tensor(p0_pre_dl, device=dev, dtype=torch.bool), ctx).item()):
            stopped_reason = "wall_clock_deadline_reached"
            break
        lr_now = wsd_lr(step, sched)
        set_optimizer_lr(opt, lr_now)
        mbs = batch_fn(step, ctx.rank)
        res = step_update(model, opt, reducer, ctx, mbs, _compute, grad_clip=cfg.grad_clip, params=params)
        if res.skipped_reason == "nonfinite":
            stopped_reason = "nonfinite_update_detected"
            if ctx.is_primary:
                record_interval(
                    log_path,
                    {
                        "stage": cfg.stage,
                        "step": step + 1,
                        "lr": lr_now,
                        "loss": 0.0,
                        "grad_norm": 0.0,
                        "stepped": False,
                        "skipped_reason": "nonfinite",
                        "global_count": res.global_count,
                        "consumed_tokens": consumed,
                        "scored_tokens": scored,
                        "metrics": {},
                    },
                )
            last_infer = None
            last_infer_sha = ""
            break
        committed_step = step + 1
        if res.stepped:
            losses.append(res.loss)
            consumed += int(res.metrics.get("consumed_tokens", 0.0))
            scored += int(res.metrics.get("scored_tokens", 0.0))
        else:
            skipped += 1
        if ctx.is_primary:
            record_interval(
                log_path,
                {
                    "stage": cfg.stage,
                    "step": step + 1,
                    "lr": lr_now,
                    "loss": res.loss,
                    "grad_norm": res.grad_norm,
                    "stepped": res.stepped,
                    "skipped_reason": res.skipped_reason,
                    "global_count": res.global_count,
                    "consumed_tokens": consumed,
                    "scored_tokens": scored,
                    "metrics": res.metrics,
                },
            )
        now_t = time.monotonic()
        elapsed_s = now_t - t_start
        p0_deadline = (
            ctx.is_primary
            and cfg.stop_deadline_unix is not None
            and time.time() >= cfg.stop_deadline_unix
        )
        p0_time_save = (
            ctx.is_primary
            and cfg.checkpoint_interval_s > 0.0
            and (now_t - last_save_t) >= cfg.checkpoint_interval_s
        )
        flags = allreduce_any_bool_(
            torch.tensor([p0_deadline, p0_time_save], device=dev, dtype=torch.bool), ctx
        )
        deadline_hit, time_save_hit = cast("list[bool]", flags.tolist())  # pyright: ignore[reportUnknownMemberType]
        is_final = (step + 1) == end_step
        should_save = is_final or deadline_hit or time_save_hit or (cfg.save_every > 0 and (step + 1) % cfg.save_every == 0)
        if should_save:
            per_rank_rng = _gather_per_rank_rng(ctx, dev)
            if ctx.is_primary:
                spend_now = round(prior_spend + (elapsed_s / 3600.0) * cfg.hourly_usd_rate, 6)
                snap_out = BoundarySnapshot(
                    stage=cfg.stage,
                    step=step + 1,
                    policy_version=step + 1,
                    data_cursor=step + 1,
                    consumed_tokens=consumed,
                    scored_tokens=scored,
                    spend_usd=spend_now,
                    parent_sha256=cfg.parent_sha256,
                    input_sha256=cfg.input_sha256,
                    lineage_sha256=cfg.lineage_sha256,
                    reference_sha256=ref_sha,
                    tokenizer_sha256=cfg.tokenizer_sha256,
                    corpus_sha256=cfg.corpus_sha256,
                )
                saved = save_boundary(
                    attempt_dir,
                    model,
                    opt,
                    snap_out,
                    dev=dev,
                    per_rank_rng_states=per_rank_rng,
                    runs_root=runs_root,
                )
                last_boundary = saved.resume_path
                last_infer = saved.infer_path
                last_infer_sha = saved.infer_sha256
                last_save_t = now_t
            barrier(ctx)
        if deadline_hit:
            stopped_reason = "wall_clock_deadline_reached"
            break

    infer_sha = last_infer_sha or (
        sha256_file(last_infer) if (ctx.is_primary and last_infer is not None and last_infer.is_file()) else ""
    )
    return StageRunResult(
        stage=cfg.stage,
        steps_completed=committed_step,
        skipped_steps=skipped,
        final_loss=losses[-1] if losses else 0.0,
        losses=tuple(losses),
        consumed_tokens=consumed,
        scored_tokens=scored,
        stopped_early_reason=stopped_reason,
        last_boundary_path=str(last_boundary) if last_boundary is not None else None,
        final_infer_checkpoint_path=str(last_infer) if last_infer is not None else None,
        final_infer_sha256=infer_sha,
    )


@dataclass(frozen=True, slots=True)
class OnlineRolloutMinibatch:
    """One policy-aligned RL minibatch `(ids, targets, action_mask, old_lp, rewards, group_ids)`."""

    policy_version: int
    ids: Tensor
    targets: Tensor
    action_mask: Tensor
    old_lp: Tensor
    rewards: Tensor
    group_ids: Tensor
    domains: tuple[str, ...] = ()
    strata: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OnlineRlConfig:
    """Configuration for online Dr. GRPO / GRPO two-minibatch training with divergence guards."""

    num_rollout_batches: int
    segment_end_batch: int | None = None
    peak_lr: float = 1.0e-6
    lr_scale: float = 1.0
    grad_clip: float = 1.0
    policy_cfg: PolicyLossConfig = field(default_factory=PolicyLossConfig)
    max_clip_frac: float = 0.25
    max_sampled_kl: float = 0.02
    consecutive_guard_limit: int = 3
    max_replay_ratio_err: float = 1.0e-2
    replay_microbatch_size: int = 2
    save_every_batches: int = 8
    chunk_size: int = 256
    signal_window_groups: int = 128
    min_mixed_group_frac: float = 0.10
    parent_sha256: str = ""
    input_sha256: str = ""
    lineage_sha256: str = ""
    tokenizer_sha256: str = ""
    corpus_sha256: str = ""
    stop_deadline_unix: float | None = None
    checkpoint_interval_s: float = 600.0
    hourly_usd_rate: float = 0.0


def max_replay_ratio_error(
    model: AROLanguageModel,
    mb: OnlineRolloutMinibatch,
    *,
    chunk_size: int = 256,
    replay_microbatch_size: int = 2,
) -> float:
    """Measure `max |exp(lp_teacher_forced - old_lp) - 1|` over action tokens on a frozen policy."""
    was_train = model.training
    dev = module_device(model)
    _ = model.eval()
    bsz = int(mb.ids.shape[0])
    cap = 1 if int(mb.ids.shape[1]) >= 1024 else max(1, replay_microbatch_size)
    max_err = 0.0
    try:
        with torch.no_grad():
            for off in range(0, bsz, cap):
                end = min(bsz, off + cap)
                m_d = mb.action_mask[off:end].to(dev)
                if not bool(m_d.any().item()):
                    continue
                x_d = mb.ids[off:end].to(dev)
                y_d = mb.targets[off:end].to(dev)
                sel_lp = model.forward_action_log_probs(x_d, y_d, m_d, chunk_size=chunk_size)
                sel_old = mb.old_lp[off:end].to(dev)[m_d].to(sel_lp.dtype)
                slice_err = float((torch.exp(sel_lp - sel_old) - 1.0).abs().max().item())
                if not math.isfinite(slice_err):
                    return slice_err
                max_err = max(max_err, slice_err)
    finally:
        if was_train:
            _ = model.train()
    return max_err


def _validate_rollout_pair_before_update(  # noqa: PLR0913
    model: AROLanguageModel,
    mb1: OnlineRolloutMinibatch,
    mb2: OnlineRolloutMinibatch,
    *,
    expected_policy_version: int,
    max_replay_ratio_err: float,
    chunk_size: int,
    replay_microbatch_size: int = 2,
) -> float:
    """Validate BOTH minibatches' policy version, finite scores, and microbatched frozen replay ratio before stepping."""
    worst_err = 0.0
    for mb in (mb1, mb2):
        if mb.policy_version != expected_policy_version:
            raise ValueError(
                f"Stale policy version in RL minibatch: got {mb.policy_version}, expected {expected_policy_version}"
            )
        if not bool(torch.isfinite(mb.old_lp).all().item()):
            raise ValueError("Non-finite behavior log-probabilities in RL minibatch")
        if max_replay_ratio_err > 0.0 and bool(mb.action_mask.any().item()):
            max_err = max_replay_ratio_error(
                model,
                mb,
                chunk_size=chunk_size,
                replay_microbatch_size=replay_microbatch_size,
            )
            if not math.isfinite(max_err) or max_err > max_replay_ratio_err:
                raise ValueError(
                    f"Frozen-policy replay ratio error {max_err:.4e} exceeds limit {max_replay_ratio_err:.4e}"
                )
            worst_err = max(worst_err, max_err)
    return worst_err


type _GroupRolloutSummary = tuple[
    int,
    str | None,
    str | None,
    bool,
    bool,
    bool,
    float,
    int,
    int,
]


def _local_group_rollout_summaries(
    mbs: Sequence[OnlineRolloutMinibatch],
) -> list[_GroupRolloutSummary]:
    """Summarize each local RL group once: `(gid, domain, stratum, mixed, all_zero, all_one, r_sum, n_r, tok_n)`."""
    out: list[_GroupRolloutSummary] = []
    for mb in mbs:
        bsz = int(mb.rewards.shape[0])
        doms = mb.domains if len(mb.domains) == bsz else None
        strats = mb.strata if len(mb.strata) == bsz else doms
        gids = cast("list[int]", mb.group_ids.tolist())  # pyright: ignore[reportUnknownMemberType]
        rews = cast("list[float]", mb.rewards.tolist())  # pyright: ignore[reportUnknownMemberType]
        toks = cast("list[int]", mb.action_mask.sum(dim=1).tolist())  # pyright: ignore[reportUnknownMemberType]
        by_gid: dict[int, tuple[str | None, str | None, list[float], int]] = {}
        for idx, gid in enumerate(gids):
            entry = by_gid.get(gid)
            if entry is None:
                by_gid[gid] = (
                    None if doms is None else doms[idx],
                    None if strats is None else strats[idx],
                    [rews[idx]],
                    toks[idx],
                )
            else:
                entry[2].append(rews[idx])
                by_gid[gid] = (entry[0], entry[1], entry[2], entry[3] + toks[idx])
        for gid, (dom, strat, r_vals, tok_sum) in sorted(by_gid.items()):
            r_min, r_max = min(r_vals), max(r_vals)
            is_mixed = len(r_vals) > 1 and r_max > r_min
            all_zero = (not is_mixed) and r_max <= 0.0
            all_one = (not is_mixed) and (not all_zero) and r_min >= 1.0
            out.append((gid, dom, strat, is_mixed, all_zero, all_one, sum(r_vals), len(r_vals), tok_sum))
    return out


def _aggregate_group_stats(
    groups: Sequence[_GroupRolloutSummary],
    *,
    use_strata: bool,
) -> dict[str, dict[str, float | int]]:
    merged: dict[str, list[float]] = {}
    for g in groups:
        key = g[2] if use_strata else g[1]
        if key is None:
            continue
        acc = merged.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        acc[0] += 1.0
        acc[1] += 1.0 if g[3] else 0.0
        acc[2] += 1.0 if g[4] else 0.0
        acc[3] += 1.0 if g[5] else 0.0
        acc[4] += g[6]
        acc[5] += float(g[7])
        acc[6] += float(g[8])
    return {
        k: {
            "groups": int(v[0]),
            "mixed": int(v[1]),
            "mixed_rate": round(v[1] / max(1.0, v[0]), 4),
            "all_zero": int(v[2]),
            "all_one": int(v[3]),
            "mean_reward": round(v[4] / max(1.0, v[5]), 4),
            "mean_tokens": round(v[6] / max(1.0, v[5]), 1),
        }
        for k, v in sorted(merged.items())
    }


def _global_rollout_batch_stats(
    mbs: Sequence[OnlineRolloutMinibatch],
    ctx: DistributedContext,
) -> tuple[list[bool], dict[str, dict[str, float | int]], dict[str, dict[str, float | int]]]:
    """Gather all per-group RL summaries in ONE barrier and derive mixed flags, domain stats, and stratum stats."""
    local = _local_group_rollout_summaries(mbs)
    if ctx.world_size > 1 and dist.is_initialized():
        gathered: list[list[_GroupRolloutSummary] | None] = [None] * ctx.world_size
        dist.all_gather_object(gathered, local)
        all_groups = [item for part in gathered if part is not None for item in part]
    else:
        all_groups = local
    all_groups.sort(key=operator.itemgetter(0))
    batch_flags = [g[3] for g in all_groups]
    domain_stats = _aggregate_group_stats(all_groups, use_strata=False)
    stratum_stats = _aggregate_group_stats(all_groups, use_strata=True)
    return batch_flags, domain_stats, stratum_stats


def train_online(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    cfg: OnlineRlConfig,
    ctx: DistributedContext,
    collect_pair_fn: Callable[[int, int], tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None],
    *,
    attempt_dir: Path,
    ref_model: AROLanguageModel | None = None,
    resume_from: Path | None = None,
    runs_root: Path | None = None,
) -> StageRunResult:
    """Execute online RL with microbatched selected replay, collective pre-streak rollback, and signal/divergence guards."""
    if cfg.policy_cfg.kl_coeff > 0.0 and ref_model is None:
        raise ValueError("Positive kl_coeff requires a frozen stage-entry ref_model")
    dev = module_device(model)
    params = [p for p in model.parameters() if p.requires_grad]
    reducer = CoalescedGradAllReducer(params, dev)
    opt = build_posttrain_optimizer(model, lr=cfg.peak_lr * cfg.lr_scale)

    start_batch = 0
    step_idx = 0
    scheduled_steps = 0
    executed_steps = 0
    consumed = 0
    scored = 0
    sampled = 0
    bad_second_mb_streak = 0
    eff_lr_scale = cfg.lr_scale
    recommended_lr_scale = cfg.lr_scale
    recent_mixed: list[bool] = []
    last_good_boundary: Path
    last_good_sha = ""
    last_boundary: Path | None = resume_from
    last_infer: Path | None = None
    last_infer_sha = ""

    if resume_from is not None:
        snap = resume_boundary(
            resume_from,
            model,
            opt,
            dev=dev,
            expected_stage="rl",
            expected_input_sha256=cfg.input_sha256 or None,
            expected_lineage_sha256=cfg.lineage_sha256 or None,
            expected_parent_sha256=cfg.parent_sha256 or None,
            rank=ctx.rank,
        )
        start_batch = snap.data_cursor
        step_idx = snap.step
        scheduled_steps = snap.scheduled_steps
        executed_steps = snap.executed_steps
        consumed = snap.consumed_tokens
        scored = snap.scored_tokens
        sampled = snap.sampled_tokens
        prior_spend = snap.spend_usd
        bad_second_mb_streak = snap.bad_second_mb_streak
        eff_lr_scale = snap.lr_scale * cfg.lr_scale
        recommended_lr_scale = eff_lr_scale
        recent_mixed = list(snap.recent_group_mixed)[-cfg.signal_window_groups :]
        if snap.bad_second_mb_streak > 0 and snap.last_good_boundary_path:
            cand_good = Path(snap.last_good_boundary_path)
            if not cand_good.is_file():
                raise ValueError(f"Missing persisted pre-streak clean boundary at {cand_good}")
            if snap.last_good_boundary_sha256 and sha256_file(cand_good) != snap.last_good_boundary_sha256:
                raise ValueError(f"Corrupt pre-streak clean boundary digest at {cand_good}")
            last_good_boundary = cand_good
            last_good_sha = snap.last_good_boundary_sha256
        else:
            last_good_boundary = resume_from
            last_good_sha = sha256_file(resume_from) if ctx.is_primary else ""
        cand_infer = resume_from.parent / f"checkpoint_step_{step_idx:06d}.pt"
        if cand_infer.is_file():
            last_infer = cand_infer
    else:
        prior_spend = 0.0
        init_rng = _gather_per_rank_rng(ctx, dev)
        if ctx.is_primary:
            init_snap = BoundarySnapshot(
                stage="rl",
                step=0,
                policy_version=0,
                data_cursor=0,
                consumed_tokens=0,
                scored_tokens=0,
                sampled_tokens=0,
                spend_usd=0.0,
                parent_sha256=cfg.parent_sha256,
                input_sha256=cfg.input_sha256,
                lineage_sha256=cfg.lineage_sha256,
                bad_second_mb_streak=0,
                tokenizer_sha256=cfg.tokenizer_sha256,
                corpus_sha256=cfg.corpus_sha256,
                lr_scale=eff_lr_scale,
            )
            saved_init = save_boundary(
                attempt_dir,
                model,
                opt,
                init_snap,
                dev=dev,
                per_rank_rng_states=init_rng,
                runs_root=runs_root,
            )
            last_good_boundary = saved_init.resume_path
            last_infer = saved_init.infer_path
            last_good_sha = saved_init.resume_sha256
            last_infer_sha = saved_init.infer_sha256
        else:
            last_good_boundary = attempt_dir / "resume_step_000000.pt"
        barrier(ctx)
        last_boundary = last_good_boundary

    sched = make_posttrain_wsd(cfg.peak_lr * eff_lr_scale, cfg.num_rollout_batches * 2)
    skipped = max(0, scheduled_steps - executed_steps)
    losses: list[float] = []
    stopped_reason: str | None = None
    end_batch = (
        cfg.num_rollout_batches
        if cfg.segment_end_batch is None
        else min(cfg.num_rollout_batches, cfg.segment_end_batch)
    )
    save_every = max(1, cfg.save_every_batches)
    rl_log_path = attempt_dir / "telemetry.jsonl"
    t_start = time.monotonic()
    last_save_t = t_start
    last_saved_step = step_idx
    _ = model.train()

    def _commit_rl_boundary(cursor_batch: int, spend_now: float) -> None:
        nonlocal last_boundary, last_infer, last_infer_sha, last_good_boundary, last_good_sha, last_save_t, last_saved_step
        per_rank_rng = _gather_per_rank_rng(ctx, dev)
        if ctx.is_primary:
            snap_out = BoundarySnapshot(
                stage="rl",
                step=step_idx,
                policy_version=cursor_batch,
                data_cursor=cursor_batch,
                consumed_tokens=consumed,
                scored_tokens=scored,
                sampled_tokens=sampled,
                spend_usd=spend_now,
                parent_sha256=cfg.parent_sha256,
                input_sha256=cfg.input_sha256,
                lineage_sha256=cfg.lineage_sha256,
                bad_second_mb_streak=bad_second_mb_streak,
                tokenizer_sha256=cfg.tokenizer_sha256,
                corpus_sha256=cfg.corpus_sha256,
                last_good_boundary_path=str(last_good_boundary),
                last_good_boundary_sha256=last_good_sha,
                scheduled_steps=scheduled_steps,
                executed_steps=executed_steps,
                recent_group_mixed=tuple(recent_mixed),
                lr_scale=eff_lr_scale,
            )
            saved_rl = save_boundary(
                attempt_dir,
                model,
                opt,
                snap_out,
                dev=dev,
                per_rank_rng_states=per_rank_rng,
                runs_root=runs_root,
            )
            last_boundary = saved_rl.resume_path
            last_infer = saved_rl.infer_path
            last_infer_sha = saved_rl.infer_sha256
            last_save_t = time.monotonic()
            if bad_second_mb_streak == 0:
                last_good_boundary = last_boundary
                last_good_sha = saved_rl.resume_sha256
        else:
            last_boundary = attempt_dir / f"resume_step_{step_idx:06d}.pt"
            if bad_second_mb_streak == 0:
                last_good_boundary = last_boundary
        last_saved_step = step_idx
        barrier(ctx)

    for batch_idx in range(start_batch, end_batch):
        if dev.type == "cuda":  # pragma: no cover - live CUDA hang diagnostics
            faulthandler.dump_traceback_later(180.0, repeat=True)
        p0_pre_dl = ctx.is_primary and cfg.stop_deadline_unix is not None and time.time() >= cfg.stop_deadline_unix
        if bool(allreduce_any_bool_(torch.tensor(p0_pre_dl, device=dev, dtype=torch.bool), ctx).item()):
            if step_idx > last_saved_step:
                elapsed_dl = time.monotonic() - t_start
                spend_dl = round(prior_spend + (elapsed_dl / 3600.0) * cfg.hourly_usd_rate, 6)
                _commit_rl_boundary(batch_idx, spend_dl)
            stopped_reason = "wall_clock_deadline_reached"
            break
        policy_version = batch_idx
        t_b0 = time.monotonic()
        pair = collect_pair_fn(batch_idx, policy_version)
        if pair is None:
            if step_idx > last_saved_step:
                elapsed_dl = time.monotonic() - t_start
                spend_dl = round(prior_spend + (elapsed_dl / 3600.0) * cfg.hourly_usd_rate, 6)
                _commit_rl_boundary(batch_idx, spend_dl)
            stopped_reason = "wall_clock_deadline_reached"
            break
        t_col1 = time.monotonic()
        mb1, mb2 = pair
        replay_ratio_err = _validate_rollout_pair_before_update(
            model,
            mb1,
            mb2,
            expected_policy_version=policy_version,
            max_replay_ratio_err=cfg.max_replay_ratio_err,
            chunk_size=cfg.chunk_size,
            replay_microbatch_size=cfg.replay_microbatch_size,
        )
        t_val1 = time.monotonic()
        batch_flags, domain_stats, stratum_stats = _global_rollout_batch_stats((mb1, mb2), ctx)
        batch_g_mix = sum(1 for is_m in batch_flags if is_m)
        recent_mixed.extend(batch_flags)
        if len(recent_mixed) > cfg.signal_window_groups:
            recent_mixed = recent_mixed[-cfg.signal_window_groups :]

        nonfinite_hit = False
        last_clip_frac = 0.0
        last_sampled_kl = 0.0
        mb_losses: list[float | None] = []
        mb_grad_norms: list[float | None] = []
        batch_last_loss: float | None = None
        batch_nz_tokens = 0
        for mb_pos, mb in enumerate((mb1, mb2)):
            set_optimizer_lr(opt, wsd_lr(step_idx, sched))
            adv_full = advantages(mb.rewards.to(dev), mb.group_ids.to(dev), mode=cfg.policy_cfg.mode)
            nz_mask = adv_full.ne(0.0).to(mb.action_mask.device)
            local_nz = int((mb.action_mask & nz_mask.unsqueeze(-1)).sum().item())
            nz_t = torch.tensor([float(local_nz)], device=dev, dtype=torch.float64)
            _ = allreduce_sum_tensor_(nz_t, ctx)
            batch_nz_tokens += int(nz_t[0].item())
            bsz = int(mb.ids.shape[0])
            mb_cap = 1 if int(mb.ids.shape[1]) >= 1024 else max(1, cfg.replay_microbatch_size)
            sub_batches: list[tuple[OnlineRolloutMinibatch, Tensor, int, int]] = [
                (mb, adv_full[off : min(bsz, off + mb_cap)], off, min(bsz, off + mb_cap))
                for off in range(0, bsz, mb_cap)
            ]

            def _rl_terms(item: object) -> LossTerms:
                m, adv_sub, s0, s1 = cast("tuple[OnlineRolloutMinibatch, Tensor, int, int]", item)
                mask_d = m.action_mask[s0:s1].to(dev)
                sel_old = m.old_lp[s0:s1].to(dev)[mask_d]
                x_d = m.ids[s0:s1].to(dev)
                y_d = m.targets[s0:s1].to(dev)
                if cfg.policy_cfg.kl_coeff <= 0.0 and not bool(adv_sub.ne(0.0).any().item()):
                    with torch.no_grad():
                        sel_lp_ng = model.forward_action_log_probs(x_d, y_d, mask_d, chunk_size=cfg.chunk_size)
                    return selected_policy_loss(sel_lp_ng, sel_old, adv_sub, mask_d, None, cfg.policy_cfg)
                if ref_model is not None and cfg.policy_cfg.kl_coeff > 0.0:
                    sel_lp, sel_kl = model.forward_action_log_probs_and_kl(
                        x_d, y_d, mask_d, ref_model=ref_model, chunk_size=cfg.chunk_size
                    )
                    return selected_policy_loss(sel_lp, sel_old, adv_sub, mask_d, sel_kl, cfg.policy_cfg)
                sel_lp = model.forward_action_log_probs(x_d, y_d, mask_d, chunk_size=cfg.chunk_size)
                return selected_policy_loss(sel_lp, sel_old, adv_sub, mask_d, None, cfg.policy_cfg)

            res = step_update(model, opt, reducer, ctx, sub_batches, _rl_terms, grad_clip=cfg.grad_clip, params=params)
            if res.skipped_reason == "nonfinite":
                stopped_reason = "nonfinite_update_detected"
                nonfinite_hit = True
                last_infer = None
                last_infer_sha = ""
                break
            act_n = int(res.metrics.get("action_tokens", 0.0))
            sampled += act_n
            step_idx += 1
            scheduled_steps += 1
            if res.stepped:
                executed_steps += 1
                losses.append(res.loss)
                mb_losses.append(res.loss)
                mb_grad_norms.append(res.grad_norm)
                batch_last_loss = res.loss
                consumed += act_n
                scored += act_n
            else:
                skipped += 1
                mb_losses.append(None)
                mb_grad_norms.append(None)
            if mb_pos == 1 and act_n > 0:
                last_clip_frac = res.metrics.get("clip_frac", 0.0)
                last_sampled_kl = res.metrics.get("sampled_kl", 0.0)
                if (
                    last_clip_frac > cfg.max_clip_frac
                    or last_sampled_kl > cfg.max_sampled_kl
                ):
                    bad_second_mb_streak += 1
                else:
                    bad_second_mb_streak = 0

        if nonfinite_hit:
            break

        now_t = time.monotonic()
        elapsed_s = now_t - t_start
        spend_now = round(prior_spend + (elapsed_s / 3600.0) * cfg.hourly_usd_rate, 6)
        mixed_frac = sum(recent_mixed) / float(len(recent_mixed)) if recent_mixed else 1.0
        peak_mem_gb = (
            round(torch.cuda.max_memory_allocated(dev) / (1024.0**3), 2)
            if dev.type == "cuda"  # pragma: no cover - CUDA telemetry
            else 0.0
        )
        valid_gnorms = [g for g in mb_grad_norms if g is not None]
        max_gnorm = max(valid_gnorms) if valid_gnorms else 0.0
        batch_elapsed_s = now_t - t_b0
        batch_spend_usd = (batch_elapsed_s / 3600.0) * cfg.hourly_usd_rate
        mixed_per_usd = round(batch_g_mix / max(1e-6, batch_spend_usd), 2) if cfg.hourly_usd_rate > 0.0 else 0.0
        if ctx.is_primary:
            record_interval(
                rl_log_path,
                {
                    "stage": "rl",
                    "batch_idx": batch_idx,
                    "step": step_idx,
                    "scheduled_steps": scheduled_steps,
                    "executed_steps": executed_steps,
                    "skipped_steps": skipped,
                    "lr": wsd_lr(max(0, step_idx - 1), sched),
                    "lr_scale": eff_lr_scale,
                    "loss": batch_last_loss,
                    "mb_losses": mb_losses,
                    "mb_grad_norms": mb_grad_norms,
                    "grad_norm": max_gnorm,
                    "nonzero_adv_tokens": batch_nz_tokens,
                    "domain_stats": domain_stats,
                    "stratum_stats": stratum_stats,
                    "mixed_groups_per_usd": mixed_per_usd,
                    "clip_frac": last_clip_frac,
                    "sampled_kl": last_sampled_kl,
                    "replay_ratio_err": replay_ratio_err,
                    "collect_s": round(t_col1 - t_b0, 3),
                    "validate_s": round(t_val1 - t_col1, 3),
                    "replay_s": round(now_t - t_val1, 3),
                    "batch_s": round(batch_elapsed_s, 3),
                    "peak_cuda_gb": peak_mem_gb,
                    "bad_second_mb_streak": bad_second_mb_streak,
                    "mixed_group_frac": mixed_frac,
                    "consumed_tokens": consumed,
                    "scored_tokens": scored,
                    "sampled_tokens": sampled,
                    "spend_usd": spend_now,
                },
            )
            print(
                f"[rl] batch={batch_idx + 1}/{end_batch} step={step_idx} "
                + f"batch_s={now_t - t_b0:.1f} collect_s={t_col1 - t_b0:.1f} "
                + f"val_s={t_val1 - t_col1:.1f} rep_s={now_t - t_val1:.1f} "
                + f"err={replay_ratio_err:.2e} gnorm={max_gnorm:.2e} nz_tok={batch_nz_tokens} "
                + f"mixed={mixed_frac:.3f} mem={peak_mem_gb:.1f}GB spend=${spend_now:.2f}",
                flush=True,
            )

        if bad_second_mb_streak >= cfg.consecutive_guard_limit:
            stopped_reason = "rl_divergence_guard_triggered"
            failed_step = step_idx
            fork_scale = eff_lr_scale * 0.5
            recommended_lr_scale = fork_scale
            barrier(ctx)
            if last_good_boundary.is_file():
                restored = resume_boundary(
                    last_good_boundary, model, opt, dev=dev, expected_stage="rl", rank=ctx.rank,
                    expected_input_sha256=cfg.input_sha256 or None,
                )
                fork_snap = replace(restored, lr_scale=fork_scale)
                restored_rng = _gather_per_rank_rng(ctx, dev)
                step_idx = restored.step
                consumed = restored.consumed_tokens
                scored = restored.scored_tokens
                recovery_name = f"recovery_step_{restored.step:06d}_from_{failed_step:06d}.pt"
                recovery_ckpt = attempt_dir / recovery_name
                last_boundary = recovery_ckpt
                last_infer = attempt_dir / f"checkpoint_step_{restored.step:06d}.pt"
                if ctx.is_primary:
                    # Persist a self-contained half-LR recovery checkpoint + paired infer checkpoint + sidecar!
                    saved_rec = save_boundary(
                        attempt_dir,
                        model,
                        opt,
                        fork_snap,
                        dev=dev,
                        per_rank_rng_states=restored_rng,
                        runs_root=runs_root,
                        resume_filename=recovery_name,
                        extra_payload={
                            "rl_recovery_fork": True,
                            "failed_step": failed_step,
                            "source_clean_boundary": str(last_good_boundary),
                        },
                    )
                    last_boundary = saved_rec.resume_path
                    last_infer = saved_rec.infer_path
                    last_infer_sha = saved_rec.infer_sha256
                    # Preserve failed attempt record and record half-LR recovery fork metadata!
                    fail_dir = attempt_dir / "failed_attempts"
                    fail_dir.mkdir(parents=True, exist_ok=True)
                    _ = (fail_dir / f"divergent_step_{failed_step:06d}.json").write_text(
                        json.dumps(
                            {
                                "failed_step": failed_step,
                                "bad_second_mb_streak": bad_second_mb_streak,
                                "clip_frac": last_clip_frac,
                                "sampled_kl": last_sampled_kl,
                                "restored_step": restored.step,
                                "restored_boundary": str(last_good_boundary),
                                "recovery_boundary": str(saved_rec.resume_path),
                                "lr_scale_applied": fork_scale,
                            },
                            sort_keys=True,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    _ = save_recovery_fork_record(
                        attempt_dir,
                        clean_boundary_path=saved_rec.resume_path,
                        failed_step=failed_step,
                        recommended_lr=cfg.peak_lr * fork_scale,
                        lr_scale_applied=fork_scale,
                        reason=stopped_reason,
                        runs_root=runs_root,
                    )
            barrier(ctx)
            break

        zero_sig_hit = (
            cfg.signal_window_groups > 0
            and len(recent_mixed) >= cfg.signal_window_groups
            and mixed_frac < cfg.min_mixed_group_frac
        )
        p0_deadline = (
            ctx.is_primary
            and cfg.stop_deadline_unix is not None
            and time.time() >= cfg.stop_deadline_unix
        )
        p0_time_save = (
            ctx.is_primary
            and cfg.checkpoint_interval_s > 0.0
            and (now_t - last_save_t) >= cfg.checkpoint_interval_s
        )
        rl_flags = allreduce_any_bool_(
            torch.tensor([p0_deadline, p0_time_save], device=dev, dtype=torch.bool), ctx
        )
        deadline_hit, time_save_hit = cast("list[bool]", rl_flags.tolist())  # pyright: ignore[reportUnknownMemberType]
        is_final_batch = (batch_idx + 1) == end_batch
        should_save = (
            is_final_batch
            or zero_sig_hit
            or deadline_hit
            or time_save_hit
            or (bad_second_mb_streak == 0 and (batch_idx + 1) % save_every == 0)
        )
        if should_save:
            _commit_rl_boundary(batch_idx + 1, spend_now)
        if zero_sig_hit:
            stopped_reason = "rl_zero_signal_guard_triggered"
            break
        if deadline_hit:
            stopped_reason = "wall_clock_deadline_reached"
            break

    infer_sha = last_infer_sha or (
        sha256_file(last_infer) if (ctx.is_primary and last_infer is not None and last_infer.is_file()) else ""
    )
    return StageRunResult(
        stage="rl",
        steps_completed=step_idx,
        skipped_steps=skipped,
        final_loss=losses[-1] if losses else 0.0,
        losses=tuple(losses),
        consumed_tokens=consumed,
        scored_tokens=scored,
        sampled_tokens=sampled,
        stopped_early_reason=stopped_reason,
        last_boundary_path=str(last_boundary) if last_boundary is not None else None,
        final_infer_checkpoint_path=str(last_infer) if last_infer is not None else None,
        final_infer_sha256=infer_sha,
        recommended_lr_scale=recommended_lr_scale,
    )
