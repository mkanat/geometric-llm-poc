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
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.distributed as dist

from aro.data.scaling_corpus import atomic_write_json, sha256_file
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
from aro.train.posttrain_calibration import TRIAL_STEPS, UpdateParity
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_execution import check_sft_execution, microbatch_rows
from aro.train.posttrain_losses import (
    PairLossConfig,
    PairScores,
    PolicyLossConfig,
    advantages,
    masked_nll,
    pair_loss,
    selected_policy_loss,
)
from aro.train.posttrain_observability import (
    DomainLoss,
    SftJournal,
    UpdateSample,
    quarter_steps,
    validate_sft_boundary,
)
from aro.train.posttrain_probes import ProbeSeries
from aro.train.posttrain_state import (
    BoundarySnapshot,
    capture_local_rng_state,
    record_interval,
    resume_boundary,
    save_boundary,
)
from aro.train.train_lm import WsdSchedule, wsd_lr

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.distributed import DistributedContext
    from aro.train.posttrain_calibration import SftCalibration
    from aro.train.posttrain_losses import LossTerms
    from aro.train.posttrain_probes import ProbePanel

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

    def slice_batch(self, indices: Sequence[int], device: torch.device, dtype: torch.dtype) -> PairScores:
        """Materialize the reference scores for `indices` as tensors."""
        return PairScores(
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
    return build_adamw_groups(groups, betas=(0.9, 0.95), weight_decay=0.0, use_fused=False)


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


def all_gather_objects[T](local: T, ctx: DistributedContext) -> list[T]:
    """Return every rank's `local` object in rank order."""
    if ctx.world_size == 1:
        return [local]
    gathered: list[T | None] = [None] * ctx.world_size
    dist.all_gather_object(gathered, local)
    return cast("list[T]", gathered)


def _gather_per_rank_rng(ctx: DistributedContext, dev: torch.device) -> dict[str, dict[str, object]]:
    return {str(r): rng for r, rng in enumerate(all_gather_objects(capture_local_rng_state(dev), ctx))}


def _overflow_safe_grad_norm(grads: Sequence[Tensor]) -> tuple[float, bool]:
    """Compute overflow-safe aggregate L2 norm in FP64; reject nonfinite or FP32-overflowing norms."""
    if not grads:
        return 0.0, True
    # Squaring any FP32 gradient in FP64 is safe. Synchronize once per update.
    per_tensor = torch._foreach_norm(list(grads), 2, dtype=torch.float64)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
    norm = float(torch.stack(per_tensor).square().sum().sqrt().item())
    if not math.isfinite(norm) or norm > float(torch.finfo(torch.float32).max):
        return float("inf"), False
    return norm, True


@torch.no_grad()
def _invalid_optimizer_state(
    params: Sequence[torch.nn.Parameter], opt: torch.optim.Optimizer, dev: torch.device
) -> Tensor:
    """Include Adam moments and counters. A finite loss cannot certify the last update."""
    tensors: list[Tensor] = list(params)
    counters: list[Tensor] = []
    for param in params:
        state = cast("dict[str, object]", opt.state.get(param, {}))
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                (tensors if value.device == dev else counters).append(value)
    invalid = torch.zeros((), device=dev, dtype=torch.bool)
    for group in (tensors, counters):
        if group:
            norms = torch._foreach_norm(group, 2, dtype=torch.float64)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            invalid |= (~torch.isfinite(torch.stack(norms)).all()).to(dev)
    return invalid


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
    sample: UpdateSample | None = None,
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

    reducer.allreduce_sum_(ctx)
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

    if sample is not None:
        sample.capture()
    clip_coef = 1.0
    if grads and grad_clip > 0.0 and grad_norm > grad_clip:
        clip_coef = grad_clip / (grad_norm + 1e-12)
        with torch.no_grad():
            _ = torch._foreach_mul_(grads, clip_coef)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]

    global_metrics["clip_coefficient"] = clip_coef
    global_metrics["post_clip_grad_norm"] = grad_norm * clip_coef
    _ = opt.step()
    if bool(allreduce_any_bool_(_invalid_optimizer_state(active_params, opt, dev), ctx).item()):
        # Discard this process state. Only a previously durable boundary may be resumed.
        opt.zero_grad(set_to_none=True)
        return StepResult(
            stepped=False, skipped_reason="nonfinite", loss=0.0, global_count=global_cnt,
            grad_norm=grad_norm, metrics={"invalid_post_step": 1.0},
        )
    if sample is not None:
        global_metrics.update(sample.finish(opt, clip_coef))
    return StepResult(
        stepped=True,
        skipped_reason=None,
        loss=global_num / global_cnt,
        global_count=global_cnt,
        grad_norm=grad_norm,
        metrics=global_metrics,
    )


@dataclass(frozen=True, slots=True)
class SftContinuation:
    """Bind a single transition from the retired CD2 runtime to an authenticated optimizer snapshot."""

    lineage_sha256: str
    pointer_sha256: str
    step: int
    scored_tokens: int

    def check_source(self, cfg: StageRunConfig, resume: Path | None, probe: ProbePanel | None) -> None:
        """Refuse implicit precision changes or a new schedule masquerading as a resume."""
        if resume is None or probe is None or not cfg.track_sft or cfg.stage != "sft":
            raise ValueError("SFT transition requires a verified optimizer checkpoint and probe")
        if not self.pointer_sha256 or cfg.resume_pointer_sha256 != self.pointer_sha256:
            raise ValueError("SFT transition pointer mismatch")
        if not cfg.lineage_sha256 or not self.lineage_sha256 or cfg.lineage_sha256 == self.lineage_sha256:
            raise ValueError("SFT transition requires distinct source and target lineages")
        if cfg.execution_policy != sft_execution_policy("off") or not 0 < self.step < cfg.total_steps or self.scored_tokens <= 0:
            raise ValueError("Invalid SFT execution transition")

    def check_cursor(self, snapshot: BoundarySnapshot) -> None:
        """Require the pinned cursor and the old CD2 execution policy."""
        if (
            snapshot.step != self.step or snapshot.scored_tokens != self.scored_tokens
            or snapshot.consumed_tokens != self.step * 65_536
            or snapshot.sft_execution != "reference-ieee-fp32-strict-no-fusion-mb2048-gap2-adamw-graph-ckpt-v2"
        ):
            raise ValueError("Mismatched source for SFT execution transition")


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
    pair_cfg: PairLossConfig = field(default_factory=PairLossConfig)
    stop_deadline_unix: float | None = None
    checkpoint_interval_s: float = 600.0
    hourly_usd_rate: float = 0.0
    track_sft: bool = False
    continuation: SftContinuation | None = None
    execution_policy: str = ""
    resume_pointer_sha256: str | None = None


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


def _calibrate_sft_update(  # noqa: PLR0913
    model: AROLanguageModel, opt: torch.optim.Optimizer, reducer: CoalescedGradAllReducer,
    ctx: DistributedContext, mbs: Sequence[object], *, cfg: StageRunConfig, trial: SftCalibration,
) -> None:
    """Check the selected-action update with a rewindable control on the exact starting Adam state."""
    dev = model.token_emb.device
    started = time.perf_counter()
    params = [p for p in model.parameters() if p.requires_grad]
    parity = UpdateParity(params, opt, resume_step=trial.start_step)
    scores: list[Tensor] = []

    def _terms(mb: object) -> LossTerms:
        x, y, mask, _ = cast("tuple[Tensor, Tensor, Tensor, Tensor]", mb)
        lp = model.forward_action_log_probs(x.to(dev), y.to(dev), mask.to(dev), chunk_size=cfg.chunk_size)
        scores.append(lp.detach())
        return masked_nll(lp)

    # A precision transition has archived reference updates on the same batches.
    # Replay its compiled control from the saved moments, including the first compilation in startup.
    resume_control = cfg.continuation is not None
    with nullcontext() if resume_control else model.eager_mode():
        ref = step_update(model, opt, reducer, ctx, mbs, _terms, grad_clip=cfg.grad_clip, params=params)
    if not ref.stepped:
        raise ValueError("SFT calibration control failed")
    if resume_control:
        torch.cuda.synchronize(dev)
        started = time.perf_counter()
    parity.eager_logp.extend(scores)
    scores.clear()
    parity.finish_eager(clip=ref.metrics["clip_coefficient"])
    torch.cuda.synchronize(dev)
    trial.excluded_s += time.perf_counter() - started
    # Compilation belongs to startup. The trial rewinds this uninstrumented update before timing training.
    started = time.perf_counter()
    updated = step_update(model, opt, reducer, ctx, mbs, _terms, grad_clip=cfg.grad_clip, params=params)
    torch.cuda.synchronize(dev)
    if not resume_control:
        started = time.perf_counter()
    if not updated.stepped or updated.global_count != ref.global_count or updated.global_count <= 0:
        raise ValueError("Compiled SFT calibration failed")
    trial.errors, trial.expected = parity.compare(scores, clip=updated.metrics["clip_coefficient"])
    torch.cuda.synchronize(dev)
    trial.excluded_s += time.perf_counter() - started


def run_stage(  # noqa: PLR0913
    model: AROLanguageModel,
    cfg: StageRunConfig,
    ctx: DistributedContext,
    batch_fn: Callable[[int, int], Sequence[object]],
    *,
    attempt_dir: Path,
    resume_from: Path | None = None,
    ref_cache: ReferenceScoreCache | None = None,
    runs_root: Path | None = None,
    probe_panel: ProbePanel | None = None,
    trial: SftCalibration | None = None,
) -> StageRunResult:
    """Run resumable SFT or Preference stage with WSD LR, global-denominator steps, and boundary saves."""
    recorder: SftJournal | None = None
    if cfg.track_sft and ctx.is_primary:
        lineage = {
            "input": cfg.input_sha256, "parent": cfg.parent_sha256, "tokenizer": cfg.tokenizer_sha256,
            "corpus": cfg.corpus_sha256, "lineage": cfg.lineage_sha256, "execution": cfg.execution_policy,
            "probe": probe_panel.digest() if probe_panel is not None else "",
        }
        recorder = SftJournal(attempt_dir, lineage, cfg.total_steps, 0, {}, "")
    try:
        return _run_stage(
            model, cfg, ctx, batch_fn, attempt_dir=attempt_dir, resume_from=resume_from, ref_cache=ref_cache,
            runs_root=runs_root, probe_panel=probe_panel, recorder=recorder, trial=trial,
        )
    except Exception as exc:
        if recorder is not None:
            recorder.failure = type(exc).__name__
            recorder.persist("failed")
        raise


def _run_stage(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    model: AROLanguageModel,
    cfg: StageRunConfig,
    ctx: DistributedContext,
    batch_fn: Callable[[int, int], Sequence[object]],
    *,
    attempt_dir: Path,
    resume_from: Path | None,
    ref_cache: ReferenceScoreCache | None,
    runs_root: Path | None,
    probe_panel: ProbePanel | None,
    recorder: SftJournal | None,
    trial: SftCalibration | None,
) -> StageRunResult:
    dev = module_device(model)
    change = cfg.continuation
    if change is not None:
        change.check_source(cfg, resume_from, probe_panel)
    if trial is not None:
        if cfg.stage != "sft" or not cfg.track_sft or probe_panel is None or ctx.world_size != 4:
            raise ValueError("Calibration requires the reviewed four-rank SFT recipe")
        if (
            trial.start_step != (change.step if change else 0) or (resume_from is not None) != (change is not None)
            or cfg.segment_end_step != trial.start_step + TRIAL_STEPS or cfg.total_steps <= trial.start_step + TRIAL_STEPS
        ):
            raise ValueError("Calibration requires four disposable updates from the reviewed SFT origin")
    probes: ProbeSeries | None = None
    if probe_panel is not None:
        if not cfg.track_sft or cfg.stage != "sft" or cfg.tokenizer_sha256 != probe_panel.tokenizer_sha256:
            raise ValueError("SFT probe and stage identities disagree")
        if recorder is not None:
            probes = ProbeSeries(probe_panel, model, attempt_dir / "probes" / recorder.segment_id)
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
    counters: dict[str, float] = {}
    skipped = 0
    predecessor = ""
    if cfg.resume_pointer_sha256 is not None and resume_from is None:
        raise ValueError("Cannot start fresh with a settled SFT restart")
    if resume_from is not None:
        if recorder is not None:
            previous = validate_sft_boundary(resume_from)
            if previous["scheduled_steps"] != cfg.total_steps:
                raise ValueError("Cannot change the SFT schedule at a segment boundary")
        snap = resume_boundary(
            resume_from,
            model,
            opt,
            dev=dev,
            expected_stage=cfg.stage,
            expected_pointer_sha256=cfg.resume_pointer_sha256,
            expected_lineage_sha256=change.lineage_sha256 if change else cfg.lineage_sha256 or None,
            expected_parent_sha256=cfg.parent_sha256 or None,
            expected_input_sha256=cfg.input_sha256 or None,
            expected_reference_sha256=(
                ref_cache.digest() if ref_cache is not None else None
            ),
            rank=ctx.rank,
        )
        if cfg.track_sft:
            if (snap.executed_steps, snap.scheduled_steps, snap.data_cursor, snap.policy_version) != (snap.step,) * 4:
                raise ValueError("SFT resume counters disagree with the committed cursor")
            if snap.tokenizer_sha256 != cfg.tokenizer_sha256 or snap.corpus_sha256 != cfg.corpus_sha256:
                raise ValueError("SFT resume assets differ")
            expected_probe = probe_panel.digest() if probe_panel is not None else ""
            if change is not None:
                change.check_cursor(snap)
            if (change is None and snap.sft_execution != cfg.execution_policy) or snap.sft_probe_sha256 != expected_probe:
                raise ValueError("SFT resume execution or diagnostic panel differs")
            counters = snap.sft_counters.copy()
            predecessor = sha256_file(resume_from) if ctx.is_primary else ""
        start_step = snap.step
        skipped = snap.scheduled_steps - snap.executed_steps
        consumed = snap.consumed_tokens
        scored = snap.scored_tokens
        prior_spend = snap.spend_usd
    else:
        prior_spend = 0.0

    if start_step > cfg.total_steps:
        raise ValueError("Stage resume cursor past the specified target")
    attribution = DomainLoss()
    attribution_seconds = 0.0
    milestone_steps = quarter_steps(cfg.total_steps)
    if recorder is not None:
        recorder.start_step = start_step
        recorder.cumulative = counters
        recorder.predecessor = predecessor
        recorder.validate(start_step, consumed, scored)
        if probes is not None:
            probes.begin_segment(model, start_step)
            _ = atomic_write_json(probes.root / "panel.json", probes.panel.identity())
            recorder.add_probe(probes.record(model, start_step))
        recorder.persist("in_progress", checkpoint=predecessor)

    def _compute(mb: object) -> LossTerms:
        nonlocal attribution_seconds
        if cfg.stage == "sft":
            labels = None
            if cfg.track_sft:
                x, y, mask, labels = cast("tuple[Tensor, Tensor, Tensor, Tensor]", mb)
            else:
                x, y, mask = cast("tuple[Tensor, Tensor, Tensor]", mb)
            lp = model.forward_action_log_probs(x.to(dev), y.to(dev), mask.to(dev), chunk_size=cfg.chunk_size)
            terms = masked_nll(lp)
            if labels is not None:
                t_attr = time.perf_counter()
                attribution.add(lp, labels)
                attribution_seconds += time.perf_counter() - t_attr
            terms.metrics["consumed_tokens"] = float(x.numel())
            return terms
        x, y, c_mask, r_mask, pair_idxs = cast(
            "tuple[Tensor, Tensor, Tensor, Tensor, Sequence[int]]", mb
        )
        cm, rm = c_mask.to(dev), r_mask.to(dev)
        lp = preference_log_probs(
            model, x.to(dev), y.to(dev), cm, rm, mode=cfg.pair_cfg.mode, chunk_size=cfg.chunk_size
        )
        if ref_cache is not None:
            lp = lp.to(torch.float64)
        scores = _pair_scores(lp, cm, rm)
        ref_scores = None if ref_cache is None else ref_cache.slice_batch(pair_idxs, dev, lp.dtype)
        terms = pair_loss(scores, ref_scores, cfg.pair_cfg)
        terms.metrics["consumed_tokens"] = float(x.numel())
        return terms

    losses: list[float] = []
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

    def _save_committed(now_t: float) -> None:
        nonlocal last_save_t, last_boundary, last_infer, last_infer_sha, last_saved_step
        per_rank_rng = _gather_per_rank_rng(ctx, dev)
        if ctx.is_primary:
            spend_now = round(prior_spend + ((now_t - t_start) / 3600.0) * cfg.hourly_usd_rate, 6)
            snap_out = BoundarySnapshot(
                stage=cfg.stage,
                step=committed_step,
                policy_version=committed_step,
                data_cursor=committed_step,
                consumed_tokens=consumed,
                scored_tokens=scored,
                spend_usd=spend_now,
                parent_sha256=cfg.parent_sha256,
                input_sha256=cfg.input_sha256,
                lineage_sha256=cfg.lineage_sha256,
                reference_sha256=ref_sha,
                tokenizer_sha256=cfg.tokenizer_sha256,
                corpus_sha256=cfg.corpus_sha256,
                scheduled_steps=committed_step,
                executed_steps=committed_step - skipped,
                sft_counters=counters.copy(),
                sft_probe_sha256=probe_panel.digest() if probe_panel is not None else "",
                sft_execution=cfg.execution_policy,
                sft_segment_id=recorder.segment_id if recorder is not None else "",
            )
            if recorder is not None:
                recorder.validate(committed_step, consumed, scored)
                names = (f"resume_step_{committed_step:06d}.pt", f"checkpoint_step_{committed_step:06d}.pt")
                if any((attempt_dir / name).exists() for name in names):
                    raise ValueError("Refusing to overwrite a previous SFT boundary")
            saved = save_boundary(
                attempt_dir,
                model,
                opt,
                snap_out,
                per_rank_rng_states=per_rank_rng,
                runs_root=runs_root,
            )
            last_boundary = saved.resume_path
            last_infer = saved.infer_path
            last_infer_sha = saved.infer_sha256
            if recorder is not None:
                recorder.persist(
                    "complete" if committed_step == cfg.total_steps else "committed",
                    checkpoint=saved.resume_sha256, inference=saved.infer_sha256,
                )
            last_save_t = now_t
        barrier(ctx)
        last_saved_step = committed_step

    last_saved_step = start_step
    if cfg.stage == "sft":
        check_sft_execution(model, cfg.execution_policy)
    for step in range(start_step, end_step):
        tick = time.perf_counter() if trial is not None else 0.0
        p0_pre_dl = ctx.is_primary and cfg.stop_deadline_unix is not None and time.time() >= cfg.stop_deadline_unix
        if bool(allreduce_any_bool_(torch.tensor(p0_pre_dl, device=dev, dtype=torch.bool), ctx).item()):
            if committed_step != last_saved_step:
                _save_committed(time.monotonic())
            stopped_reason = "wall_clock_deadline_reached"
            break
        lr_now = wsd_lr(step, sched)
        set_optimizer_lr(opt, lr_now)
        mbs = batch_fn(step, ctx.rank)
        if cfg.stage == "sft" and dev.type == "cuda":
            windows = [cast("tuple[Tensor, ...]", mb)[0] for mb in mbs]
            rows = sum(w.size(0) for w in windows)
            size = microbatch_rows(windows[0].size(1), rows, dev)
            if any(w.size(0) != min(size, rows - i * size) for i, w in enumerate(windows)):
                raise ValueError("Fragmented SFT microbatch would bypass Hopper batching")
            if trial is not None and (len(windows) != 1 or windows[0].shape != (8, 2048)):
                raise ValueError("CD2 requires one 8 by 2048 training batch per rank")
        if trial is not None and step == start_step:
            _calibrate_sft_update(model, opt, reducer, ctx, mbs, cfg=cfg, trial=trial)
            if bool(allreduce_any_bool_(torch.tensor(
                cfg.stop_deadline_unix is not None and time.time() >= cfg.stop_deadline_unix, device=dev,
            ), ctx).item()):
                stopped_reason = "wall_clock_deadline_reached"
                break
            torch.cuda.synchronize(dev)
            tick = time.perf_counter()
            trial.startup_s = tick - trial.start - trial.excluded_s
        sample_now = step in {0, sched.warmup_steps, sched.cooldown_start_step} or (step + 1) % 50 == 0 or step + 1 in milestone_steps
        sample = UpdateSample(model) if recorder is not None and sample_now else None
        attribution_seconds = 0.0
        res = step_update(
            model, opt, reducer, ctx, mbs, _compute, grad_clip=cfg.grad_clip, params=params, sample=sample,
        )
        if res.skipped_reason == "nonfinite" or (cfg.track_sft and not res.stepped):
            stopped_reason = "nonfinite_update_detected" if res.skipped_reason == "nonfinite" else "empty_sft_update"
            if recorder is not None:
                recorder.failure = stopped_reason
                recorder.persist(stopped_reason)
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
                        "skipped_reason": res.skipped_reason,
                        "global_count": res.global_count,
                        "consumed_tokens": consumed,
                        "scored_tokens": scored,
                        "metrics": res.metrics,
                    },
                )
            last_infer = None
            last_infer_sha = ""
            break
        if cfg.track_sft:
            t_attr = time.perf_counter()
            res.metrics.update(attribution.reduce(ctx, count=res.global_count, loss=res.loss))
            res.metrics["attribution_seconds"] = attribution_seconds + (time.perf_counter() - t_attr)
            if recorder is not None:
                phase = "warmup" if step < sched.warmup_steps else "stable"
                if sched.cooldown_start_step is not None and step >= sched.cooldown_start_step:
                    phase = "cooldown"
                recorder.update(step + 1, res.metrics, phase, opt)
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
                    "segment_id": recorder.segment_id if recorder is not None else "",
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
        if trial is not None:
            torch.cuda.synchronize(dev)
            trial.step_s.append(time.perf_counter() - tick)
            if step == start_step:
                trial.check_trajectory(params, opt)
                barrier(ctx)
        measure = (
            committed_step in milestone_steps or committed_step in {sched.warmup_steps, sched.cooldown_start_step}
            or (trial is not None and committed_step == start_step + TRIAL_STEPS)
        )
        if probes is not None and recorder is not None and measure:
            recorder.validate(committed_step, consumed, scored)
            recorder.add_probe(probes.record(model, committed_step))
            recorder.persist("measured")
        now_t = time.monotonic()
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
        if should_save or (cfg.track_sft and committed_step in milestone_steps):
            started_save = time.perf_counter() if trial is not None else 0.0
            _save_committed(now_t)
            if trial is not None and committed_step == start_step + TRIAL_STEPS:
                trial.boundary_s = time.perf_counter() - started_save
                trial.reload(
                    attempt_dir / f"resume_step_{committed_step:06d}.pt", model, opt,
                    rank=ctx.rank, lineage=cfg.lineage_sha256, parent=cfg.parent_sha256, inputs=cfg.input_sha256,
                )
        if deadline_hit and committed_step < cfg.total_steps:
            stopped_reason = "wall_clock_deadline_reached"
            break

    if recorder is not None:
        recorder.validate(committed_step, consumed, scored)
        if start_step == committed_step and start_step == cfg.total_steps:
            recorder.persist("complete", checkpoint=predecessor, inference=sha256_file(last_infer) if last_infer else "")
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
    replay_microbatch_size: int,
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
    all_groups = [g for part in all_gather_objects(_local_group_rollout_summaries(mbs), ctx) for g in part]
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
                        per_rank_rng_states=restored_rng,
                        runs_root=runs_root,
                        resume_filename=recovery_name,
                    )
                    last_boundary = saved_rec.resume_path
                    last_infer = saved_rec.infer_path
                    last_infer_sha = saved_rec.infer_sha256
                    # Preserve the failed attempt record.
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
