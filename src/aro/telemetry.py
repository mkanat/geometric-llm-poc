"""Exact-target bits-per-byte (BPB) accounting and uncapped perplexity for LM evaluation.

Refuses exact-BPB labels without scored UTF-8 byte sums (falling back to an explicit
split-ratio estimate or `inapplicable`) and reports uncapped `ppl = math.exp(mean_nll)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

type ModelKind = Literal["aro", "gpt"]
type BpbAccountingKind = Literal[
    "exact_target_bytes", "split_ratio_estimate", "inapplicable"
]


def _tensor_int_list(t: Tensor) -> list[int]:
    flat = t.detach().cpu().reshape(-1)
    return [int(flat[i].item()) for i in range(flat.numel())]


@dataclass(frozen=True, slots=True)
class ExactBpbAccounting:
    """Scored-target LM accounting explicitly distinguishing exact vs. estimated BPB."""

    scored_targets: int
    scored_utf8_bytes: int | None
    sum_nll: float
    mean_nll: float
    ppl: float
    bpb: float | None
    bpb_kind: BpbAccountingKind
    num_docs: int | None = None


def uncapped_ppl(mean_nll: float) -> float:
    """Return exact uncapped `math.exp(mean_nll)` (`inf` only on true float overflow)."""
    if not math.isfinite(mean_nll):
        return float("inf")
    try:
        return math.exp(mean_nll)
    except OverflowError:
        return float("inf")


def build_bpb_accounting(
    sum_nll: float,
    scored_targets: int,
    *,
    scored_utf8_bytes: int | None = None,
    split_ratio: tuple[int, int] | None = None,
    num_docs: int | None = None,
) -> ExactBpbAccounting:
    """Construct `ExactBpbAccounting`, refusing exact-BPB labels without scored UTF-8 bytes.

    Pass `split_ratio=(split_tokens, split_utf8_bytes)` only when whole-split estimation is needed.
    """
    if scored_targets <= 0:
        raise ValueError(f"scored_targets must be positive, got {scored_targets}")
    if not math.isfinite(sum_nll) or sum_nll < 0.0:
        raise ValueError(f"sum_nll must be finite and non-negative, got {sum_nll}")
    mean_nll = sum_nll / float(scored_targets)
    ppl = uncapped_ppl(mean_nll)

    if scored_utf8_bytes is not None:
        if scored_utf8_bytes <= 0:
            raise ValueError(
                f"scored_utf8_bytes must be positive, got {scored_utf8_bytes}"
            )
        bpb = sum_nll / (math.log(2.0) * float(scored_utf8_bytes))
        return ExactBpbAccounting(
            scored_targets=scored_targets,
            scored_utf8_bytes=scored_utf8_bytes,
            sum_nll=sum_nll,
            mean_nll=mean_nll,
            ppl=ppl,
            bpb=bpb,
            bpb_kind="exact_target_bytes",
            num_docs=num_docs,
        )

    if split_ratio is not None:
        split_tokens, split_utf8_bytes = split_ratio
        if split_tokens <= 0 or split_utf8_bytes <= 0:
            raise ValueError(
                f"split_tokens and split_utf8_bytes must be positive, got {split_tokens}, {split_utf8_bytes}"
            )
        bpb = (mean_nll * float(split_tokens)) / (
            math.log(2.0) * float(split_utf8_bytes)
        )
        return ExactBpbAccounting(
            scored_targets=scored_targets,
            scored_utf8_bytes=None,
            sum_nll=sum_nll,
            mean_nll=mean_nll,
            ppl=ppl,
            bpb=bpb,
            bpb_kind="split_ratio_estimate",
            num_docs=num_docs,
        )

    return ExactBpbAccounting(
        scored_targets=scored_targets,
        scored_utf8_bytes=None,
        sum_nll=sum_nll,
        mean_nll=mean_nll,
        ppl=ppl,
        bpb=None,
        bpb_kind="inapplicable",
        num_docs=num_docs,
    )


def exact_target_utf8_bytes(
    target_ids: Sequence[int] | Tensor,
    token_byte_lengths: Sequence[int],
) -> int:
    """Sum exact UTF-8 byte lengths across scored `target_ids`."""
    ids_iter = (
        (int(v) for v in _tensor_int_list(target_ids))
        if isinstance(target_ids, torch.Tensor)
        else (int(v) for v in target_ids)
    )
    total = 0
    v_len = len(token_byte_lengths)
    for tid in ids_iter:
        if tid < 0 or tid >= v_len:
            raise ValueError(f"target token id {tid} out of range [0, {v_len})")
        total += int(token_byte_lengths[tid])
    return total
