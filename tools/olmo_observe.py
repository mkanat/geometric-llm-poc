"""Fixed-probe OLMo diagnostics. All measurement uses detached weights and disabled dropout."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import torch
lazy from torch import nn

from aro.data.scaling_corpus import sha256_file
from aro.nn_utils import highest_precision_scope
from tools import modal_olmo_pilot as pilot

if TYPE_CHECKING:
    from torch import Tensor


COOLED = "olmo3_718m_b01_7b_ext_v1/step_053400.pt"
COOLED_SHA = "60fe82bf7bb71f7d77c93ea76d2419e1491d5cc1149532e8380928c042773c4a"


def load_cooled() -> nn.Module:
    """Verify and restore the exact B01 7B base model in FP32 for both evaluations."""
    path = Path("/runs") / COOLED
    if sha256_file(path) != COOLED_SHA:
        raise ValueError("Incorrect OLMo 7B checkpoint")
    raw = cast("dict[str, object]", torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    if raw["tokenizer"] != pilot.TOKENIZER or raw["step"] != 53400 or raw["params"] != pilot.PARAMS:
        raise ValueError("OLMo provenance mismatch")
    state = cast("dict[str, Tensor]", raw["model"])
    if any(p.dtype != torch.float32 or not torch.isfinite(p).all() for p in state.values()):
        raise ValueError("Expected finite FP32 weights")
    net = pilot.build_model("sdpa")
    _ = net.load_state_dict(state, strict=True)
    return net.eval().cuda()


def contiguous_log_probs(net: nn.Module, ids: Tensor, positions: Tensor | int) -> Tensor:
    """Causal SDPA on one uninterrupted text per row. Only right padding is permitted."""
    output = cast(
        "_Output",
        net(input_ids=ids, attention_mask={"full_attention": None}, use_cache=False, logits_to_keep=positions),
    )
    if output.logits.dtype != torch.float32:
        raise ValueError("Expected FP32 logits")
    return output.logits.log_softmax(-1)


class _Output(Protocol):
    attentions: tuple[Tensor, ...]
    logits: Tensor


def reference(net: nn.Module, backend: str) -> nn.Module:
    """Make an independent upstream evaluation view sharing the master weight storage."""
    with torch.device("meta"):
        result = pilot.build_model(backend)
    _ = result.load_state_dict(net.state_dict(), strict=True, assign=True)
    for name, buf in net.named_buffers():
        parent, _, attr = name.rpartition(".")
        setattr(result.get_submodule(parent), attr, buf)
    if any(
        x.data_ptr() != result.get_parameter(name).data_ptr()
        for name, x in net.named_parameters(remove_duplicate=False)
    ):
        raise ValueError("Stale evaluation weights")
    return result.eval()


def _heads(layers: tuple[Tensor, ...], pos: Tensor) -> dict[str, object]:
    weights = torch.stack([a[0] for a in layers])
    index = torch.arange(512, device=pos.device)
    distance = index[:, None] - index
    entropy = -(weights * weights.clamp_min(1e-30).log()).sum(-1)
    entropy /= (1 + pos[0]).clamp_min(2).float().log()
    report: dict[str, object] = {}
    for start, end in ((0, 128), (128, 512)):
        active = (pos[0] >= start) & (pos[0] < end)
        if not active.any():
            continue
        cdf = weights.flip(-1).cumsum(-1)
        quantiles = [index - 511 + (cdf < q).sum(-1) for q in (0.5, 0.9)]
        stacked = torch.stack(
            [entropy, weights.diagonal(dim1=-2, dim2=-1), (weights * (distance > 128)).sum(-1), *quantiles], -1
        )
        report[f"{start}_{end}"] = cast("list[object]", stacked[:, :, active].mean(2).cpu().tolist())  # pyright: ignore[reportUnknownMemberType]
    return report


def _readout(logits: Tensor, row: tuple[Tensor, ...], frequencies: Tensor) -> dict[str, object]:  # noqa: PLR0914
    x, y, sizes, _, mask = (a[:1] for a in row)
    keep = sizes > 0
    lp = logits.log_softmax(-1)
    truth = lp.gather(-1, y.unsqueeze(-1))
    top = lp.topk(2, dim=-1)
    foil = torch.where(top.indices[:, :, 0:1] == y.unsqueeze(-1), top.values[:, :, 1:2], top.values[:, :, 0:1])
    pairs = x * 49152 + y
    previous = ((pairs[:, :, None] == pairs[:, None, :]) & mask[:, 0].tril(-1)).any(-1)
    rank = (lp > truth).sum(-1) + 1
    values: dict[str, object] = {
        "accuracy": float((top.indices[:, :, 0] == y)[keep].float().mean()),
        "entropy": float((-(lp.exp() * lp).sum(-1))[keep].mean()),
        "rank": float(rank[keep].float().mean()),
        "margin": float((truth - foil)[keep].mean()),
        "prob_margin": float((truth.exp() - foil.exp())[keep].mean()),
    }
    frequent = frequencies[y] >= 128
    for name, select in (("frequent", frequent), ("rare", ~frequent), ("previous", previous), ("novel", ~previous)):
        selected = keep & select
        count = int(selected.sum())
        if count:
            size = int(sizes[selected].sum())
            total = float(-truth[selected].double().sum())
            values[name] = {
                "count": count,
                "bytes": size,
                "nll": total / count,
                "ppl": math.exp(total / count),
                "bpb": total / (math.log(2) * size),
            }
    return values


@torch.no_grad()
def probe(model: nn.Module, row: tuple[Tensor, ...], frequencies: Tensor) -> dict[str, object]:
    """Compare eager attention to SDPA on the first fixed dev sequence."""
    with (
        torch.random.fork_rng(devices=[torch.cuda.current_device()] if row[0].is_cuda else []),  # pyright: ignore[reportUnknownMemberType]
        highest_precision_scope(),
    ):
        eager = reference(model, "eager")
        x, _, _, pos, mask = (a[:1] for a in row)
        allowed = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf)
        output = cast(
            "_Output",
            eager(input_ids=x, position_ids=pos, attention_mask={"full_attention": allowed}, output_attentions=True),
        )
        sdpa = pilot.logits_for(model, x, pos, mask)
        error = float((output.logits - sdpa).abs().max())
        if not math.isfinite(error):
            raise ValueError("Nonfinite dev probe")
        emb = cast("nn.Embedding", model.get_submodule("model.embed_tokens"))
        norms = emb.weight.square().sum(-1).sqrt()
        common = frequencies >= 128
        return {
            "parity_max": error,
            "parity_pass": error < 0.001,
            "token_norm_common": float(norms[common].mean()),
            "token_norm_rare": float(norms[~common].mean()),
            "source": "dev[:512], raw positions reset at and after EOD, 512 causal",
            "sha256": hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
            "frequency": "dev[:524288] occurrences >=128",
            "readout": _readout(sdpa, row, frequencies),
            "columns": ["normalized_entropy", "self_mass", "over128_mass", "mean_median_distance", "mean_p90_distance"],
            "layers_heads": _heads(output.attentions, pos),
        }


@torch.no_grad()
def conditioning(
    model: nn.Module, before: list[Tensor], norm: float, rate: float, survival: float
) -> dict[str, object]:
    """Compute sampled actual update, Adam and decay L2 norms after a fused AdamW step."""
    groups: dict[str, list[Tensor]] = {}
    for (name, param), old in zip(model.named_parameters(), before, strict=True):
        group = (
            "tied_readout"
            if "embed_tokens" in name
            else "attention"
            if "attn" in name
            else "ffn"
            if "mlp" in name
            else "norm"
        )
        if param.grad is None:
            raise ValueError("Missing gradient")
        decay = 0.1 if param.ndim == 2 and group != "tied_readout" else 0.0
        delta = param - old
        shrink = -rate * decay * old
        groups.setdefault(group, []).append(
            torch.stack([v.square().sum() for v in (old, param.grad, delta, shrink, delta - shrink)])
        )
    result: dict[str, object] = {}
    clip = min(1.0, 1.0 / (norm + 1e-6))
    for name, values in groups.items():
        prev, grad, change, shrinkage, adam = torch.stack(values).sum(0).sqrt().cpu().unbind()
        result[name] = {
            "pre": float(grad) / clip,
            "post": float(grad),
            "update": float(change),
            "relative": float(change / prev),
            "decay": float(shrinkage),
            "adam": float(adam),
        }
    result["clip"] = clip
    result["decay_survival"] = survival
    result["no_decay_survival"] = 1.0
    return result
