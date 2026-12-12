"""Strictly typed thin PyTorch helpers with zero Any leakage."""

from __future__ import annotations

from typing import TYPE_CHECKING, final, override

import torch
from torch import nn
from torch.nn import functional as fn

if TYPE_CHECKING:
    from torch import Tensor


@final
class TypedLinear(nn.Linear):
    """Linear layer exposing a strictly typed `apply` method returning `Tensor`."""

    @override
    def forward(self, input: Tensor) -> Tensor:
        """Apply linear transformation to `input`."""
        return fn.linear(input, self.weight, self.bias)


@final
class TypedRMSNorm(nn.RMSNorm):
    """RMSNorm exposing a strictly typed `forward` method returning `Tensor`."""

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Apply RMS normalization to `x` using fused dtype-matched weight."""
        return fn.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


def seed_all(seed: int) -> None:
    """Seed PyTorch's default CPU generator deterministically."""
    _ = torch.default_generator.manual_seed(seed)


def backward_loss(loss: Tensor) -> None:
    """Run reverse-mode differentiation on a scalar loss tensor."""
    torch.autograd.backward(loss)


def step_optimizer(opt: torch.optim.Optimizer) -> None:
    """Perform one optimization step on `opt`."""
    _ = opt.step()


def sample_next_token(
    next_logits: Tensor,
    *,
    temperature: float = 0.8,
    top_k: int = 40,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample `(B, 1)` next token IDs from `(B, V)` logits."""
    if temperature <= 0.0:
        return next_logits.argmax(dim=-1, keepdim=True)
    scaled = next_logits / temperature
    if top_k > 0:
        k = min(top_k, scaled.shape[-1])
        top_vals = torch.topk(scaled, k=k, dim=-1).values
        cutoff = top_vals[:, -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    probs = fn.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def sample_from_probs(
    probs: Tensor,
    *,
    greedy: bool = False,
    top_k: int = 40,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample `(B, 1)` next token IDs directly from normalized probabilities (zero `exp`/`log`)."""
    if greedy:
        return probs.argmax(dim=-1, keepdim=True)
    filtered = probs
    if top_k > 0:
        k = min(top_k, probs.shape[-1])
        top_vals = torch.topk(probs, k=k, dim=-1).values
        cutoff = top_vals[:, -1:].expand_as(probs)
        filtered = probs.masked_fill(probs < cutoff, 0.0)
        filtered = filtered.div(filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12))
    return torch.multinomial(filtered, num_samples=1, generator=generator)
