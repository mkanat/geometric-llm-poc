"""Strictly typed thin PyTorch helpers with zero Any leakage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, final, override

import torch
from torch import nn
from torch.nn import functional as fn

if TYPE_CHECKING:
    from torch import Tensor

type PrecisionMode = Literal["fp64", "fp32"]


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


def resolve_precision_dtype(precision: PrecisionMode) -> torch.dtype:
    """Map `'fp64'` / `'fp32'` to the corresponding IEEE PyTorch floating-point dtype."""
    return torch.float64 if precision == "fp64" else torch.float32


def configure_highest_precision() -> None:
    """Disable TF32 and lower-precision matmul shortcuts across CPU and CUDA backends."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve `'auto'` to CUDA when available (else CPU), or parse an explicit device string."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def module_device(module: nn.Module) -> torch.device:
    """Return the device of `module`'s first parameter (defaulting to CPU if parameterless)."""
    first = next(module.parameters(), None)
    return first.device if first is not None else torch.device("cpu")


def configure_cpu_threads(device: torch.device, num_threads: int) -> None:
    """Apply `torch.set_num_threads(num_threads)` only when executing on CPU."""
    if device.type == "cpu":
        torch.set_num_threads(num_threads)


def seed_all(seed: int) -> None:
    """Seed PyTorch's CPU (and CUDA, when available) generators deterministically."""
    _ = torch.default_generator.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
