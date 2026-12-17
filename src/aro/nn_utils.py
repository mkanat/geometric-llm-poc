"""Strictly typed thin PyTorch helpers with zero Any leakage."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.kernels import (
    StrictFusedAdamW,
    stage2b_kernels_enabled,
    triton_kernels_available,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from torch import Tensor

type PrecisionMode = Literal["fp64", "fp32"]
type OptimizerMode = Literal["adamw", "per_point_rms_adamw"]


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


def _all_cuda_fp32(tensors: Sequence[Tensor]) -> bool:
    return bool(tensors) and all(p.is_cuda and p.dtype == torch.float32 for p in tensors)


def build_adamw(
    params: Iterable[nn.Parameter],
    *,
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 0.05,
    use_fused: bool = True,
) -> torch.optim.AdamW:
    """Construct `StrictFusedAdamW` (opt-in Stage 2b) or strict unfused `AdamW`."""
    param_list = list(params)
    if use_fused and stage2b_kernels_enabled() and _all_cuda_fp32(param_list):  # pragma: no cover
        return StrictFusedAdamW(
            param_list,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            strict_fused=True,
        )
    return torch.optim.AdamW(
        param_list,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        fused=False,
    )


def build_adamw_groups(
    groups: Sequence[dict[str, object]],
    *,
    betas: tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 0.05,
    use_fused: bool = True,
) -> torch.optim.AdamW:
    """Construct multi-group `StrictFusedAdamW` (opt-in Stage 2b) or strict unfused `AdamW`."""
    all_params: list[Tensor] = []
    for grp in groups:
        all_params.extend(cast("Sequence[Tensor]", grp["params"]))
    if use_fused and stage2b_kernels_enabled() and _all_cuda_fp32(all_params):  # pragma: no cover
        return StrictFusedAdamW(
            list(groups),
            betas=betas,
            weight_decay=weight_decay,
            strict_fused=True,
        )
    return torch.optim.AdamW(
        list(groups),
        betas=betas,
        weight_decay=weight_decay,
        fused=False,
    )


def adamw_is_fused(opt: torch.optim.Optimizer) -> bool:
    """Return whether `opt` executes fused CUDA AdamW updates (strict Triton or PyTorch fused)."""
    if isinstance(opt, StrictFusedAdamW):
        return opt.strict_fused_enabled
    return (
        isinstance(opt, torch.optim.AdamW)
        and bool(opt.param_groups)
        and bool(cast("object", opt.param_groups[0].get("fused", False)))
    )


def ensure_adamw_fused_flag(opt: torch.optim.Optimizer, *, expected_fused: bool) -> None:
    """Restore fused flag and align `step` tensor device after `load_state_dict`."""
    if not isinstance(opt, torch.optim.AdamW):
        return
    if isinstance(opt, StrictFusedAdamW):
        opt.strict_fused_enabled = expected_fused and triton_kernels_available()
        for group in opt.param_groups:
            group["fused"] = False
            for param in cast("list[Tensor]", group["params"]):
                st = cast("dict[str, object]", opt.state.get(param, {}))
                step_t = st.get("step")
                if isinstance(step_t, torch.Tensor):
                    st["step"] = step_t.to(device=torch.device("cpu"))
        return
    for group in opt.param_groups:
        group["fused"] = expected_fused
        for param in cast("list[Tensor]", group["params"]):
            st = cast("dict[str, object]", opt.state.get(param, {}))
            step_t = st.get("step")
            if isinstance(step_t, torch.Tensor):
                st["step"] = step_t.to(device=param.device if expected_fused else torch.device("cpu"))


def _per_point_adamw_update(
    p: Tensor,
    grad: Tensor,
    st: dict[str, object],
    hparams: tuple[float, float, float, float, float],
    *,
    per_point_rms: bool,
) -> None:
    lr, beta1, beta2, eps, wd = hparams
    if not st:
        st["step"] = torch.zeros((), dtype=torch.float32)
        st["exp_avg"] = torch.zeros_like(p)
        sq_shape = (*p.shape[:-1], 1) if (per_point_rms and p.ndim >= 2) else p.shape
        st["exp_avg_sq"] = torch.zeros(sq_shape, device=p.device, dtype=p.dtype)
    step_t = cast("Tensor", st["step"])
    _ = step_t.add_(1.0)
    step_n = int(step_t.item())
    exp_avg = cast("Tensor", st["exp_avg"])
    exp_avg_sq = cast("Tensor", st["exp_avg_sq"])
    if wd > 0.0:
        _ = p.mul_(1.0 - lr * wd)
    _ = exp_avg.lerp_(grad, 1.0 - beta1)
    g_sq = (
        grad.square().mean(dim=-1, keepdim=True)
        if (per_point_rms and p.ndim >= 2)
        else grad.square()
    )
    _ = exp_avg_sq.mul_(beta2).add_(g_sq, alpha=1.0 - beta2)
    bc1 = 1.0 - (beta1**step_n)
    bc2 = 1.0 - (beta2**step_n)
    denom = exp_avg_sq.sqrt().div_(math.sqrt(bc2)).add_(eps)
    _ = p.addcdiv_(exp_avg, denom, value=-lr / bc1)


@final
class PerPointRMSAdamW(torch.optim.Optimizer):
    """VectorAdam-inspired O(N)-equivariant per-point RMS AdamW for point-cloud embeddings.

    Any parameter group with `per_point_rms=True` tracks one scalar second moment per geometric
    point `v_{vc} = EMA(mean_d g_{vcd}^2)` instead of per-coordinate `v_{vcd}`, making embedding
    updates strictly `O(N)`-equivariant and cutting embedding second-moment memory by `N`x.
    Non-embedding groups (`per_point_rms=False`) execute standard decoupled AdamW updates.
    """

    def __init__(
        self,
        params: Sequence[dict[str, object]],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
    ) -> None:
        """Initialize `PerPointRMSAdamW` from parameter groups."""
        defaults: dict[str, object] = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "per_point_rms": False,
        }
        super().__init__(list(params), defaults)

    @torch.no_grad()
    @override
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Apply one decoupled O(N)-equivariant per-point RMS AdamW step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = cast("tuple[float, float]", group["betas"])
            hparams = (
                float(cast("float", group["lr"])),
                float(beta1),
                float(beta2),
                float(cast("float", group["eps"])),
                float(cast("float", group["weight_decay"])),
            )
            per_point = bool(cast("object", group.get("per_point_rms", False)))
            for p in cast("list[Tensor]", group["params"]):
                if p.grad is None:
                    continue
                _per_point_adamw_update(
                    p,
                    p.grad,
                    cast("dict[str, object]", self.state[p]),
                    hparams,
                    per_point_rms=per_point,
                )
        return loss


@dataclass(frozen=True, slots=True)
class ModelOptimizerConfig:
    """Hyperparameters for `build_model_optimizer`."""

    optimizer_mode: OptimizerMode = "adamw"
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.05
    emb_weight_decay: float | None = None
    use_fused: bool = True


def build_model_optimizer(
    model: nn.Module,
    cfg: ModelOptimizerConfig | None = None,
) -> torch.optim.Optimizer:
    """Build standard fused AdamW or `PerPointRMSAdamW` with optional separate embedding decay."""
    oc = ModelOptimizerConfig() if cfg is None else cfg
    emb_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "token_emb":
            emb_params.append(p)
        else:
            other_params.append(p)
    emb_wd = oc.weight_decay if oc.emb_weight_decay is None else oc.emb_weight_decay
    if oc.optimizer_mode == "adamw":
        if oc.emb_weight_decay is None or not emb_params:
            return build_adamw(
                emb_params + other_params,
                lr=oc.lr,
                betas=oc.betas,
                weight_decay=oc.weight_decay,
                use_fused=oc.use_fused,
            )
        groups: list[dict[str, object]] = [
            {"params": emb_params, "lr": oc.lr, "weight_decay": emb_wd},
        ]
        if other_params:
            groups.append({"params": other_params, "lr": oc.lr, "weight_decay": oc.weight_decay})
        return build_adamw_groups(
            groups, betas=oc.betas, weight_decay=oc.weight_decay, use_fused=oc.use_fused
        )
    rms_groups: list[dict[str, object]] = []
    if emb_params:
        rms_groups.append(
            {"params": emb_params, "lr": oc.lr, "weight_decay": emb_wd, "per_point_rms": True}
        )
    if other_params:
        rms_groups.append(
            {
                "params": other_params,
                "lr": oc.lr,
                "weight_decay": oc.weight_decay,
                "per_point_rms": False,
            }
        )
    return PerPointRMSAdamW(rms_groups, lr=oc.lr, betas=oc.betas, weight_decay=oc.weight_decay)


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
