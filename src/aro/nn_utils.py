"""Strictly typed thin PyTorch helpers with zero Any leakage."""

from __future__ import annotations

import copy
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro._triton_ops import launch_hopper_muon_pack
from aro.kernels import fast_hopper_enabled, triton_kernels_available

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    from torch import Tensor

type PrecisionMode = Literal["fp64", "fp32"]
type OptimizerMode = Literal["adamw", "per_point_rms_adamw", "muon_adamw"]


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
        # Scalar residual storage may be BF16. Keep the FP32 epsilon, gain and reduction.
        if x.dtype == torch.bfloat16 and fast_hopper_enabled():
            x = x.float()
        return fn.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


def resolve_precision_dtype(precision: PrecisionMode) -> torch.dtype:
    """Map `'fp64'` / `'fp32'` to the corresponding IEEE PyTorch floating-point dtype."""
    return torch.float64 if precision == "fp64" else torch.float32


def configure_highest_precision() -> None:
    """Disable TF32 and lower-precision matmul shortcuts across CPU and CUDA backends."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@contextmanager
def highest_precision_scope(*, enabled: bool = True) -> Generator[None]:
    """Apply `configure_highest_precision` when `enabled`; restore all matmul precision flags on exit.

    Restores `torch.get_float32_matmul_precision()`, CUDA/cuDNN TF32, and the CUDA BF16
    reduced-precision reduction flag, so callers never leak process-wide backend state.
    """
    matmul = torch.backends.cuda.matmul
    saved = (
        torch.get_float32_matmul_precision(),
        matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        matmul.allow_bf16_reduced_precision_reduction,
    )
    try:
        if enabled:
            configure_highest_precision()
        yield
    finally:
        torch.set_float32_matmul_precision(saved[0])
        matmul.allow_tf32 = saved[1]
        torch.backends.cudnn.allow_tf32 = saved[2]
        matmul.allow_bf16_reduced_precision_reduction = saved[3]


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


@contextmanager
def cpu_threads_scope(device: torch.device, num_threads: int) -> Generator[None]:
    """Temporarily set `torch.set_num_threads(num_threads)` on CPU and restore on exit."""
    if device.type != "cpu":
        yield
        return
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        yield
    finally:
        torch.set_num_threads(prev_threads)


def reset_peak_vram(dev: torch.device) -> str:
    """Reset CUDA peak memory stats on `dev` and return its device name (`'cpu'` on CPU)."""
    if dev.type != "cuda":
        return "cpu"
    torch.cuda.reset_peak_memory_stats(dev)
    return str(torch.cuda.get_device_name(dev))


def peak_vram_mib(dev: torch.device) -> float:
    """Synchronize `dev` and return peak allocated/reserved CUDA VRAM in MiB (0.0 on CPU)."""
    if dev.type != "cuda":
        return 0.0
    torch.cuda.synchronize(dev)
    peak_bytes = max(torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev))
    return float(peak_bytes) / (1024.0 * 1024.0)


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


def clip_and_step_optimizer(
    opt: torch.optim.Optimizer,
    params: Sequence[Tensor],
    max_norm: float,
) -> Tensor:
    """Clip gradient L2 norm of `params` to `max_norm`, step `opt`, and return the pre-clip norm."""
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm).detach()
    step_optimizer(opt)
    return total_norm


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
    """Construct native fused AdamW (`fast_hopper_mode` CUDA FP32) or strict unfused `AdamW`."""
    return build_adamw_groups(
        [{"params": list(params), "lr": lr}],
        betas=betas,
        weight_decay=weight_decay,
        use_fused=use_fused,
    )


def build_adamw_groups(
    groups: Sequence[dict[str, object]],
    *,
    betas: tuple[float, float] = (0.9, 0.999),
    weight_decay: float = 0.05,
    use_fused: bool = True,
) -> torch.optim.AdamW:
    """Construct multi-group native fused AdamW (`fast_hopper_mode`) or strict unfused `AdamW`."""
    all_params: list[Tensor] = []
    for grp in groups:
        all_params.extend(cast("Sequence[Tensor]", grp["params"]))
    if use_fused and fast_hopper_enabled() and _all_cuda_fp32(all_params):
        return torch.optim.AdamW(
            list(groups), betas=betas, weight_decay=weight_decay, fused=True, capturable=True
        )
    return torch.optim.AdamW(list(groups), betas=betas, weight_decay=weight_decay, fused=False)


def adamw_is_fused(opt: torch.optim.Optimizer) -> bool:
    """Return whether `opt` executes PyTorch's fused CUDA AdamW updates."""
    if isinstance(opt, HybridMuonAdamW):
        return opt.adamw is not None and adamw_is_fused(opt.adamw)
    return (
        isinstance(opt, torch.optim.AdamW)
        and bool(opt.param_groups)
        and bool(cast("object", opt.param_groups[0].get("fused", False)))
    )


def ensure_adamw_fused_flag(opt: torch.optim.Optimizer, *, expected_fused: bool) -> None:
    """Restore fused flag and align `step` tensor device after `load_state_dict`."""
    if isinstance(opt, HybridMuonAdamW):
        if opt.adamw is not None:
            ensure_adamw_fused_flag(opt.adamw, expected_fused=expected_fused)
        return
    if not isinstance(opt, torch.optim.AdamW):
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


_GPT_HIDDEN_MATRIX = re.compile(r"layers\.\d+\.(w_qkv|w_o|w12|w3)\.weight")


def is_muon_eligible_param(name: str, param: Tensor) -> bool:
    """Return whether `param` is a 2D hidden body matrix eligible for `torch.optim.Muon`.

    Eligible: ARO scalar-branch matrices and GPT attention/MLP projections. Embeddings, the
    (tied) LM head, norms, and ARO point-space parameters stay on AdamW.
    """
    if param.ndim != 2 or not name.startswith("layers."):
        return False
    return ".scalar_branch." in name or _GPT_HIDDEN_MATRIX.fullmatch(name) is not None


def _batched_newton_schulz(x: Tensor, norm: Tensor, group: dict[str, object]) -> Tensor:
    """Apply PyTorch Muon's quintic polynomial independently to each matrix."""
    a, b, c = cast("tuple[float, float, float]", group["ns_coefficients"])
    tall = x.size(1) > x.size(2)
    if tall:
        x = x.transpose(1, 2)
    x /= norm.clamp_min(cast("float", group["eps"])).bfloat16()
    for _ in range(cast("int", group["ns_steps"])):
        gram = torch.bmm(x, x.transpose(1, 2))
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    return x.transpose(1, 2) if tall else x


def _batched_muon_step(muon: torch.optim.Optimizer) -> None:
    """Keep standard per-parameter checkpoint state and batch only live gradients."""
    for group in muon.param_groups:
        buckets: dict[tuple[torch.device, torch.Size], list[Tensor]] = {}
        for param in cast("list[Tensor]", group["params"]):
            if param.grad is not None:
                buckets.setdefault((param.device, param.shape), []).append(param)
        momentum = cast("float", group["momentum"])
        lr = cast("float", group["lr"])
        decay = 1.0 - lr * cast("float", group["weight_decay"])
        for (_, shape), params in buckets.items():
            grads = [cast("Tensor", p.grad) for p in params]
            buffers: list[Tensor] = []
            for p in params:
                state = cast("dict[str, Tensor]", muon.state[p])
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buffers.append(state["momentum_buffer"])
            if (
                grads[0].is_cuda and triton_kernels_available() and grads[0].numel() >= 65536
                and all(t.is_contiguous() and t.dtype == torch.float32 for t in (*grads, *buffers))
            ):
                packed, norm = launch_hopper_muon_pack(
                    grads, buffers, momentum, nesterov=cast("bool", group["nesterov"]),
                )
            else:
                _ = torch._foreach_lerp_(buffers, grads, 1.0 - momentum)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                updates = torch._foreach_lerp(grads, buffers, momentum) if group["nesterov"] else buffers  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                packed = torch.stack(updates).bfloat16()
                norm = packed.float().square().sum(dim=(1, 2), keepdim=True).sqrt()
            delta = _batched_newton_schulz(packed, norm, group)
            adjusted_lr = lr * 0.2 * math.sqrt(max(shape))
            _ = torch._foreach_mul_(params, decay)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            _ = torch._foreach_add_(params, delta.unbind(), alpha=-adjusted_lr)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]


@final
class HybridMuonAdamW(torch.optim.Optimizer):
    """Hybrid SOTA optimizer: official `torch.optim.Muon` on 2D hidden scalar weights + `AdamW` on rest.

    Uses Moonshot's `adjust_lr_fn="match_rms_adamw"` so Muon directly reuses AdamW LR/WD schedules,
    while sharing live `param_groups` dict references so external LR schedulers work transparently.
    """

    batched_muon: bool
    muon: torch.optim.Optimizer | None
    adamw: torch.optim.AdamW | None

    def __init__(  # noqa: PLR0913
        self,
        muon_groups: Sequence[dict[str, object]],
        adamw_groups: Sequence[dict[str, object]],
        *,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_adjust_lr_fn: str = "match_rms_adamw",
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_weight_decay: float = 0.05,
        use_fused_adamw: bool = True,
    ) -> None:
        """Initialize paired `torch.optim.Muon` and `AdamW` sub-optimizers."""
        muon_ctor = cast("Callable[..., torch.optim.Optimizer]", getattr(torch.optim, "Muon"))  # noqa: B009
        nonempty_muon = [g for g in muon_groups if cast("Sequence[Tensor]", g["params"])]
        nonempty_adam = [g for g in adamw_groups if cast("Sequence[Tensor]", g["params"])]
        self.batched_muon = fast_hopper_enabled()
        self.muon = (
            muon_ctor(
                nonempty_muon,
                momentum=muon_momentum,
                nesterov=muon_nesterov,
                ns_steps=muon_ns_steps,
                adjust_lr_fn=muon_adjust_lr_fn,
            )
            if nonempty_muon
            else None
        )
        self.adamw = (
            build_adamw_groups(
                nonempty_adam,
                betas=adamw_betas,
                weight_decay=adamw_weight_decay,
                use_fused=use_fused_adamw,
            )
            if nonempty_adam
            else None
        )
        super().__init__([torch.empty(0)], {})
        # Share the exact sub-optimizer param_group dicts so external LR updates propagate live.
        self.param_groups = []
        if self.muon is not None:
            self.param_groups.extend(self.muon.param_groups)
        if self.adamw is not None:
            self.param_groups.extend(self.adamw.param_groups)

    @override
    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero gradients across both Muon and AdamW sub-optimizers."""
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    @override
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Execute one paired Muon + AdamW update step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.muon is not None:
            if self.batched_muon and all(
                group["adjust_lr_fn"] == "match_rms_adamw"
                and all(p.dtype == torch.float32 for p in cast("list[Tensor]", group["params"]))
                for group in self.muon.param_groups
            ):
                _batched_muon_step(self.muon)
            else:
                step_optimizer(self.muon)
        if self.adamw is not None:
            step_optimizer(self.adamw)
        return loss

    @override
    def state_dict(self) -> dict[str, object]:
        """Serialize both Muon and AdamW sub-optimizer states."""
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    @override
    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        """Restore both Muon and AdamW sub-optimizer states atomically with rollback on failure."""
        muon_sd = state_dict.get("muon")
        adamw_sd = state_dict.get("adamw")
        if self.muon is not None and not isinstance(muon_sd, dict):
            raise ValueError("Missing or invalid 'muon' state_dict section for HybridMuonAdamW")
        if self.adamw is not None and not isinstance(adamw_sd, dict):
            raise ValueError("Missing or invalid 'adamw' state_dict section for HybridMuonAdamW")
        prev_muon = copy.deepcopy(self.muon.state_dict()) if self.muon is not None else None
        prev_adamw = copy.deepcopy(self.adamw.state_dict()) if self.adamw is not None else None
        try:
            if self.muon is not None:
                self.muon.load_state_dict(cast("dict[str, object]", muon_sd))
            if self.adamw is not None:
                self.adamw.load_state_dict(cast("dict[str, object]", adamw_sd))
        except Exception:
            if self.muon is not None and prev_muon is not None:
                self.muon.load_state_dict(prev_muon)
            if self.adamw is not None and prev_adamw is not None:
                self.adamw.load_state_dict(prev_adamw)
            raise
        finally:
            self.param_groups = []
            if self.muon is not None:
                self.param_groups.extend(self.muon.param_groups)
            if self.adamw is not None:
                self.param_groups.extend(self.adamw.param_groups)


@dataclass(frozen=True, slots=True)
class ModelOptimizerConfig:
    """Hyperparameters for `build_model_optimizer`."""

    optimizer_mode: OptimizerMode = "adamw"
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.05
    emb_weight_decay: float | None = None
    muon_momentum: float = 0.95
    muon_weight_decay: float | None = None
    use_fused: bool = True


def _build_muon_adamw_optimizer(
    emb_params: list[nn.Parameter],
    muon_params: list[nn.Parameter],
    other_params: list[nn.Parameter],
    oc: ModelOptimizerConfig,
    emb_wd: float,
) -> HybridMuonAdamW:
    muon_wd = oc.weight_decay if oc.muon_weight_decay is None else oc.muon_weight_decay
    muon_groups: list[dict[str, object]] = (
        [{"params": muon_params, "lr": oc.lr, "weight_decay": muon_wd}] if muon_params else []
    )
    adam_groups: list[dict[str, object]] = []
    if emb_params:
        adam_groups.append({"params": emb_params, "lr": oc.lr, "weight_decay": emb_wd})
    if other_params:
        adam_groups.append({"params": other_params, "lr": oc.lr, "weight_decay": oc.weight_decay})
    return HybridMuonAdamW(
        muon_groups,
        adam_groups,
        muon_momentum=oc.muon_momentum,
        adamw_betas=oc.betas,
        adamw_weight_decay=oc.weight_decay,
        use_fused_adamw=oc.use_fused,
    )


def build_model_optimizer(
    model: nn.Module,
    cfg: ModelOptimizerConfig | None = None,
) -> torch.optim.Optimizer:
    """Build standard fused AdamW, `HybridMuonAdamW`, or `PerPointRMSAdamW`."""
    oc = ModelOptimizerConfig() if cfg is None else cfg
    emb_params: list[nn.Parameter] = []
    muon_params: list[nn.Parameter] = []
    other_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name == "token_emb":
            emb_params.append(p)
        elif oc.optimizer_mode == "muon_adamw" and is_muon_eligible_param(name, p):
            muon_params.append(p)
        else:
            other_params.append(p)
    emb_wd = oc.weight_decay if oc.emb_weight_decay is None else oc.emb_weight_decay
    if oc.optimizer_mode == "muon_adamw":
        if not muon_params:
            raise ValueError("optimizer_mode='muon_adamw' found no Muon-eligible parameters")
        return _build_muon_adamw_optimizer(emb_params, muon_params, other_params, oc, emb_wd)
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


def _mask_below_top_k(scores: Tensor, top_k: int, fill: float) -> Tensor:
    """Set every `(B, V)` score below the row's `top_k`-th largest to `fill` (no-op when `top_k <= 0`)."""
    if top_k <= 0:
        return scores
    cutoff = torch.topk(scores, k=min(top_k, scores.shape[-1]), dim=-1).values[:, -1:]
    return scores.masked_fill(scores < cutoff, fill)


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
    scaled = _mask_below_top_k(next_logits / temperature, top_k, float("-inf"))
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
    filtered = _mask_below_top_k(probs, top_k, 0.0)
    if top_k > 0:
        filtered = filtered.div(filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12))
    return torch.multinomial(filtered, num_samples=1, generator=generator)
