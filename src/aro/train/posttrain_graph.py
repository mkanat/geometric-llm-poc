"""Strict FP32 fixed-shape SFT forward and accumulating backward for the reviewed CD2 recipe."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast, final

import torch

from aro.kernels import fast_hopper_enabled
from aro.nn_utils import backward_loss
from aro.train.posttrain_losses import LossTerms

if TYPE_CHECKING:
    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_observability import DomainLoss


def fixed_action_nll(
    model: AROLanguageModel, x: Tensor, y: Tensor, mask: Tensor, *, chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Compute the unnormalized shifted action loss without data-dependent GPU shapes."""
    if x.shape != y.shape or mask.shape != x.shape or mask.dtype != torch.bool or x.ndim != 2:
        raise ValueError("Expected matching fixed-shape input, target and boolean action mask")
    # Compiling the tiled attention path disables its eager tile checkpoints.
    # Put the checkpoint outside each compiled layer instead.
    nll = model.forward_token_nll(x, y, max_chunk_tokens=chunk_size, checkpoint_compiled_layers=True)
    return nll.masked_fill(~mask, 0.0).sum(), nll


@final
class FixedActionGraph:
    """Capture an accumulation only. Clear persistent gradients once outside each complete update."""

    def __init__(
        self, model: AROLanguageModel, opt: torch.optim.Optimizer, example: object, *, chunk_size: int,
    ) -> None:
        """Warm and verify the actual masked loss and every trainable gradient before using the graph."""
        x, y, mask, _ = cast("tuple[Tensor, Tensor, Tensor, Tensor]", example)
        dev = model.token_emb.device
        if dev.type != "cuda" or not model.training or fast_hopper_enabled() or torch.is_autocast_enabled("cuda"):
            raise ValueError("SFT replay requires strict CUDA training mode")
        if (
            torch.get_float32_matmul_precision() != "highest" or torch.backends.cuda.matmul.allow_tf32
            or not torch.are_deterministic_algorithms_enabled() or model.cfg.readout_gap_version != 2
        ):
            raise ValueError("SFT replay requires deterministic IEEE FP32 and readout version 2")
        if x.shape != (1, 2048) or y.shape != x.shape or mask.shape != x.shape or mask.dtype != torch.bool:
            raise ValueError("CD2 replay requires one 2048-position microbatch")
        self.model: AROLanguageModel = model
        self.opt: torch.optim.Optimizer = opt
        self.chunk_size: int = chunk_size
        self.x: Tensor = x.to(dev).contiguous().clone()
        self.y: Tensor = y.to(dev).contiguous().clone()
        self.mask: Tensor = mask.to(dev).contiguous().clone()
        self.trial_scores: list[Tensor] | None = None
        self.operands: dict[str, int] = {}
        self.attribution_seconds: float = 0.0
        params = [p for p in model.parameters() if p.requires_grad]
        if any(p.dtype != torch.float32 for p in params):
            raise ValueError("Expected FP32 master parameters")

        side = torch.cuda.Stream(device=dev)
        current = torch.cuda.current_stream(device=dev)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            opt.zero_grad(set_to_none=True)
            _ = self._run()
            opt.zero_grad(set_to_none=False)
            with torch.autograd.graph.saved_tensors_hooks(self._check_saved, _unpack):
                _ = self._run()
            opt.zero_grad(set_to_none=False)
            _ = self._run()
        current.wait_stream(side)
        if not self.operands.get("torch.float32"):
            raise ValueError("Missing SFT operand evidence")
        self.attached: list[tuple[Tensor, Tensor, int, int]] = []
        for p in params:
            if p.grad is None or p.grad.dtype != torch.float32:
                raise ValueError("Missing or low-precision SFT gradient at capture")
            self.attached.append((p, p.grad, p.data_ptr(), p.grad.data_ptr()))
        self._capture_verified()

    def _check_saved(self, t: Tensor) -> Tensor:
        if t.is_floating_point():
            key = str(t.dtype)
            self.operands[key] = self.operands.get(key, 0) + t.numel()
            if t.dtype != torch.float32:
                raise ValueError(f"Unexpected saved autograd operand {key}")
        return t.detach()

    def _run(self) -> tuple[Tensor, Tensor]:
        loss, nll = fixed_action_nll(self.model, self.x, self.y, self.mask, chunk_size=self.chunk_size)
        backward_loss(loss)
        return loss.detach(), nll.detach()

    def begin(self, opt: torch.optim.Optimizer) -> None:
        """Reject detached storage. Never reset accumulators between replays in one update."""
        if self.opt is not opt or not self.model.training:
            raise ValueError("SFT capture optimizer or model mode changed")
        for p, grad, p_addr, grad_addr in self.attached:
            if p.grad is not grad or p.data_ptr() != p_addr or grad.data_ptr() != grad_addr:
                raise ValueError("SFT capture parameter or gradient storage changed")
        opt.zero_grad(set_to_none=False)
        self.attribution_seconds = 0.0

    def _capture_verified(self) -> None:
        # Get reference results first. The graph retains a private pool for its activation
        # storage, so a direct backward after capture could require two activation sets.
        original = self.mask.clone()
        alternate = original.roll(1, dims=1)
        if torch.equal(alternate, original):
            alternate = ~original
        self.begin(self.opt)
        l1, v1 = self._run()
        _ = self.mask.copy_(alternate)
        l2, v2 = self._run()
        expected = [g.clone() for _, g, _, _ in self.attached]
        _ = self.mask.copy_(original)
        self.begin(self.opt)
        self.graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.loss, self.nll = self._run()
        self.begin(self.opt)
        for mask, loss, values in ((original, l1, v1), (alternate, l2, v2)):
            _ = self.mask.copy_(mask)
            self.graph.replay()
            if not torch.equal(loss, self.loss) or not torch.equal(values, self.nll):
                raise ValueError("CUDA graph and direct forward differ")
        if any(not torch.equal(g, ref) for (_, g, _, _), ref in zip(self.attached, expected, strict=True)):
            raise ValueError("CUDA graph and direct accumulated gradients differ")
        _ = self.mask.copy_(original)
        self.begin(self.opt)

    def evidence(self) -> dict[str, object]:
        """Report the tested precision, graph shape and accumulation contract."""
        return {
            "operand_elements": self.operands, "microbatch_shape": list(self.x.shape),
            "gradient_buffers": len(self.attached), "chunk_size": self.chunk_size,
            "direct_vs_replay_exact": True, "consecutive_replays": 2,
            "zero_grad": "once_before_accumulation", "checkpoint_compiled_layers": True,
        }

    def accumulate(self, mb: object, attribution: DomainLoss | None) -> LossTerms:
        """Replay the gradient sum, reading selected log probabilities before the next replay."""
        x, y, mask, domains = cast("tuple[Tensor, Tensor, Tensor, Tensor]", mb)
        for source, dest in ((x, self.x), (y, self.y), (mask, self.mask)):
            if source.shape != dest.shape or source.dtype != dest.dtype:
                raise ValueError("Changed shape or dtype in SFT graph replay")
            _ = dest.copy_(source)
        self.graph.replay()
        n = int(mask.sum().item())
        if self.trial_scores is not None:
            self.trial_scores.append(-self.nll[self.mask])
        if attribution is not None:
            started = time.perf_counter()
            attribution.add(-self.nll[self.mask], domains)
            self.attribution_seconds += time.perf_counter() - started
        numerator = self.loss.clone()
        return LossTerms(
            numerator=numerator, count=numerator.new_tensor(float(n)), has_signal=n > 0,
            metrics={"nll_sum": float(numerator.item()), "scored_tokens": float(n), "consumed_tokens": float(x.numel())},
        )


def _unpack(tensor: object) -> Tensor:
    return cast("Tensor", tensor)
