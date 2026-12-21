"""Single-container multi-GPU data-parallel primitives for ARO training.

Preserves existing compiled layers, Triton kernels, `packed_qkv_for_capture`, and
`CudaGraphStepRunner` fixed gradient addresses by performing explicit coalesced FP32
all-reduce over persistent scratch buckets outside captured CUDA Graphs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from aro.nn_utils import HybridMuonAdamW

DEFAULT_BUCKET_BYTES = 64 * 1024 * 1024  # 64 MiB FP32 buckets


@dataclass(frozen=True, slots=True)
class DistributedContext:
    """Rank geometry for single-process (`world_size=1`) or `torchrun` (`world_size>1`) runs."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    def __post_init__(self) -> None:
        """Validate rank geometry."""
        if self.world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {self.world_size}")
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank={self.rank} outside [0, {self.world_size})")
        if self.local_rank < 0:
            raise ValueError(f"local_rank must be >= 0, got {self.local_rank}")

    @property
    def is_distributed(self) -> bool:
        """Whether execution spans multiple ranks."""
        return self.world_size > 1

    @property
    def is_primary(self) -> bool:
        """Whether this rank owns checkpoints, telemetry, and artifact writes."""
        return self.rank == 0


def parse_modal_gpu_count(gpu: str) -> int:
    """Parse GPU count from a Modal GPU specifier (e.g. `'H100!'` -> 1, `'H100!:4'` -> 4)."""
    spec = gpu.strip()
    if ":" not in spec:
        return 1
    _, count_str = spec.rsplit(":", 1)
    count = int(count_str)
    if count < 1:
        raise ValueError(f"Invalid GPU count in {gpu!r}; expected >= 1")
    return count


def barrier(ctx: DistributedContext) -> None:
    """Synchronize all ranks when distributed."""
    if ctx.is_distributed:
        _ = dist.barrier()


def broadcast_module_params(module: torch.nn.Module, ctx: DistributedContext) -> None:
    """Broadcast parameters and buffers from rank 0 so every rank starts bit-identical."""
    if not ctx.is_distributed:
        return
    with torch.no_grad():
        for param in module.parameters():
            _ = dist.broadcast(param.data, src=0)
        for buf in module.buffers():
            _ = dist.broadcast(buf.data, src=0)


def allreduce_sum_tensor_(tensor: Tensor, ctx: DistributedContext) -> Tensor:
    """Sum a tensor across ranks in place and return it."""
    if ctx.is_distributed:
        _ = dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def allreduce_any_bool_(flag: Tensor, ctx: DistributedContext) -> Tensor:
    """Logical OR of a scalar boolean tensor across ranks."""
    if not ctx.is_distributed:
        return flag
    reduced = flag.to(torch.int64)
    _ = dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    return reduced > 0


def allreduce_max_float(value: float, dev: torch.device, ctx: DistributedContext) -> float:
    """Return the maximum float value across all ranks."""
    if not ctx.is_distributed:
        return value
    t = torch.tensor(value, device=dev, dtype=torch.float64)
    _ = dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


class CoalescedGradAllReducer:
    """Double-buffered async gradient sum-reducer that preserves `.grad` addresses.

    Single-entry contiguous buckets reduce directly in place with zero copy; multi-entry buckets
    pack/unpack via fused `_foreach_copy_` into two alternating scratch buffers per dtype and
    overlap packing of bucket `k+1` with async all-reduce of bucket `k`. Never replaces `.grad`
    tensor objects so `CudaGraphStepRunner` fixed gradient addresses remain valid across steps.
    """

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        device: torch.device,
        *,
        bucket_bytes: int = DEFAULT_BUCKET_BYTES,
        static_all_present: bool = False,
    ) -> None:
        """Partition `params` into per-dtype buckets and allocate two reusable scratch buffers per dtype."""
        if bucket_bytes < 4:
            raise ValueError(f"bucket_bytes must be >= 4, got {bucket_bytes}")
        self._device: torch.device = device
        self._static_all_present: bool = static_all_present
        self._buckets: list[tuple[torch.dtype, int, list[tuple[int, int, int]]]] = []
        self._scratch: dict[torch.dtype, tuple[Tensor, Tensor]] = {}

        cur_dtype: torch.dtype | None = None
        cur_entries: list[tuple[int, int, int]] = []
        cur_offset = 0
        max_multi_elems: dict[torch.dtype, int] = {}

        def _flush() -> None:
            nonlocal cur_dtype, cur_entries, cur_offset
            if cur_dtype is not None and cur_entries:
                self._buckets.append((cur_dtype, cur_offset, cur_entries))
                if len(cur_entries) > 1:
                    max_multi_elems[cur_dtype] = max(max_multi_elems.get(cur_dtype, 0), cur_offset)
            cur_dtype = None
            cur_entries = []
            cur_offset = 0

        for idx, p in enumerate(params):
            dt = p.dtype
            elem_bytes = dt.itemsize
            bucket_elems = max(1, bucket_bytes // elem_bytes)
            n = p.numel()
            if cur_entries and (cur_dtype != dt or cur_offset + n > bucket_elems):
                _flush()
            cur_dtype = dt
            cur_entries.append((idx, cur_offset, n))
            cur_offset += n
        _flush()

        for dt, max_n in max_multi_elems.items():
            self._scratch[dt] = (
                torch.empty(max_n, device=device, dtype=dt),
                torch.empty(max_n, device=device, dtype=dt),
            )

    @property
    def num_buckets(self) -> int:
        """Number of gradient communication buckets."""
        return len(self._buckets)

    @staticmethod
    def _pack_bucket(
        params: Sequence[torch.nn.Parameter],
        entries: list[tuple[int, int, int]],
        buf: Tensor,
    ) -> None:
        dsts: list[Tensor] = []
        srcs: list[Tensor] = []
        for idx, offset, n in entries:
            grad = params[idx].grad
            dst = buf[offset : offset + n]
            if grad is None:
                _ = dst.zero_()
            else:
                dsts.append(dst)
                srcs.append(grad.reshape(-1))
        if dsts:
            _ = torch._foreach_copy_(dsts, srcs)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]

    @staticmethod
    def _unpack_bucket(
        params: Sequence[torch.nn.Parameter],
        entries: list[tuple[int, int, int]],
        buf: Tensor,
        present_counts: list[int] | None,
    ) -> None:
        dsts: list[Tensor] = []
        srcs: list[Tensor] = []
        for idx, offset, n in entries:
            src = buf[offset : offset + n]
            p = params[idx]
            grad = p.grad
            if grad is None:
                if present_counts is not None and present_counts[idx] > 0:
                    p.grad = src.view_as(p).clone()
            elif grad.is_contiguous():
                dsts.append(grad.view(-1))
                srcs.append(src)
            else:
                _ = grad.copy_(src.view_as(grad))
        if dsts:
            _ = torch._foreach_copy_(dsts, srcs)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]

    @torch.no_grad()
    def allreduce_sum_(  # noqa: PLR0912, PLR0914, PLR0915
        self,
        params: Sequence[torch.nn.Parameter],
        ctx: DistributedContext,
    ) -> None:
        """Sum all parameter gradients across ranks in parameter dtype and write back in place."""
        if not ctx.is_distributed or not params:
            return
        work_present: dist.Work | None = None
        present_counts: list[int] | None = None
        any_local_none = False
        if not self._static_all_present:
            local_present = [1 if p.grad is not None else 0 for p in params]
            any_local_none = 0 in local_present
            present_t = torch.tensor(local_present, device=self._device, dtype=torch.int32)
            work_present = dist.all_reduce(present_t, op=dist.ReduceOp.SUM, async_op=True)
            assert work_present is not None  # noqa: S101
            if any_local_none:
                _ = work_present.wait()
                present_counts = [int(x.item()) for x in present_t.cpu()]

        pending_slots: list[tuple[dist.Work, list[tuple[int, int, int]], Tensor] | None] = [
            None,
            None,
        ]
        pending_inplace: list[dist.Work] = []
        pending_fallback: list[tuple[dist.Work, int, Tensor]] = []
        slot = 0

        for dt, total_n, entries in self._buckets:
            if len(entries) == 1:
                idx, _, n = entries[0]
                grad = params[idx].grad
                if grad is None:
                    tmp = torch.zeros(n, device=self._device, dtype=dt)
                    work = dist.all_reduce(tmp, op=dist.ReduceOp.SUM, async_op=True)
                    assert work is not None  # noqa: S101
                    pending_fallback.append((work, idx, tmp))
                elif grad.is_contiguous():
                    work = dist.all_reduce(grad, op=dist.ReduceOp.SUM, async_op=True)
                    assert work is not None  # noqa: S101
                    pending_inplace.append(work)
                else:
                    tmp = grad.contiguous()
                    work = dist.all_reduce(tmp, op=dist.ReduceOp.SUM, async_op=True)
                    assert work is not None  # noqa: S101
                    pending_fallback.append((work, idx, tmp))
                continue

            prev = pending_slots[slot]
            if prev is not None:
                prev_work, prev_entries, prev_buf = prev
                _ = prev_work.wait()
                self._unpack_bucket(params, prev_entries, prev_buf, present_counts)
                pending_slots[slot] = None

            buf = self._scratch[dt][slot][:total_n]
            self._pack_bucket(params, entries, buf)
            work = dist.all_reduce(buf, op=dist.ReduceOp.SUM, async_op=True)
            assert work is not None  # noqa: S101
            pending_slots[slot] = (work, entries, buf)
            slot ^= 1

        for prev in pending_slots:
            if prev is not None:
                prev_work, prev_entries, prev_buf = prev
                _ = prev_work.wait()
                self._unpack_bucket(params, prev_entries, prev_buf, present_counts)
        for work in pending_inplace:
            _ = work.wait()
        for work, idx, tmp in pending_fallback:
            _ = work.wait()
            p = params[idx]
            if p.grad is None:
                if present_counts is not None and present_counts[idx] > 0:
                    p.grad = tmp.view_as(p).clone()
            else:
                _ = p.grad.copy_(tmp)
        if work_present is not None and not any_local_none:
            _ = work_present.wait()


def assign_muon_param_owners(params: Sequence[Tensor], world_size: int) -> list[int]:
    """Deterministically assign whole 2D Muon matrices across ranks by NS5 GEMM FLOP cost."""
    if world_size <= 1:
        return [0] * len(params)
    items: list[tuple[int, int, int]] = []
    for idx, p in enumerate(params):
        h, w = int(p.shape[0]), int(p.shape[1])
        m, n = (h, w) if h <= w else (w, h)
        ns5_cost = 5 * (4 * m * m * n + 2 * m * m * m)
        items.append((ns5_cost, int(p.numel()), idx))
    items.sort(key=lambda t: (-t[0], -t[1], t[2]))
    load_cost = [0] * world_size
    load_numel = [0] * world_size
    owners = [0] * len(params)
    for cost, numel, idx in items:
        r = min(range(world_size), key=lambda rank_i: (load_cost[rank_i], load_numel[rank_i], rank_i))
        owners[idx] = r
        load_cost[r] += cost
        load_numel[r] += numel
    return owners


class Zero1MuonSharder:
    """Whole-matrix ZeRO-1 Muon with BF16 delta all-gather and portable canonical checkpoints.

    Each rank owns momentum state and NS5 compute for ~1/W of Muon matrices (balanced by exact
    NS5 FLOP cost). Owner-computed BF16 deltas are all-gathered in a single collective (1.37 GB
    at 717M, half of FP32 weight gather with zero added quantization) and applied with exact
    replicated FP32 decay + update so parameter storage aliases remain intact.
    """

    def __init__(
        self,
        opt: HybridMuonAdamW,
        ctx: DistributedContext,
        device: torch.device,
    ) -> None:
        """Partition Muon matrices across `ctx.world_size` and allocate persistent BF16 buffers."""
        if opt.muon is None:
            raise ValueError("Zero1MuonSharder requires a HybridMuonAdamW with an active Muon optimizer")
        self._opt: HybridMuonAdamW = opt
        self._muon: torch.optim.Optimizer = opt.muon
        self._ctx: DistributedContext = ctx
        self._device: torch.device = device

        # Canonical flat parameter list matching torch.optim.Optimizer.state_dict() order.
        all_params = [
            p
            for group in self._muon.param_groups
            for p in cast("list[Tensor]", group["params"])
        ]
        owners = assign_muon_param_owners(all_params, ctx.world_size)
        self._rank_entries: list[list[tuple[int, int, Tensor]]] = [
            [] for _ in range(ctx.world_size)
        ]
        rank_offsets = [0] * ctx.world_size
        for param_cid, (p, owner) in enumerate(zip(all_params, owners, strict=True)):
            n = int(p.numel())
            self._rank_entries[owner].append((param_cid, rank_offsets[owner], p))
            rank_offsets[owner] += n

        self._max_owner_numel: int = max(rank_offsets) if rank_offsets else 0
        self._send_bf16: Tensor = torch.empty(
            self._max_owner_numel, device=device, dtype=torch.bfloat16
        )
        self._recv_bf16: Tensor = torch.empty(
            ctx.world_size * self._max_owner_numel, device=device, dtype=torch.bfloat16
        )

        self.owned_param_ids: frozenset[int] = frozenset(
            id(p) for _, _, p in self._rank_entries[ctx.rank]
        )
        self.owned_canonical_ids: frozenset[int] = frozenset(
            param_cid for param_cid, _, _ in self._rank_entries[ctx.rank]
        )
        self.send_views: dict[int, Tensor] = {
            id(p): self._send_bf16[off : off + p.numel()].view_as(p)
            for _, off, p in self._rank_entries[ctx.rank]
        }

        recv_views: dict[int, Tensor] = {}
        for owner, entries in enumerate(self._rank_entries):
            base = owner * self._max_owner_numel
            for _, off, p in entries:
                recv_views[id(p)] = self._recv_bf16[base + off : base + off + p.numel()].view_as(p)

        self._apply_buckets: list[tuple[int, torch.Size, list[Tensor], list[Tensor]]] = []
        for group_idx, group in enumerate(self._muon.param_groups):
            by_shape: dict[torch.Size, tuple[list[Tensor], list[Tensor]]] = {}
            for p in cast("list[Tensor]", group["params"]):
                ps, vs = by_shape.setdefault(p.shape, ([], []))
                ps.append(p)
                vs.append(recv_views[id(p)])
            for shape, (ps, vs) in by_shape.items():
                self._apply_buckets.append((group_idx, shape, ps, vs))

        # Bind owner-only sharded batched Muon execution onto the optimizer.
        opt.batched_muon = True
        opt.muon_owned_param_ids = self.owned_param_ids
        opt.muon_delta_sink = self.send_views

    @torch.no_grad()
    def all_gather_deltas_(self) -> None:
        """All-gather owner-computed BF16 Muon deltas across all ranks."""
        if self._max_owner_numel > 0:
            _ = dist.all_gather_into_tensor(self._recv_bf16, self._send_bf16)

    @torch.no_grad()
    def apply_gathered_deltas_(self) -> None:
        """Apply exact FP32 weight decay and gathered BF16 Muon updates in place on every rank."""
        for group_idx, shape, params, views in self._apply_buckets:
            group = self._muon.param_groups[group_idx]
            lr = cast("float", group["lr"])
            decay = 1.0 - lr * cast("float", group["weight_decay"])
            adjusted_lr = lr * 0.2 * math.sqrt(max(shape))
            if all(p.grad is not None for p in params):
                _ = torch._foreach_mul_(params, decay)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                _ = torch._foreach_add_(params, views, alpha=-adjusted_lr)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
            else:
                active_p = [p for p in params if p.grad is not None]
                active_v = [v for p, v in zip(params, views, strict=True) if p.grad is not None]
                if active_p:
                    _ = torch._foreach_mul_(active_p, decay)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]
                    _ = torch._foreach_add_(active_p, active_v, alpha=-adjusted_lr)  # pyright: ignore[reportPrivateUsage, reportPrivateImportUsage]

    def filter_optimizer_state_for_rank(
        self, raw_opt_state: dict[str, object]
    ) -> dict[str, object]:
        """Keep only locally owned Muon momentum buffers on CPU before GPU `load_state_dict`."""
        muon_raw = cast("dict[str, object] | None", raw_opt_state.get("muon"))
        if muon_raw is None:
            return raw_opt_state
        full_state = cast("dict[int, object]", muon_raw.get("state", {}))
        filtered_state = {
            pid: entry for pid, entry in full_state.items() if pid in self.owned_canonical_ids
        }
        return {
            **raw_opt_state,
            "muon": {
                **muon_raw,
                "state": filtered_state,
            },
        }

    @torch.no_grad()
    def consolidate_optimizer_state_dict(self) -> dict[str, object] | None:
        """Gather sharded FP32 Muon momentum onto rank 0 in canonical checkpoint format."""
        local_has = 1 if any("momentum_buffer" in self._muon.state.get(p, {}) for _, _, p in self._rank_entries[self._ctx.rank]) else 0
        flag_t = torch.tensor(local_has, device=self._device, dtype=torch.int32)
        _ = dist.all_reduce(flag_t, op=dist.ReduceOp.SUM)
        if int(flag_t.item()) == 0:
            return self._opt.state_dict() if self._ctx.is_primary else None

        send_fp32 = torch.zeros(self._max_owner_numel, device=self._device, dtype=torch.float32)
        for _, off, p in self._rank_entries[self._ctx.rank]:
            st = cast("dict[str, Tensor]", self._muon.state.get(p, {}))
            buf = st.get("momentum_buffer")
            if buf is not None:
                _ = send_fp32[off : off + p.numel()].copy_(buf.reshape(-1))

        gather_list: list[Tensor] | None = (
            [
                torch.empty(self._max_owner_numel, device=self._device, dtype=torch.float32)
                for _ in range(self._ctx.world_size)
            ]
            if self._ctx.is_primary
            else None
        )
        _ = dist.gather(send_fp32, gather_list, dst=0)
        if not self._ctx.is_primary:
            return None

        assert gather_list is not None  # noqa: S101
        full_muon_state: dict[int, dict[str, Tensor]] = {}
        for owner, entries in enumerate(self._rank_entries):
            owner_cpu = gather_list[owner].cpu()
            for param_cid, off, p in entries:
                full_muon_state[param_cid] = {
                    "momentum_buffer": owner_cpu[off : off + p.numel()].view_as(p).clone()
                }
        param_groups: list[dict[str, object]] = []
        next_cid = 0
        for group in self._muon.param_groups:
            group_d = cast("dict[str, object]", group)
            n_group = len(cast("list[Tensor]", group_d["params"]))
            param_groups.append(
                {
                    **{k: v for k, v in group_d.items() if k != "params"},
                    "params": list(range(next_cid, next_cid + n_group)),
                }
            )
            next_cid += n_group
        return {
            "muon": {
                "state": full_muon_state,
                "param_groups": param_groups,
            },
            "adamw": self._opt.adamw.state_dict() if self._opt.adamw is not None else None,
        }
