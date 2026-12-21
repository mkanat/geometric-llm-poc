"""Training utilities: strided/packed batch readers, WSD schedule, CUDA Graph step runner, Sim(N) audit."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, final

import torch

from aro.geometry import random_orthogonal, safe_div, safe_sqrt
from aro.kernels import fast_hopper_enabled
from aro.nn_utils import backward_loss, module_device

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from torch import Tensor

    from aro.models.aro_lm import AROLanguageModel
    from aro.spec_parsing import ModelKind


def load_token_tensor(path: Path, *, token_dtype: str | None = None) -> Tensor:
    """Map an integer split, falling back to the historical uint16 format for unversioned data."""
    manifest = path.parent / "manifest.json"
    if token_dtype is None and manifest.is_file():
        raw = cast("dict[str, object]", json.loads(manifest.read_text(encoding="utf-8")))
        token_dtype = str(raw.get("token_dtype", "uint16"))
    sidecar = path.with_suffix(path.suffix + ".dtype")
    if token_dtype is None and sidecar.is_file():
        token_dtype = sidecar.read_text(encoding="ascii").strip()
    if token_dtype not in {None, "uint16", "uint32"}:
        raise ValueError(f"Unsupported token dtype {token_dtype}")
    dtype = torch.uint32 if token_dtype == "uint32" else torch.uint16  # noqa: S105
    n_tokens, remainder = divmod(path.stat().st_size, dtype.itemsize)
    if remainder:
        raise ValueError(f"Truncated token file {path}")
    return torch.from_file(str(path), shared=False, size=n_tokens, dtype=dtype)


def next_packed_batch(
    data: Tensor,
    cursor: int,
    batch_size: int,
    seq_len: int,
) -> tuple[Tensor, Tensor, int]:
    """Read deterministic sequential non-overlapping `(batch_size, seq_len)` windows from `data`."""
    total = data.shape[0]
    needed = batch_size * seq_len + 1
    if total < needed:
        raise ValueError(f"Packed dataset has {total} tokens, need at least {needed}")
    step_span = batch_size * seq_len
    start = cursor % total
    if start + needed <= total:
        flat = data[start : start + needed].to(torch.long)
    else:
        first = data[start:total].to(torch.long)
        rem = needed - first.shape[0]
        flat = torch.cat([first, data[:rem].to(torch.long)], dim=0)
    xb = flat[:-1].view(batch_size, seq_len)
    yb = flat[1:].view(batch_size, seq_len)
    return xb, yb, cursor + step_span


def next_strided_packed_batch(
    data: Tensor,
    step_idx: int,
    effective_batch: int,
    seq_len: int,
) -> tuple[Tensor, Tensor, int]:
    """Read `effective_batch` independent strided streams (`i * stride + step_idx * seq_len`)."""
    total = data.shape[0]
    stride = ((total - 1) // effective_batch // seq_len) * seq_len
    if stride < seq_len:
        min_needed = effective_batch * seq_len + 1
        raise ValueError(
            f"Strided dataset has {total} tokens, need at least {min_needed} for "
            + f"{effective_batch} streams x seq_len={seq_len}"
        )
    offset = (step_idx * seq_len) % stride
    base_offset = int(data.storage_offset())
    windows = data.as_strided(
        (effective_batch, seq_len + 1),
        (stride, 1),
        storage_offset=base_offset + offset,
    ).to(torch.long)
    return (
        windows[:, :-1],
        windows[:, 1:],
        (step_idx + 1) * effective_batch * seq_len,
    )


@dataclass(frozen=True, slots=True)
class StridedBlock:
    """One immutable manifest entry. Paths are relative to the corpus root."""

    block_id: int
    filename: str
    binary_sha256: str
    tokenizer_sha256: str
    byte_table_sha256: str
    source_revision: str
    document_provenance: str
    deduplication: str
    previous_manifest_sha256: str | None = None
    token_count: int = 200_000_000
    streams: int = 32
    seq_len: int = 128
    reader_version: str = "strided_v1"

    def __post_init__(self) -> None:
        """Reject invalid shapes, provenance or content identifiers."""
        if self.reader_version != "strided_v1" or min(self.streams, self.seq_len) <= 0:
            raise ValueError("Unsupported reader or invalid batch shape")
        if self.usable_updates <= 0 or self.block_id < 0:
            raise ValueError("Invalid block ID or insufficient tokens")
        if Path(self.filename).is_absolute() or ".." in Path(self.filename).parts:
            raise ValueError("Expected a corpus-relative filename")
        for digest in (self.binary_sha256, self.tokenizer_sha256, self.byte_table_sha256):
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid SHA-256")
        if not all((self.filename, self.source_revision, self.document_provenance, self.deduplication)):
            raise ValueError("Missing block provenance")

    @property
    def usable_updates(self) -> int:
        """Count full updates with room for the last next-token target."""
        return (self.token_count - 1) // (self.streams * self.seq_len)

    @property
    def manifest_sha256(self) -> str:
        """Commit to all preceding entries through the previous digest."""
        entry = dict(asdict(self), usable_updates=self.usable_updates)
        return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def schedule_sha256(self, steps: int) -> str:
        """Reproduce the original Phase 3 offset/cursor hash without reading token data."""
        if not 0 <= steps <= self.usable_updates:
            raise ValueError("Schedule would wrap outside block")
        stride = self.usable_updates * self.seq_len
        header = (
            f"{self.reader_version}|N={self.token_count}|steps={steps}|eff={self.streams}"
            f"|L={self.seq_len}|stride={stride}\n"
        )
        digest = hashlib.sha256(header.encode())
        for i in range(steps):
            cursor = (i + 1) * self.streams * self.seq_len
            digest.update(f"{i}:{i * self.seq_len}:{cursor}\n".encode())
        return digest.hexdigest()


FINEWEB_BLOCK_ZERO = StridedBlock(
    block_id=0,
    filename="train.bin",
    binary_sha256="c03deab88e02d5b47bfc716614c113e21e671ef74d57d2f2519cee3f7cda572f",
    tokenizer_sha256="f6eba210391539d4589c2b0c46f8796f82131124d3830d2f9e64ab34ca8da199",
    byte_table_sha256="493dedbb016cdf2fc7e1d1c537a799923d9b8bdbb80422867dbb4848cd0f6ca5",
    source_revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    document_provenance="HuggingFaceFW/fineweb-edu sample/10BT/000_00000.parquet, truncated last document",
    deduplication="Frozen Phase 3 training split, no additional filtering",
)


@dataclass(frozen=True, slots=True)
class BlockManifest:
    """Append-only chain with zero-based global and block-local update indices."""

    blocks: tuple[StridedBlock, ...] = (FINEWEB_BLOCK_ZERO,)

    def __post_init__(self) -> None:
        """Check the immutable manifest chain and fixed stream geometry."""
        if not isinstance(cast("object", self.blocks), tuple) or not self.blocks:
            raise ValueError("Expected a nonempty immutable block sequence")
        first = self.blocks[0]
        previous = None
        seen: set[str] = set()
        for i, block in enumerate(self.blocks):
            if block.block_id != i or block.previous_manifest_sha256 != previous:
                raise ValueError("Broken block manifest chain")
            if block.binary_sha256 in seen:
                raise ValueError("Duplicate training block")
            if (
                block.tokenizer_sha256 != first.tokenizer_sha256
                or block.byte_table_sha256 != first.byte_table_sha256
                or block.streams != first.streams or block.seq_len != first.seq_len
            ):
                raise ValueError("Block tokenizer, byte table or batch shape changed")
            previous = block.manifest_sha256
            seen.add(block.binary_sha256)

    def append(self, block: StridedBlock) -> BlockManifest:
        """Extend the chain without changing previous checkpoint hashes."""
        return BlockManifest((*self.blocks, block))

    def locate(self, global_update: int) -> tuple[int, int]:
        """Map a global update to a block and a zero-based update within it."""
        local = global_update
        for block in self.blocks:
            if 0 <= local < block.usable_updates:
                return block.block_id, local
            local -= block.usable_updates
        raise IndexError(f"Update {global_update} outside corpus")


_DEFAULT_MANIFEST = BlockManifest()


def load_block_manifest(blocks_json: Path) -> BlockManifest:
    """Load and validate an immutable `BlockManifest` from a `blocks.json` array."""
    raw_blocks = cast("list[dict[str, object]]", json.loads(blocks_json.read_text(encoding="utf-8")))
    blocks = tuple(
        StridedBlock(
            block_id=int(cast("int", b["block_id"])),
            filename=str(b["filename"]),
            binary_sha256=str(b["binary_sha256"]),
            tokenizer_sha256=str(b["tokenizer_sha256"]),
            byte_table_sha256=str(b["byte_table_sha256"]),
            source_revision=str(b["source_revision"]),
            document_provenance=str(b["document_provenance"]),
            deduplication=str(b["deduplication"]),
            previous_manifest_sha256=cast("str | None", b["previous_manifest_sha256"]),
            token_count=int(cast("int", b["token_count"])),
            streams=int(cast("int", b["streams"])),
            seq_len=int(cast("int", b["seq_len"])),
            reader_version=str(b["reader_version"]),
        )
        for b in raw_blocks
    )
    return BlockManifest(blocks)


class StridedBlockReader:
    """Verify each binary once on first use and never derive stride across block boundaries."""

    def __init__(
        self,
        root: Path,
        manifest: BlockManifest = _DEFAULT_MANIFEST,
        *,
        max_mapped_blocks: int = 2,
    ) -> None:
        """Open a lazy reader rooted at the corpus directory."""
        self.root: Path = root
        self.manifest: BlockManifest = manifest
        self._max_mapped_blocks: int = max(1, max_mapped_blocks)
        self._mapped: dict[int, Tensor] = {}

    def _tokens(self, block_id: int) -> Tensor:
        block = self.manifest.blocks[block_id]
        if block_id not in self._mapped:
            if len(self._mapped) >= self._max_mapped_blocks:
                del self._mapped[next(iter(self._mapped))]
            path = self.root / block.filename
            if path.stat().st_size != torch.uint16.itemsize * block.token_count:
                raise ValueError(f"Block {block_id} length mismatch")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != block.binary_sha256:
                    raise ValueError(f"Block {block_id} SHA-256 mismatch")
            data = load_token_tensor(path, token_dtype="uint16")  # noqa: S106
            if block_id and int(data[0]) != 0:
                raise ValueError("Appended block must begin with EOD, never resume a truncated document")
            self._mapped[block_id] = data
        return self._mapped[block_id]

    def batch(self, global_update: int) -> tuple[Tensor, Tensor]:
        """Read inputs and shifted targets from the verified block."""
        block_id, local = self.manifest.locate(global_update)
        block = self.manifest.blocks[block_id]
        xb, yb, _ = next_strided_packed_batch(self._tokens(block_id), local, block.streams, block.seq_len)
        return xb, yb

    def batch_slice(
        self, global_update: int, first_row: int, row_count: int
    ) -> tuple[Tensor, Tensor]:
        """Read rows `[first_row, first_row + row_count)` using the exact global stream stride."""
        block_id, local = self.manifest.locate(global_update)
        block = self.manifest.blocks[block_id]
        if first_row < 0 or row_count <= 0 or first_row + row_count > block.streams:
            raise ValueError(
                f"Row slice [{first_row}, {first_row + row_count}) outside block streams={block.streams}"
            )
        data = self._tokens(block_id)
        length = block.seq_len
        stride = block.usable_updates * length
        windows = data.as_strided(
            (row_count, length + 1),
            (stride, 1),
            storage_offset=int(data.storage_offset()) + first_row * stride + local * length,
        ).to(torch.long)
        return windows[:, :-1], windows[:, 1:]

    def long_context_batch(
        self, global_update: int, *, start_update: int, end_update: int, seq_len: int
    ) -> tuple[Tensor, Tensor]:
        """Regroup a half-open interval within one block into longer packed windows.

        For length multiplier k, read k consecutive chunks from each original
        stream, taking a different subset of streams on each of k updates.
        The ordered pairs within a stream and total targets per update survive.
        Update order changes within each group. Use complete groups only and
        bind the interval, length and actual batch in a separate fork receipt.
        Document isolation is handled by the model's `eod_token_id` masking.
        """
        if not start_update <= global_update < end_update:
            raise IndexError("Update outside the long-context interval")
        block_id, first = self.manifest.locate(start_update)
        if self.manifest.locate(end_update - 1)[0] != block_id:
            raise ValueError("Long-context interval crosses a block boundary")
        block = self.manifest.blocks[block_id]
        factor, remainder = divmod(seq_len, block.seq_len)
        if factor < 1 or remainder or block.streams % factor or (end_update - start_update) % factor:
            raise ValueError("Expected complete groups of streams and updates for this sequence length")
        rows = block.streams // factor
        group, part = divmod(global_update - start_update, factor)
        stride = block.usable_updates * block.seq_len
        offset = part * rows * stride + first * block.seq_len + group * seq_len
        data = self._tokens(block_id)
        windows = data.as_strided(
            (rows, seq_len + 1), (stride, 1), storage_offset=data.storage_offset() + offset
        ).to(torch.long)
        return windows[:, :-1], windows[:, 1:]

    def checkpoint(self, global_update: int) -> dict[str, object]:
        """Bind the next batch to its original manifest prefix, even after appends."""
        block_id, local = self.manifest.locate(global_update)
        block = self.manifest.blocks[block_id]
        digest = hashlib.sha256()
        for tensor in self.batch(global_update):
            digest.update(tensor.numpy().tobytes())
        return {
            "global_update": global_update, "block_id": block_id, "local_update": local,
            "reader_version": block.reader_version, "manifest_prefix_sha256": block.manifest_sha256,
            "next_batch_sha256": digest.hexdigest(),
        }


def build_step_microbatches(
    data: Tensor,
    cursor: int,
    batch_shape: tuple[int, int, int],
    *,
    reader_mode: Literal["contiguous", "strided"] = "strided",
) -> tuple[list[tuple[Tensor, Tensor]], int]:
    """Construct the exact effective batch at `cursor` and split into `grad_accum_steps` microbatches."""
    microbatch_size, grad_accum_steps, seq_len = batch_shape
    eff_batch = microbatch_size * grad_accum_steps
    if reader_mode == "strided":
        strided_step = cursor // (eff_batch * seq_len)
        xb_all, yb_all, next_cur = next_strided_packed_batch(data, strided_step, eff_batch, seq_len)
    else:
        xb_all, yb_all, next_cur = next_packed_batch(data, cursor, eff_batch, seq_len)
    microbatches = [
        (
            xb_all[i * microbatch_size : (i + 1) * microbatch_size],
            yb_all[i * microbatch_size : (i + 1) * microbatch_size],
        )
        for i in range(grad_accum_steps)
    ]
    return microbatches, next_cur


@dataclass(frozen=True, slots=True)
class WsdSchedule:
    """Warmup-Stable-Decay learning rate schedule parameters."""

    peak_lr: float
    min_lr: float
    warmup_steps: int
    cooldown_start_step: int | None = None
    cooldown_steps: int = 0


def wsd_lr(step: int, sched: WsdSchedule) -> float:
    """Compute Warmup-Stable-Decay learning rate (linear warmup, constant stable, linear cooldown)."""
    if step < sched.warmup_steps:
        return sched.peak_lr * float(step + 1) / float(max(1, sched.warmup_steps))
    if (
        sched.cooldown_start_step is None
        or step < sched.cooldown_start_step
        or sched.cooldown_steps <= 0
    ):
        return sched.peak_lr
    progress = min(1.0, float(step - sched.cooldown_start_step + 1) / float(sched.cooldown_steps))
    return sched.peak_lr + (sched.min_lr - sched.peak_lr) * progress


def is_wsd_stable_step(step: int, sched: WsdSchedule) -> bool:
    """Return whether `step` lies in the constant-LR stable phase of `sched`."""
    if step < sched.warmup_steps:
        return False
    return (
        sched.cooldown_start_step is None
        or step < sched.cooldown_start_step
        or sched.cooldown_steps <= 0
    )


def is_wsd_constant_lr_step(step: int, sched: WsdSchedule) -> bool:
    """Return whether `step` lies in a constant-LR plateau (stable peak LR or post-cooldown min LR)."""
    if is_wsd_stable_step(step, sched):
        return True
    return (
        sched.cooldown_start_step is not None
        and sched.cooldown_steps > 0
        and step >= sched.cooldown_start_step + sched.cooldown_steps
    )


@dataclass(frozen=True, slots=True)
class MaskedTextEvalMetrics:
    """Exact FP64 masked text NLL, UTF-8 byte count, scored target count, and BPB."""

    mean_nll: float
    bpb: float
    scored_targets: int
    scored_utf8_bytes: int


@torch.no_grad()
def exact_masked_text_bpb(  # noqa: PLR0913, PLR0914
    model: AROLanguageModel,
    data: Tensor,
    byte_lengths: Sequence[int],
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    excluded_ids: Sequence[int] = (0,),
    max_eval_tokens: int = 2048,
    rank: int = 0,
    world_size: int = 1,
    reduce_fn: Callable[[Tensor], Tensor] | None = None,
) -> MaskedTextEvalMetrics:
    """Compute exact FP64 text BPB over actual scored raw targets (excluding EOD/controls).

    Unlike dividing a subset's mean NLL by the whole split's byte/token ratio, this sums
    `-log p(y)` and `byte_lengths[y]` over the exact same scored target positions in FP64
    without wraparound, chunking rows to <= `max_eval_tokens` per forward to bound logits VRAM.
    When `world_size > 1`, shards batches round-robin across ranks and sums FP64 accumulators
    globally via `reduce_fn` before computing `mean_nll` and `bpb`.
    """
    needed = n_batches * batch_size * seq_len + 1
    if data.shape[0] < needed:
        raise ValueError(
            f"Eval split has {data.shape[0]} tokens, need {needed} without wraparound"
        )
    sub_b = max(1, min(batch_size, max_eval_tokens // max(1, seq_len)))
    was_training = model.training
    _ = model.eval()
    try:
        dev = module_device(model)
        byte_lut = torch.tensor(list(byte_lengths), device=dev, dtype=torch.int64)
        excl_mask_lut = torch.zeros(len(byte_lengths), device=dev, dtype=torch.bool)
        for tid in excluded_ids:
            if 0 <= tid < len(byte_lengths):
                excl_mask_lut[tid] = True
        total_nll_t = torch.zeros((), device=dev, dtype=torch.float64)
        total_bytes_t = torch.zeros((), device=dev, dtype=torch.int64)
        total_targets_t = torch.zeros((), device=dev, dtype=torch.int64)
        cursor = 0
        with model.eager_mode():
            for batch_idx in range(n_batches):
                xb, yb, cursor = next_packed_batch(data, cursor, batch_size, seq_len)
                if world_size > 1 and (batch_idx % world_size) != rank:
                    continue
                for row0 in range(0, batch_size, sub_b):
                    xb_dev = xb[row0 : row0 + sub_b].to(dev)
                    yb_dev = yb[row0 : row0 + sub_b].to(dev)
                    tok_nll = model.forward_token_nll(
                        xb_dev, yb_dev, max_chunk_tokens=max_eval_tokens
                    ).to(torch.float64)
                    keep = (~excl_mask_lut[yb_dev]) & (byte_lut[yb_dev] > 0)
                    total_nll_t += torch.where(keep, tok_nll, 0.0).sum()
                    total_bytes_t += torch.where(keep, byte_lut[yb_dev], 0).sum()
                    total_targets_t += keep.sum()
        # Single host synchronization for all three scalar accumulators via packed 3-element tensor.
        packed = torch.stack(
            (
                total_nll_t,
                total_bytes_t.to(torch.float64),
                total_targets_t.to(torch.float64),
            )
        )
        if reduce_fn is not None:
            packed = reduce_fn(packed)
        packed_cpu = packed.cpu()
        total_nll = float(packed_cpu[0].item())
        total_bytes = round(float(packed_cpu[1].item()))
        total_targets = round(float(packed_cpu[2].item()))
        if not math.isfinite(total_nll):
            raise RuntimeError(f"Non-finite exact_masked_text_bpb NLL sum: {total_nll}")
        if total_targets <= 0 or total_bytes <= 0:
            raise ValueError("No scorable raw text targets found in eval subset")
        mean_nll = total_nll / float(total_targets)
        bpb = total_nll / (math.log(2.0) * float(total_bytes))
        if not (math.isfinite(mean_nll) and math.isfinite(bpb)):
            raise RuntimeError(f"Non-finite dev metrics: mean_nll={mean_nll}, bpb={bpb}")
        return MaskedTextEvalMetrics(
            mean_nll=mean_nll,
            bpb=bpb,
            scored_targets=total_targets,
            scored_utf8_bytes=total_bytes,
        )
    finally:
        _ = model.train(was_training)


@torch.no_grad()
def packed_dev_nll(  # noqa: PLR0913
    model: AROLanguageModel,
    data: Tensor,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    rank: int = 0,
    world_size: int = 1,
    reduce_fn: Callable[[Tensor], Tensor] | None = None,
) -> float:
    """Mean NLL over the first `n_batches` sequential packed windows, with one host sync.

    Accumulates in FP64 on the model's device (or model dtype on single rank) and leaves
    `model.training` unchanged.
    """
    was_training = model.training
    _ = model.eval()
    try:
        dev = module_device(model)
        accum_dtype = torch.float64 if world_size > 1 else next(model.parameters()).dtype
        total = torch.zeros((), device=dev, dtype=accum_dtype)
        cursor = 0
        with model.eager_mode():
            for batch_idx in range(n_batches):
                xb, yb, cursor = next_packed_batch(data, cursor, batch_size, seq_len)
                if world_size > 1 and (batch_idx % world_size) != rank:
                    continue
                loss = model.forward_loss(xb.to(dev), yb.to(dev))
                total += loss.detach().to(accum_dtype)
        if reduce_fn is not None:
            total = reduce_fn(total)
        return float(total.item()) / float(n_batches)
    finally:
        _ = model.train(was_training)


@dataclass(frozen=True, slots=True)
class SimInvarianceBreakdown:
    """Individual and joint Sim(N) invariance errors plus orthogonal test-matrix defect."""

    rotation_error: float
    reflection_error: float
    translation_error: float
    scale_error: float
    joint_error: float
    ortho_matrix_error: float
    max_error: float


def _householder_reflection(dim: int, dtype: torch.dtype, gen: torch.Generator) -> Tensor:
    axis = torch.randn((dim,), dtype=dtype, generator=gen)
    unit = safe_div(axis, safe_sqrt((axis * axis).sum()))
    return torch.eye(dim, dtype=dtype) - 2.0 * torch.outer(unit, unit)


@torch.no_grad()
def measure_sim_invariance_breakdown(
    model: AROLanguageModel,
    sample_ids: Tensor,
    *,
    seed: int = 1234,
) -> SimInvarianceBreakdown:
    """Measure rotation, reflection, translation, scale, and joint Sim(N) invariance errors."""
    was_train = model.training
    _ = model.eval()
    try:
        emb = model.token_emb
        ids = sample_ids.to(emb.device)
        base = model.forward_pure_probs(ids)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        dim = model.cfg.spatial_dim
        rot = random_orthogonal(dim, include_reflection=False, dtype=emb.dtype, generator=gen).to(
            emb.device
        )
        ortho_err = float(
            (rot @ rot.transpose(0, 1) - torch.eye(dim, device=emb.device, dtype=emb.dtype))
            .abs()
            .max()
            .item()
        )
        refl = _householder_reflection(dim, emb.dtype, gen).to(emb.device)
        shift = torch.randn((1, 1, dim), dtype=emb.dtype, generator=gen).to(emb.device) * 100.0
        overrides = (
            emb @ rot.T,
            emb @ refl.T,
            emb + shift,
            emb * 50.0,
            (emb * 50.0) @ (rot @ refl).T + shift,
        )
        errs = tuple(
            float((base - model.forward_pure_probs(ids, emb_override=ov)).abs().max().item())
            for ov in overrides
        )
        all_finite = math.isfinite(ortho_err) and all(math.isfinite(v) for v in errs)
        return SimInvarianceBreakdown(
            rotation_error=errs[0],
            reflection_error=errs[1],
            translation_error=errs[2],
            scale_error=errs[3],
            joint_error=errs[4],
            ortho_matrix_error=ortho_err,
            max_error=max(errs) if all_finite else float("inf"),
        )
    finally:
        _ = model.train(was_train)


def measure_lm_sim_invariance(model: AROLanguageModel, sample_ids: Tensor) -> float:
    """Return the worst probability-space Sim(N) error over rotation, reflection, shift and scale."""
    return measure_sim_invariance_breakdown(model, sample_ids).max_error


def cpu_state_dict(model: AROLanguageModel) -> dict[str, Tensor]:
    """Return detached CPU copies of every `model.state_dict()` tensor."""
    raw_state = cast("dict[str, Tensor]", model.state_dict())
    return {k: v.detach().cpu() for k, v in raw_state.items()}


def write_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    """`torch.save` `payload` to `path` atomically, so a crash never leaves a torn checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(dict(payload), tmp_path)
        _ = tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def save_model_checkpoint(
    path: Path,
    model: AROLanguageModel,
    *,
    model_kind: ModelKind,
    **metadata: object,
) -> None:
    """Write the inference checkpoint read by `aro.models.checkpoint.load_checkpoint`."""
    write_checkpoint(
        path,
        {
            "model_kind": model_kind,
            "model_cfg": asdict(model.cfg),
            "state_dict": cpu_state_dict(model),
            **metadata,
        },
    )


@final
class CudaGraphStepRunner:
    """Fixed-shape CUDA Graph capture/replay wrapper supporting single-step and grad accumulation.

    Eliminates per-step CPU kernel-launch overhead with bitwise-zero numerical difference
    while keeping gradient clipping, LR updates, and AdamW outside the captured graph(s).
    Capture the first backward with absent gradients so its kernels write
    directly into graph-owned buffers. Subsequent microbatches accumulate
    in place. Keep the same gradient tensors attached between replays.
    """

    _static_xb: Tensor
    _static_yb: Tensor
    _pin_xb_ring: list[Tensor]
    _pin_yb_ring: list[Tensor]
    _pin_events: list[torch.cuda.Event]
    _pin_used: list[bool]
    _pin_idx: int
    _static_first_loss: Tensor
    _static_accum_loss: Tensor | None
    _first_graph: torch.cuda.CUDAGraph
    _accum_graph: torch.cuda.CUDAGraph | None
    _grad_accum_steps: int
    _captured_grads: tuple[tuple[Tensor, Tensor], ...]

    def __init__(
        self,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        opt: torch.optim.Optimizer,
        sample_batch: tuple[Tensor, Tensor],
        *,
        grad_accum_steps: int = 1,
        loss_scale: float | None = None,
    ) -> None:
        """Warm up on a side stream and capture fixed-shape forward+backward CUDA graph(s)."""
        if grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be positive, got {grad_accum_steps}")
        self._grad_accum_steps = grad_accum_steps
        self._static_xb = sample_batch[0].clone()
        self._static_yb = sample_batch[1].clone()
        # Ring of pinned staging buffers with per-slot CUDA completion events so the CPU
        # can never overwrite a pinned buffer while an async H2D DMA from it is still in flight.
        n_slots = max(4, grad_accum_steps + 2)
        self._pin_xb_ring = [
            torch.empty(sample_batch[0].shape, dtype=sample_batch[0].dtype, pin_memory=True)
            for _ in range(n_slots)
        ]
        self._pin_yb_ring = [
            torch.empty(sample_batch[1].shape, dtype=sample_batch[1].dtype, pin_memory=True)
            for _ in range(n_slots)
        ]
        self._pin_events = [torch.cuda.Event() for _ in range(n_slots)]
        self._pin_used = [False] * n_slots
        self._pin_idx = 0
        scale = (1.0 / float(grad_accum_steps)) if loss_scale is None else float(loss_scale)
        dev = self._static_xb.device
        side = torch.cuda.Stream(device=dev)
        cur = torch.cuda.current_stream(device=dev)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for warmup in range(3):
                # Exercise both accumulation modes before capture when needed.
                if grad_accum_steps == 1 or warmup != 1:
                    opt.zero_grad(set_to_none=True)
                backward_loss(loss_fn(self._static_xb, self._static_yb) * scale)
        cur.wait_stream(side)
        # This is a capture-time Python operation. No zero or add-to-zero
        # kernels are needed on replay, and the optimizer sees stable addresses.
        opt.zero_grad(set_to_none=True)
        self._first_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._first_graph):
            self._static_first_loss = loss_fn(self._static_xb, self._static_yb) * scale
            backward_loss(self._static_first_loss)
        if grad_accum_steps > 1:
            self._accum_graph = torch.cuda.CUDAGraph()
            # Replays are ordered on the same stream. Keep the first graph's
            # live loss and gradient buffers, but reuse its activation scratch.
            pool = self._first_graph.pool() if fast_hopper_enabled() else None
            with torch.cuda.graph(self._accum_graph, pool=pool):
                self._static_accum_loss = loss_fn(self._static_xb, self._static_yb) * scale
                backward_loss(self._static_accum_loss)
        else:
            self._accum_graph = None
            self._static_accum_loss = None
        # Bind each parameter's captured gradient buffer so a later `opt.zero_grad(set_to_none=True)`
        # fails loudly instead of silently orphaning captured backward writes.
        self._captured_grads = tuple(
            (p, p.grad)
            for group in opt.param_groups
            for p in cast("list[Tensor]", group["params"])
            if p.grad is not None
        )

    def _copy_inputs(self, xb: Tensor, yb: Tensor) -> None:
        # Stage host batches through an event-guarded ring of pinned buffers so H2D copies
        # stay asynchronous without risking CPU overwrites before DMA completion.
        if xb.is_cuda and yb.is_cuda:
            _ = self._static_xb.copy_(xb, non_blocking=True)
            _ = self._static_yb.copy_(yb, non_blocking=True)
            return
        slot = self._pin_idx
        self._pin_idx = (slot + 1) % len(self._pin_xb_ring)
        if self._pin_used[slot]:
            self._pin_events[slot].synchronize()
        if xb.is_cuda:
            _ = self._static_xb.copy_(xb, non_blocking=True)
        else:
            pin_xb = self._pin_xb_ring[slot]
            _ = pin_xb.copy_(xb)
            _ = self._static_xb.copy_(pin_xb, non_blocking=True)
        if yb.is_cuda:
            _ = self._static_yb.copy_(yb, non_blocking=True)
        else:
            pin_yb = self._pin_yb_ring[slot]
            _ = pin_yb.copy_(yb)
            _ = self._static_yb.copy_(pin_yb, non_blocking=True)
        self._pin_events[slot].record(torch.cuda.current_stream(self._static_xb.device))
        self._pin_used[slot] = True

    def _verify_captured_grads(self) -> None:
        for param, expected_grad in self._captured_grads:
            if param.grad is not expected_grad:
                raise RuntimeError(
                    "Captured CUDA Graph gradient buffer was detached (e.g. by opt.zero_grad(set_to_none=True)); "
                    + "do not call opt.zero_grad() after CudaGraphStepRunner capture"
                )

    def forward_backward(self, xb: Tensor, yb: Tensor) -> Tensor:
        """Copy single batch into static GPU buffers, replay captured forward+backward, return loss."""
        self._verify_captured_grads()
        self._copy_inputs(xb, yb)
        self._first_graph.replay()
        return self._static_first_loss.detach()

    def forward_backward_accum(self, microbatches: Sequence[tuple[Tensor, Tensor]]) -> Tensor:
        """Replay first + accumulation graphs across `grad_accum_steps` microbatches."""
        if len(microbatches) != self._grad_accum_steps:
            raise ValueError(
                f"Expected {self._grad_accum_steps} microbatches, got {len(microbatches)}"
            )
        xb0, yb0 = microbatches[0]
        total_loss = self.forward_backward(xb0, yb0).clone()
        if self._accum_graph is not None and self._static_accum_loss is not None:
            for xb_i, yb_i in microbatches[1:]:
                self._copy_inputs(xb_i, yb_i)
                self._accum_graph.replay()
                total_loss += self._static_accum_loss.detach()
        return total_loss


def eager_accum_step(
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    opt: torch.optim.Optimizer,
    microbatches: Sequence[tuple[Tensor, Tensor]],
    dev: torch.device,
    *,
    loss_scale: float | None = None,
) -> Tensor:
    """Zero grads, accumulate scaled eager backward over `microbatches`, return detached loss.

    Eager counterpart of `CudaGraphStepRunner.forward_backward_accum`; the loss keeps model dtype.
    """
    if not microbatches:
        raise ValueError("microbatches must be non-empty")
    opt.zero_grad(set_to_none=True)
    scale = (1.0 / float(len(microbatches))) if loss_scale is None else float(loss_scale)
    total: Tensor | None = None
    for xb, yb in microbatches:
        scaled = loss_fn(xb.to(dev), yb.to(dev)) * scale
        backward_loss(scaled)
        total = scaled.detach().clone() if total is None else total + scaled.detach()
    return cast("Tensor", total)
