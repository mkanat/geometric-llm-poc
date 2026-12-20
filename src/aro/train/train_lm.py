"""Track 2 training loop: ARO-LM vs. parameter-matched StandardGPTBaseline on real text."""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, final

import torch
from tokenizers import Tokenizer

from aro.kernels import fast_hopper_enabled
from aro.models.aro_lm import AROLanguageModel, compute_lm_loss
from aro.nn_utils import (
    backward_loss,
    build_adamw,
    clip_and_step_optimizer,
    cpu_threads_scope,
    highest_precision_scope,
    module_device,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
)
from aro.qualify import measure_sim_invariance_breakdown
from aro.telemetry import uncapped_ppl

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from torch import Tensor

    from aro.models.baselines import StandardGPTBaseline
    from aro.nn_utils import PrecisionMode
    from aro.spec_parsing import ModelKind


@dataclass(frozen=True, slots=True)
class LMTrainConfig:
    """Training hyperparameters for Track 2 language modeling."""

    train_bin: Path
    val_bin: Path
    tokenizer_path: Path
    checkpoint_path: Path
    history_path: Path | None = None
    seq_len: int = 128
    batch_size: int = 32
    steps: int = 1200
    eval_every: int = 150
    eval_batches: int = 16
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    precision: PrecisionMode = "fp32"
    device: str = "auto"
    num_threads: int = 16
    seed: int = 42
    use_cuda_graph: bool = True


@dataclass(frozen=True, slots=True)
class LMTrainStepLog:
    """Logged metrics at an evaluation checkpoint."""

    step: int
    train_loss: float
    val_loss: float
    val_ppl: float
    tokens_per_sec: float


@dataclass(frozen=True, slots=True)
class LMTrainSummary:
    """Final summary of a Track 2 LM training run."""

    model_kind: ModelKind
    num_params: int
    final_val_loss: float
    final_val_ppl: float
    sim_invariance_error: float | None
    elapsed_seconds: float
    tokens_seen: int
    history: list[LMTrainStepLog]
    samples: dict[str, str]
    precision: PrecisionMode = "fp32"
    device: str = "cpu"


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


def sample_lm_batch(
    data: Tensor,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Sample `(inputs, targets)` of shape `(batch_size, seq_len)` from 1D token `data`."""
    max_start = data.shape[0] - seq_len
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)
    windows = data[starts.unsqueeze(1) + offsets].to(torch.long)
    return windows[:, :-1], windows[:, 1:]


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
    start = cursor % (total - 1)
    if start + needed <= total:
        flat = data[start : start + needed].to(torch.long)
    else:
        first = data[start : total - 1].to(torch.long)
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
            if path.stat().st_size != 2 * block.token_count:
                raise ValueError(f"Block {block_id} length mismatch")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != block.binary_sha256:
                    raise ValueError(f"Block {block_id} SHA-256 mismatch")
            data = load_token_tensor(path)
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

    def long_context_batch(
        self, global_update: int, *, start_update: int, end_update: int, seq_len: int
    ) -> tuple[Tensor, Tensor]:
        """Regroup a half-open interval within one block into longer packed windows.

        For length multiplier k, read k consecutive chunks from each original
        stream, taking a different subset of streams on each of k updates.
        The ordered pairs within a stream and total targets per update survive.
        Update order changes within each group. Use complete groups only and
        bind the interval, length and actual batch in a separate fork receipt.
        This does not reset state at EOD or implement document masking.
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
    step_idx: int,
    cursor: int,
    batch_shape: tuple[int, int, int],
    *,
    reader_mode: Literal["contiguous", "strided"] = "strided",
) -> tuple[list[tuple[Tensor, Tensor]], int]:
    """Construct the exact effective batch and split into `grad_accum_steps` microbatches."""
    microbatch_size, grad_accum_steps, seq_len = batch_shape
    eff_batch = microbatch_size * grad_accum_steps
    if reader_mode == "strided":
        xb_all, yb_all, next_cur = next_strided_packed_batch(data, step_idx, eff_batch, seq_len)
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


def cosine_lr(step: int, cfg: LMTrainConfig) -> float:
    """Compute linear-warmup cosine-decay learning rate for `step`."""
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    denom = max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, float(step - cfg.warmup_steps) / float(denom))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = lr


def _forward_lm(model: AROLanguageModel | StandardGPTBaseline, x: Tensor) -> Tensor:
    return model.forward(x)


def is_log_prob_model(model: AROLanguageModel | StandardGPTBaseline) -> bool:
    """Return whether `model.forward` already emits normalized log-probabilities."""
    return isinstance(model, AROLanguageModel) and model.outputs_log_probs


@torch.no_grad()
def packed_dev_nll(
    model: AROLanguageModel | StandardGPTBaseline,
    data: Tensor,
    *,
    n_batches: int,
    batch_size: int,
    seq_len: int,
) -> float:
    """Mean NLL over the first `n_batches` sequential packed windows, with one host sync.

    Accumulates in model dtype on the model's device and leaves `model.training` unchanged.
    """
    was_training = model.training
    _ = model.eval()
    try:
        dev = module_device(model)
        total = torch.zeros((), device=dev, dtype=next(model.parameters()).dtype)
        cursor = 0
        eager_ctx = model.eager_mode() if isinstance(model, AROLanguageModel) else nullcontext()
        with eager_ctx:
            for _ in range(n_batches):
                xb, yb, cursor = next_packed_batch(data, cursor, batch_size, seq_len)
                xb_d, yb_d = xb.to(dev), yb.to(dev)
                if isinstance(model, AROLanguageModel):
                    loss = model.forward_loss(xb_d, yb_d)
                else:
                    logits = model.forward(xb_d)
                    loss = compute_lm_loss(
                        logits.reshape(-1, logits.shape[-1]), yb_d.reshape(-1), already_log_probs=False
                    )
                total += loss.detach()
        return float(total.item()) / float(n_batches)
    finally:
        _ = model.train(was_training)


@torch.no_grad()
def evaluate_lm(
    model: AROLanguageModel | StandardGPTBaseline,
    val_data: Tensor,
    cfg: LMTrainConfig,
) -> float:
    """Evaluate mean validation cross-entropy loss over deterministic batches.

    Leaves `model.training` unchanged.
    """
    was_training = model.training
    _ = model.eval()
    try:
        dev = module_device(model)
        already_lp = is_log_prob_model(model)
        gen = torch.Generator().manual_seed(cfg.seed + 999)
        total = 0.0
        for _ in range(cfg.eval_batches):
            xb, yb = sample_lm_batch(val_data, cfg.batch_size, cfg.seq_len, gen)
            xb_dev = xb.to(dev)
            yb_dev = yb.to(dev)
            if isinstance(model, AROLanguageModel) and model.cfg.vocab_size > 4096:
                total += float(model.forward_loss(xb_dev, yb_dev).item())
                continue
            logits = _forward_lm(model, xb_dev)
            loss = compute_lm_loss(
                logits.reshape(-1, logits.shape[-1]),
                yb_dev.reshape(-1),
                already_log_probs=already_lp,
            )
            total += float(loss.item())
        return total / float(cfg.eval_batches)
    finally:
        _ = model.train(was_training)


def measure_lm_sim_invariance(model: AROLanguageModel, sample_ids: Tensor) -> float:
    """Return the worst probability-space Sim(N) error over rotation, reflection, shift and scale.

    Scalar summary of `aro.qualify.measure_sim_invariance_breakdown`; leaves `model.training`
    unchanged.
    """
    return measure_sim_invariance_breakdown(model, sample_ids).max_error


@torch.no_grad()
def generate_samples(
    model: AROLanguageModel | StandardGPTBaseline,
    tokenizer: Tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int = 32,
) -> dict[str, str]:
    """Generate deterministic greedy completions for `prompts`, leaving `model.training` unchanged."""
    was_training = model.training
    _ = model.eval()
    try:
        dev = module_device(model)
        out: dict[str, str] = {}
        for prompt in prompts:
            ids = tokenizer.encode(prompt).ids
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            gen_row = model.generate(inp, max_new_tokens=max_new_tokens, temperature=0.0)[0]
            gen_ids = [int(tok.item()) for tok in gen_row]
            out[prompt] = tokenizer.decode(gen_ids)
        return out
    finally:
        _ = model.train(was_training)


def cpu_state_dict(model: AROLanguageModel | StandardGPTBaseline) -> dict[str, Tensor]:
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
    model: AROLanguageModel | StandardGPTBaseline,
    *,
    model_kind: ModelKind,
    **metadata: object,
) -> None:
    """Write the inference checkpoint read by `aro.models.checkpoint.load_checkpoint`.

    The payload holds `model_kind`, `model_cfg`, a CPU `state_dict` and the `metadata` entries.
    """
    write_checkpoint(
        path,
        {
            "model_kind": model_kind,
            "model_cfg": asdict(model.cfg),
            "state_dict": cpu_state_dict(model),
            **metadata,
        },
    )


def _save_checkpoint(
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: ModelKind,
    summary: LMTrainSummary,
    cfg: LMTrainConfig,
) -> None:
    save_model_checkpoint(
        cfg.checkpoint_path,
        model,
        model_kind=model_kind,
        precision=cfg.precision,
        summary=asdict(summary),
    )
    if cfg.history_path is not None:
        cfg.history_path.parent.mkdir(parents=True, exist_ok=True)
        _ = cfg.history_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")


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

    def __init__(
        self,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        opt: torch.optim.Optimizer,
        sample_batch: tuple[Tensor, Tensor],
        *,
        grad_accum_steps: int = 1,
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
        scale = 1.0 / float(grad_accum_steps)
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

    def forward_backward(self, xb: Tensor, yb: Tensor) -> Tensor:
        """Copy single batch into static GPU buffers, replay captured forward+backward, return loss."""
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


def make_lm_loss_fn(
    model: AROLanguageModel | StandardGPTBaseline,
    forward_fn: Callable[[Tensor], Tensor],
    *,
    use_direct_loss: bool,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Build a `(xb, yb) -> scalar_loss` callable using direct `alg_gap_nll` when eligible."""
    if use_direct_loss and isinstance(model, AROLanguageModel):
        return model.forward_loss
    already_lp = is_log_prob_model(model)

    def _loss_from_logits(xb: Tensor, yb: Tensor) -> Tensor:
        logits = forward_fn(xb)
        return compute_lm_loss(
            logits.reshape(-1, logits.shape[-1]),
            yb.reshape(-1),
            already_log_probs=already_lp,
        )

    return _loss_from_logits


def compile_lm_forward(
    model: AROLanguageModel | StandardGPTBaseline,
    *,
    use_compile: bool,
) -> Callable[[Tensor], Tensor]:
    """Return `model`'s forward, compiling ARO backbone layers or the whole GPT when requested."""
    if not use_compile:
        return model.forward
    if isinstance(model, AROLanguageModel):
        model.compile_backbone_layers()
        return model.forward
    return cast("Callable[[Tensor], Tensor]", torch.compile(model))


def eager_accum_step(
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    opt: torch.optim.Optimizer,
    microbatches: Sequence[tuple[Tensor, Tensor]],
    dev: torch.device,
) -> Tensor:
    """Zero grads, accumulate mean-scaled eager backward over `microbatches`, return detached loss.

    Eager counterpart of `CudaGraphStepRunner.forward_backward_accum`; the loss keeps model dtype.
    """
    if not microbatches:
        raise ValueError("microbatches must be non-empty")
    opt.zero_grad(set_to_none=True)
    scale = 1.0 / float(len(microbatches))
    total: Tensor | None = None
    for xb, yb in microbatches:
        scaled = loss_fn(xb.to(dev), yb.to(dev)) * scale
        backward_loss(scaled)
        total = scaled.detach().clone() if total is None else total + scaled.detach()
    return cast("Tensor", total)


@dataclass(frozen=True, slots=True)
class _StepRunner:
    """Bundled model, loss callable, optimizer, and optional CUDA Graph runner."""

    model: AROLanguageModel | StandardGPTBaseline
    loss_fn: Callable[[Tensor, Tensor], Tensor]
    opt: torch.optim.Optimizer
    device: torch.device
    graph_runner: CudaGraphStepRunner | None = None


def _run_train_step(
    runner: _StepRunner,
    train_data: Tensor,
    cfg: LMTrainConfig,
    generator: torch.Generator,
) -> Tensor:
    """Execute one full-precision forward/backward/clip/optimizer step returning detached scalar loss."""
    xb, yb = sample_lm_batch(train_data, cfg.batch_size, cfg.seq_len, generator)
    if runner.graph_runner is not None:
        loss = runner.graph_runner.forward_backward(xb, yb)
    else:
        xb_dev = xb.to(runner.device)
        yb_dev = yb.to(runner.device)
        runner.opt.zero_grad()
        loss = runner.loss_fn(xb_dev, yb_dev)
        backward_loss(loss)
        loss = loss.detach()
    _ = clip_and_step_optimizer(runner.opt, list(runner.model.parameters()), cfg.grad_clip)
    return loss


@dataclass(frozen=True, slots=True)
class _FinalizeContext:
    """Internal bundle keeping `_finalize_summary` parameter count concise."""

    model: AROLanguageModel | StandardGPTBaseline
    model_kind: ModelKind
    val_data: Tensor
    cfg: LMTrainConfig
    history: list[LMTrainStepLog]
    elapsed: float
    prompts: list[str] | None


def _finalize_summary(ctx: _FinalizeContext) -> LMTrainSummary:
    """Build final `LMTrainSummary`, samples, and Sim(N) invariance measurement."""
    tokenizer = Tokenizer.from_file(str(ctx.cfg.tokenizer_path))
    sample_prompts = (
        ctx.prompts
        if ctx.prompts is not None
        else [
            "Once upon a time, a little girl named Lily",
            "The big dog ran to the park and",
        ]
    )
    samples = generate_samples(ctx.model, tokenizer, sample_prompts, max_new_tokens=24)
    sim_err: float | None = None
    if isinstance(ctx.model, AROLanguageModel):
        xb_check, _ = sample_lm_batch(
            ctx.val_data, 2, min(16, ctx.cfg.seq_len), torch.Generator().manual_seed(0)
        )
        sim_err = measure_lm_sim_invariance(ctx.model, xb_check)

    final_val = ctx.history[-1].val_loss
    return LMTrainSummary(
        model_kind=ctx.model_kind,
        num_params=sum(p.numel() for p in ctx.model.parameters()),
        final_val_loss=final_val,
        final_val_ppl=uncapped_ppl(final_val),
        sim_invariance_error=sim_err,
        elapsed_seconds=ctx.elapsed,
        tokens_seen=ctx.cfg.steps * ctx.cfg.batch_size * ctx.cfg.seq_len,
        history=ctx.history,
        samples=samples,
        precision=ctx.cfg.precision,
        device=str(module_device(ctx.model)),
    )


def _prepare_training_runner(
    model: AROLanguageModel | StandardGPTBaseline,
    cfg: LMTrainConfig,
    forward_fn: Callable[[Tensor], Tensor] | None,
) -> tuple[AROLanguageModel | StandardGPTBaseline, _StepRunner]:
    dev = resolve_device(cfg.device)
    seed_all(cfg.seed)
    model = model.to(device=dev, dtype=resolve_precision_dtype(cfg.precision))
    _ = model.train(mode=True)
    use_direct_loss = isinstance(model, AROLanguageModel) and (
        forward_fn is None or forward_fn == model.forward
    )
    loss_fn = make_lm_loss_fn(
        model, forward_fn if forward_fn is not None else model.forward, use_direct_loss=use_direct_loss
    )
    opt = build_adamw(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    graph_runner: CudaGraphStepRunner | None = None
    if cfg.use_cuda_graph and dev.type == "cuda":
        sample_ids = torch.zeros((cfg.batch_size, cfg.seq_len), dtype=torch.long, device=dev)
        if isinstance(model, AROLanguageModel):
            with model.packed_qkv_for_capture():
                graph_runner = CudaGraphStepRunner(loss_fn, opt, (sample_ids, sample_ids))
        else:
            graph_runner = CudaGraphStepRunner(loss_fn, opt, (sample_ids, sample_ids))
    runner = _StepRunner(
        model=model,
        loss_fn=loss_fn,
        opt=opt,
        device=dev,
        graph_runner=graph_runner,
    )
    return model, runner


def train_language_model(
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: ModelKind,
    cfg: LMTrainConfig,
    prompts: list[str] | None = None,
    *,
    forward_fn: Callable[[Tensor], Tensor] | None = None,
) -> LMTrainSummary:
    """Train either `AROLanguageModel` or `StandardGPTBaseline` at full IEEE precision.

    Thread count and matmul precision flags are scoped to this call and restored on return.
    """
    with (
        cpu_threads_scope(resolve_device(cfg.device), cfg.num_threads),
        highest_precision_scope(enabled=not fast_hopper_enabled()),
    ):
        return _train_language_model(model, model_kind, cfg, prompts, forward_fn)


def _train_language_model(
    model: AROLanguageModel | StandardGPTBaseline,
    model_kind: ModelKind,
    cfg: LMTrainConfig,
    prompts: list[str] | None,
    forward_fn: Callable[[Tensor], Tensor] | None,
) -> LMTrainSummary:
    model, runner = _prepare_training_runner(model, cfg, forward_fn)
    train_data = load_token_tensor(cfg.train_bin)
    val_data = load_token_tensor(cfg.val_bin)
    gen = torch.Generator().manual_seed(cfg.seed)
    history: list[LMTrainStepLog] = []
    t_start = time.perf_counter()
    last_eval_t = t_start
    steps_since_eval = 0

    _ = model.train(mode=True)
    for step in range(1, cfg.steps + 1):
        _set_lr(runner.opt, cosine_lr(step - 1, cfg))
        train_loss_t = _run_train_step(runner, train_data, cfg, gen)
        steps_since_eval += 1

        if step == 1 or step % cfg.eval_every == 0 or step == cfg.steps:
            tps = (steps_since_eval * cfg.batch_size * cfg.seq_len) / max(
                1e-6, time.perf_counter() - last_eval_t
            )
            val_loss = evaluate_lm(model, val_data, cfg)
            entry = LMTrainStepLog(
                step=step,
                train_loss=float(train_loss_t.item()),
                val_loss=val_loss,
                val_ppl=uncapped_ppl(val_loss),
                tokens_per_sec=tps,
            )
            history.append(entry)
            print(
                f"[{model_kind.upper()}] step {step:4d}/{cfg.steps} | "
                + f"train={entry.train_loss:.3f} val={entry.val_loss:.3f} "
                + f"ppl={entry.val_ppl:.2f} | {tps:,.0f} tok/s"
            )
            last_eval_t = time.perf_counter()
            steps_since_eval = 0

    summary = _finalize_summary(
        _FinalizeContext(
            model=model,
            model_kind=model_kind,
            val_data=val_data,
            cfg=cfg,
            history=history,
            elapsed=time.perf_counter() - t_start,
            prompts=prompts,
        )
    )
    _save_checkpoint(model, model_kind, summary, cfg)
    return summary
