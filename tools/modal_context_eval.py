"""Score the pinned matched PG-19 panel on short-lived H100 workers. Use --matched for the B01 7B pair."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import os
import time
import unicodedata
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import modal
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from aro.data.scaling_corpus import load_verified_tokenizer, sha256_file
from aro.inference import StaticInferenceSession
from aro.nn_utils import configure_highest_precision
from aro.train import modal_train as mt
from aro.train.public_eval import load_strict_fp32_master
from tools import olmo_observe
from tools.build_context_panel import BOOKS_SHA, LEVELS, TOKENIZERS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray


PANEL = "cec8d11787809fae67a49b2611821e32d033fa21fdcbfedd85176425c06f0776"
NAMES = tuple(TOKENIZERS)
MATCHED = ("aro-7b", "olmo3-7b")
MODELS = (*NAMES, *MATCHED)
WINDOWS = (*NAMES, NAMES[0], NAMES[0])
WEIGHTS = (
    {"aro717_v5_c8_cd2_21b_ext/step_160000.pt": "c7e1e0e1fa39a738b2562cd28a4344b3d0af946580fab5d6875d50f0389f8200"},
    {
        "config.json": "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59",
        "model.safetensors": "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    },
    {
        "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
        "model.safetensors.index.json": "ce9a885efdf27d3664fdef5d512ad365216f1074051ef840c7cd8e5431495d0a",
        "model.safetensors-00001-of-00001.safetensors": "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
    },
    {"aro717_v5_c8_7b_ext/step_053400.pt": "14a8232b2daae3f66df9c1d7b6b0d894ebc40d8290b60956468a16f301d87dcb"},
    {olmo_observe.COOLED: olmo_observe.COOLED_SHA},
)
DIGESTS = (
    "579ea551ad6623dc6c4eceddd53bad3efa0416652ac007373c9035418a93cfe8",
    "424611ec4774555d52979ceda8a81382ce07c6f18b9be119da350ee23124a368",
    "8e6a113b16987051d303986bb0dfffc75244e044abf901870c80205c0e955c83",
)
CACHE = "eval_cache/context_cd2_v1"
REFERENCE = (192.291918, 158.215770, 167.865945, 159.133098, 160.358746)
type Row = tuple[int, list[int], int]
type Measurement = int | str
CONTROLS = ("swap-2048", "swap-4096", "swap-8192", "rolling-2048")
type Forward = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
app = modal.App("aro-context-cd2")
image = mt.build_modal_image(("transformers==5.27.1", "tokenizers==0.23.3")).add_local_python_source("tools")


class _Span(Protocol):
    start: int
    utf8_bytes: int
    sha256: str
    tokens: list[int]


class _Book(Protocol):
    target: _Span
    contexts: list[_Span]
    stop: int


class _Panel(Protocol):
    complete_indices: list[int]
    books: list[_Book]


class _Output(Protocol):
    logits: torch.Tensor


class _Network(Protocol):
    def eval(self) -> _Network: ...
    def cuda(self) -> _Network: ...
    def __call__(self, *, input_ids: torch.Tensor, use_cache: bool, logits_to_keep: torch.Tensor, **kwargs: object) -> _Output: ...


class _Loader(Protocol):
    def from_pretrained(self, directory: Path, **kwargs: object) -> tuple[_Network, dict[str, object]]: ...


def prepare(root: Path, tokenizer: Path) -> None:  # noqa: PLR0914
    """Verify fixed inputs locally. Send only the scored token windows to workers."""
    panel = root / "pinned.json"
    books = root / "books.json"
    if sha256_file(panel) != PANEL or sha256_file(books) != BOOKS_SHA:
        raise ValueError("Context panel or book digest mismatch")
    meta = cast("_Panel", json.loads(panel.read_bytes(), object_hook=lambda d: SimpleNamespace(**d)))
    texts = cast("list[str]", json.loads(books.read_bytes()))
    for i, name in enumerate(NAMES):
        path = tokenizer if i == 0 else root / name / "tokenizer.json"
        tok = load_verified_tokenizer(path, expected_sha256=TOKENIZERS[name])
        rows: dict[int, list[Row]] = {n: [] for n in LEVELS}
        for index in meta.complete_indices:
            book = meta.books[index]
            text = unicodedata.normalize("NFC", texts[index])
            target: _Span = book.target
            tail = text[target.start:book.stop]
            gold = tok.encode(tail, add_special_tokens=False).ids
            if hashlib.sha256(tail.encode()).hexdigest() != target.sha256 or len(gold) != target.tokens[i]:
                raise ValueError("Target mismatch")
            for n, span in zip(LEVELS, book.contexts, strict=True):
                ctx = text[span.start:target.start]
                if hashlib.sha256(ctx.encode()).hexdigest() != span.sha256:
                    raise ValueError("Context mismatch")
                ids = tok.encode(ctx + tail, add_special_tokens=False).ids
                if ids[-len(gold):] != gold or len(ids) != span.tokens[i] + len(gold):
                    raise ValueError("Joint encoding mismatch")
                rows[n].append((index, ids, len(gold)))
        payload = json.dumps(rows, separators=(",", ":")).encode()
        if hashlib.sha256(payload).hexdigest() != DIGESTS[i]:
            raise ValueError("Token window digest mismatch")
        _ = (root / f"{name}.z").write_bytes(zlib.compress(payload, 2))


def _digest(i: int) -> str:
    return DIGESTS[NAMES.index(WINDOWS[i])]


def _disable_gqa(*_args: object) -> bool:
    return False


def load_context_model(i: int) -> Forward | StaticInferenceSession:
    """Verify and restore one frozen checkpoint from the read-only evaluation mounts."""
    if MODELS[i] == "olmo3-7b":
        olmo = olmo_observe.load_cooled()

        def olmo_forward(ids: torch.Tensor, positions: torch.Tensor, _width: int) -> torch.Tensor:
            return olmo_observe.contiguous_log_probs(olmo, ids, positions)

        return olmo_forward
    if WINDOWS[i] == "aro":
        file, digest = next(iter(WEIGHTS[i].items()))
        model, _ = load_strict_fp32_master(Path("/runs") / file, digest, torch.device("cuda"))
        return StaticInferenceSession(model.eval())
    directory = Path("/data") / CACHE / NAMES[i]
    for file, digest in WEIGHTS[i].items():
        if sha256_file(directory / file) != digest:
            raise ValueError(f"Cache digest failed for {file}")
    library = importlib.import_module("transformers")
    # Expand grouped keys explicitly for the memory-efficient FP32 SDPA kernel.
    integration = importlib.import_module("transformers.integrations.sdpa_attention")
    vars(integration)["use_gqa_in_sdpa"] = _disable_gqa
    cls = cast("_Loader", library.Qwen3ForCausalLM if i == 1 else library.Qwen3_5ForConditionalGeneration)
    net, info = cls.from_pretrained(
        directory, use_kernels=False, attn_implementation="sdpa", local_files_only=True,
        output_loading_info=True, dtype=torch.float32,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(str(info)[:500])
    _ = net.eval().cuda()

    def qwen(ids: torch.Tensor, positions: torch.Tensor, _width: int) -> torch.Tensor:
        # One causal sequence per row. Skip automatic packing detection, which chooses
        # a different attention mask under capture for Qwen3.5.
        opts: dict[str, object] = {}
        if i == 2:
            opts["attention_mask"] = {"full_attention": None, "linear_attention": None}
            opts["position_ids"] = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        logits: torch.Tensor = net(input_ids=ids, use_cache=False, logits_to_keep=positions, **opts).logits
        return logits.float().log_softmax(-1)

    return qwen


def _token_stats(lp: torch.Tensor, y: torch.Tensor, choices: torch.Tensor) -> torch.Tensor:
    checks = torch.stack((-lp.gather(-1, y).flatten(), lp.logsumexp(-1).flatten()))
    if not choices.numel():
        return checks
    return torch.cat((checks, lp.argmax(-1).float(), lp[0].index_select(-1, choices).T))


def _layerwise(
    session: StaticInferenceSession, rows: list[Row], total: int, choices: torch.Tensor,
) -> torch.Tensor:
    """Reuse a single layer graph across documents, then release its private pool."""
    if any(session.eod_token_id in ids for _, ids, _ in rows):
        raise ValueError("Expected one contiguous document per sequence")
    tokens = torch.tensor([ids[:-1] + [32] * (total + 1 - len(ids)) for _, ids, _ in rows], device="cuda")
    # Bound each attention tile at the same area as the verified 16K path.
    for block in session.model.aro_layers:
        block.attn._TILED_REF_Q_CHUNK = 128  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
    starts = torch.zeros_like(tokens[:1])
    k0 = rows[0][2]
    stop = len(rows[0][1]) - 1
    reference = session.forward_tail_log_probs(tokens[:1], n_tail=total - stop + k0)[:, :k0].clone()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    xs = session.emb[tokens]
    ss = session.init_scalar_table[tokens]
    for idx, (layer, cache) in enumerate(zip(session.model.aro_layers, session.layer_static, strict=True)):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            x, s = layer.forward(
                xs[:1], ss[:1], ref_scale=session.frame.vocab_scale, frame_axes=session.roles,
                packed_scalar=cache.scalar.w_s_mv, starts=starts,
            )
        # The graph reads row zero as scratch. Save it before streaming the other rows.
        graph.replay()
        first_x, first_s = x.clone(), s.clone()
        for j in range(1, len(rows)):
            _ = xs[0].copy_(xs[j])
            _ = ss[0].copy_(ss[j])
            graph.replay()
            _ = xs[j].copy_(x[0])
            _ = ss[j].copy_(s[0])
        _ = xs[:1].copy_(first_x)
        _ = ss[:1].copy_(first_s)
        torch.cuda.synchronize()
        del graph, x, s, first_x, first_s
        if idx % 4 == 0:
            print("Completed layer", idx + 1, flush=True)  # noqa: T201
    scores = torch.zeros((len(rows), 2 + int(choices.numel() > 0) + choices.numel(), max(r[2] for r in rows)), device="cuda")
    for j, (_, ids, k) in enumerate(rows):
        width = total + 1 - len(ids) + k
        pts = session.tail_points_from_states(xs[j:j + 1], ss[j:j + 1], starts, n_tail=width)
        lp = session._log_probs_from_points(pts)[:, :k]  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
        if j == 0 and not torch.equal(reference, lp):
            raise ValueError("Layerwise graph differs from eager output")
        if not torch.isfinite(lp).all():
            raise ValueError("Nonfinite long-context log probability")
        labels = tokens.new_tensor(ids[-k:]).view(1, k, 1)
        _ = scores[j, :, :k].copy_(_token_stats(lp, labels, choices))
    if not torch.isfinite(scores).all() or scores[:, 1].abs().max() > 1e-4:
        raise ValueError("Invalid long-context distribution")
    return scores.cpu().double()


def _bucket(forward: Forward | StaticInferenceSession, rows: list[Row]) -> list[float]:
    scores = score_continuations(forward, rows)
    return [float(scores[j, 0, :k].sum()) for j, (_, _, k) in enumerate(rows)]


def score_continuations(
    forward: Forward | StaticInferenceSession, rows: list[Row], options: tuple[int, ...] = (),
) -> torch.Tensor:
    """Replay one graph per shape. Only right padding follows the scored tokens.

    Channels are token NLL and log normalization, optionally followed by the
    full-vocabulary argmax and one log probability per candidate token.
    """
    total = max(len(ids) for _, ids, _ in rows) - 1
    labels = max(k for _, _, k in rows)
    width = total - min(len(ids) - k - 1 for _, ids, k in rows)
    choices = torch.tensor(options, device="cuda", dtype=torch.long)
    if isinstance(forward, StaticInferenceSession) and total > 24576:
        return _layerwise(forward, rows, total, choices)
    x = torch.full((1, total), 32, device="cuda", dtype=torch.long)
    pos = torch.empty(labels, device="cuda", dtype=torch.long)
    y = torch.empty((1, labels, 1), device="cuda", dtype=torch.long)

    def feed(row: Row) -> None:
        _, ids, k = row
        seq = torch.tensor(ids, device="cuda")
        _ = x.fill_(32)
        _ = x[0, :len(ids) - 1].copy_(seq[:-1])
        _ = pos.zero_()
        _ = pos[:k].copy_(torch.arange(len(ids) - k - 1, len(ids) - 1, device="cuda"))
        _ = pos[k:].fill_(total - 1)
        _ = y.zero_()
        _ = y[0, :k, 0].copy_(seq[-k:])

    def score() -> torch.Tensor:
        if isinstance(forward, StaticInferenceSession):
            tail = forward.forward_tail_log_probs(x, n_tail=width)
            lp = tail.index_select(1, pos - (total - width))
        else:
            lp = forward(x, pos, width)
        return _token_stats(lp, y, choices)

    feed(rows[0])
    reference = score()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        replay = score()
    graph.replay()
    if not torch.equal(reference, replay):
        raise ValueError(f"CUDA replay error {float((reference - replay).abs().max())}, eager {reference[0, :4]}, graph {replay[0, :4]}")
    outputs: list[torch.Tensor] = []
    for row in rows:
        feed(row)
        graph.replay()
        outputs.append(replay.clone())
    scores = torch.stack(outputs).cpu().double()
    if not torch.isfinite(scores).all() or scores[:, 1].abs().max() > 1e-4:
        raise ValueError("Invalid distribution")
    return scores


def swap_prefix(rows: list[Row]) -> list[Row]:
    """Replace the oldest half of the context with as many tokens from the next book."""
    swapped: list[Row] = []
    for j, (book, ids, k) in enumerate(rows):
        other, donor, targets = rows[(j + 1) % len(rows)]
        cut = (len(ids) - k) // 2
        if book == other or cut < 1 or cut > len(donor) - targets:
            raise ValueError("Need another book with sufficient preceding context")
        swapped.append((book, donor[:cut] + ids[cut:], k))
    return swapped


def rolling_rows(rows: list[Row], window: int) -> list[Row]:
    """Predict each label using exactly the previous window tokens, without padding."""
    windows: list[Row] = []
    for book, ids, k in rows:
        if not 0 < window <= len(ids) - k or k < 1:
            raise ValueError("Insufficient context for rolling evaluation")
        windows.extend((book, ids[j - window:j + 1], 1) for j in range(len(ids) - k, len(ids)))
    return windows


def _measure(
    forward: Forward | StaticInferenceSession, rows: dict[str, list[Row]], n: Measurement,
) -> tuple[list[Row], list[float]]:
    if n == "rolling-2048":
        batch = rows["4096"]
        scores = iter(_bucket(forward, rolling_rows(batch, 2048)))
        return batch, [math.fsum(next(scores) for _ in range(k)) for _, _, k in batch]
    if isinstance(n, str):
        batch = swap_prefix(rows[n.removeprefix("swap-")])
    else:
        batch = rows[str(n)]
    return batch, _bucket(forward, batch)


@app.function(
    image=image, gpu=mt.DEFAULT_MODAL_GPU, timeout=1800, min_containers=0,
    max_containers=3, scaledown_window=2, cpu=4, memory=16384,
    volumes={
        "/runs": modal.Volume.from_name("aro-runs", version=2).with_mount_options(read_only=True),
        "/data": modal.Volume.from_name("aro-data", version=2).with_mount_options(read_only=True),
    },
)
def worker(i: int, payload: bytes, levels: list[Measurement]) -> Iterator[dict[str, object]]:
    """Qualify the pinned native case first. Stream each completed bucket for recovery."""
    start = time.monotonic()
    raw = zlib.decompress(payload)
    if hashlib.sha256(raw).hexdigest() != _digest(i):
        raise ValueError("Panel mismatch")
    rows = cast("dict[str, list[Row]]", json.loads(raw))
    if MODELS[i] == "olmo3-7b" and any(0 in ids for batch in rows.values() for _, ids, _ in batch):
        raise ValueError("Expected contiguous book excerpts")
    if i == 2:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(mode=i == 2)
    configure_highest_precision()
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "H100" not in gpu:
        raise ValueError(gpu)
    forward = load_context_model(i)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for n in dict.fromkeys([2048, *levels]):
        t = time.monotonic()
        with torch.inference_mode(), torch.cuda.stream(stream), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            batch, scores = _measure(forward, rows, n)
        if n == 2048 and abs(scores[0] - REFERENCE[i]) > 0.02:
            raise ValueError(f"CPU reference mismatch {scores[0]}")
        elapsed = time.monotonic() - start
        yield {
            "panel": PANEL, "name": MODELS[i], "level": n, "payload": _digest(i),
            "weights": WEIGHTS[i], "gpu": gpu, "torch": str(torch.__version__),
            "elapsed": elapsed, "bucket_s": time.monotonic() - t,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "ids": [r[0] for r in batch], "nll": scores,
        }
        _ = gc.collect()
        torch.cuda.empty_cache()


def _read_bucket(path: Path, i: int, level: Measurement, order: list[int]) -> list[float]:
    record = cast("dict[str, object]", json.loads(path.read_bytes()))
    expected = {
        "name": MODELS[i], "weights": WEIGHTS[i], "payload": _digest(i), "panel": PANEL,
        "ids": order, "level": level,
    }
    if any(record.get(k) != value for k, value in expected.items()):
        raise ValueError(f"Stale or mismatched score file {path}")
    values = cast("list[float]", record["nll"])
    if len(values) != len(order) or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError(f"Incomplete or invalid losses in {path}")
    if level == 2048 and abs(values[0] - REFERENCE[i]) > 0.02:
        raise ValueError(f"CPU replay check failed in {path}")
    return values


def collect(root: Path, *, matched: bool = False) -> dict[str, object]:
    """Produce a small, text-free score archive in panel order, verifying all receipts."""
    path = root / "pinned.json"
    if sha256_file(path) != PANEL:
        raise ValueError("Wrong evaluation panel")
    panel = cast("_Panel", json.loads(path.read_bytes(), object_hook=lambda d: SimpleNamespace(**d)))
    order = panel.complete_indices
    sizes = [panel.books[j].target.utf8_bytes for j in order]
    if len(order) != 29 or sum(sizes) != 5709:
        raise ValueError("Unexpected panel exposure")
    names = MATCHED if matched else NAMES
    indices = [MODELS.index(name) for name in names]
    scores = {
        name: [
            _read_bucket(root / "results" / f"{name}-{n}.json", i, n, order) for n in LEVELS
        ]
        for i, name in zip(indices, names, strict=True)
    }
    controls = {
        name: {n: _read_bucket(root / "results" / f"{name}-{n}.json", i, n, order) for n in CONTROLS}
        for i, name in zip(indices, names, strict=True) if matched
    }
    return {
        **({
            "controls": controls, "training_seq_len": 2048,
            "target_tokens": [panel.books[j].target.tokens[0] for j in order],
            "target_sha256": [panel.books[j].target.sha256 for j in order],
        } if matched else {}),
        "panel_sha256": PANEL, "models": names, "levels": LEVELS, "books": order,
        "target_bytes": sizes, "nll": scores, "weights": [WEIGHTS[i] for i in indices], "payload_sha256": [_digest(i) for i in indices],
    }


def _matched_effects(
    archive: dict[str, object], losses: NDArray[np.float64], sizes: NDArray[np.float64], counts: NDArray[np.int64],
) -> dict[str, object]:
    """Pair by book, preserving the full denominator in every resample."""
    controls = cast("dict[str, dict[str, list[float]]]", archive["controls"])
    table = np.asarray([[controls[m][k] for k in CONTROLS] for m in MATCHED], dtype=np.float64)
    if table.shape != (2, len(CONTROLS), sizes.size) or not np.isfinite(table).all() or np.any(table < 0):
        raise ValueError("Invalid matched controls")

    def effect(delta: NDArray[np.float64]) -> dict[str, object]:
        values = cast("NDArray[np.float64]", (delta @ counts.T) / (np.log(2) * (counts @ sizes)))
        point = cast("NDArray[np.float64]", delta.sum(axis=-1) / (np.log(2) * sizes.sum()))
        return {
            "bpb": point.tolist(),
            "ci95": np.moveaxis(np.percentile(values, [2.5, 97.5], axis=-1), 0, -1).tolist(),
            "positive_books": (delta > 0).sum(axis=-1).tolist(),
        }

    swap_levels = [int(n.removeprefix("swap-")) for n in CONTROLS[:-1]]
    swaps = table[:, :-1] - losses[:, [LEVELS.index(n) for n in swap_levels]]
    rolling = table[:, -1:]
    head_to_head = cast("NDArray[np.float64]", losses[1] - losses[0])
    baseline = cast("NDArray[np.float64]", rolling[:, 0].sum(axis=-1) / (np.log(2) * sizes.sum()))
    return {
        "olmo_minus_aro": effect(head_to_head),
        "aro_minus_olmo_gain_from_128": effect(head_to_head - head_to_head[:1]),
        "rolling_bpb": baseline.tolist(),
        "rolling_minus_intact": effect(rolling - losses),
        "swap_levels": swap_levels,
        "swapped_minus_intact": effect(swaps),
    }


def paired_bpb(archive: dict[str, object]) -> dict[str, object]:
    """Resample books together, including the byte denominator in each replicate."""
    sizes = np.asarray(archive["target_bytes"], dtype=np.float64)
    table = cast("dict[str, list[list[float]]]", archive["nll"])
    names = tuple(cast("list[str]", archive.get("models", NAMES)))
    if names not in {NAMES, MATCHED} or set(table) != set(names):
        raise ValueError("Unexpected model comparison")
    losses = np.asarray([table[name] for name in names], dtype=np.float64)
    if losses.shape != (len(names), len(LEVELS), sizes.size) or not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError("Wrong dimensions or empty targets")
    if tuple(cast("list[int]", archive.get("levels", LEVELS))) != LEVELS:
        raise ValueError("Unexpected context levels")
    if not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("Invalid NLL")
    rng = np.random.default_rng(42)
    counts = rng.multinomial(sizes.size, np.full(sizes.size, 1 / sizes.size), size=50000)
    point = cast("NDArray[np.float64]", losses.sum(axis=2) / (np.log(2) * sizes.sum()))
    draws = cast("NDArray[np.float64]", (losses @ counts.T) / (np.log(2) * (counts @ sizes)))
    base = LEVELS.index(2048)
    gain = point[:, base] - point[:, -1]
    gain_draws = draws[:, base] - draws[:, -1]
    contrast = "aro_minus_olmo_gain" if names == MATCHED else "aro_minus_qwen_gain"
    return {
        **(_matched_effects(archive, losses, sizes, counts) if names == MATCHED else {}),
        "bpb": point.tolist(),
        "gain_2k_to_32k": gain.tolist(),
        "gain_ci95": np.percentile(gain_draws, [2.5, 97.5], axis=1).T.tolist(),
        contrast: (gain[:1] - gain[1:]).tolist(),
        "difference_ci95": np.percentile(
            gain_draws[:1] - gain_draws[1:], [2.5, 97.5], axis=1,
        ).T.tolist(),
        "books_improved": (losses[:, base] > losses[:, -1]).sum(axis=1).tolist(),
    }


def _cached(root: Path, file: str, digest: str, *, compressed: bool = False) -> bytes:
    """Read back the sealed token windows without contacting a model or dataset provider."""
    path = root / file
    if path.exists():
        payload = path.read_bytes()
    else:
        volume = modal.Volume.from_name(mt.DATA_VOLUME_NAME, version=2)
        payload = b"".join(volume.read_file(f"/{CACHE}/windows/{file}"))
    raw = zlib.decompress(payload) if compressed else payload
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected cached input {file}")
    if not path.exists():
        _ = path.write_bytes(payload)
    return payload


def pg19_windows(root: Path) -> list[Row]:
    """Return the same 29 verified B01 windows used by the matched length sweep."""
    payload = _cached(root, "aro.z", DIGESTS[0], compressed=True)
    return cast("dict[str, list[Row]]", json.loads(zlib.decompress(payload)))["32768"]


def _launch(root: Path, i: int, order: list[int], requested: tuple[Measurement, ...]) -> None:
    name = MODELS[i]
    dest = root / "results"
    levels: list[Measurement] = []
    for n in requested:
        path = dest / f"{name}-{n}.json"
        if path.exists():
            _ = _read_bucket(path, i, n, order)
        else:
            levels.append(n)
    if not levels:
        return
    payload = _cached(root, f"{WINDOWS[i]}.z", _digest(i), compressed=True)
    for report in cast("Iterator[dict[str, object]]", worker.remote_gen(i, payload, levels)):
        level = cast("Measurement", report["level"])
        print(name, level, report["bucket_s"], report["peak_bytes"], flush=True)  # noqa: T201
        output = dest / f"{name}-{level}.json"
        temp = output.with_suffix(".partial")
        _ = temp.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
        _ = _read_bucket(temp, i, level, order)
        if not output.exists():
            _ = temp.rename(output)
        elif _read_bucket(output, i, level, order) != report["nll"]:
            raise ValueError("Native score changed during recovery")
        else:
            temp.unlink()


@app.local_entrypoint()
def main(root: str, only: str = "", *, matched: bool = False) -> None:
    """Run the pinned comparison or resume missing levels. Use a fresh root for new measurements."""
    directory = Path(root)
    dest = directory / "results"
    dest.mkdir(parents=True, exist_ok=True)
    raw = _cached(directory, "pinned.json", PANEL)
    order = cast("dict[str, list[int]]", json.loads(raw))["complete_indices"]
    names = MATCHED if matched else NAMES
    # Leave the layerwise 32K capture last. It reduces the query tile size on this worker.
    complete: tuple[Measurement, ...] = (*CONTROLS, *LEVELS) if matched else LEVELS
    requested = complete
    if only == "controls" and matched:
        indices = [MODELS.index(name) for name in names]
        requested = CONTROLS
    elif only == "qwen" and not matched:
        indices = [1, 2]
    elif only:
        if only not in names:
            raise ValueError(f"Expected one of {names}")
        indices = [MODELS.index(only)]
    else:
        indices = [MODELS.index(name) for name in names]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_launch, directory, i, order, requested) for i in indices]
        for future in futures:
            _ = future.result()
    if not only or all((dest / f"{name}-{n}.json").exists() for name in names for n in complete):
        data = collect(directory, matched=matched)
        prefix = "matched-" if matched else ""
        _ = (directory / f"{prefix}scores.json").write_text(json.dumps(data), encoding="utf-8")
        _ = (directory / f"{prefix}summary.json").write_text(json.dumps(paired_bpb(data), indent=2), encoding="utf-8")
