"""Score the pinned matched PG-19 panel on three independent, short-lived H100 workers."""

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
from tools.build_context_panel import BOOKS_SHA, LEVELS, TOKENIZERS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray


PANEL = "cec8d11787809fae67a49b2611821e32d033fa21fdcbfedd85176425c06f0776"
NAMES = tuple(TOKENIZERS)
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
)
DIGESTS = (
    "579ea551ad6623dc6c4eceddd53bad3efa0416652ac007373c9035418a93cfe8",
    "424611ec4774555d52979ceda8a81382ce07c6f18b9be119da350ee23124a368",
    "8e6a113b16987051d303986bb0dfffc75244e044abf901870c80205c0e955c83",
)
CACHE = "eval_cache/context_cd2_v1"
REFERENCE = (192.291918, 158.215770, 167.865945)
type Row = tuple[int, list[int], int]
type Forward = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
app = modal.App("aro-context-cd2")
image = mt.build_modal_image(("transformers==5.27.1", "tokenizers==0.23.3"))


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


def _disable_gqa(*_args: object) -> bool:
    return False


def _load(i: int) -> Forward | StaticInferenceSession:
    if i == 0:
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


def _layerwise(session: StaticInferenceSession, rows: list[Row], total: int) -> list[float]:
    """Reuse a single layer graph over all 29 documents, then release its private pool."""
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
    scores: list[float] = []
    for j, (_, ids, k) in enumerate(rows):
        width = total + 1 - len(ids) + k
        pts = session.tail_points_from_states(xs[j:j + 1], ss[j:j + 1], starts, n_tail=width)
        lp = session._log_probs_from_points(pts)[:, :k]  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
        if j == 0 and not torch.equal(reference, lp):
            raise ValueError("Layerwise graph differs from eager output")
        if not torch.isfinite(lp).all() or lp.logsumexp(-1).abs().max() > 1e-4:
            raise ValueError("Invalid long-context distribution")
        scores.append(float(-lp.gather(-1, tokens.new_tensor(ids[-k:]).view(1, k, 1)).double().sum()))
    return scores


def _bucket(forward: Forward | StaticInferenceSession, rows: list[Row]) -> list[float]:
    """Right padding never precedes a scored token. Replay a fixed graph for each document."""
    total = max(len(ids) for _, ids, _ in rows) - 1
    if isinstance(forward, StaticInferenceSession) and total > 24576:
        return _layerwise(forward, rows, total)
    labels = max(k for _, _, k in rows)
    width = total - min(len(ids) - k - 1 for _, ids, k in rows)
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
        return torch.stack((-lp.gather(-1, y).flatten(), lp.logsumexp(-1).flatten()))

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
    return [float(scores[j, 0, :k].sum()) for j, (_, _, k) in enumerate(rows)]


@app.function(
    image=image, gpu=mt.DEFAULT_MODAL_GPU, timeout=1250, min_containers=0,
    max_containers=3, scaledown_window=2, cpu=4, memory=16384,
    volumes={
        "/runs": modal.Volume.from_name("aro-runs", version=2).with_mount_options(read_only=True),
        "/data": modal.Volume.from_name("aro-data", version=2).with_mount_options(read_only=True),
    },
)
def worker(i: int, payload: bytes, levels: list[int]) -> Iterator[dict[str, object]]:
    """Qualify the pinned native case first. Stream each completed bucket for recovery."""
    start = time.monotonic()
    raw = zlib.decompress(payload)
    if hashlib.sha256(raw).hexdigest() != DIGESTS[i]:
        raise ValueError("Panel mismatch")
    rows = cast("dict[str, list[Row]]", json.loads(raw))
    if i == 2:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(mode=i == 2)
    configure_highest_precision()
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_name()
    if "H100" not in gpu:
        raise ValueError(gpu)
    forward = _load(i)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for n in dict.fromkeys([2048, *levels]):
        t = time.monotonic()
        batch = rows[str(n)]
        with torch.inference_mode(), torch.cuda.stream(stream), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            scores = _bucket(forward, batch)
        if n == 2048 and abs(scores[0] - REFERENCE[i]) > 0.02:
            raise ValueError(f"CPU reference mismatch {scores[0]}")
        elapsed = time.monotonic() - start
        yield {
            "panel": PANEL, "name": NAMES[i], "level": n, "payload": DIGESTS[i],
            "weights": WEIGHTS[i], "gpu": gpu, "torch": str(torch.__version__),
            "elapsed": elapsed, "bucket_s": time.monotonic() - t,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "ids": [r[0] for r in batch], "nll": scores,
        }
        _ = gc.collect()
        torch.cuda.empty_cache()


def _read_bucket(path: Path, i: int, level: int, order: list[int]) -> list[float]:
    record = cast("dict[str, object]", json.loads(path.read_bytes()))
    expected = {
        "name": NAMES[i], "weights": WEIGHTS[i], "payload": DIGESTS[i], "panel": PANEL,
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


def collect(root: Path) -> dict[str, object]:
    """Produce a small, text-free score archive in panel order, verifying all receipts."""
    path = root / "pinned.json"
    if sha256_file(path) != PANEL:
        raise ValueError("Wrong evaluation panel")
    panel = cast("_Panel", json.loads(path.read_bytes(), object_hook=lambda d: SimpleNamespace(**d)))
    order = panel.complete_indices
    sizes = [panel.books[j].target.utf8_bytes for j in order]
    if len(order) != 29 or sum(sizes) != 5709:
        raise ValueError("Unexpected panel exposure")
    scores = {
        name: [
            _read_bucket(root / "results" / f"{name}-{n}.json", i, n, order) for n in LEVELS
        ]
        for i, name in enumerate(NAMES)
    }
    return {
        "panel_sha256": PANEL, "models": NAMES, "levels": LEVELS, "books": order,
        "target_bytes": sizes, "nll": scores, "weights": WEIGHTS, "payload_sha256": DIGESTS,
    }


def paired_bpb(archive: dict[str, object]) -> dict[str, object]:
    """Resample books together, including the byte denominator in each replicate."""
    sizes = np.asarray(archive["target_bytes"], dtype=np.float64)
    table = cast("dict[str, list[list[float]]]", archive["nll"])
    losses = np.asarray([table[name] for name in NAMES], dtype=np.float64)
    if losses.shape != (len(NAMES), len(LEVELS), sizes.size) or not np.all(sizes > 0):
        raise ValueError("Wrong dimensions or empty targets")
    if not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("Invalid NLL")
    rng = np.random.default_rng(42)
    counts = rng.multinomial(sizes.size, np.full(sizes.size, 1 / sizes.size), size=50000)
    point = cast("NDArray[np.float64]", losses.sum(axis=2) / (np.log(2) * sizes.sum()))
    draws = cast("NDArray[np.float64]", (losses @ counts.T) / (np.log(2) * (counts @ sizes)))
    base = LEVELS.index(2048)
    gain = point[:, base] - point[:, -1]
    gain_draws = draws[:, base] - draws[:, -1]
    return {
        "bpb": point.tolist(),
        "gain_2k_to_32k": gain.tolist(),
        "gain_ci95": np.percentile(gain_draws, [2.5, 97.5], axis=1).T.tolist(),
        "aro_minus_qwen_gain": (gain[:1] - gain[1:]).tolist(),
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


def _launch(root: Path, i: int, order: list[int]) -> None:
    name = NAMES[i]
    dest = root / "results"
    levels: list[int] = []
    for n in LEVELS:
        path = dest / f"{name}-{n}.json"
        if path.exists():
            _ = _read_bucket(path, i, n, order)
        else:
            levels.append(n)
    if not levels:
        return
    payload = _cached(root, f"{name}.z", DIGESTS[i], compressed=True)
    for report in cast("Iterator[dict[str, object]]", worker.remote_gen(i, payload, levels)):
        level = cast("int", report["level"])
        print(name, level, report["bucket_s"], report["peak_bytes"], flush=True)  # noqa: T201
        output = dest / f"{name}-{level}.json"
        temp = output.with_suffix(".partial")
        _ = temp.write_text(json.dumps(report, sort_keys=True), encoding="utf-8")
        _ = _read_bucket(temp, i, level, order)
        if not output.exists():
            _ = temp.rename(output)
        elif _read_bucket(output, i, level, order) != report["nll"]:
            raise ValueError("Native score changed during recovery")


@app.local_entrypoint()
def main(root: str, only: str = "") -> None:
    """Run the pinned comparison or resume missing levels. Use a fresh root for new measurements."""
    directory = Path(root)
    dest = directory / "results"
    dest.mkdir(parents=True, exist_ok=True)
    raw = _cached(directory, "pinned.json", PANEL)
    order = cast("dict[str, list[int]]", json.loads(raw))["complete_indices"]
    indices = [NAMES.index(only)] if only and only != "qwen" else list(range(1 if only else 0, 3))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(_launch, directory, i, order) for i in indices]
        for future in futures:
            _ = future.result()
    if not only or all((dest / f"{name}-{n}.json").exists() for name in NAMES for n in LEVELS):
        data = collect(directory)
        _ = (directory / "scores.json").write_text(json.dumps(data), encoding="utf-8")
        _ = (directory / "summary.json").write_text(json.dumps(paired_bpb(data), indent=2), encoding="utf-8")
