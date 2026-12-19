from __future__ import annotations

import copy
import json
import math
from typing import TYPE_CHECKING, cast

import httpx
import pytest
import torch
from tokenizers import Tokenizer, models

from aro.data.corpus import (
    CorpusConfig,
    download_prefix,
    encode_file_to_bin,
    prepare_corpus,
    train_bpe_tokenizer,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, compute_lm_loss
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.train.train_lm import (
    LMTrainConfig,
    build_matched_lm_pair,
    evaluate_lm,
    load_token_tensor,
    train_language_model,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from aro.train.train_lm import LMTrainSummary

_SAMPLE_TEXT = (
    "Once upon a time a little girl named Lily saw a red apple and a sweet banana. "
    + "The big dog ran to the park and found warm soup by the green forest.\n"
) * 60


@pytest.fixture
def restore_torch_threads() -> Iterator[None]:
    """Training sets the global torch thread count; keep it from leaking into other tests."""
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def _serving(
    payload: bytes, requests: list[httpx.Request]
) -> Callable[[httpx.Request], httpx.Response]:
    """Fake HTTP server (the network boundary) that records each request."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(206, content=payload)

    return handler


def test_download_prefix_stops_at_max_bytes(tmp_path: Path) -> None:
    payload = _SAMPLE_TEXT.encode("utf-8")
    requests: list[httpx.Request] = []
    dest = tmp_path / "dl" / "sample.txt"
    n_written = download_prefix(
        "https://example.test/sample.txt",
        dest,
        max_bytes=200,
        transport=httpx.MockTransport(_serving(payload, requests)),
    )
    assert n_written == 200
    assert dest.read_bytes() == payload[:200]
    assert requests[0].headers["Range"] == "bytes=0-199"

    # A body spanning several stream chunks is still cut at exactly max_bytes.
    big = b"a" * 150_000
    dest2 = tmp_path / "dl" / "big.txt"
    n_big = download_prefix(
        "https://example.test/big.txt",
        dest2,
        max_bytes=70_000,
        transport=httpx.MockTransport(_serving(big, [])),
    )
    assert n_big == 70_000
    assert dest2.stat().st_size == 70_000


def test_download_prefix_raises_on_http_error(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda _req: httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        _ = download_prefix(
            "https://example.test/missing.txt",
            tmp_path / "x.txt",
            max_bytes=10,
            transport=transport,
        )


def test_prepare_corpus_builds_lossless_bins_and_reuses_cache(tmp_path: Path) -> None:
    payload = _SAMPLE_TEXT.encode("utf-8")
    requests: list[httpx.Request] = []
    transport = httpx.MockTransport(_serving(payload, requests))
    cfg = CorpusConfig(
        data_dir=tmp_path / "corpus",
        vocab_size=64,
        max_train_bytes=len(payload),
        max_val_bytes=len(payload) // 2,
    )
    art1 = prepare_corpus(cfg, transport=transport)
    assert len(requests) == 2  # train + val
    tok = Tokenizer.from_file(str(art1.tokenizer_path))
    assert tok.get_vocab_size() <= 64
    for txt, bin_path, n_tokens in (
        (art1.train_txt, art1.train_bin, art1.train_tokens),
        (art1.val_txt, art1.val_bin, art1.val_tokens),
    ):
        ids = load_token_tensor(bin_path)
        assert len(ids) == n_tokens
        assert tok.decode([int(i) for i in ids]) == txt.read_text(encoding="utf-8")
    assert art1.val_txt.stat().st_size == len(payload) // 2

    # Second call reuses every cached artifact without touching the network.
    art2 = prepare_corpus(cfg, transport=transport)
    assert len(requests) == 2
    assert art2 == art1


@pytest.fixture(scope="module")
def lm_corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("lm_corpus")
    txt = root / "train.txt"
    _ = txt.write_text(_SAMPLE_TEXT, encoding="utf-8")
    tok_path = root / "tokenizer.json"
    bin_path = root / "train.bin"
    _ = encode_file_to_bin(
        txt, train_bpe_tokenizer([txt], tok_path, vocab_size=64), bin_path
    )
    return bin_path, tok_path


def _lm_cfg(
    corpus: tuple[Path, Path], ckpt: Path, **overrides: object
) -> LMTrainConfig:
    bin_path, tok_path = corpus
    base = LMTrainConfig(
        train_bin=bin_path,
        val_bin=bin_path,
        tokenizer_path=tok_path,
        checkpoint_path=ckpt,
        seq_len=12,
        batch_size=4,
        steps=4,
        eval_every=2,
        eval_batches=2,
        warmup_steps=2,
        device="cpu",
        num_threads=1,
    )
    return copy.replace(base, **overrides)


def _tiny_gpt() -> StandardGPTBaseline:
    _ = torch.default_generator.manual_seed(0)
    return StandardGPTBaseline(
        GPTConfig(
            vocab_size=64, max_seq_len=16, d_model=16, n_layers=2, n_heads=2, ffn_mult=2
        )
    )


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    payload = cast("dict[str, object]", torch.load(path, weights_only=True))
    return cast("dict[str, torch.Tensor]", payload["state_dict"])


@pytest.mark.usefixtures("restore_torch_threads")
def test_train_aro_fp64_is_sim_invariant_and_checkpointed(
    tmp_path: Path, lm_corpus: tuple[Path, Path]
) -> None:
    _ = torch.default_generator.manual_seed(0)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=64,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            n_layers=2,
            n_heads=2,
            scalar_dim=16,
        )
    )
    ckpt = tmp_path / "ckpt" / "aro.pt"
    hist = tmp_path / "ckpt" / "aro.json"
    summary = train_language_model(
        aro, "aro", _lm_cfg(lm_corpus, ckpt, history_path=hist, precision="fp64")
    )
    assert summary.sim_invariance_error is not None
    assert summary.sim_invariance_error < 1e-10
    assert all(p.dtype == torch.float64 for p in aro.parameters())
    assert [h.step for h in summary.history] == [1, 2, 4]
    assert summary.tokens_seen == 4 * 4 * 12
    assert summary.final_val_loss == summary.history[-1].val_loss
    saved = _load_state(ckpt)
    for k, v in cast("dict[str, torch.Tensor]", aro.state_dict()).items():
        assert torch.equal(saved[k], v), k
    hist_json = cast("dict[str, object]", json.loads(hist.read_text(encoding="utf-8")))
    assert hist_json["final_val_loss"] == summary.final_val_loss


@pytest.mark.usefixtures("restore_torch_threads")
def test_train_gpt_is_deterministic_and_samples_prompts(
    tmp_path: Path, lm_corpus: tuple[Path, Path]
) -> None:
    runs: list[LMTrainSummary] = []
    for name in ("a", "b"):
        gpt = _tiny_gpt()
        summary = train_language_model(
            gpt,
            "gpt",
            _lm_cfg(lm_corpus, tmp_path / f"{name}.pt", steps=3),
            prompts=["Once upon a time"],
            forward_fn=gpt.forward,
        )
        runs.append(summary)
    a, b = runs
    assert a.sim_invariance_error is None
    assert set(a.samples) == {"Once upon a time"}
    assert a.final_val_ppl == pytest.approx(math.exp(a.final_val_loss))
    assert [(h.train_loss, h.val_loss) for h in a.history] == [
        (h.train_loss, h.val_loss) for h in b.history
    ]
    assert a.samples == b.samples
    state_a, state_b = _load_state(tmp_path / "a.pt"), _load_state(tmp_path / "b.pt")
    assert all(torch.equal(v, state_b[k]) for k, v in state_a.items())


def test_matched_lm_pair_has_comparable_parameter_counts() -> None:
    m_aro, m_gpt = build_matched_lm_pair(vocab_size=128, max_seq_len=32)
    p_aro = sum(p.numel() for p in m_aro.parameters())
    p_gpt = sum(p.numel() for p in m_gpt.parameters())
    assert abs(p_aro - p_gpt) / max(p_aro, p_gpt) < 0.05
    assert m_aro.cfg.vocab_size == m_gpt.cfg.vocab_size == 128


def test_prepare_corpus_external_tokenizer(tmp_path: Path) -> None:

    vocab = {str(i): i for i in range(65536)}
    vocab["x"] = len(vocab)
    external = tmp_path / "external.json"
    Tokenizer(models.BPE(vocab, [])).save(str(external))
    for split in ("train", "val"):
        _ = (tmp_path / f"{split}.txt").write_text("xxx", encoding="utf-8")
    artifacts = prepare_corpus(CorpusConfig(data_dir=tmp_path, tokenizer_path=external))
    assert artifacts.token_dtype == "uint32"  # noqa: S105
    assert artifacts.vocab_size == 65537
    data = load_token_tensor(artifacts.train_bin)
    torch.testing.assert_close(data.long(), torch.full((3,), 65536))


def _write_u32(path: Path, values: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"".join(v.to_bytes(4, "little") for v in values))


def test_load_token_tensor_uses_recorded_dtype(tmp_path: Path) -> None:
    values = [70000, 1, 65536]
    from_manifest = tmp_path / "packed" / "train.bin"
    _write_u32(from_manifest, values)
    _ = (from_manifest.parent / "manifest.json").write_text(
        json.dumps({"token_dtype": "uint32"}), encoding="utf-8"
    )
    from_sidecar = tmp_path / "raw" / "train.bin"
    _write_u32(from_sidecar, values)
    _ = from_sidecar.with_suffix(".bin.dtype").write_text("uint32", encoding="ascii")
    for path in (from_manifest, from_sidecar):
        assert torch.equal(load_token_tensor(path).long(), torch.tensor(values))
    # Unversioned data keeps the historical uint16 interpretation.
    legacy = tmp_path / "legacy" / "train.bin"
    _write_u32(legacy, [3, 4])
    assert torch.equal(load_token_tensor(legacy).long(), torch.tensor([3, 0, 4, 0]))


def test_load_token_tensor_rejects_unknown_dtype_and_truncated_files(
    tmp_path: Path,
) -> None:
    path = tmp_path / "train.bin"
    _ = path.write_bytes(b"\x01\x00\x02")
    with pytest.raises(ValueError, match="Unsupported token dtype"):
        _ = load_token_tensor(path, token_dtype="int8")  # noqa: S106
    with pytest.raises(ValueError, match="Truncated token file"):
        _ = load_token_tensor(path)


def test_evaluate_lm_large_vocab_aro_matches_full_log_prob_loss(tmp_path: Path) -> None:
    _ = torch.default_generator.manual_seed(0)
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=5000,
            spatial_dim=4,
            num_channels=8,
            n_layers=1,
            n_heads=2,
            max_seq_len=16,
            readout_mode="alg_gap",
        )
    )
    seq_len = 12
    # A split of exactly seq_len + 1 tokens leaves one window, so every batch row is known.
    data = torch.randint(0, 5000, (seq_len + 1,))
    cfg = LMTrainConfig(
        train_bin=tmp_path / "unused.bin",
        val_bin=tmp_path / "unused.bin",
        tokenizer_path=tmp_path / "unused.json",
        checkpoint_path=tmp_path / "unused.pt",
        seq_len=seq_len,
        batch_size=2,
        eval_batches=2,
        device="cpu",
    )
    loss = evaluate_lm(model, data, cfg)
    with torch.no_grad():
        x = data[:-1].unsqueeze(0).expand(2, -1)
        y = data[1:].unsqueeze(0).expand(2, -1)
        log_probs = model.forward(x)
        expected = compute_lm_loss(
            log_probs.reshape(-1, 5000), y.reshape(-1), already_log_probs=True
        )
    assert loss == pytest.approx(float(expected), rel=1e-5)


def test_prepare_corpus_accepts_its_own_cached_tokenizer(tmp_path: Path) -> None:
    for split in ("train", "val"):
        _ = (tmp_path / f"{split}.txt").write_text(_SAMPLE_TEXT, encoding="utf-8")
    first = prepare_corpus(CorpusConfig(data_dir=tmp_path, vocab_size=64))
    tok_bytes = first.tokenizer_path.read_bytes()
    train_bytes = first.train_bin.read_bytes()
    first.train_bin.unlink()
    second = prepare_corpus(
        CorpusConfig(
            data_dir=tmp_path, vocab_size=64, tokenizer_path=first.tokenizer_path
        )
    )
    assert second.tokenizer_path.read_bytes() == tok_bytes
    assert second.train_bin.read_bytes() == train_bytes
