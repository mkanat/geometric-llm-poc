from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import torch

from aro.data.corpus import CorpusConfig, download_prefix, prepare_corpus
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.train.train_lm import (
    LMTrainConfig,
    build_matched_lm_pair,
    train_language_model,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_download_prefix_and_prepare_corpus(tmp_path: Path) -> None:
    sample_text = (
        "Once upon a time Lily saw a red apple and a yellow banana in the forest.\n"
        + "The zebra ran past the big river while Tom ate warm soup.\n"
    ) * 40
    payload = sample_text.encode("utf-8")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(206, content=payload)

    transport = httpx.MockTransport(handler)
    dest = tmp_path / "dl" / "sample.txt"
    n_written = download_prefix(
        "https://example.test/sample.txt",
        dest,
        max_bytes=200,
        transport=transport,
    )
    assert n_written == 200
    assert dest.read_bytes() == payload[:200]

    # Exercise exact-chunk break when content exceeds max_bytes across multiple chunks
    big_payload = b"a" * 150_000

    def big_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(206, content=big_payload)

    dest2 = tmp_path / "dl" / "big.txt"
    n_big = download_prefix(
        "https://example.test/big.txt",
        dest2,
        max_bytes=70_000,
        transport=httpx.MockTransport(big_handler),
    )
    assert n_big == 70_000

    # Prepare corpus using mock HTTP transport, then test idempotent cache reuse
    cfg = CorpusConfig(
        data_dir=tmp_path / "corpus",
        vocab_size=64,
        max_train_bytes=len(payload),
        max_val_bytes=len(payload) // 2,
    )
    art1 = prepare_corpus(cfg, transport=transport)
    assert art1.train_tokens > 32
    assert art1.val_tokens > 16
    assert art1.tokenizer_path.exists()

    # Second call reuses existing files (covering all cached branches)
    art2 = prepare_corpus(cfg, transport=transport)
    assert art2.train_tokens == art1.train_tokens
    assert art2.val_tokens == art1.val_tokens


def test_train_lm_aro_and_gpt_end_to_end(tmp_path: Path) -> None:
    sample_text = (
        "Once upon a time a little girl named Lily saw a red apple and a sweet banana. "
        + "The big dog ran to the park and found warm soup by the green forest.\n"
    ) * 60
    payload = sample_text.encode("utf-8")

    transport = httpx.MockTransport(lambda _req: httpx.Response(206, content=payload))
    art = prepare_corpus(
        CorpusConfig(
            data_dir=tmp_path / "data",
            vocab_size=64,
            max_train_bytes=len(payload),
            max_val_bytes=len(payload) // 2,
        ),
        transport=transport,
    )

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
    gpt = StandardGPTBaseline(
        GPTConfig(
            vocab_size=64,
            max_seq_len=16,
            d_model=16,
            n_layers=2,
            n_heads=2,
            ffn_mult=2,
        )
    )

    train_cfg_aro = LMTrainConfig(
        train_bin=art.train_bin,
        val_bin=art.val_bin,
        tokenizer_path=art.tokenizer_path,
        checkpoint_path=tmp_path / "ckpt" / "aro.pt",
        history_path=tmp_path / "ckpt" / "aro.json",
        seq_len=12,
        batch_size=4,
        steps=4,
        eval_every=2,
        eval_batches=2,
        warmup_steps=2,
        precision="fp64",
        device="cpu",
        num_threads=2,
    )
    sum_aro = train_language_model(aro, "aro", train_cfg_aro)
    assert sum_aro.precision == "fp64"
    assert sum_aro.device == "cpu"
    assert sum_aro.sim_invariance_error is not None
    assert sum_aro.sim_invariance_error < 1e-10
    assert (tmp_path / "ckpt" / "aro.pt").exists()
    assert (tmp_path / "ckpt" / "aro.json").exists()

    train_cfg_gpt = LMTrainConfig(
        train_bin=art.train_bin,
        val_bin=art.val_bin,
        tokenizer_path=art.tokenizer_path,
        checkpoint_path=tmp_path / "ckpt" / "gpt.pt",
        history_path=None,
        seq_len=12,
        batch_size=4,
        steps=3,
        eval_every=2,
        eval_batches=2,
        warmup_steps=1,
        precision="fp32",
        device="auto",
        num_threads=2,
    )
    sum_gpt = train_language_model(
        gpt,
        "gpt",
        train_cfg_gpt,
        prompts=["Once upon a time"],
        forward_fn=gpt.forward,
    )
    assert sum_gpt.sim_invariance_error is None
    assert sum_gpt.final_val_ppl >= 1.0

    # Exercise matched LM pair factory
    m_aro, m_gpt = build_matched_lm_pair(vocab_size=128, max_seq_len=32)
    p_aro = sum(p.numel() for p in m_aro.parameters())
    p_gpt = sum(p.numel() for p in m_gpt.parameters())
    assert abs(p_aro - p_gpt) / max(p_aro, p_gpt) < 0.25
    assert m_aro.forward(torch.randint(0, 128, (1, 8))).shape == (1, 8, 128)
