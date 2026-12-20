"""Tests for ByteLevel tokenizer hygiene, Sim(N)/causality checks, and strided training."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from aro.data.scaling_corpus import (
    byte_level_unicode_to_byte,
    collect_exact_utf8_byte_prefix,
    decode_token_ids_to_bytes,
    load_phase3_tokenizer,
    require_eod_token_id,
    token_id_byte_table,
    token_utf8_byte_lengths,
    verify_byte_roundtrip_cases,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, configure_highest_precision, seed_all
from aro.train.train_lm import (
    FINEWEB_BLOCK_ZERO,
    BlockManifest,
    CudaGraphStepRunner,
    StridedBlockReader,
    measure_sim_invariance_breakdown,
    next_strided_packed_batch,
)
from tests.invariant_checks import measure_causal_leakage

if TYPE_CHECKING:
    from pathlib import Path

    from aro.train.train_lm import StridedBlock


def test_exact_utf8_byte_prefix_never_splits_characters() -> None:
    with pytest.raises(ValueError, match="positive"):
        _ = collect_exact_utf8_byte_prefix(["a"], 0)
    sel, used = collect_exact_utf8_byte_prefix(["", "ab\U0001f680", "more"], 4)
    assert sel == ["ab"]
    assert used == 2
    assert collect_exact_utf8_byte_prefix(["abcd", "efgh"], 4) == (["abcd"], 4)
    assert collect_exact_utf8_byte_prefix(["\U0001f680"], 2) == ([], 0)


def test_phase3_tokenizer_byte_exact_roundtrip_and_literal_eod(tmp_path: Path) -> None:
    """Verify byte-exact decoding, literal EOD text handling, and per-token UTF-8 byte counts."""
    docs = [
        "  Leading spaces and trailing newline.\n",
        "Photosynthesis converts sunlight and water into glucose and oxygen.",
        "Caf\u00e9 na\u00efve \u03b1+\u03b2 \U0001f680 literal <|endoftext|> marker inside text.",
    ] * 10
    tok_path = tmp_path / "p3_bpe.json"
    trained = Tokenizer(models.BPE())
    trained.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trained.train_from_iterator(
        docs,
        trainer=trainers.BpeTrainer(
            vocab_size=320,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>"],
        ),
    )
    trained.save(str(tok_path))
    assert sorted(byte_level_unicode_to_byte().values()) == list(range(256))

    tok = load_phase3_tokenizer(tok_path)
    assert require_eod_token_id(tok) == 0
    btab = token_id_byte_table(tok)
    byte_lens = token_utf8_byte_lengths(tok)
    assert byte_lens[0] == 0
    assert byte_lens == tuple(len(b) for b in btab)
    # Every single byte is a vocabulary symbol, so any text round-trips.
    assert {b for b in btab if len(b) == 1} == {bytes([i]) for i in range(256)}
    sample = "  literal <|endoftext|> \U0001f680  "
    ids = tok.encode(sample, add_special_tokens=False).ids
    assert 0 not in ids
    assert decode_token_ids_to_bytes(ids, btab) == sample.encode("utf-8")
    assert sum(byte_lens[i] for i in ids) == len(sample.encode("utf-8"))
    assert (
        verify_byte_roundtrip_cases(
            tok, [sample], eod_id=0, byte_table=btab, byte_lengths=byte_lens
        )
        == ()
    )
    # Wrong per-token byte lengths are reported as a round-trip failure.
    assert (
        len(
            verify_byte_roundtrip_cases(
                tok,
                ["abc"],
                eod_id=0,
                byte_table=btab,
                byte_lengths=[0] * len(byte_lens),
            )
        )
        == 1
    )
    no_eod = Tokenizer(models.BPE())
    no_eod.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    no_eod.train_from_iterator(
        ["hello"],
        trainer=trainers.BpeTrainer(
            vocab_size=260, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        ),
    )
    assert len(token_id_byte_table(no_eod)) == no_eod.get_vocab_size()
    with pytest.raises(ValueError, match="endoftext"):
        _ = require_eod_token_id(no_eod)


def test_eager_mode_disables_compiled_regions_and_restores_state() -> None:
    """Nested and failing eager blocks restore the model's eager flag."""
    m = AROLanguageModel(
        AROLMConfig(
            vocab_size=24,
            max_seq_len=16,
            num_channels=8,
            spatial_dim=4,
            emergent_frame_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
        )
    )
    _ = m.train()

    def compiled() -> bool:
        return m._use_compiled_regions()  # pyright: ignore[reportPrivateUsage]

    def fail_inside() -> None:
        with m.eager_mode():
            with m.eager_mode():
                assert not compiled()
            assert not compiled()
            raise RuntimeError("boom")

    assert compiled()
    with pytest.raises(RuntimeError, match="boom"):
        fail_inside()
    assert compiled()
    _ = m.eval()
    assert not compiled()


def _scale_pure_probs(
    monkeypatch: pytest.MonkeyPatch, model: AROLanguageModel, scale: float
) -> None:
    """Inject a faulty candidate whose (possibly transformed) pure probabilities are scaled by `scale`."""
    orig = model.forward_pure_probs

    def _scaled(
        token_ids: torch.Tensor,
        *,
        emb_override: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        return (
            orig(
                token_ids,
                emb_override=emb_override,
                temperature=temperature,
            )
            * scale
        )

    monkeypatch.setattr(model, "forward_pure_probs", _scaled)


_SIM_CHECK_CFG = AROLMConfig(
    vocab_size=64,
    max_seq_len=12,
    num_channels=4,
    spatial_dim=8,
    emergent_frame_dim=8,
    n_layers=1,
    n_heads=2,
    scalar_dim=4,
)


def test_sim_and_causality_checks_preserve_training_mode() -> None:
    """Sim(N) and causality checks report an invariant model and restore its training flag."""
    configure_highest_precision()
    seed_all(9)
    m1 = AROLanguageModel(_SIM_CHECK_CFG)
    _ = m1.train(mode=True)
    ev = torch.randint(0, 64, (1, 6))
    sim_ok = measure_sim_invariance_breakdown(m1, ev)
    assert math.isfinite(sim_ok.max_error)
    assert sim_ok.max_error <= 1e-4
    assert m1.training is True
    assert measure_causal_leakage(m1, ev) <= 1e-6
    assert m1.training is True
    _ = m1.eval()
    _ = measure_sim_invariance_breakdown(m1, ev)
    assert m1.training is False


def test_sim_invariance_reports_nonfinite_transforms_as_infinite_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_all(9)
    model = AROLanguageModel(_SIM_CHECK_CFG)
    _scale_pure_probs(monkeypatch, model, math.nan)
    sim_nan = measure_sim_invariance_breakdown(model, torch.randint(0, 64, (1, 6)))
    assert math.isnan(sim_nan.reflection_error)
    assert math.isinf(sim_nan.max_error)


def test_strided_manifest_schedule() -> None:
    b = FINEWEB_BLOCK_ZERO
    assert b.usable_updates == 48_828
    assert (
        b.schedule_sha256(14_650)
        == "0497f008ec83f7f5ccbd1d55bdc9e4bc46800a552902aa132c70db0137344709"
    )
    assert (
        b.schedule_sha256(43_950)
        == "a60782e945ccde27897d04a75092ad008ed6f05460dbe5c9202e6f83f0912d29"
    )
    with pytest.raises(ValueError, match="wrap"):
        _ = b.schedule_sha256(48_829)


def _make_blocks(tmp_path: Path) -> tuple[list[StridedBlock], list[torch.Tensor]]:
    blocks: list[StridedBlock] = []
    data: list[torch.Tensor] = []
    for i, count in enumerate((99, 68)):
        tokens = (torch.arange(count) * (i + 1)).to(torch.uint16)
        data.append(tokens)
        raw = tokens.numpy().tobytes()
        name = f"train{i}.bin"
        _ = (tmp_path / name).write_bytes(raw)
        blocks.append(
            replace(
                FINEWEB_BLOCK_ZERO,
                block_id=i,
                filename=name,
                binary_sha256=hashlib.sha256(raw).hexdigest(),
                token_count=count,
                streams=4,
                seq_len=4,
                previous_manifest_sha256=None if i == 0 else blocks[0].manifest_sha256,
            )
        )
    return blocks, data


def test_strided_manifest_append(tmp_path: Path) -> None:
    blocks, data = _make_blocks(tmp_path)
    original = BlockManifest((blocks[0],))
    prefix = StridedBlockReader(tmp_path, original).checkpoint(5)
    extended = original.append(blocks[1])
    reader = StridedBlockReader(tmp_path, extended)
    assert reader.checkpoint(5) == prefix
    assert len(original.blocks) == 1
    for i in range(10):
        block_id, local = (0, i) if i < 6 else (1, i - 6)
        assert extended.locate(i) == (block_id, local)
        x, y, _ = next_strided_packed_batch(data[block_id], local, 4, 4)
        xb, yb = reader.batch(i)
        assert torch.equal(x, xb)
        assert torch.equal(y, yb)
    for invalid in (-1, 10):
        with pytest.raises(IndexError):
            _ = reader.batch(invalid)
    with pytest.raises(ValueError, match="chain"):
        _ = original.append(replace(blocks[1], previous_manifest_sha256=None))
    with pytest.raises(ValueError, match="tokenizer"):
        _ = original.append(replace(blocks[1], tokenizer_sha256="f" * 64))
    _ = (tmp_path / blocks[1].filename).write_bytes(bytes(136))
    with pytest.raises(ValueError, match="SHA-256"):
        _ = StridedBlockReader(tmp_path, extended).batch(6)
    invalid_boundary = b"\x01\x00" + bytes(134)
    _ = (tmp_path / blocks[1].filename).write_bytes(invalid_boundary)
    bad = replace(blocks[1], binary_sha256=hashlib.sha256(invalid_boundary).hexdigest())
    with pytest.raises(ValueError, match="EOD"):
        _ = StridedBlockReader(tmp_path, original.append(bad)).batch(6)


@pytest.mark.parametrize(
    ("start", "end", "factor"), [(0, 6, 1), (1, 5, 2), (2, 6, 4), (6, 10, 2)]
)
def test_long_context_preserves_original_streams(
    tmp_path: Path, start: int, end: int, factor: int
) -> None:
    blocks, _ = _make_blocks(tmp_path)
    reader = StridedBlockReader(tmp_path, BlockManifest(tuple(blocks)))
    for base in range(start, end, factor):
        expected = [reader.batch(i) for i in range(base, base + factor)]
        actual = [
            reader.long_context_batch(
                i, start_update=start, end_update=end, seq_len=4 * factor
            )
            for i in reversed(range(base, base + factor))
        ]
        for x, y in actual:
            assert x.shape == y.shape == (4 // factor, 4 * factor)
            assert torch.equal(x[:, 1:], y[:, :-1])
        for col in (0, 1):
            original = torch.cat([pair[col] for pair in expected], dim=1)
            longer = torch.cat([pair[col] for pair in reversed(actual)])
            assert torch.equal(original, longer)


def test_long_context_rejects_partial_groups_and_cross_block_reads(
    tmp_path: Path,
) -> None:
    blocks, _ = _make_blocks(tmp_path)
    reader = StridedBlockReader(tmp_path, BlockManifest(tuple(blocks)))
    for length in (0, 6, 12, 32):
        with pytest.raises(ValueError, match="complete groups"):
            _ = reader.long_context_batch(
                1, start_update=1, end_update=5, seq_len=length
            )
    with pytest.raises(ValueError, match="complete groups"):
        _ = reader.long_context_batch(1, start_update=1, end_update=4, seq_len=8)
    with pytest.raises(ValueError, match="block boundary"):
        _ = reader.long_context_batch(5, start_update=4, end_update=8, seq_len=8)
    with pytest.raises(IndexError, match="interval"):
        _ = reader.long_context_batch(5, start_update=1, end_update=5, seq_len=8)


def test_graph_step_runner_rejects_nonpositive_accumulation() -> None:
    p = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="grad_accum_steps must be positive"):
        _ = CudaGraphStepRunner(
            lambda x, _y: (p * x).sum(),
            torch.optim.AdamW([p]),
            (p, p),
            grad_accum_steps=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a GPU")
@pytest.mark.parametrize("steps", [1, 3])
def test_graph_step_runner_matches_eager_gradients(steps: int) -> None:
    """Replaying the captured graph on new inputs reproduces eager (accumulated) gradients."""
    dev = torch.device("cuda")
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], device=dev))
    unused = torch.nn.Parameter(torch.ones(1, device=dev))
    opt = torch.optim.AdamW([p, unused])

    def loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return ((p * x) - y).square().sum()

    sample = torch.zeros(2, device=dev)
    runner = CudaGraphStepRunner(loss, opt, (sample, sample), grad_accum_steps=steps)
    gen = torch.Generator().manual_seed(0)
    mbs = [
        (torch.randn(2, generator=gen), torch.randn(2, generator=gen))
        for _ in range(steps)
    ]
    total = runner.forward_backward_accum(mbs)
    torch.cuda.synchronize()
    assert p.grad is not None
    graph_grad = p.grad.clone()
    assert unused.grad is None

    opt.zero_grad(set_to_none=True)
    eager_total = torch.zeros((), device=dev)
    for x, y in mbs:
        step_loss = loss(x.to(dev), y.to(dev)) / steps
        backward_loss(step_loss)
        eager_total += step_loss.detach()
    torch.testing.assert_close(graph_grad, p.grad)
    torch.testing.assert_close(total, eager_total)
    with pytest.raises(ValueError, match="microbatches"):
        _ = runner.forward_backward_accum(mbs + mbs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs require a GPU")
def test_graph_step_runner_accepts_non_contiguous_host_batches() -> None:
    dev = torch.device("cuda")
    p = torch.nn.Parameter(torch.ones(1, device=dev))

    def loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return p.sum() * (x.float().sum() - y.float().sum())

    sample = torch.zeros((3, 8), dtype=torch.long, device=dev)
    runner = CudaGraphStepRunner(loss, torch.optim.AdamW([p]), (sample, sample))
    for step in (0, 1):
        xb, yb, _ = next_strided_packed_batch(torch.arange(100), step, 3, 8)
        assert not xb.is_contiguous()
        out = runner.forward_backward(xb, yb)
        expected = float(xb.sum() - yb.sum())
        assert float(out.item()) == pytest.approx(expected)
