"""Precision, replay and non-perturbation checks for the SFT diagnostic panel."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.geometry import alg_gap_weights
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import seed_all
from aro.train import posttrain_probes as probes
from aro.train.train_lm import write_checkpoint

if TYPE_CHECKING:
    from pathlib import Path


def _model() -> AROLanguageModel:
    seed_all(19)
    return AROLanguageModel(AROLMConfig(
        vocab_size=48, num_channels=4, spatial_dim=8, n_layers=2, n_heads=2, scalar_dim=16,
        scalar_ffn_hidden_dims=(32, 32), scalar_metric_head_dims=(8, 8), readout_gap_version=2,
    ))


def _panel() -> probes.ProbePanel:
    return probes.ProbePanel("t", "d", "b", 0, (7, 8, 9, 5, 7, 8, 9, 12), (1, 1, 1, 2, 3, 2, 1, 3), (1, 4, 7))


def test_cancel_common_norm_before_rounding() -> None:
    """The complete norm erases top-token gaps for points far outside the vocabulary."""
    pred = torch.tensor([[[[10000.0, 0.0]]]])
    vocab = torch.tensor([[-0.0001, 1.0], [0.0001, 1.0], [0.0, -2.0]])
    squared = vocab.square().sum(-1)
    stats = torch.zeros(1, 2), vocab, squared, 2 * squared.mean()
    absolute = AROLanguageModel.vocab_dist_sq_from_stats(pred, stats, use_fast_hopper=False)
    signed = AROLanguageModel.vocab_dist_sq_from_stats(pred, stats, use_fast_hopper=False, omit_common_norm=True)
    ref = (pred.double() - vocab.double()).square().sum(-1) / stats[-1].double()
    assert float(absolute.min()) > 0
    assert float(signed.min()) < 0
    assert absolute.argmin().item() != ref.argmin().item() == signed.argmin().item()
    gamma = torch.tensor(2.0)
    expected = alg_gap_weights(ref, gamma.double(), log2_power=7)
    actual = alg_gap_weights(signed, gamma, log2_power=7)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-6)


def test_readout_gradient_and_action_parity() -> None:
    """The shifted score has the same value and derivative in the algebraic gap loss."""
    model = _model().double()
    x = torch.tensor([[7, 6, 0, 9, 7], [11, 4, 2, 8, 9]])
    y = x.roll(-1, dims=1)
    mask = y > 6
    model.cfg = replace(model.cfg, readout_gap_version=1)
    expected = model.forward_loss(x, y)
    original = torch.autograd.grad(expected, tuple(model.parameters()))
    model.cfg = replace(model.cfg, readout_gap_version=2)
    actual = model.forward_loss(x, y)
    shifted = torch.autograd.grad(actual, tuple(model.parameters()))
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    for before, after in zip(original, shifted, strict=True):
        torch.testing.assert_close(before, after, rtol=1e-9, atol=1e-10)
    log_probs = model.forward(x)
    chosen = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(-chosen, model.forward_token_nll(x, y, max_chunk_tokens=3))
    torch.testing.assert_close(chosen[mask], model.forward_action_log_probs(x, y, mask, chunk_size=2))
    torch.testing.assert_close(chosen[mask], model.forward_action_log_probs(x, y, mask.nonzero(), chunk_size=3))


def test_gap_mode_reload_and_generation(tmp_path: Path) -> None:
    """Exercise historical defaults and explicit new checkpoints through the real loader."""
    model = _model().eval()
    path = tmp_path / "test.pt"
    cfg = asdict(model.cfg)
    write_checkpoint(path, {"model_kind": "aro", "model_cfg": cfg, "state_dict": model.state_dict()})
    loaded = load_checkpoint(path).model
    assert loaded.cfg.readout_gap_version == 2
    x = torch.tensor([[8, 5, 2, 0, 11, 7, 9]])
    expected = model.forward_pure_probs(x)
    torch.testing.assert_close(loaded.forward_pure_probs(x), expected, atol=0, rtol=0)
    session = StaticInferenceSession(loaded)
    torch.testing.assert_close(session.forward_tail_probs(x, n_tail=3), expected[:, -3:])
    first, state = session.prefill(x[:, :-1], max_capacity=x.size(1))
    torch.testing.assert_close(first, expected[:, -2])
    torch.testing.assert_close(session.decode_step_probs(x[:, -1:], state), expected[:, -1])
    del cfg["readout_gap_version"]
    assert AROLMConfig.from_dict(cfg).readout_gap_version == 1
    with pytest.raises(ValueError, match="gap version"):
        _ = replace(loaded.cfg, readout_gap_version=99)


def test_raw_panel_freezes_whole_document(tmp_path: Path) -> None:
    """Reject extra bytes, unknown IDs and insufficient within-document runs."""
    raw = tmp_path / "dev.bin"
    lengths = tmp_path / "lengths"
    _ = raw.write_bytes(struct.pack("<10H", 2, 1, 0, 2, 3, 2, 3, 1, 1, 1))
    _ = lengths.write_bytes(struct.pack("<4H", 0, 2, 4, 1))
    panel = probes.load_probe_panel(raw, lengths, "tok", offset=0, length=5)
    assert panel.offset == 3
    assert panel.ids == (2, 3, 2, 3, 1, 1)
    assert panel.byte_lengths == (4, 1, 4, 1, 2, 2)
    assert panel.frequent == (1, 2, 3)
    assert replace(panel, transform_seed=5).digest() != panel.digest()
    assert replace(panel, tokenizer_sha256="other").digest() != panel.digest()
    with pytest.raises(ValueError, match="No complete"):
        _ = probes.load_probe_panel(raw, lengths, "tok", offset=0, length=8)
    _ = raw.write_bytes(struct.pack("<3H", 5, 0, 1))
    with pytest.raises(ValueError, match="invalid diagnostic"):
        _ = probes.load_probe_panel(raw, lengths, "tok", offset=0, length=2)
    _ = raw.write_bytes(b"broken!")
    with pytest.raises(ValueError, match="Truncated"):
        _ = probes.load_probe_panel(raw, lengths, "tok", offset=0, length=2)


def test_probe_does_not_mutate_model_or_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914
    """Exercise the warning-band control, exact accounting, state preservation and readback."""
    model = _model()
    panel = _panel()
    series = probes.ProbeSeries(panel, model, tmp_path)
    model.token_emb.grad = torch.ones_like(model.token_emb)
    before = torch.random.get_rng_state()
    monkeypatch.setattr(probes, "SIM_WARNING", 0.0)
    entry = series.record(model, 0)
    assert model.training
    assert torch.equal(before, torch.random.get_rng_state())
    assert bool(torch.all(model.token_emb.grad == 1))
    assert entry["panel_sha256"] == panel.digest()
    report = cast("dict[str, object]", json.loads((tmp_path / str(entry["path"])).read_bytes()))
    sim = cast("dict[str, object]", report["sim"])
    fp64 = cast("dict[str, float]", sim["matched_fp64"])
    assert fp64["translation"] < 1e-10
    assert fp64["translation_rounded_fp32"] > 0
    assert float(str(sim["max_error"])) < probes.SIM_LIMIT
    ctx = cast("dict[str, dict[str, object]]", report["contexts"])["7"]
    assert float(str(ctx["reconstruction_max_abs"])) < 1e-6
    readout = cast("dict[str, object]", ctx["readout"])
    buckets = cast("dict[str, dict[str, float]]", readout["buckets"])
    assert buckets["all"]["count"] == 7
    assert buckets["all"]["bytes"] == 13
    assert buckets["recent_bigram"]["count"] == 2
    assert buckets["absent_bigram"]["count"] == 5
    total = buckets["frequent"]["sum_nll"] + buckets["rare"]["sum_nll"]
    assert math.isclose(total, buckets["all"]["sum_nll"])
    assert math.isclose(buckets["all"]["bpb"], total / (13 * math.log(2)))
    assert math.isclose(buckets["all"]["ppl"], math.exp(total / 7))
    geometry = cast("dict[str, object]", report["geometry"])
    assert cast("dict[str, float]", geometry["cumulative"])["rel_step_rho"] == 0
    layer = cast("list[dict[str, object]]", ctx["layers"])[0]
    stats = cast("dict[str, dict[str, list[float]]]", layer["head_statistics"])["0:7"]
    for head in range(2):
        terms = ("scalar_d2", "temporal_d2", "spatial_d2", "role_shift_d2")
        assert math.isclose(sum(stats[k][head] for k in terms), stats["total_d2"][head], rel_tol=2e-6)
        assert 0 <= stats["normalized_entropy"][head] <= 1
        assert 0 <= stats["lag_q50"][head] <= stats["lag_q90"][head] <= stats["lag_q99"][head] <= 6
        assert stats["mass_beyond_128"][head] == 0
    with pytest.raises(ValueError, match="overwrite"):
        _ = series.record(model, 0)
    monkeypatch.setattr(probes, "SIM_LIMIT", 0.0)
    with pytest.raises(ValueError, match="invariance gate"):
        _ = series.record(model, 1)
    assert not json.loads((tmp_path / "probe_000001.json").read_bytes())["qualified"]


def test_bad_probe_rejected() -> None:
    """Admission fails on wrong precision or malformed masks."""
    model = _model().eval()
    panel = _panel()
    old = model.token_emb.detach()
    with pytest.raises(ValueError, match="window"):
        _ = probes.measure_probe(model, replace(panel, ids=(0, *panel.ids[1:])), old, old)
    with pytest.raises(ValueError, match="lengths"):
        _ = probes.measure_probe(model, replace(panel, byte_lengths=()), old, old)
    with pytest.raises(ValueError, match="FP32"):
        _ = probes.measure_probe(model.double(), panel, old, old)
    assert not model.training
