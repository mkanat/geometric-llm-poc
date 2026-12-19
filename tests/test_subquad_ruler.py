"""Tests for the pure-algebraic rational subquadratic time ruler.

Covers training, static prefill, incremental decode, midpoint refinement, causality,
Sim(N) invariance, and checkpoint round-trip.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest
import torch

from aro.geometry import (
    random_orthogonal,
    rational_subquad_tau,
    time_ruler_dist_sq,
    time_ruler_matrix,
)
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import backward_loss, seed_all
from aro.static_parity import verify_trained_static_parity_v2
from aro.train.scaling_runner import ScalingJobSpec, save_inference_checkpoint
from tests.invariant_checks import audit_pure_forward_ops

if TYPE_CHECKING:
    from pathlib import Path


def _small_subquad_cfg(*, midpoint_refinement: bool = False) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32,
        max_seq_len=24,
        num_channels=8,
        spatial_dim=8,
        n_layers=2,
        n_heads=4,
        scalar_dim=16,
        scalar_mult=2,
        dropout=0.0,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        attn_weight_norm="algebraic",
        attn_log2_power=4,
        gate_mode="algebraic",
        readout_mode="alg_gap",
        readout_log2_power=5,
        scalar_separate_qk=True,
        midpoint_refinement=midpoint_refinement,
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=4,
        witness_window=4,
        emergent_frame_dim=8,
        emergent_frame_method="qr",
    )


def test_rational_subquad_formula_and_gradients() -> None:
    u = torch.tensor([-2.0, 0.0, 1.5], dtype=torch.float64, requires_grad=True)
    tau = rational_subquad_tau(u)
    assert abs(float(tau[1].item()) - 256.0) < 1e-12
    assert bool((tau > 0.0).all().item())
    expected = 256.0 * (u + torch.sqrt(1.0 + u * u))
    assert float((tau - expected).abs().max().item()) < 1e-12

    phi = time_ruler_matrix(16, mode="rational_subquad", dtype=torch.float64)
    phi_lin = time_ruler_matrix(16, mode="linear", dtype=torch.float64)
    assert float((phi - phi_lin).abs().max().item()) <= 1e-15

    gamma_t = torch.tensor([0.05, 0.1, 0.2], dtype=torch.float64).view(1, 3, 1, 1)
    d_scale = torch.full((1, 3, 16, 1), 2.5, dtype=torch.float64)
    d2 = time_ruler_dist_sq(
        gamma_t, d_scale, phi.view(1, 1, 16, 16), tau.view(1, 3, 1, 1)
    )
    ref = ((gamma_t * d_scale * phi.view(1, 1, 16, 16)) ** 2) / (
        1.0 + phi.view(1, 1, 16, 16) / tau.view(1, 3, 1, 1)
    )
    assert float((d2 - ref).abs().max().item()) < 1e-12
    backward_loss(d2.sum())
    assert u.grad is not None
    assert bool(torch.isfinite(u.grad).all().item())


@pytest.fixture(scope="module")
def subquad_fp64_model() -> AROLanguageModel:
    seed_all(11)
    model = AROLanguageModel(_small_subquad_cfg()).to(torch.float64).eval()
    with torch.no_grad():
        for layer in model.aro_layers:
            assert layer.attn.time_ruler_tau_raw is not None
            _ = layer.attn.time_ruler_tau_raw.copy_(
                torch.tensor([-0.7, 0.0, 0.4, 1.2], dtype=torch.float64)
            )
    return model


def _probe_ids() -> torch.Tensor:
    return torch.randint(0, 32, (2, 16), generator=torch.Generator().manual_seed(3))


def test_rational_subquad_forward_has_no_transcendentals(
    subquad_fp64_model: AROLanguageModel,
) -> None:
    ids = _probe_ids()
    _, audit64 = audit_pure_forward_ops(
        lambda: subquad_fp64_model.forward_pure_probs(ids), expected_dtype=torch.float64
    )
    assert audit64.transcendental_ops == ()
    seed_all(12)
    m32 = AROLanguageModel(_small_subquad_cfg()).eval()
    _, audit32 = audit_pure_forward_ops(
        lambda: m32.forward_pure_probs(ids), expected_dtype=torch.float32
    )
    assert audit32.transcendental_ops == ()
    assert audit32.unexpected_dtypes == ()


def test_rational_subquad_is_strictly_causal(
    subquad_fp64_model: AROLanguageModel,
) -> None:
    ids = _probe_ids()
    ids_mod = ids.clone()
    ids_mod[:, 10:] = (ids_mod[:, 10:] + 7) % 32
    with torch.no_grad():
        p_a = subquad_fp64_model.forward_pure_probs(ids)
        p_b = subquad_fp64_model.forward_pure_probs(ids_mod)
    assert float((p_a[:, :10] - p_b[:, :10]).abs().max().item()) <= 1e-15


def test_rational_subquad_is_sim_invariant(
    subquad_fp64_model: AROLanguageModel,
) -> None:
    ids = _probe_ids()
    g = torch.Generator().manual_seed(4)
    r_mat = random_orthogonal(
        8, include_reflection=True, dtype=torch.float64, generator=g
    )
    shift = torch.randn(1, 1, 8, dtype=torch.float64, generator=g) * 3.0
    emb = subquad_fp64_model.token_emb
    with torch.no_grad():
        p_base = subquad_fp64_model.forward_pure_probs(ids)
        p_sim = subquad_fp64_model.forward_pure_probs(
            ids, emb_override=2.75 * torch.matmul(emb, r_mat.T) + shift
        )
    assert float((p_base - p_sim).abs().max().item()) <= 1e-12


@pytest.mark.parametrize("midpoint", [False, True])
def test_rational_subquad_static_prefill_and_incremental_decode(midpoint: bool) -> None:  # noqa: FBT001
    seed_all(23 + int(midpoint))
    model = AROLanguageModel(_small_subquad_cfg(midpoint_refinement=midpoint)).to(
        torch.float64
    )
    _ = model.eval()
    with torch.no_grad():
        for idx, layer in enumerate(model.aro_layers):
            assert layer.attn.time_ruler_tau_raw is not None
            _ = layer.attn.time_ruler_tau_raw.copy_(
                torch.tensor([-1.1, -0.2, 0.3, 0.9], dtype=torch.float64) + 0.1 * idx
            )
    ids = torch.randint(0, 32, (2, 18), dtype=torch.long)
    with torch.no_grad():
        eager_probs = model.forward_pure_probs(ids)
        sess = StaticInferenceSession(model)
        tail_probs = sess.forward_tail_probs(ids, n_tail=18)
        assert float((eager_probs - tail_probs).abs().max().item()) <= 1e-12

        prefill_last, state = sess.prefill(ids[:, :10], max_capacity=24)
        step_probs = [prefill_last]
        step_probs.extend(
            sess.decode_step_probs(ids[:, t : t + 1], state) for t in range(10, 18)
        )
        inc_tail = torch.stack(step_probs, dim=1)
        assert float((eager_probs[:, 9:] - inc_tail).abs().max().item()) <= 1e-12


def test_rational_subquad_passes_trained_static_parity_v2() -> None:
    seed_all(7)
    m32 = AROLanguageModel(_small_subquad_cfg()).eval()
    probes = {"L16": torch.randint(0, 32, (2, 16), dtype=torch.long)}
    rep = verify_trained_static_parity_v2(m32, probes)
    assert rep["passed"] is True, (
        f"fp32={rep['fp32_passed']} ref={rep['fp64_ref_passed']} "
        + f"fp32_m={rep['fp32']} ref_m={rep['fp64_ref']}"
    )


def test_rational_subquad_checkpoint_roundtrip(tmp_path: Path) -> None:
    seed_all(41)
    cfg = _small_subquad_cfg()
    model = AROLanguageModel(cfg).to(torch.float32)
    with torch.no_grad():
        for layer in model.aro_layers:
            assert layer.attn.time_ruler_tau_raw is not None
            _ = layer.attn.time_ruler_tau_raw.fill_(0.625)

    ckpt_path = tmp_path / "subquad_ckpt.pt"
    spec = ScalingJobSpec(
        run_name="subquad_test",
        corpus_subdir="test",
        model_kind="aro",
        model_cfg=asdict(cfg),
        seed=41,
    )
    save_inference_checkpoint(ckpt_path, model, spec, {"test": True})
    loaded_raw_ckpt = load_checkpoint(ckpt_path, device="cpu", dtype=torch.float32)
    loaded_raw, kind = loaded_raw_ckpt.model, loaded_raw_ckpt.kind
    assert kind == "aro"
    assert isinstance(loaded_raw, AROLanguageModel)
    assert loaded_raw.cfg == cfg
    ids = torch.randint(0, 32, (2, 16), dtype=torch.long)
    with torch.no_grad():
        assert torch.equal(
            model.forward_pure_probs(ids), loaded_raw.forward_pure_probs(ids)
        )
