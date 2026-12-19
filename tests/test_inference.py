"""Strict FP32/FP64 parity, pure-op, Sim(N), and compile tests for `src/aro/inference.py`."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
import torch

from aro.geometry import random_orthogonal
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.nn_utils import sample_from_probs, seed_all
from aro.train.eval_scaling import build_eval_session
from tests.invariant_checks import audit_pure_forward_ops


def _make_variant_configs() -> dict[str, AROLMConfig]:
    return {
        "wf": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=3,
            n_layers=2,
            n_heads=2,
            scalar_dim=8,
            scalar_mult=2,
            time_ruler_mode="linear",
            use_bipolar_roles=True,
            use_spatial_frame=True,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_hops=2,
            witness_heads=2,
            witness_match_channels=2,
            witness_window=3,
        ),
        "w": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=3,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_hops=2,
            witness_heads=2,
            witness_match_channels=2,
            witness_window=3,
        ),
        "wb": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=3,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=True,
            use_spatial_frame=True,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=False,
        ),
        "v04_noframe": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=3,
            n_layers=2,
            n_heads=2,
            scalar_dim=8,
            scalar_mult=2,
            time_ruler_mode="log",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="exp_rbf",
            gate_mode="sigmoid_tanh",
            readout_mode="softmax",
            use_witness=False,
        ),
        "midpoint_bipolar": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=3,
            n_layers=2,
            n_heads=2,
            scalar_dim=8,
            scalar_mult=2,
            time_ruler_mode="linear",
            use_bipolar_roles=True,
            use_spatial_frame=True,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            midpoint_refinement=True,
            midpoint_eta=0.5,
            use_witness=False,
        ),
        "midpoint_sym": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=3,
            n_layers=2,
            n_heads=2,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            midpoint_refinement=True,
            midpoint_eta=0.4,
            use_witness=False,
        ),
        "c1_single": AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=1,
            spatial_dim=3,
            n_layers=1,
            n_heads=1,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=False,
        ),
    }


@pytest.mark.parametrize("variant", list(_make_variant_configs()))
def test_static_session_tail_and_incremental_parity_fp32(variant: str) -> None:
    seed_all(101)
    cfg = _make_variant_configs()[variant]
    model = AROLanguageModel(cfg).eval()
    # Include duplicate consecutive tokens to exercise zero-distance ties.
    ids = torch.tensor(
        [[3, 3, 7, 1, 7, 12, 12, 5, 9, 2], [4, 6, 6, 8, 2, 15, 0, 3, 3, 11]]
    )

    with torch.no_grad():
        ref_probs = model.forward_pure_probs(ids)
        ref_lps = to_lm_log_probs(
            model.forward(ids), already_log_probs=model.outputs_log_probs
        )

    session = StaticInferenceSession(model)
    tail_probs = session.forward_tail_probs(ids, n_tail=4)
    tail_lps = session.forward_tail_log_probs(ids, n_tail=4)
    assert float((tail_probs - ref_probs[:, -4:]).abs().max().item()) <= 1e-6
    assert float((tail_lps - ref_lps[:, -4:]).abs().max().item()) <= 1e-5

    # Prefill on 1 token AND on 5 tokens, then step incrementally to the end.
    for p_len in (1, 5):
        probs, state = session.prefill(ids[:, :p_len], max_capacity=ids.shape[1])
        assert float((probs - ref_probs[:, p_len - 1]).abs().max().item()) <= 5e-6
        for t in range(p_len, ids.shape[1]):
            step_probs = session.decode_step_probs(ids[:, t : t + 1], state)
            assert float((step_probs - ref_probs[:, t]).abs().max().item()) <= 5e-6


def test_incremental_parity_fp64_machine_precision() -> None:
    seed_all(202)
    cfg = _make_variant_configs()["wf"]
    model = AROLanguageModel(cfg).to(dtype=torch.float64).eval()
    ids = torch.tensor([[2, 5, 5, 9, 1, 4, 7, 3]])
    with torch.no_grad():
        ref_probs = model.forward_pure_probs(ids)
        ref_lps = to_lm_log_probs(
            model.forward(ids), already_log_probs=model.outputs_log_probs
        )

    session = StaticInferenceSession(model)
    assert (
        float(
            (session.forward_tail_probs(ids, n_tail=3) - ref_probs[:, -3:])
            .abs()
            .max()
            .item()
        )
        <= 1e-12
    )
    assert (
        float(
            (session.forward_tail_log_probs(ids, n_tail=3) - ref_lps[:, -3:])
            .abs()
            .max()
            .item()
        )
        <= 1e-12
    )
    probs, state = session.prefill(ids[:, :3], max_capacity=8)
    assert float((probs - ref_probs[:, 2]).abs().max().item()) <= 1e-12
    for t in range(3, 8):
        step_p = session.decode_step_probs(ids[:, t : t + 1], state)
        assert float((step_p - ref_probs[:, t]).abs().max().item()) <= 1e-12


@pytest.mark.parametrize("variant", ["wf", "v04_noframe"])
def test_generate_growing_rolling_and_eager_parity(variant: str) -> None:
    seed_all(303)
    model = AROLanguageModel(_make_variant_configs()[variant]).eval()
    prompt = torch.tensor([[1, 4, 7, 2, 9]])
    out_zero = StaticInferenceSession(model).generate(
        prompt, max_new_tokens=0, temperature=0.0
    )
    assert torch.equal(out_zero, prompt)
    assert not out_zero.is_inference()

    out_fast = model.generate(
        prompt,
        max_new_tokens=6,
        temperature=0.7,
        top_k=8,
        generator=torch.Generator().manual_seed(17),
    )
    assert not out_fast.is_inference()
    _ = model.train()
    out_eager = model.generate(
        prompt,
        max_new_tokens=6,
        temperature=0.7,
        top_k=8,
        generator=torch.Generator().manual_seed(17),
    )
    assert torch.equal(out_fast, out_eager)
    # Static-session outputs must work in a subsequent grad-enabled forward/backward pass.
    loss_fast = model.forward_loss(out_fast[:, :-1], out_fast[:, 1:])
    (grad_fast,) = torch.autograd.grad(loss_fast, model.token_emb)
    assert torch.isfinite(grad_fast).all()

    _ = model.eval()
    long_prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]])
    out_roll_fast = model.generate(
        long_prompt, max_new_tokens=5, temperature=0.0, top_k=1
    )
    assert not out_roll_fast.is_inference()
    _ = model.train()
    out_roll_eager = model.generate(
        long_prompt, max_new_tokens=5, temperature=0.0, top_k=1
    )
    assert torch.equal(out_roll_fast, out_roll_eager)
    loss_roll = model.forward_loss(
        out_roll_fast[:, -model.cfg.max_seq_len : -1],
        out_roll_fast[:, -model.cfg.max_seq_len + 1 :],
    )
    (grad_roll,) = torch.autograd.grad(loss_roll, model.token_emb)
    assert torch.isfinite(grad_roll).all()


def test_generate_recursive_eager_fallback() -> None:
    seed_all(304)
    rec_cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=3,
        n_layers=1,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=False,
        use_spatial_frame=False,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_recursive_mediator=True,
        recursive_rounds=1,
        recursive_hops=1,
        recursive_channels=4,
        recursive_struct_heads=2,
    )
    rec_model = AROLanguageModel(rec_cfg).eval()
    assert not rec_model.supports_static_session
    prompt = torch.tensor([[1, 2, 3]])
    rec_out = rec_model.generate(prompt, max_new_tokens=3, temperature=0.0, top_k=1)

    # Reference: re-run the full eager forward and take the argmax at every step.
    ref = prompt
    with torch.no_grad():
        for _ in range(3):
            nxt = rec_model.forward(ref)[:, -1].argmax(dim=-1, keepdim=True)
            ref = torch.cat([ref, nxt], dim=1)
    assert torch.equal(rec_out, ref)


def test_compiled_backbone_and_compiled_decode_parity() -> None:
    seed_all(404)
    cfg = replace(_make_variant_configs()["wf"], n_layers=1)
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[2, 6, 1, 9, 4, 11, 3, 8]])

    with torch.no_grad():
        ref_probs = model.forward_pure_probs(ids)
        ref_lps = to_lm_log_probs(
            model.forward(ids), already_log_probs=model.outputs_log_probs
        )

    session = build_eval_session(model, compile_backbone=True)
    assert session is not None
    assert (
        float(
            (session.forward_tail_log_probs(ids, n_tail=3) - ref_lps[:, -3:])
            .abs()
            .max()
            .item()
        )
        <= 1e-5
    )

    probs, state = session.prefill(ids[:, :4], max_capacity=8)
    assert float((probs - ref_probs[:, 3]).abs().max().item()) <= 1e-6
    for t in range(4, 8):
        step_p = session.decode_step_probs(ids[:, t : t + 1], state)
        assert float((step_p - ref_probs[:, t]).abs().max().item()) <= 1e-6


def test_pure_forward_op_audit() -> None:
    seed_all(505)
    cfg = _make_variant_configs()["wf"]
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[1, 5, 2, 8, 3, 7, 4, 6]])
    session = StaticInferenceSession(model)

    _, rep_tail = audit_pure_forward_ops(
        lambda: session.forward_tail_probs(ids, n_tail=3), expected_dtype=torch.float32
    )
    assert rep_tail.transcendental_ops == ()
    assert rep_tail.unexpected_dtypes == ()
    assert rep_tail.total_ops > 0

    probs_p, state = session.prefill(ids[:, :4], max_capacity=8)
    assert probs_p.shape == (1, cfg.vocab_size)
    _, rep_prefill = audit_pure_forward_ops(
        lambda: session.prefill(ids[:, :4], max_capacity=8)[0],
        expected_dtype=torch.float32,
    )
    assert rep_prefill.transcendental_ops == ()
    assert rep_prefill.unexpected_dtypes == ()

    _, rep_step = audit_pure_forward_ops(
        lambda: session.decode_step_probs(ids[:, 4:5], state),
        expected_dtype=torch.float32,
    )
    assert rep_step.transcendental_ops == ()
    assert rep_step.unexpected_dtypes == ()


def test_incremental_sim_invariance() -> None:
    seed_all(506)
    cfg = _make_variant_configs()["wf"]
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[1, 5, 2, 8, 3, 7, 4, 6]])
    session = StaticInferenceSession(model)
    base_probs, base_st = session.prefill(ids[:, :4], max_capacity=8)
    base_step = session.decode_step_probs(ids[:, 4:5], base_st)
    rot = random_orthogonal(cfg.spatial_dim, include_reflection=True)
    shift = torch.tensor([15.0, -22.0, 9.5])
    with torch.no_grad():
        _ = model.token_emb.copy_(2.7 * torch.matmul(model.token_emb, rot.T) + shift)
    xf_session = StaticInferenceSession(model)
    xf_probs, xf_st = xf_session.prefill(ids[:, :4], max_capacity=8)
    xf_step = xf_session.decode_step_probs(ids[:, 4:5], xf_st)
    assert float((base_probs - xf_probs).abs().max().item()) <= 1e-4
    assert float((base_step - xf_step).abs().max().item()) <= 1e-4


def test_static_session_validation_errors() -> None:
    seed_all(606)
    cfg = _make_variant_configs()["w"]
    model = AROLanguageModel(cfg).eval()
    session = StaticInferenceSession(model)
    with pytest.raises(ValueError, match="non-zero sequence length"):
        _ = session.prefill(torch.empty((1, 0), dtype=torch.long), max_capacity=4)

    _, state = session.prefill(torch.tensor([[1, 2]]), max_capacity=2)
    with pytest.raises(ValueError, match="capacity"):
        _ = session.decode_step_points(torch.tensor([[3]]), state)

    model.aro_layers[0].attn.log_gamma_time = None
    with pytest.raises(ValueError, match="use_time_ruler=True"):
        _ = StaticInferenceSession(model)

    rec_cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=3,
        n_layers=1,
        n_heads=2,
        scalar_dim=0,
        time_ruler_mode="linear",
        use_bipolar_roles=False,
        use_spatial_frame=False,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        use_recursive_mediator=True,
        recursive_rounds=1,
        recursive_hops=1,
        recursive_channels=4,
        recursive_struct_heads=2,
    )
    with pytest.raises(ValueError, match="flat AROLanguageModel"):
        _ = StaticInferenceSession(AROLanguageModel(rec_cfg).eval())


_EOD = 31


def _eod_model(variant: str, dtype: torch.dtype = torch.float64) -> AROLanguageModel:
    seed_all(808)
    cfg = replace(_make_variant_configs()[variant], max_seq_len=24, eod_token_id=_EOD)
    return AROLanguageModel(cfg).to(dtype=dtype).eval()


# Multiple documents per row, EOD at position 0, adjacent EODs, and different
# boundaries per row.
_EOD_IDS = torch.tensor(
    [
        [_EOD, 3, 3, 7, _EOD, _EOD, 12, 5, 9, 2, _EOD, 4, 6, 1],
        [4, 6, 6, 8, 2, 15, 0, 3, _EOD, 11, 5, 5, 9, _EOD],
    ]
)


@pytest.mark.parametrize(
    "variant", ["wf", "w", "v04_noframe", "midpoint_bipolar", "c1_single"]
)
def test_static_session_eod_matches_forward_fp64(variant: str) -> None:
    model = _eod_model(variant)
    assert model.supports_static_session
    ids = _EOD_IDS
    with torch.no_grad():
        ref_probs = model.forward_pure_probs(ids)
        ref_lps = to_lm_log_probs(
            model.forward(ids), already_log_probs=model.outputs_log_probs
        )
    session = StaticInferenceSession(model)
    seq_len = ids.shape[1]
    torch.testing.assert_close(
        session.forward_tail_probs(ids, n_tail=seq_len), ref_probs, rtol=0, atol=1e-12
    )
    torch.testing.assert_close(
        session.forward_tail_log_probs(ids, n_tail=3),
        ref_lps[:, -3:],
        rtol=0,
        atol=1e-12,
    )
    # Prompts that end inside a document, on an EOD, and right after adjacent EODs.
    for p_len in (1, 4, 5, 6, 7):
        probs, state = session.prefill(ids[:, :p_len], max_capacity=seq_len)
        torch.testing.assert_close(probs, ref_probs[:, p_len - 1], rtol=0, atol=1e-12)
        for t in range(p_len, seq_len):
            torch.testing.assert_close(
                session.decode_step_probs(ids[:, t : t + 1], state),
                ref_probs[:, t],
                rtol=0,
                atol=1e-12,
            )


@pytest.mark.parametrize("variant", ["wf", "v04_noframe"])
def test_static_session_eod_has_no_cross_document_leakage(variant: str) -> None:
    model = _eod_model(variant)
    session = StaticInferenceSession(model)
    ids = _EOD_IDS
    other = ids.clone()
    other[0, 1:4] = torch.tensor([9, 1, 14])
    other[1, :8] = torch.tensor([7, 7, 2, 13, 0, 1, 1, 5])
    # Row 0 resets at position 5 and row 1 at position 8; positions from the
    # last EOD before 9 onward must not see the changed tokens.
    tail_a = session.forward_tail_probs(ids, n_tail=6)
    tail_b = session.forward_tail_probs(other, n_tail=6)
    torch.testing.assert_close(tail_a, tail_b, rtol=0, atol=0)
    pa, st_a = session.prefill(ids[:, :9], max_capacity=ids.shape[1])
    pb, st_b = session.prefill(other[:, :9], max_capacity=ids.shape[1])
    torch.testing.assert_close(pa, pb, rtol=0, atol=0)
    for t in range(9, ids.shape[1]):
        torch.testing.assert_close(
            session.decode_step_probs(ids[:, t : t + 1], st_a),
            session.decode_step_probs(other[:, t : t + 1], st_b),
            rtol=0,
            atol=0,
        )


def test_static_session_eod_generation_resets_after_generated_eod() -> None:
    cfg = replace(_make_variant_configs()["wf"], max_seq_len=24)
    prompt = torch.tensor([[2, 5, 9, 4]])
    seed_all(808)
    plain = AROLanguageModel(cfg).eval()
    eod = int(plain.generate(prompt, max_new_tokens=1, temperature=0.0)[(0, -1)])
    assert eod not in {int(t) for t in prompt[0]}
    # Same weights, but the first greedy token is now the separator.
    seed_all(808)
    model = AROLanguageModel(replace(cfg, eod_token_id=eod)).eval()
    torch.testing.assert_close(model.token_emb, plain.token_emb, rtol=0, atol=0)

    ids = torch.tensor([[2, 5, 9, eod, 7, 7, 1, eod, eod, 3]])
    with torch.no_grad():
        ref = model.forward_pure_probs(ids)
    session = StaticInferenceSession(model)
    _, state = session.prefill(ids[:, :2], max_capacity=ids.shape[1])
    for t in range(2, ids.shape[1]):
        step = session.decode_step_probs(ids[:, t : t + 1], state)
        assert float((step - ref[:, t]).abs().max().item()) <= 5e-6

    for temperature in (0.0, 0.6, 1.0, 1.7):
        fast = model.generate(
            prompt,
            max_new_tokens=8,
            temperature=temperature,
            top_k=0,
            generator=torch.Generator().manual_seed(23),
        )
        if temperature <= 0.0:
            assert int(fast[(0, prompt.shape[1])]) == eod
        _ = model.train()
        eager = model.generate(
            prompt,
            max_new_tokens=8,
            temperature=temperature,
            top_k=0,
            generator=torch.Generator().manual_seed(23),
        )
        _ = model.eval()
        assert torch.equal(fast, eager)


def test_temperature_one_is_the_trained_distribution() -> None:
    seed_all(909)
    model = AROLanguageModel(_make_variant_configs()["wf"]).eval()
    ids = torch.tensor([[1, 5, 2, 8, 3, 7, 4, 6]])
    session = StaticInferenceSession(model)
    pts = session.forward_tail_points(ids, n_tail=3)
    with torch.no_grad():
        torch.testing.assert_close(
            model.forward_pure_probs(ids, temperature=1.0),
            model.forward_pure_probs(ids),
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        session.probs_from_points(pts, temperature=1.0),
        session.forward_tail_probs(ids, n_tail=3),
        rtol=0,
        atol=0,
    )
    # T=1 sampling draws from the untempered probabilities.
    prompt = ids[:, :4]
    generator = torch.Generator().manual_seed(31)
    expected = prompt
    with torch.no_grad():
        for _ in range(4):
            nxt = sample_from_probs(
                model.forward_pure_probs(expected)[:, -1],
                top_k=8,
                generator=generator,
            )
            expected = torch.cat([expected, nxt], dim=1)
    out = model.generate(
        prompt,
        max_new_tokens=4,
        temperature=1.0,
        top_k=8,
        generator=torch.Generator().manual_seed(31),
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("readout_mode", ["alg_gap", "softmax"])
@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan")])
def test_non_positive_temperature_is_rejected_outside_generate(
    readout_mode: Literal["alg_gap", "softmax"], temperature: float
) -> None:
    seed_all(911)
    cfg = replace(_make_variant_configs()["wf"], readout_mode=readout_mode)
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[1, 5, 2, 8]])
    session = StaticInferenceSession(model)
    pts = session.forward_tail_points(ids, n_tail=1)
    with pytest.raises(ValueError, match="temperature must be > 0"):
        _ = session.probs_from_points(pts, temperature=temperature)
    with torch.no_grad(), pytest.raises(ValueError, match="temperature must be > 0"):
        _ = model.forward_pure_probs(ids, temperature=temperature)
    # generate() keeps treating temperature <= 0 as greedy decoding.
    if temperature <= 0.0:
        greedy = model.generate(ids, max_new_tokens=2, temperature=temperature)
        with torch.no_grad():
            first = model.forward_pure_probs(ids)[:, -1].argmax(dim=-1)
        assert torch.equal(greedy[:, 4], first)


def test_temperature_sharpens_and_flattens_alg_gap_probs() -> None:
    seed_all(910)
    model = AROLanguageModel(_make_variant_configs()["wf"]).double().eval()
    ids = torch.tensor([[1, 5, 2, 8, 3, 7, 4, 6], [9, 9, 3, 0, 12, 4, 4, 2]])
    temps = (0.25, 0.5, 1.0, 2.0, 4.0)
    with torch.no_grad():
        probs = [model.forward_pure_probs(ids, temperature=t) for t in temps]
    session = StaticInferenceSession(model)
    pts = session.forward_tail_points(ids, n_tail=ids.shape[1])
    argmax = probs[0].argmax(dim=-1)
    for temp, p in zip(temps, probs, strict=True):
        torch.testing.assert_close(p.sum(dim=-1), torch.ones_like(p[(..., 0)]))
        assert torch.equal(p.argmax(dim=-1), argmax)
        torch.testing.assert_close(
            session.probs_from_points(pts, temperature=temp), p, rtol=0, atol=1e-12
        )
    max_probs = torch.stack([p.amax(dim=-1) for p in probs])
    assert bool((max_probs[:-1] > max_probs[1:]).all())
    uniform = 1.0 / model.cfg.vocab_size
    assert bool((max_probs[-1] - uniform < max_probs[2] - uniform).all())

    # Sim(N) invariance holds at T != 1.
    rot = random_orthogonal(model.cfg.spatial_dim, include_reflection=True).double()
    moved = 2.7 * torch.matmul(model.token_emb, rot.T) + torch.tensor(
        [15.0, -22.0, 9.5], dtype=torch.float64
    )
    with torch.no_grad():
        for temp, p in zip(temps, probs, strict=True):
            torch.testing.assert_close(
                model.forward_pure_probs(ids, emb_override=moved, temperature=temp),
                p,
                rtol=0,
                atol=1e-5,
            )


@pytest.mark.parametrize("temperature", [0.0, 0.4, 2.5])
def test_static_and_eager_generation_agree_at_temperature(temperature: float) -> None:
    seed_all(911)
    model = AROLanguageModel(_make_variant_configs()["wf"]).eval()
    prompt = torch.tensor([[1, 4, 7, 2, 9], [3, 3, 8, 0, 6]])
    fast = model.generate(
        prompt,
        max_new_tokens=6,
        temperature=temperature,
        top_k=0,
        generator=torch.Generator().manual_seed(41),
    )
    _ = model.train()
    eager = model.generate(
        prompt,
        max_new_tokens=6,
        temperature=temperature,
        top_k=0,
        generator=torch.Generator().manual_seed(41),
    )
    assert torch.equal(fast, eager)
