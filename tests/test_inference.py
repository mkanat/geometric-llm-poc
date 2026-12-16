"""Strict FP32/FP64 parity, pure-op, Sim(N), and compile tests for `src/aro/inference.py`."""

from __future__ import annotations

from contextlib import nullcontext
from typing import cast, final

import pytest
import torch

from aro.geometry import random_orthogonal
from aro.inference import CudaGraphDecodeRunner, StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.nn_utils import seed_all
from aro.qualify import audit_pure_forward_ops
from aro.train.modal_eval import build_eval_session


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
    ids = torch.tensor([[3, 3, 7, 1, 7, 12, 12, 5, 9, 2], [4, 6, 6, 8, 2, 15, 0, 3, 3, 11]])

    with torch.no_grad():
        ref_probs = model.forward_pure_probs(ids)
        ref_lps = to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)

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
        ref_lps = to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)

    session = StaticInferenceSession(model)
    assert float((session.forward_tail_probs(ids, n_tail=3) - ref_probs[:, -3:]).abs().max().item()) <= 1e-12
    assert float((session.forward_tail_log_probs(ids, n_tail=3) - ref_lps[:, -3:]).abs().max().item()) <= 1e-12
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
    assert torch.equal(StaticInferenceSession(model).generate(prompt, max_new_tokens=0, temperature=0.0), prompt)

    out_fast = model.generate(
        prompt, max_new_tokens=6, temperature=0.7, top_k=8, generator=torch.Generator().manual_seed(17)
    )
    _ = model.train()
    out_eager = model.generate(
        prompt, max_new_tokens=6, temperature=0.7, top_k=8, generator=torch.Generator().manual_seed(17)
    )
    assert torch.equal(out_fast, out_eager)

    _ = model.eval()
    long_prompt = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]])
    out_roll_fast = model.generate(long_prompt, max_new_tokens=5, temperature=0.0, top_k=1)
    _ = model.train()
    out_roll_eager = model.generate(long_prompt, max_new_tokens=5, temperature=0.0, top_k=1)
    assert torch.equal(out_roll_fast, out_roll_eager)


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
    rec_out = rec_model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=2, temperature=0.0, top_k=1)
    assert rec_out.shape == (1, 5)


def test_compiled_backbone_and_compiled_decode_parity() -> None:
    seed_all(404)
    cfg = _make_variant_configs()["wf"]
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[2, 6, 1, 9, 4, 11, 3, 8]])

    with torch.no_grad():
        ref_probs = model.forward_pure_probs(ids)
        ref_lps = to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)

    session = build_eval_session(model, compile_backbone=True)
    assert session is not None
    assert float((session.forward_tail_log_probs(ids, n_tail=3) - ref_lps[:, -3:]).abs().max().item()) <= 1e-5

    session.compile_decode_step()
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
        lambda: session.prefill(ids[:, :4], max_capacity=8)[0], expected_dtype=torch.float32
    )
    assert rep_prefill.transcendental_ops == ()
    assert rep_prefill.unexpected_dtypes == ()

    _, rep_step = audit_pure_forward_ops(
        lambda: session.decode_step_probs(ids[:, 4:5], state), expected_dtype=torch.float32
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


def _patch_mock_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
    on_replay: list[object],
) -> None:
    @final
    class _FakeStream:
        def __init__(self, device: object = None) -> None:
            self.device = device

        def wait_stream(self, _other: object) -> None:
            pass

    @final
    class _FakeGraph:
        def replay(self) -> None:
            cb = on_replay[0]
            if callable(cb):
                _ = cb()

    def _cur_stream(device: object = None) -> _FakeStream:
        return _FakeStream(device)

    def _ctx(_obj: object) -> nullcontext[None]:
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", _cur_stream)
    monkeypatch.setattr(torch.cuda, "stream", _ctx)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _ctx)


def test_cuda_graph_decode_runner_validation_errors() -> None:
    seed_all(706)
    cfg = _make_variant_configs()["wf"]
    session = StaticInferenceSession(AROLanguageModel(cfg).eval())

    with pytest.raises(ValueError, match="batch_size >= 1"):
        _ = CudaGraphDecodeRunner(session, batch_size=0, capacity=8)
    with pytest.raises(ValueError, match="batch_size >= 1"):
        _ = CudaGraphDecodeRunner(session, batch_size=1, capacity=1)

    st_manual = session.allocate_decode_state(1, 6)
    with pytest.raises(ValueError, match="non-zero sequence length"):
        _ = session.prefill_points_into(torch.empty((1, 0), dtype=torch.long), st_manual)
    with pytest.raises(ValueError, match="exceeds state"):
        _ = session.prefill_points_into(torch.ones((1, 7), dtype=torch.long), st_manual)
    with pytest.raises(ValueError, match="exceeds state"):
        _ = session.prefill_points_into(torch.ones((2, 3), dtype=torch.long), st_manual)
    full_pts = session.prefill_points_into(torch.tensor([[1, 2, 3, 4, 5, 6]]), st_manual)
    assert session.probs_from_points(full_pts).shape == (1, 1, cfg.vocab_size)


def test_cuda_graph_decode_runner_and_sliced_compile_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_all(707)
    cfg = _make_variant_configs()["wf"]
    session = StaticInferenceSession(AROLanguageModel(cfg).eval())
    replays: list[int] = []
    on_replay: list[object] = [None]
    _patch_mock_cuda_graph(monkeypatch, on_replay)
    runner = CudaGraphDecodeRunner(session, batch_size=1, capacity=10)

    def _real_replay() -> None:
        replays.append(1)
        pred = session.run_decode_step_buffers(runner.state)
        probs = session.probs_from_points(pred).squeeze(1)
        _ = runner.out_probs_buf.copy_(probs)
        _ = runner.out_next_tok_buf.copy_(probs.argmax(dim=-1, keepdim=True))

    on_replay[0] = _real_replay

    prompt_long = torch.tensor([[2, 5, 1, 9, 4, 7]])
    p_ref, _ = session.prefill(prompt_long, max_capacity=10)
    assert float((p_ref - runner.prefill(prompt_long)).abs().max().item()) <= 1e-6

    prompt_short = torch.tensor([[3, 8, 1]])
    p_ref2, st_ref2 = session.prefill(prompt_short, max_capacity=10)
    assert float((p_ref2 - runner.prefill(prompt_short)).abs().max().item()) <= 1e-6

    tok_buf = torch.tensor([[11, 12, 13, 14]])
    step_ref = session.decode_step_probs(tok_buf[:, 2:3], st_ref2)
    step_cg = runner.decode_step_probs(tok_buf[:, 2:3])
    assert float((step_ref - step_cg).abs().max().item()) <= 1e-6
    assert len(replays) == 1

    assert torch.equal(runner.generate_greedy(prompt_short, max_new_tokens=0), prompt_short)
    assert torch.equal(
        session.generate(prompt_short, max_new_tokens=5, temperature=0.0),
        runner.generate_greedy(prompt_short, max_new_tokens=5),
    )
    with pytest.raises(ValueError, match="capacity"):
        _ = runner.generate_greedy(prompt_short, max_new_tokens=9)

    _ = runner.prefill(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]))
    with pytest.raises(ValueError, match="capacity"):
        _ = runner.decode_step_probs(torch.tensor([[1]]))

    seen_kwargs: list[dict[str, object]] = []

    def _fake_compile(fn_obj: object, **kwargs: object) -> object:
        seen_kwargs.append(dict(kwargs))
        return fn_obj

    monkeypatch.setattr(torch, "compile", _fake_compile)
    session.compile_decode_step()
    assert seen_kwargs == [{"fullgraph": True, "dynamic": False}]
    assert cast("object", session.decode_step_probs(tok_buf[:, 1:2], st_ref2)) is not None
