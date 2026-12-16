"""Strict FP32/FP64 parity, pure-op, Sim(N), and compile tests for `src/aro/inference.py`."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from typing import TYPE_CHECKING, cast, final

import pytest
import torch

from aro import inference as aro_inference
from aro.cli import load_lm_checkpoint
from aro.geometry import cached_eye_bool, random_orthogonal
from aro.inference import (
    CudaGraphDecodeRunner,
    StaticInferenceSession,
    scalar_qk_squared_distances,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, to_lm_log_probs
from aro.nn_utils import seed_all
from aro.qualify import (
    audit_pure_forward_ops,
    measure_causal_leakage,
    measure_sim_invariance_breakdown,
)
from aro.train.modal_eval import build_eval_session
from aro.train.phase3_eval import RollingScoreOptions, score_exact_rolling_windows

if TYPE_CHECKING:
    from pathlib import Path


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


def _make_stage_b2_static_configs() -> dict[str, tuple[AROLMConfig, tuple[str, ...]]]:
    """Return compact Stage B / B.2 architectures covering shared/separate QK, alternating dims, and DL overlays."""
    common: dict[str, object] = {
        "vocab_size": 32,
        "max_seq_len": 16,
        "num_channels": 4,
        "spatial_dim": 4,
        "n_layers": 2,
        "n_heads": 2,
        "scalar_dim": 16,
        "scalar_mult": 2,
        "time_ruler_mode": "linear",
        "use_bipolar_roles": True,
        "use_spatial_frame": True,
        "attn_kernel": "algebraic",
        "attn_weight_norm": "algebraic",
        "gate_mode": "algebraic",
        "readout_mode": "alg_gap",
        "scalar_ffn_activation": "algebraic",
        "use_witness": True,
        "witness_hops": 2,
        "witness_heads": 2,
        "witness_match_channels": 2,
        "witness_window": 3,
    }
    sep_qk = {**common, "scalar_separate_qk": True, "scalar_metric_head_dims": (3, 5)}
    return {
        "ref": (AROLMConfig.from_dict(common, strict=True, profile="scaling"), ()),
        "sep_qk_alt": (AROLMConfig.from_dict(sep_qk, strict=True, profile="scaling"), ()),
        "sep_qk_readout_exp": (
            AROLMConfig.from_dict({**sep_qk, "readout_mode": "alg_exp"}, strict=True, profile="scaling"),
            ("aten.softmax.int",),
        ),
        "sep_qk_attn_softmax": (
            AROLMConfig.from_dict({**sep_qk, "attn_weight_norm": "softmax"}, strict=True, profile="scaling"),
            ("aten.softmax.int",),
        ),
        "sep_qk_scalar_silu": (
            AROLMConfig.from_dict({**sep_qk, "scalar_ffn_activation": "silu"}, strict=True, profile="scaling"),
            ("aten.silu.default",),
        ),
    }


def _eager_probs_and_lps(
    model: AROLanguageModel,
    ids: torch.Tensor,
    *,
    disable_witness: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_w = model.witness_layer
    if disable_witness:
        model.witness_layer = None
    try:
        with torch.no_grad():
            probs = model.forward_pure_probs(ids)
            lps = to_lm_log_probs(model.forward(ids), already_log_probs=model.outputs_log_probs)
    finally:
        model.witness_layer = orig_w
    return probs, lps


def _assert_session_parity(
    model: AROLanguageModel,
    ids: torch.Tensor,
    *,
    disable_witness: bool,
    tols: tuple[float, float, float],
) -> StaticInferenceSession:
    prob_tol, lp_tol, inc_tol = tols
    ref_probs, ref_lps = _eager_probs_and_lps(model, ids, disable_witness=disable_witness)
    session = StaticInferenceSession(model, disable_witness=disable_witness)
    seq_len = int(ids.shape[1])
    for n_tail in (1, 4, seq_len):
        t_probs = session.forward_tail_probs(ids, n_tail=n_tail)
        t_lps = session.forward_tail_log_probs(ids, n_tail=n_tail)
        assert float((t_probs - ref_probs[:, -n_tail:]).abs().max().item()) <= prob_tol
        assert float((t_lps - ref_lps[:, -n_tail:]).abs().max().item()) <= lp_tol
        assert float((t_probs.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-5
    for p_len in (1, 5, seq_len):
        p_probs, st = session.prefill(ids[:, :p_len], max_capacity=seq_len)
        assert float((p_probs - ref_probs[:, p_len - 1]).abs().max().item()) <= inc_tol
        for t in range(p_len, seq_len):
            s_probs = session.decode_step_probs(ids[:, t : t + 1], st)
            assert float((s_probs - ref_probs[:, t]).abs().max().item()) <= inc_tol
    return session


@pytest.mark.parametrize("name", list(_make_stage_b2_static_configs()))
def test_stage_b2_static_session_matrix_parity_fp64_and_fp32(name: str) -> None:
    """Verify full/tail/prefill/incremental parity, witness-on/off, cache reset, and op counts."""
    seed_all(808)
    cfg, exp_trans = _make_stage_b2_static_configs()[name]
    ids = torch.tensor([[3, 3, 7, 1, 7, 12, 12, 5, 9, 2], [4, 6, 6, 8, 2, 15, 0, 3, 3, 11]])

    # 1. Machine-precision FP64 parity (witness-on and witness-off)
    m64 = AROLanguageModel(cfg).double().eval()
    assert m64.supports_static_session
    for dis_w in (False, True):
        _ = _assert_session_parity(
            m64, ids, disable_witness=dis_w, tols=(1e-12, 1e-12, 1e-12)
        )

    # 2. Strict FP32 parity on identical weights, long-to-short cache reuse, causality, Sim(N), & op audit
    m32 = deepcopy(m64).float().eval()
    sess32 = _assert_session_parity(
        m32, ids, disable_witness=False, tols=(1e-6, 1e-5, 5e-6)
    )
    _ = _assert_session_parity(
        m32, ids, disable_witness=True, tols=(1e-6, 1e-5, 5e-6)
    )

    reuse_st = sess32.allocate_decode_state(batch_size=2, capacity=10)
    _ = sess32.prefill_points_into(ids[:, :9], reuse_st)
    short_pts = sess32.prefill_points_into(ids[:, :3], reuse_st)
    ref_short, _ = _eager_probs_and_lps(m32, ids[:, :4], disable_witness=False)
    assert float((sess32.probs_from_points(short_pts).squeeze(1) - ref_short[:, 2]).abs().max().item()) <= 5e-6
    assert float((sess32.decode_step_probs(ids[:, 3:4], reuse_st) - ref_short[:, 3]).abs().max().item()) <= 5e-6

    _, op_tail = audit_pure_forward_ops(
        lambda: sess32.forward_tail_probs(ids, n_tail=4), expected_dtype=torch.float32
    )
    assert op_tail.transcendental_ops == exp_trans
    assert op_tail.unexpected_dtypes == ()
    _, st_op = sess32.prefill(ids[:, :4], max_capacity=10)
    _, op_step = audit_pure_forward_ops(
        lambda: sess32.decode_step_probs(ids[:, 4:5], st_op), expected_dtype=torch.float32
    )
    assert op_step.transcendental_ops == exp_trans
    assert op_step.unexpected_dtypes == ()
    assert measure_causal_leakage(m32, ids) <= 1e-6
    assert measure_sim_invariance_breakdown(m32, ids, seed=31).max_error <= 1e-4


def test_stage_b2_static_session_qk_diag_and_rejections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Q/K diagonal negative regression and explicit unsupported-architecture rejections."""
    seed_all(909)
    cfgs = _make_stage_b2_static_configs()
    ids = torch.tensor([[2, 5, 5, 9, 1, 7, 3, 8, 4, 6, 2, 11]])

    m_qk = AROLanguageModel(cfgs["sep_qk_alt"][0]).double().eval()
    sess_qk = StaticInferenceSession(m_qk)
    ref_qk, _ = _eager_probs_and_lps(m_qk, ids, disable_witness=False)
    p_ok, _ = sess_qk.prefill(ids, max_capacity=ids.shape[1])
    assert float((p_ok - ref_qk[:, -1]).abs().max().item()) <= 1e-12

    def _broken_zero_diag_qk(
        sq_rel: torch.Tensor,
        sk_rel: torch.Tensor,
        sk_sq: torch.Tensor,
    ) -> torch.Tensor:
        d2_s = scalar_qk_squared_distances(sq_rel, sk_rel, sk_sq)
        if d2_s.shape[-2] == d2_s.shape[-1]:
            return d2_s.masked_fill(cached_eye_bool(d2_s.shape[-1], d2_s.device), 0.0)
        return d2_s

    monkeypatch.setattr(aro_inference, "scalar_qk_squared_distances", _broken_zero_diag_qk)
    p_broken, _ = sess_qk.prefill(ids, max_capacity=ids.shape[1])
    assert float((p_broken - ref_qk[:, -1]).abs().max().item()) > 1e-3

    base_d = asdict(cfgs["ref"][0])
    for override in (
        {"use_gram_ffn": True},
        {"witness_memory_mode": "affine_overwrite"},
        {"witness_memory_mode": "delta_rule"},
        {"use_recursive_mediator": True},
    ):
        m_unsup = AROLanguageModel(AROLMConfig.from_dict({**base_d, **override}, strict=True)).eval()
        assert not m_unsup.supports_static_session
        assert build_eval_session(m_unsup, compile_backbone=False) is None
        with pytest.raises(ValueError, match="StaticInferenceSession supports"):
            _ = StaticInferenceSession(m_unsup)


def test_stage_b2_static_session_alg_exp_and_roundtrip(tmp_path: Path) -> None:
    """Verify alg_exp raw-logits negative regression and checkpoint round-trip parity."""
    seed_all(910)
    cfgs = _make_stage_b2_static_configs()
    ids = torch.tensor([[2, 5, 5, 9, 1, 7, 3, 8, 4, 6, 2, 11]])
    m_exp = AROLanguageModel(cfgs["sep_qk_readout_exp"][0]).double().eval()
    assert m_exp.outputs_log_probs is False
    with torch.no_grad():
        raw_out = m_exp.forward(ids[:, :-1])
        true_lps = to_lm_log_probs(raw_out, already_log_probs=m_exp.outputs_log_probs)
    stat_lps = StaticInferenceSession(m_exp).forward_tail_log_probs(ids[:, :-1], n_tail=ids.shape[1] - 1)
    assert float((stat_lps - true_lps).abs().max().item()) <= 1e-12
    targets = ids[:, 1:]
    true_nll = float(-true_lps.gather(dim=-1, index=targets.unsqueeze(-1)).mean().item())
    naive_wrong_nll = float(-raw_out.gather(dim=-1, index=targets.unsqueeze(-1)).mean().item())
    assert abs(naive_wrong_nll - true_nll) > 0.5

    ckpt = tmp_path / "sep_qk_exp.pt"
    torch.save({"model_kind": "aro", "model_cfg": asdict(m_exp.cfg), "state_dict": m_exp.state_dict()}, ckpt)
    loaded, _ = load_lm_checkpoint(ckpt)
    assert isinstance(loaded, AROLanguageModel)
    assert loaded.supports_static_session
    loaded_lps = StaticInferenceSession(loaded).forward_tail_log_probs(ids[:, :-1], n_tail=4)
    assert float((loaded_lps - true_lps[:, -4:]).abs().max().item()) <= 1e-12


def test_stage_b2_compiled_static_session_parity() -> None:
    """Verify compiled backbone and decode step parity for separate-QK + witness-on/off."""
    seed_all(912)
    cfg = _make_stage_b2_static_configs()["sep_qk_alt"][0]
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[2, 5, 5, 9, 1, 7, 3, 8]])
    for dis_w in (False, True):
        ref_probs, ref_lps = _eager_probs_and_lps(model, ids, disable_witness=dis_w)
        sess = build_eval_session(model, compile_backbone=True, disable_witness=dis_w)
        assert sess is not None
        assert float((sess.forward_tail_log_probs(ids, n_tail=3) - ref_lps[:, -3:]).abs().max().item()) <= 1e-5
        sess.compile_decode_step()
        p_pre, st = sess.prefill(ids[:, :4], max_capacity=8)
        assert float((p_pre - ref_probs[:, 3]).abs().max().item()) <= 1e-6
        for t in range(4, 8):
            assert float((sess.decode_step_probs(ids[:, t : t + 1], st) - ref_probs[:, t]).abs().max().item()) <= 1e-6


def test_stage_b2_step2_exact_rolling_window_parity() -> None:
    """Verify Step 2 exact rolling scorer vs independent serial eager scorer + off-by-one control."""
    seed_all(911)
    cfgs = _make_stage_b2_static_configs()
    ctxs = [
        [2, 5, 5, 9, 1, 7, 3, 8],
        [4, 6, 2, 11, 3, 3, 9, 1],
        [2, 5, 5, 9, 1, 7, 3, 8],
        [8, 1, 4, 7, 2, 6, 5, 3],
        [9, 0, 3, 5, 7, 2, 1, 4],
    ]
    tgts = [4, 7, 6, 2, 8]
    dev = torch.device("cpu")
    for cfg_name in ("sep_qk_alt", "sep_qk_readout_exp"):
        m_test = AROLanguageModel(cfgs[cfg_name][0]).double().eval()
        for dis_w in (False, True):
            sess = build_eval_session(m_test, compile_backbone=False, disable_witness=dis_w)
            assert sess is not None
            batch_nlls, batch_probs = score_exact_rolling_windows(
                m_test,
                ctxs,
                tgts,
                device=dev,
                options=RollingScoreOptions(batch_size=2, return_probs=True, session=sess),
            )
            assert batch_probs is not None
            serial_nlls: list[float] = []
            for c_row, t_id in zip(ctxs, tgts, strict=True):
                _, lps_one = _eager_probs_and_lps(
                    m_test, torch.tensor([c_row], dtype=torch.long), disable_witness=dis_w
                )
                serial_nlls.append(float(-lps_one[(0, -1, t_id)].item()))
            batch_vals = cast("list[float]", batch_nlls.tolist())
            assert max(abs(a - b) for a, b in zip(batch_vals, serial_nlls, strict=True)) <= 1e-11
            off_by_one_nlls, _ = score_exact_rolling_windows(
                m_test,
                [c_row[1:] for c_row in ctxs],
                tgts,
                device=dev,
                options=RollingScoreOptions(batch_size=2, session=sess),
            )
            off_vals = cast("list[float]", off_by_one_nlls.tolist())
            assert max(abs(a - b) for a, b in zip(off_vals, serial_nlls, strict=True)) > 1e-3


def test_static_session_small_batch_and_short_seq_strict_parity() -> None:
    """Verify strict FP32 parity across singleton/incomplete batches (B=1,2,3) and short seq_len<4."""
    seed_all(915)
    cfg = _make_stage_b2_static_configs()["sep_qk_alt"][0]
    model = AROLanguageModel(cfg).eval()
    for dis_w in (False, True):
        sess = StaticInferenceSession(model, disable_witness=dis_w)
        for bsz in (1, 2, 3, 4):
            for seq_len in (3, 8):
                ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len), dtype=torch.long)
                ref_probs, ref_lps = _eager_probs_and_lps(model, ids, disable_witness=dis_w)
                got_p = sess.forward_tail_probs(ids, n_tail=1)
                got_lp = sess.forward_tail_log_probs(ids, n_tail=1)
                assert float((got_p - ref_probs[:, -1:]).abs().max().item()) <= 1e-6
                assert float((got_lp - ref_lps[:, -1:]).abs().max().item()) <= 1e-5
                assert float((got_p.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-5
