from __future__ import annotations

import math
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

import pytest
import torch

from aro.geometry import (
    cached_eye_bool,
    clear_static_geometry_cache,
    prewarm_static_geometry_cache,
    random_orthogonal,
)
from aro.inference import StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import (
    ModelOptimizerConfig,
    PerPointRMSAdamW,
    adamw_is_fused,
    backward_loss,
    build_adamw,
    build_model_optimizer,
    configure_highest_precision,
    ensure_adamw_fused_flag,
    seed_all,
)
from aro.qualify import (
    ParityExecutionPair,
    QualificationThresholds,
    audit_pure_forward_ops,
    compare_optimizer_states,
    eager_accum_fb,
    measure_causal_leakage,
    measure_relative_translation_magnitude,
    measure_sim_invariance_breakdown,
    verify_prob_parity,
    verify_training_parity,
)
from aro.train.recursive_adapt import bucket_synth_seq_len


def _pure_wf_model(*, num_channels: int = 8, spatial_dim: int = 8, scalar_dim: int = 16) -> AROLanguageModel:
    return AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=num_channels,
            spatial_dim=spatial_dim,
            n_layers=2,
            n_heads=2,
            scalar_dim=scalar_dim,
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
            witness_match_channels=4,
            witness_window=4,
        )
    )


def test_audit_pure_forward_ops_clean_and_violation_detection() -> None:
    configure_highest_precision()
    seed_all(42)
    wf = _pure_wf_model().eval()
    ids = torch.randint(0, 32, (2, 10))
    probs, audit = audit_pure_forward_ops(
        lambda: wf.forward_pure_probs(ids), expected_dtype=torch.float32
    )
    assert probs.shape == (2, 10, 32)
    assert audit.transcendental_ops == ()
    assert audit.unexpected_dtypes == ()
    assert audit.total_ops > 10

    # Also audit C=1 scalar-free pure model and duplicate/constant token edge cases
    c1 = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=1,
            spatial_dim=8,
            n_layers=1,
            n_heads=1,
            scalar_dim=0,
            time_ruler_mode="linear",
            use_bipolar_roles=False,
            use_spatial_frame=False,
            attn_kernel="algebraic",
            gate_mode="algebraic",
            readout_mode="alg_gap",
            use_witness=True,
            witness_hops=1,
            witness_heads=1,
            witness_match_channels=2,
            witness_window=2,
        )
    ).eval()
    const_ids = torch.full((2, 8), 5, dtype=torch.long)
    probs_c1, audit_c1 = audit_pure_forward_ops(
        lambda: c1.forward_pure_probs(const_ids), expected_dtype=torch.float32
    )
    assert torch.isfinite(probs_c1).all()
    assert audit_c1.transcendental_ops == ()
    assert audit_c1.unexpected_dtypes == ()

    # Detect forbidden transcendental op, non-integer pow, and unexpected float64 output
    x = torch.tensor([1.0, 2.0], dtype=torch.float32)
    _, bad_exp = audit_pure_forward_ops(lambda: torch.exp(x), expected_dtype=torch.float32)
    assert any("exp" in op for op in bad_exp.transcendental_ops)

    _, bad_pow = audit_pure_forward_ops(lambda: torch.pow(x, 1.5), expected_dtype=torch.float32)
    assert any("pow" in op for op in bad_pow.transcendental_ops)

    _, ok_sq = audit_pure_forward_ops(lambda: torch.pow(x, 2.0), expected_dtype=torch.float32)
    assert ok_sq.transcendental_ops == ()

    _, bad_dtype = audit_pure_forward_ops(
        lambda: x.to(torch.float64) + 1.0, expected_dtype=torch.float32
    )
    assert any("float64" in item for item in bad_dtype.unexpected_dtypes)

    # Multi-output op tuple handling and non-tensor op outputs (e.g. `.item()`)
    def _scalar_and_topk() -> torch.Tensor:
        _ = float(x[0].item())
        return torch.topk(x.to(torch.float64), k=1).values

    _, topk_audit = audit_pure_forward_ops(_scalar_and_topk, expected_dtype=torch.float32)
    assert any("float64" in item for item in topk_audit.unexpected_dtypes)


def test_sim_invariance_breakdown_and_high_n_orthogonality() -> None:
    configure_highest_precision()
    seed_all(7)
    wf = _pure_wf_model(num_channels=4, spatial_dim=8, scalar_dim=16)
    ids = torch.randint(0, 32, (2, 8))
    bd = measure_sim_invariance_breakdown(wf, ids)
    assert bd.ortho_matrix_error < 1e-5
    assert bd.max_error < 1e-4

    # Legacy softmax ARO model branch
    legacy = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=16,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
            readout_mode="softmax",
        )
    )
    bd_leg = measure_sim_invariance_breakdown(legacy, ids)
    assert bd_leg.max_error < 1e-3

    # High-N orthogonality check (N=64 in strict FP32)
    q64 = random_orthogonal(64, include_reflection=True, dtype=torch.float32)
    err64 = float((q64 @ q64.T - torch.eye(64, dtype=torch.float32)).abs().max().item())
    assert err64 < 1e-5


def test_causal_leakage_and_prob_parity() -> None:
    seed_all(11)
    wf = _pure_wf_model()
    gpt = StandardGPTBaseline(
        GPTConfig(vocab_size=32, max_seq_len=16, d_model=16, n_layers=1, n_heads=2)
    )
    ids = torch.randint(0, 32, (2, 10))
    assert measure_causal_leakage(wf, ids) < 1e-6
    assert measure_causal_leakage(gpt, ids) < 1e-6
    with pytest.raises(ValueError, match="seq_len >= 2"):
        _ = measure_causal_leakage(wf, ids[:, :1])

    p = torch.tensor([0.2, 0.8])
    ok, diff = verify_prob_parity(p, p + 1e-7, max_diff=1e-6)
    assert ok is True
    assert diff < 1e-6
    bad_ok, bad_diff = verify_prob_parity(p, torch.tensor([float("nan"), 0.8]))
    assert bad_ok is False
    assert bad_diff == float("inf")
    bad_ok2, _ = verify_prob_parity(torch.tensor([float("inf"), 0.8]), p)
    assert bad_ok2 is False


def test_verify_training_parity_pass_and_input_guards() -> None:
    configure_highest_precision()
    seed_all(19)
    m_ref = _pure_wf_model()
    seed_all(19)
    m_cand = _pure_wf_model()
    dev = torch.device("cpu")
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3, weight_decay=0.05)
    opt_cand = torch.optim.AdamW(m_cand.parameters(), lr=1e-3, weight_decay=0.05)
    step_batches = [
        [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))],
        [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))],
    ]
    pair = ParityExecutionPair(
        ref_model=m_ref,
        cand_model=m_cand,
        ref_opt=opt_ref,
        cand_opt=opt_cand,
        ref_step_fb=lambda mbs: eager_accum_fb(m_ref.forward_loss, opt_ref, mbs, dev),
        cand_step_fb=lambda mbs: eager_accum_fb(m_cand.forward_loss, opt_cand, mbs, dev),
    )
    rep = verify_training_parity(pair, step_batches)
    assert rep.passed is True
    assert rep.failures == ()
    assert rep.loss_diff <= 1e-12
    assert rep.max_grad_diff <= 1e-12
    assert rep.max_param_diff <= 1e-12
    assert rep.max_moment_diff <= 1e-12
    assert rep.grad_none_mismatches == ()
    assert rep.nonfinite_count == 0
    assert rep.tf32_disabled is True

    with pytest.raises(ValueError, match="at least one step"):
        _ = verify_training_parity(pair, [])
    with pytest.raises(ValueError, match="non-empty"):
        _ = eager_accum_fb(m_ref.forward_loss, opt_ref, [], dev)

    fresh_opt = torch.optim.AdamW(m_cand.parameters(), lr=1e-3)
    md, nf = compare_optimizer_states(opt_ref, fresh_opt)
    assert md == float("inf")
    assert nf == 1


def test_verify_training_parity_failure_gates() -> None:
    configure_highest_precision()
    dev = torch.device("cpu")
    batch = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]

    seed_all(23)
    m_r2 = _pure_wf_model()
    seed_all(23)
    m_c2 = _pure_wf_model()
    m_r2.token_emb.requires_grad = False
    m_c2.token_emb.requires_grad = False
    opt_r2 = torch.optim.AdamW([p for p in m_r2.parameters() if p.requires_grad], lr=1e-3)
    opt_c2 = torch.optim.AdamW([p for p in m_c2.parameters() if p.requires_grad], lr=1e-3)

    def _corrupt_cand_fb(_mbs: object) -> torch.Tensor:
        loss = eager_accum_fb(m_c2.forward_loss, opt_c2, batch, dev)
        m_c2.log_gamma.grad = None
        for name, p in m_c2.named_parameters():
            if name != "log_gamma" and p.grad is not None:
                _ = p.grad.add_(1.0)
                break
        return loss + torch.tensor(float("nan"))

    bad_pair = ParityExecutionPair(
        ref_model=m_r2,
        cand_model=m_c2,
        ref_opt=opt_r2,
        cand_opt=opt_c2,
        ref_step_fb=lambda mbs: eager_accum_fb(m_r2.forward_loss, opt_r2, mbs, dev),
        cand_step_fb=_corrupt_cand_fb,
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        bad_rep = verify_training_parity(
            bad_pair,
            [batch],
            thresholds=QualificationThresholds(
                max_loss_diff=0.0,
                max_grad_diff=0.0,
                max_param_diff=0.0,
                max_moment_diff=0.0,
            ),
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
    assert bad_rep.passed is False
    assert "log_gamma" in bad_rep.grad_none_mismatches
    assert bad_rep.nonfinite_count > 0
    for tag in ("TF32", "non-finite", "None mismatches", "max_grad_diff", "max_param_diff", "max_moment_diff"):
        assert any(tag in f for f in bad_rep.failures)

    seed_all(29)
    m_r3 = _pure_wf_model()
    seed_all(29)
    m_c3 = _pure_wf_model()
    opt_r3 = torch.optim.AdamW(m_r3.parameters(), lr=1e-3)
    opt_c3 = torch.optim.AdamW(m_c3.parameters(), lr=1e-3)
    loss_pair = ParityExecutionPair(
        ref_model=m_r3,
        cand_model=m_c3,
        ref_opt=opt_r3,
        cand_opt=opt_c3,
        ref_step_fb=lambda mbs: eager_accum_fb(m_r3.forward_loss, opt_r3, mbs, dev),
        cand_step_fb=lambda mbs: eager_accum_fb(m_c3.forward_loss, opt_c3, mbs, dev) + 0.5,
    )
    loss_rep = verify_training_parity(loss_pair, [batch])
    assert loss_rep.passed is False
    assert any("loss_diff" in f for f in loss_rep.failures)


def test_pr2_cache_buckets_adamw_and_hop_traced() -> None:
    clear_static_geometry_cache()
    dev = torch.device("cpu")
    for n_len in range(1, 132):
        _ = cached_eye_bool(n_len, dev)
    clear_static_geometry_cache()

    assert bucket_synth_seq_len(12) == 32
    assert bucket_synth_seq_len(64) == 64
    assert bucket_synth_seq_len(300) == 300

    p = torch.nn.Parameter(torch.ones(2))
    opt = build_adamw([p], lr=1e-3, use_fused=False)
    assert adamw_is_fused(opt) is False
    ensure_adamw_fused_flag(opt, expected_fused=False)
    assert adamw_is_fused(opt) is False


def test_pr2_compiled_regions_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    def _passthrough_compile(fn_or_mod: object) -> object:
        return fn_or_mod

    monkeypatch.setattr(torch, "compile", _passthrough_compile)
    seed_all(31)
    m_e = _pure_wf_model()
    seed_all(31)
    m_c = _pure_wf_model()
    m_c.compile_backbone_layers()
    xb = torch.randint(0, 32, (2, 8))
    yb = torch.randint(0, 32, (2, 8))
    assert abs(float(m_e.forward_loss(xb, yb).item()) - float(m_c.forward_loss(xb, yb).item())) < 1e-6
    assert asdict(m_e.cfg) == asdict(m_c.cfg)


def test_static_geometry_cache_inference_to_training_and_prewarm() -> None:
    clear_static_geometry_cache()
    dev = torch.device("cpu")
    seed_all(37)
    model = _pure_wf_model().eval()
    ids = torch.randint(0, 32, (2, 8))
    session = StaticInferenceSession(model)
    probs = session.forward_tail_probs(ids, n_tail=4)
    assert probs.shape == (2, 4, 32)
    # Must survive switching directly to training backward using the same cached seq_len buffers.
    _ = model.train(mode=True)
    loss = model.forward_loss(ids, ids)
    backward_loss(loss)
    assert model.token_emb.grad is not None
    assert torch.isfinite(model.token_emb.grad).all()
    prewarm_static_geometry_cache(12, dev, torch.float32, max_shift=2)
    clear_static_geometry_cache()


def test_verify_training_parity_3part_split_and_eval_ids() -> None:
    configure_highest_precision()
    dev = torch.device("cpu")
    b0 = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]
    b1 = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]
    eval_ids = torch.randint(0, 32, (1, 8))

    seed_all(41)
    m_r = _pure_wf_model()
    seed_all(41)
    m_c = _pure_wf_model()
    opt_r = torch.optim.AdamW(m_r.parameters(), lr=1e-3, eps=1e-8)
    opt_c = torch.optim.AdamW(m_c.parameters(), lr=1e-3, eps=1e-8)
    call_idx = [0]

    def _ref_fb(mbs: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        loss = eager_accum_fb(m_r.forward_loss, opt_r, mbs, dev)
        m_r.log_gamma.grad = torch.zeros_like(m_r.log_gamma)
        return loss

    def _cand_fb(mbs: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        if call_idx[0] > 0:
            with torch.no_grad():
                _ = m_c.log_gamma.copy_(m_r.log_gamma)
        loss = eager_accum_fb(m_c.forward_loss, opt_c, mbs, dev)
        m_c.log_gamma.grad = torch.zeros_like(m_c.log_gamma)
        if call_idx[0] == 0:
            _ = m_c.log_gamma.grad.add_(5e-11)
        call_idx[0] += 1
        return loss

    pair = ParityExecutionPair(
        ref_model=m_r,
        cand_model=m_c,
        ref_opt=opt_r,
        cand_opt=opt_c,
        ref_step_fb=lambda mbs: _ref_fb(list(mbs)),
        cand_step_fb=lambda mbs: _cand_fb(list(mbs)),
    )
    rep = verify_training_parity(pair, [b0, b1], eval_ids=eval_ids)
    assert rep.passed is True
    assert rep.worst_param is not None
    assert rep.optimizer_family == "adamw"
    assert rep.adamw_check_applicable is True
    assert rep.max_unexplained_param_diff is not None
    assert rep.max_unexplained_param_diff <= 1e-6
    assert rep.max_same_grad_param_diff is not None
    assert rep.max_same_grad_param_diff <= 1e-6
    assert rep.max_optimizer_oracle_residual is not None
    assert rep.max_optimizer_oracle_residual <= 1e-6
    assert rep.oracle_step_counter_ok is True
    assert rep.max_post_step_prob_diff <= 1e-4


def test_verify_training_parity_adamw_fault_and_non_adamw_gpt() -> None:
    configure_highest_precision()
    dev = torch.device("cpu")
    b0 = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]
    eval_ids = torch.randint(0, 32, (1, 8))

    seed_all(43)
    m_rf = _pure_wf_model()
    seed_all(43)
    m_cf = _pure_wf_model()
    opt_rf = torch.optim.AdamW(m_rf.parameters(), lr=1e-3, eps=1e-8)
    opt_cf = torch.optim.AdamW(m_cf.parameters(), lr=1e-3, eps=1e-1)
    bad_eps_rep = verify_training_parity(
        ParityExecutionPair(
            ref_model=m_rf,
            cand_model=m_cf,
            ref_opt=opt_rf,
            cand_opt=opt_cf,
            ref_step_fb=lambda mbs: eager_accum_fb(m_rf.forward_loss, opt_rf, mbs, dev),
            cand_step_fb=lambda mbs: eager_accum_fb(m_cf.forward_loss, opt_cf, mbs, dev),
        ),
        [b0],
    )
    assert bad_eps_rep.passed is False
    assert any("max_same_grad_param_diff" in f for f in bad_eps_rep.failures)
    assert any("max_unexplained_param_diff" in f for f in bad_eps_rep.failures)

    gpt_cfg = GPTConfig(vocab_size=32, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, ffn_mult=2)
    seed_all(47)
    g_r = StandardGPTBaseline(gpt_cfg)
    seed_all(47)
    g_c = StandardGPTBaseline(gpt_cfg)
    sgd_r = torch.optim.SGD(g_r.parameters(), lr=1e-2)
    sgd_c = torch.optim.SGD(g_c.parameters(), lr=1e-2)

    def _gpt_loss(mod: StandardGPTBaseline, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        logits = mod.forward(xb)
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))

    sgd_rep = verify_training_parity(
        ParityExecutionPair(
            ref_model=g_r,
            cand_model=g_c,
            ref_opt=sgd_r,
            cand_opt=sgd_c,
            ref_step_fb=lambda mbs: eager_accum_fb(lambda x, y: _gpt_loss(g_r, x, y), sgd_r, mbs, dev),
            cand_step_fb=lambda mbs: eager_accum_fb(lambda x, y: _gpt_loss(g_c, x, y), sgd_c, mbs, dev),
        ),
        [b0],
        eval_ids=eval_ids,
    )
    assert sgd_rep.passed is True
    assert sgd_rep.optimizer_family == "other"
    assert sgd_rep.adamw_check_applicable is False
    assert sgd_rep.same_grad_opt_applicable is False
    assert sgd_rep.oracle_applicable is False
    assert sgd_rep.max_same_grad_param_diff is None
    assert sgd_rep.max_same_grad_moment_diff is None
    assert sgd_rep.max_unexplained_param_diff is None
    assert sgd_rep.max_optimizer_oracle_residual is None
    assert sgd_rep.shadow_expected_fused is None
    assert sgd_rep.shadow_actual_fused_all_eligible is None
    assert sgd_rep.max_post_step_prob_diff <= 1e-6


def test_verify_training_parity_per_point_rms_oracle_and_fault_detection() -> None:
    configure_highest_precision()
    dev = torch.device("cpu")
    b0 = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]
    b1 = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]
    eval_ids = torch.randint(0, 32, (1, 8))

    seed_all(61)
    m_r = _pure_wf_model()
    seed_all(61)
    m_c = _pure_wf_model()
    oc = ModelOptimizerConfig(
        optimizer_mode="per_point_rms_adamw",
        lr=1e-3,
        weight_decay=0.025,
        emb_weight_decay=0.0,
    )
    opt_r = build_model_optimizer(m_r, oc)
    opt_c = build_model_optimizer(m_c, oc)
    assert isinstance(opt_r, PerPointRMSAdamW)
    assert isinstance(opt_c, PerPointRMSAdamW)

    rep = verify_training_parity(
        ParityExecutionPair(
            ref_model=m_r,
            cand_model=m_c,
            ref_opt=opt_r,
            cand_opt=opt_c,
            ref_step_fb=lambda mbs: eager_accum_fb(m_r.forward_loss, opt_r, mbs, dev),
            cand_step_fb=lambda mbs: eager_accum_fb(m_c.forward_loss, opt_c, mbs, dev),
        ),
        [b0, b1],
        eval_ids=eval_ids,
    )
    assert rep.passed is True, rep.failures
    assert rep.optimizer_family == "per_point_rms_adamw"
    assert rep.adamw_check_applicable is False
    assert rep.same_grad_opt_applicable is True
    assert rep.oracle_applicable is True
    assert rep.shadow_expected_fused is None
    assert rep.shadow_actual_fused_all_eligible is None
    assert rep.max_same_grad_param_diff is not None
    assert rep.max_same_grad_param_diff <= 1e-12
    assert rep.max_same_grad_first_moment_diff is not None
    assert rep.max_same_grad_first_moment_diff <= 1e-12
    assert rep.max_same_grad_second_moment_diff is not None
    assert rep.max_same_grad_second_moment_diff <= 1e-12
    assert rep.same_grad_step_counter_ok is True
    assert rep.max_unexplained_param_diff is not None
    assert rep.max_unexplained_param_diff <= 1e-6
    assert rep.max_optimizer_oracle_residual is not None
    assert rep.max_optimizer_oracle_residual <= 1e-6
    assert rep.oracle_step_counter_ok is True

    # Fault injection: disable per_point_rms on candidate embedding group -> independent oracle catches it!
    seed_all(67)
    m_rb = _pure_wf_model()
    seed_all(67)
    m_cb = _pure_wf_model()
    opt_rb = build_model_optimizer(m_rb, oc)
    opt_cb = build_model_optimizer(m_cb, oc)
    opt_cb.param_groups[0]["per_point_rms"] = False
    bad_pp = verify_training_parity(
        ParityExecutionPair(
            ref_model=m_rb,
            cand_model=m_cb,
            ref_opt=opt_rb,
            cand_opt=opt_cb,
            ref_step_fb=lambda mbs: eager_accum_fb(m_rb.forward_loss, opt_rb, mbs, dev),
            cand_step_fb=lambda mbs: eager_accum_fb(m_cb.forward_loss, opt_cb, mbs, dev),
        ),
        [b0],
    )
    assert bad_pp.passed is False
    assert any("max_optimizer_oracle_residual" in f for f in bad_pp.failures)


def test_verify_training_parity_fused_shadow_prestep_disable_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configure_highest_precision()
    dev = torch.device("cpu")
    b0 = [(torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))]
    seed_all(71)
    m_r = _pure_wf_model()
    seed_all(71)
    m_c = _pure_wf_model()
    opt_r = torch.optim.AdamW(m_r.parameters(), lr=1e-3, fused=False)
    opt_c = torch.optim.AdamW(m_c.parameters(), lr=1e-3, fused=False)

    def _fake_is_fused(opt: torch.optim.Optimizer) -> bool:
        return opt is opt_c

    def _noop_ensure(_opt: torch.optim.Optimizer, *, expected_fused: bool) -> None:
        _ = expected_fused

    monkeypatch.setattr("aro.qualify.adamw_is_fused", _fake_is_fused)
    monkeypatch.setattr("aro.qualify.ensure_adamw_fused_flag", _noop_ensure)

    rep = verify_training_parity(
        ParityExecutionPair(
            ref_model=m_r,
            cand_model=m_c,
            ref_opt=opt_r,
            cand_opt=opt_c,
            ref_step_fb=lambda mbs: eager_accum_fb(m_r.forward_loss, opt_r, mbs, dev),
            cand_step_fb=lambda mbs: eager_accum_fb(m_c.forward_loss, opt_c, mbs, dev),
        ),
        [b0],
    )
    assert rep.passed is False
    assert any("disabled before stepping" in f for f in rep.failures)
    assert rep.shadow_expected_fused is True


def test_extended_transcendental_ops_and_relative_translation_magnitude() -> None:
    x = torch.tensor([0.25, 0.75], dtype=torch.float32)
    vec_norm = cast("Callable[..., torch.Tensor]", torch.linalg.vector_norm)
    legacy_norm = cast("Callable[..., torch.Tensor]", torch.norm)
    fused_rms_norm = cast(
        "Callable[..., tuple[torch.Tensor, torch.Tensor]]", torch.ops.aten._fused_rms_norm
    )
    for fn_bad in (
        lambda: torch.pow(2.0, x),
        lambda: torch.logsumexp(x, dim=-1),
        lambda: x.clone().exp_(),
        lambda: x.clone().pow_(1.5),
        lambda: x.clone().logit_(),
        lambda: torch.nn.functional.softplus(x),
        lambda: x.logcumsumexp(-1),
        lambda: torch.nn.functional.logsigmoid(x),
        lambda: torch.asinh(x),
        lambda: vec_norm(x, ord=math.pi),
        lambda: vec_norm(x, ord=1.5),
        lambda: vec_norm(x, ord=3.0),
        lambda: legacy_norm(x, p=math.pi, dim=-1),
    ):
        assert audit_pure_forward_ops(fn_bad, expected_dtype=torch.float32)[1].transcendental_ops
    for fn_ok in (
        lambda: x.clone().pow_(2.0),
        lambda: vec_norm(x),
        lambda: vec_norm(x, ord=2),
        lambda: vec_norm(x, ord=1),
        lambda: vec_norm(x, ord=0),
        lambda: vec_norm(x, ord=float("inf")),
        lambda: fused_rms_norm(x, [2], torch.ones_like(x), 1e-6)[0],
    ):
        assert audit_pure_forward_ops(fn_ok, expected_dtype=torch.float32)[1].transcendental_ops == ()
    _, bad_rms_dtype = audit_pure_forward_ops(
        lambda: fused_rms_norm(
            x.to(torch.float64), [2], torch.ones_like(x, dtype=torch.float64), 1e-6
        )[0],
        expected_dtype=torch.float32,
    )
    assert bad_rms_dtype.transcendental_ops == ()
    assert any("float64" in item for item in bad_rms_dtype.unexpected_dtypes)
    seed_all(42)
    wf = _pure_wf_model().eval()
    assert measure_relative_translation_magnitude(wf.token_emb, seed=1234) > 0.0
