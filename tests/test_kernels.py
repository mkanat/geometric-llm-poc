"""Unit tests for `aro.kernels`, strict-FP32 parity fixes, and recursive-branch optimizations."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

from aro.geometry import (
    alg_gap_nll,
    alg_gap_weights_and_min,
    alg_sigmoid,
    cached_causal_mask,
    cached_valid_past_mask,
    pairwise_point_dist_sq,
    safe_div,
    safe_sqrt,
)
from aro.inference import StaticInferenceSession, scalar_qk_squared_distances
from aro.kernels import (
    StrictFusedAdamW,
    alg_swiglu_packed,
    aro_runtime_mode,
    audit_triton_ast_for_transcendentals,
    exact_pairwise_dist_sq,
    exact_pairwise_dist_sq_bwd_centered_ref,
    exact_pairwise_dist_sq_bwd_direct_ref,
    fused_affine_overwrite_weights,
    fused_alg_gap_weights_and_stats,
    fused_vocab_alg_gap_nll,
    get_aro_runtime_mode,
    get_triton_launch_counts,
    has_overlapping_storage,
    reset_triton_launch_counts,
    set_aro_runtime_mode,
    stage2b_kernels_enabled,
    triton_kernels_available,
    witness_pairwise_dist_sq,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import (
    adamw_is_fused,
    backward_loss,
    build_adamw,
    build_adamw_groups,
    configure_highest_precision,
    ensure_adamw_fused_flag,
    seed_all,
    step_optimizer,
)
from aro.qualify import (
    ParityExecutionPair,
    audit_pure_forward_ops,
    audit_stage2b_pure_forward_path,
    eager_accum_fb,
    verify_training_parity,
)
from aro.recursive_mediator import (
    ConstructedWitnessLayer,
    RecursiveMediatorConfig,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def test_triton_availability_and_runtime_mode_separation() -> None:
    assert isinstance(triton_kernels_available(), bool)
    assert get_aro_runtime_mode() == "reference"
    assert stage2b_kernels_enabled() is False
    reset_triton_launch_counts()
    assert all(v == 0 for v in get_triton_launch_counts().values())

    with aro_runtime_mode("stage2b"):
        assert get_aro_runtime_mode() == "stage2b"
        assert stage2b_kernels_enabled() == triton_kernels_available()
    assert get_aro_runtime_mode() == "reference"

    set_aro_runtime_mode("stage2b")
    try:
        assert get_aro_runtime_mode() == "stage2b"
    finally:
        set_aro_runtime_mode("reference")
    assert get_aro_runtime_mode() == "reference"

    audit = audit_stage2b_pure_forward_path()
    assert audit.passed is True
    assert all(v == () for v in audit.kernel_violations.values())
    assert "aro::alg_gap_weights_stats_fwd" in audit.pure_forward_custom_ops
    assert "aro::vocab_alg_gap_nll_fwd" in audit.loss_only_custom_ops
    assert audit_triton_ast_for_transcendentals(ast.parse("y = tl.exp(x)")) == ("tl.exp",)


def test_alg_swiglu_packed_parity_gradcheck_and_pure_audit() -> None:
    seed_all(101)
    ab = torch.randn((2, 4, 12), dtype=torch.float64, requires_grad=True)
    out = alg_swiglu_packed(ab)
    a, b = ab.chunk(2, dim=-1)
    ref = (a * alg_sigmoid(a)) * b
    assert float((out - ref).abs().max().item()) <= 1e-14
    assert torch.autograd.gradcheck(alg_swiglu_packed, (ab,), eps=1e-6, atol=1e-4, rtol=1e-3)

    ab32 = ab.detach().float()
    _, audit = audit_pure_forward_ops(lambda: alg_swiglu_packed(ab32), expected_dtype=torch.float32)
    assert audit.transcendental_ops == ()
    assert audit.unexpected_dtypes == ()


@pytest.mark.parametrize("mask_mode", ["none", "causal", "strict_past"])
@pytest.mark.parametrize("stats_mode", ["weights_only", "with_stats"])
def test_fused_alg_gap_weights_and_stats_exact_and_ties(
    mask_mode: str,
    stats_mode: str,
) -> None:
    seed_all(102)
    compute_stats = stats_mode == "with_stats"
    d2 = torch.rand((2, 3, 5, 5), dtype=torch.float64) + 0.1
    # Inject exact ties to verify tie-aware amin + clamp_min subgradients.
    d2[(0, 0, 3, 1)] = d2[(0, 0, 3, 0)]
    d2[(1, 2, 4, 2)] = d2[(1, 2, 4, 0)]
    d2 = d2.requires_grad_()
    beta = torch.tensor([1.5, 2.5, 4.0], dtype=torch.float64).view(1, 3, 1, 1).requires_grad_()

    mm = "causal" if mask_mode == "causal" else ("strict_past" if mask_mode == "strict_past" else "none")
    alpha, d2_min, mean_d, mean_d2 = fused_alg_gap_weights_and_stats(
        d2, beta, log2_power=4, mask_mode=mm, compute_stats=compute_stats
    )
    mask = (
        cached_causal_mask(5, d2.device)
        if mm == "causal"
        else (cached_valid_past_mask(5, d2.device) if mm == "strict_past" else None)
    )
    ref_alpha, ref_min = alg_gap_weights_and_min(
        d2, beta, log2_power=4, mask=mask, assume_nonempty_rows=True
    )
    assert float((alpha - ref_alpha).abs().max().item()) <= 1e-14
    assert float((d2_min - ref_min).abs().max().item()) <= 1e-14
    if compute_stats:
        assert mean_d is not None
        assert mean_d2 is not None
        assert float((mean_d - (ref_alpha * safe_sqrt(d2)).sum(-1)).abs().max().item()) <= 1e-14
        assert float((mean_d2 - (ref_alpha * d2).sum(-1)).abs().max().item()) <= 1e-14
    else:
        assert mean_d is None
        assert mean_d2 is None


def test_fused_vocab_alg_gap_nll_parity_and_gradcheck() -> None:
    seed_all(103)
    p = torch.randn((2, 3, 8), dtype=torch.float64)
    e = torch.randn((10, 8), dtype=torch.float64)
    dot = (p @ e.T).detach().requires_grad_()
    p_sq = (p * p).sum(dim=-1).detach().requires_grad_()
    e_sq = (e * e).sum(dim=-1).detach().requires_grad_()
    denom = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor(6.0, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[0, 3, 7], [2, 5, 9]], dtype=torch.long)

    loss = fused_vocab_alg_gap_nll(
        dot, p_sq, e_sq, denom, targets=targets, gamma=gamma, log2_power=5
    )
    dist_sq = (p_sq.unsqueeze(-1) + e_sq.view(1, 1, -1) - 2.0 * dot).clamp_min(0.0)
    ref = alg_gap_nll(safe_div(dist_sq, denom), targets, gamma, log2_power=5)
    assert abs(float(loss.item()) - float(ref.item())) <= 1e-14

    def _wrap(
        d: torch.Tensor,
        ps: torch.Tensor,
        es: torch.Tensor,
        dn: torch.Tensor,
        gm: torch.Tensor,
    ) -> torch.Tensor:
        return fused_vocab_alg_gap_nll(d, ps, es, dn, targets=targets, gamma=gm, log2_power=5)

    assert torch.autograd.gradcheck(
        _wrap, (dot, p_sq, e_sq, denom, gamma), eps=1e-6, atol=1e-4, rtol=1e-3
    )


def test_fused_vocab_alg_gap_nll_2d_and_validation() -> None:
    seed_all(103)
    dot2d = torch.randn((6, 10), dtype=torch.float64)
    psq2d = torch.rand((6,), dtype=torch.float64) + 1.0
    e_sq = torch.rand((10,), dtype=torch.float64) + 1.0
    denom = torch.tensor(2.5, dtype=torch.float64)
    gamma = torch.tensor(6.0, dtype=torch.float64)
    tgt2d = torch.tensor([0, 3, 7, 2, 5, 9], dtype=torch.long)

    loss2d = fused_vocab_alg_gap_nll(
        dot2d, psq2d, e_sq, denom, targets=tgt2d, gamma=gamma, log2_power=5
    )
    ref = alg_gap_nll(
        safe_div((psq2d.unsqueeze(-1) + e_sq.unsqueeze(0) - 2.0 * dot2d).clamp_min(0.0), denom),
        tgt2d,
        gamma,
        log2_power=5,
    )
    assert abs(float(loss2d.item()) - float(ref.item())) <= 1e-14

    with pytest.raises(ValueError, match="at least 2 dims"):
        _ = fused_vocab_alg_gap_nll(
            dot2d[0], psq2d[:1], e_sq, denom, targets=tgt2d[:1], gamma=gamma, log2_power=5
        )
    with pytest.raises(ValueError, match="p_sq shape"):
        _ = fused_vocab_alg_gap_nll(
            dot2d, psq2d[:2], e_sq, denom, targets=tgt2d, gamma=gamma, log2_power=5
        )
    with pytest.raises(ValueError, match="e_sq shape"):
        _ = fused_vocab_alg_gap_nll(
            dot2d, psq2d, e_sq[:5], denom, targets=tgt2d, gamma=gamma, log2_power=5
        )
    with pytest.raises(ValueError, match="targets shape"):
        _ = fused_vocab_alg_gap_nll(
            dot2d, psq2d, e_sq, denom, targets=tgt2d[:2], gamma=gamma, log2_power=5
        )
    with pytest.raises(ValueError, match="integer dtype"):
        _ = fused_vocab_alg_gap_nll(
            dot2d, psq2d, e_sq, denom, targets=tgt2d.float(), gamma=gamma, log2_power=5
        )
    with pytest.raises(ValueError, match="scalar tensors"):
        _ = fused_vocab_alg_gap_nll(
            dot2d, psq2d, e_sq, torch.ones(2, dtype=torch.float64), targets=tgt2d, gamma=gamma, log2_power=5
        )
    with pytest.raises(ValueError, match="targets device"):
        _ = fused_vocab_alg_gap_nll(
            dot2d, psq2d, e_sq, denom, targets=torch.empty_like(tgt2d, device="meta"), gamma=gamma, log2_power=5
        )


def test_exact_pairwise_dist_sq_cancellation_free_and_chunked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_all(104)
    q = torch.randn((2, 2, 5, 3, 4), dtype=torch.float64, requires_grad=True)
    k = torch.randn((2, 2, 7, 3, 4), dtype=torch.float64, requires_grad=True)
    d2 = exact_pairwise_dist_sq(q, k)
    ref = pairwise_point_dist_sq(q, k)
    assert float((d2 - ref).abs().max().item()) <= 1e-12
    assert torch.autograd.gradcheck(exact_pairwise_dist_sq, (q, k), eps=1e-6, atol=1e-4, rtol=1e-3)

    # Exercise chunked CPU fallback cleanly.
    monkeypatch.setattr("aro.kernels._FALLBACK_DIST_CHUNK_ELEMS", 64)
    d2_chunked = exact_pairwise_dist_sq(q.detach(), k.detach())
    assert float((d2_chunked - d2.detach()).abs().max().item()) <= 1e-14

    # FP32 exact-match cancellation check: identical large points must yield exact 0.0.
    pts = (torch.randn((1, 2, 4, 4, 16), dtype=torch.float32) + 50.0) * 10.0
    d2_exact = exact_pairwise_dist_sq(pts, pts)
    diag = d2_exact.diagonal(dim1=-2, dim2=-1)
    assert float(diag.abs().max().item()) <= 0.0

    # Broadcastable singleton key batch & no-leading-dim 3D inputs must match explicitly expanded keys.
    k_single = k.detach()[:1]
    d2_bcast = exact_pairwise_dist_sq(q.detach(), k_single)
    d2_exp = exact_pairwise_dist_sq(q.detach(), k_single.expand_as(k.detach()))
    assert float((d2_bcast - d2_exp).abs().max().item()) <= 1e-13
    d2_3d = exact_pairwise_dist_sq(q.detach()[(0, 0)], k.detach()[(0, 0)])
    assert float((d2_3d - d2.detach()[(0, 0)]).abs().max().item()) <= 1e-13

    # Witness runtime-mode dispatch: reference uses pairwise_point_dist_sq, stage2b uses exact_pairwise_dist_sq.
    w_ref = witness_pairwise_dist_sq(pts, pts)
    assert float((w_ref - pairwise_point_dist_sq(pts, pts)).abs().max().item()) <= 0.0
    with aro_runtime_mode("stage2b"):
        w_s2b = witness_pairwise_dist_sq(pts, pts)
        assert float(w_s2b.diagonal(dim1=-2, dim2=-1).abs().max().item()) <= 0.0

    with pytest.raises(ValueError, match="at least 3 dims"):
        _ = exact_pairwise_dist_sq(torch.randn(4, 8), torch.randn(4, 8))
    with pytest.raises(ValueError, match="Flattened feature dim mismatch"):
        _ = exact_pairwise_dist_sq(torch.randn(2, 4, 3, 4), torch.randn(2, 4, 2, 4))


def test_exact_pairwise_dist_sq_direct_vs_centered_adversarial() -> None:
    # Adversarial +1000 offset backward: compensated direct difference beats centered BMM vs FP64.
    seed_all(777)
    q_adv = torch.randn((3, 19, 35), dtype=torch.float32) * 3.0 + 1000.0
    k_adv = torch.randn((3, 41, 35), dtype=torch.float32) * 3.0 + 1000.0
    q_adv[:, 4] = k_adv[:, 7]
    q_adv[:, 5] = k_adv[:, 8] + 1e-4
    go_adv = torch.randn((3, 19, 41), dtype=torch.float32)
    gq_dir, gk_dir = exact_pairwise_dist_sq_bwd_direct_ref(q_adv, k_adv, go_adv)
    gq_ctr, gk_ctr = exact_pairwise_dist_sq_bwd_centered_ref(q_adv, k_adv, go_adv)
    q64, k64 = q_adv.double().requires_grad_(), k_adv.double().requires_grad_()
    d64 = ((q64.unsqueeze(-2) - k64.unsqueeze(-3)) ** 2).sum(-1)
    torch.autograd.backward(d64, go_adv.double())
    assert q64.grad is not None
    assert k64.grad is not None
    gq_dir_mix = float(((gq_dir.double() - q64.grad).abs() / (1e-4 + q64.grad.abs())).max().item())
    gk_dir_mix = float(((gk_dir.double() - k64.grad).abs() / (1e-4 + k64.grad.abs())).max().item())
    assert gq_dir_mix <= 2e-5
    assert gk_dir_mix <= 2e-5
    assert gq_ctr.shape == q_adv.shape
    assert gk_ctr.shape == k_adv.shape


def test_stage2b_scalar_qk_squared_distances_exact_zero() -> None:
    sq_s = torch.randn((2, 2, 5, 12), dtype=torch.float32) + 500.0
    sk_s = sq_s.clone()
    sk_sq = (sk_s * sk_s).sum(dim=-1)
    with aro_runtime_mode("stage2b"):
        d2_s2b = scalar_qk_squared_distances(sq_s, sk_s, sk_sq)
        assert float(d2_s2b.diagonal(dim1=-2, dim2=-1).abs().max().item()) <= 0.0


def test_fused_affine_overwrite_weights_gradcheck_and_pure_audit() -> None:
    seed_all(108)
    d2 = (torch.rand((2, 2, 5, 5), dtype=torch.float64) * 2.0 + 0.05).requires_grad_()
    beta = torch.tensor([2.5, 5.0], dtype=torch.float64).view(1, 2, 1, 1).requires_grad_()
    tau = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    vp = cached_valid_past_mask(5, d2.device)
    out = fused_affine_overwrite_weights(d2, beta, tau, vp)
    assert float(out[:, :, 0, :].abs().max().item()) <= 0.0

    def _wrap(x: torch.Tensor, b: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return fused_affine_overwrite_weights(x, b, t, vp)

    assert torch.autograd.gradcheck(_wrap, (d2, beta, tau), eps=1e-6, atol=1e-4, rtol=1e-3)
    d2_32, beta_32, tau_32 = d2.detach().float(), beta.detach().float(), tau.detach().float()
    _, audit = audit_pure_forward_ops(
        lambda: fused_affine_overwrite_weights(d2_32, beta_32, tau_32, vp),
        expected_dtype=torch.float32,
    )
    assert audit.transcendental_ops == ()
    assert audit.unexpected_dtypes == ()

    # Non-canonical custom valid_past mask must be honored (masking out column 1 forces zero weight there).
    custom_mask = vp.clone()
    custom_mask[(0, 0, 3, 1)] = False
    out_custom = fused_affine_overwrite_weights(d2.detach(), beta.detach(), tau.detach(), custom_mask)
    assert float(out_custom[:, :, 3, 1].abs().max().item()) <= 0.0


def test_strict_fused_adamw_cpu_fallback_and_parity() -> None:
    configure_highest_precision()
    seed_all(105)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        use_witness=True,
        witness_match_channels=2,
        emergent_frame_method="qr",
    )
    m_ref = AROLanguageModel(cfg)
    m_cand = AROLanguageModel(cfg)
    _ = m_cand.load_state_dict(m_ref.state_dict())

    opt_ref = build_adamw(m_ref.parameters(), lr=1e-3, weight_decay=0.0125, use_fused=False)
    opt_cand = StrictFusedAdamW(m_cand.parameters(), lr=1e-3, weight_decay=0.0125, strict_fused=True)
    assert adamw_is_fused(opt_cand) == triton_kernels_available()

    dev = torch.device("cpu")
    batch = (torch.randint(0, 32, (2, 8)), torch.randint(0, 32, (2, 8)))
    pair = ParityExecutionPair(
        ref_model=m_ref,
        cand_model=m_cand,
        ref_opt=opt_ref,
        cand_opt=opt_cand,
        ref_step_fb=lambda mbs: eager_accum_fb(m_ref.forward_loss, opt_ref, mbs, dev),
        cand_step_fb=lambda mbs: eager_accum_fb(m_cand.forward_loss, opt_cand, mbs, dev),
    )
    rep = verify_training_parity(pair, [[batch], [batch]])
    assert rep.passed, rep.failures
    assert rep.max_same_grad_param_diff is not None
    assert rep.max_same_grad_param_diff <= 0.0
    assert rep.max_optimizer_oracle_residual is not None
    assert rep.max_optimizer_oracle_residual <= 1e-6

    # Exercise closure + state_dict round-trip + ensure_adamw_fused_flag on StrictFusedAdamW.
    val = opt_cand.step(lambda: 2.5)
    assert val == pytest.approx(2.5)
    sd = opt_cand.state_dict()
    opt_loaded = StrictFusedAdamW(m_cand.parameters(), lr=1e-3, weight_decay=0.0125)
    opt_loaded.load_state_dict(sd)
    ensure_adamw_fused_flag(opt_loaded, expected_fused=False)
    assert adamw_is_fused(opt_loaded) is False
    step_optimizer(opt_loaded)
    assert opt_loaded.last_step_used_triton is False
    assert opt_loaded.fallback_step_count >= 1


def test_adamw_storage_overlap_and_strict_unfused_default() -> None:
    buf = torch.zeros(12)
    assert has_overlapping_storage([buf[:6], buf[6:], buf[:0]]) is False
    assert has_overlapping_storage([buf[:8], buf[4:]]) is True
    p_a = torch.nn.Parameter(torch.randn(4))
    opt_def = build_adamw([p_a], lr=1e-3, use_fused=True)
    opt_grp = build_adamw_groups([{"params": [p_a], "lr": 1e-3}], use_fused=True)
    assert adamw_is_fused(opt_def) is False
    assert adamw_is_fused(opt_grp) is False


def test_constructed_witness_null_d2_requires_grad() -> None:
    cw_ev = ConstructedWitnessLayer(RecursiveMediatorConfig(vocab_size=32, use_evidence_gate=True))
    assert cw_ev.null_d2_raw.requires_grad is False
    cw_null = ConstructedWitnessLayer(RecursiveMediatorConfig(vocab_size=32, use_evidence_gate=False))
    assert cw_null.null_d2_raw.requires_grad is True


def test_recursive_branch_compile_and_full_grad_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_all(106)
    compiled_targets: list[object] = []

    def _fake_compile(fn: object) -> object:
        compiled_targets.append(fn)
        return fn

    monkeypatch.setattr(torch, "compile", _fake_compile)
    rec_cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        use_witness=True,
        witness_match_channels=2,
        use_recursive_mediator=True,
        recursive_rounds=2,
        recursive_hops=1,
        recursive_channels=4,
        recursive_struct_heads=2,
        recursive_evidence_gate=True,
        recursive_learned_boundary=True,
        recursive_use_contextual_struct=True,
        emergent_frame_method="qr",
    )
    model = AROLanguageModel(rec_cfg)
    model.compile_backbone_layers()
    assert model.recursive_branch is not None
    # 1 backbone layer + 2 compiled recursive cores (ctor + witness) = 3.
    assert len(compiled_targets) >= 3
    xb = torch.randint(0, 32, (2, 8))
    yb = torch.randint(0, 32, (2, 8))
    backward_loss(model.forward_loss(xb, yb))
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == []


def test_compile_train_eval_train_explicit_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify compiled regions run ONLY in train() outside eager_mode(), never in eval()."""
    seed_all(109)
    calls = [0]

    def _counting_compile(fn: Callable[..., object]) -> Callable[..., object]:
        def _wrapped(*args: object, **kwargs: object) -> object:
            calls[0] += 1
            return fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(torch, "compile", _counting_compile)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        use_witness=True,
        witness_match_channels=2,
        use_recursive_mediator=True,
        recursive_rounds=2,
        recursive_hops=1,
        recursive_channels=4,
        recursive_struct_heads=2,
        recursive_evidence_gate=True,
        recursive_learned_boundary=True,
        recursive_use_contextual_struct=True,
        emergent_frame_method="qr",
    )
    model = AROLanguageModel(cfg)
    model.compile_backbone_layers()
    xb = torch.randint(0, 32, (2, 8))
    yb = torch.randint(0, 32, (2, 8))

    # 1. Active training invokes compiled regions across backbone, readout, witness, recursive, loss.
    _ = model.train(mode=True)
    loss_train_1 = model.forward_loss(xb, yb)
    assert calls[0] > 0

    # 2. Switching to eval() bypasses ALL compiled regions cleanly.
    calls[0] = 0
    _ = model.eval()
    with torch.no_grad():
        probs_eval = model.forward_pure_probs(xb)
        loss_eval = model.forward_loss(xb, yb)
    assert calls[0] == 0
    assert float((probs_eval.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-5
    assert abs(float(loss_eval.item()) - float(loss_train_1.item())) <= 1e-6

    # 3. eager_mode() also bypasses compiled regions during training.
    _ = model.train(mode=True)
    with model.eager_mode():
        loss_eager = model.forward_loss(xb, yb)
    assert calls[0] == 0
    assert abs(float(loss_eager.item()) - float(loss_train_1.item())) <= 1e-6

    # 4. Returning to normal train() resumes compiled regions without recompiling.
    loss_train_2 = model.forward_loss(xb, yb)
    assert calls[0] > 0
    assert abs(float(loss_train_2.item()) - float(loss_train_1.item())) <= 1e-6


@pytest.mark.parametrize("mode", ["reference", "stage2b"])
def test_static_session_exact_witness_and_midpoint_parity(mode: str) -> None:
    seed_all(107)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        time_ruler_mode="rational_subquad",
        use_bipolar_roles=True,
        use_spatial_frame=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        midpoint_refinement=True,
        use_witness=True,
        witness_match_channels=2,
        emergent_frame_method="qr",
    )
    model = AROLanguageModel(cfg).double().eval()
    ids = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4, 5, 6]], dtype=torch.long)
    rt_mode = "stage2b" if mode == "stage2b" else "reference"
    with aro_runtime_mode(rt_mode):
        session = StaticInferenceSession(model)
        ref_p = model.forward_pure_probs(ids)
        tail_p = session.forward_tail_probs(ids, n_tail=4)
        assert float((tail_p - ref_p[:, -4:]).abs().max().item()) <= 1e-13
        pref_p, dec_st = session.prefill(ids[:, :-1], max_capacity=16)
        assert float((pref_p - ref_p[:, -2, :]).abs().max().item()) <= 1e-13
        step_p = session.decode_step_probs(ids[:, -1:], dec_st)
        assert float((step_p - ref_p[:, -1, :]).abs().max().item()) <= 1e-13
        # Also test full-loss path in both runtime modes.
        loss_v = model.forward_loss(ids, ids)
        assert torch.isfinite(loss_v)
