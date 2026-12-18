"""Unit tests for `aro.kernels`, strict-FP32 parity fixes, and recursive-branch optimizations."""

from __future__ import annotations

import ast
import os
from contextlib import nullcontext
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import _triton_ops, kernels  # noqa: PLC2701
from aro.geometry import (
    alg_gap_nll,
    alg_gap_weights_and_min,
    alg_sigmoid,
    cached_causal_mask,
    cached_valid_past_mask,
    pairwise_point_dist_sq,
    rational_sigmoid,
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
    rational_swiglu_packed,
    reset_triton_launch_counts,
    scalar_projection,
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

_INTERPRET = triton_kernels_available() and os.environ.get("TRITON_INTERPRET") == "1"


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
    assert "aro::rational_swiglu_packed_fwd" in audit.pure_forward_custom_ops
    assert "_rational_swiglu_packed_fwd_kernel" in audit.pure_forward_triton_kernels
    assert "_rational_horner" in audit.pure_forward_triton_kernels
    assert "aro::vocab_alg_gap_nll_fwd" in audit.loss_only_custom_ops
    assert audit_triton_ast_for_transcendentals(ast.parse("y = tl.exp(x)")) == ("tl.exp",)


@pytest.mark.filterwarnings("ignore:overflow encountered in multiply:RuntimeWarning:triton.runtime.interpreter")
def test_rational_swiglu_packed_fp64_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914
    # On CPU with TRITON_INTERPRET=1 exercise the real JIT bodies, custom
    # autograd edge and both launchers, including the final partial tile.
    seed_all(129)
    ab = torch.randn(2, 3, 5888, dtype=torch.float32)
    a, b = ab.chunk(2, dim=-1)
    extremes = torch.tensor([0.0, -0.0, 1e-32, -1e-32, 1e-6, -1e-6, 1e4, -1e4, 1e12, -1e12])
    a[..., : extremes.numel()] = extremes
    dy = torch.randn(3, 2, 2944).transpose(0, 1)
    expected = (a * rational_sigmoid(a)) * b
    zero_grad = (dy[..., :2] * b[..., :2]) * 0.5
    ref = ab.double().requires_grad_()
    a64, b64 = ref.chunk(2, dim=-1)
    t = torch.where(a64 < 0, -a64, a64)
    inv = (2 + t + t.square() / 2 + t**3 / 6 + t**4 / 24).reciprocal()
    y64 = a64 * torch.where(a64 < 0, inv, 1 - inv) * b64
    (grad64,) = torch.autograd.grad(y64, ref, dy.double())
    with aro_runtime_mode("stage2b"):
        _, audit = audit_pure_forward_ops(lambda: rational_swiglu_packed(ab), expected_dtype=torch.float32)
        assert not audit.transcendental_ops
        assert not audit.unexpected_dtypes
    if _INTERPRET:
        def is_fp32(x: torch.Tensor) -> bool:
            return x.dtype == torch.float32

        monkeypatch.setattr(kernels, "_can_use_triton_fp32_cuda", is_fp32)
    reset_triton_launch_counts()
    _ = ab.requires_grad_()
    with aro_runtime_mode("stage2b"):
        y = rational_swiglu_packed(ab)
        (grad,) = torch.autograd.grad(y, ab, dy)
        assert torch.equal(y, expected)
        assert torch.equal(grad[..., :2], zero_grad)
        torch.testing.assert_close(y.double(), y64, rtol=2e-6, atol=1e-23)
        torch.testing.assert_close(grad.double(), grad64, rtol=4e-5, atol=5e-7)
        counts = get_triton_launch_counts()
        assert counts["rational_swiglu_fwd"] == counts["rational_swiglu_bwd"] == int(_INTERPRET)
        # Empty, noncontiguous and FP64 inputs retain the ordinary autograd path.
        assert rational_swiglu_packed(ab[:0]).shape == y[:0].shape
        assert torch.equal(rational_swiglu_packed(ab.transpose(0, 1)), expected.transpose(0, 1))
        assert torch.autograd.gradcheck(rational_swiglu_packed, (ref[0, 0, -12:],))
        assert get_triton_launch_counts() == counts
        if _INTERPRET:
            tail = torch.tensor([-1e6, -1e8, 1.0, 1.0], requires_grad=True)
            oracle = tail.detach().double().requires_grad_()
            (got,) = torch.autograd.grad(rational_swiglu_packed(tail).sum(), tail)
            (target,) = torch.autograd.grad(rational_swiglu_packed(oracle).sum(), oracle)
            torch.testing.assert_close(got.double(), target, rtol=2e-6, atol=0)


def test_rational_and_distance_fake_ops() -> None:
    ab = torch.empty((2, 7, 18), device="meta", requires_grad=True)
    fp32, bf16, causal = False, True, True
    y = kernels._OP_RATIONAL_FWD(ab, fp32)  # pyright: ignore[reportPrivateUsage]
    assert y.shape == (2, 7, 9)
    assert y.is_contiguous()
    (gab,) = torch.autograd.grad(y.sum(), ab)
    assert gab.shape == ab.shape
    mixed = kernels._OP_RATIONAL_FWD(ab, bf16)  # pyright: ignore[reportPrivateUsage]
    assert mixed.shape == y.shape
    assert mixed.dtype == torch.bfloat16
    dab = kernels._OP_RATIONAL_BWD(ab, y, bf16)  # pyright: ignore[reportPrivateUsage]
    assert dab.shape == ab.shape
    assert dab.dtype == torch.bfloat16
    q = ab.transpose(1, 2)
    k = torch.empty(2, 5, 7, device="meta", requires_grad=True)
    d = kernels._OP_EXACT_DIST_FWD(q, k, causal)  # pyright: ignore[reportPrivateUsage]
    assert d.shape == (2, 18, 5)
    gq, gk = torch.autograd.grad(d.sum(), (q, k))
    assert gq.shape == q.shape
    assert gk.shape == k.shape
    assert gq.is_contiguous()
    assert gk.is_contiguous()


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
    assert torch.equal(exact_pairwise_dist_sq(q, k, causal=True), d2_chunked.tril())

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


@pytest.mark.parametrize(("width", "causal"), [(92, True), (92, False), (35, True), (16, False)])
def test_distance_tiles_and_strides_against_fp64(width: int, *, causal: bool) -> None:
    seed_all(135)
    q = 1000 + 3 * torch.randn(2, 19, width)
    k = 1000 + 3 * torch.randn(2, 41, width)
    q[:, 8] = k[:, 7]
    q[:, 9] = k[:, 8] + 1e-4
    # Force cancellation of large opposite products at adjacent source indices.
    k[:, 1] = k[:, 0]
    grad = torch.randn(2, 41, 19).transpose(1, 2)
    grad[:, :, 0] = 1000
    grad[:, :, 1] = -1000
    q64, k64 = q.double().requires_grad_(), k.double().requires_grad_()
    ref = ((q64.unsqueeze(2) - k64.unsqueeze(1)) ** 2).sum(-1)
    if causal:
        ref = ref.tril()
    if _INTERPRET:
        out = kernels._OP_EXACT_DIST_FWD(q.requires_grad_(), k.requires_grad_(), causal)  # pyright: ignore[reportPrivateUsage]
        sequential = torch.zeros_like(out)
        for feature in range(width):
            sequential += (q[:, :, None, feature] - k[:, None, :, feature]).square()
        assert torch.equal(out, sequential.tril() if causal else sequential)
    else:
        out = exact_pairwise_dist_sq(q.unsqueeze(-2), k.unsqueeze(-2), causal=causal)
    torch.testing.assert_close(out.double(), ref, rtol=2e-6, atol=0)
    for weights in (grad, grad.contiguous(), grad[:, :1, :1].expand_as(grad)):
        expected = torch.autograd.grad(ref, (q64, k64), weights.double(), retain_graph=True)
        direct = exact_pairwise_dist_sq_bwd_direct_ref(q, k, weights.tril() if causal else weights)
        if _INTERPRET:
            actual = torch.autograd.grad(out, (q, k), weights, retain_graph=True)
            for got, oracle in zip(actual, direct, strict=True):
                torch.testing.assert_close(got, oracle, rtol=0, atol=0)
        for got, target in zip(direct, expected, strict=True):
            assert ((got.double() - target).abs() / (1e-4 + target.abs())).max() <= 2e-5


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


def test_stage2b_causal_scalar_attention_matches_full_diagnostics() -> None:
    seed_all(145)
    cfg = AROLMConfig(
        vocab_size=32, max_seq_len=16, num_channels=4, spatial_dim=8, n_layers=1,
        n_heads=2, scalar_dim=16, scalar_separate_qk=True, scalar_metric_head_dims=(92,),
        attn_kernel="algebraic", gate_mode="algebraic", readout_mode="alg_gap",
        emergent_frame_dim=8, use_bipolar_roles=False, use_spatial_frame=True,
    )
    attn = AROLanguageModel(cfg).aro_layers[0].attn
    x, s = torch.randn(2, 9, 4, 8), torch.randn(2, 9, 16)
    params = tuple(attn.parameters())
    with aro_runtime_mode("stage2b"):
        y, z = attn.forward(x, s)
        ref_y, ref_z, diag = attn.forward_with_diagnostics(x, s)
        assert z is not None
        assert ref_z is not None
        assert torch.equal(y, ref_y)
        assert torch.equal(z, ref_z)
        assert diag.d_hat.triu(1).any()
        assert not diag.alpha.triu(1).any()
        actual = torch.autograd.grad(y.sum() + z.sum(), params)
        expected = torch.autograd.grad(ref_y.sum() + ref_z.sum(), params)
        for got, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)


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


def _rf_config() -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32, num_channels=8, spatial_dim=8, n_layers=2, n_heads=2,
        scalar_dim=16, scalar_separate_qk=True, scalar_metric_head_dims=(5, 5),
        time_ruler_mode="rational_subquad", emergent_frame_method="qr",
        attn_kernel="algebraic", gate_mode="algebraic", scalar_ffn_activation="rational_silu",
        readout_mode="alg_gap", readout_log2_power=7, use_witness=True, witness_match_channels=4,
    )


def test_projection_default_and_capture_pack_preserve_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    seed_all(42)
    cfg = _rf_config()
    ref = AROLanguageModel(cfg)
    model = AROLanguageModel(replace(cfg, projection_precision="fp32"))
    _ = model.load_state_dict(ref.state_dict())
    assert cfg.projection_precision == "fp32"
    assert AROLMConfig.from_dict({"vocab_size": 32}).projection_precision == "fp32"
    with pytest.raises(ValueError, match="projection_precision"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "projection_precision": "bf16"})
    opts = [torch.optim.AdamW(m.parameters()) for m in (ref, model)]
    ids = torch.arange(16).view(2, 8)

    def original(x: torch.Tensor, weight: torch.Tensor, *, bf16: bool) -> torch.Tensor:
        assert not bf16
        return torch.nn.functional.linear(x, weight)

    with model.packed_qkv_for_capture():
        assert not has_overlapping_storage(list(model.parameters()))
        for _step in range(2):
            for opt in opts:
                opt.zero_grad()
            with monkeypatch.context() as patch:
                patch.setattr("aro.layers.scalar_projection", original)
                expected = ref.forward_pure_probs(ids)
                ref_loss = ref.forward_loss(ids, ids + 1)
                backward_loss(ref_loss)
            assert torch.equal(expected, model.forward_pure_probs(ids))
            loss = model.forward_loss(ids, ids + 1)
            assert torch.equal(ref_loss, loss)
            backward_loss(loss)
            for p, q in zip(ref.parameters(), model.parameters(), strict=True):
                assert p.grad is not None
                assert q.grad is not None
                assert torch.equal(p.grad, q.grad)
            for opt in opts:
                step_optimizer(opt)
    assert torch.equal(ref.forward_pure_probs(ids), model.forward_pure_probs(ids))
    reference = cast("dict[str, torch.Tensor]", ref.state_dict())
    for name, value in cast("dict[str, torch.Tensor]", model.state_dict()).items():
        assert torch.equal(value, reference[name])


@pytest.mark.parametrize("extended", [False, True])
def test_selective_bf16_boundaries(monkeypatch: pytest.MonkeyPatch, *, extended: bool) -> None:
    seed_all(42)
    cfg = replace(_rf_config(), projection_precision="bf16_b" if extended else "bf16_a")
    assert AROLMConfig.from_dict(asdict(cfg), strict=True) == cfg
    model = AROLanguageModel(cfg)
    ids = torch.arange(16).view(2, 8)
    seen: list[tuple[int, ...]] = []

    def observe(x: torch.Tensor, weight: torch.Tensor, *, bf16: bool) -> torch.Tensor:
        assert x.dtype == weight.dtype == torch.float32
        if bf16:
            seen.append(tuple(weight.shape))
        out = scalar_projection(x, weight, bf16=bf16)
        assert out.dtype == torch.float32
        return out

    monkeypatch.setattr("aro.layers.scalar_projection", observe)
    probs, audit = audit_pure_forward_ops(lambda: model.forward_pure_probs(ids), expected_dtype=torch.float32)
    assert not audit.transcendental_ops
    assert probs.dtype == torch.float32
    attention = [(36, 16), (16, 20)] if extended else []
    assert seen == ([*attention, (128, 16), (16, 64)]) * cfg.n_layers
    opt = torch.optim.AdamW(model.parameters())
    with model.packed_qkv_for_capture():
        loss = model.forward_loss(ids, ids + 1)
        assert loss.dtype == torch.float32
        assert bool(torch.isfinite(loss))
        backward_loss(loss)
    step_optimizer(opt)
    for p in model.parameters():
        assert p.grad is not None
        assert p.grad.dtype == p.dtype == torch.float32
        assert bool(torch.isfinite(p.grad).all())
        for key in ("exp_avg", "exp_avg_sq"):
            assert cast("torch.Tensor", opt.state[p][key]).dtype == torch.float32


def test_selective_bf16_fp32_mm_and_backward() -> None:
    seed_all(22)
    x = torch.randn(7, 13, requires_grad=True)
    w = torch.randn(11, 13, requires_grad=True)
    grad = torch.randn(7, 11)
    y = scalar_projection(x, w, bf16=True)
    dx, dw = torch.autograd.grad(y, (x, w), grad)
    a, b, g = (t.bfloat16().float() for t in (x, w, grad))
    assert torch.equal(y, a @ b.T)
    assert torch.equal(dx, g @ b)
    assert torch.equal(dw, g.T @ a)
    assert not torch.equal(dw, dw.bfloat16().float())


def test_bf16_rational_ffn_cast_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    seed_all(184)
    x = torch.randn(2, 7, 13, requires_grad=True)
    w12 = torch.randn(34, 13, requires_grad=True)
    w3 = torch.randn(13, 17, requires_grad=True)
    grad = torch.randn_like(x)
    ab = scalar_projection(x, w12, bf16=True)
    hidden = rational_swiglu_packed(ab)
    ref = scalar_projection(hidden, w3, bf16=True)
    dh_ref, dab_ref = torch.autograd.grad(ref, (hidden, ab), grad, retain_graph=True)
    expected = torch.autograd.grad(ref, (x, w12, w3), grad)
    assert kernels.try_bf16_rational_ffn(x, w12, w3) is None

    def launch(
        packed: torch.Tensor, dh: torch.Tensor | None = None, *, bf16_output: bool
    ) -> torch.Tensor:
        assert bf16_output
        assert packed.dtype == torch.float32
        assert torch.equal(packed, ab.view_as(packed))
        if dh is not None:
            assert dh.dtype == torch.float32
            assert torch.equal(dh, dh_ref.view_as(dh))
        # Triton 3.9's CPU interpreter truncates implicit BF16 stores.
        # Use PyTorch's round-to-nearest cast to model the CUDA store.
        if _INTERPRET:
            return _triton_ops.launch_rational_swiglu_packed(packed, dh).bfloat16()
        value = hidden if dh is None else dab_ref
        return value.detach().flatten(0, 1).bfloat16()

    def enable(_t: torch.Tensor) -> bool:
        return True

    monkeypatch.setattr(kernels, "_can_use_triton_fp32_cuda", enable)
    monkeypatch.setattr(kernels, "launch_rational_swiglu_packed", launch)
    out = kernels.try_bf16_rational_ffn(x, w12, w3)
    assert out is not None
    assert torch.equal(out, ref)
    actual = torch.autograd.grad(out, (x, w12, w3), grad)
    for got, target in zip(actual, expected, strict=True):
        assert got.dtype == torch.float32
        assert torch.equal(got, target)


@pytest.mark.parametrize(("batch", "tail"), [(1, 1), (1, 3), (2, 5), (2, 40)])
def test_paired_tail_matches_independent_sessions(
    batch: int, tail: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_all(7)
    model = AROLanguageModel(_rf_config()).eval()
    ids = torch.randint(0, 32, (batch, 16))
    on = StaticInferenceSession(model)
    off = StaticInferenceSession(model, disable_witness=True)
    expected = on.forward_tail_log_probs(ids, n_tail=tail), off.forward_tail_log_probs(ids, n_tail=tail)
    calls = 0
    run = on._run_backbone_full  # pyright: ignore[reportPrivateUsage]

    def counted(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        return run(x)

    monkeypatch.setattr(on, "_run_backbone_full", counted)
    actual = on.forward_tail_log_probs_paired(ids, n_tail=tail)
    assert calls == 1
    assert all(map(torch.equal, expected, actual, strict=True))
    with pytest.raises(ValueError, match="witness-enabled"):
        _ = off.forward_tail_log_probs_paired(ids)


def test_adamw_chunk_coverage_and_alignment() -> None:
    block = _triton_ops.ADAMW_BLOCK_SIZE
    sizes = [1, block - 1, block, block + 1, 2 * block]
    active: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for n in sizes:
        p = torch.empty(n + 1)[1:]
        active.append((p, torch.empty(n), torch.empty(n), torch.empty(n)))
    table = kernels._build_adamw_launch_table(active, torch.device("cpu"))  # pyright: ignore[reportPrivateUsage]
    ptrs, _, _, _, numels, indices, offsets = table.tables
    assert numels.numpy().tolist() == sizes
    assert all(ptr % 16 == 4 for ptr in cast("list[int]", ptrs.numpy().tolist()))
    assert table.total_chunks == 7
    assert indices.numpy().tolist() == [0, 1, 2, 3, 3, 4, 4]
    assert offsets.numpy().tolist() == [0, 0, 0, 0, block, 0, block]


@pytest.mark.skipif(not _INTERPRET, reason="Requires Triton CPU interpreter")
@pytest.mark.parametrize(("decay", "beta1"), [(0.0, 0.9), (0.03325444, 0.25)])
def test_interpreted_adamw_oracle(monkeypatch: pytest.MonkeyPatch, decay: float, beta1: float) -> None:
    seed_all(143)

    def enable(_p: torch.Tensor, _grad: torch.Tensor) -> bool:
        return True

    def device(_dev: object) -> nullcontext[None]:
        return nullcontext()

    monkeypatch.setattr(kernels, "_is_triton_adamw_tensor_pair", enable)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", device)
    ps = [torch.nn.Parameter(torch.randn(1027)), torch.nn.Parameter(torch.randn(515)[1:])]
    copies = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    cand = StrictFusedAdamW(ps, weight_decay=decay, betas=(beta1, 0.999))
    ref = torch.optim.AdamW(copies, weight_decay=decay, betas=(beta1, 0.999), fused=False)
    for _ in range(3):
        for p, q in zip(ps, copies, strict=True):
            p.grad = q.grad = torch.randn_like(p)
        step_optimizer(ref)
        step_optimizer(cand)
        for p, q in zip(ps, copies, strict=True):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=0)
            for name in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(cand.state[p][name], ref.state[q][name], atol=1e-6, rtol=0)
    assert cand.triton_step_count == 3
    assert cand.fallback_step_count == 0


def test_adamw_scalar_rounding_matches_cpu_tensor() -> None:
    for x in (0.0, -0.0, 1.0 - 0.03325444 * 0.0005, 1.0 - 0.999, 1e-8, 1e-42, -0.006 / 0.1):
        assert _triton_ops._f32_scalar(x).hex() == float(torch.tensor(x, dtype=torch.float32)).hex()  # pyright: ignore[reportPrivateUsage]


def test_distance_backward_preserves_transposed_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    q = torch.randn(2, 4, 5)
    k = torch.randn(2, 3, 5)
    grad = torch.randn(2, 3, 4).transpose(1, 2)

    def launch(
        a: torch.Tensor, b: torch.Tensor, g: torch.Tensor, *, causal: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not causal
        assert g is grad
        assert g.transpose(1, 2).is_contiguous()
        return exact_pairwise_dist_sq_bwd_direct_ref(a, b, g)

    monkeypatch.setattr(kernels, "launch_exact_pairwise_dist_sq_bwd", launch)
    got = kernels._impl_exact_pairwise_dist_sq_bwd(q, k, grad, causal=False)  # pyright: ignore[reportPrivateUsage]
    ref = exact_pairwise_dist_sq_bwd_direct_ref(q, k, grad.contiguous())
    assert all(map(torch.equal, got, ref, strict=True))
