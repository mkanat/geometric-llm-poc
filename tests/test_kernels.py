"""Unit tests for `aro.kernels`, strict-FP32 parity fixes, and recursive-branch optimizations."""

from __future__ import annotations

import ast
import os
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import _triton_ops, inference, kernels  # noqa: PLC2701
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
from aro.inference import StaticInferenceSession
from aro.kernels import (
    alg_swiglu_packed,
    aro_runtime_mode,
    exact_pairwise_dist_sq,
    fused_alg_gap_weights_and_stats,
    fused_vocab_alg_gap_nll,
    get_aro_runtime_mode,
    rational_swiglu_packed,
    scalar_projection,
    triton_kernels_available,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import (
    adamw_is_fused,
    backward_loss,
    build_adamw,
    build_adamw_groups,
    seed_all,
    step_optimizer,
)
from tests.invariant_checks import audit_pure_forward_ops

if TYPE_CHECKING:
    from collections.abc import Callable


def test_prefix_rms_scale_rejects_document_starts_without_causal() -> None:
    u = torch.randn(1, 2, 6, 1, 3)
    starts = torch.zeros(1, 6, dtype=torch.long)
    with pytest.raises(ValueError, match="causal"):
        _ = kernels.fused_causal_prefix_rms_scale(u, causal=False, starts=starts)


def test_runtime_mode_context_restores_previous_mode() -> None:
    assert get_aro_runtime_mode() == "reference"
    with aro_runtime_mode("stage2b"):
        assert get_aro_runtime_mode() == "stage2b"
    assert get_aro_runtime_mode() == "reference"


def test_stage2b_pure_forward_kernels_contain_no_transcendentals() -> None:
    violations = _triton_ops.audit_triton_kernel_sources()
    assert violations
    assert all(v == () for v in violations.values())


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("y = tl.exp(x)", ("tl.exp",)),
        ("y = tl.math.exp(x)", ("tl.math.exp",)),
        ("y = tl.math.log2(x) + tl.sigmoid(x)", ("tl.math.log2", "tl.sigmoid")),
        ("y = libdevice.exp(x)", ("libdevice.exp",)),
        ("y = libdevice.exp2(x)", ("libdevice.exp2",)),
        ("y = libdevice.expf(x)", ("libdevice.expf",)),
        ("y = tl.extra.cuda.libdevice.fast_logf(x)", ("tl.extra.cuda.libdevice.fast_logf",)),
        ("f = libdevice.tanh\ny = f(x)", ("libdevice.tanh",)),
        ("y = exp(x)", ("exp",)),
        ("y = obj.f(x).exp()", ("<expr>.exp",)),
        ("y = x * x + tl.sqrt(x) + tl.math.rsqrt(x) + cfg.log2_power", ()),
    ],
)
def test_transcendental_audit_walks_full_call_chains(
    source: str, expected: tuple[str, ...]
) -> None:
    assert _triton_ops.audit_triton_ast_for_transcendentals(ast.parse(source)) == expected


def test_rational_swiglu_packed_matches_fp64_oracle() -> None:  # noqa: PLR0914
    seed_all(129)
    ab = torch.randn(2, 3, 5888, dtype=torch.float32)
    a, b = ab.chunk(2, dim=-1)
    extremes = torch.tensor(
        [0.0, -0.0, 1e-32, -1e-32, 1e-6, -1e-6, 1e4, -1e4, 1e12, -1e12]
    )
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
        _, audit = audit_pure_forward_ops(
            lambda: rational_swiglu_packed(ab), expected_dtype=torch.float32
        )
        assert not audit.transcendental_ops
        assert not audit.unexpected_dtypes
    _ = ab.requires_grad_()
    with aro_runtime_mode("stage2b"):
        y = rational_swiglu_packed(ab)
        (grad,) = torch.autograd.grad(y, ab, dy)
        assert torch.equal(y, expected)
        assert torch.equal(grad[..., :2], zero_grad)
        torch.testing.assert_close(y.double(), y64, rtol=2e-6, atol=1e-23)
        torch.testing.assert_close(grad.double(), grad64, rtol=4e-5, atol=5e-7)
        # Empty, noncontiguous and FP64 inputs are all supported.
        assert rational_swiglu_packed(ab[:0]).shape == y[:0].shape
        assert torch.equal(
            rational_swiglu_packed(ab.transpose(0, 1)), expected.transpose(0, 1)
        )
        assert torch.autograd.gradcheck(rational_swiglu_packed, (ref[0, 0, -12:],))


def test_rational_and_distance_fake_ops_follow_op_shapes() -> None:
    # Meta-device (fake) kernels are what torch.compile traces; they must report the op's real
    # output shapes and contiguous gradients.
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
    assert torch.autograd.gradcheck(
        alg_swiglu_packed, (ab,), eps=1e-6, atol=1e-4, rtol=1e-3
    )

    ab32 = ab.detach().float()
    _, audit = audit_pure_forward_ops(
        lambda: alg_swiglu_packed(ab32), expected_dtype=torch.float32
    )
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
    beta = (
        torch.tensor([1.5, 2.5, 4.0], dtype=torch.float64)
        .view(1, 3, 1, 1)
        .requires_grad_()
    )

    mm = (
        "causal"
        if mask_mode == "causal"
        else ("strict_past" if mask_mode == "strict_past" else "none")
    )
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
        assert (
            float((mean_d - (ref_alpha * safe_sqrt(d2)).sum(-1)).abs().max().item())
            <= 1e-14
        )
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
        return fused_vocab_alg_gap_nll(
            d, ps, es, dn, targets=targets, gamma=gm, log2_power=5
        )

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
        safe_div(
            (psq2d.unsqueeze(-1) + e_sq.unsqueeze(0) - 2.0 * dot2d).clamp_min(0.0),
            denom,
        ),
        tgt2d,
        gamma,
        log2_power=5,
    )
    assert abs(float(loss2d.item()) - float(ref.item())) <= 1e-14

    with pytest.raises(ValueError, match="at least 2 dims"):
        _ = fused_vocab_alg_gap_nll(
            dot2d[0],
            psq2d[:1],
            e_sq,
            denom,
            targets=tgt2d[:1],
            gamma=gamma,
            log2_power=5,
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
            dot2d,
            psq2d,
            e_sq,
            torch.ones(2, dtype=torch.float64),
            targets=tgt2d,
            gamma=gamma,
            log2_power=5,
        )
    with pytest.raises(ValueError, match="targets device"):
        _ = fused_vocab_alg_gap_nll(
            dot2d,
            psq2d,
            e_sq,
            denom,
            targets=torch.empty_like(tgt2d, device="meta"),
            gamma=gamma,
            log2_power=5,
        )


def test_exact_pairwise_dist_sq_matches_reference_and_gradcheck() -> None:
    seed_all(104)
    q = torch.randn((2, 2, 5, 3, 4), dtype=torch.float64, requires_grad=True)
    k = torch.randn((2, 2, 7, 3, 4), dtype=torch.float64, requires_grad=True)
    d2 = exact_pairwise_dist_sq(q, k)
    ref = pairwise_point_dist_sq(q, k)
    assert float((d2 - ref).abs().max().item()) <= 1e-12
    assert torch.autograd.gradcheck(
        exact_pairwise_dist_sq, (q, k), eps=1e-6, atol=1e-4, rtol=1e-3
    )
    assert torch.equal(exact_pairwise_dist_sq(q, k, causal=True), d2.tril())

    # Broadcastable singleton key batch & no-leading-dim 3D inputs must match explicitly expanded keys.
    k_single = k.detach()[:1]
    d2_bcast = exact_pairwise_dist_sq(q.detach(), k_single)
    d2_exp = exact_pairwise_dist_sq(q.detach(), k_single.expand_as(k.detach()))
    assert float((d2_bcast - d2_exp).abs().max().item()) <= 1e-13
    d2_3d = exact_pairwise_dist_sq(q.detach()[(0, 0)], k.detach()[(0, 0)])
    assert float((d2_3d - d2.detach()[(0, 0)]).abs().max().item()) <= 1e-13

    with pytest.raises(ValueError, match="at least 3 dims"):
        _ = exact_pairwise_dist_sq(torch.randn(4, 8), torch.randn(4, 8))
    with pytest.raises(ValueError, match="Flattened feature dim mismatch"):
        _ = exact_pairwise_dist_sq(torch.randn(2, 4, 3, 4), torch.randn(2, 4, 2, 4))


def test_exact_pairwise_dist_sq_has_no_cancellation_for_identical_points() -> None:
    seed_all(104)
    pts = (torch.randn((1, 2, 4, 4, 16), dtype=torch.float32) + 50.0) * 10.0
    assert (
        float(
            exact_pairwise_dist_sq(pts, pts)
            .diagonal(dim1=-2, dim2=-1)
            .abs()
            .max()
            .item()
        )
        <= 0.0
    )
    with aro_runtime_mode("stage2b"):
        w_s2b = kernels.stage2b_pairwise_dist_sq(pts, pts)
    assert float(w_s2b.diagonal(dim1=-2, dim2=-1).abs().max().item()) <= 0.0


@pytest.mark.parametrize("causal", [False, True])
def test_exact_pairwise_dist_sq_large_inputs_match_fp64(*, causal: bool) -> None:
    # 1 x 64 x 70 x 2048 elements is above the CPU fallback's single-shot working-set budget.
    gen = torch.Generator().manual_seed(105)
    q = torch.randn((1, 64, 1, 2048), generator=gen)
    k = torch.randn((1, 70, 1, 2048), generator=gen)
    d2 = exact_pairwise_dist_sq(q, k, causal=causal)
    ref = torch.cdist(
        q.flatten(-2).double(),
        k.flatten(-2).double(),
        compute_mode="donot_use_mm_for_euclid_dist",
    ).square()
    torch.testing.assert_close(
        d2.double(), ref.tril() if causal else ref, rtol=1e-5, atol=0
    )


@pytest.mark.parametrize(
    ("width", "causal"), [(92, True), (92, False), (35, True), (16, False)]
)
def test_distance_tiles_and_strides_against_fp64(width: int, *, causal: bool) -> None:
    seed_all(135)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    q_dev, k_dev = q.to(dev).requires_grad_(), k.to(dev).requires_grad_()
    with aro_runtime_mode("stage2b"):
        out = exact_pairwise_dist_sq(
            q_dev.unsqueeze(-2), k_dev.unsqueeze(-2), causal=causal
        )
    torch.testing.assert_close(out.double().cpu(), ref, rtol=2e-6, atol=0)
    # Transposed, contiguous and broadcast (stride-0) upstream gradients.
    for weights in (grad, grad.contiguous(), grad[:, :1, :1].expand_as(grad)):
        expected = torch.autograd.grad(
            ref, (q64, k64), weights.double(), retain_graph=True
        )
        actual = torch.autograd.grad(
            out, (q_dev, k_dev), weights.to(dev), retain_graph=True
        )
        if dev.type != "cuda":
            # The CPU fallback's FP32 reduction cancels; only the CUDA kernel is compensated.
            continue
        for got, target in zip(actual, expected, strict=True):
            assert (
                (got.double().cpu() - target).abs() / (1e-4 + target.abs())
            ).max() <= 2e-5


def test_stage2b_causal_scalar_attention_matches_full_diagnostics() -> None:
    seed_all(145)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        scalar_separate_qk=True,
        scalar_metric_head_dims=(92,),
        attn_kernel="algebraic",
        gate_mode="algebraic",
        readout_mode="alg_gap",
        emergent_frame_dim=8,
        use_bipolar_roles=False,
        use_spatial_frame=True,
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
    seed_all(146)
    sq_s = torch.randn((2, 2, 5, 12), dtype=torch.float32) + 500.0
    sk_s = sq_s.clone()
    sk_sq = (sk_s * sk_s).sum(dim=-1)
    with aro_runtime_mode("stage2b"):
        d2_s2b = inference._scalar_qk_squared_distances(sq_s, sk_s, sk_sq)  # pyright: ignore[reportPrivateUsage]
        assert float(d2_s2b.diagonal(dim1=-2, dim2=-1).abs().max().item()) <= 0.0


def test_build_adamw_defaults_to_strict_unfused() -> None:
    p_a = torch.nn.Parameter(torch.randn(4))
    opt_def = build_adamw([p_a], lr=1e-3, use_fused=True)
    opt_grp = build_adamw_groups([{"params": [p_a], "lr": 1e-3}], use_fused=True)
    assert adamw_is_fused(opt_def) is False
    assert adamw_is_fused(opt_grp) is False


def test_recursive_branch_trains_every_parameter() -> None:
    seed_all(106)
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
    xb = torch.randint(0, 32, (2, 8))
    yb = torch.randint(0, 32, (2, 8))
    backward_loss(model.forward_loss(xb, yb))
    missing = [
        n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert missing == []
    assert all(
        bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
        if p.grad is not None
    )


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
        vocab_size=32,
        num_channels=8,
        spatial_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_separate_qk=True,
        scalar_metric_head_dims=(5, 5),
        time_ruler_mode="rational_subquad",
        emergent_frame_method="qr",
        attn_kernel="algebraic",
        gate_mode="algebraic",
        scalar_ffn_activation="rational_silu",
        readout_mode="alg_gap",
        readout_log2_power=7,
        use_witness=True,
        witness_match_channels=4,
    )


def test_packed_qkv_capture_trains_bit_identically() -> None:
    seed_all(42)
    cfg = _rf_config()
    ref = AROLanguageModel(cfg)
    model = AROLanguageModel(cfg)
    _ = model.load_state_dict(ref.state_dict())
    opts = [torch.optim.AdamW(m.parameters()) for m in (ref, model)]
    ids = torch.arange(16).view(2, 8)

    with model.packed_qkv_for_capture():
        for _step in range(2):
            for opt in opts:
                opt.zero_grad()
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


def test_projection_precision_rejects_unknown_modes() -> None:
    with pytest.raises(ValueError, match="projection_precision"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "projection_precision": "bf16_b"})


def test_selective_bf16_fp32_mm_and_backward() -> None:
    seed_all(22)
    x = torch.randn(7, 13, requires_grad=True)
    w = torch.randn(11, 13, requires_grad=True)
    grad = torch.randn(7, 11)
    assert torch.equal(scalar_projection(x, w), torch.nn.functional.linear(x, w))
    with kernels.fast_hopper_mode():
        y = scalar_projection(x, w)
    dx, dw = torch.autograd.grad(y, (x, w), grad)
    a, b, g = (t.bfloat16().float() for t in (x, w, grad))
    assert torch.equal(y, a @ b.T)
    assert torch.equal(dx, g @ b)
    assert torch.equal(dw, g.T @ a)
    assert not torch.equal(dw, dw.bfloat16().float())


def test_bf16_rational_ffn_declines_outside_stage2b_cuda() -> None:
    seed_all(184)
    x = torch.randn(2, 7, 13)
    w12 = torch.randn(34, 13)
    w3 = torch.randn(13, 17)
    assert kernels.try_bf16_rational_ffn(x, w12, w3) is None
    with aro_runtime_mode("stage2b"):
        assert kernels.try_bf16_rational_ffn(x, w12, w3) is None


@pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_kernels_available()),
    reason="Requires CUDA+Triton",
)
def test_bf16_rational_ffn_matches_unfused_bf16_projections() -> None:
    seed_all(184)
    dev = torch.device("cuda")
    x = torch.randn(2, 7, 13, device=dev, requires_grad=True)
    w12 = torch.randn(34, 13, device=dev, requires_grad=True)
    w3 = torch.randn(13, 17, device=dev, requires_grad=True)
    grad = torch.randn_like(x)
    prev_bf16_red = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        with aro_runtime_mode("stage2b"):
            with kernels.fast_hopper_mode():
                ref = scalar_projection(rational_swiglu_packed(scalar_projection(x, w12)), w3)
            expected = torch.autograd.grad(ref, (x, w12, w3), grad)
            out = kernels.try_bf16_rational_ffn(x, w12, w3)
            assert out is not None
            actual = torch.autograd.grad(out, (x, w12, w3), grad)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16_red
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    for got, target in zip(actual, expected, strict=True):
        assert got.dtype == torch.float32
        torch.testing.assert_close(got, target, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize(("batch", "tail"), [(1, 3), (2, 40)])
def test_paired_tail_matches_independent_sessions(batch: int, tail: int) -> None:
    seed_all(7)
    model = AROLanguageModel(_rf_config()).eval()
    ids = torch.randint(0, 32, (batch, 16))
    on = StaticInferenceSession(model)
    off = StaticInferenceSession(model, disable_witness=True)
    expected = (
        on.forward_tail_log_probs(ids, n_tail=tail),
        off.forward_tail_log_probs(ids, n_tail=tail),
    )
    actual = on.forward_tail_log_probs_paired(ids, n_tail=tail)
    assert all(map(torch.equal, expected, actual, strict=True))
    with pytest.raises(ValueError, match="witness-enabled"):
        _ = off.forward_tail_log_probs_paired(ids)


def _panel_inputs(*, requires_grad: bool) -> tuple[torch.Tensor, ...]:
    seed_all(31)
    rows, vocab_size, width = 1536, 4096, 64
    points = torch.randn(rows, width, requires_grad=requires_grad)
    vocab = torch.randn(vocab_size, width, requires_grad=requires_grad)
    norms = vocab.detach().square().sum(1).requires_grad_(requires_grad)
    den = torch.tensor(2.0 * width, requires_grad=requires_grad)
    gamma = torch.tensor(2.0, requires_grad=requires_grad)
    return points, vocab, norms, den, gamma, torch.randint(vocab_size, (rows,))


def _panel_loss(inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    points, vocab, norms, den, gamma, targets = inputs
    return kernels.panel_vocab_nll(
        points, vocab, norms, den, targets=targets, gamma=gamma, log2_power=4, norm_bias_lambda=0.1
    )


def _gemm_calls(fn: Callable[[], object]) -> int:
    """Count the matrix products `fn` runs on the CPU."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        _ = fn()
    events = cast("list[tuple[str, int]]", [(e.key, e.count) for e in prof.key_averages()])  # pyright: ignore[reportUnknownVariableType]
    return sum(count for key, count in events if key in {"aten::mm", "aten::addmm", "aten::addmm_"})


def test_panel_vocab_nll_without_autograd_matches_training_loss_and_skips_gradients() -> None:
    inputs = _panel_inputs(requires_grad=True)
    train = _panel_loss(inputs)
    assert train.grad_fn is not None
    with torch.no_grad():
        evaluated = _panel_loss(inputs)
    frozen = _panel_loss(_panel_inputs(requires_grad=False))
    assert evaluated.grad_fn is None
    assert torch.equal(evaluated, train.detach())
    with torch.no_grad():
        # Shape inference (used by torch.compile tracing) yields the scalar loss.
        meta = _panel_loss(tuple(t.to("meta") for t in inputs))
    assert meta.shape == ()
    assert meta.device.type == "meta"
    assert torch.equal(frozen, train.detach())
    # Per readout panel, training computes the point and vocabulary gradients (two more
    # products) inside the forward; evaluation runs only the distance product.
    with torch.no_grad():
        eval_gemms = _gemm_calls(lambda: _panel_loss(inputs))
    assert eval_gemms > 0
    assert _gemm_calls(lambda: _panel_loss(inputs)) == 3 * eval_gemms


def test_mixed_attention_product_returns_fp32_input_gradients() -> None:
    seed_all(32)
    left = torch.randn(2, 3, 5, 7, requires_grad=True)
    right = torch.randn(2, 3, 4, 7).transpose(-1, -2).requires_grad_()
    out = kernels.mixed_attention_product(left, right)
    grad = torch.randn_like(out)
    d_left, d_right = torch.autograd.grad(out, (left, right), grad)
    a, b, g = (t.detach().bfloat16().float().flatten(0, 1) for t in (left, right, grad))
    assert torch.equal(out.flatten(0, 1), torch.bmm(a, b))
    assert d_left.dtype == d_right.dtype == torch.float32
    assert torch.equal(d_left.flatten(0, 1), torch.bmm(g, b.transpose(1, 2)))
    assert torch.equal(d_right.flatten(0, 1), torch.bmm(a.transpose(1, 2), g))
    assert not torch.equal(d_left, d_left.bfloat16().float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="BF16 reduction flags only affect CUDA")
def test_bf16_projection_backward_follows_forward_reduction_check() -> None:
    seed_all(33)
    dev = torch.device("cuda")
    x = torch.randn(7, 13, device=dev, requires_grad=True)
    w = torch.randn(11, 13, device=dev, requires_grad=True)
    matmul = torch.backends.cuda.matmul
    prev = matmul.allow_bf16_reduced_precision_reduction
    try:
        with kernels.fast_hopper_mode():
            y = scalar_projection(x, w)
        # Leaving the mixed scope before backward must not change or reject the backward.
        matmul.allow_bf16_reduced_precision_reduction = True
        dx, dw = torch.autograd.grad(y, (x, w), torch.ones_like(y))
        assert dx.dtype == dw.dtype == torch.float32
        with pytest.raises(RuntimeError, match="reduced-precision"):
            _ = scalar_projection(x, w, bf16_output=True)
    finally:
        matmul.allow_bf16_reduced_precision_reduction = prev


@pytest.mark.skipif(
    not (torch.cuda.is_available() and triton_kernels_available()),
    reason="Requires CUDA+Triton",
)
def test_document_mean_scan_accepts_noncontiguous_starts() -> None:
    seed_all(34)
    dev = torch.device("cuda")
    starts = torch.tensor([[0, 0, 2, 3, 3, 3], [0, 1, 1, 1, 4, 4]], device=dev)
    strided = starts.t().contiguous().t()
    assert not strided.is_contiguous()
    x = torch.randn(2, 3, 6, 5, device=dev)
    expected = kernels.document_mean(x, starts)
    with aro_runtime_mode("stage2b"):
        actual = kernels.document_mean(x, strided)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_selective_bf16_projection_rejects_non_fp32_operands() -> None:
    x, w = torch.randn(3, 4, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="FP32"):
        _ = scalar_projection(x, w, bf16_output=True)


def test_fast_hopper_mode_restores_backend_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "0")
    monkeypatch.delenv("TORCHINDUCTOR_NUMERICS", raising=False)
    with kernels.fast_hopper_mode():
        assert kernels.fast_hopper_enabled()
    assert not kernels.fast_hopper_enabled()
    assert os.environ["TRITON_DEFAULT_FP_FUSION"] == "0"
    assert "TORCHINDUCTOR_NUMERICS" not in os.environ


def test_triton_launch_counts_reset_to_zero() -> None:
    kernels.reset_triton_launch_counts()
    counts = kernels.get_triton_launch_counts()
    assert counts
    assert set(counts.values()) == {0}
    assert kernels.triton_kernels_available() is _triton_ops.triton_available()
