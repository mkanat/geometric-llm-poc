"""Unit tests for `aro.kernels`, strict-FP32 parity, and Arm C inference/capture paths."""

from __future__ import annotations

import ast
import os
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import _hopper_fp8, _triton_attn, _triton_geom, _triton_ops, kernels  # noqa: PLC2701
from aro.geometry import (
    alg_gap_nll,
    build_emergent_spatial_frame,
    channel_pairwise_dist_sq,
    document_starts,
    frame_role_axes,
    rational_sigmoid,
    safe_div,
    zero_sum_contrast_matrix,
)
from aro.inference import StaticInferenceSession
from aro.kernels import (
    aro_runtime_mode,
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
    highest_precision_scope,
    seed_all,
    step_optimizer,
)
from tests.invariant_checks import audit_pure_forward_ops, pairwise_rms_scale_oracle

if TYPE_CHECKING:
    from collections.abc import Callable


def test_fused_causal_prefix_rms_scale_matches_reference_and_document_starts() -> None:
    seed_all(51)
    u = torch.randn(2, 2, 6, 2, 4, dtype=torch.float32)
    ref = pairwise_rms_scale_oracle(
        channel_pairwise_dist_sq(u), ref_scale=torch.tensor(1.2), ref_weight=1e-3
    )
    got = kernels.fused_causal_prefix_rms_scale(u, ref_scale=torch.tensor(1.2), ref_weight=1e-3)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    with kernels.fast_hopper_mode():
        got_hopper = kernels.fused_causal_prefix_rms_scale(
            u, ref_scale=torch.tensor(1.2), ref_weight=1e-3
        )
    torch.testing.assert_close(got_hopper, ref, rtol=1e-5, atol=1e-6)

    # Empty batch falls back cleanly.
    empty = kernels.fused_causal_prefix_rms_scale(
        u[:0], ref_scale=torch.tensor(1.2), ref_weight=1e-3
    )
    assert empty.shape == (0, 2, 6, 1)

    # Document-isolated prefix scale matches single-document scale on each segment.
    starts = torch.tensor([[0, 0, 0, 3, 4, 4], [0, 1, 1, 1, 4, 4]], dtype=torch.long)
    u_local = u - u.gather(2, starts[:, None, :, None, None].expand_as(u))
    doc_scale = kernels.fused_causal_prefix_rms_scale(
        u_local, ref_scale=torch.tensor(1.2), ref_weight=1e-3, starts=starts
    )
    seg_ref = pairwise_rms_scale_oracle(
        channel_pairwise_dist_sq(u_local[0:1, :, 4:6]),
        ref_scale=torch.tensor(1.2),
        ref_weight=1e-3,
    )
    torch.testing.assert_close(doc_scale[0:1, :, 4:6], seg_ref, rtol=1e-5, atol=1e-6)


def test_runtime_mode_and_kernel_toggles_restore_previous_state() -> None:
    assert get_aro_runtime_mode() == "reference"
    assert kernels.get_flash_alg_attn() is False
    assert kernels.get_geom_block_fusion() is False
    with (
        aro_runtime_mode("stage2b"),
        kernels.flash_alg_attn_mode(enabled=True),
        kernels.geom_block_fusion_mode(enabled=True),
    ):
        assert get_aro_runtime_mode() == "stage2b"
        assert kernels.get_flash_alg_attn() is True
        assert kernels.get_geom_block_fusion() is True
    assert get_aro_runtime_mode() == "reference"
    assert kernels.get_flash_alg_attn() is False
    assert kernels.get_geom_block_fusion() is False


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


def test_rational_and_segment_scan_fake_ops_follow_op_shapes() -> None:
    # Meta-device (fake) kernels are what torch.compile traces; they must report real output shapes.
    ab = torch.empty((2, 7, 18), device="meta", requires_grad=True)
    y = kernels._OP_RATIONAL_FWD(ab, False)  # noqa: FBT003  # pyright: ignore[reportPrivateUsage]
    assert y.shape == (2, 7, 9)
    assert y.is_contiguous()
    (gab,) = torch.autograd.grad(y.sum(), ab)
    assert gab.shape == ab.shape
    mixed = kernels._OP_RATIONAL_FWD(ab, True)  # noqa: FBT003  # pyright: ignore[reportPrivateUsage]
    assert mixed.shape == y.shape
    assert mixed.dtype == torch.bfloat16

    x_scan = torch.empty((2, 4, 9), device="meta", requires_grad=True)
    starts = torch.empty((2, 9), dtype=torch.long, device="meta")
    scanned = kernels._SCAN(x_scan, starts, False)  # noqa: FBT003  # pyright: ignore[reportPrivateUsage]
    assert scanned.shape == x_scan.shape
    (gx,) = torch.autograd.grad(scanned.sum(), x_scan)
    assert gx.shape == x_scan.shape


def test_stage2b_arm_c_attention_matches_reference() -> None:
    seed_all(145)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        scalar_metric_head_dims=(12,),
    )
    model = AROLanguageModel(cfg)
    attn = model.aro_layers[0].attn
    frame = build_emergent_spatial_frame(
        model.token_emb.detach(), zero_sum_contrast_matrix(8, 32)
    )
    roles = frame_role_axes(frame, 4)
    x, s = torch.randn(2, 9, 4, 8), torch.randn(2, 9, 16)
    params = tuple(attn.parameters())

    ref_y, ref_z = attn.forward(x, s, ref_scale=frame.vocab_scale, frame_axes=roles)
    with aro_runtime_mode("stage2b"):
        y, z = attn.forward(x, s, ref_scale=frame.vocab_scale, frame_axes=roles)
        torch.testing.assert_close(y, ref_y, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(z, ref_z, atol=1e-6, rtol=1e-6)
        actual = torch.autograd.grad(y.sum() + z.sum(), params)
        expected = torch.autograd.grad(ref_y.sum() + ref_z.sum(), params)
        for got, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-6)


def test_fused_cuda_kernels_decline_on_cpu() -> None:
    seed_all(146)
    geom_ffn = AROLanguageModel(_arm_c_config()).aro_layers[0].geom_ffn
    x = torch.randn(2, 9, 8, 8)
    dg = torch.zeros(2, 9, geom_ffn.hid_ch)
    assert (
        kernels.try_fused_geom_equiv_block(
            x,
            x,
            (geom_ffn.w1, geom_ffn.w2, geom_ffn.w3),
            (geom_ffn.g1_w, geom_ffn.g1_b, geom_ffn.g2_w, geom_ffn.res_alpha_vec),
            (dg, dg),
        )
        is None
    )
    hp = torch.ones(2)
    assert (
        kernels.try_fused_flash_alg_attention(
            (torch.randn(2, 1, 9, 16), torch.randn(1, 16), torch.ones(2, 1, 9), torch.randn(2, 2, 9, 16)),
            (torch.randn(2, 2, 9, 12), torch.randn(2, 2, 9, 12), torch.randn(2, 2, 9, 8)),
            (hp, hp, hp, hp),
            log2_power=4,
        )
        is None
    )


def test_build_adamw_defaults_to_strict_unfused() -> None:
    p_a = torch.nn.Parameter(torch.randn(4))
    opt_def = build_adamw([p_a], lr=1e-3, use_fused=True)
    opt_grp = build_adamw_groups([{"params": [p_a], "lr": 1e-3}], use_fused=True)
    assert adamw_is_fused(opt_def) is False
    assert adamw_is_fused(opt_grp) is False


@pytest.mark.parametrize("eod_token_id", [None, 0])
def test_arm_c_model_trains_every_parameter(*, eod_token_id: int | None) -> None:
    seed_all(106)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_ffn_hidden_dims=(24, 32),
        scalar_metric_head_dims=(6, 8),
        eod_token_id=eod_token_id,
    )
    model = AROLanguageModel(cfg)
    xb = torch.randint(0, 32, (2, 8))
    if eod_token_id is not None:
        xb[(0, 3)] = eod_token_id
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
@pytest.mark.parametrize("eod_token_id", [None, 0])
def test_static_session_exact_parity(mode: str, eod_token_id: int | None) -> None:
    seed_all(107)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        eod_token_id=eod_token_id,
    )
    model = AROLanguageModel(cfg).double().eval()
    ids = torch.tensor([[1, 2, 0, 4, 1, 2, 3, 0, 5, 6]], dtype=torch.long)
    rt_mode = "stage2b" if mode == "stage2b" else "reference"
    with aro_runtime_mode(rt_mode):
        session = StaticInferenceSession(model)
        ref_p = model.forward_pure_probs(ids)
        tail_p = session.forward_tail_probs(ids, n_tail=4)
        assert float((tail_p - ref_p[:, -4:]).abs().max().item()) <= 1e-13
        tail_lp = session.forward_tail_log_probs(ids, n_tail=4)
        assert float((tail_lp - model.forward(ids)[:, -4:]).abs().max().item()) <= 1e-13
        pref_p, dec_st = session.prefill(ids[:, :-1], max_capacity=16)
        assert float((pref_p - ref_p[:, -2, :]).abs().max().item()) <= 1e-13
        step_p = session.decode_step_probs(ids[:, -1:], dec_st)
        assert float((step_p - ref_p[:, -1, :]).abs().max().item()) <= 1e-13
        # Also test full-loss path in both runtime modes.
        loss_v = model.forward_loss(ids, ids)
        assert torch.isfinite(loss_v)


def _arm_c_config() -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32,
        num_channels=8,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_metric_head_dims=(5, 5),
        readout_log2_power=7,
    )


def test_packed_qkv_capture_trains_bit_identically() -> None:
    seed_all(42)
    cfg = _arm_c_config()
    ref = AROLanguageModel(cfg)
    model = AROLanguageModel(cfg)
    _ = model.load_state_dict(ref.state_dict())
    opts = [torch.optim.AdamW(m.parameters()) for m in (ref, model)]
    ids = torch.arange(16).view(2, 8)

    with model.packed_qkv_for_capture():
        with pytest.raises(RuntimeError, match="Nested QKV capture"), model.packed_qkv_for_capture():
            pass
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
    grad = torch.randn_like(x, dtype=torch.bfloat16)
    prev_bf16_red = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        with kernels.fast_hopper_mode():
            ab_ref = scalar_projection(x, w12, bf16_output=True)
            ref = scalar_projection(
                rational_swiglu_packed(ab_ref.float()), w3, bf16_output=True
            )
            out = kernels.try_bf16_rational_ffn(x, w12, w3)
        assert out is not None
        assert out.dtype == torch.bfloat16
        expected = torch.autograd.grad(ref, (x, w12, w3), grad)
        actual = torch.autograd.grad(out, (x, w12, w3), grad)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16_red
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    for got, target in zip(actual, expected, strict=True):
        assert got.dtype == torch.float32
        rel_l2 = float(torch.square(got - target).sum().sqrt().item()) / max(
            1.0, float(torch.square(target).sum().sqrt().item())
        )
        assert rel_l2 <= 1.5e-2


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
        points, vocab, norms, den, targets=targets, gamma=gamma, log2_power=4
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
    meta_grad = _panel_loss(
        (
            inputs[0].to("meta").requires_grad_(),
            *(t.to("meta") for t in inputs[1:]),
        )
    )
    assert meta_grad.shape == ()
    assert torch.equal(frozen, train.detach())
    # Per readout panel, training computes the point and vocabulary gradients (two more
    # products) inside the forward; evaluation runs only the distance product.
    with torch.no_grad():
        eval_gemms = _gemm_calls(lambda: _panel_loss(inputs))
    assert eval_gemms > 0
    assert _gemm_calls(lambda: _panel_loss(inputs)) == 3 * eval_gemms


def test_panel_vocab_nll_parity_and_gradcheck() -> None:
    seed_all(103)
    points = torch.randn((2, 3, 8), dtype=torch.float64, requires_grad=True)
    vocab = torch.randn((10, 8), dtype=torch.float64, requires_grad=True)
    norms = (vocab.detach() ** 2).sum(dim=-1).requires_grad_()
    den = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor(6.0, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[0, 3, 7], [2, 5, 9]], dtype=torch.long)

    loss = kernels.panel_vocab_nll(
        points, vocab, norms, den, targets=targets, gamma=gamma, log2_power=5
    )
    p_sq = (points * points).sum(dim=-1, keepdim=True)
    dist_sq = (p_sq + norms.view(1, 1, -1) - 2.0 * (points @ vocab.T)).clamp_min(0.0)
    ref = alg_gap_nll(safe_div(dist_sq, den), targets, gamma, log2_power=5)
    assert abs(float(loss.item()) - float(ref.item())) <= 1e-13

    def _wrap(
        p: torch.Tensor,
        v: torch.Tensor,
        n: torch.Tensor,
        d: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        return kernels.panel_vocab_nll(
            p, v, n, d, targets=targets, gamma=g, log2_power=5
        )

    assert torch.autograd.gradcheck(
        _wrap, (points, vocab, norms, den, gamma), eps=1e-6, atol=1e-4, rtol=1e-3
    )


def test_panel_vocab_nll_validation_and_fast_hopper_cpu() -> None:
    seed_all(104)
    p2 = torch.randn((6, 8), dtype=torch.float64)
    v2 = torch.randn((10, 8), dtype=torch.float64)
    n2 = (v2**2).sum(dim=-1)
    d2 = torch.tensor(2.5, dtype=torch.float64)
    g2 = torch.tensor(6.0, dtype=torch.float64)
    t2 = torch.tensor([0, 3, 7, 2, 5, 9], dtype=torch.long)
    with pytest.raises(ValueError, match="integer target"):
        _ = kernels.panel_vocab_nll(p2, v2, n2, d2, targets=t2.float(), gamma=g2, log2_power=5)
    with pytest.raises(ValueError, match="matching feature widths"):
        _ = kernels.panel_vocab_nll(p2[:, :4], v2, n2, d2, targets=t2, gamma=g2, log2_power=5)
    with pytest.raises(ValueError, match="one norm per vocabulary"):
        _ = kernels.panel_vocab_nll(p2, v2, n2[:4], d2, targets=t2, gamma=g2, log2_power=5)
    with pytest.raises(ValueError, match="scalar scale and sharpness"):
        _ = kernels.panel_vocab_nll(
            p2, v2, n2, torch.ones(2, dtype=torch.float64), targets=t2, gamma=g2, log2_power=5
        )
    with pytest.raises(ValueError, match="share dtype and device"):
        _ = kernels.panel_vocab_nll(p2, v2.float(), n2, d2, targets=t2, gamma=g2, log2_power=5)

    # Native BF16 CPU path triggers when fast_hopper_mode is active and vocab >= 8192 aligned.
    p_big = torch.randn(4, 64, requires_grad=True)
    v_big = torch.randn(8192, 64, requires_grad=True)
    n_big = v_big.detach().square().sum(1)
    with kernels.fast_hopper_mode():
        loss_big = kernels.panel_vocab_nll(
            p_big,
            v_big,
            n_big,
            torch.tensor(128.0),
            targets=torch.tensor([0, 1, 2, 3]),
            gamma=torch.tensor(4.0),
            log2_power=4,
        )
        backward_loss(loss_big)
    assert p_big.grad is not None
    assert v_big.grad is not None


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


def test_document_helpers_isolate_segments_on_cpu() -> None:
    seed_all(34)
    starts = document_starts(torch.tensor([[1, 2, 0, 3, 4, 5], [1, 0, 2, 3, 0, 4]]), 0)
    x = torch.randn(2, 6, 3, 4, dtype=torch.float64)
    centered = kernels.document_center(x, starts)
    # Every document start position has zero mean across channels after centering.
    assert float(centered[(0, 3)].mean(0).abs().max().item()) < 1e-12
    q = torch.randn(2, 2, 6, 1, 4, dtype=torch.float64)
    d2 = kernels.document_distances(q, q, starts)
    assert float(d2.diagonal(dim1=-2, dim2=-1).abs().max().item()) < 1e-12
    # Pure segmented scan isolates documents even under huge earlier-document magnitudes.
    x_iso = torch.randn(2, 6, 3, dtype=torch.float32)
    x_big = x_iso.clone()
    x_big[0, :2] += 1.0e12
    m_base = kernels.document_mean(x_iso, starts)
    m_big = kernels.document_mean(x_big, starts)
    assert torch.equal(m_base[0, 3:], m_big[0, 3:])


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


def test_new_triton_kernel_audits_have_zero_transcendentals() -> None:
    geom_violations = _triton_geom.audit_triton_geom_kernel_sources()
    attn_violations = _triton_attn.audit_tiled_attn_kernel_sources()
    assert geom_violations
    assert attn_violations
    assert all(not v for v in geom_violations.values()), geom_violations
    assert all(not v for v in attn_violations.values()), attn_violations


def test_triton_geom_predicates_and_references_match_autograd() -> None:  # noqa: PLR0914
    seed_all(105)
    b, seq, c_in, dim = 2, 17, 6, 32
    x = torch.randn(b, seq, c_in, dim, requires_grad=True)
    w = torch.randn(8, c_in, requires_grad=True)
    starts = document_starts(torch.randint(0, 5, (b, seq)), 0)

    assert _triton_geom.can_use_channel_proj_triton(w, x)
    assert not _triton_geom.can_use_channel_proj_triton(w.double(), x)
    assert not _triton_geom.can_use_channel_proj_triton(w[0], x)
    assert _triton_geom.can_use_anchor_project_uv_triton(x, w, 2, 2, 4, 1)
    assert not _triton_geom.can_use_anchor_project_uv_triton(x, w[0], 2, 2, 4, 1)
    assert _triton_geom.triton_geom_available() is _triton_ops.triton_available()

    y_ref = _triton_geom.ref_channel_proj_fwd(w, x)
    gy = torch.randn_like(y_ref)
    gw_ref, gx_ref = _triton_geom.ref_channel_proj_bwd(w, x, gy)
    gw_auto, gx_auto = torch.autograd.grad((y_ref * gy).sum(), (w, x))
    torch.testing.assert_close(gw_ref, gw_auto, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx_ref, gx_auto, rtol=1e-5, atol=1e-5)

    u_ref, v_ref = _triton_geom.ref_anchor_project_uv_fwd(x, starts, w, 2, 2, 4, 1)
    gu, gv = torch.randn_like(u_ref), torch.randn_like(v_ref)
    gx_uv, gw_uv = _triton_geom.ref_anchor_project_uv_bwd(x, starts, w, gu, gv)
    gx_uv_a, gw_uv_a = torch.autograd.grad((u_ref * gu).sum() + (v_ref * gv).sum(), (x, w))
    torch.testing.assert_close(gx_uv, gx_uv_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_uv, gw_uv_a, rtol=1e-5, atol=1e-5)

    w_out = torch.randn(c_in, 4, requires_grad=True)
    alpha = torch.tensor(0.75, requires_grad=True)
    v_agg = torch.randn(b, 4, seq, dim, requires_grad=True)
    assert _triton_geom.can_use_combine_spatial_out_triton(x, v_agg, w_out)
    assert not _triton_geom.can_use_combine_spatial_out_triton(x, v_agg[0], w_out)
    assert not _triton_geom.can_use_combine_spatial_out_triton(x, v_agg[..., :-1], w_out)
    xo = _triton_geom.ref_combine_spatial_out_fwd(x, v_agg, w_out, alpha)
    gxo = torch.randn_like(xo)
    gv_o, gw_o, ga_o = _triton_geom.ref_combine_spatial_out_bwd(v_agg, w_out, alpha, gxo)
    gv_a, gw_a, ga_a = torch.autograd.grad((xo * gxo).sum(), (v_agg, w_out, alpha))
    torch.testing.assert_close(gv_o, gv_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_o, gw_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ga_o, ga_a, rtol=1e-5, atol=1e-5)


def test_hopper_fp8_mode_scoping_and_cpu_quantize() -> None:
    assert kernels.get_hopper_fp8_mode() == "off"
    assert not _hopper_fp8.hopper_fp8_safe_enabled()
    with kernels.hopper_fp8_mode("safe"):
        assert kernels.get_hopper_fp8_mode() == "safe"
        assert _hopper_fp8.hopper_fp8_safe_enabled()
    assert kernels.get_hopper_fp8_mode() == "off"
    with pytest.raises(ValueError, match="Unknown hopper_fp8_mode"), kernels.hopper_fp8_mode(
        "invalid"  # pyright: ignore[reportArgumentType]
    ):
        pass
    assert _hopper_fp8.fp8_gemm_shapes_aligned(32, 64, 128)
    assert not _hopper_fp8.fp8_gemm_shapes_aligned(32, 64, 776)
    assert not _hopper_fp8.can_use_fp8_gemm(32, 32, 32, torch.device("cpu"))
    if not torch.cuda.is_available():
        assert not _hopper_fp8.can_use_fp8_gemm(32, 64, 128, torch.device("cuda"))
    assert _triton_attn.tiled_flash_alg_attn_shapes(4, 512, d_u=256, d_v=128, d_s=96, d_sv=192)
    assert _triton_attn.tiled_flash_alg_attn_shapes(4, 4096, d_u=256, d_v=128, d_s=128, d_sv=256)
    assert not _triton_attn.tiled_flash_alg_attn_shapes(4, 33, d_u=256, d_v=128, d_s=96, d_sv=192)
    x = torch.randn(4, 32)
    q, s = _hopper_fp8._fp8_rowwise_quantize(x)  # pyright: ignore[reportPrivateUsage]
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (4, 1)
    # Rowwise quantization isolates rows completely.
    x2 = x.clone()
    x2[0] *= 1e6
    q2, s2 = _hopper_fp8._fp8_rowwise_quantize(x2)  # pyright: ignore[reportPrivateUsage]
    assert torch.equal(q[1:], q2[1:])
    assert torch.equal(s[1:], s2[1:])
    # Non-finite rows propagate NaN scales instead of saturating to finite values.
    x_nf = x.clone()
    x_nf[(0, 1)] = float("nan")
    x_nf[(1, 2)] = float("inf")
    _, s_nf = _hopper_fp8._fp8_rowwise_quantize(x_nf)  # pyright: ignore[reportPrivateUsage]
    assert torch.isnan(s_nf[0]).all()
    assert torch.isnan(s_nf[1]).all()
    assert torch.isfinite(s_nf[2:]).all()


def test_normalize_attention_starts_and_precision_split_k_preservation() -> None:
    st = torch.arange(16, dtype=torch.int64).view(2, 8)[:, ::2]
    assert not st.is_contiguous()
    normed = _triton_ops.normalize_attention_starts(st, 2, 4, torch.device("cpu"))
    assert normed is not None
    assert normed.is_contiguous()
    assert torch.equal(normed, st)
    assert _triton_ops.normalize_attention_starts(None, 2, 4, torch.device("cpu")) is None
    with pytest.raises(ValueError, match="starts shape"):
        _ = _triton_ops.normalize_attention_starts(st, 2, 8, torch.device("cpu"))
    with pytest.raises(ValueError, match="int32 or int64"):
        _ = _triton_ops.normalize_attention_starts(st.float(), 2, 4, torch.device("cpu"))
    with pytest.raises(ValueError, match="starts on"):
        _ = _triton_ops.normalize_attention_starts(st, 2, 4, torch.device("meta"))

    matmul = torch.backends.cuda.matmul
    orig = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    try:
        matmul.allow_bf16_reduced_precision_reduction = (False, False)
        with highest_precision_scope():
            pass
        assert matmul.allow_bf16_reduced_precision_reduction is False
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
        with kernels.fast_hopper_mode():
            assert matmul.allow_bf16_reduced_precision_reduction is False
            assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
        assert matmul.allow_bf16_reduced_precision_reduction is False
        assert matmul.allow_bf16_reduced_precision_reduction_split_k is False
    finally:
        matmul.allow_bf16_reduced_precision_reduction = orig
