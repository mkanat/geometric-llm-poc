"""Unit tests for `aro.kernels`, strict-FP32 parity, and Arm C inference/capture paths."""

from __future__ import annotations

import ast
import os
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode  # noqa: PLC2701

from aro import _hopper_fp8, _triton_attn, _triton_geom, _triton_ops, kernels  # noqa: PLC2701
from aro.geometry import (
    alg_gap_nll,
    build_emergent_spatial_frame,
    document_starts,
    frame_role_axes,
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
from tests.invariant_checks import (
    anchored_prefix_rms_scale,
    audit_pure_forward_ops,
    audit_triton_ast_for_transcendentals,
    audit_triton_kernel_sources,
    channel_pairwise_dist_sq,
    pairwise_rms_scale_oracle,
    ref_anchor_project_uv_bwd,
    ref_anchor_project_uv_fwd,
    ref_channel_proj_bwd,
    ref_channel_proj_fwd,
    ref_combine_spatial_out_bwd,
    ref_combine_spatial_out_fwd,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType


def _fake_cuda(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Build a data-free CUDA tensor, so eligibility checks run on machines without CUDA."""
    with FakeTensorMode():  # pyright: ignore[reportCallIssue]
        return torch.empty(shape, device="cuda", dtype=dtype)


def test_fused_causal_prefix_rms_scale_matches_reference_and_document_starts() -> None:
    seed_all(51)
    u = torch.randn(2, 2, 6, 2, 4, dtype=torch.float32)
    ref = pairwise_rms_scale_oracle(
        channel_pairwise_dist_sq(u), ref_scale=torch.tensor(1.2), ref_weight=1e-3
    )
    got = anchored_prefix_rms_scale(u, ref_scale=torch.tensor(1.2))
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    with kernels.fast_hopper_mode():
        got_hopper = anchored_prefix_rms_scale(u, ref_scale=torch.tensor(1.2))
    torch.testing.assert_close(got_hopper, ref, rtol=1e-5, atol=1e-6)

    # Document-isolated prefix scale matches single-document scale on each segment.
    starts = torch.tensor([[0, 0, 0, 3, 4, 4], [0, 1, 1, 1, 4, 4]], dtype=torch.long)
    u_local = u - u.gather(2, starts[:, None, :, None, None].expand_as(u))
    doc_scale = anchored_prefix_rms_scale(u_local, ref_scale=torch.tensor(1.2), starts=starts)
    for row, lo, hi in ((0, 0, 3), (0, 3, 4), (0, 4, 6), (1, 0, 1), (1, 1, 4), (1, 4, 6)):
        seg_ref = pairwise_rms_scale_oracle(
            channel_pairwise_dist_sq(u[row : row + 1, :, lo:hi]),
            ref_scale=torch.tensor(1.2),
            ref_weight=1e-3,
        )
        torch.testing.assert_close(
            doc_scale[row : row + 1, :, lo:hi], seg_ref, rtol=1e-5, atol=1e-6
        )


def test_runtime_mode_and_kernel_toggles_restore_previous_state() -> None:
    def state() -> tuple[str, bool, bool]:
        return (
            get_aro_runtime_mode(),
            kernels.get_flash_alg_attn(),
            kernels.get_geom_block_fusion(),
        )

    def fail_inside() -> None:
        with (
            aro_runtime_mode("reference"),
            kernels.flash_alg_attn_mode(enabled=False),
            kernels.geom_block_fusion_mode(enabled=False),
        ):
            assert state() == ("reference", False, False)
            raise RuntimeError("boom")

    assert state() == ("reference", False, False)
    with (
        aro_runtime_mode("stage2b"),
        kernels.flash_alg_attn_mode(enabled=True),
        kernels.geom_block_fusion_mode(enabled=True),
    ):
        assert state() == ("stage2b", True, True)
        # A nested, failing scope restores the enclosing state rather than the defaults.
        with pytest.raises(RuntimeError, match="boom"):
            fail_inside()
        assert state() == ("stage2b", True, True)
    assert state() == ("reference", False, False)


@pytest.mark.parametrize(
    ("module", "allowed"),
    [
        # The NLL is a training loss, so its log never reaches a probability.
        (_triton_ops, {"_vocab_alg_gap_nll_fwd_kernel": ("tl.log",)}),
        (_triton_geom, {}),
        (_triton_attn, {}),
        (_hopper_fp8, {}),
    ],
)
def test_only_the_loss_kernel_uses_transcendentals(
    module: ModuleType, allowed: dict[str, tuple[str, ...]]
) -> None:
    used = audit_triton_kernel_sources(module)
    assert any(name.endswith("_kernel") for name in used)
    assert {name: ops for name, ops in used.items() if ops} == allowed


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
    assert audit_triton_ast_for_transcendentals(ast.parse(source)) == expected


def test_runtime_audit_reports_prohibited_ops_and_dtypes() -> None:
    x = torch.randn(3, 4)

    def audit(
        fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        _, result = audit_pure_forward_ops(lambda: fn(x), expected_dtype=torch.float32)
        return result.transcendental_ops, result.unexpected_dtypes

    assert audit(lambda t: t.square().sum().sqrt() + t**2) == ((), ())
    assert audit(lambda t: t.exp()) == (("aten.exp.default",), ())
    assert audit(lambda t: t.softmax(-1)) == (("aten._softmax.default",), ())
    assert audit(lambda t: t.abs() ** 1.5) == (("aten.pow.Tensor_Scalar",), ())
    assert audit(lambda t: t.double()) == ((), ("aten._to_copy.default:torch.float64",))


def test_rational_swiglu_packed_matches_fp64_oracle() -> None:  # noqa: PLR0914
    seed_all(129)
    ab = torch.randn(2, 3, 5888, dtype=torch.float32)
    a, b = ab.chunk(2, dim=-1)
    extremes = torch.tensor(
        [0.0, -0.0, 1e-32, -1e-32, 1e-6, -1e-6, 1e4, -1e4, 1e12, -1e12]
    )
    a[..., : extremes.numel()] = extremes
    dy = torch.randn(3, 2, 2944).transpose(0, 1)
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
        assert torch.equal(grad[..., :2], zero_grad)
        torch.testing.assert_close(y.double(), y64, rtol=2e-6, atol=1e-23)
        torch.testing.assert_close(grad.double(), grad64, rtol=4e-5, atol=5e-7)
        # Empty, noncontiguous and FP64 inputs are all supported.
        assert rational_swiglu_packed(ab[:0]).shape == y[:0].shape
        assert torch.equal(
            rational_swiglu_packed(ab.transpose(0, 1)), y.transpose(0, 1)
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


def test_stage2b_attention_on_cpu_falls_back_to_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kernels, "triton_available", lambda: True)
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
        assert torch.equal(y, ref_y)
        assert torch.equal(z, ref_z)
        actual = torch.autograd.grad(y.sum() + z.sum(), params)
        expected = torch.autograd.grad(ref_y.sum() + ref_z.sum(), params)
        for got, ref in zip(actual, expected, strict=True):
            assert torch.equal(got, ref)


def test_fused_geom_block_runs_only_for_fp32_cuda_in_stage2b(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kernels, "triton_available", lambda: True)
    gpu = _fake_cuda(2, 9, 8, 64)

    def eligible(x: torch.Tensor, *, dim_n: int = 64) -> bool:
        return kernels.can_use_geom_block_fusion(x, num_ch=8, hid_ch=16, dim_n=dim_n)

    with kernels.geom_block_fusion_mode(enabled=True):
        assert not eligible(gpu)
        with aro_runtime_mode("stage2b"):
            assert eligible(gpu)
            assert eligible(gpu, dim_n=8)
            assert not eligible(torch.empty(2, 9, 8, 64))
            assert not eligible(_fake_cuda(2, 9, 8, 64, dtype=torch.float64))
            assert not eligible(_fake_cuda(0, 9, 8, 64))
            assert not eligible(gpu, dim_n=129)
            with kernels.geom_block_fusion_mode(enabled=False):
                assert not eligible(gpu)
    # Mixed precision is qualified only for a fixed set of block shapes.
    with kernels.fast_hopper_mode():
        assert eligible(gpu)
        assert not eligible(gpu, dim_n=8)


def test_fused_geom_block_declines_cpu_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "triton_available", lambda: True)
    geom_ffn = AROLanguageModel(_arm_c_config()).aro_layers[0].geom_ffn
    x = torch.randn(2, 9, 8, 8)
    dg = torch.zeros(2, 9, geom_ffn.hid_ch)
    with aro_runtime_mode("stage2b"), kernels.geom_block_fusion_mode(enabled=True):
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


def test_flash_attention_runs_only_for_supported_cuda_shapes_in_fast_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kernels, "triton_available", lambda: True)
    gpu = _fake_cuda(2, 64, 4, 64)

    def eligible(x: torch.Tensor, *, n_heads: int = 2) -> bool:
        return kernels.can_use_flash_alg_attn_shapes(
            x, n_heads=n_heads, d_u=256, d_v=128, d_s=96, d_sv=192
        )

    with aro_runtime_mode("stage2b"), kernels.flash_alg_attn_mode(enabled=True):
        assert not eligible(gpu)
    with kernels.fast_hopper_mode():
        assert eligible(gpu)
        assert not eligible(torch.empty(2, 64, 4, 64))
        assert not eligible(gpu, n_heads=3)
        assert not eligible(_fake_cuda(2, 33, 4, 64))
        with kernels.flash_alg_attn_mode(enabled=False):
            assert not eligible(gpu)


def test_adamw_is_fused_only_for_cuda_parameters_in_fast_mode() -> None:
    has_cuda = torch.cuda.is_available()
    p_a = torch.nn.Parameter(torch.randn(4, device="cuda" if has_cuda else "cpu"))

    def fused(*, use_fused: bool) -> tuple[bool, bool]:
        return (
            adamw_is_fused(build_adamw([p_a], lr=1e-3, use_fused=use_fused)),
            adamw_is_fused(
                build_adamw_groups([{"params": [p_a], "lr": 1e-3}], use_fused=use_fused)
            ),
        )

    assert adamw_is_fused(torch.optim.AdamW([p_a], fused=True))
    assert fused(use_fused=True) == (False, False)
    with kernels.fast_hopper_mode():
        assert fused(use_fused=True) == (has_cuda, has_cuda)
        assert fused(use_fused=False) == (False, False)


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
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert bool(torch.isfinite(p.grad).all()), name
        assert bool(p.grad.any()), name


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
        nll = -model.forward(ids).gather(-1, ids.unsqueeze(-1)).mean()
        torch.testing.assert_close(model.forward_loss(ids, ids), nll, rtol=1e-13, atol=0)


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


def test_bf16_rational_ffn_declines_outside_stage2b_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "triton_available", lambda: True)
    w12 = torch.randn(34, 13)
    w3 = torch.randn(13, 17)
    assert kernels.try_bf16_rational_ffn(_fake_cuda(2, 7, 13), w12, w3) is None
    with aro_runtime_mode("stage2b"):
        assert kernels.try_bf16_rational_ffn(torch.randn(2, 7, 13), w12, w3) is None
        # An odd packed gate/value width cannot be split in half.
        assert kernels.try_bf16_rational_ffn(_fake_cuda(2, 7, 13), w12[:33], w3) is None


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


def test_panel_vocab_nll_fast_hopper_rounds_only_the_products_to_bf16(  # noqa: PLR0914
) -> None:
    seed_all(104)
    # Fast mode uses BF16 products for aligned vocabularies of at least 8192 rows.
    points = torch.randn(4, 64, requires_grad=True)
    vocab = torch.randn(8192, 64, requires_grad=True)
    norms = vocab.detach().square().sum(1).requires_grad_()
    den = torch.tensor(128.0, requires_grad=True)
    gamma = torch.tensor(4.0, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3])

    p16, v16 = (t.detach().bfloat16().float().requires_grad_() for t in (points, vocab))
    raw = points.square().sum(1, keepdim=True) + norms - 2.0 * (p16 @ v16.T)
    ref = alg_gap_nll(raw.clamp_min(0.0) / den, targets, gamma, log2_power=4)
    gp, gp16, gv, gn, gd, gg = torch.autograd.grad(ref, (points, p16, v16, norms, den, gamma))

    def loss() -> torch.Tensor:
        return kernels.panel_vocab_nll(
            points, vocab, norms, den, targets=targets, gamma=gamma, log2_power=4
        )

    with kernels.fast_hopper_mode():
        fast = loss()
        actual = torch.autograd.grad(fast, (points, vocab, norms, den, gamma))
    torch.testing.assert_close(fast, ref, rtol=1e-6, atol=0)
    assert not torch.equal(fast, loss())
    for got, want in zip(actual, (gp + gp16, gv, gn, gd, gg), strict=True):
        assert got.dtype == torch.float32
        assert (got - want).square().sum() <= (5e-3) ** 2 * want.square().sum()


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
    assert torch.equal(starts, torch.tensor([[0, 0, 2, 3, 3, 3], [0, 1, 2, 2, 4, 5]]))
    x = torch.randn(2, 6, 3, 4, dtype=torch.float64)
    q, k = torch.randn(2, 2, 2, 6, 1, 4, dtype=torch.float64)
    centered = kernels.document_center(x, starts)
    mean = kernels.document_mean(x.flatten(-2), starts)
    d2 = kernels.document_distances(q, k, starts)
    for row in range(2):
        for t in range(6):
            lo = int(starts[(row, t)])
            document = x[row, lo : t + 1]
            torch.testing.assert_close(mean[(row, t)], document.flatten(-2).mean(0))
            torch.testing.assert_close(centered[(row, t)], x[(row, t)] - document.mean((0, 1)))
            pair = (q[row, :, t : t + 1] - k[row, :, lo : t + 1]).square().sum((-2, -1))
            torch.testing.assert_close(d2[row, :, t, lo : t + 1], pair)
    # Pure segmented scan isolates documents even under huge earlier-document magnitudes.
    x_iso = torch.randn(2, 6, 3, dtype=torch.float32)
    x_big = x_iso.clone()
    x_big[0, :2] += 1.0e12
    m_base = kernels.document_mean(x_iso, starts)
    m_big = kernels.document_mean(x_big, starts)
    assert torch.equal(m_base[0, 2:], m_big[0, 2:])
    assert torch.equal(m_base[1], m_big[1])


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


def test_triton_launch_counts_accumulate_until_reset() -> None:
    kernels.reset_triton_launch_counts()
    for _ in range(2):
        kernels._record_triton_launch("geom_block_fwd")  # pyright: ignore[reportPrivateUsage]
    counts = kernels.get_triton_launch_counts()
    assert {name: n for name, n in counts.items() if n} == {"geom_block_fwd": 2}
    kernels.reset_triton_launch_counts()
    assert not any(kernels.get_triton_launch_counts().values())
    assert counts["geom_block_fwd"] == 2


def test_triton_geom_predicates_accept_only_supported_shapes_and_dtypes() -> None:
    x = torch.empty(2, 17, 6, 32)
    w = torch.empty(8, 6)
    assert _triton_geom.can_use_channel_proj_triton(w, x)
    assert not _triton_geom.can_use_channel_proj_triton(w.double(), x)
    assert not _triton_geom.can_use_channel_proj_triton(w, x.double())
    assert not _triton_geom.can_use_channel_proj_triton(w[0], x)
    assert not _triton_geom.can_use_channel_proj_triton(w[:, :-1], x)

    assert _triton_geom.can_use_anchor_project_uv_triton(x, w, 2, 2, 4, 1)
    assert not _triton_geom.can_use_anchor_project_uv_triton(x, w[0], 2, 2, 4, 1)
    assert not _triton_geom.can_use_anchor_project_uv_triton(x, w, 2, 2, 3, 1)

    v_agg = torch.empty(2, 4, 17, 32)
    w_out = torch.empty(6, 4)
    assert _triton_geom.can_use_combine_spatial_out_triton(x, v_agg, w_out)
    assert not _triton_geom.can_use_combine_spatial_out_triton(x, v_agg[0], w_out)
    assert not _triton_geom.can_use_combine_spatial_out_triton(x, v_agg[..., :-1], w_out)
    assert not _triton_geom.can_use_combine_spatial_out_triton(x, v_agg, w_out[:, :-1])


def test_triton_geom_references_match_autograd() -> None:  # noqa: PLR0914
    seed_all(105)
    b, seq, c_in, dim = 2, 17, 6, 32
    x = torch.randn(b, seq, c_in, dim, requires_grad=True)
    w = torch.randn(8, c_in, requires_grad=True)
    starts = document_starts(torch.randint(0, 5, (b, seq)), 0)

    y_ref = ref_channel_proj_fwd(w, x)
    gy = torch.randn_like(y_ref)
    gw_ref, gx_ref = ref_channel_proj_bwd(w, x, gy)
    gw_auto, gx_auto = torch.autograd.grad((y_ref * gy).sum(), (w, x))
    torch.testing.assert_close(gw_ref, gw_auto, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx_ref, gx_auto, rtol=1e-5, atol=1e-5)

    u_ref, v_ref = ref_anchor_project_uv_fwd(x, starts, w, 2, 2, 4, 1)
    gu, gv = torch.randn_like(u_ref), torch.randn_like(v_ref)
    gx_uv, gw_uv = ref_anchor_project_uv_bwd(x, starts, w, gu, gv)
    gx_uv_a, gw_uv_a = torch.autograd.grad((u_ref * gu).sum() + (v_ref * gv).sum(), (x, w))
    torch.testing.assert_close(gx_uv, gx_uv_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_uv, gw_uv_a, rtol=1e-5, atol=1e-5)

    w_out = torch.randn(c_in, 4, requires_grad=True)
    alpha = torch.tensor(0.75, requires_grad=True)
    v_agg = torch.randn(b, 4, seq, dim, requires_grad=True)
    xo = ref_combine_spatial_out_fwd(x, v_agg, w_out, alpha)
    gxo = torch.randn_like(xo)
    gv_o, gw_o, ga_o = ref_combine_spatial_out_bwd(v_agg, w_out, alpha, gxo)
    gv_a, gw_a, ga_a = torch.autograd.grad((xo * gxo).sum(), (v_agg, w_out, alpha))
    torch.testing.assert_close(gv_o, gv_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw_o, gw_a, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ga_o, ga_a, rtol=1e-5, atol=1e-5)


def test_hopper_fp8_mode_is_scoped() -> None:
    assert not _hopper_fp8.hopper_fp8_safe_enabled()
    with kernels.hopper_fp8_mode("safe"):
        assert _hopper_fp8.hopper_fp8_safe_enabled()
        with kernels.hopper_fp8_mode("off"):
            assert not _hopper_fp8.hopper_fp8_safe_enabled()
        assert _hopper_fp8.hopper_fp8_safe_enabled()
    assert not _hopper_fp8.hopper_fp8_safe_enabled()


def test_fp8_gemm_requires_aligned_shapes_on_cuda() -> None:
    assert _hopper_fp8.fp8_gemm_shapes_aligned(32, 64, 128)
    assert not _hopper_fp8.fp8_gemm_shapes_aligned(32, 64, 776)
    assert not _hopper_fp8.can_use_fp8_gemm(32, 32, 32, torch.device("cpu"))
    if not torch.cuda.is_available():
        assert not _hopper_fp8.can_use_fp8_gemm(32, 64, 128, torch.device("cuda"))


@pytest.mark.parametrize(
    ("heads", "length", "d_s", "d_sv", "supported"),
    [
        (4, 512, 96, 192, True),
        (4, 4096, 128, 256, True),
        (3, 512, 96, 192, False),
        (4, 33, 96, 192, False),
        (4, 512, 96, 256, False),
    ],
)
def test_tiled_flash_attention_shape_support(
    *, heads: int, length: int, d_s: int, d_sv: int, supported: bool
) -> None:
    assert (
        _triton_attn.tiled_flash_alg_attn_shapes(
            heads, length, d_u=256, d_v=128, d_s=d_s, d_sv=d_sv
        )
        is supported
    )


def test_fp8_rowwise_quantization_isolates_rows() -> None:
    seed_all(147)
    x = torch.randn(4, 32)
    q, s = _hopper_fp8._fp8_rowwise_quantize(x)  # pyright: ignore[reportPrivateUsage]
    assert q.dtype == torch.float8_e4m3fn
    assert s.shape == (4, 1)
    # E4M3 keeps four significant bits, so normal values round by at most 1/16 of themselves.
    torch.testing.assert_close(q.float() * s, x, rtol=1 / 16, atol=1e-4)
    assert torch.equal(q.float().abs().amax(1), torch.full((4,), 448.0))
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
    assert torch.isnan(s_nf[:2]).all()
    assert torch.equal(s_nf[2:], s[2:])


def test_normalize_attention_starts_validates_and_makes_contiguous() -> None:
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


@pytest.mark.parametrize("flags", [(False, False), (True, True)])
def test_precision_scopes_restore_both_bf16_reduction_flags(flags: tuple[bool, bool]) -> None:
    matmul = torch.backends.cuda.matmul

    def current() -> tuple[bool, bool]:
        return (
            bool(matmul.allow_bf16_reduced_precision_reduction),
            bool(matmul.allow_bf16_reduced_precision_reduction_split_k),
        )

    orig = current()
    try:
        matmul.allow_bf16_reduced_precision_reduction = flags
        with highest_precision_scope():
            matmul.allow_bf16_reduced_precision_reduction = (not flags[0], not flags[1])
        assert current() == flags
        with kernels.fast_hopper_mode():
            assert current() == (False, flags[1])
        assert current() == flags
    finally:
        matmul.allow_bf16_reduced_precision_reduction = orig
