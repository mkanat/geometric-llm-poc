"""CPU-runnable tests for packed EOD document isolation and panel large-vocab readout."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro import kernels
from aro.geometry import alg_gap_nll, random_orthogonal
from aro.kernels import aro_runtime_mode, triton_kernels_available
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

_CUDA_TRITON = torch.cuda.is_available() and triton_kernels_available()


def _device() -> torch.device:
    return torch.device("cuda" if _CUDA_TRITON else "cpu")


@pytest.mark.parametrize("size", [32768, 49152, 65537])
def test_panel_readout_all_gradients(size: int) -> None:
    """Include a non-divisible final panel, noncontiguous labels and cross-tile minimum ties."""
    seed_all(399)
    dev = _device()
    x = torch.randn(2, 11, 8, device=dev, requires_grad=True)
    e = torch.randn(size, 8, device=dev, requires_grad=True)
    with torch.no_grad():
        e[0] = e[-1] = x[(0, 0)]
    norm = e.detach().square().sum(1).requires_grad_()
    scale = torch.tensor(12.0, device=dev, requires_grad=True)
    gamma = torch.tensor(7.25, device=dev, requires_grad=True)
    labels = torch.randint(size, (2, 12), device=dev)[:, 1:]
    labels[(0, 0)] = size - 1
    inputs = x, e, norm, scale, gamma
    dist = (x.square().sum(-1, keepdim=True) + norm - 2 * (x @ e.t())).clamp_min(0)
    expected = alg_gap_nll(dist / scale, labels, gamma, log2_power=7)
    with aro_runtime_mode("stage2b"):
        loss = kernels.panel_vocab_nll(
            x,
            e,
            norm,
            scale,
            targets=labels,
            gamma=gamma,
            log2_power=7,
        )
        actual = torch.autograd.grad(3.5 * loss, inputs)
    torch.testing.assert_close(loss, expected, atol=2e-5, rtol=2e-6)
    for g, ref in zip(actual, torch.autograd.grad(3.5 * expected, inputs), strict=True):
        torch.testing.assert_close(g, ref, atol=2e-5, rtol=3e-5)


def test_packed_eod_isolation() -> None:
    """Different boundaries per row, adjacent EOD, strict suffix and gradient independence."""
    seed_all(313)
    cfg = AROLMConfig(
        vocab_size=32,
        spatial_dim=4,
        emergent_frame_dim=4,
        num_channels=4,
        scalar_dim=16,
        n_heads=2,
        n_layers=2,
        eod_token_id=31,
    )
    m = AROLanguageModel(cfg).double()
    x = torch.tensor([[3, 2, 1, 31, 8, 7, 6, 5], [31, 2, 31, 31, 5, 6, 7, 8]])
    other = x.clone()
    other[:, :3] = torch.tensor([[4, 9, 11], [4, 4, 4]])
    a = m.forward_pure_probs(x)[:, 3:]
    b = m.forward_pure_probs(other)[:, 3:]
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(
        a[:, 1:], m.forward_pure_probs(x[:, 4:]), rtol=1e-10, atol=1e-12
    )
    params = tuple(m.parameters())
    grad_a = torch.autograd.grad(a[(..., 0)].sum(), params, allow_unused=True)
    grad_b = torch.autograd.grad(b[(..., 0)].sum(), params, allow_unused=True)
    for ga, gb in zip(grad_a, grad_b, strict=True):
        torch.testing.assert_close(ga, gb, atol=0, rtol=0)
    rot = random_orthogonal(4, dtype=torch.float64)
    moved = m.token_emb @ rot * 3 + 13
    torch.testing.assert_close(
        a, m.forward_pure_probs(x, emb_override=moved)[:, 3:], atol=1e-11, rtol=1e-10
    )


def test_document_scan_and_eod_validation() -> None:
    cfg = AROLMConfig.from_dict(
        {"vocab_size": 24, "spatial_dim": 4, "emergent_frame_dim": 4, "eod_token_id": 7}
    )
    assert cfg.eod_token_id == 7
    with pytest.raises(ValueError, match="eod_token_id"):
        _ = AROLMConfig(vocab_size=24, spatial_dim=4, emergent_frame_dim=4, eod_token_id=24)
    starts = torch.tensor([[0, 0, 2, 3, 3, 3]])
    x = torch.randn(1, 2, 6, 2, requires_grad=True)
    x.detach()[:, :, :2] = 1e10
    mean = kernels.document_mean(x, starts)
    torch.testing.assert_close(mean[:, :, -1], x[:, :, 3:].mean(2))
    (grad,) = torch.autograd.grad(mean[:, :, 3:].sum(), x)
    assert torch.count_nonzero(grad[:, :, :3]) == 0


@pytest.mark.parametrize("length", [1024, 2048])
@torch.no_grad()
def test_long_packed_fast_isolation(length: int) -> None:
    seed_all(111)
    cfg = AROLMConfig(
        vocab_size=32,
        spatial_dim=4,
        emergent_frame_dim=4,
        num_channels=2,
        scalar_dim=8,
        n_heads=2,
        n_layers=1,
        eod_token_id=0,
        max_seq_len=length,
    )
    model = AROLanguageModel(cfg)
    x = torch.randint(1, cfg.vocab_size, (1, length))
    x[:, -17] = 0
    y = x.clone()
    y[:, :-17] = 1
    with kernels.fast_hopper_mode():
        a = model.forward_pure_probs(x)[:, -17:]
        b = model.forward_pure_probs(y)[:, -17:]
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("float_targets", "one integer target"),
        ("short_targets", "one integer target"),
        ("narrow_vocab", "matching feature widths"),
        ("missing_norm", "one norm per vocabulary entry"),
        ("empty_points", "nonempty points"),
        ("vector_gamma", "scalar scale and sharpness"),
        ("fp64_vocab", "share dtype and device"),
    ],
)
def test_panel_vocab_nll_rejects_malformed_inputs(change: str, message: str) -> None:
    points = torch.randn(3, 4)
    vocab = torch.randn(10, 4)
    args: dict[str, Tensor] = {
        "points": points,
        "vocab": vocab,
        "norms": vocab.square().sum(1),
        "den": torch.tensor(2.0),
        "targets": torch.tensor([0, 9, 4]),
        "gamma": torch.tensor(4.0),
    }
    bad: dict[str, dict[str, Tensor]] = {
        "float_targets": {"targets": torch.tensor([0.0, 9.0, 4.0])},
        "short_targets": {"targets": torch.tensor([0, 9])},
        "narrow_vocab": {"vocab": vocab[:, :3], "norms": vocab[:, :3].square().sum(1)},
        "missing_norm": {"norms": vocab.square().sum(1)[:-1]},
        "empty_points": {
            "points": points[:0],
            "targets": torch.zeros(0, dtype=torch.long),
        },
        "vector_gamma": {"gamma": torch.tensor([4.0, 4.0])},
        "fp64_vocab": {"vocab": vocab.double()},
    }
    args |= bad[change]
    with pytest.raises(ValueError, match=message):
        _ = kernels.panel_vocab_nll(
            args["points"],
            args["vocab"],
            args["norms"],
            args["den"],
            targets=args["targets"],
            gamma=args["gamma"],
            log2_power=7,
        )


def test_compiled_panel_readout_gradients() -> None:
    seed_all(997)
    x = torch.randn(23, 8, requires_grad=True)
    e = torch.randn(49152, 8, requires_grad=True)
    gamma = torch.tensor(4.0, requires_grad=True)
    y = torch.randint(49152, (23,))

    def nll(points: Tensor, vocab: Tensor, sharpness: Tensor) -> Tensor:
        norms = vocab.square().sum(1)
        return kernels.panel_vocab_nll(
            points,
            vocab,
            norms,
            2 * norms.mean(),
            targets=y,
            gamma=sharpness,
            log2_power=7,
        )

    inputs = (x, e, gamma)
    expected = nll(*inputs)
    with kernels.fast_hopper_mode():
        compiled = cast(
            "Callable[..., Tensor]",
            torch.compile(nll, backend="aot_eager", fullgraph=True),
        )
        loss = compiled(*inputs)
        actual = torch.autograd.grad(loss, inputs)
    torch.testing.assert_close(loss, expected)
    for g, ref in zip(actual, torch.autograd.grad(expected, inputs), strict=True):
        torch.testing.assert_close(g, ref, rtol=1e-5, atol=1e-6)


def test_large_packed_lm_loss_and_master_grads() -> None:
    seed_all(701)
    m = AROLanguageModel(
        AROLMConfig(
            vocab_size=49152,
            num_channels=4,
            spatial_dim=4,
            emergent_frame_dim=4,
            n_heads=2,
            scalar_dim=16,
            n_layers=1,
            readout_log2_power=7,
            eod_token_id=5,
        )
    )
    x = torch.randint(49152, (2, 13))
    x[:, 5] = 5
    y = torch.randint_like(x, 49152)
    ref = m.forward_loss(x, y)
    params = tuple(m.parameters())
    expected = torch.autograd.grad(ref, params)
    with aro_runtime_mode("stage2b"):
        loss = m.forward_loss(x, y)
        actual = torch.autograd.grad(loss, params)
    torch.testing.assert_close(loss, ref, rtol=2e-6, atol=1e-5)
    for g, oracle in zip(actual, expected, strict=True):
        torch.testing.assert_close(g, oracle, atol=2e-5, rtol=5e-5)


def test_fast_panel_matches_dense_bf16_operands() -> None:
    """Check FP32 master gradients across the V49k panel tail and strict reload."""
    seed_all(713)
    x = torch.randn(23, 64, requires_grad=True)
    e = torch.randn(49152, 64, requires_grad=True)
    norms = e.detach().square().sum(1).requires_grad_()
    den = x.new_tensor(128.0, requires_grad=True)
    gamma = x.new_tensor(16.0, requires_grad=True)
    y = torch.randint(49152, (23,))
    inputs = x, e, norms, den, gamma

    def panel() -> Tensor:
        return kernels.panel_vocab_nll(
            x, e, norms, den, targets=y, gamma=gamma, log2_power=7
        )

    strict = panel()
    with kernels.fast_hopper_mode():
        loss = panel()
        dot = kernels.scalar_projection(x, e)
        raw = x.square().sum(1, keepdim=True) + norms - 2 * dot
        reference = alg_gap_nll(raw.clamp_min(0) / den, y, gamma, log2_power=7)
        actual = torch.autograd.grad(loss, inputs)
        expected = torch.autograd.grad(reference, inputs)
    torch.testing.assert_close(loss, reference, atol=2e-5, rtol=2e-6)
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == torch.float32
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-6, rtol=0.009)
    torch.testing.assert_close(strict, panel(), atol=0, rtol=0)


def test_packed_eod_suffix_action_loss_and_gradient_parity() -> None:
    """Perturbing a packed prefix before EOD leaves suffix `forward_action_log_probs` & grads invariant."""
    seed_all(521)
    cfg = AROLMConfig(
        vocab_size=32,
        spatial_dim=4,
        emergent_frame_dim=4,
        num_channels=4,
        scalar_dim=16,
        n_heads=2,
        n_layers=2,
        eod_token_id=0,
    )
    m = AROLanguageModel(cfg).double()
    ids_a = torch.tensor([[0, 5, 6, 7, 0, 12, 13, 14, 15], [0, 8, 9, 0, 0, 20, 21, 22, 23]])
    ids_b = ids_a.clone()
    ids_b[:, 1:4] = torch.tensor([[19, 18, 17], [11, 10, 0]])
    x_a, y = ids_a[:, :-1], ids_a[:, 1:]
    x_b = ids_b[:, :-1]
    suffix_mask = torch.zeros_like(y, dtype=torch.bool)
    suffix_mask[:, 4:] = True

    lp_a = m.forward_action_log_probs(x_a, y, suffix_mask, chunk_size=3)
    lp_b = m.forward_action_log_probs(x_b, y, suffix_mask, chunk_size=3)
    torch.testing.assert_close(lp_a, lp_b, rtol=0.0, atol=1e-13)

    params = tuple(m.parameters())
    grad_a = torch.autograd.grad(-lp_a.sum(), params)
    grad_b = torch.autograd.grad(-lp_b.sum(), params)
    for ga, gb in zip(grad_a, grad_b, strict=True):
        torch.testing.assert_close(ga, gb, rtol=1e-12, atol=1e-12)
