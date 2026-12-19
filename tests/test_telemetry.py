"""Tests for `aro.telemetry` BPB accounting and the eval/geometry diagnostics that use it."""

from __future__ import annotations

import math

import pytest
import torch

from aro.geometry import (
    measure_embedding_geometry,
    measure_frame_conditioning_full,
    random_orthogonal,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import PerPointRMSAdamW, seed_all, step_optimizer
from aro.telemetry import (
    build_bpb_accounting,
    exact_target_utf8_bytes,
    uncapped_ppl,
)
from aro.train.eval_scaling import (
    FastLMPanelConfig,
    LongContextConfig,
    evaluate_doc_long_context,
    evaluate_fast_lm_panel,
)

# ---------------------------------------------------------------------------
# Hashing, perplexity, and BPB accounting
# ---------------------------------------------------------------------------


def test_uncapped_ppl() -> None:
    assert math.isclose(uncapped_ppl(2.0), math.exp(2.0))
    assert math.isinf(uncapped_ppl(float("nan")))
    assert math.isinf(uncapped_ppl(1000.0))


def test_build_bpb_accounting_kinds() -> None:
    exact = build_bpb_accounting(10.0, 4, scored_utf8_bytes=12, num_docs=1)
    assert exact.bpb_kind == "exact_target_bytes"
    assert math.isclose(exact.mean_nll, 2.5)
    assert exact.bpb is not None
    assert math.isclose(exact.bpb, 10.0 / (math.log(2.0) * 12.0))

    # Split-ratio estimate: mean NLL per token scaled by the split's tokens-per-byte.
    est = build_bpb_accounting(10.0, 4, split_ratio=(100, 300))
    assert est.bpb_kind == "split_ratio_estimate"
    assert est.scored_utf8_bytes is None
    assert est.bpb is not None
    assert math.isclose(est.bpb, 2.5 * 100.0 / (math.log(2.0) * 300.0))

    inapp = build_bpb_accounting(10.0, 4)
    assert inapp.bpb_kind == "inapplicable"
    assert inapp.bpb is None
    assert math.isclose(inapp.ppl, math.exp(2.5))


@pytest.mark.parametrize(
    ("sum_nll", "targets", "kwargs", "match"),
    [
        (1.0, 0, {}, "scored_targets"),
        (-1.0, 2, {}, "sum_nll"),
        (float("inf"), 2, {}, "sum_nll"),
        (1.0, 2, {"scored_utf8_bytes": 0}, "scored_utf8_bytes"),
        (1.0, 2, {"split_ratio": (0, 10)}, "split_tokens"),
    ],
)
def test_build_bpb_accounting_rejects_invalid_inputs(
    sum_nll: float, targets: int, kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _ = build_bpb_accounting(sum_nll, targets, **kwargs)  # pyright: ignore[reportArgumentType]


def test_exact_target_utf8_bytes() -> None:
    assert exact_target_utf8_bytes([0, 2], (1, 2, 3)) == 4
    assert exact_target_utf8_bytes(torch.tensor([1, 2]), (1, 2, 3)) == 5
    with pytest.raises(ValueError, match="out of range"):
        _ = exact_target_utf8_bytes([5], (1, 2))
    with pytest.raises(ValueError, match="out of range"):
        _ = exact_target_utf8_bytes([-1], (1, 2))


# ---------------------------------------------------------------------------
# Geometry diagnostics
# ---------------------------------------------------------------------------


def test_embedding_geometry_radial_and_translation_updates() -> None:
    seed_all(7)
    emb0 = torch.randn(32, 4, 8, dtype=torch.float64)
    eg_shrink = measure_embedding_geometry(emb0 * 0.8, prev_emb=emb0)
    assert eg_shrink["signed_radial_delta_frac"] < -0.1
    assert eg_shrink["tangential_update_frac"] >= 0.0
    # A pure translation moves the centroid but has no radial component about it.
    eg_shift = measure_embedding_geometry(emb0 + 10.0, prev_emb=emb0)
    assert eg_shift["centroid_shift_frac"] > 1.0
    assert math.isclose(eg_shift["signed_radial_delta_frac"], 0.0, abs_tol=1e-12)
    assert math.isclose(eg_shift["radial_update_frac"], 0.0, abs_tol=1e-12)


def test_frame_conditioning_mgs_and_qr_agree() -> None:
    seed_all(8)
    emb0 = torch.randn(32, 4, 8)
    cw = torch.randn(8, 32)
    cw -= cw.mean(dim=-1, keepdim=True)
    fc_mgs = measure_frame_conditioning_full(emb0, cw, frame_method="mgs")
    fc_qr = measure_frame_conditioning_full(emb0, cw, frame_method="qr")
    assert fc_mgs.cond_ratio >= 1.0
    assert fc_qr.scale_norm_sigma_min > 0.0
    assert math.isclose(fc_mgs.cond_ratio, fc_qr.cond_ratio, rel_tol=1e-3)


def _small_aro(**overrides: object) -> AROLanguageModel:
    base: dict[str, object] = {
        "vocab_size": 32,
        "max_seq_len": 32,
        "num_channels": 4,
        "spatial_dim": 4,
        "n_layers": 1,
        "n_heads": 2,
        "readout_mode": "alg_gap",
        "use_witness": True,
        "scalar_dim": 8,
    }
    base.update(overrides)
    return AROLanguageModel(AROLMConfig(**base))  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# Attention and readout diagnostics
# ---------------------------------------------------------------------------


def _small_gpt(n_layers: int = 2, eod_token_id: int | None = None) -> StandardGPTBaseline:
    return StandardGPTBaseline(
        GPTConfig(
            vocab_size=32,
            max_seq_len=160,
            d_model=16,
            n_layers=n_layers,
            n_heads=4,
            ffn_mult=2,
            eod_token_id=eod_token_id,
        )
    )


def _assert_row_stochastic(alpha: torch.Tensor) -> None:
    assert float(alpha.min()) >= 0.0
    torch.testing.assert_close(
        alpha.sum(dim=-1), torch.ones_like(alpha[(..., 0)]), rtol=0.0, atol=1e-5
    )


def _assert_causal_row_stochastic(alpha: torch.Tensor) -> None:
    seq = alpha.shape[-1]
    future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    assert torch.count_nonzero(alpha[(..., future)]) == 0
    _assert_row_stochastic(alpha)


def test_gpt_attention_diagnostics_match_sdpa() -> None:
    seed_all(11)
    gpt = _small_gpt().eval()
    probe = torch.randint(0, 32, (2, 8))
    det = gpt.forward_with_attention_diagnostics_detailed(probe)
    assert len(det.alphas) == 2
    for alpha in det.alphas:
        _assert_causal_row_stochastic(alpha)
    assert det.max_attn_abs_diff < 1e-5
    assert len(det.per_layer_attn_rel_diff) == 2
    with torch.no_grad():
        torch.testing.assert_close(det.logits, gpt.forward(probe))


def test_gpt_attention_diagnostics_respect_document_boundaries() -> None:
    seed_all(12)
    gpt = _small_gpt(eod_token_id=0).eval()
    probe = torch.randint(1, 32, (1, 9))
    probe[(0, 4)] = 0
    det = gpt.forward_with_attention_diagnostics_detailed(probe)
    assert det.max_attn_abs_diff < 1e-5
    for alpha in det.alphas:
        _assert_causal_row_stochastic(alpha)
        # The EOD (position 4) and the document after it never look back past position 4,
        # and the EOD and the token after it each open a new document.
        assert torch.count_nonzero(alpha[..., 4:, :4]) == 0
        assert torch.count_nonzero(alpha[..., 5:, :5]) == 0
    with torch.no_grad():
        torch.testing.assert_close(det.logits, gpt.forward(probe))


@pytest.mark.parametrize("param", ["token_emb", "norm_out.weight"])
def test_gpt_attention_nonfinite_guards(param: str) -> None:
    seed_all(22)
    probe = torch.randint(0, 32, (2, 8))
    gpt = _small_gpt()
    with torch.no_grad():
        _ = gpt.get_parameter(param).fill_(float("nan"))
    det = gpt.forward_with_attention_diagnostics_detailed(probe)
    assert math.isinf(det.max_attn_abs_diff)
    assert math.isinf(det.max_attn_rel_diff)


# ---------------------------------------------------------------------------
# LM panels and recursive suite diagnostics
# ---------------------------------------------------------------------------


_BYTE_LENS = (0, *([2] * 31))  # token 0 is a zero-byte EOD marker; others are 2 bytes


@pytest.fixture(scope="module")
def panel_setup() -> tuple[AROLanguageModel, tuple[int, int]]:
    seed_all(13)
    return _small_aro(), (64, 128)


def test_fast_lm_panel_exact_bpb_skips_zero_byte_targets(
    panel_setup: tuple[AROLanguageModel, tuple[int, int]],
) -> None:
    aro, split_ratio = panel_setup
    cfg = FastLMPanelConfig(
        num_targets=4,
        seq_len=4,
        batch_size=1,
        freq_token_ids=frozenset({1, 2, 999}),
        token_byte_lengths=_BYTE_LENS,
    )
    # Zero-byte EOD targets are skipped, so reaching 4 scored targets spans several windows.
    rep = evaluate_fast_lm_panel(
        aro, torch.tensor([0, 1, 2, 0, 3, 4, 5, 6, 7, 8]), split_ratio, cfg
    )
    assert rep.bpb_kind == "exact_target_bytes"
    assert rep.num_targets == 4
    assert math.isclose(rep.bpb, rep.mean_nll / (2.0 * math.log(2.0)), rel_tol=1e-6)
    assert (
        rep.frequency_bucket_def == "frozen_2_vs_complement"
    )  # out-of-vocab id 999 is ignored

    # A short final tail window still contributes its valid targets.
    rep_tail = evaluate_fast_lm_panel(
        aro, torch.tensor([0, 1, 2, 0, 3, 4]), split_ratio, cfg
    )
    assert rep_tail.num_targets == 4

    with pytest.raises(ValueError, match="Exhausted dev_data"):
        _ = evaluate_fast_lm_panel(
            aro,
            torch.zeros(20, dtype=torch.long),
            split_ratio,
            FastLMPanelConfig(
                num_targets=4, seq_len=8, batch_size=1, token_byte_lengths=_BYTE_LENS
            ),
        )


def test_doc_long_context_exact_bpb(
    panel_setup: tuple[AROLanguageModel, tuple[int, int]],
) -> None:
    aro, split_ratio = panel_setup
    docs = [[1 + ((i + 7 * d) % 31) for i in range(40)] for d in range(2)]
    lc = evaluate_doc_long_context(
        aro,
        docs,
        split_ratio,
        LongContextConfig(
            lengths=(8, 16), target_window=4, max_docs=2, token_byte_lengths=_BYTE_LENS
        ),
    )
    assert [r.context_len for r in lc.results] == [8, 16]
    for res in lc.results:
        assert res.bpb_kind == "exact_target_bytes"
        assert math.isclose(
            res.intact_bpb, res.intact_nll / (2.0 * math.log(2.0)), rel_tol=1e-6
        )


# ---------------------------------------------------------------------------
# Optimizer equivariance
# ---------------------------------------------------------------------------


def test_per_point_rms_adamw_rotation_equivariance() -> None:
    seed_all(79)
    p0 = torch.randn((16, 4, 8), dtype=torch.float64)
    r_mat = random_orthogonal(8, include_reflection=True, dtype=torch.float64)
    p_a = torch.nn.Parameter(p0.clone())
    p_b = torch.nn.Parameter(torch.matmul(p0, r_mat.T))
    opt_a = PerPointRMSAdamW(
        [{"params": [p_a], "lr": 0.004, "weight_decay": 0.0125, "per_point_rms": True}],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    opt_b = PerPointRMSAdamW(
        [{"params": [p_b], "lr": 0.004, "weight_decay": 0.0125, "per_point_rms": True}],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    for _ in range(3):
        g = torch.randn_like(p0)
        p_a.grad = g.clone()
        p_b.grad = torch.matmul(g, r_mat.T)
        step_optimizer(opt_a)
        step_optimizer(opt_b)
    err = float((torch.matmul(p_a.detach(), r_mat.T) - p_b.detach()).abs().max().item())
    assert err <= 1e-13, f"PerPointRMSAdamW O(N) equivariance error too large: {err}"
