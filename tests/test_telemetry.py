"""Tests for `aro.telemetry` BPB accounting and the eval/geometry diagnostics that use it."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.data.scaling_corpus import PackedCorpusManifest, PackedSplitStats
from aro.geometry import (
    measure_embedding_geometry,
    measure_frame_conditioning_full,
    random_orthogonal,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import (
    GPTConfig,
    StandardGPTBaseline,
    TransformerGeometricBaseline,
)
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
    measure_readout_calibration,
    measure_suite_recursive_diagnostics,
    measure_universal_attention_diagnostics,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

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


def _small_gpt(n_layers: int = 2) -> StandardGPTBaseline:
    return StandardGPTBaseline(
        GPTConfig(
            vocab_size=32,
            max_seq_len=160,
            d_model=16,
            n_layers=n_layers,
            n_heads=4,
            ffn_mult=2,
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
    logits, alphas, sdpa_diff = gpt.forward_with_attention_diagnostics(probe)
    assert len(alphas) == 2
    for alpha in alphas:
        _assert_causal_row_stochastic(alpha)
    assert sdpa_diff < 1e-5
    with torch.no_grad():
        torch.testing.assert_close(logits, gpt.forward(probe))


def test_transformer_block_forward_with_alpha_matches_forward() -> None:
    seed_all(12)
    geom_base = TransformerGeometricBaseline(
        spatial_dim=4, d_model=16, n_layers=1, n_heads=4
    ).eval()
    block = geom_base.layers[0]
    forward_with_alpha = cast(
        "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]",
        block.forward_with_alpha,
    )
    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        out, alpha = forward_with_alpha(x)
        torch.testing.assert_close(out, cast("torch.Tensor", block(x)))
    _assert_row_stochastic(alpha)


def test_universal_attention_diagnostics_are_bounded() -> None:
    seed_all(13)
    gpt = _small_gpt()
    aro = _small_aro()
    probe = torch.randint(0, 32, (2, 8))
    for model in (gpt, aro):
        rep = measure_universal_attention_diagnostics(model, probe)
        assert len(rep.per_layer_entropy) == len(rep.per_head_entropy) > 0
        for ent in rep.per_layer_entropy:
            assert -1e-9 <= ent <= math.log(8) + 1e-6
        for mass in rep.per_layer_self_attn_mass:
            assert -1e-9 <= mass <= 1.0 + 1e-9
        assert rep.per_layer_gt128_mass == (0.0,) * len(rep.per_layer_gt128_mass)
    ua_gpt = measure_universal_attention_diagnostics(gpt, probe)
    assert ua_gpt.sdpa_parity_diff < 1e-5
    assert ua_gpt.sdpa_parity_rel_diff < 1e-5
    # A probe longer than 128 tokens puts some attention mass on keys more than 128 back.
    ua_long = measure_universal_attention_diagnostics(
        gpt, torch.randint(0, 32, (1, 132))
    )
    assert all(0.0 < m <= 1.0 for m in ua_long.per_layer_gt128_mass)
    assert gpt.training is True  # restored after the eval-mode measurement


def test_readout_calibration_matches_direct_log_probs() -> None:
    seed_all(14)
    gpt = _small_gpt().eval()
    xb = torch.randint(0, 32, (2, 8))
    yb = torch.randint(0, 32, (2, 8))
    mask = torch.zeros((2, 8), dtype=torch.bool)
    mask[0, :4] = True
    cal = measure_readout_calibration(gpt, xb, yb, recent_bigram_mask=mask)
    with torch.no_grad():
        lps = torch.log_softmax(gpt.forward(xb).double(), dim=-1)
    true_lp = lps.gather(-1, yb.unsqueeze(-1)).squeeze(-1)
    assert cal.num_targets == 16
    assert math.isclose(cal.mean_nll, float(-true_lp.mean()), rel_tol=1e-5)
    assert math.isclose(cal.top1_acc, float((lps.argmax(-1) == yb).double().mean()))
    ranks = (lps > true_lp.unsqueeze(-1)).sum(-1).double() + 1.0
    assert math.isclose(cal.mean_true_target_rank, float(ranks.mean()))
    assert 0.0 <= cal.output_entropy <= math.log(32) + 1e-9
    assert cal.recent_bigram_nll is not None
    assert cal.non_bigram_nll is not None
    assert math.isclose(
        4 * cal.recent_bigram_nll + 12 * cal.non_bigram_nll,
        16 * cal.mean_nll,
        rel_tol=1e-9,
    )

    cal_none = measure_readout_calibration(_small_aro(), xb, yb)
    assert cal_none.recent_bigram_nll is None
    assert cal_none.non_bigram_nll is None
    assert cal_none.mean_true_target_rank >= 1.0


@pytest.mark.parametrize("param", ["token_emb", "norm_out.weight"])
def test_gpt_attention_nonfinite_guards(param: str) -> None:
    seed_all(22)
    probe = torch.randint(0, 32, (2, 8))
    gpt = _small_gpt()
    with torch.no_grad():
        _ = gpt.get_parameter(param).fill_(float("nan"))
    _, _, diff = gpt.forward_with_attention_diagnostics(probe)
    assert math.isinf(diff)


# ---------------------------------------------------------------------------
# LM panels and recursive suite diagnostics
# ---------------------------------------------------------------------------


_BYTE_LENS = (0, *([2] * 31))  # token 0 is a zero-byte EOD marker; others are 2 bytes


@pytest.fixture(scope="module")
def panel_setup() -> tuple[AROLanguageModel, PackedCorpusManifest]:
    seed_all(13)
    split = PackedSplitStats("dev.bin", 64, 128, 1, "sha")
    manifest = PackedCorpusManifest(
        "c", 32, 0, "toksha", 16, split, split, split, "ld.json", 1, "ldsha"
    )
    return _small_aro(), manifest


def test_fast_lm_panel_exact_bpb_skips_zero_byte_targets(
    panel_setup: tuple[AROLanguageModel, PackedCorpusManifest],
) -> None:
    aro, manifest = panel_setup
    cfg = FastLMPanelConfig(
        num_targets=4,
        seq_len=4,
        batch_size=1,
        freq_token_ids=frozenset({1, 2, 999}),
        token_byte_lengths=_BYTE_LENS,
    )
    # Zero-byte EOD targets are skipped, so reaching 4 scored targets spans several windows.
    rep = evaluate_fast_lm_panel(
        aro, torch.tensor([0, 1, 2, 0, 3, 4, 5, 6, 7, 8]), manifest, cfg
    )
    assert rep.bpb_kind == "exact_target_bytes"
    assert rep.num_targets == 4
    assert math.isclose(rep.bpb, rep.mean_nll / (2.0 * math.log(2.0)), rel_tol=1e-6)
    assert (
        rep.frequency_bucket_def == "frozen_2_vs_complement"
    )  # out-of-vocab id 999 is ignored

    # A short final tail window still contributes its valid targets.
    rep_tail = evaluate_fast_lm_panel(
        aro, torch.tensor([0, 1, 2, 0, 3, 4]), manifest, cfg
    )
    assert rep_tail.num_targets == 4

    with pytest.raises(ValueError, match="Exhausted dev_data"):
        _ = evaluate_fast_lm_panel(
            aro,
            torch.zeros(20, dtype=torch.long),
            manifest,
            FastLMPanelConfig(
                num_targets=4, seq_len=8, batch_size=1, token_byte_lengths=_BYTE_LENS
            ),
        )


def test_doc_long_context_exact_bpb(
    tmp_path: Path, panel_setup: tuple[AROLanguageModel, PackedCorpusManifest]
) -> None:
    aro, manifest = panel_setup
    ld_path = tmp_path / "long_docs.json"
    _ = ld_path.write_text(
        json.dumps([{"doc_id": 0, "token_ids": [1 + (i % 31) for i in range(40)]}]),
        encoding="utf-8",
    )
    lc = evaluate_doc_long_context(
        aro,
        ld_path,
        manifest,
        LongContextConfig(
            lengths=(8, 16), target_window=4, max_docs=1, token_byte_lengths=_BYTE_LENS
        ),
    )
    assert [r.context_len for r in lc.results] == [8, 16]
    for res in lc.results:
        assert res.bpb_kind == "exact_target_bytes"
        assert math.isclose(
            res.intact_bpb, res.intact_nll / (2.0 * math.log(2.0)), rel_tol=1e-6
        )


def test_suite_recursive_diagnostics() -> None:
    seed_all(17)
    flat = _small_aro(use_witness=False, scalar_dim=0, readout_mode="softmax")
    with pytest.raises(ValueError, match="recursive_branch"):
        _ = measure_suite_recursive_diagnostics(flat, [([1, 2, 3], 4, 5)], req_hops=1)

    rec_model = _small_aro(
        readout_mode="softmax",
        scalar_dim=0,
        use_recursive_mediator=True,
        recursive_hops=2,
        recursive_evidence_gate=True,
        recursive_adaptive_halt=True,
    )
    with pytest.raises(ValueError, match="non-empty"):
        _ = measure_suite_recursive_diagnostics(rec_model, [], req_hops=1)

    items = [([1, 2, 3, 4], 5, 6), ([2, 3, 4, 5, 6], 7, 8), ([9, 10, 11], 12, 13)]
    srd_oracle = measure_suite_recursive_diagnostics(
        rec_model, items, req_hops=2, batch_size=2
    )
    srd_prod = measure_suite_recursive_diagnostics(
        rec_model, items, req_hops=None, batch_size=3
    )
    assert srd_prod.req_hops == rec_model.cfg.recursive_hops
    for srd in (srd_oracle, srd_prod):
        assert srd.num_examples == 3
        for acc in (
            srd.flat_acc,
            srd.unblended_endpoint_acc,
            srd.blended_acc,
            srd.flip_flat_to_blend_rate,
        ):
            assert acc in {0.0, 1 / 3, 2 / 3, 1.0}
        # Accuracy can only move between flat and blended readouts by flipping examples.
        assert (
            abs(srd.flat_acc - srd.blended_acc) <= srd.flip_flat_to_blend_rate + 1e-12
        )
        assert 0.0 <= srd.mean_eff_gate <= 1.0
    # With req_hops equal to the model's hop count, oracle and production readouts coincide,
    # regardless of how the items are batched.
    assert srd_oracle == srd_prod
    assert rec_model.training is True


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
