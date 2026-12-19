"""Tests for two-tier `trained_static_parity_v2` verification and fail-closed validator."""

from __future__ import annotations

import copy
from typing import cast

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.static_parity import (
    STATIC_PARITY_CONTRACT_VERSION,
    tensor_pair_errors,
    validate_static_parity_v2_payload,
    verify_trained_static_parity_v2,
)


def _tiny_wf_model() -> AROLanguageModel:
    _ = torch.manual_seed(7)  # pyright: ignore[reportUnknownMemberType]
    cfg = AROLMConfig(
        vocab_size=32,
        spatial_dim=4,
        num_channels=4,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        scalar_separate_qk=True,
        attn_kernel="algebraic",
        gate_mode="algebraic",
        use_witness=True,
        use_bipolar_roles=True,
        use_spatial_frame=True,
        readout_mode="alg_gap",
    )
    return AROLanguageModel(cfg)


def test_verify_trained_static_parity_v2_passes_and_validates() -> None:
    model = _tiny_wf_model()
    p16 = torch.randint(0, 32, (2, 16), dtype=torch.long)
    p24 = torch.randint(0, 32, (2, 24), dtype=torch.long)

    rec = verify_trained_static_parity_v2(model, {"l16": p16, "l24": p24}, tail_len=8)
    assert rec["contract_version"] == STATIC_PARITY_CONTRACT_VERSION
    assert rec["passed"] is True
    assert rec["fp64_passed"] is True
    assert rec["fp32_passed"] is True
    assert rec["fp64_ref_passed"] is True
    assert validate_static_parity_v2_payload(rec, required_lengths=("l16", "l24")) == []


def test_verify_trained_static_parity_v2_accepts_fp64_models() -> None:
    model = _tiny_wf_model().double()
    rec = verify_trained_static_parity_v2(
        model, {"l12": torch.randint(0, 32, (2, 12), dtype=torch.long)}, tail_len=4
    )
    assert rec["passed"] is True
    assert model.token_emb.dtype == torch.float64
    assert validate_static_parity_v2_payload(rec, required_lengths=("l12",)) == []


def test_verify_trained_static_parity_v2_input_guards_and_tensor_pair_failure() -> None:
    model = _tiny_wf_model()
    with pytest.raises(ValueError, match="non-empty"):
        _ = verify_trained_static_parity_v2(model, {})
    with pytest.raises(ValueError, match="sequence length"):
        _ = verify_trained_static_parity_v2(
            model, {"l1": torch.zeros((2, 1), dtype=torch.long)}
        )

    bad_cfg = AROLMConfig(
        vocab_size=32,
        spatial_dim=4,
        num_channels=4,
        n_layers=1,
        n_heads=2,
        use_recursive_mediator=True,
    )
    rec_model = AROLanguageModel(bad_cfg)
    with pytest.raises(ValueError, match="StaticInferenceSession"):
        _ = verify_trained_static_parity_v2(
            rec_model, {"l8": torch.zeros((2, 8), dtype=torch.long)}
        )

    t = torch.ones((1, 2, 4), dtype=torch.float32)
    ok, p_err, lp_err, s_err = tensor_pair_errors(
        (t, t), (t, t), expected_shape=(1, 3, 4), expected_dtype=torch.float32
    )
    assert ok is False
    assert p_err == float("inf")
    assert lp_err == float("inf")
    assert s_err == float("inf")


def test_validate_static_parity_v2_payload_catches_all_defects() -> None:
    model = _tiny_wf_model()
    good = verify_trained_static_parity_v2(
        model, {"l16": torch.randint(0, 32, (2, 16))}, tail_len=6
    )

    # Wrong version, passed=False, missing tiers
    errs_empty = validate_static_parity_v2_payload(
        {"contract_version": "old", "passed": False}
    )
    assert len(errs_empty) >= 4

    # Missing witness_off dict and missing length
    bad_w = copy.deepcopy(good)
    del cast("dict[str, object]", bad_w["fp64"])["witness_off"]
    del cast(
        "dict[str, object]", cast("dict[str, object]", bad_w["fp32"])["witness_on"]
    )["l16"]
    errs_w = validate_static_parity_v2_payload(bad_w, required_lengths=("l16",))
    assert any("fp64.witness_off" in e for e in errs_w)
    assert any("fp32.witness_on.l16" in e for e in errs_w)

    # Non-finite residual, threshold exceeded, bad MAE
    bad_vals = copy.deepcopy(good)
    c64 = cast(
        "dict[str, object]",
        cast(
            "dict[str, object]",
            cast("dict[str, object]", bad_vals["fp64"])["witness_on"],
        )["l16"],
    )
    c64["max_prob_err"] = float("nan")
    c32 = cast(
        "dict[str, object]",
        cast(
            "dict[str, object]",
            cast("dict[str, object]", bad_vals["fp32"])["witness_on"],
        )["l16"],
    )
    c32["max_prob_err"] = 1.0
    c32["target_nll_mean_abs"] = 1.0
    errs_v = validate_static_parity_v2_payload(bad_vals, required_lengths=("l16",))
    assert any("Non-numeric" in e for e in errs_v)
    assert any("Threshold exceeded" in e for e in errs_v)
    assert any("target_nll_mean_abs" in e for e in errs_v)
