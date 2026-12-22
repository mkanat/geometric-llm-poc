"""Tests for post-training presets, overrides, cost pricing, admission, and 717M c8 contracts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from aro.train.posttrain_config import (
    EXPECTED_717M_C8_PARAMS,
    BudgetLedger,
    PostTrainOverrides,
    ThroughputRates,
    admit,
    estimate,
    gpu_hourly_rate_usd,
    resolve_long_extension_spec,
    resolve_plan,
    validate_v5_c8_parent_contract,
)
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    SCHEDULE_717M_SPECS,
    make_717m_phase_spec,
)

if TYPE_CHECKING:
    from aro.train.posttrain_config import PostTrainSpec


def test_presets_match_post_training_table_exact() -> None:
    """Lite, Standard, and Max presets must match `POST_TRAINING.md` §1 to the cent."""
    lite = resolve_plan("lite")
    est_lite = estimate(lite)
    assert lite.world_size == 1
    assert lite.sft_steps == 256
    assert lite.pref_steps == 64
    assert lite.rl_rollouts == 2_048
    assert lite.rl_steps == 64
    assert est_lite.sft.usd == pytest.approx(7.16, abs=0.01)
    assert est_lite.pref.usd == pytest.approx(2.24, abs=0.01)
    assert est_lite.rl.usd == pytest.approx(2.40, abs=0.01)
    assert est_lite.calibration_eval.usd == pytest.approx(5.76, abs=0.01)
    assert est_lite.serial_hours == pytest.approx(4.31, abs=0.01)
    assert est_lite.expected_compute_usd == pytest.approx(19.05, abs=0.01)
    assert est_lite.reserved_usd == pytest.approx(22.86, abs=0.01)
    assert admit(lite).admitted

    std = resolve_plan("standard")
    est_std = estimate(std)
    assert std.world_size == 4
    assert std.sft_steps == 1_024
    assert std.pref_steps == 256
    assert std.rl_rollouts == 16_384
    assert std.rl_steps == 512
    assert est_std.sft.usd == pytest.approx(28.63, abs=0.01)
    assert est_std.pref.usd == pytest.approx(8.95, abs=0.01)
    assert est_std.rl.usd == pytest.approx(27.96, abs=0.01)
    assert est_std.calibration_eval.usd == pytest.approx(11.52, abs=0.01)
    assert est_std.serial_hours == pytest.approx(5.18, abs=0.01)
    assert est_std.expected_compute_usd == pytest.approx(81.06, abs=0.01)
    assert est_std.reserved_usd == pytest.approx(97.27, abs=0.01)
    assert admit(std).admitted

    mx = resolve_plan("max")
    est_max = estimate(mx)
    assert mx.world_size == 8
    assert mx.max_seq_len == 8192
    assert mx.long_extension == "run"
    assert est_max.extension.usd == pytest.approx(55.92, abs=0.01)
    assert est_max.sft.usd == pytest.approx(57.71, abs=0.01)
    assert est_max.pref.usd == pytest.approx(13.42, abs=0.01)
    assert est_max.rl.usd == pytest.approx(75.49, abs=0.01)
    assert est_max.calibration_eval.usd == pytest.approx(23.04, abs=0.01)
    assert est_max.serial_hours == pytest.approx(7.62, abs=0.01)
    assert est_max.expected_compute_usd == pytest.approx(232.58, abs=0.01)
    assert est_max.reserved_usd == pytest.approx(279.10, abs=0.01)
    assert admit(mx).admitted


def test_override_invariance_and_savings() -> None:
    """Equivalent RL/SFT/pref overrides resolve identically and `reuse` removes extension cost."""
    p1 = resolve_plan("standard", PostTrainOverrides(rl_prompts=2_048, group_size=4))
    p2 = resolve_plan("standard", PostTrainOverrides(rl_steps=256, rollouts=8_192))
    assert p1 == p2
    assert p1.canonical_sha256() == p2.canonical_sha256()
    assert estimate(resolve_plan("standard")).rl.usd - estimate(p1).rl.usd == pytest.approx(13.98, abs=0.05)

    s1 = resolve_plan("lite", PostTrainOverrides(sft_tokens=8_388_608))
    s2 = resolve_plan("lite", PostTrainOverrides(sft_steps=128))
    assert s1 == s2
    assert resolve_plan("lite", PostTrainOverrides(sft_tokens=8_388_608, sft_steps=128)) == s1

    pr1 = resolve_plan("lite", PostTrainOverrides(pref="dpo", pref_pairs=1_024))
    pr2 = resolve_plan("lite", PostTrainOverrides(pref="dpo", pref_steps=32))
    assert pr1 == pr2
    assert resolve_plan("lite", PostTrainOverrides(pref="dpo", pref_pairs=1_024, pref_steps=32)) == pr1

    reused = resolve_plan("max", PostTrainOverrides(long_extension="reuse"))
    assert reused.max_seq_len == 8192
    assert reused.extra_pretrain_tokens == 0
    assert estimate(reused).extension.usd == pytest.approx(0.0)

    off_pref = resolve_plan("lite", PostTrainOverrides(pref="off"))
    assert off_pref.pref_pairs == 0
    assert estimate(off_pref).pref.usd == pytest.approx(0.0)

    with_kl = resolve_plan("lite", PostTrainOverrides(kl=0.01, stage="rl"))
    rl_only = resolve_plan("lite", PostTrainOverrides(stage="rl"))
    assert estimate(with_kl).rl.usd > estimate(rl_only).rl.usd
    # Standalone RL includes sandbox CPU allowance (not zero) and non-H100 GPU overrides price accurately!
    assert estimate(rl_only).cpu_sandbox.usd > 0.0
    b200_plan = resolve_plan("lite", PostTrainOverrides(gpu="B200:2"))
    assert gpu_hourly_rate_usd("B200:2") > gpu_hourly_rate_usd("H100!")
    assert estimate(b200_plan).sft.usd > estimate(resolve_plan("lite")).sft.usd
    with pytest.raises(ValueError, match="Unsupported Modal GPU"):
        _ = gpu_hourly_rate_usd("TPUv9")


def test_invalid_overrides_and_spec_rejected() -> None:
    """Inconsistent totals, indivisible batches, and bad SHAs must fail closed."""
    with pytest.raises(ValueError, match="Inconsistent SFT"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_tokens=65_536, sft_steps=2))
    with pytest.raises(ValueError, match="sft_tokens"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_tokens=100))
    with pytest.raises(ValueError, match="sft_steps"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_steps=-1))
    with pytest.raises(ValueError, match="pref='off'"):
        _ = resolve_plan("lite", PostTrainOverrides(pref="off", pref_pairs=32))
    with pytest.raises(ValueError, match="Inconsistent preference"):
        _ = resolve_plan("lite", PostTrainOverrides(pref_pairs=64, pref_steps=1))
    with pytest.raises(ValueError, match="pref_pairs"):
        _ = resolve_plan("lite", PostTrainOverrides(pref_pairs=33))
    with pytest.raises(ValueError, match="pref_steps"):
        _ = resolve_plan("lite", PostTrainOverrides(pref_steps=-2))
    with pytest.raises(ValueError, match="group_size"):
        _ = resolve_plan("lite", PostTrainOverrides(group_size=1))
    with pytest.raises(ValueError, match="rl_steps"):
        _ = resolve_plan("lite", PostTrainOverrides(rl_steps=3))
    with pytest.raises(ValueError, match="rollouts"):
        _ = resolve_plan("lite", PostTrainOverrides(rollouts=5, group_size=4))
    with pytest.raises(ValueError, match="Inconsistent RL"):
        _ = resolve_plan("lite", PostTrainOverrides(rl_prompts=32, rl_steps=6))
    with pytest.raises(ValueError, match="rl_prompts"):
        _ = resolve_plan("lite", PostTrainOverrides(rl_prompts=10))
    with pytest.raises(ValueError, match="parent_sha256"):
        _ = resolve_plan("lite", PostTrainOverrides(parent_sha256="deadbeef"))
    with pytest.raises(ValueError, match="positive"):
        _ = ThroughputRates(rl_action_tok_per_s=0.0)


def test_direct_spec_invariants() -> None:
    """Direct `PostTrainSpec` validation rejects every broken invariant."""
    lite = resolve_plan("lite")
    mx = resolve_plan("max")
    reused = resolve_plan("max", PostTrainOverrides(long_extension="reuse"))
    checks: list[tuple[str, dict[str, object], PostTrainSpec]] = [
        ("max_seq_len", {"max_seq_len": 1024}, lite),
        ("world_size", {"world_size": 0}, lite),
        ("extra_pretrain_tokens", {"extra_pretrain_tokens": 100}, mx),
        ("long_extension='run'", {"max_seq_len": 2048}, mx),
        ("long_extension='reuse'", {"extra_pretrain_tokens": 10}, reused),
        ("long_extension='reuse'", {"max_seq_len": 2048}, reused),
        ("long_extension='off'", {"extra_pretrain_tokens": 10}, lite),
        ("sft_batch_positions", {"sft_batch_positions": 1000}, lite),
        ("sft_packed_positions", {"sft_packed_positions": 1000}, lite),
        ("sft_steps", {"sft_steps": 1}, lite),
        ("long_sft_fraction", {"long_sft_fraction": 1.5}, lite),
        ("pref_method='off'", {"pref_pairs": 32}, resolve_plan("lite", PostTrainOverrides(pref="off"))),
        ("pref_batch_pairs", {"pref_batch_pairs": 3}, resolve_plan("standard")),
        ("pref_pairs", {"pref_pairs": 33}, lite),
        ("pref_steps", {"pref_steps": 1}, lite),
        ("group_size", {"group_size": 1}, lite),
        ("rl_prompts_per_batch", {"rl_prompts_per_batch": 6}, resolve_plan("standard")),
        ("2 \\* world_size", {"rl_prompts_per_batch": 3}, lite),
        ("rl_prompts must be divisible", {"rl_prompts": 10}, lite),
        ("rl_rollouts", {"rl_rollouts": 10}, lite),
        ("rl_rollout_batches", {"rl_rollout_batches": 1}, lite),
        ("rl_steps", {"rl_steps": 1}, lite),
        ("RL generation", {"rl_max_new_tokens": 0}, lite),
        ("rl_kl_coeff", {"rl_kl_coeff": -0.1}, lite),
        ("Learning rates", {"sft_lr": 0.0}, lite),
        ("budget_ceiling_usd", {"budget_ceiling_usd": 0.0}, lite),
    ]
    for pattern, kwargs, base in checks:
        with pytest.raises(ValueError, match=pattern):
            _ = replace(base, **kwargs)  # type: ignore[arg-type]


def test_cost_admission_and_affordable_fallback() -> None:
    """Over-budget plans fail admission and suggest a valid affordable smaller plan."""
    std = resolve_plan("standard")
    rejected = admit(std, BudgetLedger(spent_usd=30.0, build_receipt_usd=4.0))
    assert not rejected.admitted
    assert "Cost admission rejected" in rejected.reason
    assert rejected.suggested_spec is not None
    assert admit(rejected.suggested_spec, BudgetLedger(spent_usd=30.0, build_receipt_usd=4.0)).admitted

    tiny_cap = resolve_plan("lite", PostTrainOverrides(budget_usd=5.0))
    rej_tiny = admit(tiny_cap)
    assert not rej_tiny.admitted
    assert rej_tiny.suggested_spec is None

    max_over = resolve_plan("max", PostTrainOverrides(budget_usd=110.0))
    rej_max = admit(max_over)
    assert not rej_max.admitted
    assert rej_max.suggested_spec is not None
    assert rej_max.suggested_spec.tier == "standard"


def test_long_extension_resolves_c8_and_parent_contract() -> None:  # noqa: PLR0915
    """`resolve_long_extension_spec` always resolves `c8` (never `c6`), step 160k -> 164k."""
    plan = resolve_plan(
        "max",
        PostTrainOverrides(extension_resume="aro717_v5_c8_7b_ext/resume_step_160000.pt"),
    )
    ext_spec = resolve_long_extension_spec(plan, run_name="aro717_pt_ext")
    assert ext_spec.corpus_phase == "long_extension"
    assert ext_spec.seq_len == 8192
    assert ext_spec.target_steps == 164_000
    assert ext_spec.expected_parent_step == 160_000
    assert ext_spec.expected_parent_phase == "extension"
    assert ext_spec.reset_data_cursor is True
    assert ext_spec.model_cfg["num_channels"] == 8
    assert ext_spec.model_cfg["max_seq_len"] == 8192

    validate_v5_c8_parent_contract(
        ext_spec.model_cfg,
        num_params=EXPECTED_717M_C8_PARAMS,
        expected_max_seq_len=8192,
    )
    with pytest.raises(ValueError, match="Expected 717923913"):
        validate_v5_c8_parent_contract(ext_spec.model_cfg, num_params=150_000_000)
    bad_cfg = dict(ext_spec.model_cfg)
    bad_cfg["num_channels"] = 6
    with pytest.raises(ValueError, match="num_channels"):
        validate_v5_c8_parent_contract(bad_cfg, num_params=EXPECTED_717M_C8_PARAMS)
    with pytest.raises(ValueError, match="max_seq_len"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg, num_params=EXPECTED_717M_C8_PARAMS, expected_max_seq_len=2048
        )
    with pytest.raises(ValueError, match="long_extension='run'"):
        _ = resolve_long_extension_spec(resolve_plan("standard"), run_name="bad")
    with pytest.raises(ValueError, match="extension_resume"):
        _ = resolve_long_extension_spec(resolve_plan("max"), run_name="bad")

    # Deriving long_extension from completed `extension` checkpoint preserves exact LR/optimizer/fp8/seeds.
    completed_ext = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_v5_c8_7b_ext",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
        peak_lr=0.008,
    )
    derived = resolve_long_extension_spec(
        plan,
        run_name="aro717_pt_ext_derived",
        resume_training_config=completed_ext.to_payload(),
    )
    assert derived.peak_lr == pytest.approx(0.008)
    assert derived.fp8_mode == "safe"
    assert derived.optimizer_mode == "muon_adamw"
    assert derived.corpus_phase == "long_extension"
    assert derived.reset_data_cursor is True

    # Rejects non-extension source phase or non-c8 geometry.
    main_spec = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_main",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="main",
        gpu="H100:8",
        global_batch_tokens=131_072,
    )
    with pytest.raises(ValueError, match="'extension' phase"):
        _ = resolve_long_extension_spec(plan, run_name="bad_phase", resume_training_config=main_spec.to_payload())
    c6_ext = make_717m_phase_spec(
        ARCH_717M_SPECS["c6"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_c6_ext",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="extension",
        gpu="H100:8",
        global_batch_tokens=131_072,
    )
    with pytest.raises(ValueError, match="num_channels"):
        _ = resolve_long_extension_spec(plan, run_name="bad_arch", resume_training_config=c6_ext.to_payload())

    # Round 4 P1-7: changing readout_log2_power (7->6) with unchanged param count MUST fail contract!
    bad_pow_cfg = dict(ext_spec.model_cfg)
    bad_pow_cfg["readout_log2_power"] = 6
    with pytest.raises(ValueError, match="readout_log2_power"):
        validate_v5_c8_parent_contract(bad_pow_cfg, num_params=EXPECTED_717M_C8_PARAMS)

    # Round 4 P1-11: preserve Lite=1024, Standard=1536, Max=3072 horizons!
    assert resolve_plan("lite").rl_max_new_tokens == 1024
    assert resolve_plan("standard").rl_max_new_tokens == 1536
    assert resolve_plan("max").rl_max_new_tokens == 3072
    assert resolve_plan("max", PostTrainOverrides(long_extension="off")).rl_max_new_tokens == 1536

    # Round 4 P2-3: 2*world_size RL sharding enforcement!
    with pytest.raises(ValueError, match="2 \\* world_size"):
        _ = resolve_plan("standard", PostTrainOverrides(gpu="H100:16"))

    # Round 4 P0-2: published Modal GPU hourly rates + require_resume_config in production!
    from aro.train.posttrain_config import gpu_hourly_rate_usd  # noqa: PLC0415

    assert gpu_hourly_rate_usd("H200") == pytest.approx(5.306112)
    assert gpu_hourly_rate_usd("B300") == pytest.approx(9.305712)
    assert gpu_hourly_rate_usd("A100-80GB") == pytest.approx(3.005712)
    assert gpu_hourly_rate_usd("L40S") == pytest.approx(2.307312)
    with pytest.raises(ValueError, match="real saved training_config"):
        _ = resolve_long_extension_spec(plan, run_name="need_cfg", require_resume_config=True)

    # Parent summary lineage & milestone checks (21b vs 7b_qual vs long_extension) + zero-timeout liability.
    from aro.train.posttrain_config import segment_authorized_liability_usd  # noqa: PLC0415

    assert segment_authorized_liability_usd(0, "H100!", 1) == pytest.approx(0.0)
    validate_v5_c8_parent_contract(
        ext_spec.model_cfg,
        num_params=EXPECTED_717M_C8_PARAMS,
        expected_max_seq_len=8192,
        parent_summary={"corpus_manifest_hash": "a" * 64, "tokenizer_hash": "b" * 64, "phase": "extension", "tokens_seen": 21_000_000_000},
        expected_corpus_manifest_hash="a" * 64,
        expected_tokenizer_sha256="b" * 64,
        required_milestone="21b",
    )
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"corpus_manifest_hash": "c" * 64},
            expected_corpus_manifest_hash="a" * 64,
        )
    with pytest.raises(ValueError, match="tokenizer_hash"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"tokenizer_hash": "c" * 64},
            expected_tokenizer_sha256="b" * 64,
        )
    with pytest.raises(ValueError, match=">=20B"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"phase": "extension", "tokens_seen": 7_000_000_000},
            required_milestone="21b",
        )
    with pytest.raises(ValueError, match=">=6B"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"phase": "main", "tokens_seen": 1_000_000_000},
            required_milestone="7b_qual",
        )
    short_cfg = dict(ext_spec.model_cfg)
    short_cfg["max_seq_len"] = 2048
    with pytest.raises(ValueError, match="long_extension='reuse'"):
        validate_v5_c8_parent_contract(
            short_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"phase": "extension", "tokens_seen": 21_000_000_000},
            required_milestone="long_extension",
        )
    # Round 5 P1-7: `phase="main", max_seq_len=8192, tokens_seen=0` MUST be rejected for `long_extension`!
    with pytest.raises(ValueError, match="long_extension='reuse'"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"phase": "main", "tokens_seen": 0},
            required_milestone="long_extension",
        )
    # Round 5 P1-1 & P1-14: locked eval and DPO reference scoring are explicitly priced in `estimate()`.
    dev_est = estimate(resolve_plan("standard"))
    locked_est = estimate(resolve_plan("standard", PostTrainOverrides(eval_panel="locked")))
    assert locked_est.calibration_eval.usd > dev_est.calibration_eval.usd
    assert locked_est.cpu_sandbox.usd > dev_est.cpu_sandbox.usd
    simpo_est = estimate(resolve_plan("standard", PostTrainOverrides(pref="simpo")))
    dpo_est = estimate(resolve_plan("standard", PostTrainOverrides(pref="dpo")))
    assert dpo_est.pref.usd > simpo_est.pref.usd
    with pytest.raises(ValueError, match="incomplete"):
        _ = resolve_long_extension_spec(
            plan, run_name="incomp", resume_training_config=completed_ext.to_payload(), resume_step=10
        )


def test_p0_2_shared_calib_eval_partition_and_p1_7_rollout_length_repricing() -> None:
    """Shared calibration/eval allowance partitions without double-counting, and measured RL gen length reprices RL."""
    lite = resolve_plan("lite")
    full_calib_usd = estimate(lite).calibration_eval.usd
    cal_part = estimate(lite, stages_subset=["calibrate"], include_cpu_build=False, stage_remaining_fractions={"calibrate": 0.25})
    dev_part = estimate(lite, stages_subset=["eval"], include_cpu_build=False, stage_remaining_fractions={"eval": 0.75})
    assert cal_part.calibration_eval.usd + dev_part.calibration_eval.usd == pytest.approx(full_calib_usd, rel=1e-6)

    # Standard (4 GPUs) single-GPU eval share matches its 1/4 share of cluster calibration budget.
    std = resolve_plan("standard")
    std_cal = estimate(std, stages_subset=["calibrate"], include_cpu_build=False, stage_remaining_fractions={"calibrate": 0.25})
    std_dev = estimate(std, stages_subset=["eval"], include_cpu_build=False, stage_remaining_fractions={"eval": 0.75})
    assert std_cal.calibration_eval.usd + std_dev.calibration_eval.usd == pytest.approx(estimate(std).calibration_eval.usd, rel=1e-6)

    # P1-7: measured rollout generation length scales remaining RL GPU estimate accurately ($2.40 -> $4.79).
    est_256 = estimate(lite, ThroughputRates(rl_action_tok_per_s=280.0, rl_mean_gen_tokens=256.0))
    est_512 = estimate(lite, ThroughputRates(rl_action_tok_per_s=280.0, rl_mean_gen_tokens=512.0))
    assert est_256.rl.usd == pytest.approx(2.40, abs=0.01)
    assert est_512.rl.usd == pytest.approx(4.79, abs=0.01)
    with pytest.raises(ValueError, match="rl_mean_gen_tokens"):
        _ = ThroughputRates(rl_mean_gen_tokens=0.0)


def test_p1_3_locked_plan_dev_screen_pricing() -> None:
    """Standalone `stages_subset=['eval']` on a locked plan prices a dev screen, not locked eval."""
    locked_192 = resolve_plan(
        "lite",
        PostTrainOverrides(sft_steps=192, eval_panel="locked", budget_usd=25.0),
    )
    dev_192 = resolve_plan(
        "lite",
        PostTrainOverrides(sft_steps=192, eval_panel="dev", budget_usd=25.0),
    )
    # Dev screen on a locked plan must match dev pricing ($1.539910), never locked ($3.993766).
    dev_screen_on_locked = estimate(
        locked_192,
        stages_subset=["eval"],
        include_cpu_build=False,
        stage_remaining_fractions={"eval": 0.25},
    )
    dev_screen_on_dev = estimate(
        dev_192,
        stages_subset=["eval"],
        include_cpu_build=False,
        stage_remaining_fractions={"eval": 0.25},
    )
    assert dev_screen_on_locked.expected_compute_usd == pytest.approx(1.539910, abs=1e-4)
    assert dev_screen_on_locked.expected_compute_usd == pytest.approx(
        dev_screen_on_dev.expected_compute_usd, rel=1e-9
    )

    # Explicit `eval_locked` subset prices the locked panel (0.5h single H100 + $0.25 sandbox).
    locked_panel_est = estimate(
        locked_192,
        stages_subset=["eval_locked"],
        include_cpu_build=False,
    )
    assert locked_panel_est.expected_compute_usd == pytest.approx(
        0.5 * gpu_hourly_rate_usd("H100!") + 0.25, abs=1e-4
    )

    # Full-plan (`stages_subset=None`) still prices locked evaluation and admits 192-step Lite under $25.
    full_locked = estimate(locked_192)
    full_dev = estimate(dev_192)
    assert full_locked.calibration_eval.usd > full_dev.calibration_eval.usd
    assert full_locked.reserved_usd < 25.0
    assert admit(locked_192).admitted
