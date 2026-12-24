"""Tests for post-training presets, overrides, cost pricing, admission, and 717M c8 contracts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from aro.train.posttrain_config import (
    DEFAULT_LONG_EXT_GLOBAL_BATCH,
    EXPECTED_717M_C8_PARAMS,
    BudgetLedger,
    PhaseBudgets,
    PostTrainOverrides,
    ScheduledJob,
    ThroughputRates,
    admit,
    estimate,
    gpu_hourly_rate_usd,
    planned_jobs,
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


def test_presets_match_post_training_table_exact() -> None:  # noqa: PLR0915
    """Lite, Standard, and Max presets match upgraded SFT targets, per-phase budgets, and explicit job pricing."""
    lite = resolve_plan("lite")
    est_lite = estimate(lite)
    assert (lite.gpu, lite.world_size) == ("H100:4", 4)
    assert lite.sft_scored_tokens == 33_554_432
    assert lite.sft_steps == 1_024
    assert lite.sft_packed_positions == 67_108_864
    assert lite.sft_fp8 == "off"
    assert lite.eval_max_new_tokens == 1_024
    assert lite.pref_steps == 64
    assert lite.rl_rollouts == 4_096
    assert lite.rl_steps == 128
    assert lite.rl_lr == pytest.approx(3.0e-6)
    assert lite.budget_ceiling_usd == pytest.approx(60.0)
    assert lite.phase_budgets == PhaseBudgets(sft=40.0, pref=10.0, rl=15.0, eval=15.0, calibration=5.0)
    assert est_lite.sft.usd == pytest.approx(28.63, abs=0.01)
    assert est_lite.pref.usd == pytest.approx(2.24, abs=0.01)
    assert est_lite.rl.usd == pytest.approx(0.84, abs=0.01)
    assert est_lite.calibration.usd > 0.0
    assert est_lite.eval.usd > 0.0
    assert est_lite.reserved_usd < lite.budget_ceiling_usd
    assert admit(lite).admitted

    std = resolve_plan("standard")
    est_std = estimate(std)
    assert std.world_size == 4
    assert std.sft_scored_tokens == 67_108_864
    assert std.sft_steps == 2_048
    assert std.sft_packed_positions == 134_217_728
    assert std.pref_steps == 256
    assert std.rl_rollouts == 16_384
    assert std.rl_steps == 512
    assert std.budget_ceiling_usd == pytest.approx(160.0)
    assert est_std.sft.usd == pytest.approx(57.26, abs=0.01)
    assert est_std.pref.usd == pytest.approx(8.95, abs=0.01)
    assert est_std.rl.usd == pytest.approx(5.59, abs=0.01)
    assert std.rl_lr == pytest.approx(3.0e-6)
    assert est_std.reserved_usd < std.budget_ceiling_usd
    assert admit(std).admitted

    mx = resolve_plan("max")
    est_max = estimate(mx)
    assert mx.world_size == 8
    assert mx.max_seq_len == 8192
    assert mx.long_extension == "run"
    assert mx.sft_scored_tokens == 134_217_728
    assert mx.sft_steps == 4_096
    assert mx.budget_ceiling_usd == pytest.approx(450.0)
    assert est_max.extension.usd == pytest.approx(55.92, abs=0.01)
    assert est_max.sft.usd == pytest.approx(153.89, abs=0.01)
    assert est_max.pref.usd == pytest.approx(13.42, abs=0.01)
    assert est_max.rl.usd == pytest.approx(15.10, abs=0.01)
    assert mx.rl_lr == pytest.approx(3.0e-6)
    assert est_max.reserved_usd < mx.budget_ceiling_usd
    assert admit(mx).admitted


def test_override_invariance_and_savings() -> None:
    """Equivalent RL/SFT/pref overrides resolve identically and `reuse` removes extension cost."""
    p1 = resolve_plan("standard", PostTrainOverrides(rl_prompts=2_048, group_size=4))
    p2 = resolve_plan("standard", PostTrainOverrides(rl_steps=256, rollouts=8_192))
    assert p1 == p2
    assert p1.canonical_sha256() == p2.canonical_sha256()
    assert estimate(resolve_plan("standard")).rl.usd - estimate(p1).rl.usd == pytest.approx(2.80, abs=0.05)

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
    rejected = admit(std, BudgetLedger(spent_usd=70.0, build_receipt_usd=4.0))
    assert not rejected.admitted
    assert "Cost admission rejected" in rejected.reason
    assert rejected.suggested_spec is not None
    assert admit(rejected.suggested_spec, BudgetLedger(spent_usd=70.0, build_receipt_usd=4.0)).admitted

    tiny_cap = resolve_plan("lite", PostTrainOverrides(budget_usd=5.0))
    rej_tiny = admit(tiny_cap)
    assert not rej_tiny.admitted
    assert rej_tiny.suggested_spec is None

    max_over = resolve_plan("max", PostTrainOverrides(budget_usd=165.0))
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
    assert locked_est.eval.usd > dev_est.eval.usd
    assert locked_est.cpu_sandbox.usd > dev_est.cpu_sandbox.usd
    simpo_est = estimate(resolve_plan("standard", PostTrainOverrides(pref="simpo")))
    dpo_est = estimate(resolve_plan("standard", PostTrainOverrides(pref="dpo")))
    assert dpo_est.pref.usd > simpo_est.pref.usd
    with pytest.raises(ValueError, match="incomplete"):
        _ = resolve_long_extension_spec(
            plan, run_name="incomp", resume_training_config=completed_ext.to_payload(), resume_step=10
        )


def test_explicit_calib_eval_pricing_and_rollout_length_repricing() -> None:
    """Calibration and eval are explicitly priced per scheduled job, and measured RL gen length reprices RL."""
    lite = resolve_plan("lite")
    full_est = estimate(lite)
    cal_est = estimate(lite, jobs=(ScheduledJob("calibrate", "calibration"),), include_cpu_build=False)
    one_dev_eval = estimate(lite, jobs=(ScheduledJob("eval", "eval"),), include_cpu_build=False)
    # Lite `stage="all"` schedules 1 calibration job + 3 dev eval jobs (sft, pref, rl).
    assert full_est.calibration.usd == pytest.approx(cal_est.calibration.usd, rel=1e-9)
    assert full_est.eval.usd == pytest.approx(3.0 * one_dev_eval.eval.usd, rel=1e-9)

    # Disabling pref removes one dev eval job without changing single dev eval price!
    no_pref_est = estimate(resolve_plan("lite", PostTrainOverrides(pref="off")))
    assert no_pref_est.eval.usd == pytest.approx(2.0 * one_dev_eval.eval.usd, rel=1e-9)

    # `--calibrate-for sft` prices ONLY the SFT probe (cheaper than `all`, zero RL sandbox).
    cal_all = estimate(resolve_plan("lite", PostTrainOverrides(stage="calibrate", calibrate_for="all")))
    cal_sft = estimate(resolve_plan("lite", PostTrainOverrides(stage="calibrate", calibrate_for="sft")))
    assert cal_sft.calibration.usd < cal_all.calibration.usd
    assert cal_sft.cpu_sandbox.usd == pytest.approx(0.0)
    assert cal_all.cpu_sandbox.usd > 0.0

    # Changing `rl_max_new_tokens` does NOT change eval pricing; changing `eval_max_new_tokens` DOES!
    ev_base = estimate(resolve_plan("lite", PostTrainOverrides(stage="eval", max_new_tokens=512)))
    ev_rl_big = estimate(resolve_plan("lite", PostTrainOverrides(stage="eval", max_new_tokens=1536)))
    ev_gen_small = estimate(resolve_plan("lite", PostTrainOverrides(stage="eval", eval_max_new_tokens=512)))
    assert ev_base.eval.usd == pytest.approx(ev_rl_big.eval.usd, rel=1e-9)
    assert ev_gen_small.eval.usd < ev_base.eval.usd

    # Measured rollout generation length scales remaining RL GPU estimate accurately ($4.79 -> $9.59 for 1024x4).
    est_256 = estimate(lite, ThroughputRates(rl_action_tok_per_s=280.0, rl_mean_gen_tokens=256.0))
    est_512 = estimate(lite, ThroughputRates(rl_action_tok_per_s=280.0, rl_mean_gen_tokens=512.0))
    assert est_256.rl.usd == pytest.approx(4.79, abs=0.01)
    assert est_512.rl.usd == pytest.approx(9.59, abs=0.01)
    with pytest.raises(ValueError, match="rl_mean_gen_tokens"):
        _ = ThroughputRates(rl_mean_gen_tokens=0.0)


def test_p1_3_locked_plan_dev_screen_pricing() -> None:
    """Standalone `ScheduledJob('eval', 'eval')` on a locked plan prices a dev screen, not locked eval."""
    locked_192 = resolve_plan(
        "lite",
        PostTrainOverrides(sft_steps=192, eval_panel="locked", budget_usd=30.0),
    )
    dev_192 = resolve_plan(
        "lite",
        PostTrainOverrides(sft_steps=192, eval_panel="dev", budget_usd=30.0),
    )
    dev_screen_on_locked = estimate(locked_192, jobs=(ScheduledJob("eval", "eval"),), include_cpu_build=False)
    dev_screen_on_dev = estimate(dev_192, jobs=(ScheduledJob("eval", "eval"),), include_cpu_build=False)
    assert dev_screen_on_locked.expected_compute_usd == pytest.approx(
        dev_screen_on_dev.expected_compute_usd, rel=1e-9
    )

    locked_panel_est = estimate(locked_192, jobs=(ScheduledJob("eval_locked", "eval"),), include_cpu_build=False)
    assert locked_panel_est.expected_compute_usd > dev_screen_on_locked.expected_compute_usd
    assert locked_panel_est.cpu_sandbox.usd == pytest.approx(0.25)

    # Full-plan (`jobs=None`) prices locked evaluation and still admits 192-step Lite under $30.
    full_locked = estimate(locked_192)
    full_dev = estimate(dev_192)
    assert full_locked.eval.usd > full_dev.eval.usd
    assert full_locked.reserved_usd < 30.0
    assert admit(locked_192).admitted


def test_per_phase_budgets_isolation_ledger_and_phase_lineage_hash() -> None:  # noqa: PLR0914, PLR0915
    """Per-phase budgets isolate standalone SFT, fail closed per phase, and decouple lineage from spending."""
    # 1. Standalone SFT under `--sft-budget-usd` does NOT reserve Pref/RL/Eval/Calibration!
    sft_only = resolve_plan(
        "lite",
        PostTrainOverrides(stage="sft", sft_scored_tokens=33_554_432, sft_budget_usd=40.0),
    )
    assert [j.kind for j in planned_jobs(sft_only)] == ["sft"]
    est_sft = estimate(sft_only)
    assert est_sft.pref.usd == pytest.approx(0.0)
    assert est_sft.rl.usd == pytest.approx(0.0)
    assert est_sft.eval.usd == pytest.approx(0.0)
    assert est_sft.calibration.usd == pytest.approx(0.0)
    assert set(est_sft.phase_usd) == {"sft"}
    assert admit(sft_only).admitted

    # Phase budgets do NOT implicitly raise the campaign ceiling: raising `--sft-budget-usd` alone keeps Lite's $60 ceiling,
    # while explicitly raising `--budget-usd` admits the larger run!
    sft_large_capped = resolve_plan(
        "lite",
        PostTrainOverrides(stage="sft", sft_scored_tokens=67_108_864, sft_budget_usd=80.0),
    )
    assert sft_large_capped.sft_steps == 2_048
    assert sft_large_capped.budget_ceiling_usd == pytest.approx(60.0)
    assert not admit(sft_large_capped).admitted
    sft_large = resolve_plan(
        "lite",
        PostTrainOverrides(stage="sft", sft_scored_tokens=67_108_864, sft_budget_usd=80.0, budget_usd=80.0),
    )
    assert sft_large.budget_ceiling_usd == pytest.approx(80.0)
    assert admit(sft_large).admitted

    # 2. Exceeding a single phase budget fails closed EVEN IF campaign ceiling has ample room!
    sft_capped = resolve_plan(
        "lite",
        PostTrainOverrides(stage="sft", sft_steps=512, sft_budget_usd=10.0, budget_usd=100.0),
    )
    res_capped = admit(sft_capped)
    assert not res_capped.admitted
    assert "Phase 'sft' cost admission rejected" in res_capped.reason
    assert res_capped.projected_total_usd < 100.0

    # Prior spend in an unrelated phase (`rl`) does NOT consume `sft` phase budget (though it counts toward campaign ceiling).
    led_rl = BudgetLedger(spent_by_phase={"rl": 30.0})
    assert led_rl.spent_usd == pytest.approx(30.0)
    assert led_rl.phase_spent("rl") == pytest.approx(30.0)
    assert led_rl.phase_spent("sft") == pytest.approx(0.0)
    sft_iso = resolve_plan(
        "lite",
        PostTrainOverrides(stage="sft", sft_steps=256, sft_budget_usd=10.0, budget_usd=100.0),
    )
    assert admit(sft_iso, led_rl).admitted
    # Spend inside `sft` itself pushes `sft` over its $10 cap and fails closed!
    led_sft = led_rl.add_running("sft", 2.0).commit_spend("sft", 2.5, release_running=2.0)
    assert led_sft.phase_spent("sft") == pytest.approx(2.5)
    assert led_sft.phase_running("sft") == pytest.approx(0.0)
    assert led_sft.spent_usd == pytest.approx(32.5)
    rej_sft = admit(sft_iso, led_sft)
    assert not rej_sft.admitted
    assert "Phase 'sft'" in rej_sft.reason

    # 3. Phase-scoped `phase_canonical_sha256("sft")` is invariant to budgets, eval sizes, and downstream Pref/RL settings!
    p_base = resolve_plan("lite", PostTrainOverrides(parent="runs/base.pt", sft_budget_usd=40.0, budget_usd=60.0))
    p_changed_other = resolve_plan(
        "lite",
        PostTrainOverrides(
            parent="runs/base.pt",
            sft_budget_usd=90.0,
            budget_usd=200.0,
            pref="dpo",
            pref_steps=16,
            rl_steps=16,
            eval_panel="locked",
            eval_cases_per_domain=64,
            eval_max_new_tokens=512,
            eval_after="dev",
            calibrate_for="sft",
        ),
    )
    assert p_base.phase_canonical_sha256("sft") == p_changed_other.phase_canonical_sha256("sft")
    # Campaign canonical_sha256 also excludes spending ceilings!
    p_higher_budget = resolve_plan(
        "lite", PostTrainOverrides(parent="runs/base.pt", sft_budget_usd=90.0, budget_usd=200.0)
    )
    assert p_base.canonical_sha256() == p_higher_budget.canonical_sha256()
    # Changing SFT training hyperparameters DOES change `phase_canonical_sha256("sft")`!
    assert p_base.phase_canonical_sha256("sft") != resolve_plan(
        "lite", PostTrainOverrides(parent="runs/base.pt", sft_fp8="safe")
    ).phase_canonical_sha256("sft")
    assert p_base.phase_canonical_sha256("sft") != resolve_plan(
        "lite", PostTrainOverrides(parent="runs/base.pt", res_alpha_lr_scale=0.25)
    ).phase_canonical_sha256("sft")
    assert p_base.phase_canonical_sha256("sft") != resolve_plan(
        "lite", PostTrainOverrides(parent="runs/base.pt", role_pairs_lr_scale=0.5)
    ).phase_canonical_sha256("sft")

    # 4. Configurable `long_extension_tokens` / `long_extension_steps` builds a custom `Schedule717MSpec`!
    plan_custom_ext = resolve_plan(
        "standard",
        PostTrainOverrides(
            stage="long_extension",
            gpu="H100:8",
            long_extension_steps=500,
            extension_resume="aro717_v5_c8_7b_ext/resume_step_160000.pt",
        ),
    )
    assert plan_custom_ext.long_extension == "run"
    assert plan_custom_ext.extra_pretrain_tokens == 500 * DEFAULT_LONG_EXT_GLOBAL_BATCH
    assert plan_custom_ext.long_extension_steps == 500
    ext_custom_spec = resolve_long_extension_spec(plan_custom_ext, run_name="custom_ext")
    assert ext_custom_spec.expected_parent_step == 160_000
    assert ext_custom_spec.target_steps == 160_500
    assert ext_custom_spec.segment_steps == 500
    assert plan_custom_ext == resolve_plan(
        "standard",
        PostTrainOverrides(
            stage="long_extension",
            gpu="H100:8",
            long_extension_tokens=500 * DEFAULT_LONG_EXT_GLOBAL_BATCH,
            extension_resume="aro717_v5_c8_7b_ext/resume_step_160000.pt",
        ),
    )
    with pytest.raises(ValueError, match="Inconsistent long_extension"):
        _ = resolve_plan(
            "max",
            PostTrainOverrides(long_extension_tokens=DEFAULT_LONG_EXT_GLOBAL_BATCH, long_extension_steps=2),
        )
    with pytest.raises(ValueError, match="eval_after"):
        _ = resolve_plan("lite", PostTrainOverrides(stage="eval", eval_after="dev"))
    with pytest.raises(ValueError, match=r"PhaseBudgets\.sft"):
        _ = PhaseBudgets(sft=-1.0)


def test_phase_overrides_and_calibration_probe_variants() -> None:
    """Exercise scored-token/batch overrides, standalone job planning, cached baseline eval, and calibration probes."""
    # Scored-token zero and custom batch overrides.
    sft_zero = resolve_plan("lite", PostTrainOverrides(sft_scored_tokens=0))
    assert sft_zero.sft_steps == 0
    sft_b32 = resolve_plan("lite", PostTrainOverrides(sft_batch_positions=32_768))
    assert sft_b32.sft_steps == 2_048
    pref_b16 = resolve_plan("lite", PostTrainOverrides(pref_batch_pairs=16))
    assert pref_b16.pref_steps == 128

    # Standalone job planning and phase-scoped lineage hashes across all phases.
    for st in ("pref", "rl", "eval", "calibrate", "long_extension"):
        p = resolve_plan(
            "max" if st == "long_extension" else "lite",
            PostTrainOverrides(
                stage=st,
                eval_after="locked" if st in {"pref", "rl", "long_extension"} else "off",
                sft_budget_usd=45.0 if st == "eval" else None,
                calibration_budget_usd=6.0 if st == "calibrate" else None,
            ),
        )
        jobs = planned_jobs(p)
        assert jobs[0].kind == st
        assert len(p.phase_canonical_sha256(st)) == 64
        if st in {"pref", "rl", "long_extension"}:
            assert jobs[-1].kind == "eval_locked"

    # Calibration probe variants (`pref`, `rl`, `eval`) and cached baseline eval halves eval cost.
    for cf in ("pref", "rl", "eval"):
        c_est = estimate(resolve_plan("lite", PostTrainOverrides(stage="calibrate", calibrate_for=cf)))
        assert c_est.calibration.usd > 0.0
    ev_plan = resolve_plan("lite", PostTrainOverrides(stage="eval", eval_public_examples=0))
    ev_uncached = estimate(ev_plan, eval_baseline_cached=False)
    ev_cached = estimate(ev_plan, eval_baseline_cached=True)
    assert ev_cached.eval.usd == pytest.approx(ev_uncached.eval.usd * 0.5, rel=1e-9)

    # Reject invalid overrides & subset names cleanly.
    _assert_invalid_phase_overrides()


def _assert_invalid_phase_overrides() -> None:
    with pytest.raises(ValueError, match="sft_scored_tokens"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_scored_tokens=-1))
    with pytest.raises(ValueError, match="sft_batch_positions"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_batch_positions=0))
    with pytest.raises(ValueError, match="pref_batch_pairs"):
        _ = resolve_plan("lite", PostTrainOverrides(pref_batch_pairs=0))
    with pytest.raises(ValueError, match="not divisible"):
        _ = resolve_plan("lite", PostTrainOverrides(pref_batch_pairs=3))
    with pytest.raises(ValueError, match="rl_prompts_per_batch"):
        _ = resolve_plan("lite", PostTrainOverrides(rl_prompts_per_batch=0))
    with pytest.raises(ValueError, match="nonzero long_extension"):
        _ = resolve_plan("lite", PostTrainOverrides(long_extension="off", long_extension_steps=10))
    with pytest.raises(ValueError, match="long_extension_tokens"):
        _ = resolve_plan("max", PostTrainOverrides(long_extension_tokens=123))
    with pytest.raises(ValueError, match="long_extension_steps"):
        _ = resolve_plan("max", PostTrainOverrides(long_extension_steps=0))
    with pytest.raises(ValueError, match="Unknown budget phase"):
        _ = BudgetLedger().phase_spent("bogus")
    with pytest.raises(ValueError, match="non-negative"):
        _ = BudgetLedger(spent_by_phase={"sft": -1.0})
    # `with_build_receipt` updates build receipt cleanly while preserving phase balances.
    led = BudgetLedger(spent_by_phase={"sft": 3.0}).with_build_receipt(0.25)
    assert led.total_committed_usd == pytest.approx(3.25)
    # Explicit phase budgets on `stage="all"` NEVER implicitly reconstruct/raise default campaign ceiling!
    big_all = resolve_plan("max", PostTrainOverrides(sft_budget_usd=300.0, rl_budget_usd=200.0))
    assert big_all.budget_ceiling_usd == pytest.approx(450.0)
    lite_sft40_all = resolve_plan("lite", PostTrainOverrides(stage="all", sft_budget_usd=40.0))
    assert lite_sft40_all.budget_ceiling_usd == pytest.approx(60.0)
    assert lite_sft40_all.phase_budgets.sft == pytest.approx(40.0)
    # Zero-sized stages are skipped cleanly by `planned_jobs` and `estimate`.
    zero_plan = resolve_plan(
        "lite",
        PostTrainOverrides(sft_steps=0, pref="off", rl_prompts=0, long_extension="off"),
    )
    assert planned_jobs(zero_plan) == ()
    zero_est = estimate(zero_plan, include_cpu_build=False, include_calibrate=False)
    assert zero_est.expected_compute_usd == pytest.approx(0.0)
    assert estimate(resolve_plan("lite", PostTrainOverrides(stage="calibrate", rl_prompts=0))).cpu_sandbox.usd == pytest.approx(0.0)
    # Matching `long_extension_tokens` and `long_extension_steps` succeeds cleanly.
    exact_ext = resolve_plan(
        "max",
        PostTrainOverrides(long_extension_tokens=2 * DEFAULT_LONG_EXT_GLOBAL_BATCH, long_extension_steps=2),
    )
    assert exact_ext.long_extension_steps == 2
    # Fallback suggestion skips candidate whose phase cap is exceeded even when overall ceiling fits.
    rej_phase = admit(
        resolve_plan("standard", PostTrainOverrides(rl_prompts=128, budget_usd=55.0, sft_budget_usd=1.0)),
        BudgetLedger(spent_by_phase={"sft": 50.0}),
    )
    assert not rej_phase.admitted
    assert rej_phase.suggested_spec is None


def test_codex_sft_v2_config_invariants() -> None:
    """Codex SFT v2 P1 #3, #6, #7, #9: reject conflicting SFT overrides, preserve phase caps, 8-domain eval & probes."""
    from aro.train.posttrain_config import (  # noqa: PLC0415
        calibration_probes_for_mode,
        eval_baseline_cache_index_relpath,
    )

    # P1 #3: Reject passing BOTH sft_scored_tokens AND sft_steps/sft_tokens; explicit steps clears scored target.
    with pytest.raises(ValueError, match="Pass either sft_scored_tokens or sft_steps/sft_tokens, not both"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_scored_tokens=1_000_000, sft_steps=10))
    with pytest.raises(ValueError, match="Pass either sft_scored_tokens or sft_steps/sft_tokens, not both"):
        _ = resolve_plan("lite", PostTrainOverrides(sft_scored_tokens=1_000_000, sft_tokens=65_536))
    explicit_steps = resolve_plan("lite", PostTrainOverrides(sft_steps=16))
    assert explicit_steps.sft_scored_tokens is None
    assert explicit_steps.sft_steps == 16

    # P1 #7: Raising `--budget-usd` NEVER clears independent preset `phase_budgets`!
    lite_60 = resolve_plan("lite", PostTrainOverrides(stage="sft", sft_steps=1_300, budget_usd=60.0))
    lite_61 = resolve_plan("lite", PostTrainOverrides(stage="sft", sft_steps=1_300, budget_usd=61.0))
    assert lite_60.phase_budgets.sft == pytest.approx(40.0)
    assert lite_61.phase_budgets.sft == pytest.approx(40.0)
    assert lite_61.phase_budgets == lite_60.phase_budgets
    assert not admit(lite_60).admitted
    rej_61 = admit(lite_61)
    assert not rej_61.admitted
    assert "Phase 'sft' cost admission rejected" in rej_61.reason
    assert not hasattr(lite_61, "calibration_gpu_hours")

    # P1 #6: `phase_canonical_sha256` incorporates chained `effective_parent_sha`.
    pref_p = resolve_plan("lite", PostTrainOverrides(parent="runs/base.pt", parent_sha256="a" * 64))
    assert pref_p.phase_canonical_sha256("pref", effective_parent_sha="a" * 64) == pref_p.phase_canonical_sha256("pref")
    assert pref_p.phase_canonical_sha256("pref", effective_parent_sha="b" * 64) != pref_p.phase_canonical_sha256("pref")

    # P1 #9: 9-domain eval pricing (`8 * cases_per_domain + grounded_cases`) and 1-to-1 calibration probe sets.
    ev_dev = resolve_plan("lite", PostTrainOverrides(stage="eval", eval_panel="dev", eval_public_examples=128))
    est_dev = estimate(ev_dev)
    expected_dev_h = (((8 * 32 + 32) * 256.0) / (280.0 * 3600.0) + 0.05) * 2.0
    assert est_dev.eval.wall_hours == pytest.approx(expected_dev_h, rel=1e-6)
    ev_locked = resolve_plan("lite", PostTrainOverrides(stage="eval", eval_panel="locked"))
    est_locked = estimate(ev_locked)
    expected_locked_h = (((8 * 128 + 256) * 256.0) / (280.0 * 3600.0) + 0.15) * 2.0
    assert est_locked.eval.wall_hours == pytest.approx(expected_locked_h, rel=1e-6)

    assert calibration_probes_for_mode("sft") == frozenset({"sft"})
    assert calibration_probes_for_mode("pref", has_pref=True) == frozenset({"pref"})
    assert calibration_probes_for_mode("pref", has_pref=False) == frozenset()
    assert calibration_probes_for_mode("rl") == frozenset({"rl"})
    assert calibration_probes_for_mode("eval") == frozenset({"eval"})
    assert calibration_probes_for_mode("all", has_pref=True, has_rl=True) == frozenset({"sft", "pref", "rl", "eval"})
    assert calibration_probes_for_mode("all", has_pref=False, has_rl=False) == frozenset({"sft", "eval"})

    idx_rel = eval_baseline_cache_index_relpath(
        baseline_sha256="a" * 64,
        eval_panel="dev",
        eval_stage="sft",
        cases_per_domain=32,
        grounded_cases=32,
        eval_max_new_tokens=1024,
        max_seq_len=2048,
        seed=42,
        public_eval_max_examples=128,
    )
    assert idx_rel.startswith("posttrain/eval_cache/index_")
    assert idx_rel.endswith(".json")

    cal_all_pref_zero = resolve_plan(
        "lite", PostTrainOverrides(stage="calibrate", calibrate_for="all", pref="simpo", pref_pairs=0)
    )
    cal_all_pref_off = resolve_plan(
        "lite", PostTrainOverrides(stage="calibrate", calibrate_for="all", pref="off")
    )
    assert estimate(cal_all_pref_zero).calibration.usd == pytest.approx(
        estimate(cal_all_pref_off).calibration.usd, rel=1e-9
    )


def test_codex_round3_config_fixes() -> None:
    """Round-3: partial long_extension resume preserves cursor, and empty calibration probes fail closed."""
    plan = resolve_plan(
        "max",
        PostTrainOverrides(extension_resume="aro717_v5_c8_7b_ext/resume_step_161000.pt"),
    )
    partial_le = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_pt_ext_partial",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="long_extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
        peak_lr=0.008,
    )
    resumed_le = resolve_long_extension_spec(
        plan,
        run_name="aro717_pt_ext_resumed",
        resume_training_config=partial_le.to_payload(),
        resume_step=161_000,
    )
    assert resumed_le.corpus_phase == "long_extension"
    assert resumed_le.reset_data_cursor is False
    assert resumed_le.peak_lr == pytest.approx(0.008)
    assert resumed_le.fp8_mode == "safe"

    cal_pref_zero = resolve_plan(
        "lite", PostTrainOverrides(stage="calibrate", calibrate_for="pref", pref="simpo", pref_pairs=0)
    )
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = estimate(cal_pref_zero)
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = admit(cal_pref_zero)
    cal_pref_off = resolve_plan(
        "lite", PostTrainOverrides(stage="calibrate", calibrate_for="pref", pref="off")
    )
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = admit(cal_pref_off)
