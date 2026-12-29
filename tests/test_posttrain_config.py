"""Tests for explicit post-training config files, specs, cost pricing, admission, and 717M c8 contracts."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import pytest

from aro.train.posttrain_config import (
    DEFAULT_CAMPAIGN_CONFIG_PATH,
    DEFAULT_DATA_CONFIG_PATH,
    DEFAULT_LONG_EXT_GLOBAL_BATCH,
    DEFAULT_LONG_EXT_TOKENS,
    EXPECTED_717M_C8_PARAMS,
    BudgetLedger,
    PhaseBudgets,
    PostTrainDataConfig,
    PostTrainSpec,
    ScheduledJob,
    ThroughputRates,
    admit,
    affordable_timeout_seconds,
    calibration_probes_for_mode,
    default_rates_for_spec,
    estimate,
    eval_baseline_cache_index_relpath,
    eval_baseline_cache_version,
    gpu_hourly_rate_usd,
    load_data_config,
    load_posttrain_config,
    nominal_sft_steps_for_scored_tokens,
    normalize_budget_phase,
    planned_jobs,
    resolve_long_extension_spec,
    segment_authorized_liability_usd,
    single_gpu_spec,
    validate_v5_c8_parent_contract,
)
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    SCHEDULE_717M_SPECS,
    make_717m_phase_spec,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _copy_checked_in_configs(tmp_path: Path) -> Path:
    """Copy all checked-in `configs/posttrain/*.json` into `tmp_path` for isolated mutation tests."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    src_dir = DEFAULT_CAMPAIGN_CONFIG_PATH.parent
    for name in ("campaign.json", "data.json", "sft.json", "pref.json", "rl.json", "eval.json"):
        _ = (tmp_path / name).write_text((src_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path / "campaign.json"


def _make_8k_ext_spec(**overrides: object) -> PostTrainSpec:
    """Construct a valid 8K `long_extension='run'` `PostTrainSpec`."""
    base = PostTrainSpec(
        stage="all",
        gpu="H100:8",
        max_seq_len=8192,
        long_extension="run",
        extension_resume="aro717_v5_c8_7b_ext/resume_step_160000.pt",
        extra_pretrain_tokens=DEFAULT_LONG_EXT_TOKENS,
        sft_steps=4_096,
        sft_scored_tokens=134_217_728,
        long_sft_fraction=0.125,
        pref_pairs=12_288,
        pref_batch_pairs=32,
        rl_prompts=2_048,
        group_size=8,
        rl_prompts_per_batch=16,
        rl_max_new_tokens=3_072,
        budget_ceiling_usd=450.0,
        phase_budgets=PhaseBudgets(sft=220.0, pref=30.0, rl=60.0, long_extension=90.0, eval=40.0, calibration=15.0),
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def test_reference_report_requires_checkpoint_identity() -> None:
    for name in ("eval_reference_report_path", "eval_reference_checkpoint"):
        with pytest.raises(ValueError, match=f"{name} requires explicit eval_reference_sha256"):
            _ = _make_8k_ext_spec(**{name: "reference"})
        _ = _make_8k_ext_spec(**{name: "reference", "eval_reference_sha256": "a" * 64})
    with pytest.raises(ValueError, match="eval_reference_sha256 must be 64"):
        _ = _make_8k_ext_spec(eval_reference_sha256="a" * 63)


def test_checked_in_campaigns_agree_with_their_data_recipes() -> None:
    """Every checked-in campaign trains with the token target, batch shape and tokenizer its data was built for."""
    paths = sorted(DEFAULT_CAMPAIGN_CONFIG_PATH.parent.glob("campaign*.json"))
    assert DEFAULT_CAMPAIGN_CONFIG_PATH in paths
    campaigns = [load_posttrain_config(path) for path in paths]
    for loaded in campaigns:
        spec, data_cfg = loaded.spec, loaded.data_config
        assert loaded.tokenizer_relpath == data_cfg.tokenizer_relpath
        assert (spec.sft_scored_tokens, spec.sft_batch_positions, spec.world_size, spec.max_seq_len) == (
            data_cfg.sft_scored_tokens,
            data_cfg.batch_positions,
            data_cfg.world_size,
            data_cfg.max_seq_len,
        )
        assert spec.parent_path is not None
        assert spec.parent_sha256 is not None
        assert loaded.expected_corpus_manifest_hash is not None
        assert re.fullmatch(r"[0-9a-f]{64}", loaded.expected_corpus_manifest_hash)
        for domain, target in data_cfg.domain_shares.items():
            assert sum(data_cfg.hf_source_shares[domain].values()) + data_cfg.local_shares.get(
                domain, 0
            ) == pytest.approx(target)
        assert sum(data_cfg.local_shares.values()) <= data_cfg.max_local_scored_share
        assert PostTrainDataConfig.from_dict(data_cfg.to_dict()) == data_cfg
    # Only a consumer that pins the published manifest may reuse an existing data build.
    assert len({loaded.run_name for loaded in campaigns}) == len(campaigns)
    # An SFT campaign may itself pin a locally produced release. Every consumer
    # must still trace back to exactly one producer with the same data recipe.
    builds = [loaded for loaded in campaigns if loaded.spec.stage == "sft" or loaded.spec.release_manifest_sha256 is None]
    assert len({loaded.spec.build_id for loaded in builds}) == len(builds)
    assert len({loaded.data_config.canonical_sha256() for loaded in builds}) == len(builds)
    for campaign in campaigns:
        assert any(
            source.spec.build_id == campaign.spec.build_id and source.data_config == campaign.data_config
            for source in builds
        )


def test_maintenance_sft_pins_the_checked_single_pass() -> None:
    run = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH.with_name("campaign_maintenance.json"))
    assert run.spec.release_manifest_sha256 == "3ddd4c75cde2ea5d6166b1678cd5e9cd5e3c05f581fc2016cda2d58cf6f50111"
    assert run.spec.parent_sha256 == load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH.with_name("campaign_rl.json")).spec.parent_sha256
    assert (run.spec.sft_scored_tokens, run.spec.sft_batch_positions, run.spec.world_size) == (114_183, 16_384, 1)
    assert run.spec.stage == "sft"
    assert run.spec.eval_after == "off"
    assert run.data_config.domain_shares == run.data_config.local_shares


def test_spec_derives_steps_and_positions_from_counts() -> None:
    explicit = PostTrainSpec(
        gpu="H100:4",
        sft_batch_positions=65_536,
        sft_steps=1_024,
        sft_scored_tokens=33_554_432,
        pref_method="simpo",
        pref_pairs=2_048,
        pref_batch_pairs=32,
        pref_slot_positions=2_048,
        rl_prompts=512,
        group_size=4,
        rl_prompts_per_batch=16,
    )
    assert explicit.world_size == 4
    assert explicit.sft_packed_positions == 1_024 * 65_536
    assert explicit.pref_steps == 64
    assert explicit.pref_positions == 2_048 * 2_048
    assert explicit.rl_rollouts == 2_048
    assert explicit.rl_rollout_batches == 32
    assert explicit.rl_steps == 64


def test_default_sft_campaign_keeps_the_v5_parent_and_budget() -> None:
    previous = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH.with_name("campaign.json"))
    loaded = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH)
    assert loaded.spec.parent_path == previous.spec.parent_path
    assert loaded.spec.parent_sha256 == previous.spec.parent_sha256
    assert loaded.data_config.sft_scored_tokens == previous.data_config.sft_scored_tokens
    assert loaded.data_config.domain_shares == previous.data_config.domain_shares


def test_published_v5_recipe_hash_is_unchanged_by_later_fields() -> None:
    """The `pt_cd2_v5` receipt stores this hash, so fields added later must not enter it."""
    previous = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH.with_name("campaign.json"))
    assert previous.spec.build_id == "pt_cd2_v5"
    assert previous.spec.tested_code_config_sha256 is None
    assert "capability_panel_sha256" not in previous.data_config.to_dict()
    assert "require_tested_imported_code" not in previous.data_config.to_dict()
    assert (
        previous.data_config.canonical_sha256()
        == "e98c6613ca00366a15aba497905d017d420cadcacfd38d3f7758f3aad02955a5"
    )


def test_capability_panels_are_pinned_by_distinct_hashes() -> None:
    cfg = load_data_config(DEFAULT_DATA_CONFIG_PATH)
    assert set(cfg.capability_panel_sha256) == {"dev_capability.jsonl", "final_capability.jsonl"}
    no_pins = replace(cfg, capability_panel_sha256={})
    assert no_pins.canonical_sha256() != cfg.canonical_sha256()
    for pins in (
        {"dev_capability.jsonl": "0" * 64},
        {"dev_capability.jsonl": "0" * 64, "final_capability.jsonl": "0" * 64},
        {**cfg.capability_panel_sha256, "dev_capability.jsonl": "x"},
        {**cfg.capability_panel_sha256, "../other": "0" * 64},
    ):
        with pytest.raises(ValueError, match="capability panels"):
            _ = replace(cfg, capability_panel_sha256=pins)


def test_tested_code_recipe_is_bound_to_sft_and_calibration_lineage() -> None:
    loaded = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH)
    assert loaded.data_config.require_tested_imported_code
    assert loaded.spec.tested_code_config_sha256 == loaded.data_config.canonical_sha256()
    without = replace(loaded.spec, tested_code_config_sha256=None)
    assert without.canonical_sha256() != loaded.spec.canonical_sha256()
    for phase in ("sft", "calibrate"):
        assert without.phase_canonical_sha256(phase) != loaded.spec.phase_canonical_sha256(phase)
    assert without.phase_canonical_sha256("rl") == loaded.spec.phase_canonical_sha256("rl")
    # The v5 recipe imports code from a source that has no tests.
    previous = load_data_config(DEFAULT_DATA_CONFIG_PATH.with_name("data.json"))
    with pytest.raises(ValueError, match="No executable test contract"):
        _ = replace(previous, require_tested_imported_code=True)


def test_sft_recipe_distinguishes_source_priority_but_ignores_panel_key_order() -> None:
    cfg = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH).data_config
    sources = cfg.hf_source_shares
    reversed_tools = dict(reversed(sources["tools"].items()))
    other = replace(cfg, hf_source_shares={**sources, "tools": reversed_tools})
    assert other.canonical_sha256() != cfg.canonical_sha256()
    same = replace(cfg, capability_panel_sha256=dict(reversed(cfg.capability_panel_sha256.items())))
    assert same.canonical_sha256() == cfg.canonical_sha256()


def test_data_config_validation_and_from_dict_errors(tmp_path: Path) -> None:
    """`PostTrainDataConfig` rejects every invalid size, share, unknown/missing key, and bad type."""
    base = load_data_config(DEFAULT_DATA_CONFIG_PATH)
    assert replace(base, include_long_buckets=True).use_long_buckets is True
    assert replace(base, max_seq_len=4096).use_long_buckets is True
    # Half of the packed positions are assumed to be scored, rounded up to a whole batch.
    assert replace(base, sft_scored_tokens=65_537, batch_positions=65_536).nominal_sft_positions == 3 * 65_536

    bad_fields: list[tuple[str, dict[str, object]]] = [
        ("sft_scored_tokens", {"sft_scored_tokens": 0}),
        ("pref_pairs", {"pref_pairs": -1}),
        ("max_seq_len", {"max_seq_len": 1024}),
        ("batch_positions", {"batch_positions": 1000}),
        ("world_size", {"world_size": 0}),
        ("max_local_code_examples", {"max_local_code_examples": -1}),
        ("share_tolerance", {"share_tolerance": 1.5}),
        ("max_local_scored_share", {"max_local_scored_share": float("nan")}),
        ("domain_shares must be non-empty", {"domain_shares": {}}),
        ("finite and positive", {"domain_shares": {**base.domain_shares, "chat": 0.0}}),
        ("must sum to 1.0", {"domain_shares": {**base.domain_shares, "chat": 0.9}}),
        (
            "hf_source_shares missing domain",
            {"hf_source_shares": {k: v for k, v in base.hf_source_shares.items() if k != "chat"}},
        ),
        (
            "must be non-negative",
            {"hf_source_shares": {**base.hf_source_shares, "math": {"openmathinstruct2": -0.1}}},
        ),
        ("unknown domain", {"local_shares": {**base.local_shares, "bogus": 0.01}}),
        ("must be non-negative", {"local_shares": {**base.local_shares, "chat": -0.01}}),
        ("local_python_tool_share cannot exceed", {"local_python_tool_share": 0.99}),
        ("SFT parent exclusions", {"preference_parent_build_id": "pt_cd2_v5"}),
    ]
    for pattern, kwargs in bad_fields:
        with pytest.raises(ValueError, match=pattern):
            _ = replace(base, **kwargs)  # type: ignore[arg-type]

    raw = base.to_dict()
    with pytest.raises(ValueError, match="Unknown"):
        _ = PostTrainDataConfig.from_dict({**raw, "extra_key": 1})
    missing_raw = {k: v for k, v in raw.items() if k != "world_size"}
    with pytest.raises(ValueError, match="Missing required PostTrainDataConfig keys"):
        _ = PostTrainDataConfig.from_dict(missing_raw)
    with pytest.raises(TypeError, match="hf_source_shares must be a mapping"):
        _ = PostTrainDataConfig.from_dict({**raw, "hf_source_shares": []})
    with pytest.raises(TypeError, match="capability_panel_sha256 must be a mapping"):
        _ = PostTrainDataConfig.from_dict({**raw, "capability_panel_sha256": []})
    with pytest.raises(TypeError, match="domain key must be str"):
        _ = PostTrainDataConfig.from_dict({**raw, "hf_source_shares": cast("object", {1: {}})})
    with pytest.raises(TypeError, match="mapping of string -> float"):
        _ = PostTrainDataConfig.from_dict({**raw, "domain_shares": []})
    with pytest.raises(TypeError, match="numeric share"):
        _ = PostTrainDataConfig.from_dict({**raw, "domain_shares": {"chat": True}})
    with pytest.raises(TypeError, match="must be an integer"):
        _ = PostTrainDataConfig.from_dict({**raw, "world_size": True})
    with pytest.raises(TypeError, match="must be a number"):
        _ = PostTrainDataConfig.from_dict({**raw, "share_tolerance": False})
    with pytest.raises(TypeError, match="must be a string"):
        _ = PostTrainDataConfig.from_dict({**raw, "tokenizer_relpath": 123})

    bad_json = _write_json(tmp_path / "not_obj.json", [1, 2, 3])
    with pytest.raises(TypeError, match="must be a JSON object"):
        _ = load_data_config(bad_json)


def test_load_posttrain_config_variants_and_schema_errors(tmp_path: Path) -> None:  # noqa: PLR0915
    """`load_posttrain_config` validates aspect schemas, `steps` vs `scored_tokens`, null fields, and pilot bounds."""
    camp_path = _copy_checked_in_configs(tmp_path)

    # 1. Explicit `steps` (with `scored_tokens: null`), absolute aspect path, uppercase SHA, and null milestone.
    sft_p = tmp_path / "sft.json"
    sft_obj = cast("dict[str, object]", json.loads(sft_p.read_text(encoding="utf-8")))
    sft_obj["scored_tokens"] = None
    sft_obj["steps"] = 128
    _ = _write_json(sft_p, sft_obj)
    camp_obj = cast("dict[str, object]", json.loads(camp_path.read_text(encoding="utf-8")))
    camp_obj["sft_config"] = str(sft_p.resolve())
    camp_obj["parent_sha256"] = "A" * 64
    camp_obj["required_milestone"] = None
    _ = _write_json(camp_path, camp_obj)

    loaded = load_posttrain_config(camp_path)
    assert loaded.spec.sft_steps == 128
    assert loaded.spec.sft_scored_tokens is None
    assert loaded.spec.parent_sha256 == "a" * 64
    assert loaded.required_milestone is None

    # `parent_sha256: null` also succeeds.
    camp_obj["parent_sha256"] = None
    _ = _write_json(camp_path, camp_obj)
    assert load_posttrain_config(camp_path).spec.parent_sha256 is None

    # 2. `sft.json` rejects both `scored_tokens` + `steps` set, and rejects both null.
    _ = _write_json(sft_p, {**sft_obj, "scored_tokens": 65_536, "steps": 2})
    with pytest.raises(ValueError, match="either scored_tokens or steps, not both"):
        _ = load_posttrain_config(camp_path)
    _ = _write_json(sft_p, {**sft_obj, "scored_tokens": None, "steps": None})
    with pytest.raises(ValueError, match="must set scored_tokens or steps"):
        _ = load_posttrain_config(camp_path)
    _ = _write_json(sft_p, {**sft_obj, "scored_tokens": True, "steps": None})
    with pytest.raises(TypeError, match="integer or null"):
        _ = load_posttrain_config(camp_path)
    # Restore valid sft.json
    _ = _write_json(sft_p, {**sft_obj, "scored_tokens": None, "steps": 64})

    # 3. Missing/unknown keys across campaign/sft/pref/rl/eval and bad types.
    for fname, drop_key, err_pat in (
        ("campaign.json", "seed", "Missing required PostTrainCampaignConfig"),
        ("sft.json", "lr", "Missing required SftConfig"),
        ("pref.json", "lr", "Missing required PrefConfig"),
        ("rl.json", "lr", "Missing required RlConfig"),
        ("eval.json", "panel", "Missing required EvalConfig"),
    ):
        sub_dir = tmp_path / f"miss_{fname}"
        sub_camp = _copy_checked_in_configs(sub_dir)
        target = sub_dir / fname
        obj = cast("dict[str, object]", json.loads(target.read_text(encoding="utf-8")))
        del obj[drop_key]
        _ = _write_json(target, obj)
        with pytest.raises(ValueError, match=err_pat):
            _ = load_posttrain_config(sub_camp)

    # Unknown key in campaign & phase_budgets, non-dict phase_budgets, bad optional str/float.
    sub_dir = tmp_path / "bad_camp"
    sub_camp = _copy_checked_in_configs(sub_dir)
    c_raw = cast("dict[str, object]", json.loads(sub_camp.read_text(encoding="utf-8")))
    _ = _write_json(sub_camp, {**c_raw, "tier": "lite"})
    with pytest.raises(ValueError, match="Unknown"):
        _ = load_posttrain_config(sub_camp)
    _ = _write_json(sub_camp, {**c_raw, "phase_budgets": []})
    with pytest.raises(TypeError, match="phase_budgets must be a JSON object"):
        _ = load_posttrain_config(sub_camp)
    _ = _write_json(sub_camp, {**c_raw, "phase_budgets": {"sft": True}})
    with pytest.raises(TypeError, match="number or null"):
        _ = load_posttrain_config(sub_camp)
    _ = _write_json(sub_camp, {**c_raw, "parent_path": 123})
    with pytest.raises(TypeError, match="string or null"):
        _ = load_posttrain_config(sub_camp)
    _ = _write_json(sub_camp, {**c_raw, "stage": "bogus"})
    with pytest.raises(ValueError, match="stage"):
        _ = load_posttrain_config(sub_camp)

    # 4. `rl.json` pilot bounds.
    sub_rl = tmp_path / "bad_rl"
    sub_rl_camp = _copy_checked_in_configs(sub_rl)
    rl_p = sub_rl / "rl.json"
    rl_raw = cast("dict[str, object]", json.loads(rl_p.read_text(encoding="utf-8")))
    _ = _write_json(rl_p, {**rl_raw, "pilot_batches": 0})
    with pytest.raises(ValueError, match="pilot_batches"):
        _ = load_posttrain_config(sub_rl_camp)
    _ = _write_json(rl_p, {**rl_raw, "pilot_min_mixed_frac": 1.5})
    with pytest.raises(ValueError, match="pilot_min_mixed_frac"):
        _ = load_posttrain_config(sub_rl_camp)


def test_direct_spec_invariants_and_helpers() -> None:  # noqa: PLR0915
    """Direct `PostTrainSpec`, `nominal_sft_steps_for_scored_tokens`, GPU pricing, and ledger invariants."""
    assert nominal_sft_steps_for_scored_tokens(0, 65_536) == 0
    assert nominal_sft_steps_for_scored_tokens(33_554_432, 65_536) == 1_024
    with pytest.raises(ValueError, match="sft_scored_tokens"):
        _ = nominal_sft_steps_for_scored_tokens(-1, 65_536)
    with pytest.raises(ValueError, match="sft_batch_positions"):
        _ = nominal_sft_steps_for_scored_tokens(1_000, 0)

    assert normalize_budget_phase("calibrate") == "calibration"
    assert normalize_budget_phase("eval_locked") == "eval"
    assert normalize_budget_phase("long_extension") == "long_extension"
    assert single_gpu_spec("H100:4") == "H100"
    for gpu_name in ("B300", "B200", "H200", "H100", "A100-80GB", "A100", "L40S"):
        rate = gpu_hourly_rate_usd(gpu_name)
        assert math.isfinite(rate)
        assert rate > 0.0
    h100_rate = gpu_hourly_rate_usd("H100")
    assert gpu_hourly_rate_usd("H100:4") == pytest.approx(h100_rate)
    assert gpu_hourly_rate_usd("H100!") == pytest.approx(h100_rate)
    assert gpu_hourly_rate_usd("h100") == pytest.approx(h100_rate)
    assert (
        gpu_hourly_rate_usd("B300")
        >= gpu_hourly_rate_usd("B200")
        >= gpu_hourly_rate_usd("H200")
        >= h100_rate
        >= gpu_hourly_rate_usd("A100-80GB")
        >= gpu_hourly_rate_usd("L40S")
    )
    with pytest.raises(ValueError, match="Unsupported Modal GPU"):
        _ = gpu_hourly_rate_usd("TPUv9")

    assert segment_authorized_liability_usd(0, "H100!", 1) == pytest.approx(0.0)
    # A timeout is billed with its 30 s shutdown margin and its sandbox allowance.
    liability = segment_authorized_liability_usd(60, "H100:4", 4, sandbox_allowance_usd=0.1)
    assert liability == pytest.approx(90 * 4 * h100_rate / 3_600 + 0.1)
    assert affordable_timeout_seconds(liability + 1e-9, "H100:4", 4, sandbox_allowance_usd=0.1) == 60
    assert affordable_timeout_seconds(liability - 1e-3, "H100:4", 4, sandbox_allowance_usd=0.1) == 59
    assert affordable_timeout_seconds(0.0, "H100!", 1) == 0
    assert affordable_timeout_seconds(0.001, "H100!", 1) == 0
    assert affordable_timeout_seconds(1000.0, "H100!", 1, max_timeout_s=300) == 300

    base = PostTrainSpec()
    ext_run = _make_8k_ext_spec()
    ext_reuse = replace(ext_run, long_extension="reuse", extra_pretrain_tokens=0)
    pref_off = replace(base, pref_method="off", pref_pairs=0)
    assert pref_off.pref_steps == 0

    checks: list[tuple[str, dict[str, object], PostTrainSpec]] = [
        ("max_seq_len must be 2048, 4096, or 8192", {"max_seq_len": 1024}, base),
        ("stage='long_extension'", {"stage": "long_extension"}, base),
        ("extra_pretrain_tokens", {"extra_pretrain_tokens": 100}, ext_run),
        ("long_extension='run'", {"max_seq_len": 2048}, ext_run),
        ("long_extension='reuse'", {"extra_pretrain_tokens": 10}, ext_reuse),
        ("long_extension='reuse'", {"max_seq_len": 2048}, ext_reuse),
        ("long_extension='off'", {"extra_pretrain_tokens": 10}, base),
        ("sft_batch_positions", {"sft_batch_positions": 1000}, base),
        ("sft_steps", {"sft_steps": -1}, base),
        ("sft_scored_tokens", {"sft_scored_tokens": -1}, base),
        ("long_sft_fraction", {"long_sft_fraction": 1.5}, base),
        ("pref_method='off'", {"pref_pairs": 32}, pref_off),
        ("pref_slot_positions", {"pref_slot_positions": 4096}, base),
        ("pref_batch_pairs must be a positive multiple of world_size", {"pref_batch_pairs": 3}, base),
        ("pref_pairs", {"pref_pairs": 33}, base),
        ("group_size", {"group_size": 1}, base),
        ("2 \\* world_size", {"rl_prompts_per_batch": 6}, base),
        ("2 \\* world_size", {"gpu": "H100:16"}, base),
        ("rl_prompts must be divisible", {"rl_prompts": 10}, base),
        ("default_rl_action_tok_per_s", {"default_rl_action_tok_per_s": 0.0}, base),
        ("RL generation", {"rl_max_new_tokens": 0}, base),
        ("exceeds max_seq_len - 256", {"rl_max_new_tokens": 1900}, base),
        ("eval_max_new_tokens", {"eval_max_new_tokens": 0}, base),
        ("dev_eval_cases_per_domain", {"dev_eval_cases_per_domain": 0}, base),
        ("eval_public_examples", {"eval_public_examples": -1}, base),
        ("eval_after", {"stage": "eval", "eval_after": "dev"}, base),
        ("rl_kl_coeff", {"rl_kl_coeff": -0.1}, base),
        ("Learning rates", {"sft_lr": 0.0}, base),
        ("budget_ceiling_usd", {"budget_ceiling_usd": 0.0}, base),
        ("parent_sha256", {"parent_sha256": "deadbeef"}, base),
    ]
    for pattern, kwargs, target_spec in checks:
        with pytest.raises(ValueError, match=pattern):
            _ = replace(target_spec, **kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="rl_action_tok_per_s must be finite and positive"):
        _ = ThroughputRates(rl_action_tok_per_s=0.0)
    with pytest.raises(ValueError, match="rl_mean_gen_tokens"):
        _ = ThroughputRates(rl_mean_gen_tokens=0.0)
    with pytest.raises(ValueError, match=r"PhaseBudgets\.sft"):
        _ = PhaseBudgets(sft=-1.0)
    with pytest.raises(ValueError, match="Unknown budget phase"):
        _ = normalize_budget_phase("bogus")
    with pytest.raises(ValueError, match="BudgetLedger"):
        _ = BudgetLedger(spent_usd=-1.0)
    with pytest.raises(ValueError, match="spent_by_phase"):
        _ = BudgetLedger(spent_by_phase={"sft": -1.0})
    with pytest.raises(ValueError, match="running_by_phase"):
        _ = BudgetLedger(running_by_phase={"sft": -1.0})

    led = BudgetLedger(spent_by_phase={"sft": 3.0}, running_by_phase={"sft": 2.0}).with_build_receipt(0.25)
    assert led.total_committed_usd == pytest.approx(3.25)
    assert led.phase_running("sft") == pytest.approx(2.0)
    led_partial = led.commit_spend("sft", 1.0, release_running=0.5)
    assert led_partial.phase_running("sft") == pytest.approx(1.5)
    led_done = led_partial.commit_spend("sft", 0.5, release_running=2.0)
    assert led_done.phase_running("sft") == pytest.approx(0.0)
    with pytest.raises(ValueError, match="add_running delta"):
        _ = led.add_running("sft", -1.0)
    with pytest.raises(ValueError, match="commit_spend spend"):
        _ = led.commit_spend("sft", -1.0)
    with pytest.raises(ValueError, match="commit_spend release_running"):
        _ = led.commit_spend("sft", 1.0, release_running=-0.5)


def test_pricing_admission_and_affordable_rl_suggestion() -> None:  # noqa: PLR0914, PLR0915
    """Pricing reflects every stage/GPU/KL/DPO/eval variant, and admission suggests halving `rl_prompts`."""
    base = PostTrainSpec(
        sft_steps=1_024,
        sft_scored_tokens=33_554_432,
        pref_pairs=2_048,
        rl_prompts=1_024,
        group_size=4,
        budget_ceiling_usd=60.0,
        phase_budgets=PhaseBudgets(sft=40.0, pref=10.0, rl=15.0, eval=15.0, calibration=5.0),
    )
    # Exact pricing math with explicit ThroughputRates (gpu_usd_per_hour=3.6 => $0.001 / GPU-second).
    explicit_rates = ThroughputRates(
        long_ext_pos_per_s=10_000.0,
        short_sft_pos_per_s=4_000.0,
        long_sft_pos_per_s=1_000.0,
        pref_pos_per_s=2_000.0,
        rl_action_tok_per_s=500.0,
        eval_tok_per_s=250.0,
        gpu_usd_per_hour=3.6,
        rl_mean_gen_tokens=200.0,
    )
    est_explicit = estimate(base, explicit_rates)
    assert est_explicit.sft.usd == pytest.approx((base.sft_packed_positions / 4_000.0) * 0.001, rel=1e-9)
    assert est_explicit.pref.usd == pytest.approx((base.pref_positions / 2_000.0) * 0.001, rel=1e-9)
    assert est_explicit.rl.usd == pytest.approx(((base.rl_rollouts * 200.0) / 500.0) * 0.001, rel=1e-9)
    assert est_explicit.reserved_usd == pytest.approx(1.20 * est_explicit.expected_compute_usd, rel=1e-9)

    # Default rates obey relational scaling and 1.20x reserve invariants without pinning catalog literals.
    est = estimate(base)
    assert est.sft.usd > 0.0
    assert est.pref.usd > 0.0
    assert est.rl.usd > 0.0
    assert est.reserved_usd == pytest.approx(1.20 * est.expected_compute_usd, rel=1e-9)
    est_2x_sft = estimate(replace(base, sft_steps=base.sft_steps * 2, sft_scored_tokens=None))
    assert est_2x_sft.sft.usd == pytest.approx(2.0 * est.sft.usd, rel=1e-9)
    assert default_rates_for_spec(base).rl_action_tok_per_s == pytest.approx(base.default_rl_action_tok_per_s)
    assert admit(base).admitted

    # KL penalty, DPO reference scoring, B200 GPU, and 8K long_extension pricing.
    rl_only = replace(base, stage="rl")
    with_kl = replace(rl_only, rl_kl_coeff=0.01)
    assert estimate(with_kl).rl.usd == pytest.approx(1.15 * estimate(rl_only).rl.usd)
    assert estimate(rl_only).cpu_sandbox.usd > 0.0
    # DPO also runs the frozen reference, which adds a third to the cost of SimPO.
    assert estimate(replace(base, pref_method="dpo")).pref.usd == pytest.approx(4 / 3 * est.pref.usd)
    # At equal per-GPU throughput, cost follows the hourly rate and not the number of GPUs.
    b200 = estimate(replace(base, gpu="B200:2"))
    assert b200.sft.usd == pytest.approx(est.sft.usd * gpu_hourly_rate_usd("B200") / gpu_hourly_rate_usd("H100"))
    assert b200.sft.wall_hours == pytest.approx(2 * est.sft.wall_hours)
    ext_spec = _make_8k_ext_spec()
    ext_est = estimate(ext_spec)
    assert ext_est.extension.usd > 0.0
    assert ext_est.sft.usd > est.sft.usd
    assert ext_est.reserved_usd == pytest.approx(1.20 * ext_est.expected_compute_usd, rel=1e-9)
    ext_explicit = estimate(ext_spec, explicit_rates)
    assert ext_explicit.extension.usd == pytest.approx((ext_spec.extra_pretrain_tokens / 10_000.0) * 0.001, rel=1e-9)
    long_pos = ext_spec.sft_packed_positions * ext_spec.long_sft_fraction
    short_pos = ext_spec.sft_packed_positions - long_pos
    assert ext_explicit.sft.usd == pytest.approx((short_pos / 4_000.0 + long_pos / 1_000.0) * 0.001, rel=1e-9)
    assert admit(ext_spec).admitted
    assert estimate(replace(ext_spec, long_extension="reuse", extra_pretrain_tokens=0)).extension.usd == pytest.approx(
        0.0
    )

    # Over-budget RL-heavy plan suggests halving `rl_prompts` to an affordable admitted plan (including phase cap check)!
    rl_heavy_base = PostTrainSpec(
        stage="rl",
        rl_prompts=4_096,
        group_size=8,
        rl_prompts_per_batch=16,
        default_rl_action_tok_per_s=280.0,
        budget_ceiling_usd=500.0,
        phase_budgets=PhaseBudgets(rl=500.0),
    )
    rl_full_res = estimate(rl_heavy_base).reserved_usd
    rl_half_res = estimate(replace(rl_heavy_base, rl_prompts=2_048)).reserved_usd
    rl_heavy = replace(rl_heavy_base, budget_ceiling_usd=0.5 * (rl_half_res + rl_full_res))
    rej = admit(rl_heavy)
    assert not rej.admitted
    assert "Cost admission rejected" in rej.reason
    assert rej.suggested_spec is not None
    assert rej.suggested_spec.rl_prompts == 2_048
    assert admit(rej.suggested_spec).admitted

    # Tiny ceiling cannot be fixed by halving RL prompts -> suggested_spec is None.
    assert admit(replace(base, budget_ceiling_usd=5.0)).suggested_spec is None
    # Already at minimum `rl_prompts == rl_prompts_per_batch` -> suggested_spec is None.
    assert admit(replace(rl_heavy, rl_prompts=16, budget_ceiling_usd=0.01)).suggested_spec is None
    # Phase cap exceeded even after halving RL prompts -> suggested_spec is None.
    rej_phase = admit(
        replace(base, rl_prompts=128, budget_ceiling_usd=200.0, phase_budgets=PhaseBudgets(sft=1.0)),
        BudgetLedger(spent_by_phase={"sft": 50.0}),
    )
    assert not rej_phase.admitted
    assert "Phase 'sft' cost admission rejected" in rej_phase.reason
    assert rej_phase.suggested_spec is None


def test_explicit_calib_eval_pricing_and_rollout_length_repricing() -> None:  # noqa: PLR0914, PLR0915
    """Calibration and eval price per scheduled job, and measured RL gen length reprices RL accurately."""
    base = PostTrainSpec(
        sft_steps=1_024,
        sft_scored_tokens=33_554_432,
        pref_pairs=2_048,
        rl_prompts=1_024,
        group_size=4,
        budget_ceiling_usd=60.0,
    )
    full_est = estimate(base)
    cal_est = estimate(base, jobs=(ScheduledJob("calibrate", "calibration"),), include_cpu_build=False)
    one_dev_eval = estimate(base, jobs=(ScheduledJob("eval", "eval", eval_stage="sft"),), include_cpu_build=False)
    pref_eval = estimate(base, jobs=(ScheduledJob("eval", "eval", eval_stage="pref"),), include_cpu_build=False)
    assert full_est.calibration.usd == pytest.approx(cal_est.calibration.usd, rel=1e-9)
    assert full_est.eval.usd == pytest.approx(2.0 * one_dev_eval.eval.usd + pref_eval.eval.usd, rel=1e-9)

    no_pref_est = estimate(replace(base, pref_method="off", pref_pairs=0))
    assert no_pref_est.eval.usd == pytest.approx(2.0 * one_dev_eval.eval.usd, rel=1e-9)
    no_pref_locked = replace(base, pref_method="off", pref_pairs=0, eval_panel="locked")
    assert estimate(no_pref_locked).eval.usd == pytest.approx(
        no_pref_est.eval.usd + estimate(no_pref_locked, jobs=(ScheduledJob("eval_locked", "eval", eval_stage="rl"),)).eval.usd
    )

    cal_all = estimate(replace(base, stage="calibrate", calibrate_for="all"))
    cal_sft = estimate(replace(base, stage="calibrate", calibrate_for="sft"))
    assert cal_sft.calibration.usd < cal_all.calibration.usd
    assert cal_sft.cpu_sandbox.usd == pytest.approx(0.0)
    assert cal_all.cpu_sandbox.usd > 0.0
    for cf in ("pref", "rl", "eval"):
        assert estimate(replace(base, stage="calibrate", calibrate_for=cf)).calibration.usd > 0.0

    # Changing `rl_max_new_tokens` does NOT change eval pricing; changing `eval_max_new_tokens` DOES.
    ev_base = estimate(replace(base, stage="eval", rl_max_new_tokens=512))
    ev_rl_big = estimate(replace(base, stage="eval", rl_max_new_tokens=1536))
    ev_gen_small = estimate(replace(base, stage="eval", eval_max_new_tokens=512))
    assert ev_base.eval.usd == pytest.approx(ev_rl_big.eval.usd, rel=1e-9)
    assert ev_gen_small.eval.usd < ev_base.eval.usd

    # Measured rollout generation length scales RL GPU estimate linearly (2x tokens => 2x RL USD).
    est_256 = estimate(base, ThroughputRates(rl_action_tok_per_s=280.0, rl_mean_gen_tokens=256.0))
    est_512 = estimate(base, ThroughputRates(rl_action_tok_per_s=280.0, rl_mean_gen_tokens=512.0))
    assert est_256.rl.usd > 0.0
    assert est_512.rl.usd == pytest.approx(2.0 * est_256.rl.usd, rel=1e-9)

    # Standalone `ScheduledJob('eval', 'eval')` on a locked plan prices a dev screen, not locked eval.
    locked_192 = replace(base, sft_steps=192, sft_scored_tokens=None, eval_panel="locked", budget_ceiling_usd=30.0)
    dev_192 = replace(locked_192, eval_panel="dev")
    dev_screen_on_locked = estimate(locked_192, jobs=(ScheduledJob("eval", "eval"),), include_cpu_build=False)
    dev_screen_on_dev = estimate(dev_192, jobs=(ScheduledJob("eval", "eval"),), include_cpu_build=False)
    assert dev_screen_on_locked.expected_compute_usd == pytest.approx(
        dev_screen_on_dev.expected_compute_usd, rel=1e-9
    )
    locked_panel_est = estimate(locked_192, jobs=(ScheduledJob("eval_locked", "eval"),), include_cpu_build=False)
    assert locked_panel_est.expected_compute_usd > dev_screen_on_locked.expected_compute_usd
    assert locked_panel_est.cpu_sandbox.usd > dev_screen_on_locked.cpu_sandbox.usd > 0.0
    assert admit(locked_192).admitted

    # Eval wall-hour scaling invariants and cached baseline eval halving.
    ev_dev = replace(base, stage="eval", eval_panel="dev", eval_public_examples=128)
    ev_locked = replace(base, stage="eval", eval_panel="locked")
    dev_h = estimate(ev_dev).eval.wall_hours
    assert estimate(ev_locked).eval.wall_hours > dev_h > 0.0
    assert estimate(replace(ev_dev, dev_eval_cases_per_domain=64)).eval.wall_hours > dev_h
    assert estimate(replace(ev_dev, eval_public_examples=256)).eval.wall_hours > dev_h
    assert estimate(replace(ev_dev, max_seq_len=8192)).eval.wall_hours > dev_h
    r_slow = ThroughputRates(eval_tok_per_s=200.0)
    r_fast = ThroughputRates(eval_tok_per_s=400.0)
    assert estimate(ev_dev, r_slow).eval.wall_hours > estimate(ev_dev, r_fast).eval.wall_hours
    ev_dev_short = replace(ev_dev, eval_max_new_tokens=512)
    gen_delta_slow = estimate(ev_dev, r_slow).eval.wall_hours - estimate(ev_dev_short, r_slow).eval.wall_hours
    gen_delta_fast = estimate(ev_dev, r_fast).eval.wall_hours - estimate(ev_dev_short, r_fast).eval.wall_hours
    assert gen_delta_slow > 0.0
    assert gen_delta_fast == pytest.approx(0.5 * gen_delta_slow, rel=1e-9)

    ev_zero_pub = replace(base, stage="eval", eval_public_examples=0)
    assert estimate(ev_zero_pub, eval_baseline_cached=True).eval.usd == pytest.approx(
        estimate(ev_zero_pub, eval_baseline_cached=False).eval.usd * 0.5, rel=1e-9
    )

    for mode in ("sft", "pref", "rl", "eval"):
        assert calibration_probes_for_mode(mode, has_pref=True, has_rl=True) == frozenset({mode})
    assert calibration_probes_for_mode("pref", has_pref=False, has_rl=True) == frozenset()
    assert calibration_probes_for_mode("all", has_pref=True, has_rl=True) == frozenset({"sft", "pref", "rl", "eval"})
    assert calibration_probes_for_mode("all", has_pref=False, has_rl=False) == frozenset({"sft", "eval"})

    # A cached baseline report is reusable only for exactly the same evaluation.
    assert eval_baseline_cache_version("rl") != eval_baseline_cache_version("pref")
    assert eval_baseline_cache_version("pref") == eval_baseline_cache_version("sft")
    cache_index = partial(
        eval_baseline_cache_index_relpath,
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
    paths = (
        cache_index(),
        cache_index(baseline_sha256="b" * 64),
        cache_index(eval_panel="locked"),
        cache_index(eval_stage="rl"),
        cache_index(cases_per_domain=64),
        cache_index(grounded_cases=64),
        cache_index(eval_max_new_tokens=512),
        cache_index(max_seq_len=8192),
        cache_index(seed=43),
        cache_index(public_eval_max_examples=64),
    )
    assert len(set(paths)) == len(paths)

    cal_pref_zero = replace(base, stage="calibrate", calibrate_for="pref", pref_method="simpo", pref_pairs=0)
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = estimate(cal_pref_zero)
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = admit(replace(base, stage="calibrate", calibrate_for="pref", pref_method="off", pref_pairs=0))


def test_rl_recipe_change_invalidates_pilot_and_rl_resume_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from aro.train import posttrain_config  # noqa: PLC0415

    pilot = PostTrainSpec(stage="rl_pilot")
    pilot_sha = pilot.canonical_sha256()
    rl_sha = pilot.phase_canonical_sha256("rl")
    pref_sha = pilot.phase_canonical_sha256("pref")
    monkeypatch.setattr(posttrain_config, "RL_RECIPE_VERSION", "future")
    assert pilot.canonical_sha256() != pilot_sha
    assert pilot.phase_canonical_sha256("rl") != rl_sha
    assert pilot.phase_canonical_sha256("pref") == pref_sha


def test_per_phase_budgets_job_planning_and_lineage_hashes() -> None:
    """Per-phase budgets isolate stages, job planning skips zero-sized work, and lineage hashes scope cleanly."""
    sft_only = PostTrainSpec(
        stage="sft",
        sft_steps=1_024,
        sft_scored_tokens=33_554_432,
        budget_ceiling_usd=60.0,
        phase_budgets=PhaseBudgets(sft=40.0),
    )
    assert [j.kind for j in planned_jobs(sft_only)] == ["sft"]
    est_sft = estimate(sft_only)
    assert set(est_sft.phase_usd) == {"sft"}
    assert admit(sft_only).admitted

    # Prior spend in unrelated phase (`rl`) does not consume `sft` phase cap, while spend in `sft` does.
    led_rl = BudgetLedger(spent_by_phase={"rl": 30.0})
    sft_iso = PostTrainSpec(
        stage="sft", sft_steps=256, sft_scored_tokens=None, budget_ceiling_usd=100.0, phase_budgets=PhaseBudgets(sft=10.0)
    )
    assert admit(sft_iso, led_rl).admitted
    led_sft = led_rl.add_running("sft", 2.0).commit_spend("sft", 2.5, release_running=2.0)
    assert not admit(sft_iso, led_sft).admitted

    # Phase-scoped lineage hashes are invariant to budgets/unrelated phases and sensitive to own hyperparams + parent SHA.
    p_base = PostTrainSpec(parent_path="runs/base.pt", parent_sha256="a" * 64, budget_ceiling_usd=60.0)
    p_other = replace(
        p_base,
        budget_ceiling_usd=200.0,
        phase_budgets=PhaseBudgets(sft=90.0),
        pref_method="dpo",
        pref_pairs=512,
        rl_prompts=256,
        eval_panel="locked",
        dev_eval_cases_per_domain=64,
        eval_max_new_tokens=512,
        eval_after="dev",
        calibrate_for="sft",
    )
    assert p_base.phase_canonical_sha256("sft") == p_other.phase_canonical_sha256("sft")
    assert (
        p_base.canonical_sha256()
        == replace(
            p_base,
            stage="rl",
            resume_from="runs/b.pt",
            budget_ceiling_usd=200.0,
            phase_budgets=PhaseBudgets(sft=90.0),
        ).canonical_sha256()
    )
    assert p_base.canonical_sha256() != replace(p_base, sft_fp8="safe").canonical_sha256()
    assert p_base.phase_canonical_sha256("sft") != replace(p_base, sft_fp8="safe").phase_canonical_sha256("sft")
    assert p_base.phase_canonical_sha256("pref", effective_parent_sha="b" * 64) != p_base.phase_canonical_sha256("pref")
    for stage in ("pref", "calibrate"):
        assert p_base.phase_canonical_sha256(stage) != replace(
            p_base, pref_slot_positions=p_base.pref_slot_positions // 2,
        ).phase_canonical_sha256(stage)

    phases = ("sft", "pref", "rl", "eval", "calibrate", "long_extension")
    assert len({p_base.phase_canonical_sha256(st) for st in phases}) == len(phases)
    for st in phases:
        p = (
            replace(_make_8k_ext_spec(), stage="long_extension", eval_after="locked")
            if st == "long_extension"
            else replace(p_base, stage=st, eval_after="locked" if st in {"sft", "pref", "rl"} else "off")
        )
        jobs = planned_jobs(p)
        assert jobs[0].kind == st
        if st in {"sft", "pref", "rl", "long_extension"}:
            assert jobs[-1].kind == "eval_locked"

    zero_plan = PostTrainSpec(stage="all", sft_steps=0, sft_scored_tokens=0, pref_method="off", pref_pairs=0, rl_prompts=0)
    assert planned_jobs(zero_plan) == ()
    assert planned_jobs(replace(zero_plan, stage="rl")) == ()
    assert estimate(zero_plan, jobs=planned_jobs(zero_plan), include_cpu_build=False).expected_compute_usd == pytest.approx(0.0)


def test_long_extension_resolves_c8_and_parent_contract() -> None:  # noqa: PLR0915
    """`resolve_long_extension_spec` resolves `c8` (never `c6`), custom token budgets, partial resume, and parent contract."""
    plan = _make_8k_ext_spec()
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
    ext_spec = resolve_long_extension_spec(
        plan,
        run_name="aro717_pt_ext",
        resume_training_config=completed_ext.to_payload(),
    )
    assert ext_spec.corpus_phase == "long_extension"
    assert ext_spec.seq_len == 8192
    assert ext_spec.target_steps == 164_000
    assert ext_spec.expected_parent_step == 160_000
    assert ext_spec.expected_parent_phase == "extension"
    assert ext_spec.reset_data_cursor is True
    assert ext_spec.model_cfg["num_channels"] == 8
    assert ext_spec.model_cfg["max_seq_len"] == 8192
    assert ext_spec.peak_lr == pytest.approx(0.008)

    # Custom `extra_pretrain_tokens` builds a custom schedule.
    custom_plan = replace(plan, extra_pretrain_tokens=500 * DEFAULT_LONG_EXT_GLOBAL_BATCH)
    custom_spec = resolve_long_extension_spec(
        custom_plan, run_name="custom_ext", resume_training_config=completed_ext.to_payload()
    )
    assert custom_spec.target_steps == 160_500
    assert custom_spec.segment_steps == 500

    # Partial `long_extension` resume preserves data cursor.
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
    assert resumed_le.reset_data_cursor is False

    # Error branches of `resolve_long_extension_spec`.
    with pytest.raises(ValueError, match="real saved training_config"):
        _ = resolve_long_extension_spec(plan, run_name="need_cfg", resume_training_config=None)
    with pytest.raises(ValueError, match="incomplete"):
        _ = resolve_long_extension_spec(
            plan, run_name="incomp", resume_training_config=completed_ext.to_payload(), resume_step=10
        )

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

    big_batch_payload = completed_ext.to_payload()
    big_batch_payload["grad_accum_steps"] = int(str(big_batch_payload["grad_accum_steps"])) * 3
    with pytest.raises(ValueError, match="must be divisible by inherited"):
        _ = resolve_long_extension_spec(
            replace(plan, extra_pretrain_tokens=DEFAULT_LONG_EXT_GLOBAL_BATCH),
            run_name="bad_batch",
            resume_training_config=big_batch_payload,
        )

    # `validate_v5_c8_parent_contract` including JSON-loaded list fields and milestone/lineage checks.
    json_model_cfg = cast("dict[str, object]", json.loads(json.dumps(ext_spec.model_cfg)))
    validate_v5_c8_parent_contract(
        json_model_cfg,
        num_params=EXPECTED_717M_C8_PARAMS,
        expected_max_seq_len=8192,
        parent_summary={
            "corpus_manifest_hash": "a" * 64,
            "tokenizer_hash": "b" * 64,
            "phase": "extension",
            "tokens_seen": 21_000_000_000,
        },
        expected_corpus_manifest_hash="a" * 64,
        expected_tokenizer_sha256="b" * 64,
        required_milestone="21b",
    )
    validate_v5_c8_parent_contract(
        json_model_cfg,
        num_params=EXPECTED_717M_C8_PARAMS,
        expected_max_seq_len=8192,
        parent_summary={"phase": "long_extension", "tokens_seen": 500_000_000},
        required_milestone="long_extension",
    )
    validate_v5_c8_parent_contract(
        json_model_cfg,
        num_params=EXPECTED_717M_C8_PARAMS,
        parent_summary={"phase": "extension", "tokens_seen": 21_000_000_000},
        required_milestone=None,
    )
    with pytest.raises(ValueError, match="Expected 717923913"):
        validate_v5_c8_parent_contract(ext_spec.model_cfg, num_params=150_000_000)
    bad_pow_cfg = {**ext_spec.model_cfg, "readout_log2_power": 6}
    with pytest.raises(ValueError, match="readout_log2_power"):
        validate_v5_c8_parent_contract(bad_pow_cfg, num_params=EXPECTED_717M_C8_PARAMS)
    with pytest.raises(ValueError, match="max_seq_len"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg, num_params=EXPECTED_717M_C8_PARAMS, expected_max_seq_len=2048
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
    with pytest.raises(ValueError, match="long_extension='reuse'"):
        validate_v5_c8_parent_contract(
            ext_spec.model_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            parent_summary={"phase": "main", "tokens_seen": 0},
            required_milestone="long_extension",
        )


def test_targeted_preference_campaign() -> None:
    """The separate preference job pins the frozen v5 SFT parent and requests the full release."""
    cfg = load_posttrain_config(DEFAULT_CAMPAIGN_CONFIG_PATH.with_name("campaign_pref.json"))
    assert cfg.spec.stage == "pref"
    assert cfg.spec.pref_method == "simpo"
    assert cfg.spec.pref_steps == 64
    assert cfg.spec.world_size == cfg.data_config.world_size == 1
    assert cfg.spec.compact_simpo
    assert cfg.spec.pref_positions == 64 * (30 * 384 + 2 * 2048)
    assert replace(cfg.spec, pref_method="dpo").pref_positions == 2048 * 2048
    assert cfg.data_config.sft_scored_tokens == 0
    with pytest.raises(ValueError, match="zero SFT tokens"):
        _ = replace(cfg.data_config, sft_scored_tokens=1)
    assert cfg.data_config.targeted_preferences
    assert cfg.data_config.targeted_preference_version == 3
    assert cfg.spec.pref_lr == pytest.approx(5.0e-7)
    with pytest.raises(ValueError, match="fresh build"):
        _ = replace(cfg.data_config, targeted_preference_version=2)
    assert cfg.data_config.preference_parent_build_id == "pt_cd2_v5"
    assert cfg.data_config.preference_parent_manifest_sha256 == "dba370e3540f6197db5d2f201b15b9491339d6a48a5ce51431c5e1660ca871df"
    with pytest.raises(ValueError, match="exactly 2048 pairs"):
        _ = replace(cfg.data_config, pref_pairs=1024)
    for bad in ("", "..", "/root/x", "../x"):
        with pytest.raises(ValueError, match="pinned SFT parent"):
            _ = replace(cfg.data_config, preference_parent_build_id=bad)
    with pytest.raises(ValueError, match="pinned SFT parent"):
        _ = replace(cfg.data_config, preference_parent_manifest_sha256=None)
    other = replace(cfg.data_config, preference_parent_manifest_sha256="a" * 64)
    assert cfg.data_config.canonical_sha256() != other.canonical_sha256()
    assert cfg.spec.build_id == "pt_cd2_v5_pref_v3"
    legacy = cfg.data_config.to_dict()
    del legacy["targeted_preference_version"]
    with pytest.raises(ValueError, match="fresh build"):
        _ = PostTrainDataConfig.from_dict(legacy)
    pref = estimate(cfg.spec, jobs=(ScheduledJob("eval", "eval", eval_stage="pref"),))
    sft = estimate(cfg.spec, jobs=(ScheduledJob("eval", "eval", eval_stage="sft"),))
    assert pref.eval.wall_hours > sft.eval.wall_hours
    assert pref.cpu_sandbox.usd > sft.cpu_sandbox.usd
    assert cfg.spec.targeted_preferences
    assert cfg.spec.pref_pairs == cfg.data_config.pref_pairs == 2048
    assert cfg.spec.parent_sha256 == "f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643"
    assert [j.kind for j in planned_jobs(cfg.spec, include_calibrate=False)] == ["pref", "eval"]
