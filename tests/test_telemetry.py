"""Comprehensive tests for `aro.telemetry` and Phase 3+ observability instrumentation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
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
from aro.nn_utils import PerPointRMSAdamW, backward_loss, seed_all, step_optimizer
from aro.qualify import measure_matched_fp64_sim_diagnostic
from aro.telemetry import (
    TELEMETRY_SCHEMA_VERSION,
    CounterAccounting,
    DeviceGradAttributionTracker,
    ProbeIdentity,
    RunTelemetryRecord,
    WarningCheckInputs,
    build_bpb_accounting,
    classify_param_fine_group,
    classify_param_layer_branch,
    classify_param_module,
    classify_scalar_ffn_submodule,
    compute_adamw_wd_survival,
    compute_grad_cosine_from_norms,
    compute_grad_inner_and_cosine,
    compute_module_grad_norms,
    decompose_embedding_step,
    decompose_param_step,
    evaluate_diagnostic_warnings,
    exact_target_utf8_bytes,
    hash_token_ids,
    load_telemetry_record,
    make_observable_slot,
    reconcile_counters_dict,
    reconcile_telemetry_lineage,
    recover_completed_telemetry_records,
    recover_telemetry_records,
    run_with_preserved_rng_and_mode,
    uncapped_ppl,
    utc_now_iso,
    validate_telemetry_record,
    write_telemetry_atomic,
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
    from pathlib import Path

_SHA_A = "a" * 64
_SHA_B = "b" * 64
_SHA_C = "c" * 64


def _valid_record(
    *,
    run_name: str = "run_a",
    attempt_id: str = "att_1",
    run_kind: str = "train",
    is_diagnostic_repro: bool = False,
    predecessor: tuple[str, int, int] | None = None,
) -> dict[str, object]:
    now = utc_now_iso()
    pred_id, pred_steps, pred_clips = (None, 0, 0) if predecessor is None else predecessor
    probe = ProbeIdentity(
        probe_name="dev_probe",
        probe_token_ids_sha256=hash_token_ids([1, 2, 3]),
        mask_rule="causal",
        position_selection="all",
        tokenizer_sha256=_SHA_A,
        panel_sha256=_SHA_B,
        frequency_bucket_def="frozen_256_vs_complement",
        model_mode="eval",
        precision="fp32",
        transform_seed=42,
        attribution_condition="witness_on",
    )
    counters = (
        None
        if run_kind == "eval"
        else asdict(
            CounterAccounting(
                phase="stable",
                interval_steps=50,
                interval_clips=2,
                segment_steps=100,
                segment_clips=4,
                cumulative_steps=pred_steps + 100,
                cumulative_clips=pred_clips + 4,
                predecessor_run_id=pred_id,
                predecessor_cumulative_steps=pred_steps,
                predecessor_cumulative_clips=pred_clips,
                fork_ancestry=("root",) if pred_id else (),
            )
        )
    )
    bpb = asdict(build_bpb_accounting(200.0, 100, scored_utf8_bytes=350, num_docs=4))
    sim_val = {
        "rotation_error": 1e-6,
        "reflection_error": 2e-6,
        "translation_error": 3e-6,
        "scale_error": 1e-6,
        "joint_error": 2e-6,
        "ortho_matrix_error": 1e-7,
        "max_error": 3e-6,
    }
    rec = RunTelemetryRecord(
        schema_version=TELEMETRY_SCHEMA_VERSION,
        run_name=run_name,
        attempt_id=attempt_id,
        is_diagnostic_repro=is_diagnostic_repro,
        model_kind="aro",
        run_kind="eval" if run_kind == "eval" else "train",
        status="completed",
        created_utc=now,
        updated_utc=now,
        checkpoint_sha256=_SHA_A,
        parent_checkpoint_sha256=_SHA_B if pred_id else None,
        config_sha256=_SHA_C,
        probe_identities={"dev": asdict(probe)},
        counters=counters,
        bpb_accounting={"dev": bpb},
        observables={
            "sim_invariance": make_observable_slot("applicable", sim_val),
            "recursive_gate": make_observable_slot("inapplicable", None, reason="flat_model"),
        },
        warnings=(),
        instrumentation_overhead_s=0.12,
    )
    return rec.to_dict()


def _invalid_header_record() -> dict[str, object]:
    return {
        "schema_version": "bad",
        "run_name": "",
        "attempt_id": " ",
        "created_utc": "",
        "updated_utc": "",
        "config_sha256": "?",
        "checkpoint_sha256": "bad",
        "parent_checkpoint_sha256": "bad_parent",
        "is_diagnostic_repro": "no",
        "model_kind": "other",
        "run_kind": "invalid_kind",
        "status": "unknown",
        "instrumentation_overhead_s": -1.0,
        "counters": "not_dict",
        "bpb_accounting": "not_dict",
        "observables": "not_dict",
        "probe_identities": "not_dict",
        "warnings": "not_list",
    }


def test_bpb_accounting_ppl_hashing_and_slots() -> None:
    assert hash_token_ids(torch.tensor([[1, 2], [3, 4]])) != hash_token_ids([1, 2, 3, 4])
    assert math.isinf(uncapped_ppl(float("nan")))
    assert math.isinf(uncapped_ppl(1000.0))
    assert math.isclose(uncapped_ppl(2.0), math.exp(2.0))

    exact = build_bpb_accounting(10.0, 4, scored_utf8_bytes=12, num_docs=1)
    assert exact.bpb_kind == "exact_target_bytes"
    assert exact.bpb is not None
    assert math.isclose(exact.bpb, 10.0 / (math.log(2.0) * 12.0))

    est = build_bpb_accounting(10.0, 4, split_ratio=(100, 300))
    assert est.bpb_kind == "split_ratio_estimate"
    assert est.scored_utf8_bytes is None
    assert est.bpb is not None

    inapp = build_bpb_accounting(10.0, 4)
    assert inapp.bpb_kind == "inapplicable"
    assert inapp.bpb is None

    with pytest.raises(ValueError, match="scored_targets"):
        _ = build_bpb_accounting(1.0, 0)
    with pytest.raises(ValueError, match="sum_nll"):
        _ = build_bpb_accounting(-1.0, 2)
    with pytest.raises(ValueError, match="scored_utf8_bytes"):
        _ = build_bpb_accounting(1.0, 2, scored_utf8_bytes=0)
    with pytest.raises(ValueError, match="split_tokens"):
        _ = build_bpb_accounting(1.0, 2, split_ratio=(0, 10))

    assert exact_target_utf8_bytes([0, 2], (1, 2, 3)) == 4
    assert exact_target_utf8_bytes(torch.tensor([1, 2]), (1, 2, 3)) == 5
    with pytest.raises(ValueError, match="out of range"):
        _ = exact_target_utf8_bytes([5], (1, 2))

    with pytest.raises(ValueError, match="non-None"):
        _ = make_observable_slot("applicable", None)
    with pytest.raises(ValueError, match="value=None"):
        _ = make_observable_slot("missing", 1.0)


def test_validation_headers_counters_bpb_and_sim() -> None:
    rec = _valid_record()
    assert validate_telemetry_record(rec) == ()

    eval_rec = _valid_record(run_name="eval_a", attempt_id="att_e", run_kind="eval")
    assert validate_telemetry_record(eval_rec) == ()
    assert any("counters=None" in e for e in validate_telemetry_record(dict(eval_rec, counters={"phase": "eval"})))
    assert any("non-empty probe_identities" in e for e in validate_telemetry_record(dict(eval_rec, probe_identities={})))
    assert any("must be a dict" in e for e in validate_telemetry_record(dict(eval_rec, probe_identities={"k": "bad"})))
    assert any("checkpoint_sha256" in e for e in validate_telemetry_record(dict(eval_rec, checkpoint_sha256=None)))
    assert any("config_sha256" in e for e in validate_telemetry_record(dict(eval_rec, config_sha256=None)))
    fail_unverified_cfg = dict(eval_rec, status="infrastructure_failure", checkpoint_sha256=None, config_sha256=None)
    assert validate_telemetry_record(fail_unverified_cfg) == ()
    assert any("config_sha256" in e for e in validate_telemetry_record(dict(fail_unverified_cfg, config_sha256="bad")))
    assert any(
        "non-finite float" in e
        for e in validate_telemetry_record(
            dict(eval_rec, observables={"nested": make_observable_slot("applicable", {"xs": [1.0, float("nan")]})})
        )
    )

    errs = validate_telemetry_record(_invalid_header_record())
    assert any("run_kind invalid" in e for e in errs)
    assert any("parent_checkpoint_sha256" in e for e in errs)
    assert len(errs) >= 15

    assert len(reconcile_counters_dict({"phase": "bad", "interval_steps": -1})) >= 2
    bad_c = {
        "phase": "stable",
        "interval_steps": 120,
        "interval_clips": 130,
        "segment_steps": 100,
        "segment_clips": 110,
        "cumulative_steps": 999,
        "cumulative_clips": 888,
        "predecessor_run_id": "",
        "predecessor_cumulative_steps": 10,
        "predecessor_cumulative_clips": 5,
    }
    assert len(reconcile_counters_dict(bad_c)) >= 6
    assert any("predecessor_run_id" in e for e in reconcile_counters_dict(dict(bad_c, predecessor_run_id=None)))


def test_validation_bpb_and_sim_edge_cases() -> None:
    rec = _valid_record()
    bpb_bad = dict(
        rec,
        bpb_accounting={
            "not_dict": "x",
            "bad_kind": {"bpb_kind": "oops"},
            "bad_tgts": {"bpb_kind": "inapplicable", "scored_targets": 0, "sum_nll": 1.0, "mean_nll": 1.0, "ppl": 2.7},
            "bad_sum": {"bpb_kind": "inapplicable", "scored_targets": 2, "sum_nll": -1.0, "mean_nll": 1.0, "ppl": 2.7},
            "bad_mean": {"bpb_kind": "inapplicable", "scored_targets": 2, "sum_nll": 2.0, "mean_nll": "nan", "ppl": 2.7},
            "mismatch": {
                "bpb_kind": "inapplicable",
                "scored_targets": 2,
                "sum_nll": 2.0,
                "mean_nll": 2.0,
                "ppl": 1.0,
                "bpb": 0.5,
            },
            "exact_nobytes": {
                "bpb_kind": "exact_target_bytes",
                "scored_targets": 2,
                "sum_nll": 2.0,
                "mean_nll": 1.0,
                "ppl": math.exp(1.0),
                "scored_utf8_bytes": 0,
                "bpb": 1.0,
            },
            "exact_nobpb": {
                "bpb_kind": "exact_target_bytes",
                "scored_targets": 2,
                "sum_nll": 2.0,
                "mean_nll": 1.0,
                "ppl": math.exp(1.0),
                "scored_utf8_bytes": 4,
                "bpb": None,
            },
            "exact_badbpb": {
                "bpb_kind": "exact_target_bytes",
                "scored_targets": 2,
                "sum_nll": 2.0,
                "mean_nll": 1.0,
                "ppl": math.exp(1.0),
                "scored_utf8_bytes": 4,
                "bpb": 99.0,
            },
            "est_badbpb": {
                "bpb_kind": "split_ratio_estimate",
                "scored_targets": 2,
                "sum_nll": 2.0,
                "mean_nll": 1.0,
                "ppl": math.exp(1.0),
                "bpb": -0.5,
            },
            "est_ok": asdict(build_bpb_accounting(2.0, 2, split_ratio=(10, 30))),
            "inapp_ok": asdict(build_bpb_accounting(2.0, 2)),
        },
    )
    assert len(validate_telemetry_record(bpb_bad)) >= 11

    obs_bad = dict(
        rec,
        observables={
            "not_dict": 1,
            "bad_status": {"status": "weird", "value": None},
            "app_none": {"status": "applicable", "value": None},
            "miss_val": {"status": "missing", "value": 123},
            "sim_invariance": {"status": "applicable", "value": "not_dict"},
        },
    )
    assert len(validate_telemetry_record(obs_bad)) >= 5
    sim_bad = dict(
        rec,
        observables={
            "sim_invariance": {
                "status": "applicable",
                "value": {
                    "rotation_error": 1e-6,
                    "reflection_error": 1e-6,
                    "translation_error": 5e-6,
                    "scale_error": 1e-6,
                    "joint_error": 1e-6,
                    "ortho_matrix_error": -1.0,
                    "max_error": 1e-6,
                },
            }
        },
    )
    sim_errs = validate_telemetry_record(sim_bad)
    assert any("ortho_matrix_error" in e for e in sim_errs)
    assert any("max_error != max" in e for e in sim_errs)

    unhashable_and_overflow = dict(
        rec,
        status=[],
        model_kind=[],
        run_kind=[],
        instrumentation_overhead_s=10**400,
        bpb_accounting={
            "huge_targets": {
                "bpb_kind": "exact_target_bytes",
                "scored_targets": 10**400,
                "scored_utf8_bytes": 10,
                "sum_nll": 2.0,
                "mean_nll": 0.0,
                "ppl": 1.0,
                "bpb": 0.2,
            },
            "huge_bytes": {
                "bpb_kind": "exact_target_bytes",
                "scored_targets": 2,
                "scored_utf8_bytes": 10**400,
                "sum_nll": 2.0,
                "mean_nll": 1.0,
                "ppl": math.exp(1.0),
                "bpb": 0.0,
            },
        },
    )
    uo_errs = validate_telemetry_record(unhashable_and_overflow)
    assert any("status invalid" in e for e in uo_errs)
    assert any("model_kind invalid" in e for e in uo_errs)
    assert any("run_kind invalid" in e for e in uo_errs)
    assert any("instrumentation_overhead_s" in e for e in uo_errs)
    assert any("huge_targets" in e for e in uo_errs)
    assert any("huge_bytes" in e for e in uo_errs)


def test_atomic_persistence_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = _valid_record()
    bad_hdr = _invalid_header_record()
    commits: list[int] = []
    out_dir = tmp_path / "telemetry"
    assert recover_completed_telemetry_records(out_dir) == ([], [])

    p1 = out_dir / "r1.json"
    sha = write_telemetry_atomic(p1, rec, commit_fn=lambda: commits.append(1))
    assert len(sha) == 64
    assert commits == [1]
    assert load_telemetry_record(p1)["run_name"] == "run_a"

    with pytest.raises(FileExistsError):
        _ = write_telemetry_atomic(p1, rec)
    assert len(write_telemetry_atomic(p1, rec, overwrite=True)) == 64

    fail_rec = dict(_valid_record(run_name="run_fail_num", attempt_id="att_fn", run_kind="eval"), status="numerical_failure")
    _ = write_telemetry_atomic(out_dir / "r_fail_num.json", fail_rec)

    with pytest.raises(ValueError, match="Invalid telemetry"):
        _ = write_telemetry_atomic(out_dir / "bad.json", bad_hdr)

    def _boom(_src: Path, _dst: Path) -> None:
        raise OSError("simulated disk interruption")

    monkeypatch.setattr("os.link", _boom)
    with pytest.raises(OSError, match="simulated disk interruption"):
        _ = write_telemetry_atomic(out_dir / "r_fail.json", rec)
    assert list(out_dir.glob("*.tmp")) == []
    monkeypatch.undo()

    _ = (out_dir / "corrupt.json").write_text("{bad", encoding="utf-8")
    _ = (out_dir / "list.json").write_text("[1,2,3]", encoding="utf-8")
    _ = (out_dir / "invalid_schema.json").write_text(json.dumps(bad_hdr), encoding="utf-8")
    _ = (out_dir / ".leftover.tmp").write_text("partial", encoding="utf-8")

    comp, failed, corrupt = recover_telemetry_records(out_dir)
    assert len(comp) == 1
    assert len(failed) == 1
    assert len(corrupt) == 3

    recovered, rec_errs = recover_completed_telemetry_records(out_dir)
    assert len(recovered) == 1
    assert len(rec_errs) == 4


def test_lineage_reconciliation() -> None:
    rec = _valid_record()
    bad_hdr = _invalid_header_record()
    eval_rec = _valid_record(run_name="eval_a", attempt_id="att_e", run_kind="eval")
    seg2_ok = _valid_record(run_name="run_b", attempt_id="att_2", predecessor=("run_a", 100, 4))
    seg2_bad = _valid_record(run_name="run_c", attempt_id="att_3", predecessor=("run_a", 99, 3))
    seg_pred_eval = _valid_record(run_name="run_d", attempt_id="att_4", predecessor=("eval_a", 0, 0))
    seg_missing_pred = _valid_record(run_name="run_e", attempt_id="att_5", predecessor=("ghost_run", 10, 1))
    seg_ext_pred = _valid_record(run_name="run_f", attempt_id="att_6", predecessor=("ext_root", 10, 1))
    dup_run = _valid_record(run_name="run_a", attempt_id="att_dup_run")
    diag = _valid_record(run_name="run_a_diag", attempt_id="att_diag", is_diagnostic_repro=True)
    dup = _valid_record(run_name="run_dup", attempt_id="att_1")
    prim, diags, lin_errs = reconcile_telemetry_lineage(
        [rec, seg2_ok, seg2_bad, seg_pred_eval, seg_missing_pred, seg_ext_pred, dup_run, diag, dup, eval_rec, bad_hdr],
        external_predecessors=frozenset({"ext_root"}),
    )
    assert len(prim) == 7
    assert len(diags) == 1
    assert any("duplicate attempt_id" in e for e in lin_errs)
    assert any("duplicate primary run_name" in e for e in lin_errs)
    assert any("missing predecessor_run_id 'ghost_run'" in e for e in lin_errs)
    assert not any("ext_root" in e for e in lin_errs)
    assert any("predecessor_cumulative_steps" in e for e in lin_errs)
    assert any("predecessor_cumulative_clips" in e for e in lin_errs)
    assert any("has no counters" in e for e in lin_errs)


def test_warnings_and_grad_diagnostics() -> None:
    assert evaluate_diagnostic_warnings(WarningCheckInputs(interval_steps=10, interval_clips=10)) == ()
    warns = evaluate_diagnostic_warnings(
        WarningCheckInputs(
            interval_steps=100,
            interval_clips=10,
            sim_max_err=6e-5,
            frame_sigma_min=0.01,
            scale_norm_sigma_min=0.001,
            radial_update_frac=0.80,
            signed_radial_delta_frac=-0.25,
            final_layer_rel_displacement=1.1,
            loss_grad_ratio=20.0,
            backbone_grad_cosine=-0.4,
            step0_upgrade_delta_nll=0.1,
            answerable_eff_gate=0.002,
        )
    )
    assert len(warns) == 11

    aro_full = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            use_witness=True,
            use_recursive_mediator=True,
            scalar_dim=8,
        )
    )
    aro_buckets = {n: classify_param_module(n) for n, _ in aro_full.named_parameters()}
    assert "other" not in aro_buckets.values()
    assert aro_buckets["layers.0.geom_ffn.w1"] == "backbone_ffn"
    assert aro_buckets["recursive_branch.witness.w_comp_z"] == "recursive"
    assert aro_buckets["witness_layer.w_ent"] == "witness"
    assert classify_param_module("misc_param") == "other"

    p1 = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    p2 = torch.nn.Parameter(torch.tensor([1.0]))
    p1.grad = torch.tensor([3.0, 4.0])
    norms = compute_module_grad_norms([("token_emb", p1), ("misc", p2)])
    assert math.isclose(norms["embedding"], 5.0)
    assert "other" not in norms

    assert math.isclose(compute_grad_cosine_from_norms(3.0, 4.0, 5.0), 0.0, abs_tol=1e-12)
    assert math.isclose(compute_grad_cosine_from_norms(0.0, 1.0, 1.0), 0.0, abs_tol=0.0)

    ga = [torch.tensor([1.0, 0.0])]
    gb = [torch.tensor([-1.0, 0.0])]
    dot, cos_v = compute_grad_inner_and_cosine(ga, gb)
    assert math.isclose(dot, -1.0)
    assert math.isclose(cos_v, -1.0)
    assert math.isclose(compute_grad_inner_and_cosine([torch.zeros(2)], gb)[1], 0.0, abs_tol=0.0)
    with pytest.raises(ValueError, match="length mismatch"):
        _ = compute_grad_inner_and_cosine(ga, [])


def test_step_decomposition_and_rng_preservation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert math.isclose(compute_adamw_wd_survival([0.004, 0.004], 0.05), (1.0 - 0.0002) ** 2)
    with pytest.raises(ValueError, match="non-negative"):
        _ = compute_adamw_wd_survival([0.001], -0.1)

    prev = [torch.tensor([10.0, 0.0])]
    curr = [torch.tensor([9.9, 0.2])]
    decomp = decompose_param_step(prev, curr, lr=0.1, weight_decay=0.1)
    assert math.isclose(decomp.param_norm, 10.0, rel_tol=1e-6)
    assert math.isclose(decomp.wd_component_norm, 0.1, rel_tol=1e-6)
    assert math.isclose(decomp.adaptive_component_norm, 0.2, rel_tol=1e-6)
    with pytest.raises(ValueError, match="length mismatch"):
        _ = decompose_param_step(prev, [], lr=0.1, weight_decay=0.1)

    mod = torch.nn.Linear(2, 2).train()
    seed_all(123)
    ref_draw = torch.randn(4)
    seed_all(123)
    out_val = run_with_preserved_rng_and_mode(mod, lambda: (torch.randn(100), mod.training)[1])
    assert out_val is False
    assert mod.training is True
    assert torch.equal(torch.randn(4), ref_draw)

    cuda_restored: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_rng_state_all", lambda: [torch.tensor([1, 2], dtype=torch.uint8)]
    )
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", cuda_restored.append)
    _ = run_with_preserved_rng_and_mode(mod, lambda: 42)
    assert len(cuda_restored) == 1


def test_geometry_and_matched_fp64_sim_diagnostic() -> None:
    seed_all(7)
    emb0 = torch.randn(32, 4, 8)
    eg_shrink = measure_embedding_geometry(emb0 * 0.8, prev_emb=emb0)
    assert eg_shrink["signed_radial_delta_frac"] < -0.1
    assert eg_shrink["tangential_update_frac"] >= 0.0
    eg_shift = measure_embedding_geometry(emb0.to(torch.float64) + 10.0, prev_emb=emb0.to(torch.float64))
    assert eg_shift["centroid_shift_frac"] > 1.0
    assert math.isclose(eg_shift["signed_radial_delta_frac"], 0.0, abs_tol=1e-12)
    assert math.isclose(eg_shift["radial_update_frac"], 0.0, abs_tol=1e-12)

    cw = torch.randn(8, 32)
    cw -= cw.mean(dim=-1, keepdim=True)
    fc_mgs = measure_frame_conditioning_full(emb0, cw, frame_method="mgs")
    fc_qr = measure_frame_conditioning_full(emb0, cw, frame_method="qr")
    assert fc_mgs.frame_method == "mgs"
    assert fc_qr.frame_method == "qr"
    assert fc_mgs.cond_ratio >= 1.0
    assert fc_qr.scale_norm_sigma_min > 0.0

    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            readout_mode="alg_gap",
            use_witness=True,
            use_spatial_frame=True,
            emergent_frame_dim=4,
            emergent_frame_method="qr",
            scalar_dim=8,
        )
    ).train()
    probe = torch.randint(0, 32, (2, 8))
    seed_all(55)
    expected_draw = torch.randn(4)
    seed_all(55)
    diag_alg = measure_matched_fp64_sim_diagnostic(aro, probe, seed=99)
    assert torch.equal(torch.randn(4), expected_draw)
    assert aro.training is True
    assert diag_alg.relative_translation_magnitude > 0.0
    assert diag_alg.matched_fp32_draws_in_fp64.translation_error < 1e-10
    assert diag_alg.fp32_rounded_translated_emb_in_fp64 >= 0.0
    assert diag_alg.native_fp64_breakdown.max_error < 1e-10

    aro_sm = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            readout_mode="softmax",
        )
    )
    diag_sm = measure_matched_fp64_sim_diagnostic(aro_sm, probe, seed=99)
    assert diag_sm.native_fp64_breakdown.max_error < 1e-10


def test_gpt_attention_and_readout_calibration() -> None:
    seed_all(11)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            readout_mode="alg_gap",
            use_witness=True,
            scalar_dim=8,
        )
    )
    gpt = StandardGPTBaseline(
        GPTConfig(vocab_size=32, max_seq_len=32, d_model=16, n_layers=2, n_heads=4, ffn_mult=2)
    )
    probe = torch.randint(0, 32, (2, 8))
    _, alphas, sdpa_diff = gpt.forward_with_attention_diagnostics(probe)
    assert len(alphas) == 2
    assert sdpa_diff < 1e-5

    geom_base = TransformerGeometricBaseline(spatial_dim=4, d_model=16, n_layers=1, n_heads=4)
    _, nc_alpha = geom_base._typed_layers[0].forward_with_alpha(torch.randn(2, 6, 16))  # pyright: ignore[reportPrivateUsage]
    assert nc_alpha.shape == (2, 4, 6, 6)

    ua_aro = measure_universal_attention_diagnostics(aro, probe)
    ua_gpt = measure_universal_attention_diagnostics(gpt, probe)
    assert ua_aro.model_kind == "aro"
    assert math.isclose(ua_aro.sdpa_parity_diff, 0.0, abs_tol=0.0)
    assert ua_gpt.model_kind == "gpt"
    assert ua_gpt.sdpa_parity_diff < 1e-5
    assert ua_gpt.sdpa_parity_rel_diff < 1e-5
    assert len(ua_gpt.per_layer_sdpa_abs_diff) == 2
    assert len(ua_gpt.per_head_entropy) == 2
    assert len(ua_gpt.per_head_dist_p90) == 2

    # Long probe > 129 tokens exercises eligible-position >128 mass branch
    ua_long = measure_universal_attention_diagnostics(gpt, torch.randint(0, 32, (1, 132)))
    assert ua_long.per_layer_gt128_mass[0] >= 0.0
    assert len(ua_long.per_head_gt128_mass[0]) == 4

    yb = torch.randint(0, 32, (2, 8))
    mask = torch.zeros((2, 8), dtype=torch.bool)
    mask[0, :4] = True
    cal_both = measure_readout_calibration(gpt, probe, yb, recent_bigram_mask=mask)
    cal_none = measure_readout_calibration(aro, probe, yb)
    assert cal_both.recent_bigram_nll is not None
    assert cal_both.non_bigram_nll is not None
    assert cal_none.recent_bigram_nll is None
    assert cal_none.mean_true_target_rank >= 1.0


def test_witness_forward_with_match_and_diagnostics() -> None:
    seed_all(21)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            readout_mode="alg_gap",
            use_witness=True,
            scalar_dim=8,
        )
    ).eval()
    probe = torch.randint(0, 32, (2, 8))
    assert aro.witness_layer is not None
    x_w0 = aro.token_emb[probe]
    mu_v = aro.token_emb.mean(dim=0)
    sc_v = torch.tensor(1.0)
    xw_a, mc_a = aro.witness_layer.forward_with_match(x_w0, vocab_centroid=mu_v, vocab_scale=sc_v)
    xw_b, mc_b, wdiag = aro.witness_layer.forward_with_match_and_diagnostics(
        x_w0, vocab_centroid=mu_v, vocab_scale=sc_v
    )
    assert torch.equal(xw_a, xw_b)
    assert torch.equal(mc_a, mc_b)
    assert wdiag.gate_weights.shape[-1] == 2 * aro.cfg.witness_heads + 1


def test_gpt_attention_nonfinite_guards() -> None:
    probe = torch.randint(0, 32, (2, 8))
    gpt = StandardGPTBaseline(
        GPTConfig(vocab_size=32, max_seq_len=32, d_model=16, n_layers=2, n_heads=4, ffn_mult=2)
    )
    with torch.no_grad():
        _ = gpt.token_emb.fill_(float("nan"))
    _, _, nan_diff = gpt.forward_with_attention_diagnostics(probe)
    assert math.isinf(nan_diff)

    gpt_out_nan = StandardGPTBaseline(
        GPTConfig(vocab_size=32, max_seq_len=32, d_model=16, n_layers=1, n_heads=4, ffn_mult=2)
    )
    with torch.no_grad():
        _ = gpt_out_nan.norm_out.weight.fill_(float("nan"))
    _, _, out_nan_diff = gpt_out_nan.forward_with_attention_diagnostics(probe)
    assert math.isinf(out_nan_diff)


def test_exact_bpb_fast_panel_and_long_context(tmp_path: Path) -> None:
    seed_all(13)
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            readout_mode="alg_gap",
            use_witness=True,
            scalar_dim=8,
        )
    )
    # Token 0 has byte length 0 (EOD): must continue across windows to hit exact num_targets=4!
    dev_data = torch.tensor([0, 1, 2, 0, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    byte_lens = (0, *([2] * 31))
    split = PackedSplitStats("dev.bin", 64, 128, 1, "sha")
    manifest = PackedCorpusManifest("c", 32, 0, "toksha", 16, split, split, split, "ld.json", 1, "ldsha")
    rep_exact = evaluate_fast_lm_panel(
        aro,
        dev_data,
        manifest,
        FastLMPanelConfig(
            num_targets=4,
            seq_len=4,
            batch_size=1,
            freq_token_ids=frozenset({1, 2, 999}),
            token_byte_lengths=byte_lens,
        ),
    )
    assert rep_exact.bpb_kind == "exact_target_bytes"
    assert rep_exact.num_targets == 4
    assert rep_exact.frequency_bucket_def == "frozen_2_vs_complement"

    # Short final tail window `[0, 1, 2, 0, 3, 4]` (5 aligned pairs, 4 valid text targets) must NOT be discarded!
    rep_tail = evaluate_fast_lm_panel(
        aro,
        torch.tensor([0, 1, 2, 0, 3, 4], dtype=torch.long),
        manifest,
        FastLMPanelConfig(
            num_targets=4,
            seq_len=4,
            batch_size=1,
            freq_token_ids=frozenset({1, 2}),
            token_byte_lengths=byte_lens,
        ),
    )
    assert rep_tail.bpb_kind == "exact_target_bytes"
    assert rep_tail.num_targets == 4

    # Exhausting dev_data before requested valid targets fails closed!
    with pytest.raises(ValueError, match="Exhausted dev_data"):
        _ = evaluate_fast_lm_panel(
            aro,
            torch.zeros(20, dtype=torch.long),
            manifest,
            FastLMPanelConfig(num_targets=4, seq_len=8, batch_size=1, token_byte_lengths=(0, *([2] * 31))),
        )

    ld_path = tmp_path / "long_docs.json"
    _ = ld_path.write_text(
        json.dumps([{"doc_id": 0, "token_ids": [1 + (i % 31) for i in range(40)]}]), encoding="utf-8"
    )
    lc_exact = evaluate_doc_long_context(
        aro,
        ld_path,
        manifest,
        LongContextConfig(lengths=(8, 16), target_window=4, max_docs=1, token_byte_lengths=byte_lens),
    )
    assert lc_exact.results[0].bpb_kind == "exact_target_bytes"


def test_suite_recursive_diagnostics() -> None:
    seed_all(17)
    flat = AROLanguageModel(
        AROLMConfig(vocab_size=32, max_seq_len=32, num_channels=4, spatial_dim=4, n_layers=1, n_heads=2)
    )
    with pytest.raises(ValueError, match="recursive_branch"):
        _ = measure_suite_recursive_diagnostics(flat, [([1, 2, 3], 4, 5)], req_hops=1)

    rec_model = AROLanguageModel(
        AROLMConfig(
            vocab_size=32,
            max_seq_len=32,
            num_channels=4,
            spatial_dim=4,
            n_layers=1,
            n_heads=2,
            use_witness=True,
            use_recursive_mediator=True,
            recursive_hops=2,
            recursive_evidence_gate=True,
            recursive_adaptive_halt=True,
        )
    )
    with pytest.raises(ValueError, match="non-empty"):
        _ = measure_suite_recursive_diagnostics(rec_model, [], req_hops=1)

    srd_oracle = measure_suite_recursive_diagnostics(
        rec_model,
        [([1, 2, 3, 4], 5, 6), ([2, 3, 4, 5, 6], 7, 8)],
        req_hops=2,
        batch_size=1,
    )
    srd_prod = measure_suite_recursive_diagnostics(
        rec_model,
        [([1, 2, 3, 4], 5, 6), ([2, 3, 4, 5, 6], 7, 8)],
        req_hops=None,
        batch_size=2,
    )
    assert srd_oracle.num_examples == 2
    assert 0.0 <= srd_oracle.mean_eff_gate <= 1.0
    assert srd_prod.req_hops == 2
    assert 0.0 <= srd_prod.mean_eff_gate <= 1.0


def _inject_ffn_spike(model: AROLanguageModel) -> float:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            if classify_param_fine_group(name) == "scalar_ffn":
                _ = param.grad.mul_(0.0)
                if "layers.0." in name and "s_w12" in name:
                    _ = param.grad.add_(0.1)
            else:
                _ = param.grad.mul_(0.01)
    return math.sqrt(
        sum(
            float(p.grad.detach().to(torch.float64).square().sum().item())
            for _, p in model.named_parameters()
            if p.grad is not None
        )
    )


def _build_small_wf_pair() -> tuple[AROLanguageModel, AROLanguageModel]:
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=8,
        spatial_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_mult=2,
        use_spatial_frame=True,
        emergent_frame_dim=8,
        emergent_frame_method="qr",
        attn_kernel="algebraic",
        attn_weight_norm="algebraic",
        gate_mode="algebraic",
        scalar_ffn_activation="algebraic",
        readout_mode="alg_gap",
        scalar_separate_qk=True,
        use_witness=True,
        witness_hops=2,
        witness_heads=2,
        witness_match_channels=4,
        witness_window=4,
    )
    m_plain = AROLanguageModel(cfg)
    m_track = AROLanguageModel(cfg)
    _ = m_track.load_state_dict(m_plain.state_dict())
    return m_plain, m_track


def _assert_tracker_block_valid(block: dict[str, object], ref_step3_norm: float) -> None:
    assert block["steps"] == 4
    step3_ev = next(ev for ev in cast("list[dict[str, object]]", block["clipped_events"]) if ev["step"] == 3)
    assert abs(float(cast("float", step3_ev["global_norm"])) - ref_step3_norm) <= 1e-4 * max(1.0, ref_step3_norm)
    assert step3_ev["top_group"] == "scalar_ffn"
    assert cast("dict[str, int]", block["single_group_removal_unclips_count"])["scalar_ffn"] >= 1
    lb_attr = cast("dict[str, object]", block["layer_branch_attribution"])
    assert cast("dict[str, int]", lb_attr["clipped_removal_unclips_count"]).get("L0.scalar_ffn", 0) >= 1
    sffn_attr = cast("dict[str, object]", block["scalar_ffn_sub_attribution"])
    sffn_all = cast("dict[str, float]", sffn_attr["all_sq_share"])
    all_sub_sum = sum(v for k, v in sffn_all.items() if k.startswith("all."))
    grp_all = cast("dict[str, float]", block["group_sq_share_all"])
    assert abs(all_sub_sum - grp_all["scalar_ffn"]) <= 1e-6
    assert "L0.s_w12_gate" in sffn_all
    assert "L0.s_w12_val" in sffn_all
    assert "L0.s_norm" in sffn_all
    assert classify_scalar_ffn_submodule("layers.0.geom_ffn.scalar_branch.s_w12.weight") == "s_w12"
    rg_attr = cast("dict[str, object]", block["residual_gain_attribution"])
    rg_all = cast("dict[str, float]", rg_attr["all_sq_share"])
    for key in (
        "all.attn_res_alpha_vec",
        "all.attn_res_alpha_s",
        "all.ffn_res_alpha_vec",
        "all.ffn_res_alpha_s",
        "L0.ffn_res_alpha_s",
    ):
        assert key in rg_all
    assert abs(rg_all["all.ffn_res_alpha_s"] - sffn_all["all.res_alpha_s"]) <= 1e-12
    _ = json.dumps(block, allow_nan=False)


@pytest.mark.parametrize("shared", [False, True])
def test_device_grad_attribution_tracker_exactness_and_zero_perturbation(*, shared: bool) -> None:
    seed_all(29)
    m_plain, m_track = _build_small_wf_pair()

    for name, _ in m_track.named_parameters():
        assert classify_param_fine_group(name) != "other", f"Unexpected 'other' bucket for {name}"
        if name.startswith("layers."):
            lb = classify_param_layer_branch(name)
            assert lb is not None
            assert lb.startswith("L")

    opt_plain = torch.optim.AdamW(m_plain.parameters(), lr=1e-3, weight_decay=0.0125)
    opt_track = torch.optim.AdamW(m_track.parameters(), lr=1e-3, weight_decay=0.0125)
    tracker = DeviceGradAttributionTracker(list(m_track.named_parameters()), max_norm=0.5, flush_every=4)
    ref_step3_norm = 0.0

    for step in range(1, 5):
        xb = torch.randint(0, 32, (2, 8))
        yb = torch.randint(0, 32, (2, 8))
        for opt, model in ((opt_plain, m_plain), (opt_track, m_track)):
            opt.zero_grad(set_to_none=True)
            loss = -model.forward(xb).clamp_min(1e-12).log().gather(-1, yb.unsqueeze(-1)).squeeze(-1).mean()
            backward_loss(loss)
        if step == 3:
            _ = _inject_ffn_spike(m_plain)
            ref_step3_norm = _inject_ffn_spike(m_track)
        _ = torch.nn.utils.clip_grad_norm_(m_plain.parameters(), 0.5)
        step_optimizer(opt_plain)
        slot = tracker.record_pre_clip(
            step=step, lr=1e-3, phase="stable", loss_tensor=torch.tensor(1.0),
            capture_layer_branch=(step >= 3), clip=shared,
        )
        if not shared:
            tracker.attach_clip_total_norm(slot, torch.nn.utils.clip_grad_norm_(m_track.parameters(), 0.5))
        step_optimizer(opt_track)

    for (name, p_plain), (_, p_track) in zip(m_plain.named_parameters(), m_track.named_parameters(), strict=True):
        assert torch.equal(p_plain, p_track), f"Instrumentation perturbed {name}"

    block = tracker.flush()
    assert block is not None
    assert tracker.buffered_steps == 0
    _assert_tracker_block_valid(block, ref_step3_norm)


def test_decompose_embedding_step_stratified() -> None:
    seed_all(73)
    p0 = torch.randn((16, 4, 8), dtype=torch.float64)
    lr, wd = 0.004, 0.0125
    p1 = p0 - (lr * wd) * p0 + torch.randn_like(p0) * 1e-3
    mask = torch.zeros(16, dtype=torch.bool)
    mask[:4] = True
    dec = decompose_embedding_step(p0, p1, lr=lr, weight_decay=wd, top256_mask=mask)
    all_s = cast("dict[str, float]", dec["all"])
    assert abs(all_s["wd_radial_frac"] - 1.0) <= 1e-12
    assert abs(all_s["wd_tangential_frac"]) <= 1e-12
    assert abs((all_s["adaptive_radial_frac"] + all_s["adaptive_tangential_frac"]) - 1.0) <= 1e-12
    assert "freq_top256" in dec
    assert "rare_tail" in dec
    _ = json.dumps(dec, allow_nan=False)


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


@pytest.mark.parametrize("missing", [False, True])
def test_shared_clip_matches_unclipped_and_missing_gradients(*, missing: bool) -> None:
    seed_all(11)
    ref = [torch.nn.Parameter(torch.zeros(n)) for n in (11, 13, 17)]
    params = [torch.nn.Parameter(torch.zeros_like(p)) for p in ref]
    tracker = DeviceGradAttributionTracker([(str(i), p) for i, p in enumerate(params)])
    for scale in (0.001, 10.0):
        for i, (p, q) in enumerate(zip(ref, params, strict=True)):
            if missing and i == 1:
                continue
            p.grad = torch.randn_like(p) * scale
            q.grad = p.grad.clone()
        expected = torch.nn.utils.clip_grad_norm_(ref, 1.0)
        slot = tracker.record_pre_clip(step=1, lr=0.01, phase="stable", loss_tensor=torch.tensor(1.0), clip=True)
        assert torch.equal(tracker._buf_clip_norm[slot], expected.double())  # pyright: ignore[reportPrivateUsage]
        for p, q in zip(ref, params, strict=True):
            if p.grad is None:
                assert q.grad is None
            else:
                assert q.grad is not None
                assert torch.equal(p.grad, q.grad)
