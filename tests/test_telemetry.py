"""Tests for `aro.telemetry` and the Phase 3+ observability diagnostics built on it."""

from __future__ import annotations

import copy
import hashlib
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
    from collections.abc import Callable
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
    pred_id, pred_steps, pred_clips = (
        (None, 0, 0) if predecessor is None else predecessor
    )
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
            "recursive_gate": make_observable_slot(
                "inapplicable", None, reason="flat_model"
            ),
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


# ---------------------------------------------------------------------------
# Hashing, perplexity, and BPB accounting
# ---------------------------------------------------------------------------


def test_hash_token_ids_depends_on_values_and_shape() -> None:
    assert hash_token_ids([1, 2, 3]) == hash_token_ids(torch.tensor([1, 2, 3]))
    assert hash_token_ids([1, 2, 3]) != hash_token_ids([1, 2, 4])
    assert hash_token_ids(torch.tensor([[1, 2], [3, 4]])) != hash_token_ids(
        [1, 2, 3, 4]
    )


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


def test_make_observable_slot_requires_value_iff_applicable() -> None:
    assert make_observable_slot("applicable", "v")["value"] == "v"
    assert make_observable_slot("inapplicable", reason="flat")["value"] is None
    with pytest.raises(ValueError, match="non-None"):
        _ = make_observable_slot("applicable", None)
    with pytest.raises(ValueError, match="value=None"):
        _ = make_observable_slot("missing", 1.0)


# ---------------------------------------------------------------------------
# Record validation
# ---------------------------------------------------------------------------


def test_valid_records_pass_validation() -> None:
    assert validate_telemetry_record(_valid_record()) == ()
    all_kinds = _valid_record()
    all_kinds["bpb_accounting"] = {
        "exact": asdict(build_bpb_accounting(2.0, 2, scored_utf8_bytes=5)),
        "estimate": asdict(build_bpb_accounting(2.0, 2, split_ratio=(10, 30))),
        "inapplicable": asdict(build_bpb_accounting(2.0, 2)),
    }
    assert validate_telemetry_record(all_kinds) == ()
    assert validate_telemetry_record(_valid_record(predecessor=("run_a", 100, 4))) == ()
    eval_rec = _valid_record(run_kind="eval")
    assert validate_telemetry_record(eval_rec) == ()
    # Infrastructure failures may lack checkpoint/config hashes, but a present hash must be valid.
    failed = dict(
        eval_rec,
        status="infrastructure_failure",
        checkpoint_sha256=None,
        config_sha256=None,
    )
    assert validate_telemetry_record(failed) == ()
    assert any(
        "config_sha256" in e
        for e in validate_telemetry_record(dict(failed, config_sha256="bad"))
    )


def _sub(rec: dict[str, object], path: tuple[str, ...]) -> dict[str, object]:
    node = rec
    for key in path:
        node = cast("dict[str, object]", node[key])
    return node


_SIM_DEV = ("observables", "sim_invariance", "value")
_BPB_DEV = ("bpb_accounting", "dev")

# (path to the dict to patch, updates applied there, fragment expected in some error)
_CORRUPTIONS: list[tuple[tuple[str, ...], dict[str, object], str]] = [
    ((), {"schema_version": "bad"}, "schema_version"),
    ((), {"run_name": ""}, "run_name"),
    ((), {"attempt_id": " "}, "attempt_id"),
    ((), {"created_utc": ""}, "created_utc"),
    ((), {"status": "unknown"}, "status invalid"),
    ((), {"status": []}, "status invalid"),
    ((), {"model_kind": "other"}, "model_kind invalid"),
    ((), {"run_kind": []}, "run_kind invalid"),
    ((), {"is_diagnostic_repro": "no"}, "is_diagnostic_repro"),
    ((), {"config_sha256": None}, "config_sha256"),
    ((), {"checkpoint_sha256": "bad"}, "checkpoint_sha256"),
    ((), {"parent_checkpoint_sha256": "bad"}, "parent_checkpoint_sha256"),
    ((), {"instrumentation_overhead_s": -1.0}, "instrumentation_overhead_s"),
    ((), {"instrumentation_overhead_s": 10**400}, "instrumentation_overhead_s"),
    ((), {"counters": None}, "counters"),
    ((), {"probe_identities": {}}, "probe_identities"),
    ((), {"probe_identities": {"k": "bad"}}, "probe_identities"),
    ((), {"warnings": "not_list"}, "warnings"),
    ((), {"bpb_accounting": "not_dict"}, "bpb_accounting"),
    ((), {"observables": "not_dict"}, "observables"),
    ((), {"bpb_accounting": {"dev": "x"}}, "bpb_accounting['dev']"),
    (_BPB_DEV, {"bpb_kind": "oops"}, "bpb_kind"),
    (_BPB_DEV, {"scored_targets": 0}, "scored_targets"),
    (_BPB_DEV, {"scored_targets": 10**400}, "scored_targets"),
    (_BPB_DEV, {"sum_nll": -1.0}, "sum_nll"),
    (_BPB_DEV, {"mean_nll": "nan"}, "mean_nll"),
    (_BPB_DEV, {"mean_nll": 9.0}, "mean_nll"),
    (_BPB_DEV, {"ppl": 1.0}, "ppl"),
    (_BPB_DEV, {"scored_utf8_bytes": 0}, "scored_utf8_bytes"),
    (_BPB_DEV, {"scored_utf8_bytes": 10**400}, "scored_utf8_bytes"),
    (_BPB_DEV, {"bpb": None}, "finite bpb"),
    (_BPB_DEV, {"bpb": 99.0}, ".bpb != sum_nll"),
    (
        _BPB_DEV,
        {"bpb_kind": "split_ratio_estimate", "bpb": -0.5},
        "split_ratio_estimate",
    ),
    (_BPB_DEV, {"bpb_kind": "inapplicable", "bpb": 0.5}, "inapplicable"),
    (("observables",), {"x": 1}, "observables['x']"),
    (("observables",), {"x": {"status": "weird", "value": None}}, "status invalid"),
    (
        ("observables",),
        {"x": {"status": "applicable", "value": None}},
        "requires non-None",
    ),
    (
        ("observables",),
        {"x": {"status": "missing", "value": 123}},
        "must have value=None",
    ),
    (
        ("observables",),
        {"x": make_observable_slot("applicable", {"xs": [1.0, float("nan")]})},
        "non-finite",
    ),
    (("observables", "sim_invariance"), {"value": "not_dict"}, "sim_invariance"),
    (_SIM_DEV, {"ortho_matrix_error": -1.0}, "ortho_matrix_error"),
    (_SIM_DEV, {"translation_error": 5e-6}, "max_error != max"),
]


@pytest.mark.parametrize(("path", "updates", "fragment"), _CORRUPTIONS)
def test_validation_rejects_corruption(
    path: tuple[str, ...], updates: dict[str, object], fragment: str
) -> None:
    rec = copy.deepcopy(_valid_record())
    _sub(rec, path).update(updates)
    errs = validate_telemetry_record(rec)
    assert any(fragment in e for e in errs), errs


def test_eval_records_must_not_carry_counters() -> None:
    eval_rec = _valid_record(run_kind="eval")
    errs = validate_telemetry_record(
        dict(eval_rec, counters=_valid_record()["counters"])
    )
    assert any("counters=None" in e for e in errs)


_GOOD_COUNTERS = cast(
    "dict[str, object]", _valid_record(predecessor=("run_a", 100, 4))["counters"]
)


def test_valid_counters_reconcile() -> None:
    assert reconcile_counters_dict(_GOOD_COUNTERS) == ()


@pytest.mark.parametrize(
    ("updates", "fragment"),
    [
        ({"phase": "bad"}, "phase"),
        ({"interval_steps": -1}, "interval_steps"),
        ({"interval_clips": 51}, "interval_clips exceeds"),
        ({"segment_clips": 101, "cumulative_clips": 105}, "segment_clips exceeds"),
        ({"interval_steps": 101, "interval_clips": 0}, "interval_steps exceeds"),
        ({"cumulative_steps": 999}, "cumulative_steps"),
        ({"cumulative_clips": 888}, "cumulative_clips"),
        ({"predecessor_run_id": ""}, "predecessor_run_id invalid"),
        ({"predecessor_run_id": None}, "require predecessor_run_id"),
    ],
)
def test_counter_arithmetic_violations(
    updates: dict[str, object], fragment: str
) -> None:
    errs = reconcile_counters_dict({**_GOOD_COUNTERS, **updates})
    assert any(fragment in e for e in errs), errs


# ---------------------------------------------------------------------------
# Persistence and recovery
# ---------------------------------------------------------------------------


def test_write_telemetry_atomic_roundtrip_digest_and_commit(tmp_path: Path) -> None:
    rec = _valid_record()
    path = tmp_path / "telemetry" / "r1.json"
    committed: list[dict[str, object]] = []
    digest = write_telemetry_atomic(
        path, rec, commit_fn=lambda: committed.append(load_telemetry_record(path))
    )
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_telemetry_record(path)
    assert loaded == json.loads(json.dumps(rec))
    # commit_fn runs once the record is already published.
    assert committed == [loaded]

    with pytest.raises(FileExistsError):
        _ = write_telemetry_atomic(path, dict(rec, run_name="other"))
    assert load_telemetry_record(path)["run_name"] == "run_a"
    _ = write_telemetry_atomic(path, dict(rec, run_name="other"), overwrite=True)
    assert load_telemetry_record(path)["run_name"] == "other"
    assert [p.name for p in path.parent.iterdir()] == ["r1.json"]


def test_write_telemetry_atomic_rejects_invalid_record(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid telemetry"):
        _ = write_telemetry_atomic(tmp_path / "bad.json", _invalid_header_record())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("overwrite", [False, True])
def test_failed_publication_leaves_no_temp_file_and_skips_commit(
    tmp_path: Path, *, overwrite: bool
) -> None:
    target = tmp_path / "r.json"
    target.mkdir()  # A directory occupies the destination, so publishing the file must fail.
    committed: list[int] = []
    with pytest.raises(OSError):  # noqa: PT011
        _ = write_telemetry_atomic(
            target,
            _valid_record(),
            overwrite=overwrite,
            commit_fn=lambda: committed.append(1),
        )
    assert committed == []
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_recover_telemetry_records_isolates_failed_and_corrupt_files(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "telemetry"
    assert recover_completed_telemetry_records(out_dir) == ([], [])
    _ = write_telemetry_atomic(out_dir / "ok.json", _valid_record())
    fail_rec = dict(
        _valid_record(run_name="run_fail", attempt_id="att_f", run_kind="eval"),
        status="numerical_failure",
    )
    _ = write_telemetry_atomic(out_dir / "run_fail.json", fail_rec)
    _ = (out_dir / "corrupt.json").write_text("{bad", encoding="utf-8")
    _ = (out_dir / "list.json").write_text("[1,2,3]", encoding="utf-8")
    _ = (out_dir / "invalid_schema.json").write_text(
        json.dumps(_invalid_header_record()), encoding="utf-8"
    )
    _ = (out_dir / ".leftover.tmp").write_text("partial", encoding="utf-8")

    comp, failed, corrupt = recover_telemetry_records(out_dir)
    assert [r["run_name"] for r in comp] == ["run_a"]
    assert [r["run_name"] for r in failed] == ["run_fail"]
    assert sorted(p.name for p, _ in corrupt) == [
        "corrupt.json",
        "invalid_schema.json",
        "list.json",
    ]

    recovered, rec_errs = recover_completed_telemetry_records(out_dir)
    assert [r["run_name"] for r in recovered] == ["run_a"]
    assert sorted(p.name for p, _ in rec_errs) == [
        "corrupt.json",
        "invalid_schema.json",
        "list.json",
        "run_fail.json",
    ]


def test_lineage_reconciliation() -> None:
    rec = _valid_record()
    eval_rec = _valid_record(run_name="eval_a", attempt_id="att_e", run_kind="eval")
    seg2_ok = _valid_record(
        run_name="run_b", attempt_id="att_2", predecessor=("run_a", 100, 4)
    )
    seg2_bad = _valid_record(
        run_name="run_c", attempt_id="att_3", predecessor=("run_a", 99, 3)
    )
    seg_pred_eval = _valid_record(
        run_name="run_d", attempt_id="att_4", predecessor=("eval_a", 0, 0)
    )
    seg_missing_pred = _valid_record(
        run_name="run_e", attempt_id="att_5", predecessor=("ghost_run", 10, 1)
    )
    seg_ext_pred = _valid_record(
        run_name="run_f", attempt_id="att_6", predecessor=("ext_root", 10, 1)
    )
    dup_run = _valid_record(run_name="run_a", attempt_id="att_dup_run")
    diag = _valid_record(
        run_name="run_a_diag", attempt_id="att_diag", is_diagnostic_repro=True
    )
    dup = _valid_record(run_name="run_dup", attempt_id="att_1")
    prim, diags, lin_errs = reconcile_telemetry_lineage(
        [
            rec,
            seg2_ok,
            seg2_bad,
            seg_pred_eval,
            seg_missing_pred,
            seg_ext_pred,
            dup_run,
            diag,
            dup,
            eval_rec,
            _invalid_header_record(),
        ],
        external_predecessors=frozenset({"ext_root"}),
    )
    assert [r["run_name"] for r in prim] == [
        "run_a",
        "run_b",
        "run_c",
        "run_d",
        "run_e",
        "run_f",
        "eval_a",
    ]
    assert [r["run_name"] for r in diags] == ["run_a_diag"]
    assert any("duplicate attempt_id" in e for e in lin_errs)
    assert any("duplicate primary run_name" in e for e in lin_errs)
    assert any("missing predecessor_run_id 'ghost_run'" in e for e in lin_errs)
    assert not any("ext_root" in e for e in lin_errs)
    assert not any(e.startswith("run_b:") for e in lin_errs)
    assert any(
        e.startswith("run_c:") and "predecessor_cumulative_steps" in e for e in lin_errs
    )
    assert any(
        e.startswith("run_c:") and "predecessor_cumulative_clips" in e for e in lin_errs
    )
    assert any(e.startswith("run_d:") and "has no counters" in e for e in lin_errs)
    assert any("run_kind invalid" in e for e in lin_errs)


# ---------------------------------------------------------------------------
# Warning bands and gradient diagnostics
# ---------------------------------------------------------------------------


def test_diagnostic_warnings_fire_only_outside_bands() -> None:
    in_band = WarningCheckInputs(
        interval_steps=100,
        interval_clips=1,
        sim_max_err=1e-6,
        frame_sigma_min=0.5,
        scale_norm_sigma_min=0.5,
        radial_update_frac=0.1,
        signed_radial_delta_frac=0.0,
        final_layer_rel_displacement=0.1,
        loss_grad_ratio=1.0,
        backbone_grad_cosine=0.5,
        step0_upgrade_delta_nll=0.0,
        answerable_eff_gate=0.5,
    )
    assert evaluate_diagnostic_warnings(in_band) == ()
    out_of_band = WarningCheckInputs(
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
    warns = evaluate_diagnostic_warnings(out_of_band)
    assert len({w.code for w in warns}) == len(warns) == 11
    # Clip-rate warnings need a long enough interval to be meaningful.
    assert (
        evaluate_diagnostic_warnings(
            WarningCheckInputs(interval_steps=10, interval_clips=10)
        )
        == ()
    )


def test_classify_param_module_covers_every_aro_parameter() -> None:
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


def test_grad_norms_and_cosines() -> None:
    p1 = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    p2 = torch.nn.Parameter(torch.tensor([1.0]))
    p1.grad = torch.tensor([3.0, 4.0])
    norms = compute_module_grad_norms([("token_emb", p1), ("misc", p2)])
    assert math.isclose(norms["embedding"], 5.0)
    assert "other" not in norms  # parameters without gradients contribute nothing

    # |a+b|^2 = |a|^2 + |b|^2 + 2 a.b  =>  orthogonal gradients have cosine 0.
    assert math.isclose(
        compute_grad_cosine_from_norms(3.0, 4.0, 5.0), 0.0, abs_tol=1e-12
    )
    assert math.isclose(compute_grad_cosine_from_norms(1.0, 1.0, 2.0), 1.0)
    assert math.isclose(compute_grad_cosine_from_norms(0.0, 1.0, 1.0), 0.0, abs_tol=0.0)

    ga = [torch.tensor([1.0, 0.0])]
    gb = [torch.tensor([-1.0, 0.0])]
    dot, cos_v = compute_grad_inner_and_cosine(ga, gb)
    assert math.isclose(dot, -1.0)
    assert math.isclose(cos_v, -1.0)
    assert math.isclose(
        compute_grad_inner_and_cosine([torch.zeros(2)], gb)[1], 0.0, abs_tol=0.0
    )
    with pytest.raises(ValueError, match="length mismatch"):
        _ = compute_grad_inner_and_cosine(ga, [])


def test_adamw_wd_survival_and_param_step_decomposition() -> None:
    assert math.isclose(
        compute_adamw_wd_survival([0.004, 0.004], 0.05), (1.0 - 0.0002) ** 2
    )
    with pytest.raises(ValueError, match="non-negative"):
        _ = compute_adamw_wd_survival([0.001], -0.1)

    # Step = weight decay (-lr*wd*p = [-0.1, 0]) + adaptive remainder ([0, 0.2]).
    prev = [torch.tensor([10.0, 0.0])]
    curr = [torch.tensor([9.9, 0.2])]
    decomp = decompose_param_step(prev, curr, lr=0.1, weight_decay=0.1)
    assert math.isclose(decomp.param_norm, 10.0, rel_tol=1e-6)
    assert math.isclose(decomp.wd_component_norm, 0.1, rel_tol=1e-6)
    assert math.isclose(decomp.adaptive_component_norm, 0.2, rel_tol=1e-6)
    with pytest.raises(ValueError, match="length mismatch"):
        _ = decompose_param_step(prev, [], lr=0.1, weight_decay=0.1)


def test_run_with_preserved_rng_and_mode_restores_cpu_rng_and_training_flag() -> None:
    mod = torch.nn.Linear(2, 2).train()
    seed_all(123)
    ref_draw = torch.randn(4)
    seed_all(123)
    out_val = run_with_preserved_rng_and_mode(
        mod, lambda: (torch.randn(100), mod.training)[1]
    )
    assert out_val is False  # fn ran in eval mode
    assert mod.training is True
    assert torch.equal(torch.randn(4), ref_draw)

    _ = mod.eval()

    def _boom() -> None:
        _ = torch.randn(10)
        raise RuntimeError("diagnostic failed")

    seed_all(124)
    ref_draw = torch.randn(4)
    seed_all(124)
    with pytest.raises(RuntimeError, match="diagnostic failed"):
        run_with_preserved_rng_and_mode(mod, _boom)
    assert mod.training is False
    assert torch.equal(torch.randn(4), ref_draw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_run_with_preserved_rng_and_mode_restores_cuda_rng() -> (
    None
):  # pragma: no cover
    mod = torch.nn.Linear(2, 2)
    torch.cuda.manual_seed_all(5)
    ref_draw = torch.randn(4, device="cuda")
    torch.cuda.manual_seed_all(5)
    _ = run_with_preserved_rng_and_mode(mod, lambda: torch.randn(100, device="cuda"))
    assert torch.equal(torch.randn(4, device="cuda"), ref_draw)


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


def test_matched_fp64_sim_diagnostic_preserves_state_and_is_exact_in_fp64() -> None:
    seed_all(9)
    aro = _small_aro(
        use_spatial_frame=True, emergent_frame_dim=4, emergent_frame_method="qr"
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
    assert diag_alg.native_fp64_breakdown.max_error < 1e-10

    aro_sm = _small_aro(readout_mode="softmax", use_witness=False, scalar_dim=0)
    assert (
        measure_matched_fp64_sim_diagnostic(
            aro_sm, probe, seed=99
        ).native_fp64_breakdown.max_error
        < 1e-10
    )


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


def test_witness_forward_with_match_and_diagnostics_agree() -> None:
    seed_all(21)
    aro = _small_aro().eval()
    probe = torch.randint(0, 32, (2, 8))
    assert aro.witness_layer is not None
    x_w0 = aro.token_emb[probe]
    mu_v = aro.token_emb.mean(dim=0)
    sc_v = torch.tensor(1.0)
    with torch.no_grad():
        xw_a, mc_a = aro.witness_layer.forward_with_match(
            x_w0, vocab_centroid=mu_v, vocab_scale=sc_v
        )
        xw_b, mc_b, _ = aro.witness_layer.forward_with_match_and_diagnostics(
            x_w0, vocab_centroid=mu_v, vocab_scale=sc_v
        )
    assert torch.equal(xw_a, xw_b)
    assert torch.equal(mc_a, mc_b)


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
# Device gradient attribution tracker
# ---------------------------------------------------------------------------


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


def _assert_tracker_block_valid(
    block: dict[str, object], ref_step3_norm: float
) -> None:
    assert block["steps"] == 4
    step3_ev = next(
        ev
        for ev in cast("list[dict[str, object]]", block["clipped_events"])
        if ev["step"] == 3
    )
    assert abs(
        float(cast("float", step3_ev["global_norm"])) - ref_step3_norm
    ) <= 1e-4 * max(1.0, ref_step3_norm)
    assert step3_ev["top_group"] == "scalar_ffn"
    assert (
        cast("dict[str, int]", block["single_group_removal_unclips_count"])[
            "scalar_ffn"
        ]
        >= 1
    )
    lb_attr = cast("dict[str, object]", block["layer_branch_attribution"])
    assert (
        cast("dict[str, int]", lb_attr["clipped_removal_unclips_count"]).get(
            "L0.scalar_ffn", 0
        )
        >= 1
    )
    sffn_attr = cast("dict[str, object]", block["scalar_ffn_sub_attribution"])
    sffn_all = cast("dict[str, float]", sffn_attr["all_sq_share"])
    all_sub_sum = sum(v for k, v in sffn_all.items() if k.startswith("all."))
    grp_all = cast("dict[str, float]", block["group_sq_share_all"])
    assert abs(all_sub_sum - grp_all["scalar_ffn"]) <= 1e-6
    assert "L0.s_w12_gate" in sffn_all
    assert "L0.s_w12_val" in sffn_all
    assert "L0.s_norm" in sffn_all
    assert (
        classify_scalar_ffn_submodule("layers.0.geom_ffn.scalar_branch.s_w12.weight")
        == "s_w12"
    )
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
def test_device_grad_attribution_tracker_exactness_and_zero_perturbation(
    *, shared: bool
) -> None:
    seed_all(29)
    m_plain, m_track = _build_small_wf_pair()

    for name, _ in m_track.named_parameters():
        assert classify_param_fine_group(name) != "other", (
            f"Unexpected 'other' bucket for {name}"
        )
        if name.startswith("layers."):
            lb = classify_param_layer_branch(name)
            assert lb is not None
            assert lb.startswith("L")

    opt_plain = torch.optim.AdamW(m_plain.parameters(), lr=1e-3, weight_decay=0.0125)
    opt_track = torch.optim.AdamW(m_track.parameters(), lr=1e-3, weight_decay=0.0125)
    tracker = DeviceGradAttributionTracker(
        list(m_track.named_parameters()), max_norm=0.5, flush_every=4
    )
    ref_step3_norm = 0.0

    for step in range(1, 5):
        xb = torch.randint(0, 32, (2, 8))
        yb = torch.randint(0, 32, (2, 8))
        for opt, model in ((opt_plain, m_plain), (opt_track, m_track)):
            opt.zero_grad(set_to_none=True)
            loss = (
                -model.forward(xb)
                .clamp_min(1e-12)
                .log()
                .gather(-1, yb.unsqueeze(-1))
                .squeeze(-1)
                .mean()
            )
            backward_loss(loss)
        if step == 3:
            _ = _inject_ffn_spike(m_plain)
            ref_step3_norm = _inject_ffn_spike(m_track)
        _ = torch.nn.utils.clip_grad_norm_(m_plain.parameters(), 0.5)
        step_optimizer(opt_plain)
        slot = tracker.record_pre_clip(
            step=step,
            lr=1e-3,
            phase="stable",
            loss_tensor=torch.tensor(1.0),
            capture_layer_branch=(step >= 3),
            clip=shared,
        )
        if not shared:
            tracker.attach_clip_total_norm(
                slot, torch.nn.utils.clip_grad_norm_(m_track.parameters(), 0.5)
            )
        step_optimizer(opt_track)

    for (name, p_plain), (_, p_track) in zip(
        m_plain.named_parameters(), m_track.named_parameters(), strict=True
    ):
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
    assert (
        abs((all_s["adaptive_radial_frac"] + all_s["adaptive_tangential_frac"]) - 1.0)
        <= 1e-12
    )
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
def test_shared_clip_matches_clip_grad_norm_and_missing_gradients(
    *, missing: bool
) -> None:
    seed_all(11)
    ref = [torch.nn.Parameter(torch.zeros(n)) for n in (11, 13, 17)]
    params = [torch.nn.Parameter(torch.zeros_like(p)) for p in ref]
    tracker = DeviceGradAttributionTracker(
        [(str(i), p) for i, p in enumerate(params)], max_norm=1.0
    )
    expected_norms: list[float] = []
    for step, scale in enumerate((0.001, 10.0), start=1):
        for i, (p, q) in enumerate(zip(ref, params, strict=True)):
            if missing and i == 1:
                continue
            p.grad = torch.randn_like(p) * scale
            q.grad = p.grad.clone()
        expected_norms.append(float(torch.nn.utils.clip_grad_norm_(ref, 1.0)))
        _ = tracker.record_pre_clip(
            step=step, lr=0.01, phase="stable", loss_tensor=torch.tensor(1.0), clip=True
        )
        for p, q in zip(ref, params, strict=True):
            if p.grad is None:
                assert q.grad is None
            else:
                assert q.grad is not None
                assert torch.equal(p.grad, q.grad)
    block = tracker.flush()
    assert block is not None
    assert block["clipped_steps"] == 1
    events = cast("list[dict[str, object]]", block["clipped_events"])
    assert [ev["step"] for ev in events] == [2]
    assert events[0]["global_norm"] == expected_norms[1]
    norm_dist = cast("dict[str, float]", block["global_norm_unclipped"])
    assert norm_dist["max"] == expected_norms[0]


def test_tracker_buffer_capacity_and_argument_validation() -> None:
    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.ones(3)
    tracker = DeviceGradAttributionTracker([("w", p)], flush_every=1)
    assert tracker.flush() is None
    _ = tracker.record_pre_clip(
        step=1, lr=0.1, phase="stable", loss_tensor=torch.tensor(1.0)
    )
    with pytest.raises(RuntimeError, match="buffer full"):
        _ = tracker.record_pre_clip(
            step=2, lr=0.1, phase="stable", loss_tensor=torch.tensor(1.0)
        )
    block = tracker.flush()
    assert block is not None
    assert block["steps"] == 1
    assert tracker.buffered_steps == 0
    with pytest.raises(ValueError, match="non-empty"):
        _ = DeviceGradAttributionTracker([])
    with pytest.raises(ValueError, match="max_norm"):
        _ = DeviceGradAttributionTracker([("w", p)], max_norm=0.0)
    with pytest.raises(ValueError, match="flush_every"):
        _ = DeviceGradAttributionTracker([("w", p)], flush_every=0)
