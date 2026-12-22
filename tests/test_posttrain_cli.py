"""Tests for Modal post-training builder & orchestrator CLIs, dynamic sizing, budget re-admission, and handoff."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast, override

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.chat_format import V5_SPECIAL_TOKENS, ChatConversation, ChatTurn
from aro.data.posttrain_data import verify_build
from aro.data.scaling_corpus import sha256_file
from aro.data.sota_corpus import ExactDocDeduplicator
from aro.data.v5_stage_helpers import conv_firewall_text
from aro.train.posttrain_config import (
    BudgetLedger,
    PostTrainOverrides,
    admit,
    estimate,
    gpu_hourly_rate_usd,
    resolve_plan,
)
from tools import modal_posttrain as mp_mod
from tools.modal_build_posttrain import (
    CPU_USD_PER_HOUR,
    build_posttrain_release,
    passes_v5_firewall_and_holdout,
)
from tools.modal_posttrain import (
    LocalVolumeProbe,
    ModalStageExecutor,
    build_arg_parser,
    build_stage_worker_payload,
    execute_orchestration,
    load_ledger,
    main,
    plan_from_cli_args,
    save_ledger,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from aro.data.posttrain_sources import SourceSpec
    from aro.train.posttrain_config import PostTrainSpec


def _write_tiny_tokenizer(path: Path) -> Path:
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        [
            "Compute 12 * 7 - 5 \\boxed{79} def solve(nums: list[int]) -> int: Project Aurora DOC-01 user assistant",
            "Explain topic clearly step by step and verify every single number carefully.",
            "lookup_inventory check_warehouse quote_shipment warehouse quantity total_cost within_budget properties required string integer object description backup primary offline credits shipment inventory availability",
        ],
        trainer=BpeTrainer(
            vocab_size=640,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.save(str(path))
    return path


class _FakeExecutor:
    def __init__(  # noqa: PLR0913
        self,
        *,
        ext_promoted: bool = True,
        pref_promoted: bool = False,
        rl_promoted: bool = True,
        sft_seg_spend: float = 10.0,
        fail_on_call_idx: int | None = None,
        ext_segments: int = 2,
        locked_promoted: bool | None = None,
        cal_probe: LocalVolumeProbe | None = None,
        cal_run_name: str = "",
        sft_deadline_first_step: int | None = None,
    ) -> None:
        self.calls: list[tuple[str, str, int | None, str | None, str | None, str | None]] = []
        self.call_details: list[dict[str, object]] = []
        self.ext_specs: list[dict[str, object]] = []
        self._ext_promoted: bool = ext_promoted
        self._pref_promoted: bool = pref_promoted
        self._rl_promoted: bool = rl_promoted
        self._sft_seg_spend: float = sft_seg_spend
        self._fail_on_call_idx: int | None = fail_on_call_idx
        self._ext_segments: int = ext_segments
        self._ext_done: int = 0
        self._locked_promoted: bool | None = locked_promoted
        self._cal_probe: LocalVolumeProbe | None = cal_probe
        self._cal_run_name: str = cal_run_name
        self._sft_deadline_first_step: int | None = sft_deadline_first_step
        self._sft_calls: int = 0

    def run_long_extension_segment(
        self,
        spec_payload: dict[str, object],
        plan: PostTrainSpec,
        *,
        timeout_s: int = 3_600,
    ) -> dict[str, object]:
        _ = (plan, timeout_s)
        self.ext_specs.append(dict(spec_payload))
        self._ext_done += 1
        self.calls.append(("long_extension", str(spec_payload["resume_from"]), self._ext_done, None, None, None))
        done = self._ext_done >= self._ext_segments
        return {
            "completed": done,
            "end_step": self._ext_done * 128,
            "resume_checkpoint_path": f"runs/ext_seg{self._ext_done}.pt",
            "saved_milestones": ["runs/ext_8k.pt"] if done else [],
            "final_checkpoint_path": "runs/ext_8k.pt" if done else "",
            "final_checkpoint_sha256": "b" * 64 if done else "",
            "spend_usd": 25.0,
        }

    def run_posttrain_segment(  # noqa: PLR0913
        self,
        stage: str,
        plan: PostTrainSpec,
        *,
        parent_path: str,
        parent_sha256: str | None,
        attempt_dir: str,
        segment_end: int | None = None,
        resume_from: str | None = None,
        eval_stage: str | None = None,
        eval_panel_override: str | None = None,
        baseline_path: str | None = None,
        baseline_sha256: str | None = None,
        timeout_s: int = 3_600,
        stop_deadline_s: int | None = None,
        checkpoint_interval_s: int = 600,
    ) -> dict[str, object]:
        _ = (plan, parent_sha256, attempt_dir, baseline_sha256, checkpoint_interval_s)
        call_idx = len(self.calls)
        self.calls.append((stage, parent_path, segment_end, resume_from, eval_stage, baseline_path))
        self.call_details.append(
            {
                "stage": stage,
                "parent_path": parent_path,
                "eval_stage": eval_stage,
                "eval_panel_override": eval_panel_override,
                "baseline_path": baseline_path,
                "timeout_s": timeout_s,
                "stop_deadline_s": stop_deadline_s,
            }
        )
        if self._fail_on_call_idx is not None and call_idx == self._fail_on_call_idx:
            raise RuntimeError("injected segment failure")
        if stage == "calibrate" and self._cal_probe is not None and self._cal_run_name:
            self._cal_probe.write_json(
                f"posttrain/{self._cal_run_name}/calibration_receipt.json",
                {"short_sft_pos_per_s": 4000.0, "long_sft_pos_per_s": 1000.0, "rl_action_tok_per_s": 300.0},
            )
        if stage == "eval":
            promoted = True
            if eval_stage == "long_extension":
                promoted = self._ext_promoted
            elif eval_stage == "pref":
                promoted = self._pref_promoted
            elif eval_stage == "rl":
                promoted = self._rl_promoted
            if eval_panel_override == "locked" and self._locked_promoted is not None:
                promoted = self._locked_promoted
            return {
                "promoted": promoted,
                "checkpoint": parent_path,
                "checkpoint_sha256": "e" * 64,
                "spend_usd": 2.0,
            }
        if stage == "sft":
            self._sft_calls += 1
            if self._sft_deadline_first_step is not None and self._sft_calls == 1:
                return {
                    "promoted": False,
                    "checkpoint": "runs/sft.pt",
                    "checkpoint_sha256": "c" * 64,
                    "last_boundary_path": f"runs/sft_dl_{self._sft_deadline_first_step}.pt",
                    "steps_completed": self._sft_deadline_first_step,
                    "stopped_early_reason": "wall_clock_deadline_reached",
                    "spend_usd": self._sft_seg_spend,
                }
            return {
                "promoted": False,
                "checkpoint": "runs/sft.pt",
                "checkpoint_sha256": "c" * 64,
                "last_boundary_path": f"runs/sft_bound_{segment_end}.pt",
                "spend_usd": self._sft_seg_spend,
            }
        if stage == "pref":
            return {
                "promoted": False,
                "checkpoint": "runs/pref.pt",
                "checkpoint_sha256": "d" * 64,
                "last_boundary_path": f"runs/pref_bound_{segment_end}.pt",
                "spend_usd": 5.0,
            }
        return {
            "promoted": False,
            "checkpoint": f"runs/{stage}.pt",
            "checkpoint_sha256": "f" * 64,
            "last_boundary_path": f"runs/{stage}_bound_{segment_end}.pt",
            "spend_usd": 10.0,
        }


def test_modal_build_fixture_and_production_two_phase_gates(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fixture vs production builds use canonical tokenizer SHA, two-phase publish, reuse validation, and HF ingestion."""
    assert pytest.approx(0.316512) == CPU_USD_PER_HOUR
    tok_path = _write_tiny_tokenizer(tmp_path / "tok.json")
    tok_sha = sha256_file(tok_path)

    # 1. Fixture build writes under `posttrain/fixtures/<id>`, writes `build_receipt.json` strictly BEFORE `COMPLETE.json`,
    # records canonical tokenizer SHA, and validates reuse.
    hook_saw_incomplete = False
    receipt_before_complete = False

    def _check_staged() -> None:
        nonlocal hook_saw_incomplete
        staged_dir = tmp_path / "posttrain" / "fixtures" / "pt_unit"
        hook_saw_incomplete = (staged_dir / "manifest.json").is_file() and not (staged_dir / "COMPLETE.json").is_file()

    from aro.data.posttrain_data import publish_complete_marker as real_publish  # noqa: PLC0415

    def _wrapped_publish(out_dir: Path, *, verify: bool = True) -> str:
        nonlocal receipt_before_complete
        receipt_before_complete = (
            (out_dir / "build_receipt.json").is_file() and not (out_dir / "COMPLETE.json").is_file()
        )
        return real_publish(out_dir, verify=verify)

    monkeypatch.setattr("tools.modal_build_posttrain.publish_complete_marker", _wrapped_publish)
    man, receipt = build_posttrain_release(
        tier="lite",
        build_id="pt_unit",
        tokenizer_path=tok_path,
        out_root=tmp_path,
        local_count_per_domain=4,
        is_fixture=True,
        pre_publish_hook=_check_staged,
    )
    assert hook_saw_incomplete is True
    assert receipt_before_complete is True
    assert man.is_fixture is True
    assert man.tokenizer_sha256 == tok_sha
    assert receipt["reused"] is False
    assert man == verify_build(tmp_path / "posttrain" / "fixtures" / "pt_unit")

    man2, receipt2 = build_posttrain_release(
        tier="lite",
        build_id="pt_unit",
        tokenizer_path=tok_path,
        out_root=tmp_path,
        local_count_per_domain=4,
        is_fixture=True,
    )
    assert receipt2["reused"] is True
    assert man2 == man

    # Reuse rejects mismatched tier, seed, or tokenizer SHA.
    with pytest.raises(ValueError, match="tier="):
        _ = build_posttrain_release(
            tier="standard", build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, is_fixture=True
        )
    with pytest.raises(ValueError, match="seed="):
        _ = build_posttrain_release(
            tier="lite", build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, seed=99, is_fixture=True
        )
    tok2_path = _write_tiny_tokenizer(tmp_path / "tok2.json")
    _ = tok2_path.write_text(tok2_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        _ = build_posttrain_release(
            tier="lite", build_id="pt_unit", tokenizer_path=tok2_path, out_root=tmp_path, is_fixture=True
        )

    # Missing `build_receipt.json` fails reuse loudly, and `require_firewall=True` rejects missing `firewall_bin`!
    rec_path = tmp_path / "posttrain" / "fixtures" / "pt_unit" / "build_receipt.json"
    saved_rec_text = rec_path.read_text(encoding="utf-8")
    rec_path.unlink()
    with pytest.raises(ValueError, match="build_receipt"):
        _ = build_posttrain_release(
            tier="lite", build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, is_fixture=True
        )
    _ = rec_path.write_text(saved_rec_text, encoding="utf-8")
    with pytest.raises(ValueError, match="BenchmarkFirewall"):
        _ = build_posttrain_release(
            tier="lite",
            build_id="pt_need_fw",
            tokenizer_path=tok_path,
            out_root=tmp_path,
            benchmark_firewall_dir=tmp_path / "missing_fw",
            require_firewall=True,
            is_fixture=True,
        )

    # Canonical v5 firewall/holdout router matches `ExactDocDeduplicator.content_digest(..., preserve_code_format=False)`.
    sample_conv = ChatConversation(turns=(ChatTurn("user", "Holdout check"), ChatTurn("assistant", "42")))
    d_hex = ExactDocDeduplicator.content_digest(conv_firewall_text(sample_conv), preserve_code_format=False).hex()
    assert isinstance(passes_v5_firewall_and_holdout(sample_conv, None), bool)
    assert len(d_hex) == 32

    # Round 4 P0-1: active firewall/holdout on 4-call local tool conversation AND call-only record MUST NOT crash!
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_tool_world,
        make_tool_world_reference_conversation,
    )

    tool_conv = make_tool_world_reference_conversation(make_tool_world(42))
    assert isinstance(passes_v5_firewall_and_holdout(tool_conv, None), bool)

    # 2. Production build ingests mocked HF streams (including an overlength pref pair to test over-collection!),
    # enforces utilization/bucket/pair/domain/language/tool-loop gates, and publishes cleanly.
    short_filler = "ok"

    def _mock_hf(spec: SourceSpec) -> Iterable[Mapping[str, object]]:
        if spec.name == "smoltalk2_magpie":
            return [
                {
                    "messages": [
                        {"role": "user", "content": f"Q{i} {short_filler}"},
                        {"role": "assistant", "content": f"A{i} {short_filler}"},
                    ]
                }
                for i in range(400)
            ]
        if spec.name == "openmathinstruct2":
            return [
                {
                    "problem": f"Compute {i} + 1. {short_filler}",
                    "generated_solution": f"Step {short_filler} \\boxed{{{i + 1}}}",
                    "expected_answer": str(i + 1),
                }
                for i in range(40)
            ]
        if spec.name == "magicoder_oss":
            langs_hf = ("javascript", "typescript", "rust", "go", "java", "cpp", "python")
            return [
                {
                    "problem": f"Write helper {i}. {short_filler}",
                    "solution": f"```{langs_hf[i % len(langs_hf)]}\n// helper {i}\nreturn x + {i};\n```\n{short_filler}",
                }
                for i in range(40)
            ]
        if spec.name == "openthoughts3":
            return [
                {
                    "conversations": [
                        {"from": "human", "value": f"Reason step {i}?"},
                        {"from": "gpt", "value": f"<think>Step {i}</think>Answer {i}."},
                    ]
                }
                for i in range(20)
            ]
        if spec.name in {"ultrafeedback", "orca_dpo"}:
            overlong = {
                "question": "word " * 1200,
                "chosen": "Detailed long answer " * 400,
                "rejected": "Weak long answer " * 400,
                "score_chosen": 5.0,
                "score_rejected": 2.0,
            }
            return [
                overlong,
                *[
                    {
                        "question": f"Compare option {spec.name} {i}?",
                        "chosen": f"Detailed answer {i} for {spec.name} with clear steps.",
                        "rejected": f"Weak answer {i} for {spec.name} missing steps.",
                        "score_chosen": 5.0,
                        "score_rejected": 2.0,
                    }
                    for i in range(8)
                ],
            ]
        return []

    prod_man, prod_rec = build_posttrain_release(
        tier="lite",
        build_id="pt_prod",
        tokenizer_path=tok_path,
        out_root=tmp_path,
        local_count_per_domain=8,
        is_fixture=False,
        hf_loader=_mock_hf,
        hf_rows_per_source={
            "smoltalk2_magpie": 400,
            "openthoughts3": 20,
            "openmathinstruct2": 40,
            "magicoder_oss": 40,
        },
        min_sft_positions=2048,
        min_pref_pairs=4,
        required_bucket=512,
    )
    assert prod_man.is_fixture is False
    assert prod_man.pref_pairs >= 4
    assert prod_man.domain_scored_tokens.get("reasoning", 0) > 0
    assert (tmp_path / "posttrain" / "data" / "pt_prod" / "eval_exclusions.json").is_file()
    revs = cast("dict[str, str]", prod_rec["source_revisions"])
    assert "smoltalk2_magpie" in revs
    assert "ultrafeedback" in revs

    # Production build that fails volume gate NEVER publishes COMPLETE.json!
    with pytest.raises(ValueError, match="packed SFT positions"):
        _ = build_posttrain_release(
            tier="lite",
            build_id="pt_prod_fail",
            tokenizer_path=tok_path,
            out_root=tmp_path,
            local_count_per_domain=8,
            is_fixture=False,
            hf_loader=_mock_hf,
            hf_rows_per_source={"smoltalk2_magpie": 400},
            min_sft_positions=999_999_999,
            min_pref_pairs=4,
            required_bucket=512,
        )
    assert not (tmp_path / "posttrain" / "data" / "pt_prod_fail" / "COMPLETE.json").exists()


def test_modal_posttrain_cli_dry_run_budget_exhaustion_extension_gate_and_modal_executor(  # noqa: PLR0914, PLR0915
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI dry-run, per-stage budget re-admission, extension promotion gate, and dynamic Modal sizing all hold."""
    parent_sha = "a" * 64
    rc = main(
        [
            "--tier",
            "standard",
            "--build-id",
            "pt01",
            "--parent",
            "runs/base.pt",
            "--parent-sha256",
            parent_sha,
            "--budget-usd",
            "100",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert out["dry_run"] is True
    assert out["admitted"] is True
    vol_roles = cast("dict[str, dict[str, object]]", out["volume_roles"])
    assert vol_roles["/data"]["read_only"] is True
    assert vol_roles["/runs"]["read_only"] is False

    # Paid build receipt is NOT double-counted in `admit()` against `estimate()` CPU build!
    plan_std_cap = resolve_plan("standard", PostTrainOverrides(parent="runs/base.pt", budget_usd=100.0))
    est_no_build = estimate(plan_std_cap, include_cpu_build=False)
    est_with_build = estimate(plan_std_cap, include_cpu_build=True)
    assert est_with_build.expected_compute_usd > est_no_build.expected_compute_usd
    admit_with_receipt = admit(plan_std_cap, BudgetLedger(spent_usd=0.0, build_receipt_usd=1.5))
    assert admit_with_receipt.projected_total_usd == pytest.approx(1.5 + est_no_build.reserved_usd)

    # Rejected initial budget admission fails before invoking any executor.
    ns_low = build_arg_parser().parse_args(["--tier", "standard", "--parent", "runs/base.pt", "--budget-usd", "30"])
    with pytest.raises(ValueError, match="Budget admission failed"):
        _ = execute_orchestration(plan_from_cli_args(ns_low), dry_run=False, executor=_FakeExecutor())

    # Mid-stage bounded segment budget cap (Codex Round 3 #1): $35 Standard SFT with $10/seg stops after ONE call!
    # After seg 1 spends $10, remaining 3 segs project $10 + 1.20 * $30 = $46 > $35 -> halts at $10!
    ledger_mid = tmp_path / "ledger_mid.json"
    plan_mid_sft = resolve_plan(
        "standard",
        PostTrainOverrides(stage="sft", sft_steps=512, parent="runs/base.pt", budget_usd=35.0),
    )
    fake_mid = _FakeExecutor(sft_seg_spend=10.0)
    res_mid = execute_orchestration(plan_mid_sft, dry_run=False, ledger_path=ledger_mid, executor=fake_mid)
    assert len(fake_mid.calls) == 1
    assert [c[2] for c in fake_mid.calls] == [128]
    assert "budget_exhausted_before_sft_seg_256" in str(res_mid.get("halted_reason", ""))
    assert load_ledger(ledger_mid).spent_usd == pytest.approx(10.0)
    assert load_ledger(ledger_mid).running_usd == pytest.approx(0.0)

    # Tiny $0.04 budget on 1-step Standard SFT CANNOT launch a 4xH100 3600s job (Round 3 #1)!
    plan_tiny_budget = resolve_plan(
        "standard",
        PostTrainOverrides(stage="sft", sft_steps=1, parent="runs/base.pt", budget_usd=0.04),
    )
    fake_tiny = _FakeExecutor()
    res_tiny = execute_orchestration(plan_tiny_budget, dry_run=False, executor=fake_tiny)
    assert fake_tiny.calls == []
    assert "budget_insufficient_for_sft_timeout" in str(res_tiny.get("halted_reason", ""))

    # NaN budget, negative ledger, B200 hourly rate, and 2K max_new_tokens guard (Round 3 #1, #2, #21)!
    assert gpu_hourly_rate_usd("B200") == pytest.approx(7.808112)
    with pytest.raises(ValueError, match="budget_ceiling_usd"):
        _ = resolve_plan("lite", PostTrainOverrides(budget_usd=float("nan")))
    with pytest.raises(ValueError, match="BudgetLedger"):
        _ = BudgetLedger(spent_usd=-1.0)
    plan_max_no_ext = resolve_plan("max", PostTrainOverrides(long_extension="off", parent="runs/base.pt"))
    assert plan_max_no_ext.max_seq_len == 2048
    assert plan_max_no_ext.rl_max_new_tokens == 1536
    with pytest.raises(ValueError, match="rl_max_new_tokens"):
        _ = resolve_plan("lite", PostTrainOverrides(max_new_tokens=1900))

    # Round 4 P0-2: 1-step Standard SFT against $20 ceiling MUST authorize segment-scoped timeout (<= 300s, NOT 3600s!)
    # while leaving >= 180s stop_deadline_s past container startup/checkpoint load.
    ledger_1step = tmp_path / "ledger_1step.json"
    plan_1step = resolve_plan("standard", PostTrainOverrides(stage="sft", sft_steps=1, parent="runs/base.pt", budget_usd=20.0))
    fake_1step = _FakeExecutor(sft_seg_spend=0.05)
    _ = execute_orchestration(plan_1step, dry_run=False, ledger_path=ledger_1step, executor=fake_1step)
    assert int(str(fake_1step.call_details[0]["timeout_s"])) <= 300
    assert int(str(fake_1step.call_details[0]["stop_deadline_s"])) >= 180

    # Round 4 P1-4: rejected standalone comparative eval MUST return accepted baseline (NOT rejected candidate!),
    # and score-only eval (no baseline) returns `score_only=True, final_parent=None`!
    plan_eval_rej = resolve_plan("lite", PostTrainOverrides(stage="eval", parent="runs/candidate.pt", budget_usd=20.0))
    res_eval_rej = execute_orchestration(
        plan_eval_rej,
        dry_run=False,
        executor=_FakeExecutor(pref_promoted=False),
        baseline_path="runs/accepted.pt",
        baseline_sha256="a" * 64,
        eval_stage_override="pref",
    )
    assert res_eval_rej["final_parent"] == "runs/accepted.pt"
    res_eval_score = execute_orchestration(plan_eval_rej, dry_run=False, executor=_FakeExecutor())
    assert res_eval_score["score_only"] is True
    assert res_eval_score["final_parent"] is None

    # Round 4 P1-2: `--stage all --eval-panel locked` runs DEV screens per stage + final LOCKED release comparison!
    plan_locked_all = resolve_plan(
        "lite",
        PostTrainOverrides(
            stage="all",
            eval_panel="locked",
            sft_steps=2,
            pref_steps=2,
            rl_steps=2,
            parent="runs/base.pt",
            budget_usd=100.0,
        ),
    )
    fake_locked = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_locked = execute_orchestration(plan_locked_all, dry_run=False, executor=fake_locked)
    eval_panels = [d["eval_panel_override"] for d in fake_locked.call_details if d["stage"] == "eval"]
    assert eval_panels == ["dev", "dev", "dev", "locked"]
    assert res_locked["final_parent"] == "runs/rl.pt"

    # Round 4 P1-5: volume-probed campaign resume skips completed stages, preserves promoted parent, and prices ONLY remaining work!
    from tools.modal_posttrain import LocalVolumeProbe  # noqa: PLC0415

    probe_root = tmp_path / "vol_probe"
    probe = LocalVolumeProbe(probe_root)
    plan_res_all = resolve_plan(
        "standard",
        PostTrainOverrides(stage="all", parent="runs/base.pt", budget_usd=100.0),
    )
    # Record SFT completed & promoted to `runs/sft_promoted.pt`, plus $30 already spent -> full from-scratch would exceed $100,
    # but remaining-work admission succeeds AND dispatches pref/rl from `runs/sft_promoted.pt`!
    probe.write_json(
        "posttrain/res_camp/campaign_manifest.json",
        {
            "run_name": "res_camp",
            "plan_sha256": plan_res_all.canonical_sha256(),
            "accepted_parent": "runs/sft_promoted.pt",
            "accepted_parent_sha256": "c" * 64,
            "completed_stages": ["sft"],
            "pending_eval": None,
        },
    )
    res_led = tmp_path / "res_led.json"
    save_ledger(res_led, BudgetLedger(spent_usd=30.0))
    fake_res_camp = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_camp_out = execute_orchestration(
        resolve_plan(
            "standard",
            PostTrainOverrides(stage="all", parent="runs/base.pt", resume="runs/fake_pref_res.pt", budget_usd=100.0),
        ),
        dry_run=False,
        run_name="res_camp",
        ledger_path=res_led,
        executor=fake_res_camp,
        volume_probe=probe,
    )
    assert "sft" not in [c[0] for c in fake_res_camp.calls]
    assert fake_res_camp.calls[0][0] == "pref"
    assert fake_res_camp.calls[0][1] == "runs/sft_promoted.pt"
    assert res_camp_out["final_parent"] == "runs/rl.pt"

    # Failed segment keeps unreconciled reservation in `running_usd` so restarts cannot double-spend (Round 3 #2)!
    ledger_fail = tmp_path / "ledger_fail.json"
    fake_fail = _FakeExecutor(sft_seg_spend=2.0, fail_on_call_idx=1)
    with pytest.raises(RuntimeError, match="injected segment failure"):
        _ = execute_orchestration(plan_mid_sft, dry_run=False, ledger_path=ledger_fail, executor=fake_fail)
    assert load_ledger(ledger_fail).spent_usd == pytest.approx(2.0)
    assert load_ledger(ledger_fail).running_usd > 0.0

    # Real late resume at step 128 on 129-step SFT executes ONLY step 128->129, NEVER replaying 0..128 (Round 3 #3)!
    import torch  # noqa: PLC0415

    late_ckpt = tmp_path / "resume_step_000128.pt"
    torch.save({"snapshot": {"stage": "sft", "step": 128, "data_cursor": 128}}, late_ckpt)
    plan_late = resolve_plan(
        "standard",
        PostTrainOverrides(stage="sft", sft_steps=129, parent="runs/base.pt", resume=str(late_ckpt), budget_usd=50.0),
    )
    fake_late = _FakeExecutor(sft_seg_spend=1.0)
    res_late = execute_orchestration(plan_late, dry_run=False, executor=fake_late)
    assert len(fake_late.calls) == 1
    assert fake_late.calls[0][2] == 129
    assert fake_late.calls[0][3] == str(late_ckpt)
    assert res_late.get("halted_reason") is None
    # Unique immutable attempt IDs per fresh run (Round 3 #22) & stage-invariant plan SHA (Round 3 #3)!
    res_late2 = execute_orchestration(plan_late, dry_run=False, executor=_FakeExecutor(sft_seg_spend=1.0))
    assert res_late["attempt_id"] != res_late2["attempt_id"]
    p_all = resolve_plan("lite", PostTrainOverrides(stage="all", parent="runs/base.pt"))
    p_rl_only = resolve_plan("lite", PostTrainOverrides(stage="rl", parent="runs/base.pt", resume=str(late_ckpt)))
    assert p_all.canonical_sha256() == p_rl_only.canonical_sha256()

    # Budget exhaustion BETWEEN stages halts cleanly before pref/rl/eval & preserves running_usd + build_receipt!
    ledger_over = tmp_path / "ledger_over.json"
    receipt_p = tmp_path / "build_receipt.json"
    _ = receipt_p.write_text(json.dumps({"cost_usd": 1.5}), encoding="utf-8")
    save_ledger(ledger_over, BudgetLedger(spent_usd=0.0, running_usd=2.0, build_receipt_usd=0.0))
    ns_std = build_arg_parser().parse_args(
        ["--tier", "standard", "--parent", "runs/base.pt", "--sft-steps", "64", "--budget-usd", "105"]
    )
    fake_over = _FakeExecutor(sft_seg_spend=101.0)
    res_over = execute_orchestration(
        plan_from_cli_args(ns_std),
        dry_run=False,
        ledger_path=ledger_over,
        build_receipt_path=receipt_p,
        executor=fake_over,
    )
    assert [c[0] for c in fake_over.calls] == ["sft"]
    assert "budget_exhausted_before_eval" in str(res_over.get("halted_reason", ""))
    saved_led = load_ledger(ledger_over)
    assert saved_led.running_usd == pytest.approx(2.0)
    assert saved_led.build_receipt_usd == pytest.approx(1.5)
    assert saved_led.spent_usd == pytest.approx(101.0)

    # Failed long_extension eval promotion halts cleanly instead of running 8K SFT on unextended parent!
    ns_max = build_arg_parser().parse_args(
        [
            "--tier",
            "max",
            "--parent",
            "runs/base_21b.pt",
            "--extension-resume",
            "runs/resume_160k.pt",
            "--sft-steps",
            "64",
            "--pref-steps",
            "32",
            "--rl-steps",
            "8",
            "--budget-usd",
            "300",
        ]
    )
    plan_max = plan_from_cli_args(ns_max)
    fake_ext_fail = _FakeExecutor(ext_promoted=False, ext_segments=2)
    res_ext_fail = execute_orchestration(plan_max, dry_run=False, executor=fake_ext_fail)
    # Multi-segment extension ran 2 segments (seg1 reset_data_cursor=True, seg2 reset_data_cursor=False) + paired eval!
    assert fake_ext_fail.ext_specs[0]["reset_data_cursor"] is True
    assert fake_ext_fail.ext_specs[1]["reset_data_cursor"] is False
    assert fake_ext_fail.ext_specs[1]["resume_from"] == "runs/ext_seg1.pt"
    assert [c[0] for c in fake_ext_fail.calls] == ["long_extension", "long_extension", "eval"]
    assert fake_ext_fail.calls[2][4] == "long_extension"
    assert res_ext_fail["halted_reason"] == "long_extension_not_promoted"

    # Full promoted Max chain: multi-seg long_extension -> eval -> sft -> eval (promoted) -> pref -> eval (rejected) -> rl (from sft!) -> eval (rejected -> final_parent stays sft!).
    ledger_p = tmp_path / "ledger.json"
    save_ledger(ledger_p, BudgetLedger(spent_usd=0.0, build_receipt_usd=2.0))
    fake = _FakeExecutor(ext_promoted=True, pref_promoted=False, rl_promoted=False, ext_segments=2)
    res = execute_orchestration(plan_max, dry_run=False, ledger_path=ledger_p, executor=fake)
    assert fake.ext_specs[0]["corpus_phase"] == "long_extension"
    assert fake.ext_specs[0]["reset_data_cursor"] is True
    assert fake.ext_specs[1]["reset_data_cursor"] is False
    assert [(c[0], c[1], c[4]) for c in fake.calls] == [
        ("long_extension", "runs/resume_160k.pt", None),
        ("long_extension", "runs/ext_seg1.pt", None),
        ("eval", "runs/ext_8k.pt", "long_extension"),
        ("sft", "runs/ext_8k.pt", None),
        ("eval", "runs/sft.pt", "sft"),
        ("pref", "runs/sft.pt", None),
        ("eval", "runs/pref.pt", "pref"),
        ("rl", "runs/sft.pt", None),
        ("eval", "runs/rl.pt", "rl"),
    ]
    # Rejected final RL eval MUST NOT leave `runs/rl.pt` as `final_parent` (Codex Round 2 #4),
    # and `final_spent_usd` includes `build_receipt_usd` (Codex Round 3 #2)!
    assert res["final_parent"] == "runs/sft.pt"
    assert load_ledger(ledger_p).spent_usd == pytest.approx(83.0)
    assert float(str(res["final_spent_usd"])) == pytest.approx(85.0)

    # ModalStageExecutor dynamically sizes GPU/CPU/RAM via `.with_options(...)` for BOTH long_extension and posttrain workers,
    # keeping frozen full `total_steps` while bounding `segment_end_step`!
    sized_calls: list[dict[str, object]] = []
    remote_payloads: list[dict[str, object]] = []

    class _MockFn:
        def remote(self, payload: dict[str, object], *, world_size: int = 1) -> dict[str, object]:
            remote_payloads.append({"payload": payload, "world_size": world_size})
            return {
                "checkpoint": "runs/seg.pt",
                "checkpoint_sha256": "f" * 64,
                "last_boundary_path": "runs/bound.pt",
                "promoted": False,
                "spend_usd": 3.0,
            }

    def _fake_with_options(**kwargs: object) -> _MockFn:
        sized_calls.append(dict(kwargs))
        return _MockFn()

    monkeypatch.setattr("tools.modal_posttrain.run_modal_posttrain_worker.with_options", _fake_with_options)
    monkeypatch.setattr("tools.modal_posttrain.run_modal_long_extension_segment.with_options", _fake_with_options)
    std_plan = resolve_plan("standard", PostTrainOverrides(sft_steps=300, parent="runs/base.pt"))
    modal_exec = ModalStageExecutor()
    seg_out = modal_exec.run_posttrain_segment(
        "sft",
        std_plan,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        attempt_dir="posttrain/t/sft",
        segment_end=128,
        resume_from=None,
    )
    assert sized_calls[-1]["gpu"] == "H100:4"
    assert sized_calls[-1]["cpu"] == pytest.approx(16.0)
    assert sized_calls[-1]["memory"] == 65_536
    assert cast("dict[str, object]", remote_payloads[-1]["payload"])["total_steps"] == 300
    assert cast("dict[str, object]", remote_payloads[-1]["payload"])["segment_end_step"] == 128
    assert float(str(seg_out["spend_usd"])) == pytest.approx(3.0)
    ext_out = modal_exec.run_long_extension_segment({"run_name": "ext"}, plan_max)
    assert float(str(ext_out["spend_usd"])) == pytest.approx(3.0)
    assert sized_calls[-1]["gpu"] == "H100:8"

    # Packaging check (Codex Round 2 #1): `aro.train.posttrain_worker` and `aro.train.posttrain_sandbox` NEVER import `tools.*`!
    import inspect  # noqa: PLC0415

    from aro.train import posttrain_sandbox, posttrain_worker  # noqa: PLC0415

    assert "tools." not in inspect.getsource(posttrain_worker)
    assert "tools." not in inspect.getsource(posttrain_sandbox)

    # Payload builder covers all stages and rejects unknown stage.
    for st in ("calibrate", "sft", "pref", "rl", "eval"):
        p = build_stage_worker_payload(st, std_plan, parent_path="runs/p.pt", parent_sha256=parent_sha, attempt_dir="a")
        assert p["stage"] == st
    with pytest.raises(ValueError, match="Unsupported post-training stage"):
        _ = build_stage_worker_payload("bad", std_plan, parent_path="runs/p.pt", parent_sha256=parent_sha, attempt_dir="a")

    ns_nop = build_arg_parser().parse_args(["--tier", "lite", "--stage", "sft"])
    with pytest.raises(ValueError, match="--parent"):
        _ = execute_orchestration(plan_from_cli_args(ns_nop), dry_run=False, executor=fake)


def test_round5_orchestrator_locked_restart_spend_resume_calibration_and_deadline(  # noqa: PLR0914, PLR0915
    tmp_path: Path,
) -> None:
    """Round 5 P0-2, P0-3, P1-1, P1-7, P1-8, P1-10, P1-11 regression tests."""
    import torch  # noqa: PLC0415

    # P0-2 (1): Locked rejection durably reverts `campaign_manifest.json` so restart returns baseline (NOT rejected RL!).
    probe_rej = LocalVolumeProbe(tmp_path / "p_rej")
    plan_lk = resolve_plan(
        "lite",
        PostTrainOverrides(
            stage="all",
            eval_panel="locked",
            sft_steps=2,
            pref_steps=2,
            rl_steps=2,
            parent="runs/base.pt",
            budget_usd=100.0,
        ),
    )

    fake_lk = _FakeExecutor(pref_promoted=False, rl_promoted=True, locked_promoted=False)
    res1 = execute_orchestration(plan_lk, dry_run=False, run_name="lk_rej", executor=fake_lk, volume_probe=probe_rej)
    assert res1["halted_reason"] == "locked_release_not_promoted"
    assert res1["final_parent"] == "runs/sft.pt"
    # Restarting the campaign returns the durably reverted baseline with ZERO eval calls!
    fake_restart = _FakeExecutor(pref_promoted=False, rl_promoted=True, locked_promoted=False)
    res2 = execute_orchestration(plan_lk, dry_run=False, run_name="lk_rej", executor=fake_restart, volume_probe=probe_rej)
    assert res2["final_parent"] == "runs/sft.pt"
    assert fake_restart.calls == []

    # P0-2 (2): Pending locked eval persisted before crash runs on restart instead of releasing unverified candidate!
    probe_pend = LocalVolumeProbe(tmp_path / "p_pend")
    probe_pend.write_json(
        "posttrain/lk_pend/campaign_manifest.json",
        {
            "run_name": "lk_pend",
            "plan_sha256": plan_lk.canonical_sha256(),
            "accepted_parent": "runs/sft.pt",
            "accepted_parent_sha256": "c" * 64,
            "dev_parent": "runs/rl.pt",
            "dev_parent_sha256": "f" * 64,
            "completed_stages": ["pref", "rl", "sft"],
            "pending_eval": None,
            "pending_locked_eval": {
                "stage": "rl",
                "candidate": "runs/rl.pt",
                "candidate_sha256": "f" * 64,
                "baseline": "runs/sft.pt",
                "baseline_sha256": "c" * 64,
            },
            "locked_baseline": "runs/sft.pt",
            "locked_baseline_sha256": "c" * 64,
            "locked_verdict": None,
        },
    )
    fake_pend = _FakeExecutor(rl_promoted=True)
    res_pend = execute_orchestration(plan_lk, dry_run=False, run_name="lk_pend", executor=fake_pend, volume_probe=probe_pend)
    assert [d["eval_panel_override"] for d in fake_pend.call_details] == ["locked"]
    assert res_pend["final_parent"] == "runs/rl.pt"

    # P0-2 (3): Pending-eval recovery for rejected `long_extension` MUST NOT mark `long_extension` complete!
    probe_ext = LocalVolumeProbe(tmp_path / "p_ext")
    plan_max_p = resolve_plan(
        "max",
        PostTrainOverrides(
            stage="all",
            extension_resume="runs/ext_160k.pt",
            sft_steps=2,
            pref_steps=2,
            rl_steps=2,
            parent="runs/base.pt",
            budget_usd=300.0,
        ),
    )
    probe_ext.write_json(
        "posttrain/ext_pend/campaign_manifest.json",
        {
            "run_name": "ext_pend",
            "plan_sha256": plan_max_p.canonical_sha256(),
            "accepted_parent": "runs/base.pt",
            "accepted_parent_sha256": "a" * 64,
            "completed_stages": [],
            "pending_eval": {"stage": "long_extension", "candidate": "runs/ext_8k.pt", "candidate_sha256": "b" * 64, "eval_panel": "dev"},
        },
    )
    fake_ext_pend = _FakeExecutor(ext_promoted=False)
    res_ext_pend = execute_orchestration(plan_max_p, dry_run=False, run_name="ext_pend", executor=fake_ext_pend, volume_probe=probe_ext)
    assert res_ext_pend["halted_reason"] == "long_extension_not_promoted"
    assert [c[0] for c in fake_ext_pend.calls] == ["eval"]
    man_after = probe_ext.read_json("posttrain/ext_pend/campaign_manifest.json")
    assert man_after is not None
    assert "long_extension" not in cast("list[object]", man_after["completed_stages"])

    # P0-3: `_result_spend_usd` ALWAYS enforces wall-clock lower bound + sandbox spend, AND `load_ledger` prefers volume ledger!
    std_p = resolve_plan("standard", PostTrainOverrides(parent="runs/base.pt"))
    sp_actual = mp_mod._result_spend_usd({"spend_usd": 0.10, "sandbox_spend_usd": 0.05}, std_p, stage="sft", wall_elapsed_s=120.0)  # pyright: ignore[reportPrivateUsage]
    expected_wall = (120.0 / 3600.0) * gpu_hourly_rate_usd("H100:4") * 4
    assert sp_actual == pytest.approx(expected_wall + 0.05, rel=1e-5)

    local_stale = tmp_path / "stale_ledger.json"
    save_ledger(local_stale, BudgetLedger(spent_usd=1.0))
    probe_led = LocalVolumeProbe(tmp_path / "vol_led")
    probe_led.write_json("posttrain/c1/campaign_ledger.json", {"spent_usd": 42.0, "running_usd": 3.0, "build_receipt_usd": 1.5})
    loaded_led = load_ledger(local_stale, probe=probe_led, volume_ledger_relpath="posttrain/c1/campaign_ledger.json")
    assert loaded_led.spent_usd == pytest.approx(42.0)
    assert loaded_led.running_usd == pytest.approx(3.0)

    # P1-1 & P1-7: Locked eval payload uses 128/256 independent worlds regardless of tier; payloads pass corpus/milestone!
    lite_p = resolve_plan("lite", PostTrainOverrides(parent="runs/base.pt"))
    lk_payload = build_stage_worker_payload(
        "eval",
        lite_p,
        parent_path="runs/sft.pt",
        parent_sha256="c" * 64,
        attempt_dir="att",
        eval_panel_override="locked",
        expected_corpus_manifest_hash="d" * 64,
        required_milestone="7b_qual",
    )
    assert lk_payload["eval_cases_per_domain"] == 128
    assert lk_payload["eval_grounded_cases"] == 256
    assert lk_payload["expected_corpus_manifest_hash"] == "d" * 64
    assert lk_payload["required_milestone"] == "7b_qual"
    sft_payload = build_stage_worker_payload("sft", lite_p, parent_path="runs/p.pt", parent_sha256="a" * 64, attempt_dir="a")
    assert "rl_max_new_tokens" not in sft_payload
    assert "sandbox_backend" not in sft_payload

    # P1-8: Resuming at completed stage boundary (`step == sft_steps`) recovers committed inference ckpt & runs pending eval!
    b_dir = tmp_path / "done_bound"
    b_dir.mkdir()
    plan_done = resolve_plan(
        "lite",
        PostTrainOverrides(stage="all", sft_steps=2, pref="off", rl_steps=2, parent="runs/base.pt", budget_usd=50.0),
    )
    res_ckpt = b_dir / "resume_step_000002.pt"
    inf_ckpt = b_dir / "checkpoint_step_000002.pt"
    torch.save({"snapshot": {"stage": "sft", "step": 2, "data_cursor": 2, "lineage_sha256": plan_done.canonical_sha256()}}, res_ckpt)
    torch.save({"summary": {"step": 2}}, inf_ckpt)
    plan_done_res = resolve_plan(
        "lite",
        PostTrainOverrides(
            stage="all",
            sft_steps=2,
            pref="off",
            rl_steps=2,
            parent="runs/base.pt",
            resume=str(res_ckpt),
            budget_usd=50.0,
        ),
    )
    fake_done = _FakeExecutor(rl_promoted=False)
    res_done = execute_orchestration(plan_done_res, dry_run=False, executor=fake_done)
    # MUST run SFT eval (on recovered `checkpoint_step_000002.pt`) and then RL from it — NEVER skip SFT eval!
    assert fake_done.calls[0][0] == "eval"
    assert fake_done.calls[0][1] == str(inf_ckpt)
    assert fake_done.calls[0][4] == "sft"
    assert fake_done.calls[1][0] == "rl"
    assert fake_done.calls[1][1] == str(inf_ckpt)
    assert res_done["final_parent"] == str(inf_ckpt)

    # P1-10: `auto_calibrate=True` runs calibration when no receipt exists and reads measured rates from stable campaign dir!
    probe_cal = LocalVolumeProbe(tmp_path / "p_cal")
    fake_cal = _FakeExecutor(pref_promoted=False, rl_promoted=False, cal_probe=probe_cal, cal_run_name="auto_c")
    _ = execute_orchestration(
        plan_done, dry_run=False, run_name="auto_c", executor=fake_cal, volume_probe=probe_cal, auto_calibrate=True
    )
    assert fake_cal.calls[0][0] == "calibrate"

    # P1-11: Orderly `wall_clock_deadline_reached` with resumable checkpoint continues to next segment (NOT fatal halt!).
    plan_dl = resolve_plan("lite", PostTrainOverrides(stage="sft", sft_steps=128, parent="runs/base.pt", budget_usd=25.0))
    fake_dl = _FakeExecutor(sft_seg_spend=1.0, sft_deadline_first_step=64)
    res_dl = execute_orchestration(plan_dl, dry_run=False, executor=fake_dl)
    assert res_dl.get("halted_reason") is None
    assert len(fake_dl.calls) == 2
    assert fake_dl.calls[1][3] == "runs/sft_dl_64.pt"


def test_codex_doublecheck_p0_and_p1_regressions(tmp_path: Path) -> None:  # noqa: PLR0914
    """Regression coverage for P0-1, P0-2, P0-4, P1-3, P1-4, P1-7, P1-8 from Codex double-check."""
    from pathlib import Path as _Path  # noqa: PLC0415

    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from tools.modal_build_posttrain import build_frozen_eval_exclusions  # noqa: PLC0415

    # P0-1: CPU probe image uses `mt.build_modal_image()` (same image spec as GPU image, with tokenizers/numpy).

    assert type(mp_mod._cpu_probe_image) is type(mp_mod._gpu_image)  # pyright: ignore[reportPrivateUsage]
    assert mp_mod.__file__ is not None
    assert "_cpu_probe_image = mt.build_modal_image()" in _Path(mp_mod.__file__).read_text(encoding="utf-8")

    # P0-2: Fresh $25 Lite campaign passes BOTH dry-run AND full auto-calibrated execution under $25!
    lite_plan = resolve_plan("lite", PostTrainOverrides(parent="runs/base.pt"))
    dry = execute_orchestration(lite_plan, dry_run=True)
    assert dry["admitted"] is True
    assert float(str(dry["projected_total_usd"])) == pytest.approx(22.86, abs=0.01)

    probe_lite = LocalVolumeProbe(tmp_path / "lite_cal_probe")
    probe_lite.write_json("posttrain/data/pt01/build_receipt.json", {"cost_usd": 0.16})

    class _LiteRealisticExecutor(_FakeExecutor):
        @override
        def run_posttrain_segment(
            self,
            stage: str,
            plan: PostTrainSpec,
            *,
            parent_path: str,
            parent_sha256: str | None,
            attempt_dir: str,
            segment_end: int | None = None,
            resume_from: str | None = None,
            eval_stage: str | None = None,
            eval_panel_override: str | None = None,
            baseline_path: str | None = None,
            baseline_sha256: str | None = None,
            timeout_s: int = 3_600,
            stop_deadline_s: int | None = None,
            checkpoint_interval_s: int = 600,
        ) -> dict[str, object]:
            out = super().run_posttrain_segment(
                stage,
                plan,
                parent_path=parent_path,
                parent_sha256=parent_sha256,
                attempt_dir=attempt_dir,
                segment_end=segment_end,
                resume_from=resume_from,
                eval_stage=eval_stage,
                eval_panel_override=eval_panel_override,
                baseline_path=baseline_path,
                baseline_sha256=baseline_sha256,
                timeout_s=timeout_s,
                stop_deadline_s=stop_deadline_s,
                checkpoint_interval_s=checkpoint_interval_s,
            )
            spend_by_stage = {"calibrate": 0.50, "sft": 3.58, "pref": 2.24, "rl": 2.40, "eval": 1.00}
            out["spend_usd"] = spend_by_stage[stage]
            if stage == "calibrate":
                probe_lite.write_json(
                    "posttrain/lite_auto/calibration_receipt.json",
                    {
                        "short_sft_pos_per_s": 3000.0,
                        "long_sft_pos_per_s": 800.0,
                        "pref_pos_per_s": 2400.0,
                        "rl_action_tok_per_s": 280.0,
                        "observed_mean_gen_tokens": 256.0,
                        "truncated_by_deadline": False,
                    },
                )
            return out

    fake_lite = _LiteRealisticExecutor(pref_promoted=True, rl_promoted=True)
    res_lite = execute_orchestration(
        lite_plan,
        dry_run=False,
        run_name="lite_auto",
        executor=fake_lite,
        volume_probe=probe_lite,
        auto_calibrate=True,
    )
    assert res_lite.get("halted_reason") is None
    assert [c[0] for c in fake_lite.calls] == ["calibrate", "sft", "sft", "eval", "pref", "eval", "rl", "eval"]
    assert res_lite["final_parent"] == "runs/rl.pt"

    # P1-7: `_load_calibration_rates` carries `observed_mean_gen_tokens` into RL repricing and ignores truncated receipts!
    probe_reprice = LocalVolumeProbe(tmp_path / "reprice")
    probe_reprice.write_json(
        "posttrain/r512/calibration_receipt.json",
        {
            "short_sft_pos_per_s": 3000.0,
            "long_sft_pos_per_s": 800.0,
            "pref_pos_per_s": 2400.0,
            "rl_action_tok_per_s": 280.0,
            "observed_mean_gen_tokens": 512.0,
            "truncated_by_deadline": False,
        },
    )
    rates_512 = mp_mod._load_calibration_rates(lite_plan, probe_reprice, "r512")  # pyright: ignore[reportPrivateUsage]
    assert rates_512 is not None
    assert rates_512.rl_mean_gen_tokens == pytest.approx(512.0)
    assert estimate(lite_plan, rates_512).rl.usd == pytest.approx(4.79, abs=0.01)
    probe_reprice.write_json(
        "posttrain/rtrunc/calibration_receipt.json",
        {"short_sft_pos_per_s": 3000.0, "rl_action_tok_per_s": 280.0, "truncated_by_deadline": True},
    )
    assert mp_mod._load_calibration_rates(lite_plan, probe_reprice, "rtrunc") is None  # pyright: ignore[reportPrivateUsage]

    # P1-8: Eval payload sets `public_eval_max_examples=128` for dev and `0` for locked!
    dev_ev = build_stage_worker_payload(
        "eval", lite_plan, parent_path="runs/sft.pt", parent_sha256="a" * 64, attempt_dir="a", eval_panel_override="dev"
    )
    lk_ev = build_stage_worker_payload(
        "eval", lite_plan, parent_path="runs/sft.pt", parent_sha256="a" * 64, attempt_dir="a", eval_panel_override="locked"
    )
    assert dev_ev["public_eval_max_examples"] == 128
    assert lk_ev["public_eval_max_examples"] == 0

    # P0-4 + P1-3 + P1-4: Real populated build exclusions verify cleanly, cover 256/256 locked grounding prompts,
    # and locked math panel has 128 distinct canonical problems all present in frozen exclusions!
    tok_path = _write_tiny_tokenizer(tmp_path / "tok_pt.json")
    man_fix, _ = build_posttrain_release(
        tier="lite",
        build_id="pt_excl_check",
        tokenizer_path=tok_path,
        out_root=tmp_path,
        local_count_per_domain=4,
        is_fixture=True,
    )
    loaded_excl = posttrain_worker._load_build_exclusions(  # pyright: ignore[reportPrivateUsage]
        tmp_path / "posttrain" / "fixtures" / "pt_excl_check",
        manifest=man_fix,
    )
    assert len(loaded_excl) > 0

    from aro.data.scaling_corpus import load_verified_tokenizer  # noqa: PLC0415

    tok = load_verified_tokenizer(tok_path)
    frozen_128 = build_frozen_eval_exclusions(tok, seed=42, cases_per_domain=128, grounded_budgets=(256,))
    lk_panel, lk_tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="lk_check",
        panel_kind="locked",
        cases_per_domain=128,
        seed=42,
        max_new_tokens=32,
        grounded_budget=256,
        model_max_seq_len=2048,
    )
    lk_grounded = [lk_tasks[c.case_id] for c in lk_panel.cases if c.domain == "grounding"]
    assert len(lk_grounded) == 256
    assert sum(1 for t in lk_grounded if task_prompt_fingerprint(t) in frozen_128) == 256

    lk_math = [lk_tasks[c.case_id] for c in lk_panel.cases if c.domain == "math"]
    assert len(lk_math) == 128
    assert len({str(t.private_key["canonical_key"]) for t in lk_math}) == 128
    assert sum(1 for t in lk_math if task_prompt_fingerprint(t) in frozen_128) == 128


def test_p1_3_locked_lite_192_campaign_completes_under_25_usd(tmp_path: Path) -> None:
    """A 192-step locked Lite campaign under $25 completes all dev screens + locked eval without double-charging."""
    locked_plan = resolve_plan(
        "lite",
        PostTrainOverrides(
            sft_steps=192,
            eval_panel="locked",
            parent="runs/base.pt",
            budget_usd=25.0,
        ),
    )
    probe = LocalVolumeProbe(tmp_path / "locked_lite_probe")
    probe.write_json("posttrain/data/pt01/build_receipt.json", {"cost_usd": 0.16})

    class _LockedLiteExecutor(_FakeExecutor):
        @override
        def run_posttrain_segment(
            self,
            stage: str,
            plan: PostTrainSpec,
            *,
            parent_path: str,
            parent_sha256: str | None,
            attempt_dir: str,
            segment_end: int | None = None,
            resume_from: str | None = None,
            eval_stage: str | None = None,
            eval_panel_override: str | None = None,
            baseline_path: str | None = None,
            baseline_sha256: str | None = None,
            timeout_s: int = 3_600,
            stop_deadline_s: int | None = None,
            checkpoint_interval_s: int = 600,
        ) -> dict[str, object]:
            out = super().run_posttrain_segment(
                stage,
                plan,
                parent_path=parent_path,
                parent_sha256=parent_sha256,
                attempt_dir=attempt_dir,
                segment_end=segment_end,
                resume_from=resume_from,
                eval_stage=eval_stage,
                eval_panel_override=eval_panel_override,
                baseline_path=baseline_path,
                baseline_sha256=baseline_sha256,
                timeout_s=timeout_s,
                stop_deadline_s=stop_deadline_s,
                checkpoint_interval_s=checkpoint_interval_s,
            )
            if stage == "eval" and eval_panel_override == "locked":
                out["spend_usd"] = 2.55
            else:
                out["spend_usd"] = {"sft": 2.68, "pref": 2.24, "rl": 2.40, "eval": 1.20}[stage]
            return out

    fake = _LockedLiteExecutor(pref_promoted=True, rl_promoted=True, locked_promoted=True)
    res = execute_orchestration(
        locked_plan,
        dry_run=False,
        run_name="lite_locked_192",
        executor=fake,
        volume_probe=probe,
    )
    assert res.get("halted_reason") is None
    eval_panels = [d["eval_panel_override"] for d in fake.call_details if d["stage"] == "eval"]
    assert eval_panels == ["dev", "dev", "dev", "locked"]
    assert res["final_parent"] == "runs/rl.pt"


def test_posttrain_worker_cuda_microbatch_and_chunk_defaults() -> None:
    """CUDA post-training packs 8,192-token microbatches and 1,024-position readout chunks by default."""
    import torch  # noqa: PLC0415

    from aro.train import posttrain_worker as pw  # noqa: PLC0415

    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    assert pw._default_micro_windows(512, 128, cuda_dev, {}) == 16  # pyright: ignore[reportPrivateUsage]
    assert pw._default_micro_windows(2048, 32, cuda_dev, {}) == 4  # pyright: ignore[reportPrivateUsage]
    assert pw._default_micro_windows(512, 128, cpu_dev, {}) == 1  # pyright: ignore[reportPrivateUsage]
    assert pw._default_micro_windows(512, 128, cuda_dev, {"micro_batch_windows": 2}) == 2  # pyright: ignore[reportPrivateUsage]
    assert pw._default_micro_pairs(2048, 32, cuda_dev, {}) == 4  # pyright: ignore[reportPrivateUsage]
    assert pw._default_micro_pairs(2048, 32, cpu_dev, {}) == 1  # pyright: ignore[reportPrivateUsage]
    assert pw._default_micro_pairs(2048, 32, cuda_dev, {"micro_batch_pairs": 2}) == 2  # pyright: ignore[reportPrivateUsage]
    assert pw._default_chunk_size(cuda_dev, {}) == 1024  # pyright: ignore[reportPrivateUsage]
    assert pw._default_chunk_size(cpu_dev, {}) == 256  # pyright: ignore[reportPrivateUsage]
    assert pw._default_chunk_size(cuda_dev, {"chunk_size": 512}) == 512  # pyright: ignore[reportPrivateUsage]


def test_pending_eval_resume_does_not_double_count_stage_or_eval(tmp_path: Path) -> None:
    """Resuming a stage waiting on `pending_eval` excludes its completed training and avoids double-charging its eval slot."""
    probe = LocalVolumeProbe(tmp_path / "vol")
    plan = resolve_plan(
        "lite",
        PostTrainOverrides(
            sft_steps=192,
            eval_panel="locked",
            parent="runs/base.pt",
            parent_sha256="a" * 64,
            budget_usd=25.0,
        ),
    )
    probe.write_json(
        "posttrain/pend_sft/campaign_manifest.json",
        {
            "run_name": "pend_sft",
            "plan_sha256": plan.canonical_sha256(),
            "accepted_parent": "runs/base.pt",
            "accepted_parent_sha256": "a" * 64,
            "completed_stages": [],
            "pending_eval": {
                "stage": "sft",
                "candidate": "runs/sft_192.pt",
                "candidate_sha256": "b" * 64,
                "eval_panel": "dev",
            },
        },
    )
    probe.write_json(
        "posttrain/pend_sft/campaign_ledger.json",
        {"spent_usd": 4.65, "running_usd": 0.0, "build_receipt_usd": 0.12},
    )

    class _RealisticLiteExec(_FakeExecutor):
        @override
        def run_posttrain_segment(
            self,
            stage: str,
            plan: PostTrainSpec,
            *,
            parent_path: str,
            parent_sha256: str | None,
            attempt_dir: str,
            segment_end: int | None = None,
            resume_from: str | None = None,
            eval_stage: str | None = None,
            eval_panel_override: str | None = None,
            baseline_path: str | None = None,
            baseline_sha256: str | None = None,
            timeout_s: int = 3600,
            stop_deadline_s: int | None = None,
            checkpoint_interval_s: int = 600,
        ) -> dict[str, object]:
            out = super().run_posttrain_segment(
                stage,
                plan,
                parent_path=parent_path,
                parent_sha256=parent_sha256,
                attempt_dir=attempt_dir,
                segment_end=segment_end,
                resume_from=resume_from,
                eval_stage=eval_stage,
                eval_panel_override=eval_panel_override,
                baseline_path=baseline_path,
                baseline_sha256=baseline_sha256,
                timeout_s=timeout_s,
                stop_deadline_s=stop_deadline_s,
                checkpoint_interval_s=checkpoint_interval_s,
            )
            out["spend_usd"] = 1.0
            return out

    fake = _RealisticLiteExec(pref_promoted=True, rl_promoted=True, locked_promoted=True)
    res = execute_orchestration(
        plan,
        dry_run=False,
        run_name="pend_sft",
        executor=fake,
        volume_probe=probe,
    )
    est = cast("dict[str, object]", res["estimate"])
    sft_est = cast("dict[str, object]", est["sft"])
    cal_est = cast("dict[str, object]", est["calibration_eval"])
    assert float(str(sft_est["usd"])) == pytest.approx(0.0)
    assert float(str(cal_est["wall_hours"])) == pytest.approx(0.75 * 1.25 + 0.5)
    assert res.get("halted_reason") is None
    assert [c[0] for c in fake.calls] == ["eval", "pref", "eval", "rl", "eval", "eval"]
