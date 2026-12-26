"""Tests for Modal post-training builder & orchestrator CLIs, dynamic sizing, budget re-admission, and handoff."""

from __future__ import annotations

import ast
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, override

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.benchmark_registry import write_verified_posttrain_suite
from aro.data.chat_format import V5_SPECIAL_TOKENS, ChatConversation, ChatTurn
from aro.data.posttrain_data import (
    SFT_BUILD_POLICY,
    BucketStats,
    PostTrainManifest,
    build_receipt_digest,
    read_verified_code_config,
    verify_build,
)
from aro.data.scaling_corpus import sha256_file
from aro.data.sota_corpus import BenchmarkFirewall, ExactDocDeduplicator
from aro.data.v5_recipe import route_v5_group_split
from aro.data.v5_stage_helpers import conv_firewall_text
from aro.train.posttrain_config import (
    DEFAULT_DATA_CONFIG_PATH,
    BudgetLedger,
    PhaseBudgets,
    PostTrainSpec,
    ScheduledJob,
    admit,
    estimate,
    gpu_hourly_rate_usd,
    load_data_config,
)
from tools import modal_posttrain as mp_mod
from tools.modal_build_posttrain import (
    build_posttrain_release,
    passes_v5_firewall_and_holdout,
)
from tools.modal_posttrain import (
    LocalVolumeProbe,
    ModalStageExecutor,
    ReleaseInspection,
    build_arg_parser,
    build_stage_worker_payload,
    execute_orchestration,
    load_cli_config,
    load_ledger,
    main,
    save_ledger,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from aro.data.posttrain_sources import SourceSpec


def _spec(**overrides: object) -> PostTrainSpec:
    """Construct a 2K `PostTrainSpec` with explicit fields for orchestration tests."""
    base = PostTrainSpec(
        stage="all",
        gpu="H100:4",
        max_seq_len=2048,
        sft_steps=1_024,
        sft_scored_tokens=33_554_432,
        pref_method="simpo",
        pref_pairs=2_048,
        pref_batch_pairs=32,
        rl_prompts=1_024,
        group_size=4,
        rl_prompts_per_batch=16,
        rl_max_new_tokens=1_024,
        budget_ceiling_usd=60.0,
        phase_budgets=PhaseBudgets(sft=40.0, pref=10.0, rl=15.0, eval=15.0, calibration=5.0),
    )
    eff = dict(overrides)
    if "sft_steps" in eff and "sft_scored_tokens" not in eff:
        eff["sft_scored_tokens"] = None
    if eff.get("pref_method") == "off" and "pref_pairs" not in eff:
        eff["pref_pairs"] = 0
    return replace(base, **eff)  # type: ignore[arg-type]


def _ext_8k_spec(**overrides: object) -> PostTrainSpec:
    """Construct an 8K `long_extension='run'` `PostTrainSpec` for orchestration tests."""
    base = PostTrainSpec(
        stage="all",
        gpu="H100:8",
        max_seq_len=8192,
        long_extension="run",
        extra_pretrain_tokens=524_288_000,
        sft_steps=4_096,
        sft_scored_tokens=134_217_728,
        long_sft_fraction=0.125,
        pref_method="simpo",
        pref_pairs=12_288,
        pref_batch_pairs=32,
        rl_prompts=2_048,
        group_size=8,
        rl_prompts_per_batch=16,
        rl_max_new_tokens=3_072,
        budget_ceiling_usd=450.0,
        phase_budgets=PhaseBudgets(sft=220.0, pref=30.0, rl=60.0, long_extension=90.0, eval=40.0, calibration=15.0),
    )
    eff = dict(overrides)
    if "sft_steps" in eff and "sft_scored_tokens" not in eff:
        eff["sft_scored_tokens"] = None
    if eff.get("pref_method") == "off" and "pref_pairs" not in eff:
        eff["pref_pairs"] = 0
    return replace(base, **eff)  # type: ignore[arg-type]


def _write_temp_campaign_config(
    cfg_dir: Path,
    *,
    stage: str = "sft",
    eval_after: str = "dev",
) -> Path:
    """Write a self-contained schema-valid post-training config bundle into `cfg_dir`."""
    cfg_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {
        "data.json": {
            "sft_scored_tokens": 33_554_432,
            "pref_pairs": 2_048,
            "max_seq_len": 2048,
            "include_long_buckets": False,
            "batch_positions": 65_536,
            "world_size": 4,
            "local_seed_offset": 0,
            "tokenizer_relpath": "scaling_v5/sota_v5_21b/b01/tokenizer.json",
            "firewall_relpath": "scaling_v5/sota_v5_21b/b01/firewall_bin",
            "share_tolerance": 0.01,
            "max_local_scored_share": 0.38,
            "max_local_record_share": 0.65,
            "max_local_code_examples": 60_000,
            "opencodeinstruct_concise_share": 0.9,
            "min_concise_python_share": 0.75,
            "min_closed_tool_loop_share": 0.75,
            "min_local_pref_share": 0.2,
            "domain_shares": {
                "chat": 0.35,
                "code": 0.25,
                "reasoning": 0.05,
                "math": 0.20,
                "tools": 0.075,
                "grounded": 0.075,
            },
            "hf_source_shares": {
                "chat": {"smoltalk2_magpie": 0.25},
                "code": {"magicoder_oss": 0.20},
                "reasoning": {"openthoughts3": 0.05},
                "math": {"openmathinstruct2": 0.15},
                "tools": {"synth_apigen": 0.025},
                "grounded": {"hotpotqa": 0.025},
            },
            "magicoder_python_share": 0.01,
            "magicoder_non_python_share": 0.03,
            "local_shares": {
                "chat": 0.05,
                "code": 0.05,
                "math": 0.05,
                "tools": 0.05,
                "grounded": 0.05,
            },
            "local_python_tool_share": 0.01,
        },
        "sft.json": {
            "scored_tokens": 33_554_432,
            "steps": None,
            "batch_positions": 65_536,
            "fp8": "off",
            "long_sft_fraction": 0.0,
            "lr": 2.0e-5,
        },
        "pref.json": {
            "method": "simpo",
            "pairs": 2_048,
            "batch_pairs": 32,
            "slot_positions": 2_048,
            "lr": 3.0e-6,
        },
        "rl.json": {
            "prompts": 512,
            "group_size": 4,
            "prompts_per_batch": 16,
            "mean_gen_tokens": 256,
            "max_new_tokens": 1_024,
            "kl_coeff": 0.0,
            "lr": 3.0e-6,
            "default_action_tok_per_s": 1_200.0,
            "pilot_batches": 8,
            "pilot_min_mixed_frac": 0.25,
        },
        "eval.json": {
            "panel": "dev",
            "eval_after": eval_after,
            "dev_cases_per_domain": 32,
            "max_new_tokens": 1_024,
            "public_examples": 128,
            "calibrate_for": "sft",
            "reference_checkpoint": None,
            "reference_sha256": None,
            "reference_report_path": None,
        },
        "campaign.json": {
            "run_name": "test_campaign",
            "build_id": "pt_cd2_v4",
            "stage": stage,
            "gpu": "H100:4",
            "max_seq_len": 2048,
            "seed": 42,
            "parent_path": "runs/base.pt",
            "parent_sha256": "a" * 64,
            "expected_corpus_manifest_hash": "b" * 64,
            "tokenizer_relpath": "scaling_v5/sota_v5_21b/b01/tokenizer.json",
            "required_milestone": "21b",
            "long_extension": "off",
            "extension_resume": None,
            "extra_pretrain_tokens": 0,
            "emb_lr_scale": 1.0,
            "radial_lr_scale": 1.0,
            "res_alpha_lr_scale": 1.0,
            "role_pairs_lr_scale": 1.0,
            "cpu_build_hours": 0.5,
            "extra_cpu_sandbox_usd": 2.0,
            "budget_ceiling_usd": 100.0,
            "phase_budgets": {
                "sft": 60.0,
                "pref": 20.0,
                "rl": 30.0,
                "long_extension": None,
                "eval": 20.0,
                "calibration": 10.0,
            },
            "data_config": "data.json",
            "sft_config": "sft.json",
            "pref_config": "pref.json",
            "rl_config": "rl.json",
            "eval_config": "eval.json",
        },
    }
    for fname, payload in files.items():
        _ = (cfg_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return cfg_dir / "campaign.json"


class _StubReleaseProbe(LocalVolumeProbe):
    """Test-only `LocalVolumeProbe` providing a verified synthetic manifest for the default build ID."""

    def __init__(
        self,
        root: Path | None = None,
        *,
        stub_build_id: str = "pt_cd2_v4",
        resolved_sft_steps: int | None = None,
        manifest_sha256: str = "",
        tested_code_config_sha256: str | None = None,
    ) -> None:
        super().__init__(root)
        self._stub_build_id: str = stub_build_id
        self._resolved_sft_steps: int | None = resolved_sft_steps
        self._manifest_sha256: str = manifest_sha256
        self._tested_code_config_sha256: str | None = tested_code_config_sha256

    @override
    def inspect_release(
        self,
        build_relpath: str,
        *,
        target_scored_tokens: int | None = None,
        batch_positions: int | None = None,
        world_size: int | None = None,
        max_seq_len: int | None = None,
        long_fraction: float | None = None,
    ) -> ReleaseInspection | None:
        real = super().inspect_release(
            build_relpath,
            target_scored_tokens=target_scored_tokens,
            batch_positions=batch_positions,
            world_size=world_size,
            max_seq_len=max_seq_len,
            long_fraction=long_fraction,
        )
        if real is not None:
            return real
        if Path(build_relpath).name != self._stub_build_id:
            return None
        manifest = PostTrainManifest(
            build_id=self._stub_build_id,
            tokenizer_sha256="t" * 64,
            buckets={
                2048: BucketStats(2048, 200_000, 200_000 * 2048, 200_000 * 2048, 1.0, 200_000 * 1024, "", "", ""),
                8192: BucketStats(8192, 50_000, 50_000 * 8192, 50_000 * 8192, 1.0, 50_000 * 4096, "", "", ""),
            },
            domain_scored_tokens={"chat": 1},
            unique_groups=1,
            dropped_duplicates=0,
            dropped_firewall=0,
            dropped_overlength=0,
            pref_pairs=16_384,
            pref_slot_len=2048,
            pref_ids_sha256="",
            pref_chosen_mask_sha256="",
            pref_rejected_mask_sha256="",
        )
        return ReleaseInspection(
            manifest=manifest,
            manifest_sha256=self._manifest_sha256,
            resolved_sft_steps=self._resolved_sft_steps if target_scored_tokens is not None else None,
            tested_code_config_sha256=self._tested_code_config_sha256,
        )


def _write_verified_mock_public_cache(cache_dir: Path) -> Path:
    """Create a minimal SHA-256 + revision verified 4-suite public benchmark cache dir for production build tests."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    suites: dict[str, list[dict[str, object]]] = {
        "ifeval": [
            {
                "key": 901,
                "prompt": "Write a friendly letter to your neighbor about recycling plastic bottles without using commas.",
            }
        ],
        "gsm8k": [
            {
                "question": "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins with 4. She sells the remainder at $2 per egg.",
                "answer": "16 - 3 - 4 = 9 eggs. 9 * 2 = 18. #### 18",
            }
        ],
        "openai_humaneval": [
            {
                "task_id": "HumanEval/0",
                "prompt": "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n",
                "canonical_solution": "    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for j, b in enumerate(numbers) if i != j)\n",
                "test": "def check(candidate):\n    assert candidate([1.0, 2.0, 3.9, 4.0], 0.3) is True\n",
            }
        ],
        "mbpp": [
            {
                "task_id": 11,
                "text": "Write a function to swap two numbers.",
                "code": "def swap_nums(a, b):\n    return b, a\n",
                "test_list": ["assert swap_nums(1, 2) == (2, 1)"],
                "test_setup_code": "",
            }
        ],
    }
    for task, items in suites.items():
        _ = write_verified_posttrain_suite(cache_dir, task, items)
    return cache_dir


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
        sft_promoted: bool = True,
        pref_promoted: bool = False,
        rl_promoted: bool = True,
        sft_seg_spend: float = 10.0,
        ext_seg_spend: float = 25.0,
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
        self._sft_promoted: bool = sft_promoted
        self._pref_promoted: bool = pref_promoted
        self._rl_promoted: bool = rl_promoted
        self._sft_seg_spend: float = sft_seg_spend
        self._ext_seg_spend: float = ext_seg_spend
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
        start_step = int(str(spec_payload.get("expected_parent_step") or 0))
        target_steps = int(str(spec_payload.get("target_steps") or (start_step + self._ext_segments * 128)))
        total_steps = max(1, target_steps - start_step)
        end_step = start_step + (total_steps * self._ext_done) // max(1, self._ext_segments)
        return {
            "completed": done,
            "end_step": end_step,
            "resume_checkpoint_path": f"runs/ext_seg{self._ext_done}.pt",
            "saved_milestones": ["runs/ext_8k.pt"] if done else [],
            "final_checkpoint_path": "runs/ext_8k.pt" if done else "",
            "final_checkpoint_sha256": "b" * 64 if done else "",
            "spend_usd": self._ext_seg_spend,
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
                {
                    "gpu": plan.gpu,
                    "sft_fp8": plan.sft_fp8,
                    "max_seq_len": plan.max_seq_len,
                    "parent_sha256": parent_sha256 or ("a" * 64),
                    "build_id": plan.build_id,
                    "world_size": plan.world_size,
                    "batch_positions": plan.sft_batch_positions,
                    "lineage_sha256": plan.phase_canonical_sha256("calibrate", effective_parent_sha=parent_sha256),
                    "probes_executed": ["sft", "rl", "eval"],
                    "final_loss": 2.5,
                    "short_sft_pos_per_s": 4000.0,
                    "long_sft_pos_per_s": 1000.0,
                    "rl_action_tok_per_s": 300.0,
                },
            )
        if stage == "eval":
            promoted = True
            if eval_stage == "long_extension":
                promoted = self._ext_promoted
            elif eval_stage == "sft":
                promoted = self._sft_promoted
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


def test_holdout_routes_intermediate_calls_and_text_as_complete_examples() -> None:
    """A training-routed full trajectory must never contain a held-out assistant prefix."""
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_tool_world,
        make_tool_world_reference_conversation,
    )

    def is_train(conv: ChatConversation) -> bool:
        digest = ExactDocDeduplicator.content_digest(conv_firewall_text(conv), preserve_code_format=False)
        return route_v5_group_split(digest, is_capability=True) == "train"

    seen: set[str] = set()
    for seed in range(500):
        trace = make_tool_world_reference_conversation(make_tool_world(seed))
        full = ChatConversation(turns=(*trace.turns, ChatTurn("user", "Thanks"), ChatTurn("assistant", "Any time.")))
        if not is_train(full):
            continue
        prefixes = [
            ChatConversation(turns=trace.turns[:end], call_only=bool(turn.tool_calls))
            for end, turn in enumerate(trace.turns, start=1)
            if turn.role == "assistant"
        ]
        for idx, prefix in enumerate(prefixes):
            if not is_train(prefix):
                seen.add(("first" if idx == 0 else "later") if prefix.call_only else "text")
                assert not passes_v5_firewall_and_holdout(prefix, None)
                assert not passes_v5_firewall_and_holdout(full, None)
                break
        else:
            seen.add("clean")
            assert passes_v5_firewall_and_holdout(full, None)
        if len(seen) == 4:
            break
    assert seen == {"clean", "first", "later", "text"}


def test_v7_calibration_prices_the_resolved_schedule_only_for_the_matching_recipe(tmp_path: Path) -> None:
    cfg = load_cli_config(build_arg_parser().parse_args(["--dry-run"]))
    calibration = load_cli_config(build_arg_parser().parse_args(["--stage", "calibrate", "--dry-run"]))
    spec = cfg.spec
    assert spec.tested_code_config_sha256 == cfg.data_config.canonical_sha256()
    assert calibration.run_name == cfg.run_name
    assert calibration.spec.calibrate_for == "sft"
    probe = _StubReleaseProbe(
        tmp_path,
        stub_build_id=spec.build_id,
        resolved_sft_steps=4062,
        tested_code_config_sha256=spec.tested_code_config_sha256,
    )

    def preview(plan: PostTrainSpec) -> dict[str, object]:
        return execute_orchestration(plan, dry_run=True, run_name=cfg.run_name, volume_probe=probe)

    assert preview(calibration.spec)["admitted"] is True
    with pytest.raises(ValueError, match="seed"):
        _ = preview(replace(calibration.spec, seed=calibration.spec.seed + 1))
    dry = preview(spec)
    assert dry["admitted"] is False
    assert "--stage calibrate" in str(dry["reason"])
    assert cast("dict[str, object]", dry["plan"])["sft_steps"] == 4062
    path = f"posttrain/{cfg.run_name}/calibration_receipt.json"
    receipt: dict[str, object] = {
        "gpu": spec.gpu,
        "sft_fp8": spec.sft_fp8,
        "max_seq_len": spec.max_seq_len,
        "parent_sha256": spec.parent_sha256,
        "build_id": spec.build_id,
        "world_size": spec.world_size,
        "batch_positions": spec.sft_batch_positions,
        "lineage_sha256": calibration.spec.phase_canonical_sha256("calibrate"),
        "probes_executed": ["sft"],
        "short_sft_pos_per_s": 20_000.0,
        "final_loss": 1.0,
    }
    probe.write_json(path, receipt)
    assert preview(spec)["admitted"] is True
    other = replace(spec, tested_code_config_sha256="a" * 64)
    probe.write_json(path, {**receipt, "lineage_sha256": other.phase_canonical_sha256("calibrate")})
    assert preview(spec)["admitted"] is False


def test_tested_code_release_is_bound_to_the_verified_manifest_and_recipe(tmp_path: Path) -> None:
    from tools import modal_build_posttrain as builder  # noqa: PLC0415

    cfg = load_data_config(DEFAULT_DATA_CONFIG_PATH)
    cfg_sha = cfg.canonical_sha256()
    probe = _StubReleaseProbe(tmp_path)
    release = probe.inspect_release("posttrain/data/pt_cd2_v4")
    assert release is not None
    manifest = replace(
        release.manifest,
        domain_scored_tokens={"code": 63},
        code_lang_scored_tokens={"python": 63},
        scored_tokens_by_source={"opencodeinstruct": 60, "local_code": 3},
        total_records=6,
        local_records=1,
    )
    stats = {
        "accepted": 5, "scored_tokens": 60, "tested_rows": 5, "tested_scored_tokens": 60,
        "prompt_tested_rows": 2, "prompt_assertions": 2, "distinct_solutions": 5, "max_solution_repeats": 1,
    }
    receipt = {
        "build_id": manifest.build_id,
        "seed": manifest.seed,
        "sft_build_policy": SFT_BUILD_POLICY,
        "manifest_digest": build_receipt_digest(manifest),
        "data_config_sha256": cfg_sha,
        "public_contamination": {"capability_panel_sha256": cfg.capability_panel_sha256},
        "decoded_shard_public_clearance": {"checked_sft_records": 6, "hits": 0},
        "quarantine": {"opencodeinstruct": stats},
    }
    path = tmp_path / "build_receipt.json"
    assert read_verified_code_config(tmp_path, manifest) is None
    _ = path.write_text(json.dumps(receipt), encoding="utf-8")
    assert read_verified_code_config(tmp_path, manifest) == cfg_sha
    assert read_verified_code_config(tmp_path, replace(manifest, tokenizer_sha256="0" * 64)) is None
    builder._require_admission_receipt(manifest, cfg, receipt)  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="capability panel"):
        builder._require_admission_receipt(manifest, cfg, {**receipt, "public_contamination": {}})  # pyright: ignore[reportPrivateUsage]
    for clearance in ({}, {"checked_sft_records": 5, "hits": 0}, {"checked_sft_records": 6, "hits": 1}):
        _ = path.write_text(json.dumps({**receipt, "decoded_shard_public_clearance": clearance}), encoding="utf-8")
        assert read_verified_code_config(tmp_path, manifest) is None
    for broken in (
        *({k: v for k, v in stats.items() if k != key} for key in stats),
        *({**stats, key: stats[key] - 1} for key in stats if key != "prompt_tested_rows"),
        {**stats, "tested_rows": 4, "accepted": 4},
        {**stats, "prompt_tested_rows": 0},
        {**stats, "distinct_solutions": 1, "max_solution_repeats": 5},
        {**stats, "max_solution_repeats": 2},
    ):
        _ = path.write_text(json.dumps({**receipt, "quarantine": {"opencodeinstruct": broken}}), encoding="utf-8")
        assert read_verified_code_config(tmp_path, manifest) is None
    strict = _spec(stage="sft", tested_code_config_sha256=cfg_sha)
    payload = build_stage_worker_payload(
        "sft", strict, parent_path="runs/p.pt", parent_sha256="a" * 64, attempt_dir="a"
    )
    assert payload["tested_code_config_sha256"] == cfg_sha
    with pytest.raises(ValueError, match="imported Python test coverage"):
        _ = execute_orchestration(strict, dry_run=True, volume_probe=probe)


def test_modal_build_fixture_and_production_two_phase_gates(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fixture vs production builds use canonical tokenizer SHA, two-phase publish, reuse validation, and HF ingestion."""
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
    # These legacy row-count fixtures exercise Magicoder and preference pairs.
    base_data_cfg = load_data_config(DEFAULT_DATA_CONFIG_PATH.with_name("data.json"))
    man, receipt = build_posttrain_release(
        data_cfg=base_data_cfg,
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
        data_cfg=base_data_cfg,
        build_id="pt_unit",
        tokenizer_path=tok_path,
        out_root=tmp_path,
        local_count_per_domain=4,
        is_fixture=True,
    )
    assert receipt2["reused"] is True
    assert receipt2["sft_build_policy"] == receipt["sft_build_policy"]
    assert man2 == man

    # Reuse rejects mismatched data_cfg, seed, or tokenizer SHA.
    alt_data_cfg = replace(base_data_cfg, sft_scored_tokens=base_data_cfg.sft_scored_tokens + 65_536)
    with pytest.raises(ValueError, match="data_config"):
        _ = build_posttrain_release(
            data_cfg=alt_data_cfg, build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, is_fixture=True
        )
    with pytest.raises(ValueError, match="seed="):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg, build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, seed=99, is_fixture=True
        )
    tok2_path = _write_tiny_tokenizer(tmp_path / "tok2.json")
    _ = tok2_path.write_text(tok2_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg, build_id="pt_unit", tokenizer_path=tok2_path, out_root=tmp_path, is_fixture=True
        )

    # Missing `build_receipt.json` fails reuse loudly, and `require_firewall=True` rejects missing `firewall_bin`!
    rec_path = tmp_path / "posttrain" / "fixtures" / "pt_unit" / "build_receipt.json"
    saved_rec_text = rec_path.read_text(encoding="utf-8")
    rec_path.unlink()
    with pytest.raises(ValueError, match="build_receipt"):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg, build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, is_fixture=True
        )
    _ = rec_path.write_text(saved_rec_text + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="build_receipt_sha256"):
        _ = verify_build(rec_path.parent, verify_masks=False)
    # Older publication markers do not bind receipt bytes. Keep their policy check.
    marker_path = rec_path.with_name("COMPLETE.json")
    marker = cast("dict[str, object]", json.loads(marker_path.read_bytes()))
    del marker["build_receipt_sha256"]
    _ = marker_path.write_text(json.dumps(marker), encoding="utf-8")
    old_receipt = cast("dict[str, object]", json.loads(saved_rec_text))
    del old_receipt["sft_build_policy"]
    _ = rec_path.write_text(json.dumps(old_receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="new build ID"):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg, build_id="pt_unit", tokenizer_path=tok_path, out_root=tmp_path, is_fixture=True
        )
    _ = rec_path.write_text(saved_rec_text, encoding="utf-8")
    with pytest.raises(ValueError, match="BenchmarkFirewall"):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg,
            build_id="pt_need_fw",
            tokenizer_path=tok_path,
            out_root=tmp_path,
            benchmark_firewall_dir=tmp_path / "missing_fw",
            require_firewall=True,
            is_fixture=True,
        )

    # Canonical v5 firewall/holdout router distinguishes train vs holdout digests AND enforces active BenchmarkFirewall.
    train_conv: ChatConversation | None = None
    holdout_conv: ChatConversation | None = None
    for idx in range(500):
        cand = ChatConversation(
            turns=(
                ChatTurn("user", f"Explain modular arithmetic property number {idx} step by step."),
                ChatTurn("assistant", f"For case {idx}, the remainder is invariant under addition of multiples."),
            )
        )
        split = route_v5_group_split(
            ExactDocDeduplicator.content_digest(conv_firewall_text(cand), preserve_code_format=False),
            is_capability=True,
        )
        if split == "train" and train_conv is None:
            train_conv = cand
        elif split != "train" and holdout_conv is None:
            holdout_conv = cand
        if train_conv is not None and holdout_conv is not None:
            break
    assert train_conv is not None
    assert holdout_conv is not None
    assert passes_v5_firewall_and_holdout(train_conv, None) is True
    assert passes_v5_firewall_and_holdout(holdout_conv, None) is False

    contaminated_span = (
        "unique benchmark contamination sentinel phrase covering thirteen distinct words for decontamination testing"
    )
    fw = BenchmarkFirewall()
    _ = fw.add_benchmark_texts("unit_bench", [contaminated_span])
    fw.finalize()
    assert passes_v5_firewall_and_holdout(train_conv, fw) is True
    contaminated_conv: ChatConversation | None = None
    for idx in range(100):
        cand = ChatConversation(
            turns=(
                ChatTurn("user", f"Case {idx}: {contaminated_span}"),
                ChatTurn("assistant", "Here is the explanation."),
            )
        )
        if passes_v5_firewall_and_holdout(cand, None):
            contaminated_conv = cand
            break
    assert contaminated_conv is not None
    assert passes_v5_firewall_and_holdout(contaminated_conv, fw) is False

    # Round 4 P0-1: active firewall/holdout handles multi-call local tool conversations cleanly and rejects when indexed.
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_tool_world,
        make_tool_world_reference_conversation,
    )

    tool_conv: ChatConversation | None = None
    for seed_i in range(100):
        cand_tool = make_tool_world_reference_conversation(make_tool_world(seed_i))
        if passes_v5_firewall_and_holdout(cand_tool, None):
            tool_conv = cand_tool
            break
    assert tool_conv is not None
    assert passes_v5_firewall_and_holdout(tool_conv, fw) is True
    fw_tool = BenchmarkFirewall()
    _ = fw_tool.add_benchmark_texts("tool_bench", [conv_firewall_text(tool_conv)])
    fw_tool.finalize()
    assert passes_v5_firewall_and_holdout(tool_conv, fw_tool) is False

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

    # Production build WITHOUT `public_eval_cache_dir` MUST fail closed (P0 #3)!
    with pytest.raises(ValueError, match="public_eval_cache_dir"):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg,
            build_id="pt_prod_no_pub",
            tokenizer_path=tok_path,
            out_root=tmp_path,
            local_count_per_domain=8,
            is_fixture=False,
            hf_loader=_mock_hf,
            hf_rows_per_source={"smoltalk2_magpie": 400},
            min_sft_positions=2048,
            min_pref_pairs=4,
            required_bucket=512,
        )

    pub_cache = _write_verified_mock_public_cache(tmp_path / "pub_eval_cache")
    prod_man, prod_rec = build_posttrain_release(
        data_cfg=base_data_cfg,
        build_id="pt_prod",
        tokenizer_path=tok_path,
        out_root=tmp_path,
        public_eval_cache_dir=pub_cache,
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
    clearance = cast("dict[str, int]", prod_rec["decoded_shard_public_clearance"])
    assert clearance["hits"] == 0
    assert clearance["checked_records"] > 0
    revs = cast("dict[str, str]", prod_rec["source_revisions"])
    assert "smoltalk2_magpie" in revs
    assert "ultrafeedback" in revs

    # Production build that fails volume gate NEVER publishes COMPLETE.json!
    with pytest.raises(ValueError, match="packed SFT positions"):
        _ = build_posttrain_release(
            data_cfg=base_data_cfg,
            build_id="pt_prod_fail",
            tokenizer_path=tok_path,
            out_root=tmp_path,
            public_eval_cache_dir=pub_cache,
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
    cli_cfg_path = _write_temp_campaign_config(tmp_path / "cli_cfg")
    rc = main(
        [
            "--config",
            str(cli_cfg_path),
            "--stage",
            "pref",
            "--build-id",
            "pt_cd2_v4",
            "--parent",
            "runs/base.pt",
            "--parent-sha256",
            parent_sha,
            "--dry-run",
        ]
    )
    assert rc == 0
    out = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert out["dry_run"] is True
    assert out["admitted"] is True
    assert "suggested_rl_prompts" in out
    vol_roles = cast("dict[str, dict[str, object]]", out["volume_roles"])
    assert vol_roles["/data"]["read_only"] is True
    assert vol_roles["/runs"]["read_only"] is False

    # Paid build receipt is NOT double-counted in `admit()` against `estimate()` CPU build!
    plan_std_cap = _spec(
        sft_steps=2_048,
        pref_pairs=8_192,
        rl_prompts=4_096,
        parent_path="runs/base.pt",
        budget_ceiling_usd=160.0,
        phase_budgets=PhaseBudgets(),
    )
    est_no_build = estimate(plan_std_cap, include_cpu_build=False)
    est_with_build = estimate(plan_std_cap, include_cpu_build=True)
    assert est_with_build.expected_compute_usd > est_no_build.expected_compute_usd
    admit_with_receipt = admit(plan_std_cap, BudgetLedger(spent_usd=0.0, build_receipt_usd=1.5))
    assert admit_with_receipt.projected_total_usd == pytest.approx(1.5 + est_no_build.reserved_usd)

    # Rejected initial budget admission fails before invoking any executor (and formats rl_prompts suggestion).
    plan_low = _spec(
        stage="rl",
        rl_prompts=4_096,
        group_size=8,
        default_rl_action_tok_per_s=280.0,
        parent_path="runs/base.pt",
        budget_ceiling_usd=30.0,
        phase_budgets=PhaseBudgets(rl=60.0),
    )
    with pytest.raises(ValueError, match=r"Budget admission failed.*rl_prompts=2048"):
        _ = execute_orchestration(
            plan_low,
            dry_run=False,
            executor=_FakeExecutor(),
            volume_probe=_StubReleaseProbe(tmp_path / "stub_low"),
        )

    # Mid-stage bounded segment budget cap (Codex Round 3 #1): $100 SFT with $30/seg stops after ONE call!
    # After seg 1 spends $30, remaining 3 segs project $30 + 1.20 * $90 = $138 > $100 -> halts at $30!
    ledger_mid = tmp_path / "ledger_mid.json"
    plan_mid_sft = _spec(
        stage="sft",
        sft_steps=2_048,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
        phase_budgets=PhaseBudgets(sft=100.0),
    )
    fake_mid = _FakeExecutor(sft_seg_spend=30.0)
    res_mid = execute_orchestration(
        plan_mid_sft,
        dry_run=False,
        ledger_path=ledger_mid,
        executor=fake_mid,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_mid"),
    )
    assert len(fake_mid.calls) == 1
    assert [c[2] for c in fake_mid.calls] == [512]
    assert "budget_exhausted_before_sft_seg_1024" in str(res_mid.get("halted_reason", ""))
    assert load_ledger(ledger_mid).spent_usd == pytest.approx(30.0)
    assert load_ledger(ledger_mid).running_usd == pytest.approx(0.0)

    # Tiny $0.04 budget on 1-step SFT CANNOT launch a 4xH100 3600s job (Round 3 #1)!
    plan_tiny_budget = _spec(
        stage="sft", sft_steps=1, parent_path="runs/base.pt", budget_ceiling_usd=0.04, phase_budgets=PhaseBudgets()
    )
    fake_tiny = _FakeExecutor()
    res_tiny = execute_orchestration(
        plan_tiny_budget,
        dry_run=False,
        executor=fake_tiny,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_tiny"),
    )
    assert fake_tiny.calls == []
    assert "budget_insufficient_for_sft_timeout" in str(res_tiny.get("halted_reason", ""))

    # Round 4 P0-2: 1-step SFT against $20 ceiling MUST authorize segment-scoped timeout (<= 300s, NOT 3600s!)
    # while leaving >= 180s stop_deadline_s past container startup/checkpoint load.
    ledger_1step = tmp_path / "ledger_1step.json"
    plan_1step = _spec(stage="sft", sft_steps=1, parent_path="runs/base.pt", budget_ceiling_usd=20.0)
    fake_1step = _FakeExecutor(sft_seg_spend=0.05)
    _ = execute_orchestration(
        plan_1step,
        dry_run=False,
        ledger_path=ledger_1step,
        executor=fake_1step,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_1step"),
    )
    assert int(str(fake_1step.call_details[0]["timeout_s"])) <= 300
    assert int(str(fake_1step.call_details[0]["stop_deadline_s"])) >= 180

    # Round 4 P1-4: rejected standalone comparative eval MUST return accepted baseline (NOT rejected candidate!),
    # and score-only eval (no baseline) returns `score_only=True, final_parent=None`!
    plan_eval_rej = _spec(stage="eval", parent_path="runs/candidate.pt", budget_ceiling_usd=20.0)
    stub_eval_rej = _StubReleaseProbe(tmp_path / "stub_eval_rej")
    res_eval_rej = execute_orchestration(
        plan_eval_rej,
        dry_run=False,
        executor=_FakeExecutor(pref_promoted=False),
        volume_probe=stub_eval_rej,
        baseline_path="runs/accepted.pt",
        baseline_sha256="a" * 64,
        eval_stage_override="pref",
    )
    assert res_eval_rej["final_parent"] == "runs/accepted.pt"
    res_eval_score = execute_orchestration(
        plan_eval_rej, dry_run=False, executor=_FakeExecutor(), volume_probe=stub_eval_rej
    )
    assert res_eval_score["score_only"] is True
    assert res_eval_score["final_parent"] is None

    # Round 4 P1-2: `--stage all --eval-panel locked` runs DEV screens per stage + final LOCKED release comparison!
    plan_locked_all = _spec(
        stage="all",
        eval_panel="locked",
        sft_steps=2,
        pref_pairs=64,
        rl_prompts=16,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
    )
    fake_locked = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_locked = execute_orchestration(
        plan_locked_all,
        dry_run=False,
        executor=fake_locked,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_locked"),
    )
    eval_panels = [d["eval_panel_override"] for d in fake_locked.call_details if d["stage"] == "eval"]
    assert eval_panels == ["dev", "dev", "dev", "locked"]
    assert res_locked["final_parent"] == "runs/rl.pt"

    # Round 4 P1-5: volume-probed campaign resume skips completed stages, preserves promoted parent, and prices ONLY remaining work!
    probe_root = tmp_path / "vol_probe"
    probe = _StubReleaseProbe(probe_root)
    plan_res_all = _spec(
        stage="all",
        sft_steps=2_048,
        pref_pairs=8_192,
        rl_prompts=4_096,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
        phase_budgets=PhaseBudgets(),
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
            "stage_verdicts": {"sft": "promoted"},
            "pending_eval": None,
        },
    )
    res_led = tmp_path / "res_led.json"
    save_ledger(res_led, BudgetLedger(spent_usd=30.0))
    import torch  # noqa: PLC0415

    fake_pref_res = probe_root / "runs" / "fake_pref_res.pt"
    fake_pref_res.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"snapshot": {"stage": "pref", "step": 0, "data_cursor": 0}}, fake_pref_res)
    fake_res_camp = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_camp_out = execute_orchestration(
        replace(plan_res_all, resume_from="runs/fake_pref_res.pt"),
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
        _ = execute_orchestration(
            plan_mid_sft,
            dry_run=False,
            ledger_path=ledger_fail,
            executor=fake_fail,
            volume_probe=_StubReleaseProbe(tmp_path / "stub_fail"),
        )
    assert load_ledger(ledger_fail).spent_usd == pytest.approx(2.0)
    assert load_ledger(ledger_fail).running_usd > 0.0

    # Real late resume at step 128 on 129-step SFT executes ONLY step 128->129, NEVER replaying 0..128 (Round 3 #3)!
    import torch  # noqa: PLC0415

    late_ckpt = tmp_path / "resume_step_000128.pt"
    torch.save({"snapshot": {"stage": "sft", "step": 128, "data_cursor": 128}}, late_ckpt)
    plan_late = _spec(
        stage="sft",
        sft_steps=129,
        parent_path="runs/base.pt",
        resume_from=str(late_ckpt),
        budget_ceiling_usd=50.0,
    )
    fake_late = _FakeExecutor(sft_seg_spend=1.0)
    res_late = execute_orchestration(
        plan_late,
        dry_run=False,
        executor=fake_late,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_late1"),
    )
    assert len(fake_late.calls) == 1
    assert fake_late.calls[0][2] == 129
    assert fake_late.calls[0][3] == str(late_ckpt)
    assert res_late.get("halted_reason") is None
    # Unique immutable attempt IDs per fresh run (Round 3 #22) & stage-invariant plan SHA (Round 3 #3)!
    res_late2 = execute_orchestration(
        plan_late,
        dry_run=False,
        executor=_FakeExecutor(sft_seg_spend=1.0),
        volume_probe=_StubReleaseProbe(tmp_path / "stub_late2"),
    )
    assert res_late["attempt_id"] != res_late2["attempt_id"]

    # Budget exhaustion BETWEEN stages halts cleanly before pref/rl/eval & preserves running_usd + build_receipt!
    ledger_over = tmp_path / "ledger_over.json"
    receipt_p = tmp_path / "build_receipt.json"
    _ = receipt_p.write_text(json.dumps({"cost_usd": 1.5}), encoding="utf-8")
    save_ledger(ledger_over, BudgetLedger(spent_usd=0.0, running_usd=2.0, build_receipt_usd=0.0))
    plan_over = _spec(
        sft_steps=64,
        parent_path="runs/base.pt",
        budget_ceiling_usd=105.0,
        phase_budgets=PhaseBudgets(),
    )
    fake_over = _FakeExecutor(sft_seg_spend=101.0)
    res_over = execute_orchestration(
        plan_over,
        dry_run=False,
        ledger_path=ledger_over,
        build_receipt_path=receipt_p,
        executor=fake_over,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_over"),
    )
    assert [c[0] for c in fake_over.calls] == ["sft"]
    assert "budget_exhausted_before_eval" in str(res_over.get("halted_reason", ""))
    saved_led = load_ledger(ledger_over)
    assert saved_led.running_usd == pytest.approx(2.0)
    assert saved_led.build_receipt_usd == pytest.approx(1.5)
    assert saved_led.spent_usd == pytest.approx(101.0)

    # Failed long_extension eval promotion halts cleanly instead of running 8K SFT on unextended parent!
    from aro.train.sota_717m import (  # noqa: PLC0415
        ARCH_717M_SPECS,
        SCHEDULE_717M_SPECS,
        make_717m_phase_spec,
    )

    ext_base_spec = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_v5_c8_ext",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
        peak_lr=0.008,
    )
    ext_resume_ckpt = tmp_path / "resume_160k.pt"
    torch.save({"step": 160_000, "training_config": ext_base_spec.to_payload()}, ext_resume_ckpt)
    plan_max = _ext_8k_spec(
        parent_path="runs/base_21b.pt",
        extension_resume=str(ext_resume_ckpt),
        sft_steps=64,
        pref_pairs=1_024,
        rl_prompts=64,
        budget_ceiling_usd=300.0,
        phase_budgets=PhaseBudgets(),
    )
    fake_ext_fail = _FakeExecutor(ext_promoted=False, ext_segments=2)
    res_ext_fail = execute_orchestration(
        plan_max,
        dry_run=False,
        executor=fake_ext_fail,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_ext_fail"),
    )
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
    res = execute_orchestration(
        plan_max,
        dry_run=False,
        ledger_path=ledger_p,
        executor=fake,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_max_ok"),
    )
    assert fake.ext_specs[0]["corpus_phase"] == "long_extension"
    assert fake.ext_specs[0]["reset_data_cursor"] is True
    assert fake.ext_specs[1]["reset_data_cursor"] is False
    assert [(c[0], c[1], c[4]) for c in fake.calls] == [
        ("long_extension", str(ext_resume_ckpt), None),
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
    std_plan = _spec(sft_steps=300, parent_path="runs/base.pt")
    modal_exec = ModalStageExecutor(tokenizer_relpath="custom/tok.json")
    _ = modal_exec.run_posttrain_segment(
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
    assert remote_payloads[-1]["world_size"] == 4
    sft_remote_pl = cast("dict[str, object]", remote_payloads[-1]["payload"])
    assert sft_remote_pl["total_steps"] == 300
    assert sft_remote_pl["segment_end_step"] == 128
    assert str(sft_remote_pl["tokenizer_path"]).endswith("/custom/tok.json")

    _ = modal_exec.run_posttrain_segment(
        "eval",
        std_plan,
        parent_path="runs/sft.pt",
        parent_sha256="c" * 64,
        attempt_dir="posttrain/t/eval",
        eval_stage="sft",
    )
    assert sized_calls[-1]["gpu"] == "H100"
    assert sized_calls[-1]["cpu"] == pytest.approx(4.0)
    assert sized_calls[-1]["memory"] == 16_384
    assert remote_payloads[-1]["world_size"] == 1

    _ = modal_exec.run_long_extension_segment({"run_name": "ext"}, plan_max)
    assert sized_calls[-1]["gpu"] == "H100:8"

    # Packaging check (Codex Round 2 #1): `aro.train.posttrain_worker` and `aro.train.posttrain_sandbox` NEVER import `tools.*`!
    from aro.train import posttrain_sandbox, posttrain_worker  # noqa: PLC0415

    for mod in (posttrain_worker, posttrain_sandbox):
        assert mod.__file__ is not None
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name != "tools" and not a.name.startswith("tools.") for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "tools"
                assert not node.module.startswith("tools.")

    # Payload builder covers all stages and rejects unknown stage.
    for st in ("calibrate", "sft", "pref", "rl", "eval"):
        p = build_stage_worker_payload(st, std_plan, parent_path="runs/p.pt", parent_sha256=parent_sha, attempt_dir="a")
        assert p["stage"] == st
    with pytest.raises(ValueError, match="Unsupported post-training stage"):
        _ = build_stage_worker_payload("bad", std_plan, parent_path="runs/p.pt", parent_sha256=parent_sha, attempt_dir="a")

    plan_nop = _spec(stage="sft", sft_steps=4, parent_path=None)
    with pytest.raises(ValueError, match="--parent"):
        _ = execute_orchestration(
            plan_nop,
            dry_run=False,
            executor=fake,
            volume_probe=_StubReleaseProbe(tmp_path / "stub_nop"),
        )


def test_round5_orchestrator_locked_restart_spend_resume_calibration_and_deadline(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5 P0-2, P0-3, P1-1, P1-7, P1-8, P1-10, P1-11 regression tests."""
    import torch  # noqa: PLC0415

    # P0-2 (1): Locked rejection durably reverts `campaign_manifest.json` so restart returns baseline (NOT rejected RL!).
    probe_rej = _StubReleaseProbe(tmp_path / "p_rej")
    plan_lk = _spec(
        stage="all",
        eval_panel="locked",
        sft_steps=2,
        pref_pairs=64,
        rl_prompts=16,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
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
    probe_pend = _StubReleaseProbe(tmp_path / "p_pend")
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
            "stage_verdicts": {"sft": "promoted", "pref": "promoted", "rl": "promoted"},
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
    probe_ext = _StubReleaseProbe(tmp_path / "p_ext")
    plan_max_p = _ext_8k_spec(
        stage="all",
        extension_resume="runs/ext_160k.pt",
        sft_steps=2,
        pref_pairs=64,
        rl_prompts=16,
        parent_path="runs/base.pt",
        budget_ceiling_usd=300.0,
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

    # P0-3: Ledger reconciliation enforces wall-clock lower bound + sandbox spend through `execute_orchestration`,
    # AND `load_ledger` prefers authoritative volume ledger!
    mono_clock = [100.0]

    class _UnderstatedSpendExec(_FakeExecutor):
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
            mono_clock[0] += 120.0
            out["spend_usd"] = 0.10
            out["sandbox_spend_usd"] = 0.05
            return out

    monkeypatch.setattr(
        mp_mod,
        "time",
        SimpleNamespace(monotonic=lambda: mono_clock[0], time=time.time),
    )
    spend_led_path = tmp_path / "wall_bound_ledger.json"
    std_p = _spec(stage="sft", sft_steps=1, parent_path="runs/base.pt", budget_ceiling_usd=25.0)
    res_spend = execute_orchestration(
        std_p,
        dry_run=False,
        ledger_path=spend_led_path,
        executor=_UnderstatedSpendExec(),
        volume_probe=_StubReleaseProbe(tmp_path / "stub_wall_bound"),
    )
    monkeypatch.undo()
    expected_wall = (120.0 / 3600.0) * gpu_hourly_rate_usd("H100:4") * 4
    assert load_ledger(spend_led_path).spent_usd == pytest.approx(expected_wall + 0.05, rel=1e-5)
    assert load_ledger(spend_led_path).running_usd == pytest.approx(0.0)
    assert float(str(res_spend["final_spent_usd"])) == pytest.approx(expected_wall + 0.05, rel=1e-4)

    local_stale = tmp_path / "stale_ledger.json"
    save_ledger(local_stale, BudgetLedger(spent_usd=1.0))
    probe_led = LocalVolumeProbe(tmp_path / "vol_led")
    probe_led.write_json("posttrain/c1/campaign_ledger.json", {"spent_usd": 42.0, "running_usd": 3.0, "build_receipt_usd": 1.5})
    loaded_led = load_ledger(local_stale, probe=probe_led, volume_ledger_relpath="posttrain/c1/campaign_ledger.json")
    assert loaded_led.spent_usd == pytest.approx(42.0)
    assert loaded_led.running_usd == pytest.approx(3.0)

    # P1-1 & P1-7: Locked eval payload uses 128/256 independent worlds; payloads pass corpus/milestone!
    lite_p = _spec(parent_path="runs/base.pt")
    lk_payload = build_stage_worker_payload(
        "eval",
        lite_p,
        parent_path="runs/sft.pt",
        parent_sha256="c" * 64,
        attempt_dir="att",
        eval_panel_override="locked",
        expected_corpus_manifest_hash="d" * 64,
        required_milestone="long_extension",
    )
    assert lk_payload["eval_cases_per_domain"] == 128
    assert lk_payload["eval_grounded_cases"] == 256
    assert lk_payload["expected_corpus_manifest_hash"] == "d" * 64
    assert lk_payload["required_milestone"] == "long_extension"
    sft_payload = build_stage_worker_payload("sft", lite_p, parent_path="runs/p.pt", parent_sha256="a" * 64, attempt_dir="a")
    assert "rl_max_new_tokens" not in sft_payload
    assert "sandbox_backend" not in sft_payload

    # P1-8: Resuming at completed stage boundary (`step == sft_steps`) recovers committed inference ckpt & runs pending eval!
    b_dir = tmp_path / "done_bound"
    b_dir.mkdir()
    plan_done = _spec(
        stage="all",
        sft_steps=2,
        pref_method="off",
        rl_prompts=16,
        parent_path="runs/base.pt",
        budget_ceiling_usd=50.0,
    )
    res_ckpt = b_dir / "resume_step_000002.pt"
    inf_ckpt = b_dir / "checkpoint_step_000002.pt"
    done_snap: dict[str, object] = {
        "stage": "sft",
        "step": 2,
        "data_cursor": 2,
        "scored_tokens": 128,
        "lineage_sha256": plan_done.phase_canonical_sha256("sft"),
    }
    torch.save({"snapshot": done_snap}, res_ckpt)
    torch.save({"summary": {"step": 2}}, inf_ckpt)
    _ = res_ckpt.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "resume_filename": res_ckpt.name,
                "resume_sha256": sha256_file(res_ckpt),
                "infer_checkpoint": inf_ckpt.name,
                "infer_sha256": sha256_file(inf_ckpt),
                "snapshot": done_snap,
            }
        ),
        encoding="utf-8",
    )
    plan_done_res = replace(plan_done, resume_from=str(res_ckpt))
    fake_done = _FakeExecutor(rl_promoted=False)
    res_done = execute_orchestration(
        plan_done_res,
        dry_run=False,
        executor=fake_done,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_done"),
    )
    # MUST run SFT eval (on recovered `checkpoint_step_000002.pt`) and then RL from it — NEVER skip SFT eval!
    assert fake_done.calls[0][0] == "eval"
    assert fake_done.calls[0][1] == str(inf_ckpt)
    assert fake_done.calls[0][4] == "sft"
    assert fake_done.calls[1][0] == "rl"
    assert fake_done.calls[1][1] == str(inf_ckpt)
    assert res_done["final_parent"] == str(inf_ckpt)

    # P1-10: `auto_calibrate=True` runs calibration when no receipt exists and reads measured rates from stable campaign dir!
    probe_cal = _StubReleaseProbe(tmp_path / "p_cal")
    fake_cal = _FakeExecutor(pref_promoted=False, rl_promoted=False, cal_probe=probe_cal, cal_run_name="auto_c")
    _ = execute_orchestration(
        plan_done, dry_run=False, run_name="auto_c", executor=fake_cal, volume_probe=probe_cal, auto_calibrate=True
    )
    assert fake_cal.calls[0][0] == "calibrate"

    # P1-11: Orderly `wall_clock_deadline_reached` with resumable checkpoint continues to next segment (NOT fatal halt!).
    plan_dl = _spec(stage="sft", sft_steps=128, parent_path="runs/base.pt", budget_ceiling_usd=25.0)
    fake_dl = _FakeExecutor(sft_seg_spend=1.0, sft_deadline_first_step=64)
    res_dl = execute_orchestration(
        plan_dl,
        dry_run=False,
        executor=fake_dl,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_dl"),
    )
    assert res_dl.get("halted_reason") is None
    assert len(fake_dl.calls) == 2
    assert fake_dl.calls[1][3] == "runs/sft_dl_64.pt"


def test_calibration_receipt_repricing_and_single_field_invalidation(tmp_path: Path) -> None:
    """Calibration receipts reprice dry-run estimates when valid, isolate unexecuted probes, and reject any single invalid field."""
    parent_sha = "a" * 64
    probe = _StubReleaseProbe(tmp_path / "cal_vol")
    plan = _spec(
        stage="all",
        build_id="pt_cd2_v4",
        sft_steps=256,
        pref_pairs=1_024,
        rl_prompts=256,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=200.0,
        phase_budgets=PhaseBudgets(),
    )

    def _stage_usds(run_name: str) -> dict[str, float]:
        dry = execute_orchestration(
            plan,
            dry_run=True,
            run_name=run_name,
            volume_probe=probe,
            auto_calibrate=False,
        )
        est = cast("dict[str, dict[str, object]]", dry["estimate"])
        return {k: float(str(est[k]["usd"])) for k in ("sft", "pref", "rl", "eval")}

    default_usds = _stage_usds("uncalibrated")
    assert all(v > 0.0 for v in default_usds.values())

    valid_receipt: dict[str, object] = {
        "gpu": plan.gpu,
        "sft_fp8": plan.sft_fp8,
        "max_seq_len": plan.max_seq_len,
        "parent_sha256": parent_sha,
        "build_id": plan.build_id,
        "world_size": plan.world_size,
        "batch_positions": plan.sft_batch_positions,
        "lineage_sha256": plan.phase_canonical_sha256("calibrate"),
        "probes_executed": ["sft", "pref", "rl", "eval"],
        "final_loss": 2.4,
        "short_sft_pos_per_s": 6_000.0,
        "long_sft_pos_per_s": 1_600.0,
        "pref_pos_per_s": 4_800.0,
        "rl_action_tok_per_s": 600.0,
        "eval_tok_per_s": 560.0,
        "observed_mean_gen_tokens": 512.0,
        "truncated_by_deadline": False,
    }
    probe.write_json("posttrain/cal_valid/calibration_receipt.json", valid_receipt)
    cal_usds = _stage_usds("cal_valid")
    assert cal_usds["sft"] == pytest.approx(0.5 * default_usds["sft"], rel=1e-6)
    assert cal_usds["pref"] == pytest.approx(0.5 * default_usds["pref"], rel=1e-6)
    assert cal_usds["rl"] == pytest.approx(4.0 * default_usds["rl"], rel=1e-6)
    assert cal_usds["eval"] < default_usds["eval"]

    # Doubling `observed_mean_gen_tokens` (256 -> 512) doubles calibrated RL cost cleanly.
    probe.write_json(
        "posttrain/cal_rl256/calibration_receipt.json",
        {**valid_receipt, "observed_mean_gen_tokens": 256.0},
    )
    cal_256 = _stage_usds("cal_rl256")
    assert cal_usds["rl"] == pytest.approx(2.0 * cal_256["rl"], rel=1e-6)

    # Partial `probes_executed=["eval"]` reprices ONLY eval and leaves SFT/Pref/RL at uncalibrated defaults.
    probe.write_json(
        "posttrain/cal_eval_only/calibration_receipt.json",
        {**valid_receipt, "probes_executed": ["eval"]},
    )
    eval_only_usds = _stage_usds("cal_eval_only")
    assert eval_only_usds["eval"] == pytest.approx(cal_usds["eval"], rel=1e-6)
    assert eval_only_usds["sft"] == pytest.approx(default_usds["sft"], rel=1e-6)
    assert eval_only_usds["pref"] == pytest.approx(default_usds["pref"], rel=1e-6)
    assert eval_only_usds["rl"] == pytest.approx(default_usds["rl"], rel=1e-6)

    # Mutating ANY single validation field on the proven-valid receipt falls back to uncalibrated default pricing.
    invalid_mutations: tuple[tuple[str, object], ...] = (
        ("truncated_by_deadline", True),
        ("stopped_early_reason", "calibration_sft_probe_failed"),
        ("calibration_failed", True),
        ("final_loss", 0.0),
        ("final_loss", -1.0),
        ("gpu", "H200"),
        ("gpu", None),
        ("sft_fp8", "safe"),
        ("max_seq_len", 8192),
        ("parent_sha256", "b" * 64),
        ("parent_sha256", ""),
        ("parent_sha256", None),
        ("build_id", "wrong_build"),
        ("world_size", 1),
        ("batch_positions", 32_768),
        ("lineage_sha256", "0" * 64),
        ("lineage_sha256", None),
        ("probes_executed", "sft"),
        ("probes_executed", []),
    )
    for idx, (field_name, bad_val) in enumerate(invalid_mutations):
        mut = dict(valid_receipt)
        if bad_val is None:
            del mut[field_name]
        else:
            mut[field_name] = bad_val
        run_tag = f"cal_bad_{idx}"
        probe.write_json(f"posttrain/{run_tag}/calibration_receipt.json", mut)
        got = _stage_usds(run_tag)
        for stage_k in ("sft", "pref", "rl", "eval"):
            assert got[stage_k] == pytest.approx(default_usds[stage_k], rel=1e-6), (
                f"mutation ({field_name}={bad_val!r}) unexpectedly repriced {stage_k}"
            )


def test_codex_doublecheck_p0_and_p1_regressions(tmp_path: Path) -> None:
    """Regression coverage for P0-2, P0-4, P1-3, P1-4, P1-8 from Codex double-check."""
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from tools.modal_build_posttrain import build_frozen_eval_exclusions  # noqa: PLC0415

    # P0-2: Fresh 2K campaign passes BOTH dry-run AND full auto-calibrated execution under $60!
    lite_plan = _spec(parent_path="runs/base.pt")
    dry = execute_orchestration(lite_plan, dry_run=True)
    assert dry["admitted"] is True
    assert float(str(dry["projected_total_usd"])) == pytest.approx(admit(lite_plan).projected_total_usd, abs=0.01)

    probe_lite = _StubReleaseProbe(tmp_path / "lite_cal_probe", resolved_sft_steps=1_024)
    probe_lite.write_json("posttrain/data/pt_cd2_v4/build_receipt.json", {"cost_usd": 0.16})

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
                        "gpu": plan.gpu,
                        "sft_fp8": plan.sft_fp8,
                        "max_seq_len": plan.max_seq_len,
                        "parent_sha256": parent_sha256 or ("a" * 64),
                        "build_id": plan.build_id,
                        "world_size": plan.world_size,
                        "batch_positions": plan.sft_batch_positions,
                        "lineage_sha256": plan.phase_canonical_sha256("calibrate", effective_parent_sha=parent_sha256),
                        "probes_executed": ["sft", "pref", "rl", "eval"],
                        "final_loss": 2.5,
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
    stage_order: list[str] = []
    for call in fake_lite.calls:
        if not stage_order or stage_order[-1] != call[0]:
            stage_order.append(call[0])
    assert stage_order == ["calibrate", "sft", "eval", "pref", "eval", "rl", "eval"]
    assert res_lite["final_parent"] == "runs/rl.pt"

    for cap, expected_dev in ((None, 128), (17, 17)):
        for panel, expected in (("dev", expected_dev), ("locked", 0)):
            payload = build_stage_worker_payload(
                "eval", replace(lite_plan, eval_public_examples=cap),
                parent_path="runs/sft.pt", parent_sha256="a" * 64, attempt_dir="a", eval_panel_override=panel,
            )
            assert payload["public_eval_max_examples"] == expected

    # P0-4 + P1-3 + P1-4: Frozen exclusions cover 256/256 locked grounding prompts,
    # and locked math panel has 128 distinct canonical problems all present in frozen exclusions!
    tok_path = _write_tiny_tokenizer(tmp_path / "tok_pt.json")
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


def test_pending_eval_resume_does_not_double_count_stage_or_eval(tmp_path: Path) -> None:
    """Resuming a stage waiting on `pending_eval` excludes its completed training and avoids double-charging its eval slot."""
    probe = _StubReleaseProbe(tmp_path / "vol")
    plan = _spec(
        sft_steps=192,
        eval_panel="locked",
        parent_path="runs/base.pt",
        parent_sha256="a" * 64,
        budget_ceiling_usd=25.0,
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
    eval_est = cast("dict[str, object]", est["eval"])
    assert float(str(sft_est["usd"])) == pytest.approx(0.0)
    # All evaluation jobs remain, each priced for the stage it evaluates.
    expected_eval_h = estimate(plan, include_cpu_build=False).eval.wall_hours
    assert float(str(eval_est["wall_hours"])) == pytest.approx(expected_eval_h, rel=1e-6)
    assert res.get("halted_reason") is None
    assert [c[0] for c in fake.calls] == ["eval", "pref", "eval", "rl", "eval", "eval"]


def test_ws1_standalone_sft_eval_after_rejected_sft_halt_phase_budgets_and_cli(  # noqa: PLR0914, PLR0915
    tmp_path: Path,
) -> None:
    """Workstream 1: standalone `--stage sft --eval-after`, rejected SFT hard-stop, phase budgets, CLI flags, dynamic long-ext."""
    parent_sha = "a" * 64

    # 1. CLI parses `--config` + runtime routing flags cleanly, rejects removed `--tier`, and defaults eval_after="off" for eval/calibrate.
    ws1_cfg_path = _write_temp_campaign_config(tmp_path / "ws1_cfg", eval_after="dev")
    ns = build_arg_parser().parse_args(
        [
            "--config",
            str(ws1_cfg_path),
            "--stage",
            "sft",
            "--run-name",
            "custom_run",
            "--build-id",
            "pt_custom",
            "--parent",
            "runs/base.pt",
            "--parent-sha256",
            parent_sha.upper(),
            "--resume",
            "runs/sft_res.pt",
            "--eval-panel",
            "locked",
            "--eval-after",
            "dev",
        ]
    )
    loaded_cli = load_cli_config(ns)
    assert loaded_cli.run_name == "custom_run"
    assert loaded_cli.spec.stage == "sft"
    assert loaded_cli.spec.build_id == "pt_custom"
    assert loaded_cli.spec.parent_path == "runs/base.pt"
    assert loaded_cli.spec.parent_sha256 == parent_sha
    assert loaded_cli.spec.resume_from == "runs/sft_res.pt"
    assert loaded_cli.spec.eval_panel == "locked"
    assert loaded_cli.spec.eval_after == "dev"

    # `--stage eval` / `--stage calibrate` with config `eval_after="dev"` default `eval_after="off"`,
    # while explicit `--stage eval --eval-after dev` fails closed.
    ns_ev_auto = build_arg_parser().parse_args(["--config", str(ws1_cfg_path), "--stage", "eval"])
    assert load_cli_config(ns_ev_auto).spec.eval_after == "off"
    ns_ev_bad = build_arg_parser().parse_args(
        ["--config", str(ws1_cfg_path), "--stage", "eval", "--eval-after", "dev"]
    )
    with pytest.raises(ValueError, match="eval_after"):
        _ = load_cli_config(ns_ev_bad)
    with pytest.raises(SystemExit):
        _ = build_arg_parser().parse_args(["--tier", "lite"])

    plan_cli = _spec(
        stage="sft",
        eval_after="dev",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        sft_scored_tokens=33_554_432,
        sft_steps=1_024,
        sft_batch_positions=65_536,
        sft_lr=0.00002,
        sft_fp8="safe",
        pref_lr=0.000004,
        rl_lr=0.000002,
        res_alpha_lr_scale=0.25,
        role_pairs_lr_scale=0.5,
        eval_max_new_tokens=768,
        dev_eval_cases_per_domain=48,
        calibrate_for="sft",
        phase_budgets=PhaseBudgets(sft=40.0, pref=10.0, rl=15.0, eval=15.0, calibration=5.0),
    )

    # Worker payload carries all fields and uses phase-scoped `phase_canonical_sha256`.
    sft_payload = build_stage_worker_payload(
        "sft", plan_cli, parent_path="runs/base.pt", parent_sha256=parent_sha, attempt_dir="att/sft"
    )
    assert sft_payload["lineage_sha256"] == plan_cli.phase_canonical_sha256("sft")
    assert sft_payload["sft_fp8"] == "safe"
    assert sft_payload["sft_scored_tokens"] == 33_554_432
    assert sft_payload["res_alpha_lr_scale"] == pytest.approx(0.25)
    assert sft_payload["role_pairs_lr_scale"] == pytest.approx(0.5)

    cal_payload = build_stage_worker_payload(
        "calibrate", plan_cli, parent_path="runs/base.pt", parent_sha256=parent_sha, attempt_dir="att/cal"
    )
    assert cal_payload["calibrate_for"] == "sft"
    assert cal_payload["sft_fp8"] == "safe"
    assert cal_payload["eval_max_new_tokens"] == 768

    ev_payload = build_stage_worker_payload(
        "eval", plan_cli, parent_path="runs/sft.pt", parent_sha256="c" * 64, attempt_dir="att/eval"
    )
    assert ev_payload["eval_max_new_tokens"] == 768
    assert ev_payload["eval_cases_per_domain"] == 48

    # 2. `--stage sft --eval-after dev`: rejected returns distinct `candidate_checkpoint` vs `final_parent`; promoted updates `final_parent`.
    plan_sft_eval = _spec(
        stage="sft",
        eval_after="dev",
        sft_steps=4,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        phase_budgets=PhaseBudgets(sft=40.0, eval=15.0),
    )
    fake_sft_rej = _FakeExecutor(sft_promoted=False, sft_seg_spend=0.5)
    res_sft_rej = execute_orchestration(
        plan_sft_eval,
        dry_run=False,
        executor=fake_sft_rej,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_sft_rej"),
    )
    assert [c[0] for c in fake_sft_rej.calls] == ["sft", "eval"]
    assert fake_sft_rej.call_details[1]["eval_panel_override"] == "dev"
    assert res_sft_rej["candidate_checkpoint"] == "runs/sft.pt"
    assert res_sft_rej["candidate_checkpoint_sha256"] == "c" * 64
    assert res_sft_rej["final_parent"] == "runs/base.pt"
    assert res_sft_rej["final_parent_sha256"] == parent_sha
    assert res_sft_rej.get("halted_reason") is None

    fake_sft_ok = _FakeExecutor(sft_promoted=True, sft_seg_spend=0.5)
    res_sft_ok = execute_orchestration(
        plan_sft_eval,
        dry_run=False,
        executor=fake_sft_ok,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_sft_ok"),
    )
    assert [c[0] for c in fake_sft_ok.calls] == ["sft", "eval"]
    assert res_sft_ok["candidate_checkpoint"] == "runs/sft.pt"
    assert res_sft_ok["final_parent"] == "runs/sft.pt"

    # Standalone `--stage sft` (no eval) also returns distinct `candidate_checkpoint` while keeping `final_parent` unchanged!
    plan_sft_plain = _spec(stage="sft", sft_steps=4, parent_path="runs/base.pt", parent_sha256=parent_sha)
    res_plain = execute_orchestration(
        plan_sft_plain,
        dry_run=False,
        executor=_FakeExecutor(sft_seg_spend=0.5),
        volume_probe=_StubReleaseProbe(tmp_path / "stub_sft_plain"),
    )
    assert res_plain["candidate_checkpoint"] == "runs/sft.pt"
    assert res_plain["final_parent"] == "runs/base.pt"

    # 3. CRITICAL: Rejected SFT in `--stage all` HARD-STOPS chain with `halted_reason="sft_not_promoted"` (fresh AND pending_eval)!
    plan_all_small = _spec(
        stage="all",
        sft_steps=4,
        pref_pairs=128,
        rl_prompts=32,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=60.0,
    )
    fake_all_rej = _FakeExecutor(sft_promoted=False, pref_promoted=True, rl_promoted=True, sft_seg_spend=0.5)
    res_all_rej = execute_orchestration(
        plan_all_small,
        dry_run=False,
        executor=fake_all_rej,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_all_rej"),
    )
    assert [c[0] for c in fake_all_rej.calls] == ["sft", "eval"]
    assert res_all_rej["halted_reason"] == "sft_not_promoted"
    assert res_all_rej["final_parent"] == "runs/base.pt"
    assert res_all_rej["candidate_checkpoint"] == "runs/sft.pt"

    probe_pend_sft = _StubReleaseProbe(tmp_path / "pend_sft_rej")
    probe_pend_sft.write_json(
        "posttrain/sft_rej_pend/campaign_manifest.json",
        {
            "run_name": "sft_rej_pend",
            "plan_sha256": plan_all_small.canonical_sha256(),
            "accepted_parent": "runs/base.pt",
            "accepted_parent_sha256": parent_sha,
            "completed_stages": [],
            "pending_eval": {
                "stage": "sft",
                "candidate": "runs/sft.pt",
                "candidate_sha256": "c" * 64,
                "eval_panel": "dev",
            },
        },
    )
    fake_pend_rej = _FakeExecutor(sft_promoted=False, pref_promoted=True, rl_promoted=True)
    res_pend_rej = execute_orchestration(
        plan_all_small,
        dry_run=False,
        run_name="sft_rej_pend",
        executor=fake_pend_rej,
        volume_probe=probe_pend_sft,
    )
    assert [c[0] for c in fake_pend_rej.calls] == ["eval"]
    assert res_pend_rej["halted_reason"] == "sft_not_promoted"
    assert res_pend_rej["final_parent"] == "runs/base.pt"
    man_rej = probe_pend_sft.read_json("posttrain/sft_rej_pend/campaign_manifest.json")
    assert man_rej is not None
    assert "sft" not in cast("list[object]", man_rej["completed_stages"])

    # 4. Per-phase budget exhaustion mid-stage halts SFT even when campaign ceiling has room, and persists `spent_by_phase`!
    led_phase_path = tmp_path / "phase_ledger.json"
    plan_phase_cap = _spec(
        stage="sft",
        sft_steps=2_048,
        parent_path="runs/base.pt",
        phase_budgets=PhaseBudgets(sft=100.0),
        budget_ceiling_usd=200.0,
    )
    fake_phase = _FakeExecutor(sft_seg_spend=30.0)
    res_phase = execute_orchestration(
        plan_phase_cap,
        dry_run=False,
        ledger_path=led_phase_path,
        executor=fake_phase,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_phase"),
    )
    assert len(fake_phase.calls) == 1
    assert "phase_budget_exhausted_before_sft_seg_1024" in str(res_phase.get("halted_reason", ""))
    reloaded = load_ledger(led_phase_path)
    assert reloaded.spent_usd == pytest.approx(30.0)
    assert reloaded.phase_spent("sft") == pytest.approx(30.0)
    assert reloaded.phase_spent("eval") == pytest.approx(0.0)

    # 5. Standalone `--stage long_extension` runs dynamically beyond the old 8-segment cap!
    import torch as _torch_ext  # noqa: PLC0415

    from aro.train.sota_717m import (  # noqa: PLC0415
        ARCH_717M_SPECS,
        SCHEDULE_717M_SPECS,
        make_717m_phase_spec,
    )

    ext_only_ckpt = tmp_path / "resume_160k_standalone.pt"
    ext_only_base = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_ext_only",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
        peak_lr=0.008,
    )
    _torch_ext.save({"step": 160_000, "training_config": ext_only_base.to_payload()}, ext_only_ckpt)
    plan_ext_only = _ext_8k_spec(
        stage="long_extension",
        gpu="H100:8",
        extra_pretrain_tokens=1_280 * 131_072,
        extension_resume=str(ext_only_ckpt),
        parent_path="runs/base_21b.pt",
        phase_budgets=PhaseBudgets(long_extension=300.0),
        budget_ceiling_usd=300.0,
    )
    fake_ext_10 = _FakeExecutor(ext_segments=10, ext_seg_spend=2.0)
    res_ext_10 = execute_orchestration(plan_ext_only, dry_run=False, executor=fake_ext_10)
    assert len(fake_ext_10.calls) == 10
    assert res_ext_10.get("halted_reason") is None
    assert res_ext_10["candidate_checkpoint"] == "runs/ext_8k.pt"
    assert res_ext_10["final_parent"] == "runs/base_21b.pt"


def test_codex_sft_v2_orchestrator_p1_fixes(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex SFT v2 P1 #3-#7 & #9: exact scored resolver, remote dry-run, standalone recovery/verdicts, boundary lineage, timeout reserve, cache & receipt validation."""
    import torch  # noqa: PLC0415

    from aro.data.posttrain_data import (  # noqa: PLC0415
        PostTrainBuildRecipe,
        PostTrainRow,
        build_shards,
        resolve_steps_for_scored_target,
    )
    from aro.data.scaling_corpus import load_verified_tokenizer  # noqa: PLC0415
    from aro.train.posttrain_config import eval_baseline_cache_index_relpath  # noqa: PLC0415

    parent_sha = "a" * 64
    tok_path = _write_tiny_tokenizer(tmp_path / "tok_v2.json")
    tok = load_verified_tokenizer(tok_path)

    # 1. P1 #3: Exact scored-token resolution via `resolve_steps_for_scored_target` reacts to batch size and rejects under-capacity builds!
    vol_root = tmp_path / "vol_scored"
    build_dir = vol_root / "posttrain" / "data" / "pt_exact"
    rows = [
        PostTrainRow(
            f"r{i}",
            f"g{i}",
            "chat",
            "upstream_chat",
            ChatConversation(
                (
                    ChatTurn("user", f"Explain concept number {i} in clear detail."),
                    ChatTurn("assistant", f"Concept {i}: " + ("step " * 80)),
                )
            ),
        )
        for i in range(96)
    ]
    man = build_shards(
        rows,
        PostTrainBuildRecipe("pt_exact", buckets=(2048,), batch_positions=4096, min_utilization=0.5),
        tok,
        build_dir,
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=False,
    )
    probe_sc = LocalVolumeProbe(vol_root)
    probe_sc.write_json("posttrain/data/pt_exact/eval_exclusions.json", {"seed": 42, "cases_per_domain": 128, "fingerprints": []})
    target_sc = man.buckets[2048].scored_tokens // 3
    want_b4k = resolve_steps_for_scored_target(
        man, build_dir, target_sc, batch_positions=4096, world_size=1, max_seq_len=2048, long_fraction=0.0
    )
    want_b2k = resolve_steps_for_scored_target(
        man, build_dir, target_sc, batch_positions=2048, world_size=1, max_seq_len=2048, long_fraction=0.0
    )
    assert want_b2k > want_b4k
    dry_4k = execute_orchestration(
        _spec(
            stage="sft",
            gpu="H100!",
            build_id="pt_exact",
            sft_scored_tokens=target_sc,
            sft_batch_positions=4096,
            parent_path="runs/base.pt",
        ),
        dry_run=True,
        volume_probe=probe_sc,
    )
    dry_2k = execute_orchestration(
        _spec(
            stage="sft",
            gpu="H100!",
            build_id="pt_exact",
            sft_scored_tokens=target_sc,
            sft_batch_positions=2048,
            parent_path="runs/base.pt",
        ),
        dry_run=True,
        volume_probe=probe_sc,
    )
    assert cast("dict[str, object]", dry_4k["plan"])["sft_steps"] == want_b4k
    assert cast("dict[str, object]", dry_2k["plan"])["sft_steps"] == want_b2k
    # Insufficient capacity fails closed BEFORE admission!
    with pytest.raises(ValueError, match="Insufficient SFT scored tokens"):
        _ = execute_orchestration(
            _spec(
                stage="sft",
                gpu="H100!",
                build_id="pt_exact",
                sft_scored_tokens=man.buckets[2048].scored_tokens + 10_000,
                sft_batch_positions=4096,
                parent_path="runs/base.pt",
            ),
            dry_run=True,
            volume_probe=probe_sc,
        )

    # 2. P1 #4: `use_remote_probe=True` resolves exact manifest `sft_steps` during `dry_run=True` whereas offline dry-run keeps nominal steps!
    class _RemoteVolProbe(LocalVolumeProbe):
        def __init__(self) -> None:
            super().__init__(vol_root)

    monkeypatch.setattr(mp_mod, "ModalVolumeProbe", _RemoteVolProbe)
    remote_probe_plan = _spec(
        stage="sft",
        gpu="H100!",
        build_id="pt_exact",
        sft_scored_tokens=target_sc,
        sft_steps=want_b4k + 7,
        sft_batch_positions=4096,
        parent_path="runs/base.pt",
    )
    dry_offline_nom = execute_orchestration(remote_probe_plan, dry_run=True, use_remote_probe=False)
    dry_remote_exact = execute_orchestration(remote_probe_plan, dry_run=True, use_remote_probe=True)
    assert cast("dict[str, object]", dry_offline_nom["plan"])["sft_steps"] == want_b4k + 7
    assert cast("dict[str, object]", dry_remote_exact["plan"])["sft_steps"] == want_b4k

    # 3. P1 #5: Interrupted standalone `--stage sft --eval-after dev` recovers pending_eval (NOT 0 jobs!),
    #    and rejected standalone SFT blocks subsequent `--stage all` from advancing to Pref/RL!
    probe_sa = _StubReleaseProbe(tmp_path / "vol_sa")
    plan_sa = _spec(
        stage="sft",
        eval_after="dev",
        sft_steps=4,
        pref_pairs=128,
        rl_prompts=32,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    probe_sa.write_json(
        "posttrain/sa_pend/campaign_manifest.json",
        {
            "run_name": "sa_pend",
            "plan_sha256": plan_sa.canonical_sha256(),
            "accepted_parent": "runs/base.pt",
            "accepted_parent_sha256": parent_sha,
            "completed_stages": [],
            "stage_verdicts": {},
            "pending_eval": {
                "stage": "sft",
                "candidate": "runs/sft_cand.pt",
                "candidate_sha256": "c" * 64,
                "eval_panel": "dev",
            },
        },
    )
    fake_sa_rec = _FakeExecutor(sft_promoted=False)
    res_sa_rec = execute_orchestration(
        plan_sa, dry_run=False, run_name="sa_pend", executor=fake_sa_rec, volume_probe=probe_sa
    )
    assert [c[0] for c in fake_sa_rec.calls] == ["eval"]
    assert res_sa_rec.get("halted_reason") is None
    assert res_sa_rec["candidate_checkpoint"] == "runs/sft_cand.pt"
    assert res_sa_rec["final_parent"] == "runs/base.pt"
    man_sa = probe_sa.read_json("posttrain/sa_pend/campaign_manifest.json")
    assert man_sa is not None
    assert cast("dict[str, object]", man_sa["stage_verdicts"]) == {"sft": "rejected"}
    assert "sft" not in cast("list[object]", man_sa["completed_stages"])
    assert man_sa["candidate_checkpoint"] == "runs/sft_cand.pt"

    # Switching the SAME rejected campaign to `--stage all` MUST halt with `sft_not_promoted` and launch ZERO jobs!
    plan_sa_all = replace(plan_sa, stage="all", eval_after="off")
    fake_after_rej = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_after_rej = execute_orchestration(
        plan_sa_all, dry_run=False, run_name="sa_pend", executor=fake_after_rej, volume_probe=probe_sa
    )
    assert fake_after_rej.calls == []
    assert res_after_rej["halted_reason"] == "sft_not_promoted"
    assert res_after_rej["final_parent"] == "runs/base.pt"

    # Standalone `--stage sft --eval-after locked` with pending_eval schedules exactly ONE `eval_locked` job.
    probe_sa_lk = _StubReleaseProbe(tmp_path / "vol_sa_lk")
    plan_sa_lk = _spec(stage="sft", eval_after="locked", sft_steps=4, parent_path="runs/base.pt", parent_sha256=parent_sha)
    probe_sa_lk.write_json(
        "posttrain/sa_lk/campaign_manifest.json",
        {
            "run_name": "sa_lk",
            "plan_sha256": plan_sa_lk.canonical_sha256(),
            "accepted_parent": "runs/base.pt",
            "accepted_parent_sha256": parent_sha,
            "completed_stages": [],
            "pending_eval": {
                "stage": "sft",
                "candidate": "runs/sft_cand.pt",
                "candidate_sha256": "c" * 64,
                "eval_panel": "locked",
            },
        },
    )
    dry_sa_lk = execute_orchestration(plan_sa_lk, dry_run=True, run_name="sa_lk", volume_probe=probe_sa_lk)
    assert [cast("dict[str, object]", j)["kind"] for j in cast("list[object]", dry_sa_lk["scheduled_jobs"])] == [
        "eval_locked"
    ]

    # Missing candidate checkpoint after successful training MUST raise `ValueError` (no silent skip!).
    class _NoCkptExec(_FakeExecutor):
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
            if stage == "sft":
                out["checkpoint"] = None
            return out

    with pytest.raises(ValueError, match="without producing a candidate checkpoint"):
        _ = execute_orchestration(
            plan_sa,
            dry_run=False,
            executor=_NoCkptExec(),
            volume_probe=_StubReleaseProbe(tmp_path / "stub_nockpt"),
        )

    # 4. P1 #6: Completed-boundary recovery via `execute_orchestration(..., resume_from=...)` uses low-RAM sidecar
    #    without `torch.load` and rejects empty lineage, mismatched parent, mismatched input, and mismatched infer SHA!
    b_dir = tmp_path / "bound_lin"
    b_dir.mkdir()
    res_p = b_dir / "resume_step_000002.pt"
    inf_p = b_dir / "checkpoint_step_000002.pt"
    _ = res_p.write_bytes(b"not-even-a-torch-pickle")
    _ = inf_p.write_bytes(b"fake-infer-weights")
    res_sha = sha256_file(res_p)
    inf_sha = sha256_file(inf_p)
    good_par = "2" * 64
    good_inp = "3" * 64
    probe_lin = _StubReleaseProbe(b_dir, manifest_sha256=good_inp)
    plan_bound = _spec(
        stage="sft",
        sft_steps=2,
        parent_path="runs/base.pt",
        parent_sha256=good_par,
        resume_from=str(res_p),
    )
    good_lin = plan_bound.phase_canonical_sha256("sft")

    def _write_meta(snap_dict: Mapping[str, object], *, infer_sha_val: str = inf_sha) -> None:
        _ = res_p.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "resume_filename": res_p.name,
                    "resume_sha256": res_sha,
                    "infer_checkpoint": inf_p.name,
                    "infer_sha256": infer_sha_val,
                    "snapshot": snap_dict,
                }
            ),
            encoding="utf-8",
        )

    _write_meta(
        {"stage": "sft", "step": 2, "data_cursor": 2, "lineage_sha256": good_lin, "parent_sha256": good_par, "input_sha256": good_inp}
    )

    def _forbid_torch_load(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("torch.load must NOT be called when sidecar metadata exists")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    fake_bound = _FakeExecutor()
    rec_out = execute_orchestration(
        plan_bound,
        dry_run=False,
        executor=fake_bound,
        volume_probe=probe_lin,
    )
    assert fake_bound.calls == []
    assert rec_out["candidate_checkpoint"] == str(inf_p)
    assert rec_out["candidate_checkpoint_sha256"] == inf_sha

    for bad_snap, err_pat in (
        ({"stage": "sft", "step": 2, "lineage_sha256": "", "parent_sha256": good_par, "input_sha256": good_inp}, "lineage"),
        ({"stage": "sft", "step": 2, "lineage_sha256": good_lin, "parent_sha256": "9" * 64, "input_sha256": good_inp}, "parent_sha256"),
        ({"stage": "sft", "step": 2, "lineage_sha256": good_lin, "parent_sha256": good_par, "input_sha256": "8" * 64}, "input_sha256"),
    ):
        _write_meta(bad_snap)
        with pytest.raises(ValueError, match=err_pat):
            _ = execute_orchestration(
                plan_bound,
                dry_run=False,
                executor=fake_bound,
                volume_probe=probe_lin,
            )
    _write_meta(
        {"stage": "sft", "step": 2, "lineage_sha256": good_lin, "parent_sha256": good_par, "input_sha256": good_inp},
        infer_sha_val="0" * 64,
    )
    with pytest.raises(ValueError, match="inference SHA"):
        _ = execute_orchestration(
            plan_bound,
            dry_run=False,
            executor=fake_bound,
            volume_probe=probe_lin,
        )
    assert fake_bound.calls == []

    # Chained `pref` worker payload hashes the effective chained parent SHA (not original `plan.parent_sha256`).
    chained_plan = _spec(parent_path="runs/base.pt", parent_sha256="a" * 64)
    p_base_pl = build_stage_worker_payload("pref", chained_plan, parent_path="runs/sft1.pt", parent_sha256="c" * 64, attempt_dir="a")
    p_alt_pl = build_stage_worker_payload("pref", chained_plan, parent_path="runs/sft2.pt", parent_sha256="d" * 64, attempt_dir="a")
    assert p_base_pl["lineage_sha256"] != p_alt_pl["lineage_sha256"]

    # 5. P1 #7: Segment timeout NEVER consumes `downstream_reserved_usd`!
    ds_base_plan = _spec(
        stage="sft",
        gpu="H100!",
        sft_steps=1,
        eval_after="dev",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        phase_budgets=PhaseBudgets(),
    )
    ds_sft_usd = estimate(ds_base_plan, jobs=(ScheduledJob("sft", "sft"),), include_cpu_build=False).expected_compute_usd
    ds_eval_usd = estimate(
        ds_base_plan, jobs=(ScheduledJob("eval", "eval"),), include_cpu_build=False
    ).expected_compute_usd
    tight_with_downstream = round(1.20 * (ds_sft_usd + ds_eval_usd) + 0.01, 4)
    fake_ds_halt = _FakeExecutor()
    res_ds_halt = execute_orchestration(
        replace(ds_base_plan, budget_ceiling_usd=tight_with_downstream),
        dry_run=False,
        executor=fake_ds_halt,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_ds_halt"),
    )
    assert fake_ds_halt.calls == []
    assert res_ds_halt.get("halted_reason") == "budget_insufficient_for_sft_timeout"
    # Without the downstream eval reserve, the exact same ceiling easily authorizes and executes SFT.
    fake_ds_ok = _FakeExecutor(sft_seg_spend=0.02)
    res_ds_ok = execute_orchestration(
        replace(ds_base_plan, eval_after="off", budget_ceiling_usd=tight_with_downstream),
        dry_run=False,
        executor=fake_ds_ok,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_ds_ok"),
    )
    assert [c[0] for c in fake_ds_ok.calls] == ["sft"]
    assert res_ds_ok.get("halted_reason") is None

    # 6. P1 #9: Baseline cache index halves dry-run eval cost!
    probe_id = _StubReleaseProbe(tmp_path / "vol_id")
    plan_fp8_off = _spec(stage="eval", parent_path="runs/sft.pt", parent_sha256=parent_sha, sft_fp8="off")

    ev_uncached = execute_orchestration(
        plan_fp8_off,
        dry_run=True,
        baseline_path="runs/base.pt",
        baseline_sha256="b" * 64,
        eval_stage_override="sft",
        volume_probe=probe_id,
    )
    idx_rel = eval_baseline_cache_index_relpath(
        baseline_sha256="b" * 64,
        eval_panel="dev",
        eval_stage="sft",
        cases_per_domain=plan_fp8_off.dev_eval_cases_per_domain,
        grounded_cases=plan_fp8_off.dev_eval_cases_per_domain,
        eval_max_new_tokens=plan_fp8_off.eval_max_new_tokens,
        max_seq_len=plan_fp8_off.max_seq_len,
        seed=plan_fp8_off.seed,
        public_eval_max_examples=128,
    )
    probe_id.write_json("posttrain/eval_cache/deadbeef1234.json", {"stage": "sft"})
    probe_id.write_json(
        idx_rel,
        {"cache_key": "deadbeef1234", "baseline_sha256": "b" * 64, "truncated_by_deadline": False},
    )
    ev_cached = execute_orchestration(
        plan_fp8_off,
        dry_run=True,
        baseline_path="runs/base.pt",
        baseline_sha256="b" * 64,
        eval_stage_override="sft",
        volume_probe=probe_id,
    )
    uncached_eval_usd = float(str(cast("dict[str, object]", cast("dict[str, object]", ev_uncached["estimate"])["eval"])["usd"]))
    cached_eval_usd = float(str(cast("dict[str, object]", cast("dict[str, object]", ev_cached["estimate"])["eval"])["usd"]))
    assert cached_eval_usd == pytest.approx(uncached_eval_usd * 0.5, rel=1e-6)


def test_codex_round2_p1_orchestrator_fixes(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 P1 fixes: fail-closed missing release, boundary integrity, calibration binding, affirmative verdict, cached downstream."""
    import torch  # noqa: PLC0415

    from aro.train.posttrain_config import (  # noqa: PLC0415
        eval_baseline_cache_index_relpath,
    )

    parent_sha = "a" * 64
    empty_probe = LocalVolumeProbe(tmp_path / "empty_vol")

    # 1. P1 #1: Missing release fails closed when SFT is scheduled with scored tokens on remote/probed/non-dry-run;
    #    local offline dry-run without probe still works; missing release never invokes `resolve_steps_for_scored_target`!
    lite_sft_scored = _spec(stage="sft", build_id="pt_missing", parent_path="runs/base.pt", parent_sha256=parent_sha)
    dry_offline = execute_orchestration(lite_sft_scored, dry_run=True)
    assert dry_offline["admitted"] is True
    assert cast("dict[str, object]", dry_offline["plan"])["sft_steps"] == 1_024

    with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
        _ = execute_orchestration(lite_sft_scored, dry_run=True, volume_probe=empty_probe)
    with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
        _ = execute_orchestration(lite_sft_scored, dry_run=False, executor=_FakeExecutor(), volume_probe=empty_probe)
    with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
        _ = execute_orchestration(lite_sft_scored, dry_run=False, executor=_FakeExecutor())

    class _EmptyRemoteProbe(LocalVolumeProbe):
        def __init__(self) -> None:
            super().__init__(tmp_path / "empty_remote_vol")

    monkeypatch.setattr(mp_mod, "ModalVolumeProbe", _EmptyRemoteProbe)
    with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
        _ = execute_orchestration(lite_sft_scored, dry_run=True, use_remote_probe=True)

    def _forbid_resolve(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("resolve_steps_for_scored_target MUST NOT be called when release is absent")

    monkeypatch.setattr(mp_mod, "resolve_steps_for_scored_target", _forbid_resolve)
    forbid_probe = LocalVolumeProbe(tmp_path / "forbid_vol")
    p_long_ext_only = _ext_8k_spec(
        stage="long_extension",
        build_id="pt_missing",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        extension_resume="runs/resume_160k.pt",
    )
    assert execute_orchestration(p_long_ext_only, dry_run=True, volume_probe=forbid_probe)["dry_run"] is True
    # Missing release fails closed for standalone `rl` and `eval` without calling `resolve_steps_for_scored_target`!
    for need_rel_stage in ("eval", "rl"):
        p_need_rel = _spec(
            stage=need_rel_stage,
            build_id="pt_missing",
            parent_path="runs/base.pt",
            parent_sha256=parent_sha,
        )
        with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
            _ = execute_orchestration(p_need_rel, dry_run=True, volume_probe=forbid_probe)

    # Already-promoted SFT under `--stage all` (with pref off) with missing release fails closed before RL/eval!
    p_all_done = _spec(
        stage="all", pref_method="off", build_id="pt_missing", parent_path="runs/base.pt", parent_sha256=parent_sha
    )
    forbid_probe.write_json(
        "posttrain/sft_done_skip/campaign_manifest.json",
        {
            "run_name": "sft_done_skip",
            "plan_sha256": p_all_done.canonical_sha256(),
            "accepted_parent": "runs/sft_ok.pt",
            "accepted_parent_sha256": "c" * 64,
            "completed_stages": ["sft"],
            "stage_verdicts": {"sft": "promoted"},
            "pending_eval": None,
        },
    )
    with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
        _ = execute_orchestration(p_all_done, dry_run=True, run_name="sft_done_skip", volume_probe=forbid_probe)

    # 2. P1 #2: Completed-boundary recovery via `execute_orchestration(..., resume_from=...)` rejects 1 scored token short
    #    and missing sidecar + substituted sibling inference checkpoint!
    b_dir = tmp_path / "r2_bound"
    b_dir.mkdir()
    res_p = b_dir / "resume_step_000004.pt"
    inf_p = b_dir / "checkpoint_step_000004.pt"
    good_par = "2" * 64
    good_inp = "3" * 64
    probe_b = _StubReleaseProbe(b_dir, resolved_sft_steps=4, manifest_sha256=good_inp)
    plan_b_short = _spec(
        stage="sft",
        sft_steps=4,
        sft_scored_tokens=1_000,
        parent_path="runs/base.pt",
        parent_sha256=good_par,
        resume_from=str(res_p),
    )
    plan_b_exact = replace(plan_b_short, sft_scored_tokens=999)

    def _write_r2_boundary(plan_target: PostTrainSpec) -> str:
        snap_short: dict[str, object] = {
            "stage": "sft",
            "step": 4,
            "data_cursor": 4,
            "scored_tokens": 999,
            "lineage_sha256": plan_target.phase_canonical_sha256("sft"),
            "parent_sha256": good_par,
            "input_sha256": good_inp,
        }
        torch.save({"snapshot": snap_short}, res_p)
        _ = inf_p.write_bytes(b"real-infer-weights")
        r_sha = sha256_file(res_p)
        i_sha = sha256_file(inf_p)
        _ = res_p.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "resume_filename": res_p.name,
                    "resume_sha256": r_sha,
                    "infer_checkpoint": inf_p.name,
                    "infer_sha256": i_sha,
                    "snapshot": snap_short,
                }
            ),
            encoding="utf-8",
        )
        return i_sha

    fake_r2_bound = _FakeExecutor()
    _ = _write_r2_boundary(plan_b_short)
    # 1 scored token short (999 < 1000) MUST fail closed!
    with pytest.raises(ValueError, match="undertrained scored-token target"):
        _ = execute_orchestration(plan_b_short, dry_run=False, executor=fake_r2_bound, volume_probe=probe_b)

    # Exact target (999 >= 999) succeeds without invoking any training segment!
    inf_sha = _write_r2_boundary(plan_b_exact)
    ok_res = execute_orchestration(plan_b_exact, dry_run=False, executor=fake_r2_bound, volume_probe=probe_b)
    assert ok_res["candidate_checkpoint"] == str(inf_p)
    assert ok_res["candidate_checkpoint_sha256"] == inf_sha

    # Removing sidecar and substituting sibling inference checkpoint MUST FAIL!
    res_p.with_suffix(".meta.json").unlink()
    _ = inf_p.write_bytes(b"substituted-sibling-checkpoint")
    with pytest.raises(ValueError, match="verified resume_sha256"):
        _ = execute_orchestration(plan_b_exact, dry_run=False, executor=fake_r2_bound, volume_probe=probe_b)
    assert fake_r2_bound.calls == []

    # 3. P1 #5: Legacy/partial manifest with `completed_stages=["sft"]` WITHOUT affirmative `"promoted"` verdict HALTS with `sft_not_promoted`!
    probe_verdict = LocalVolumeProbe(tmp_path / "r2_verdict")
    p_all_v = _spec(
        stage="all", sft_steps=4, pref_pairs=128, rl_prompts=32, parent_path="runs/base.pt", parent_sha256=parent_sha
    )
    probe_verdict.write_json(
        "posttrain/no_verdict/campaign_manifest.json",
        {
            "run_name": "no_verdict",
            "plan_sha256": p_all_v.canonical_sha256(),
            "accepted_parent": "runs/base.pt",
            "accepted_parent_sha256": parent_sha,
            "completed_stages": ["sft"],
            "stage_verdicts": {},
            "pending_eval": None,
        },
    )
    fake_no_v = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_no_v = execute_orchestration(
        p_all_v, dry_run=False, run_name="no_verdict", executor=fake_no_v, volume_probe=probe_verdict
    )
    assert fake_no_v.calls == []
    assert res_no_v["halted_reason"] == "sft_not_promoted"

    # Standalone `pending_eval` persists AND restores original `baseline` + `baseline_sha256` across restart!
    probe_pb = _StubReleaseProbe(tmp_path / "r2_pend_base")
    p_sa_b = _spec(stage="sft", eval_after="dev", sft_steps=4, parent_path="runs/base.pt", parent_sha256=parent_sha)
    custom_base = "runs/custom_baseline.pt"
    custom_base_sha = "b" * 64
    fake_fail_eval = _FakeExecutor(sft_promoted=True, fail_on_call_idx=1, sft_seg_spend=0.5)
    with pytest.raises(RuntimeError, match="injected segment failure"):
        _ = execute_orchestration(
            p_sa_b,
            dry_run=False,
            run_name="pb_run",
            executor=fake_fail_eval,
            volume_probe=probe_pb,
            baseline_path=custom_base,
            baseline_sha256=custom_base_sha,
        )
    man_pb = probe_pb.read_json("posttrain/pb_run/campaign_manifest.json")
    assert man_pb is not None
    pend_pb = cast("dict[str, object]", man_pb["pending_eval"])
    assert pend_pb["baseline"] == custom_base
    assert pend_pb["baseline_sha256"] == custom_base_sha
    # Clear the injected running reservation from the crashed test run and resume WITHOUT passing baseline args!
    probe_pb.write_json(
        "posttrain/pb_run/campaign_ledger.json",
        {"spent_usd": 0.5, "running_usd": 0.0, "build_receipt_usd": 0.0},
    )
    fake_res_pb = _FakeExecutor(sft_promoted=True)
    res_pb = execute_orchestration(
        p_sa_b, dry_run=False, run_name="pb_run", executor=fake_res_pb, volume_probe=probe_pb
    )
    assert [c[0] for c in fake_res_pb.calls] == ["eval"]
    assert fake_res_pb.calls[0][5] == custom_base
    assert res_pb.get("halted_reason") is None

    # 5. P1 #9: Cached-baseline campaign admitted under tight ceiling executes SFT + eval WITHOUT halting on uncached downstream!
    probe_cb = _StubReleaseProbe(tmp_path / "r2_cached_ds")
    base_cb_sha = "d" * 64
    p_cb_ref = _spec(
        stage="sft",
        eval_after="dev",
        sft_steps=2,
        parent_path="runs/base.pt",
        parent_sha256=base_cb_sha,
        eval_public_examples=0,
    )
    cached_reserved = estimate(p_cb_ref, eval_baseline_cached=True).reserved_usd
    uncached_reserved = estimate(p_cb_ref, eval_baseline_cached=False).reserved_usd
    tight_ceiling = round(0.5 * (cached_reserved + uncached_reserved), 4)
    assert cached_reserved < tight_ceiling < uncached_reserved

    p_cb = replace(p_cb_ref, budget_ceiling_usd=tight_ceiling)
    cb_idx_rel = eval_baseline_cache_index_relpath(
        baseline_sha256=base_cb_sha,
        eval_panel="dev",
        eval_stage="sft",
        cases_per_domain=p_cb.dev_eval_cases_per_domain,
        grounded_cases=p_cb.dev_eval_cases_per_domain,
        eval_max_new_tokens=p_cb.eval_max_new_tokens,
        max_seq_len=p_cb.max_seq_len,
        seed=p_cb.seed,
        public_eval_max_examples=0,
    )
    probe_cb.write_json("posttrain/eval_cache/cached_base_ok.json", {"stage": "sft"})
    probe_cb.write_json(
        cb_idx_rel,
        {"cache_key": "cached_base_ok", "baseline_sha256": base_cb_sha, "truncated_by_deadline": False},
    )
    fake_cb = _FakeExecutor(sft_promoted=True, sft_seg_spend=0.02)
    res_cb = execute_orchestration(
        p_cb, dry_run=False, run_name="cb_run", executor=fake_cb, volume_probe=probe_cb
    )
    assert res_cb.get("halted_reason") is None
    assert [c[0] for c in fake_cb.calls] == ["sft", "eval"]


def test_codex_round3_orchestrator_fixes(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Round-3 fixes: exact step check, calibration lineage/gpu binding, later-stage resume identity, and all 4 release-capacity rejections."""
    import torch  # noqa: PLC0415

    from aro.data.posttrain_data import (  # noqa: PLC0415
        PostTrainBuildRecipe,
        PostTrainRow,
        build_shards,
        resolve_steps_for_scored_target,
    )
    from aro.data.scaling_corpus import load_verified_tokenizer  # noqa: PLC0415

    parent_sha = "a" * 64
    tok_path = _write_tiny_tokenizer(tmp_path / "tok_r3.json")
    tok = load_verified_tokenizer(tok_path)

    # 1. Completed boundary recovery via `execute_orchestration(..., resume_from=...)` rejects `done_units > expected_steps` (3 vs 2)!
    b_dir = tmp_path / "r3_exact_step"
    b_dir.mkdir()
    res_p = b_dir / "resume_step_000003.pt"
    inf_p = b_dir / "checkpoint_step_000003.pt"
    par_sha = "2" * 64
    inp_sha = "3" * 64
    plan_exact2 = _spec(
        stage="sft",
        sft_steps=2,
        parent_path="runs/base.pt",
        parent_sha256=par_sha,
        resume_from=str(res_p),
    )
    snap3: dict[str, object] = {
        "stage": "sft",
        "step": 3,
        "data_cursor": 3,
        "scored_tokens": 500,
        "lineage_sha256": plan_exact2.phase_canonical_sha256("sft"),
        "parent_sha256": par_sha,
        "input_sha256": inp_sha,
    }
    torch.save({"snapshot": snap3}, res_p)
    _ = inf_p.write_bytes(b"infer-3")
    _ = res_p.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "resume_filename": res_p.name,
                "resume_sha256": sha256_file(res_p),
                "infer_checkpoint": inf_p.name,
                "infer_sha256": sha256_file(inf_p),
                "snapshot": snap3,
            }
        ),
        encoding="utf-8",
    )
    fake_r3_exact = _FakeExecutor()
    with pytest.raises(ValueError, match="progress 3 != expected 2"):
        _ = execute_orchestration(
            plan_exact2,
            dry_run=False,
            executor=fake_r3_exact,
            volume_probe=_StubReleaseProbe(b_dir, manifest_sha256=inp_sha),
        )
    assert fake_r3_exact.calls == []

    # 2. Build a real non-fixture release with 0 pref pairs and known exact SFT batch count.
    vol_r3 = tmp_path / "vol_r3"
    rel_dir = vol_r3 / "posttrain" / "data" / "pt_r3"
    rows = [
        PostTrainRow(
            f"r{i}",
            f"g{i}",
            "chat",
            "upstream_chat",
            ChatConversation(
                (
                    ChatTurn("user", f"Explain concept {i} carefully."),
                    ChatTurn("assistant", f"Concept {i}: " + ("detail " * 90)),
                )
            ),
        )
        for i in range(60)
    ]
    man_r3 = build_shards(
        rows,
        PostTrainBuildRecipe("pt_r3", buckets=(2048,), batch_positions=2048, min_utilization=0.5),
        tok,
        rel_dir,
        pairs=(),
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=False,
    )
    avail_batches = man_r3.buckets[2048].num_windows
    assert avail_batches >= 3
    assert man_r3.pref_pairs == 0
    probe_r3 = LocalVolumeProbe(vol_r3)
    probe_r3.write_json("posttrain/data/pt_r3/eval_exclusions.json", {"seed": 42, "cases_per_domain": 128, "fingerprints": []})

    # 3. Resuming `--stage rl` after `--stage sft --eval-after dev` with resolved `sft_steps != nominal`
    #    MUST preserve `stage_verdicts` and keep `runs/sft.pt` as RL parent (never resetting to `runs/base.pt`)!
    target_sc = man_r3.buckets[2048].scored_tokens // 2
    resolved_steps = resolve_steps_for_scored_target(
        man_r3, rel_dir, target_sc, batch_positions=2048, world_size=1, max_seq_len=2048, long_fraction=0.0
    )
    sft_plan = _spec(
        stage="sft",
        gpu="H100!",
        eval_after="dev",
        build_id="pt_r3",
        sft_scored_tokens=target_sc,
        sft_steps=resolved_steps + 5,
        sft_batch_positions=2048,
        pref_method="off",
        rl_prompts=16,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=60.0,
    )
    assert sft_plan.sft_steps != resolved_steps
    fake_sft = _FakeExecutor(sft_promoted=True, sft_seg_spend=0.5)
    sft_out = execute_orchestration(
        sft_plan, dry_run=False, run_name="r3_camp", executor=fake_sft, volume_probe=probe_r3
    )
    assert sft_out["final_parent"] == "runs/sft.pt"
    assert cast("dict[str, object]", sft_out["plan"])["sft_steps"] == resolved_steps

    rl_plan = replace(sft_plan, stage="rl", eval_after="off")
    fake_rl = _FakeExecutor(rl_promoted=True)
    rl_out = execute_orchestration(
        rl_plan, dry_run=False, run_name="r3_camp", executor=fake_rl, volume_probe=probe_r3
    )
    assert fake_rl.calls[0][0] == "rl"
    assert fake_rl.calls[0][1] == "runs/sft.pt"
    assert rl_out["plan_sha256"] == sft_out["plan_sha256"]
    man_camp = probe_r3.read_json("posttrain/r3_camp/campaign_manifest.json")
    assert man_camp is not None
    assert cast("dict[str, object]", man_camp["stage_verdicts"]).get("sft") == "promoted"

    # 4. All 4 missing / undersized release-capacity rejections fail closed BEFORE GPU dispatch & admission!
    fake_never = _FakeExecutor()
    # (a) Missing release with explicit `sft_steps=2`:
    with pytest.raises(ValueError, match="Release 'pt_absent' not found"):
        _ = execute_orchestration(
            _spec(stage="sft", build_id="pt_absent", sft_steps=2, parent_path="runs/base.pt"),
            dry_run=False,
            executor=fake_never,
            volume_probe=probe_r3,
        )
    # (b) More SFT updates than complete batches (`avail_batches + 1` vs `avail_batches`):
    with pytest.raises(ValueError, match="Insufficient complete SFT distributed batches"):
        _ = execute_orchestration(
            _spec(
                stage="sft",
                gpu="H100!",
                build_id="pt_r3",
                sft_steps=avail_batches + 1,
                sft_batch_positions=2048,
                parent_path="runs/base.pt",
            ),
            dry_run=False,
            executor=fake_never,
            volume_probe=probe_r3,
        )
    # (c) Pref on zero-pair release:
    with pytest.raises(ValueError, match="Insufficient preference pairs"):
        _ = execute_orchestration(
            _spec(
                stage="pref",
                build_id="pt_r3",
                pref_method="simpo",
                pref_pairs=4,
                pref_batch_pairs=4,
                parent_path="runs/base.pt",
            ),
            dry_run=False,
            executor=fake_never,
            volume_probe=probe_r3,
        )
    # (d) Pref calibration on zero-pair release fails BEFORE admitting/reserving $0.11!
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = execute_orchestration(
            _spec(
                stage="calibrate",
                calibrate_for="pref",
                build_id="pt_r3",
                pref_method="simpo",
                pref_pairs=32,
                parent_path="runs/base.pt",
            ),
            dry_run=False,
            executor=fake_never,
            volume_probe=probe_r3,
        )
    assert fake_never.calls == []


def test_codex_round4_orchestrator_fixes(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Round-4 fixes: missing release RL/eval/resume, 6-window SFT cal, missing --resume, global_step long_ext, standalone eval attribution."""
    import shutil  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from aro.data.posttrain_data import (  # noqa: PLC0415
        PostTrainBuildRecipe,
        PostTrainRow,
        build_shards,
    )
    from aro.data.scaling_corpus import load_verified_tokenizer  # noqa: PLC0415
    from aro.train.sota_717m import (  # noqa: PLC0415
        ARCH_717M_SPECS,
        SCHEDULE_717M_SPECS,
        make_717m_phase_spec,
    )

    parent_sha = "a" * 64
    tok_path = _write_tiny_tokenizer(tmp_path / "tok_r4.json")
    tok = load_verified_tokenizer(tok_path)

    # 1. Missing release rejects standalone RL, standalone eval, and RL resume after promoted SFT (WITHOUT wiping `stage_verdicts`!).
    vol_r4 = tmp_path / "vol_r4"
    rel_dir = vol_r4 / "posttrain" / "data" / "pt_r4"
    rows = [
        PostTrainRow(
            f"r{i}",
            f"g{i}",
            "chat",
            "upstream_chat",
            ChatConversation(
                (
                    ChatTurn("user", f"Explain concept {i} carefully."),
                    ChatTurn("assistant", f"Concept {i}: " + ("detail " * 90)),
                )
            ),
        )
        for i in range(60)
    ]
    man_r4 = build_shards(
        rows,
        PostTrainBuildRecipe("pt_r4", buckets=(2048,), batch_positions=2048, min_utilization=0.5),
        tok,
        rel_dir,
        pairs=(),
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=False,
    )
    probe_r4 = LocalVolumeProbe(vol_r4)
    probe_r4.write_json("posttrain/data/pt_r4/eval_exclusions.json", {"seed": 42, "cases_per_domain": 128, "fingerprints": []})
    target_sc = man_r4.buckets[2048].scored_tokens // 2
    sft_plan = _spec(
        stage="sft",
        gpu="H100!",
        eval_after="dev",
        build_id="pt_r4",
        sft_scored_tokens=target_sc,
        sft_batch_positions=2048,
        pref_method="off",
        rl_prompts=16,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=60.0,
    )
    sft_out = execute_orchestration(
        sft_plan, dry_run=False, run_name="r4_camp", executor=_FakeExecutor(sft_promoted=True, sft_seg_spend=0.5), volume_probe=probe_r4
    )
    assert sft_out["final_parent"] == "runs/sft.pt"

    # 3. Standalone `--stage eval --parent runs/base.pt` after a promoted SFT campaign MUST dispatch AND report `runs/base.pt`!
    eval_base_plan = replace(sft_plan, stage="eval", eval_after="off")
    fake_eval_base = _FakeExecutor()
    eval_base_out = execute_orchestration(
        eval_base_plan,
        dry_run=False,
        run_name="r4_camp",
        executor=fake_eval_base,
        volume_probe=probe_r4,
    )
    assert len(fake_eval_base.calls) == 1
    assert fake_eval_base.calls[0][0] == "eval"
    assert fake_eval_base.calls[0][1] == "runs/base.pt"
    assert eval_base_out["evaluated_checkpoint"] == "runs/base.pt"
    assert eval_base_out["score_only"] is True
    assert eval_base_out["final_parent"] is None
    # Campaign manifest still retains promoted SFT!
    man_after_eval = probe_r4.read_json("posttrain/r4_camp/campaign_manifest.json")
    assert man_after_eval is not None
    assert man_after_eval["accepted_parent"] == "runs/sft.pt"
    assert cast("dict[str, object]", man_after_eval["stage_verdicts"]).get("sft") == "promoted"

    # Now remove the release and verify standalone RL, standalone eval, AND RL resume after promoted SFT ALL fail closed
    # WITHOUT wiping `stage_verdicts` or invoking the executor!
    shutil.rmtree(rel_dir)
    fake_never = _FakeExecutor()
    for missing_stage in ("rl", "eval"):
        p_miss = replace(sft_plan, stage=missing_stage, eval_after="off")
        with pytest.raises(ValueError, match="Release 'pt_r4' not found"):
            _ = execute_orchestration(
                p_miss, dry_run=False, run_name="r4_camp", executor=fake_never, volume_probe=probe_r4
            )
    assert fake_never.calls == []
    man_still_intact = probe_r4.read_json("posttrain/r4_camp/campaign_manifest.json")
    assert man_still_intact is not None
    assert cast("dict[str, object]", man_still_intact["stage_verdicts"]).get("sft") == "promoted"
    assert man_still_intact["accepted_parent"] == "runs/sft.pt"

    # 4. 6-window 2048-token shard rejects SFT calibration admission (2-step SFT check) BEFORE GPU dispatch!
    class _SixWindowProbe(LocalVolumeProbe):
        @override
        def inspect_release(
            self,
            build_relpath: str,
            *,
            target_scored_tokens: int | None = None,
            batch_positions: int | None = None,
            world_size: int | None = None,
            max_seq_len: int | None = None,
            long_fraction: float | None = None,
        ) -> ReleaseInspection | None:
            _ = (target_scored_tokens, batch_positions, world_size, max_seq_len, long_fraction)
            if Path(build_relpath).name != "pt_6win":
                return None
            return ReleaseInspection(
                manifest=PostTrainManifest(
                    build_id="pt_6win",
                    tokenizer_sha256="t" * 64,
                    buckets={
                        2048: BucketStats(2048, 6, 6 * 2048, 6 * 2048, 1.0, 6 * 1024, "", "", ""),
                    },
                    domain_scored_tokens={"chat": 6 * 1024},
                    unique_groups=6,
                    dropped_duplicates=0,
                    dropped_firewall=0,
                    dropped_overlength=0,
                    pref_pairs=0,
                    pref_slot_len=2048,
                    pref_ids_sha256="",
                    pref_chosen_mask_sha256="",
                    pref_rejected_mask_sha256="",
                ),
                manifest_sha256="",
            )

    probe_6w = _SixWindowProbe(tmp_path / "vol_6w")
    cal_6w_plan = _spec(
        stage="calibrate",
        calibrate_for="sft",
        build_id="pt_6win",
        sft_batch_positions=8_192,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    with pytest.raises(ValueError, match="Insufficient complete SFT distributed batches"):
        _ = execute_orchestration(cal_6w_plan, dry_run=False, executor=fake_never, volume_probe=probe_6w)
    assert fake_never.calls == []

    # 5. Explicit `--resume missing.pt` fails closed instead of silently running from step 0!
    miss_res_plan = _spec(
        stage="sft",
        sft_steps=2,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        resume_from="runs/missing_resume.pt",
    )
    with pytest.raises(ValueError, match="Explicit --resume checkpoint not found or unreadable"):
        _ = execute_orchestration(
            miss_res_plan, dry_run=False, executor=fake_never, volume_probe=_StubReleaseProbe(tmp_path / "stub_mres")
        )
    assert fake_never.calls == []

    # 6. Real scaling checkpoint with `global_step=163990` of `164000` resumes partial `long_extension` pricing ONLY 10 remaining updates!
    vol_ext = tmp_path / "vol_ext_partial"
    probe_ext = _StubReleaseProbe(vol_ext)
    ext_ckpt = vol_ext / "runs" / "resume_step_163990.pt"
    ext_ckpt.parent.mkdir(parents=True, exist_ok=True)
    ext_train_spec = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="ext_prev",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="long_extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
    )
    assert ext_train_spec.expected_parent_step == 160_000
    assert ext_train_spec.target_steps == 164_000
    torch.save(
        {"global_step": 163_990, "training_config": ext_train_spec.to_payload()},
        ext_ckpt,
    )
    meta_ext = probe_ext.read_checkpoint_meta(str(ext_ckpt))
    assert meta_ext is not None
    assert meta_ext["step"] == 163_990

    full_ext_plan = _ext_8k_spec(
        stage="long_extension",
        gpu="H100:8",
        extension_resume=str(ext_ckpt),
        parent_path="runs/base_21b.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=300.0,
        phase_budgets=PhaseBudgets(long_extension=300.0),
    )
    full_ext_est = estimate(
        full_ext_plan,
        jobs=(ScheduledJob("long_extension", "long_extension"),),
        include_cpu_build=False,
    ).extension.usd
    dry_partial = execute_orchestration(full_ext_plan, dry_run=True, volume_probe=probe_ext)
    partial_ext_usd = float(
        str(cast("dict[str, object]", cast("dict[str, object]", dry_partial["estimate"])["extension"])["usd"])
    )
    assert partial_ext_usd == pytest.approx(full_ext_est * (10.0 / 4000.0), rel=1e-5)
    # A tight ceiling well below full 4000-step cost admits and executes ONLY the remaining 10 updates with `reset_data_cursor=False`!
    tight_ext_plan = replace(
        full_ext_plan, budget_ceiling_usd=5.0, phase_budgets=PhaseBudgets(long_extension=5.0)
    )
    assert full_ext_est > 5.0
    fake_partial_ext = _FakeExecutor(ext_segments=1, ext_seg_spend=0.5)
    res_partial = execute_orchestration(
        tight_ext_plan, dry_run=False, executor=fake_partial_ext, volume_probe=probe_ext
    )
    assert res_partial.get("halted_reason") is None
    assert len(fake_partial_ext.ext_specs) == 1
    assert fake_partial_ext.ext_specs[0]["reset_data_cursor"] is False
    assert fake_partial_ext.ext_specs[0]["target_steps"] == 164_000


def test_round5_release_exclusions_eval_panel_resume_stage_and_8k_calibration_order(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Round 5 fixes: fixture/exclusion pre-admission checks, incompatible-stage resume rejection, chained partial ext, 8K cal order."""
    from dataclasses import asdict  # noqa: PLC0415

    import torch  # noqa: PLC0415

    from aro.data.chat_format import ChatConversation, ChatTurn  # noqa: PLC0415
    from aro.data.posttrain_data import PostTrainBuildRecipe, PostTrainRow, build_shards  # noqa: PLC0415
    from aro.data.scaling_corpus import (  # noqa: PLC0415
        atomic_write_json,
        load_verified_tokenizer,
        sha256_file,
    )
    from aro.train.posttrain_config import planned_jobs  # noqa: PLC0415
    from aro.train.posttrain_state import BoundarySnapshot  # noqa: PLC0415

    tok_path = _write_tiny_tokenizer(tmp_path / "tok.json")
    tok = load_verified_tokenizer(tok_path)
    vol_r5 = tmp_path / "vol_r5"
    rel_dir = vol_r5 / "posttrain" / "data" / "pt_r5_rel"
    rows = [
        PostTrainRow(
            f"r5_{i}",
            f"g5_{i}",
            "chat",
            "local_chat",
            ChatConversation(
                (
                    ChatTurn("user", f"Prompt {i}"),
                    ChatTurn("assistant", f"Answer {i}: " + ("detail " * 80)),
                )
            ),
        )
        for i in range(40)
    ]
    _ = build_shards(
        rows,
        PostTrainBuildRecipe("pt_r5_rel", buckets=(2048,), batch_positions=2048, min_utilization=0.5),
        tok,
        rel_dir,
        pairs=(),
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=False,
    )
    _ = atomic_write_json(rel_dir / "eval_exclusions.json", {"seed": 42, "cases_per_domain": 4, "fingerprints": []})
    fix_dir = vol_r5 / "posttrain" / "data" / "pt_r5_fixture"
    _ = build_shards(
        rows,
        PostTrainBuildRecipe("pt_r5_fixture", buckets=(2048,), batch_positions=2048, min_utilization=0.5),
        tok,
        fix_dir,
        pairs=(),
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=True,
    )
    probe_r5 = LocalVolumeProbe(vol_r5)
    parent_sha = "e" * 64
    fake_never = _FakeExecutor()

    # 1. Fixture release fails BEFORE touching campaign_manifest.json!
    sft_manifest_rel = "posttrain/r5_camp/campaign_manifest.json"
    probe_r5.write_json(sft_manifest_rel, {"stage_verdicts": {"sft": "promoted"}, "active_parent": "runs/sft.pt"})
    bad_fix_rl = _spec(
        stage="rl",
        build_id="pt_r5_fixture",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=300.0,
    )
    with pytest.raises(ValueError, match="Refusing fixture release 'pt_r5_fixture'"):
        _ = execute_orchestration(
            bad_fix_rl, dry_run=False, run_name="r5_camp", executor=fake_never, volume_probe=probe_r5
        )
    assert fake_never.calls == []
    kept_man = probe_r5.read_json(sft_manifest_rel)
    assert kept_man is not None
    assert kept_man["stage_verdicts"] == {"sft": "promoted"}

    # 2. SFT with eval_after="dev" and dev_eval_cases_per_domain=160 against a 4-frozen release fails BEFORE training!
    bad_eval_cases = _spec(
        stage="sft",
        eval_after="dev",
        dev_eval_cases_per_domain=160,
        build_id="pt_r5_rel",
        sft_steps=1,
        sft_batch_positions=2048,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=60.0,
    )
    with pytest.raises(ValueError, match="froze 4 cases_per_domain < requested eval cases_per_domain=160"):
        _ = execute_orchestration(bad_eval_cases, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    assert fake_never.calls == []

    # 3. Explicit --resume from incompatible stage (RL boundary passed to SFT, or SFT boundary passed to RL) fails closed!
    rl_ckpt = vol_r5 / "posttrain" / "att" / "rl_resume.pt"
    rl_ckpt.parent.mkdir(parents=True, exist_ok=True)
    snap_rl = BoundarySnapshot(
        stage="rl",
        step=2,
        policy_version=1,
        data_cursor=1,
        consumed_tokens=100,
        scored_tokens=50,
        spend_usd=0.1,
        parent_sha256=parent_sha,
        input_sha256="i",
        lineage_sha256="l",
        tokenizer_sha256="t",
        corpus_sha256="c",
    )
    torch.save({"snapshot": asdict(snap_rl)}, rl_ckpt)
    sft_with_rl_res = _spec(
        stage="sft",
        build_id="pt_r5_rel",
        sft_steps=1,
        sft_batch_positions=2048,
        resume_from=str(rl_ckpt),
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    with pytest.raises(ValueError, match="stage 'rl' does not match requested stage 'sft'"):
        _ = execute_orchestration(sft_with_rl_res, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    assert fake_never.calls == []

    # 4. Automatic 8K `all` schedules `long_extension` BEFORE `calibrate` so calibration runs on the 8K extended model!
    max_all = _ext_8k_spec(
        stage="all",
        extension_resume="runs/step_160000.pt",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    max_kinds = [j.kind for j in planned_jobs(max_all, include_calibrate=True)]
    assert max_kinds.index("long_extension") < max_kinds.index("calibrate") < max_kinds.index("sft")

    # 5. `estimate` honors `stage_remaining_fractions` so partial extension pricing is preserved on chained re-admission!
    ext_only_jobs = [j for j in planned_jobs(max_all) if j.kind == "long_extension"]
    full_ds = estimate(max_all, jobs=ext_only_jobs, include_cpu_build=False).expected_compute_usd
    part_ds = estimate(
        max_all,
        jobs=ext_only_jobs,
        include_cpu_build=False,
        stage_remaining_fractions={"long_extension": 10.0 / 4000.0},
    ).expected_compute_usd
    assert part_ds == pytest.approx(full_ds * (10.0 / 4000.0), rel=1e-5)

    # 6. Round 6: `stage="all"` with `rl_prompts=0`, `pref_method="off"`, and `<RL ckpt>` resume fails closed!
    sft_only_all = _spec(
        stage="all",
        pref_method="off",
        rl_prompts=0,
        build_id="pt_r5_rel",
        sft_steps=1,
        sft_batch_positions=2048,
        resume_from=str(rl_ckpt),
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    with pytest.raises(ValueError, match="stage 'rl' does not match requested stage 'all'"):
        _ = execute_orchestration(sft_only_all, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    assert fake_never.calls == []

    # 7. Round 6: Missing or SHA-mismatched `eval_exclusions.json` fails closed BEFORE training admission!
    bad_excl_dir = vol_r5 / "posttrain" / "data" / "pt_r6_bad_excl"
    _ = build_shards(
        rows,
        PostTrainBuildRecipe(
            "pt_r6_bad_excl",
            buckets=(2048,),
            batch_positions=2048,
            min_utilization=0.5,
            firewall_fingerprints=frozenset({"actual_fp"}),
        ),
        tok,
        bad_excl_dir,
        pairs=(),
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=False,
    )
    bad_excl_plan = _spec(
        stage="sft",
        eval_after="dev",
        build_id="pt_r6_bad_excl",
        sft_steps=1,
        sft_batch_positions=2048,
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=60.0,
    )
    with pytest.raises(ValueError, match=r"missing required eval_exclusions\.json"):
        _ = execute_orchestration(bad_excl_plan, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    _ = atomic_write_json(
        bad_excl_dir / "eval_exclusions.json", {"seed": 42, "cases_per_domain": 128, "fingerprints": ["wrong"]}
    )
    with pytest.raises(ValueError, match=r"eval_exclusions\.json SHA-256 mismatch"):
        _ = execute_orchestration(bad_excl_plan, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    assert fake_never.calls == []

    # 8. Round 6: Missing `extension_resume` fails closed BEFORE mutating campaign_manifest.json or admitting dry-run!
    no_ext_res = _ext_8k_spec(
        stage="all",
        extension_resume="",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    with pytest.raises(ValueError, match="requires extension_resume"):
        _ = execute_orchestration(no_ext_res, dry_run=True, volume_probe=probe_r5)

    # 9. Round 6: `resolve_long_extension_spec` preserves `cooldown_curve='one_minus_sqrt'` from CD2!
    from dataclasses import replace as _dc_replace  # noqa: PLC0415

    from aro.train.posttrain_config import resolve_long_extension_spec  # noqa: PLC0415
    from aro.train.sota_717m import (  # noqa: PLC0415
        ARCH_717M_SPECS,
        SCHEDULE_717M_SPECS,
        make_717m_phase_spec,
    )

    cd2_ext_base = _dc_replace(
        make_717m_phase_spec(
            ARCH_717M_SPECS["c8"],
            SCHEDULE_717M_SPECS["21b"],
            run_name="cd2_ext",
            corpus_subdir="scaling_v5/sota_v5_21b/b01",
            phase="extension",
            optimizer="muon_adamw",
            fp8_mode="safe",
            gpu="H100:8",
            global_batch_tokens=131_072,
        ),
        cooldown_curve="one_minus_sqrt",
    )
    cd2_long = resolve_long_extension_spec(
        max_all,
        run_name="cd2_long",
        resume_training_config=cd2_ext_base.to_payload(),
        resume_step=cd2_ext_base.target_steps,
    )
    assert cd2_long.cooldown_curve == "one_minus_sqrt"

    # 10. Round 7: Standalone SFT (eval_after="off") ALSO rejects corrupted `eval_exclusions.json`,
    #     AND `stage="calibrate", calibrate_for="sft"` receipt is reused by `stage="sft"` (default calibrate_for="all")!
    standalone_bad_excl = replace(bad_excl_plan, eval_after="off")
    with pytest.raises(ValueError, match=r"eval_exclusions\.json SHA-256 mismatch"):
        _ = execute_orchestration(standalone_bad_excl, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    cal_sft_plan = _spec(
        stage="calibrate", calibrate_for="sft", parent_path="runs/base.pt", parent_sha256=parent_sha
    )
    sft_default_cal_plan = _spec(stage="sft", parent_path="runs/base.pt", parent_sha256=parent_sha)
    assert cal_sft_plan.phase_canonical_sha256("calibrate") == sft_default_cal_plan.phase_canonical_sha256("calibrate")

    # 11. Round 8: Tampering `eval_exclusions.json` seed (42 -> 43) with untouched fingerprints fails closed before admission!
    _ = atomic_write_json(
        bad_excl_dir / "eval_exclusions.json", {"seed": 43, "cases_per_domain": 128, "fingerprints": ["actual_fp"]}
    )
    with pytest.raises(ValueError, match="seed 43 != manifest seed 42"):
        _ = execute_orchestration(standalone_bad_excl, dry_run=False, executor=fake_never, volume_probe=probe_r5)

    # 12. Eval worker payload wires reference checkpoint + require_reference_report for SFT evals (dev & locked)
    #     and omits them for non-SFT evals.
    ref_spec = _spec(
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        eval_reference_checkpoint="runs/ref.pt",
        eval_reference_sha256="b" * 64,
    )
    for ev_panel in ("dev", "locked"):
        sft_ev = build_stage_worker_payload(
            "eval",
            ref_spec,
            parent_path="posttrain/candidate.pt",
            parent_sha256="a" * 64,
            baseline_path=str(ref_spec.parent_path),
            baseline_sha256=ref_spec.parent_sha256,
            attempt_dir=f"posttrain/eval_{ev_panel}",
            eval_stage="sft",
            eval_panel_override=ev_panel,
        )
        assert sft_ev["reference_checkpoint"] == "runs/ref.pt"
        assert sft_ev["reference_sha256"] == "b" * 64
        assert sft_ev["require_reference_report"] is True

        pref_ev = build_stage_worker_payload(
            "eval",
            ref_spec,
            parent_path="posttrain/candidate.pt",
            parent_sha256="a" * 64,
            baseline_path=str(ref_spec.parent_path),
            baseline_sha256=ref_spec.parent_sha256,
            attempt_dir=f"posttrain/eval_pref_{ev_panel}",
            eval_stage="pref",
            eval_panel_override=ev_panel,
        )
        assert pref_ev["reference_checkpoint"] is None
        assert pref_ev["reference_sha256"] is None
        assert pref_ev["require_reference_report"] is False


def test_preference_width_admission(tmp_path: Path) -> None:
    """Only the physical width of the published slot may be costed and dispatched."""
    for width in (0, -1, 4096):
        with pytest.raises(ValueError, match="pref_slot_positions"):
            _ = _spec(stage="pref", pref_slot_positions=width)
    probe = _StubReleaseProbe(tmp_path)
    release = probe.inspect_release("pt_cd2_v4")
    assert release is not None
    with pytest.raises(ValueError, match="targeted preference mixture"):
        mp_mod._qualify_release_capacity(  # pyright: ignore[reportPrivateUsage]
            _spec(stage="pref", targeted_preferences=True, pref_pairs=2048),
            (ScheduledJob("pref", "pref"),),
            replace(release.manifest, pref_pairs=2048),
            probe=probe,
            release_rel="pt_cd2_v4",
        )
    with pytest.raises(ValueError, match="pref_slot_positions"):
        mp_mod._qualify_release_capacity(  # pyright: ignore[reportPrivateUsage]
            _spec(stage="pref", pref_slot_positions=1024),
            (ScheduledJob("pref", "pref"),),
            release.manifest,
            probe=probe,
            release_rel="pt_cd2_v4",
        )


def test_pilot_dry_run_is_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_temp_campaign_config(tmp_path)
    monkeypatch.setattr(mp_mod, "run_modal_posttrain_worker", None)
    monkeypatch.setattr(mp_mod, "ModalVolumeProbe", None)
    mp_mod.modal_main(config=str(config), stage="rl_pilot", dry_run=True)
    summary = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert summary["dry_run"]
    assert cast("dict[str, float]", summary["phase_projected_usd"])["rl"] > 0
    jobs = cast("list[dict[str, str]]", summary["scheduled_jobs"])
    assert [job["kind"] for job in jobs] == ["rl_pilot"]


def test_pilot_charges_rl_budget_and_preserves_parent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _write_temp_campaign_config(tmp_path)
    args = build_arg_parser().parse_args(["--config", str(config), "--stage", "rl_pilot"])
    plan = load_cli_config(args).spec
    probe = _StubReleaseProbe(tmp_path)
    ledger_path = tmp_path / "ledger.json"
    dispatched: list[str] = []

    def run_worker(payload: dict[str, object], *, world_size: int) -> dict[str, object]:
        dispatched.append(str(payload["stage"]))
        assert world_size == plan.world_size
        assert load_ledger(ledger_path).phase_running("rl") > 0
        assert payload["num_rollout_batches"] == plan.pilot_batches
        assert payload["min_mixed_frac"] == plan.pilot_min_mixed_frac
        assert float(str(payload["stop_deadline_unix"])) > time.time()
        return {"spend_usd": 9.0, "sandbox_spend_usd": 1.0, "gate_passed": True}

    def worker_options(**_options: object) -> SimpleNamespace:
        return SimpleNamespace(remote=run_worker)

    monkeypatch.setattr(mp_mod.run_modal_posttrain_worker, "with_options", worker_options)

    def run(spec: PostTrainSpec) -> dict[str, object]:
        return execute_orchestration(
            spec, dry_run=False, run_name="pilot", volume_probe=probe, ledger_path=ledger_path,
        )

    result = run(plan)
    assert result["final_parent"] == plan.parent_path
    assert load_ledger(ledger_path).phase_spent("rl") == pytest.approx(10.0)
    assert load_ledger(ledger_path).running_usd == 0
    with pytest.raises(ValueError, match="Budget admission"):
        _ = run(replace(plan, phase_budgets=PhaseBudgets(rl=10.0)))
    with pytest.raises(ValueError, match="Budget admission"):
        _ = run(replace(plan, budget_ceiling_usd=10.0))
    assert dispatched == ["rl_pilot"]
