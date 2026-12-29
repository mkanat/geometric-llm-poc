"""Tests for Modal post-training builder & orchestrator CLIs, dynamic sizing, budget re-admission, and handoff."""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, cast, override

import pytest
import torch

import aro
from aro.data.benchmark_registry import write_verified_posttrain_suite
from aro.data.chat_format import ChatConversation, ChatTurn
from aro.data.posttrain_data import (
    SFT_BUILD_POLICY,
    BucketStats,
    PostTrainBuildRecipe,
    PostTrainManifest,
    PostTrainRow,
    build_receipt_digest,
    matches_exclusion_fingerprints,
    normalize_fingerprint,
    read_verified_code_config,
    resolve_steps_for_scored_target,
    verify_build,
)
from aro.data.posttrain_preferences import TARGETED_SOURCE_COUNTS
from aro.data.posttrain_ranking_eval import make_ranking_eval
from aro.data.posttrain_tasks import (
    make_tool_world,
    make_tool_world_reference_conversation,
    task_prompt_fingerprint,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    sha256_file,
)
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
    eval_baseline_cache_index_relpath,
    gpu_hourly_rate_usd,
    load_data_config,
    planned_jobs,
    resolve_long_extension_spec,
    sft_execution_policy,
)
from aro.train.posttrain_state import BoundarySnapshot
from aro.train.posttrain_worker import build_eval_panel_and_tasks
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    SCHEDULE_717M_SPECS,
    make_717m_phase_spec,
)
from tests.tiny_release import build_release
from tests.tiny_tokenizer import train_tiny_tokenizer
from tools import modal_posttrain as mp_mod
from tools.modal_build_posttrain import (
    build_frozen_eval_exclusions,
    build_posttrain_release,
    passes_v5_firewall_and_holdout,
    validate_production_release,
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
    from collections.abc import Callable, Iterable, Mapping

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


def _snapshot(  # noqa: PLR0913
    stage: str,
    step: int,
    *,
    scored_tokens: int = 0,
    lineage_sha256: str = "",
    parent_sha256: str = "",
    input_sha256: str = "",
) -> dict[str, object]:
    """Build the boundary snapshot mapping that a boundary and its sidecar record."""
    return asdict(
        BoundarySnapshot(
            stage=stage,
            step=step,
            policy_version=0,
            data_cursor=step,
            consumed_tokens=0,
            scored_tokens=scored_tokens,
            spend_usd=0.0,
            parent_sha256=parent_sha256,
            input_sha256=input_sha256,
            lineage_sha256=lineage_sha256,
        )
    )


def _write_boundary(
    resume_path: Path,
    snapshot: Mapping[str, object],
    *,
    resume_bytes: bytes | None = None,
    infer_bytes: bytes = b"infer",
    infer_sha256: str | None = None,
) -> Path:
    """Write a boundary, its inference checkpoint and its `.meta.json` sidecar; return the inference path."""
    infer_path = resume_path.with_name(f"checkpoint_step_{int(str(snapshot['step'])):06d}.pt")
    if resume_bytes is None:
        torch.save({"snapshot": snapshot}, resume_path)
    else:
        _ = resume_path.write_bytes(resume_bytes)
    _ = infer_path.write_bytes(infer_bytes)
    _ = resume_path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "resume_filename": resume_path.name,
                "resume_sha256": sha256_file(resume_path),
                "infer_checkpoint": infer_path.name,
                "infer_sha256": infer_sha256 or sha256_file(infer_path),
                "snapshot": snapshot,
            }
        ),
        encoding="utf-8",
    )
    return infer_path


def _campaign_manifest(
    plan: PostTrainSpec,
    run_name: str,
    *,
    accepted_parent: str,
    accepted_parent_sha256: str,
    **overrides: object,
) -> dict[str, object]:
    """Build a campaign manifest with every key that `execute_orchestration` persists."""
    return {
        "run_name": run_name,
        "attempt_id": f"{run_name}_00000000",
        "plan_sha256": plan.canonical_sha256(),
        "initial_parent": plan.parent_path,
        "accepted_parent": accepted_parent,
        "accepted_parent_sha256": accepted_parent_sha256,
        "dev_parent": accepted_parent,
        "dev_parent_sha256": accepted_parent_sha256,
        "candidate_checkpoint": None,
        "candidate_checkpoint_sha256": None,
        "completed_stages": [],
        "stage_verdicts": {},
        "pending_eval": None,
        "pending_locked_eval": None,
        "locked_baseline": None,
        "locked_baseline_sha256": None,
        "locked_verdict": None,
        **overrides,
    }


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

    def __init__(  # noqa: PLR0913
        self,
        root: Path | None = None,
        *,
        stub_build_id: str = "pt_cd2_v4",
        resolved_sft_steps: int | None = None,
        manifest_sha256: str = "",
        tested_code_config_sha256: str | None = None,
        pref_pairs: int = 16_384,
        pref_source_counts: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(root)
        self._stub_build_id: str = stub_build_id
        self._resolved_sft_steps: int | None = resolved_sft_steps
        self._manifest_sha256: str = manifest_sha256
        self._tested_code_config_sha256: str | None = tested_code_config_sha256
        self._pref_pairs: int = pref_pairs
        self._pref_source_counts: dict[str, int] = dict(pref_source_counts or {})

    @override
    def read_json(self, rel_or_abs_path: str) -> dict[str, object] | None:
        if rel_or_abs_path == f"posttrain/data/{self._stub_build_id}/eval_exclusions.json":
            return {"seed": 42, "cases_per_domain": 128, "fingerprints": []}
        return super().read_json(rel_or_abs_path)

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
            pref_pairs=self._pref_pairs,
            pref_source_counts=self._pref_source_counts,
            pref_slot_len=2048,
            pref_ids_sha256="",
            pref_chosen_mask_sha256="",
            pref_rejected_mask_sha256="",
            exclusion_sha256=hashlib.sha256(b"").hexdigest(),
            exclusion_cases_per_domain=128,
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
    tok = train_tiny_tokenizer([
        "Compute 12 * 7 - 5 \\boxed{79} def solve(nums: list[int]) -> int: Project Aurora DOC-01 user assistant",
        "Explain topic clearly step by step and verify every single number carefully.",
        "lookup_inventory check_warehouse quote_shipment warehouse quantity total_cost within_budget properties required string integer object description backup primary offline credits shipment inventory availability",
    ], vocab_size=640)
    tok.save(str(path))
    return path


def _publish_chat_release(  # noqa: PLR0913
    vol_root: Path,
    build_id: str,
    *,
    batch_positions: int = 2048,
    exclusion_cases: int = 128,
    firewall_fingerprints: Iterable[str] = (),
    is_fixture: bool = False,
) -> PostTrainManifest:
    """Publish a small SFT-only release and its empty exclusion roster under `vol_root`."""
    vol_root.mkdir(parents=True, exist_ok=True)
    tok_path = _write_tiny_tokenizer(vol_root / "tokenizer.json")
    release_dir = vol_root / "posttrain" / "data" / build_id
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
        for i in range(96)
    ]
    manifest = build_release(
        rows,
        PostTrainBuildRecipe(
            build_id,
            buckets=(2048,),
            batch_positions=batch_positions,
            min_utilization=0.5,
            exclusion_cases_per_domain=exclusion_cases,
            firewall_fingerprints=frozenset(firewall_fingerprints),
        ),
        load_verified_tokenizer(tok_path),
        release_dir,
        tokenizer_sha256=sha256_file(tok_path),
        is_fixture=is_fixture,
    )
    if not firewall_fingerprints:
        _ = atomic_write_json(
            release_dir / "eval_exclusions.json",
            {"seed": 42, "cases_per_domain": exclusion_cases, "fingerprints": []},
        )
    return manifest


def _save_extension_checkpoint(
    path: Path, *, phase: Literal["extension", "long_extension"] = "extension", step: int = 160_000
) -> Path:
    """Save the metadata that a 717M c8 scaling checkpoint carries at `step` of `phase`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    spec = make_717m_phase_spec(
        ARCH_717M_SPECS["c8"],
        SCHEDULE_717M_SPECS["21b"],
        run_name="aro717_v5_c8_ext",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase=phase,
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
        peak_lr=0.008,
    )
    torch.save({"global_step": step, "training_config": spec.to_payload()}, path)
    return path


def _extended_campaign_plan(extension_resume: Path) -> PostTrainSpec:
    """Return a full 8K campaign that extends pretraining before SFT, preference and RL."""
    return _ext_8k_spec(
        parent_path="runs/base_21b.pt",
        extension_resume=str(extension_resume),
        sft_steps=64,
        pref_pairs=1_024,
        rl_prompts=64,
        budget_ceiling_usd=300.0,
        phase_budgets=PhaseBudgets(),
    )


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
        cal_sft_pos_per_s: float = 4_000.0,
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
        self._cal_sft_pos_per_s: float = cal_sft_pos_per_s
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
        _ = (plan, attempt_dir, checkpoint_interval_s)
        call_idx = len(self.calls)
        self.calls.append((stage, parent_path, segment_end, resume_from, eval_stage, baseline_path))
        self.call_details.append(
            {
                "stage": stage,
                "parent_path": parent_path,
                "parent_sha256": parent_sha256,
                "eval_stage": eval_stage,
                "eval_panel_override": eval_panel_override,
                "baseline_path": baseline_path,
                "baseline_sha256": baseline_sha256,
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
                    "sft_execution": sft_execution_policy(plan.sft_fp8),
                    "sft_fp8": plan.sft_fp8,
                    "max_seq_len": plan.max_seq_len,
                    "parent_sha256": parent_sha256 or ("a" * 64),
                    "build_id": plan.build_id,
                    "world_size": plan.world_size,
                    "batch_positions": plan.sft_batch_positions,
                    "lineage_sha256": plan.phase_canonical_sha256("calibrate", effective_parent_sha=parent_sha256),
                    "probes_executed": ["sft", "rl", "eval"],
                    "final_loss": 2.5,
                    "truncated_by_deadline": False,
                    "short_sft_pos_per_s": self._cal_sft_pos_per_s,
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
                # The real worker reports the hash of the checkpoint that it evaluated.
                "checkpoint_sha256": parent_sha256 or "e" * 64,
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


def test_calibration_prices_the_resolved_schedule_only_for_the_matching_recipe(tmp_path: Path) -> None:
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
        "sft_execution": sft_execution_policy(spec.sft_fp8),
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
        "truncated_by_deadline": False,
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


def test_fixture_build_is_staged_before_publication_and_validates_reuse(tmp_path: Path) -> None:  # noqa: PLR0914
    """A fixture build stages verified shards before `COMPLETE.json`, and reuse rejects any changed input."""
    tok_path = _write_tiny_tokenizer(tmp_path / "tok.json")
    tok_sha = sha256_file(tok_path)
    staged_dir = tmp_path / "posttrain" / "fixtures" / "pt_unit"
    hook_saw_incomplete = False

    def _check_staged() -> None:
        nonlocal hook_saw_incomplete
        hook_saw_incomplete = (staged_dir / "manifest.json").is_file() and not (staged_dir / "COMPLETE.json").is_file()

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
    assert man.is_fixture is True
    assert man.tokenizer_sha256 == tok_sha
    assert receipt["reused"] is False
    assert man == verify_build(staged_dir)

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
    rec_path = staged_dir / "build_receipt.json"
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


def test_v5_holdout_router_and_benchmark_firewall_screen_conversations() -> None:
    """Held-out digests are always rejected, and an active firewall also rejects contaminated chat and tool rows."""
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

    # Rows with several tool calls pass an unrelated firewall and fail once their text is indexed.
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


def test_production_build_requires_public_cache_and_volume_before_publication(tmp_path: Path) -> None:
    """A production build ingests upstream rows, and it stays unpublished without a public cache or enough rows."""
    tok_path = _write_tiny_tokenizer(tmp_path / "tok.json")
    base_data_cfg = load_data_config(DEFAULT_DATA_CONFIG_PATH.with_name("data.json"))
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
            overlong = ("word " * 1200, "Detailed long answer " * 400, "Weak long answer " * 400)
            compared = [
                (
                    f"Compare option {spec.name} {i}?",
                    f"Detailed answer {i} for {spec.name} with clear steps.",
                    f"Weak answer {i} for {spec.name} missing steps.",
                )
                for i in range(8)
            ]
            return [
                {
                    "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}],
                    "score_chosen": 5.0,
                    "score_rejected": 2.0,
                }
                for prompt, chosen, rejected in (overlong, *compared)
            ]
        return []

    # Without `public_eval_cache_dir`, contamination cannot be checked.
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
    assert {"ultrafeedback", "orca_dpo"} <= set(prod_man.pref_source_counts)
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


def test_cli_dry_run_prints_the_overridden_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`main --dry-run` applies routing flags and prints an admitted plan with its volume roles."""
    parent_sha = "c" * 64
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
            "runs/sft.pt",
            "--parent-sha256",
            parent_sha,
            "--dry-run",
        ]
    )
    assert rc == 0
    out = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert out["dry_run"] is True
    assert out["admitted"] is True
    assert out["suggested_rl_prompts"] is None
    plan_out = cast("dict[str, object]", out["plan"])
    assert (plan_out["stage"], plan_out["parent_path"], plan_out["parent_sha256"]) == ("pref", "runs/sft.pt", parent_sha)
    jobs = cast("list[dict[str, object]]", out["scheduled_jobs"])
    assert [(j["kind"], j["eval_stage"]) for j in jobs] == [("pref", None), ("eval", "pref")]
    vol_roles = cast("dict[str, dict[str, object]]", out["volume_roles"])
    assert vol_roles["/data"]["read_only"] is True
    assert vol_roles["/runs"]["read_only"] is False


def test_paid_build_receipt_replaces_the_projected_build_cost() -> None:
    """Admission charges the receipt of a finished build and does not also price a future build."""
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


def test_rejected_admission_suggests_fewer_rl_prompts_before_dispatch(tmp_path: Path) -> None:
    """An unaffordable plan raises with an affordable prompt count and launches nothing."""
    plan_low = _spec(
        stage="rl",
        rl_prompts=4_096,
        group_size=8,
        default_rl_action_tok_per_s=280.0,
        parent_path="runs/base.pt",
        budget_ceiling_usd=30.0,
        phase_budgets=PhaseBudgets(rl=60.0),
    )
    fake_low = _FakeExecutor()
    with pytest.raises(ValueError, match=r"Budget admission failed.*rl_prompts=2048"):
        _ = execute_orchestration(
            plan_low,
            dry_run=False,
            executor=fake_low,
            volume_probe=_StubReleaseProbe(tmp_path / "stub_low"),
        )
    assert fake_low.calls == []


def test_campaign_ceiling_halts_sft_between_segments(tmp_path: Path) -> None:
    """Observed spend above the estimate stops the next segment, even without a phase cap."""
    # After segment 1 spends $30, the remaining 3 project $30 + 1.20 * $90 = $138 > $100.
    ledger_mid = tmp_path / "ledger_mid.json"
    plan_mid_sft = _spec(
        stage="sft",
        sft_steps=2_048,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
        phase_budgets=PhaseBudgets(),
    )
    fake_mid = _FakeExecutor(sft_seg_spend=30.0)
    res_mid = execute_orchestration(
        plan_mid_sft,
        dry_run=False,
        ledger_path=ledger_mid,
        executor=fake_mid,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_mid"),
    )
    assert [c[2] for c in fake_mid.calls] == [512]
    assert res_mid["halted_reason"] == "budget_exhausted_before_sft_seg_1024"
    assert load_ledger(ledger_mid).spent_usd == pytest.approx(30.0)
    assert load_ledger(ledger_mid).running_usd == pytest.approx(0.0)


def test_budget_below_the_minimum_timeout_launches_nothing(tmp_path: Path) -> None:
    """A one-step SFT that is admitted on cost still needs a ceiling that covers a minimal container timeout."""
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
    assert res_tiny["halted_reason"] == "budget_insufficient_for_sft_timeout"


def test_one_step_sft_gets_a_segment_sized_timeout(tmp_path: Path) -> None:
    """A one-step segment gets a short timeout that still leaves time for startup and checkpoint load."""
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


def test_standalone_eval_reports_the_baseline_or_only_a_score(tmp_path: Path) -> None:
    """A rejected comparison returns the baseline, and an eval without a baseline returns no parent."""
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


def test_locked_campaign_screens_on_dev_before_one_locked_comparison(tmp_path: Path) -> None:
    """Each stage is screened on the dev panel, and only the final release uses the locked panel."""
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


def test_resumed_campaign_prices_and_runs_only_the_remaining_stages(tmp_path: Path) -> None:
    """A campaign with promoted SFT resumes at preference training from the promoted parent."""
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
    spent = BudgetLedger(spent_usd=30.0)
    assert not admit(plan_res_all, spent).admitted
    probe.write_json(
        "posttrain/res_camp/campaign_manifest.json",
        _campaign_manifest(
            plan_res_all,
            "res_camp",
            accepted_parent="runs/sft_promoted.pt",
            accepted_parent_sha256="c" * 64,
            completed_stages=["sft"],
            stage_verdicts={"sft": "promoted"},
        ),
    )
    res_led = tmp_path / "res_led.json"
    save_ledger(res_led, spent)
    fake_pref_res = probe_root / "runs" / "fake_pref_res.pt"
    fake_pref_res.parent.mkdir(parents=True, exist_ok=True)
    _ = _write_boundary(fake_pref_res, _snapshot("pref", 0))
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
    assert fake_res_camp.calls[0][:2] == ("pref", "runs/sft_promoted.pt")
    assert fake_res_camp.call_details[0]["parent_sha256"] == "c" * 64
    assert res_camp_out["final_parent"] == "runs/rl.pt"


def test_failed_segment_keeps_its_reservation_in_the_ledger(tmp_path: Path) -> None:
    """A crash leaves the reserved liability in `running_usd`, so a restart cannot spend it twice."""
    plan_mid_sft = _spec(
        stage="sft",
        sft_steps=2_048,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
        phase_budgets=PhaseBudgets(sft=100.0),
    )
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


def test_late_resume_runs_only_the_remaining_steps(tmp_path: Path) -> None:
    """A resume at step 128 of 129 runs one step, and every run gets its own attempt ID."""
    late_ckpt = tmp_path / "resume_step_000128.pt"
    _ = _write_boundary(late_ckpt, _snapshot("sft", 128))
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
    res_late2 = execute_orchestration(
        plan_late,
        dry_run=False,
        executor=_FakeExecutor(sft_seg_spend=1.0),
        volume_probe=_StubReleaseProbe(tmp_path / "stub_late2"),
    )
    assert res_late["attempt_id"] != res_late2["attempt_id"]


def test_budget_exhausted_by_sft_halts_before_its_eval(tmp_path: Path) -> None:
    """Overspend in SFT stops the chain, and the ledger keeps earlier reservations and the build receipt."""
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
    assert res_over["halted_reason"] == "budget_exhausted_before_eval"
    saved_led = load_ledger(ledger_over)
    assert saved_led.running_usd == pytest.approx(2.0)
    assert saved_led.build_receipt_usd == pytest.approx(1.5)
    assert saved_led.spent_usd == pytest.approx(101.0)


def test_unpromoted_extension_halts_before_sft(tmp_path: Path) -> None:
    """A rejected extension stops the campaign after its segments and paired eval."""
    plan_max = _extended_campaign_plan(_save_extension_checkpoint(tmp_path / "resume_160k.pt"))
    fake_ext_fail = _FakeExecutor(ext_promoted=False, ext_segments=2)
    res_ext_fail = execute_orchestration(
        plan_max,
        dry_run=False,
        executor=fake_ext_fail,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_ext_fail"),
    )
    # Only the first segment restarts the data cursor.
    assert fake_ext_fail.ext_specs[0]["reset_data_cursor"] is True
    assert fake_ext_fail.ext_specs[1]["reset_data_cursor"] is False
    assert fake_ext_fail.ext_specs[1]["resume_from"] == "runs/ext_seg1.pt"
    assert [c[0] for c in fake_ext_fail.calls] == ["long_extension", "long_extension", "eval"]
    assert fake_ext_fail.calls[2][4] == "long_extension"
    assert res_ext_fail["halted_reason"] == "long_extension_not_promoted"


def test_extended_campaign_chains_only_promoted_parents(tmp_path: Path) -> None:
    """Each stage trains from the last promoted checkpoint and its hash, and rejected stages are skipped over."""
    ext_resume_ckpt = _save_extension_checkpoint(tmp_path / "resume_160k.pt")
    plan_max = _extended_campaign_plan(ext_resume_ckpt)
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
    ext_sha, sft_sha, pref_sha, rl_sha = ("b" * 64, "c" * 64, "d" * 64, "f" * 64)
    assert [(d["parent_sha256"], d["baseline_path"], d["baseline_sha256"]) for d in fake.call_details] == [
        (ext_sha, "runs/base_21b.pt", None),
        (ext_sha, None, None),
        (sft_sha, "runs/ext_8k.pt", ext_sha),
        (sft_sha, None, None),
        (pref_sha, "runs/sft.pt", sft_sha),
        (sft_sha, None, None),
        (rl_sha, "runs/sft.pt", sft_sha),
    ]
    # The final spend includes the build receipt.
    assert res["final_parent"] == "runs/sft.pt"
    assert res["final_parent_sha256"] == sft_sha
    assert load_ledger(ledger_p).spent_usd == pytest.approx(83.0)
    assert float(str(res["final_spent_usd"])) == pytest.approx(85.0)


def test_modal_executor_sizes_each_container_for_its_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training and extension use the full GPU spec, eval uses one GPU, and each goes to its own Modal function."""
    dispatched: list[dict[str, object]] = []

    def _recorder(function: str) -> Callable[..., SimpleNamespace]:
        def with_options(*, gpu: str, cpu: float, memory: int, timeout: int) -> SimpleNamespace:
            def remote(payload: dict[str, object], **kwargs: int) -> dict[str, object]:
                container = {"gpu": gpu, "cpu": cpu, "memory": memory, "timeout": timeout}
                dispatched.append({"function": function, "container": container, "payload": payload, "kwargs": kwargs})
                return {"function": function}

            return SimpleNamespace(remote=remote)

        return with_options

    monkeypatch.setattr(mp_mod.run_modal_posttrain_worker, "with_options", _recorder("worker"))
    monkeypatch.setattr(mp_mod.run_modal_long_extension_segment, "with_options", _recorder("extension"))
    plan = _spec(sft_steps=300, parent_path="runs/base.pt")
    modal_exec = ModalStageExecutor(tokenizer_relpath="custom/tok.json", segment_timeout_s=1_800)
    out = modal_exec.run_posttrain_segment(
        "sft",
        plan,
        parent_path="runs/base.pt",
        parent_sha256="a" * 64,
        attempt_dir="posttrain/t/sft",
        segment_end=128,
        resume_from=None,
        timeout_s=900,
    )
    assert out == {"function": "worker"}
    sft_call = dispatched[-1]
    assert sft_call["container"] == {"gpu": "H100:4", "cpu": 16.0, "memory": 65_536, "timeout": 900}
    assert sft_call["kwargs"] == {"world_size": 4}
    sft_payload = cast("dict[str, object]", sft_call["payload"])
    # A segment is bounded without shortening the frozen schedule.
    assert (sft_payload["total_steps"], sft_payload["segment_end_step"]) == (300, 128)
    assert str(sft_payload["tokenizer_path"]).endswith("/custom/tok.json")

    _ = modal_exec.run_posttrain_segment(
        "eval",
        plan,
        parent_path="runs/sft.pt",
        parent_sha256="c" * 64,
        attempt_dir="posttrain/t/eval",
        eval_stage="sft",
        timeout_s=3_600,
    )
    eval_call = dispatched[-1]
    assert eval_call["function"] == "worker"
    # The executor's own limit wins over a longer request.
    assert eval_call["container"] == {"gpu": "H100", "cpu": 4.0, "memory": 16_384, "timeout": 1_800}
    assert eval_call["kwargs"] == {"world_size": 1}

    _ = modal_exec.run_long_extension_segment({"run_name": "ext"}, _ext_8k_spec(), timeout_s=600)
    assert dispatched[-1] == {
        "function": "extension",
        "container": {"gpu": "H100:8", "cpu": 32.0, "memory": 131_072, "timeout": 600},
        "payload": {"run_name": "ext"},
        "kwargs": {},
    }


def test_library_never_imports_tools() -> None:
    """GPU images mount `aro` without `tools`, so no library module may import it, even inside a function."""
    root = Path(aro.__file__).parent
    sources = sorted(root.rglob("*.py"))
    assert root / "train" / "posttrain_worker.py" in sources
    assert root / "train" / "posttrain_sandbox.py" in sources
    for source in sources:
        imported: list[str] = []
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
                imported.append(node.module)
        assert not [name for name in imported if name.split(".")[0] == "tools"], source


def test_stage_payloads_use_their_own_schedule_and_learning_rate() -> None:
    """Each training stage sends its own length, batch shape and learning rate, and unknown stages are rejected."""
    plan = _spec(sft_steps=300, sft_lr=1.0e-5, pref_lr=2.0e-6, rl_lr=3.0e-7, rl_kl_coeff=0.5, parent_path="runs/base.pt")

    def payload(stage: str) -> dict[str, object]:
        return build_stage_worker_payload(
            stage, plan, parent_path="runs/p.pt", parent_sha256="a" * 64, attempt_dir="a"
        )

    expected: dict[str, dict[str, object]] = {
        "calibrate": {"batch_positions": 65_536, "prompts_per_batch": 16, "group_size": 4, "peak_lr": 1.0e-5},
        "sft": {"total_steps": 300, "segment_end_step": 300, "batch_positions": 65_536, "peak_lr": 1.0e-5},
        "pref": {"total_steps": 64, "segment_end_step": 64, "batch_pairs": 32, "peak_lr": 2.0e-6},
        "rl": {"num_rollout_batches": 64, "segment_end_batch": 64, "group_size": 4, "kl_coeff": 0.5, "peak_lr": 3.0e-7},
    }
    for stage, fields in expected.items():
        sent = payload(stage)
        assert sent["stage"] == stage
        assert {key: sent[key] for key in fields} == fields
    with pytest.raises(ValueError, match="Unsupported post-training stage"):
        _ = payload("bad")


def test_paid_run_requires_a_parent_checkpoint(tmp_path: Path) -> None:
    """A run without `--parent` fails before dispatch."""
    fake = _FakeExecutor()
    plan_nop = _spec(stage="sft", sft_steps=4, parent_path=None)
    with pytest.raises(ValueError, match="--parent"):
        _ = execute_orchestration(
            plan_nop,
            dry_run=False,
            executor=fake,
            volume_probe=_StubReleaseProbe(tmp_path / "stub_nop"),
        )
    assert fake.calls == []


def test_modal_run_requires_parent_and_baseline_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an injected executor, a run that omits a checkpoint hash fails before it reaches Modal."""
    monkeypatch.setattr(mp_mod, "run_modal_posttrain_worker", None)
    probe = _StubReleaseProbe(tmp_path)
    plan = _spec(stage="eval", parent_path="runs/sft.pt")
    with pytest.raises(ValueError, match="requires explicit --parent-sha256"):
        _ = execute_orchestration(plan, dry_run=False, volume_probe=probe)
    with pytest.raises(ValueError, match="requires explicit --baseline-sha256"):
        _ = execute_orchestration(
            replace(plan, parent_sha256="c" * 64), dry_run=False, volume_probe=probe, baseline_path="runs/base.pt"
        )


def test_locked_rejection_survives_a_restart(tmp_path: Path) -> None:
    """A rejected locked comparison restores the baseline durably, and a restart repeats no eval."""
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
    fake_restart = _FakeExecutor(pref_promoted=False, rl_promoted=True, locked_promoted=False)
    res2 = execute_orchestration(plan_lk, dry_run=False, run_name="lk_rej", executor=fake_restart, volume_probe=probe_rej)
    assert res2["final_parent"] == "runs/sft.pt"
    assert fake_restart.calls == []


def test_pending_locked_eval_runs_before_the_candidate_is_released(tmp_path: Path) -> None:
    """A restart finishes an interrupted locked comparison before it accepts the candidate."""
    plan_lk = _spec(
        stage="all",
        eval_panel="locked",
        sft_steps=2,
        pref_pairs=64,
        rl_prompts=16,
        parent_path="runs/base.pt",
        budget_ceiling_usd=100.0,
    )
    probe_pend = _StubReleaseProbe(tmp_path / "p_pend")
    probe_pend.write_json(
        "posttrain/lk_pend/campaign_manifest.json",
        _campaign_manifest(
            plan_lk,
            "lk_pend",
            accepted_parent="runs/sft.pt",
            accepted_parent_sha256="c" * 64,
            dev_parent="runs/rl.pt",
            dev_parent_sha256="f" * 64,
            completed_stages=["pref", "rl", "sft"],
            stage_verdicts={"sft": "promoted", "pref": "promoted", "rl": "promoted"},
            pending_locked_eval={
                "stage": "rl",
                "candidate": "runs/rl.pt",
                "candidate_sha256": "f" * 64,
                "baseline": "runs/sft.pt",
                "baseline_sha256": "c" * 64,
            },
            locked_baseline="runs/sft.pt",
            locked_baseline_sha256="c" * 64,
        ),
    )
    fake_pend = _FakeExecutor(rl_promoted=True)
    res_pend = execute_orchestration(plan_lk, dry_run=False, run_name="lk_pend", executor=fake_pend, volume_probe=probe_pend)
    assert [
        (d["eval_panel_override"], d["parent_path"], d["parent_sha256"], d["baseline_path"], d["baseline_sha256"])
        for d in fake_pend.call_details
    ] == [("locked", "runs/rl.pt", "f" * 64, "runs/sft.pt", "c" * 64)]
    assert res_pend["final_parent"] == "runs/rl.pt"


def test_rejected_pending_extension_eval_leaves_the_extension_incomplete(tmp_path: Path) -> None:
    """Recovering a pending extension eval that fails halts the campaign without marking the stage complete."""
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
        _campaign_manifest(
            plan_max_p,
            "ext_pend",
            accepted_parent="runs/base.pt",
            accepted_parent_sha256="a" * 64,
            pending_eval={"stage": "long_extension", "candidate": "runs/ext_8k.pt", "candidate_sha256": "b" * 64, "baseline": "runs/base.pt", "baseline_sha256": "a" * 64, "eval_panel": "dev"},
        ),
    )
    fake_ext_pend = _FakeExecutor(ext_promoted=False)
    res_ext_pend = execute_orchestration(plan_max_p, dry_run=False, run_name="ext_pend", executor=fake_ext_pend, volume_probe=probe_ext)
    assert res_ext_pend["halted_reason"] == "long_extension_not_promoted"
    assert [c[0] for c in fake_ext_pend.calls] == ["eval"]
    man_after = probe_ext.read_json("posttrain/ext_pend/campaign_manifest.json")
    assert man_after is not None
    assert "long_extension" not in cast("list[object]", man_after["completed_stages"])


def test_spend_is_at_least_wall_clock_plus_sandbox_cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When a worker reports too little spend, the ledger charges the elapsed GPU time and the sandbox cost."""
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
    expected_wall = (120.0 / 3600.0) * gpu_hourly_rate_usd("H100:4") * 4
    assert load_ledger(spend_led_path).spent_usd == pytest.approx(expected_wall + 0.05, rel=1e-5)
    assert load_ledger(spend_led_path).running_usd == pytest.approx(0.0)
    assert float(str(res_spend["final_spent_usd"])) == pytest.approx(expected_wall + 0.05, rel=1e-4)


def test_load_ledger_never_understates_spend(tmp_path: Path) -> None:
    """Whichever of the local and volume ledgers records more spend wins."""
    local_stale = tmp_path / "stale_ledger.json"
    save_ledger(local_stale, BudgetLedger(spent_usd=1.0))
    probe_led = LocalVolumeProbe(tmp_path / "vol_led")
    probe_led.write_json("posttrain/c1/campaign_ledger.json", asdict(BudgetLedger(spent_usd=42.0, running_usd=3.0, build_receipt_usd=1.5)))
    loaded_led = load_ledger(local_stale, probe=probe_led, volume_ledger_relpath="posttrain/c1/campaign_ledger.json")
    assert loaded_led.spent_usd == pytest.approx(42.0)
    assert loaded_led.running_usd == pytest.approx(3.0)
    save_ledger(local_stale, BudgetLedger(spent_usd=50.0))
    ahead = load_ledger(local_stale, probe=probe_led, volume_ledger_relpath="posttrain/c1/campaign_ledger.json")
    assert ahead.spent_usd == pytest.approx(50.0)


def test_locked_eval_payload_uses_the_release_panel_and_lineage() -> None:
    """A locked eval requests the full frozen panel and carries the corpus and milestone contract."""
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


def test_resume_at_a_finished_sft_boundary_still_runs_its_eval(tmp_path: Path) -> None:
    """A resume from the last SFT step recovers its inference checkpoint, evaluates it, then trains RL from it."""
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
    inf_ckpt = _write_boundary(
        res_ckpt, _snapshot("sft", 2, scored_tokens=128, lineage_sha256=plan_done.phase_canonical_sha256("sft"))
    )
    plan_done_res = replace(plan_done, resume_from=str(res_ckpt))
    fake_done = _FakeExecutor(rl_promoted=False)
    res_done = execute_orchestration(
        plan_done_res,
        dry_run=False,
        executor=fake_done,
        volume_probe=_StubReleaseProbe(tmp_path / "stub_done"),
    )
    assert fake_done.calls[0][0] == "eval"
    assert fake_done.calls[0][1] == str(inf_ckpt)
    assert fake_done.calls[0][4] == "sft"
    assert fake_done.calls[1][0] == "rl"
    assert fake_done.calls[1][1] == str(inf_ckpt)
    assert res_done["final_parent"] == str(inf_ckpt)


def test_auto_calibration_measures_rates_before_admitting_training(tmp_path: Path) -> None:
    """Training follows calibration at a plausible rate, and a very slow measured rate stops the campaign."""
    plan = _spec(
        stage="all",
        sft_steps=2,
        pref_method="off",
        rl_prompts=16,
        parent_path="runs/base.pt",
        budget_ceiling_usd=50.0,
    )

    def run(tag: str, sft_pos_per_s: float) -> tuple[list[str], object]:
        probe = _StubReleaseProbe(tmp_path / tag)
        fake = _FakeExecutor(rl_promoted=False, cal_probe=probe, cal_run_name=tag, cal_sft_pos_per_s=sft_pos_per_s)
        res = execute_orchestration(
            plan, dry_run=False, run_name=tag, executor=fake, volume_probe=probe, auto_calibrate=True
        )
        return [c[0] for c in fake.calls], res.get("halted_reason")

    assert run("fast", 4_000.0) == (["calibrate", "sft", "eval", "rl", "eval"], None)
    kinds, halted = run("slow", 1.0)
    assert kinds == ["calibrate"]
    assert str(halted).startswith("post_calibration_admission_failed:Phase 'sft'")


def test_wall_clock_deadline_continues_from_the_last_boundary(tmp_path: Path) -> None:
    """A segment that stops at its deadline with a boundary is followed by one that resumes from it."""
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
        "sft_execution": sft_execution_policy(plan.sft_fp8),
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
        ("sft_fp8", "safe"),
        ("sft_execution", "reference-ieee-fp32-strict-no-fusion-mb2048-gap2-adamw-v3"),
        ("sft_execution", None),
        ("max_seq_len", 8192),
        ("parent_sha256", "b" * 64),
        ("parent_sha256", ""),
        ("build_id", "wrong_build"),
        ("world_size", 1),
        ("batch_positions", 32_768),
        ("lineage_sha256", "0" * 64),
        ("probes_executed", "sft"),
        ("probes_executed", []),
    )
    for idx, (field_name, bad_val) in enumerate(invalid_mutations):
        mut = dict(valid_receipt)
        mut[field_name] = bad_val
        run_tag = f"cal_bad_{idx}"
        probe.write_json(f"posttrain/{run_tag}/calibration_receipt.json", mut)
        got = _stage_usds(run_tag)
        for stage_k in ("sft", "pref", "rl", "eval"):
            assert got[stage_k] == pytest.approx(default_usds[stage_k], rel=1e-6), (
                f"mutation ({field_name}={bad_val!r}) unexpectedly repriced {stage_k}"
            )


def test_fresh_2k_campaign_is_admitted_and_completes_after_calibration(tmp_path: Path) -> None:
    """The $60 2K campaign passes a dry run and then a calibrated run at realistic spend."""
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
                        "sft_execution": sft_execution_policy(plan.sft_fp8),
                        "sft_fp8": plan.sft_fp8,
                        "max_seq_len": plan.max_seq_len,
                        "parent_sha256": parent_sha256 or ("a" * 64),
                        "build_id": plan.build_id,
                        "world_size": plan.world_size,
                        "batch_positions": plan.sft_batch_positions,
                        "lineage_sha256": plan.phase_canonical_sha256("calibrate", effective_parent_sha=parent_sha256),
                        "probes_executed": ["sft", "pref", "rl", "eval"],
                        "final_loss": 2.5,
                        "truncated_by_deadline": False,
                        "short_sft_pos_per_s": 3000.0,
                        "long_sft_pos_per_s": 800.0,
                        "pref_pos_per_s": 2400.0,
                        "rl_action_tok_per_s": 280.0,
                        "observed_mean_gen_tokens": 256.0,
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


def test_public_example_cap_applies_only_to_the_dev_panel() -> None:
    """The dev panel sends its cap or the default, and the locked panel always sends zero for the full suite."""
    lite_plan = _spec(parent_path="runs/base.pt")
    for cap, expected_dev in ((None, 128), (17, 17)):
        for panel, expected in (("dev", expected_dev), ("locked", 0)):
            payload = build_stage_worker_payload(
                "eval", replace(lite_plan, eval_public_examples=cap),
                parent_path="runs/sft.pt", parent_sha256="a" * 64, attempt_dir="a", eval_panel_override=panel,
            )
            assert payload["public_eval_max_examples"] == expected


def test_frozen_exclusions_cover_the_locked_eval_panel(tmp_path: Path) -> None:
    """Every locked grounding and math prompt is in the frozen exclusions, and the math problems are distinct."""
    tok_path = _write_tiny_tokenizer(tmp_path / "tok_pt.json")
    tok = load_verified_tokenizer(tok_path)
    frozen_128 = build_frozen_eval_exclusions(tok, seed=42, cases_per_domain=128, grounded_budgets=(256,))
    lk_panel, lk_tasks, _, _ = build_eval_panel_and_tasks(
        tok,
        panel_id="lk_check",
        panel_kind="locked",
        cases_per_domain=128,
        seed=42,
        max_new_tokens=32,
        model_max_seq_len=2048,
    )
    lk_grounded = [lk_tasks[c.case_id] for c in lk_panel.cases if c.domain == "grounding"]
    assert len(lk_grounded) == 256
    assert sum(1 for t in lk_grounded if task_prompt_fingerprint(t) in frozen_128) == 256

    lk_math = [lk_tasks[c.case_id] for c in lk_panel.cases if c.domain == "math"]
    assert len(lk_math) == 128
    assert len({str(t.private_key["canonical_key"]) for t in lk_math}) == 128
    assert sum(1 for t in lk_math if task_prompt_fingerprint(t) in frozen_128) == 128


@pytest.mark.parametrize("width", [2048, 8192])
def test_exclusions_cover_the_actual_evaluation_requests(tmp_path: Path, width: int) -> None:
    tok = load_verified_tokenizer(_write_tiny_tokenizer(tmp_path / "tok_pt.json"))
    budgets = (256, 4096, 7168) if width >= 8192 else (256,)
    n = 16
    excluded = build_frozen_eval_exclusions(tok, seed=42, cases_per_domain=n, grounded_budgets=budgets)
    splits: tuple[Literal["dev", "locked"], ...] = ("dev", "locked")
    for split in splits:
        panel, tasks, _, _ = build_eval_panel_and_tasks(
            tok, panel_id=split, panel_kind=split, cases_per_domain=n, seed=42,
            max_new_tokens=1024, model_max_seq_len=width,
        )
        assert len(panel.cases) == len(tasks) + n
        assert all(task_prompt_fingerprint(t) in excluded for t in tasks.values())
        for task in tasks.values():
            users = [turn.content for turn in task.prompt_turns if turn.role == "user"]
            assert normalize_fingerprint("\n".join(users)) in excluded
            for user in users:
                turn_fp = normalize_fingerprint(user)
                assert turn_fp in excluded
                if len(users) > 1:
                    conv = ChatConversation((*task.prompt_turns, ChatTurn("assistant", "done")))
                    assert matches_exclusion_fingerprints(
                        conv, normalize_fingerprint("\n".join(users)), frozenset({turn_fp}),
                    )
        for i in range(n):
            assert normalize_fingerprint(make_ranking_eval(42, i, split=split).prompt) in excluded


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
        _campaign_manifest(
            plan,
            "pend_sft",
            accepted_parent="runs/base.pt",
            accepted_parent_sha256="a" * 64,
            pending_eval={
                "stage": "sft",
                "candidate": "runs/sft_192.pt",
                "candidate_sha256": "b" * 64,
                "baseline": "runs/base.pt",
                "baseline_sha256": "a" * 64,
                "eval_panel": "dev",
            },
        ),
    )
    probe.write_json(
        "posttrain/pend_sft/campaign_ledger.json",
        asdict(BudgetLedger(spent_usd=4.65, build_receipt_usd=0.12)),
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


def test_cli_flags_override_the_config_and_eval_after_defaults_off_for_eval(tmp_path: Path) -> None:
    """Runtime flags replace config routing, and `--stage eval` cannot be combined with `--eval-after`."""
    parent_sha = "c" * 64
    ws1_cfg_path = _write_temp_campaign_config(tmp_path / "ws1_cfg", stage="rl", eval_after="off")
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
            "runs/other.pt",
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
    assert loaded_cli.spec.parent_path == "runs/other.pt"
    assert loaded_cli.spec.parent_sha256 == parent_sha
    assert loaded_cli.spec.resume_from == "runs/sft_res.pt"
    assert loaded_cli.spec.eval_panel == "locked"
    assert loaded_cli.spec.eval_after == "dev"

    # `--stage eval` / `--stage calibrate` with config `eval_after="dev"` default `eval_after="off"`,
    # while explicit `--stage eval --eval-after dev` fails closed.
    dev_cfg_path = _write_temp_campaign_config(tmp_path / "dev_cfg", eval_after="dev")
    for stage in ("eval", "calibrate"):
        ns_auto = build_arg_parser().parse_args(["--config", str(dev_cfg_path), "--stage", stage])
        assert load_cli_config(ns_auto).spec.eval_after == "off"
    ns_ev_bad = build_arg_parser().parse_args(
        ["--config", str(dev_cfg_path), "--stage", "eval", "--eval-after", "dev"]
    )
    with pytest.raises(ValueError, match="eval_after"):
        _ = load_cli_config(ns_ev_bad)
    with pytest.raises(SystemExit):
        _ = build_arg_parser().parse_args(["--tier", "lite"])


def test_stage_payloads_carry_eval_sizes_and_phase_lineage() -> None:
    """Payloads carry the plan's precision, LR scales and eval sizes with a lineage hash for their own phase."""
    parent_sha = "a" * 64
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


def test_standalone_sft_reports_its_candidate_apart_from_the_accepted_parent(tmp_path: Path) -> None:
    """Standalone SFT always reports its candidate and changes the accepted parent only after promotion."""
    parent_sha = "a" * 64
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

    # Without an eval, the parent cannot change.
    plan_sft_plain = _spec(stage="sft", sft_steps=4, parent_path="runs/base.pt", parent_sha256=parent_sha)
    res_plain = execute_orchestration(
        plan_sft_plain,
        dry_run=False,
        executor=_FakeExecutor(sft_seg_spend=0.5),
        volume_probe=_StubReleaseProbe(tmp_path / "stub_sft_plain"),
    )
    assert res_plain["candidate_checkpoint"] == "runs/sft.pt"
    assert res_plain["final_parent"] == "runs/base.pt"


def test_rejected_sft_halts_the_full_chain(tmp_path: Path) -> None:
    """A rejected SFT stops `--stage all` before preference training, in a fresh run and after a pending eval."""
    parent_sha = "a" * 64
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
        _campaign_manifest(
            plan_all_small,
            "sft_rej_pend",
            accepted_parent="runs/base.pt",
            accepted_parent_sha256=parent_sha,
            pending_eval={
                "stage": "sft",
                "candidate": "runs/sft.pt",
                "candidate_sha256": "c" * 64,
                "baseline": "runs/base.pt",
                "baseline_sha256": parent_sha,
                "eval_panel": "dev",
            },
        ),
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


def test_phase_cap_halts_sft_while_the_campaign_has_room(tmp_path: Path) -> None:
    """The SFT cap stops the next segment below the campaign ceiling, and the ledger records spend by phase."""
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
    assert res_phase["halted_reason"] == "phase_budget_exhausted_before_sft_seg_1024"
    reloaded = load_ledger(led_phase_path)
    assert reloaded.spent_usd == pytest.approx(30.0)
    assert reloaded.phase_spent("sft") == pytest.approx(30.0)
    assert reloaded.phase_spent("eval") == pytest.approx(0.0)


def test_standalone_extension_runs_until_its_last_segment(tmp_path: Path) -> None:
    """A standalone extension runs all ten segments and reports a candidate without changing the parent."""
    ext_only_ckpt = _save_extension_checkpoint(tmp_path / "resume_160k_standalone.pt")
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


def test_scored_token_target_resolves_against_the_published_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A probed run takes its exact SFT steps from the release, and a release with too few tokens is rejected."""
    vol_root = tmp_path / "vol_scored"
    build_dir = vol_root / "posttrain" / "data" / "pt_exact"
    man = _publish_chat_release(vol_root, "pt_exact", batch_positions=4096)
    probe_sc = LocalVolumeProbe(vol_root)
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

    # An offline dry run keeps the nominal steps, and a remote probe resolves them.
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


def test_interrupted_standalone_sft_recovers_its_pending_eval(tmp_path: Path) -> None:
    """A restart runs only the pending eval, and its rejection also blocks a later `--stage all`."""
    parent_sha = "a" * 64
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
        _campaign_manifest(
            plan_sa,
            "sa_pend",
            accepted_parent="runs/base.pt",
            accepted_parent_sha256=parent_sha,
            pending_eval={
                "stage": "sft",
                "candidate": "runs/sft_cand.pt",
                "candidate_sha256": "c" * 64,
                "baseline": "runs/base.pt",
                "baseline_sha256": parent_sha,
                "eval_panel": "dev",
            },
        ),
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
        _campaign_manifest(
            plan_sa_lk,
            "sa_lk",
            accepted_parent="runs/base.pt",
            accepted_parent_sha256=parent_sha,
            pending_eval={
                "stage": "sft",
                "candidate": "runs/sft_cand.pt",
                "candidate_sha256": "c" * 64,
                "baseline": "runs/base.pt",
                "baseline_sha256": parent_sha,
                "eval_panel": "locked",
            },
        ),
    )
    dry_sa_lk = execute_orchestration(plan_sa_lk, dry_run=True, run_name="sa_lk", volume_probe=probe_sa_lk)
    assert [cast("dict[str, object]", j)["kind"] for j in cast("list[object]", dry_sa_lk["scheduled_jobs"])] == [
        "eval_locked"
    ]


def test_training_without_a_candidate_checkpoint_raises(tmp_path: Path) -> None:
    """A training stage that returns no checkpoint is an error instead of a skipped eval."""
    plan_sa = _spec(
        stage="sft",
        eval_after="dev",
        sft_steps=4,
        parent_path="runs/base.pt",
        parent_sha256="a" * 64,
    )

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


def test_completed_boundary_recovers_from_its_sidecar_and_rejects_mismatches(tmp_path: Path) -> None:
    """Recovery reads only the sidecar, and any mismatched identity or checkpoint hash is rejected."""
    b_dir = tmp_path / "bound_lin"
    b_dir.mkdir()
    res_p = b_dir / "resume_step_000002.pt"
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

    good_snap = _snapshot("sft", 2, lineage_sha256=good_lin, parent_sha256=good_par, input_sha256=good_inp)
    # The resume file cannot be unpickled, so recovery must not load it.
    inf_p = _write_boundary(res_p, good_snap, resume_bytes=b"not-even-a-torch-pickle")
    inf_sha = sha256_file(inf_p)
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
        ({**good_snap, "lineage_sha256": ""}, "lineage"),
        ({**good_snap, "parent_sha256": "9" * 64}, "parent_sha256"),
        ({**good_snap, "input_sha256": "8" * 64}, "input_sha256"),
    ):
        _ = _write_boundary(res_p, bad_snap)
        with pytest.raises(ValueError, match=err_pat):
            _ = execute_orchestration(
                plan_bound,
                dry_run=False,
                executor=fake_bound,
                volume_probe=probe_lin,
            )
    _ = _write_boundary(res_p, good_snap, infer_sha256="0" * 64)
    with pytest.raises(ValueError, match="inference SHA"):
        _ = execute_orchestration(
            plan_bound,
            dry_run=False,
            executor=fake_bound,
            volume_probe=probe_lin,
        )
    _write_boundary(res_p, good_snap).unlink()
    with pytest.raises(ValueError, match="inference checkpoint missing"):
        _ = execute_orchestration(plan_bound, dry_run=False, executor=fake_bound, volume_probe=probe_lin)
    _ = _write_boundary(res_p, good_snap)
    _ = res_p.write_bytes(b"replaced after the sidecar was written")
    with pytest.raises(ValueError, match="sidecar SHA-256 mismatch"):
        _ = execute_orchestration(plan_bound, dry_run=False, executor=fake_bound, volume_probe=probe_lin)
    assert fake_bound.calls == []


def test_pref_lineage_follows_the_chained_parent() -> None:
    """Preference lineage hashes the promoted SFT parent instead of the campaign's original parent."""
    chained_plan = _spec(parent_path="runs/base.pt", parent_sha256="a" * 64)
    p_base_pl = build_stage_worker_payload("pref", chained_plan, parent_path="runs/sft1.pt", parent_sha256="c" * 64, attempt_dir="a")
    p_alt_pl = build_stage_worker_payload("pref", chained_plan, parent_path="runs/sft2.pt", parent_sha256="d" * 64, attempt_dir="a")
    assert p_base_pl["lineage_sha256"] != p_alt_pl["lineage_sha256"]


def test_segment_timeout_leaves_the_downstream_eval_reserve(tmp_path: Path) -> None:
    """A ceiling that only just covers SFT and its eval launches SFT only when no eval follows."""
    parent_sha = "a" * 64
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


def test_cached_baseline_halves_the_projected_eval_cost(tmp_path: Path) -> None:
    """A cached baseline report removes one of the two model evaluations from the estimate."""
    parent_sha = "a" * 64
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


def test_missing_release_is_rejected_except_in_an_offline_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every probed stage that reads the release fails when it is absent. The extension does not need it."""
    parent_sha = "a" * 64
    empty_probe = LocalVolumeProbe(tmp_path / "empty_vol")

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

    forbid_probe = LocalVolumeProbe(tmp_path / "forbid_vol")
    p_long_ext_only = _ext_8k_spec(
        stage="long_extension",
        build_id="pt_missing",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        extension_resume="runs/resume_160k.pt",
    )
    assert execute_orchestration(p_long_ext_only, dry_run=True, volume_probe=forbid_probe)["dry_run"] is True
    for need_rel_stage in ("eval", "rl"):
        p_need_rel = _spec(
            stage=need_rel_stage,
            build_id="pt_missing",
            parent_path="runs/base.pt",
            parent_sha256=parent_sha,
        )
        with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
            _ = execute_orchestration(p_need_rel, dry_run=True, volume_probe=forbid_probe)

    # A campaign with promoted SFT still needs the release for RL.
    p_all_done = _spec(
        stage="all", pref_method="off", build_id="pt_missing", parent_path="runs/base.pt", parent_sha256=parent_sha
    )
    forbid_probe.write_json(
        "posttrain/sft_done_skip/campaign_manifest.json",
        _campaign_manifest(
            p_all_done,
            "sft_done_skip",
            accepted_parent="runs/sft_ok.pt",
            accepted_parent_sha256="c" * 64,
            completed_stages=["sft"],
            stage_verdicts={"sft": "promoted"},
        ),
    )
    with pytest.raises(ValueError, match="Release 'pt_missing' not found"):
        _ = execute_orchestration(p_all_done, dry_run=True, run_name="sft_done_skip", volume_probe=forbid_probe)


def test_boundary_recovery_requires_the_scored_target_and_the_sidecar(tmp_path: Path) -> None:
    """A finished boundary is rejected one scored token short, or once its sidecar is gone."""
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
        snap_short = _snapshot(
            "sft",
            4,
            scored_tokens=999,
            lineage_sha256=plan_target.phase_canonical_sha256("sft"),
            parent_sha256=good_par,
            input_sha256=good_inp,
        )
        return sha256_file(_write_boundary(res_p, snap_short))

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
    with pytest.raises(ValueError, match="not found or unreadable"):
        _ = execute_orchestration(plan_b_exact, dry_run=False, executor=fake_r2_bound, volume_probe=probe_b)
    assert fake_r2_bound.calls == []


def test_completed_sft_without_a_verdict_halts_the_chain(tmp_path: Path) -> None:
    """A manifest that marks SFT complete without a promotion does not continue to preference training."""
    parent_sha = "a" * 64
    probe_verdict = LocalVolumeProbe(tmp_path / "r2_verdict")
    p_all_v = _spec(
        stage="all", sft_steps=4, pref_pairs=128, rl_prompts=32, parent_path="runs/base.pt", parent_sha256=parent_sha
    )
    probe_verdict.write_json(
        "posttrain/no_verdict/campaign_manifest.json",
        _campaign_manifest(
            p_all_v,
            "no_verdict",
            accepted_parent="runs/base.pt",
            accepted_parent_sha256=parent_sha,
            completed_stages=["sft"],
        ),
    )
    fake_no_v = _FakeExecutor(pref_promoted=True, rl_promoted=True)
    res_no_v = execute_orchestration(
        p_all_v, dry_run=False, run_name="no_verdict", executor=fake_no_v, volume_probe=probe_verdict
    )
    assert fake_no_v.calls == []
    assert res_no_v["halted_reason"] == "sft_not_promoted"


def test_pending_eval_keeps_its_custom_baseline_across_a_restart(tmp_path: Path) -> None:
    """A crashed eval resumes against the baseline it started with, without repeating the flags."""
    parent_sha = "a" * 64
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
        asdict(BudgetLedger(spent_usd=0.5)),
    )
    fake_res_pb = _FakeExecutor(sft_promoted=True)
    res_pb = execute_orchestration(
        p_sa_b, dry_run=False, run_name="pb_run", executor=fake_res_pb, volume_probe=probe_pb
    )
    assert [c[0] for c in fake_res_pb.calls] == ["eval"]
    assert fake_res_pb.call_details[0]["baseline_path"] == custom_base
    assert fake_res_pb.call_details[0]["baseline_sha256"] == custom_base_sha
    assert res_pb.get("halted_reason") is None


def test_cached_baseline_campaign_completes_under_a_tight_ceiling(tmp_path: Path) -> None:
    """A ceiling between the cached and uncached costs is enough for SFT and its eval."""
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


def test_boundary_past_the_planned_step_is_rejected(tmp_path: Path) -> None:
    """A boundary at step 3 cannot complete a two-step plan."""
    b_dir = tmp_path / "r3_exact_step"
    b_dir.mkdir()
    res_p = b_dir / "resume_step_000003.pt"
    par_sha = "2" * 64
    inp_sha = "3" * 64
    plan_exact2 = _spec(
        stage="sft",
        sft_steps=2,
        parent_path="runs/base.pt",
        parent_sha256=par_sha,
        resume_from=str(res_p),
    )
    _ = _write_boundary(
        res_p,
        _snapshot(
            "sft",
            3,
            scored_tokens=500,
            lineage_sha256=plan_exact2.phase_canonical_sha256("sft"),
            parent_sha256=par_sha,
            input_sha256=inp_sha,
        ),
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


def test_rl_resume_keeps_the_promoted_sft_parent(tmp_path: Path) -> None:
    """A later RL run resolves the same SFT steps, so it keeps the verdict and trains from the promoted SFT."""
    parent_sha = "a" * 64
    vol_r3 = tmp_path / "vol_r3"
    rel_dir = vol_r3 / "posttrain" / "data" / "pt_r3"
    man_r3 = _publish_chat_release(vol_r3, "pt_r3")
    probe_r3 = LocalVolumeProbe(vol_r3)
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
    assert fake_rl.calls[0][:2] == ("rl", "runs/sft.pt")
    assert fake_rl.call_details[0]["parent_sha256"] == "c" * 64
    assert rl_out["plan_sha256"] == sft_out["plan_sha256"]
    man_camp = probe_r3.read_json("posttrain/r3_camp/campaign_manifest.json")
    assert man_camp is not None
    assert cast("dict[str, object]", man_camp["stage_verdicts"]).get("sft") == "promoted"


def test_undersized_release_is_rejected_before_dispatch(tmp_path: Path) -> None:
    """A release with too few batches or no preference pairs fails before any job is launched."""
    vol_r3 = tmp_path / "vol_r3"
    man_r3 = _publish_chat_release(vol_r3, "pt_r3")
    avail_batches = man_r3.buckets[2048].num_windows
    assert avail_batches >= 3
    assert man_r3.pref_pairs == 0
    probe_r3 = LocalVolumeProbe(vol_r3)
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
    # (d) Pref calibration on zero-pair release:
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


def test_standalone_eval_and_missing_release_keep_the_campaign_verdicts(tmp_path: Path) -> None:  # noqa: PLR0914
    """A standalone eval scores its own parent, and neither it nor a missing release changes the promoted SFT."""
    parent_sha = "a" * 64
    vol_r4 = tmp_path / "vol_r4"
    rel_dir = vol_r4 / "posttrain" / "data" / "pt_r4"
    man_r4 = _publish_chat_release(vol_r4, "pt_r4")
    probe_r4 = LocalVolumeProbe(vol_r4)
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

    # Without the release, RL and eval fail and leave the manifest alone.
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


def test_sft_calibration_needs_two_complete_batches(tmp_path: Path) -> None:
    """Six windows cannot fill the two batches that an SFT calibration probe runs."""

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
                    exclusion_sha256=hashlib.sha256(b"").hexdigest(),
                    exclusion_cases_per_domain=128,
                ),
                manifest_sha256="",
            )

    probe_6w = _SixWindowProbe(tmp_path / "vol_6w")
    probe_6w.write_json(
        "posttrain/data/pt_6win/eval_exclusions.json", {"seed": 42, "cases_per_domain": 128, "fingerprints": []}
    )
    cal_6w_plan = _spec(
        stage="calibrate",
        calibrate_for="sft",
        build_id="pt_6win",
        sft_batch_positions=8_192,
        parent_path="runs/base.pt",
        parent_sha256="a" * 64,
    )
    fake_never = _FakeExecutor()
    with pytest.raises(ValueError, match="Insufficient complete SFT distributed batches"):
        _ = execute_orchestration(cal_6w_plan, dry_run=False, executor=fake_never, volume_probe=probe_6w)
    assert fake_never.calls == []


def test_missing_resume_checkpoint_is_rejected(tmp_path: Path) -> None:
    """An explicit `--resume` that does not exist fails instead of training from step 0."""
    fake_never = _FakeExecutor()
    miss_res_plan = _spec(
        stage="sft",
        sft_steps=2,
        parent_path="runs/base.pt",
        parent_sha256="a" * 64,
        resume_from="runs/missing_resume.pt",
    )
    with pytest.raises(ValueError, match="Explicit --resume checkpoint not found or unreadable"):
        _ = execute_orchestration(
            miss_res_plan, dry_run=False, executor=fake_never, volume_probe=_StubReleaseProbe(tmp_path / "stub_mres")
        )
    assert fake_never.calls == []


def test_partial_extension_prices_and_runs_only_its_remaining_steps(tmp_path: Path) -> None:
    """An extension checkpoint at step 163,990 of 164,000 costs ten updates and keeps its data cursor."""
    parent_sha = "a" * 64
    vol_ext = tmp_path / "vol_ext_partial"
    probe_ext = _StubReleaseProbe(vol_ext)
    ext_ckpt = _save_extension_checkpoint(
        vol_ext / "runs" / "resume_step_163990.pt", phase="long_extension", step=163_990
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
    # A ceiling far below the full 4,000-step cost still admits the remainder.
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


def test_fixture_release_is_refused_without_touching_the_campaign(tmp_path: Path) -> None:
    """A fixture release fails before the campaign manifest changes or anything is launched."""
    vol_r5 = tmp_path / "vol_r5"
    _ = _publish_chat_release(vol_r5, "pt_r5_fixture", is_fixture=True)
    probe_r5 = LocalVolumeProbe(vol_r5)
    parent_sha = "e" * 64
    fake_never = _FakeExecutor()
    sft_manifest_rel = "posttrain/r5_camp/campaign_manifest.json"
    bad_fix_rl = _spec(
        stage="rl",
        build_id="pt_r5_fixture",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
        budget_ceiling_usd=300.0,
    )
    probe_r5.write_json(
        sft_manifest_rel,
        _campaign_manifest(
            bad_fix_rl,
            "r5_camp",
            accepted_parent="runs/sft.pt",
            accepted_parent_sha256="c" * 64,
            stage_verdicts={"sft": "promoted"},
        ),
    )
    with pytest.raises(ValueError, match="Refusing fixture release 'pt_r5_fixture'"):
        _ = execute_orchestration(
            bad_fix_rl, dry_run=False, run_name="r5_camp", executor=fake_never, volume_probe=probe_r5
        )
    assert fake_never.calls == []
    kept_man = probe_r5.read_json(sft_manifest_rel)
    assert kept_man is not None
    assert kept_man["stage_verdicts"] == {"sft": "promoted"}


def test_eval_larger_than_the_frozen_exclusions_is_rejected(tmp_path: Path) -> None:
    """A release that froze 4 cases per domain cannot support a 160-case eval, so SFT never starts."""
    vol_r5 = tmp_path / "vol_r5"
    _ = _publish_chat_release(vol_r5, "pt_r5_rel", exclusion_cases=4)
    probe_r5 = LocalVolumeProbe(vol_r5)
    parent_sha = "e" * 64
    fake_never = _FakeExecutor()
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


def test_resume_stage_must_be_enabled_by_the_plan(tmp_path: Path) -> None:
    """An RL boundary cannot resume SFT, or a full chain that has no RL stage."""
    vol_r5 = tmp_path / "vol_r5"
    probe_r5 = LocalVolumeProbe(vol_r5)
    parent_sha = "e" * 64
    fake_never = _FakeExecutor()
    rl_ckpt = vol_r5 / "posttrain" / "att" / "rl_resume.pt"
    rl_ckpt.parent.mkdir(parents=True, exist_ok=True)
    _ = _write_boundary(rl_ckpt, _snapshot("rl", 2, parent_sha256=parent_sha))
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


def test_extension_runs_before_calibration_and_sft() -> None:
    """Calibration must measure the extended 8K model, so the extension comes first."""
    max_all = _ext_8k_spec(extension_resume="runs/step_160000.pt", parent_path="runs/base.pt")
    max_kinds = [j.kind for j in planned_jobs(max_all, include_calibrate=True)]
    assert max_kinds.index("long_extension") < max_kinds.index("calibrate") < max_kinds.index("sft")


def test_exclusion_artifact_must_match_the_release(tmp_path: Path) -> None:
    """A missing, altered or reseeded `eval_exclusions.json` stops SFT, with or without an eval."""
    vol_r5 = tmp_path / "vol_r5"
    bad_excl_dir = vol_r5 / "posttrain" / "data" / "pt_r6_bad_excl"
    _ = _publish_chat_release(
        vol_r5, "pt_r6_bad_excl", exclusion_cases=128, firewall_fingerprints=("actual_fp",)
    )
    probe_r5 = LocalVolumeProbe(vol_r5)
    parent_sha = "e" * 64
    fake_never = _FakeExecutor()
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
    standalone_bad_excl = replace(bad_excl_plan, eval_after="off")
    with pytest.raises(ValueError, match=r"eval_exclusions\.json SHA-256 mismatch"):
        _ = execute_orchestration(standalone_bad_excl, dry_run=False, executor=fake_never, volume_probe=probe_r5)
    _ = atomic_write_json(
        bad_excl_dir / "eval_exclusions.json", {"seed": 43, "cases_per_domain": 128, "fingerprints": ["actual_fp"]}
    )
    with pytest.raises(ValueError, match="seed 43 != manifest seed 42"):
        _ = execute_orchestration(standalone_bad_excl, dry_run=False, executor=fake_never, volume_probe=probe_r5)


def test_sft_calibration_receipt_serves_the_sft_stage() -> None:
    """`--stage calibrate` for SFT and `--stage sft` share one calibration lineage."""
    parent_sha = "a" * 64
    cal_sft_plan = _spec(
        stage="calibrate", calibrate_for="sft", parent_path="runs/base.pt", parent_sha256=parent_sha
    )
    sft_default_cal_plan = _spec(stage="sft", parent_path="runs/base.pt", parent_sha256=parent_sha)
    assert cal_sft_plan.phase_canonical_sha256("calibrate") == sft_default_cal_plan.phase_canonical_sha256("calibrate")


def test_extension_requires_a_resume_checkpoint(tmp_path: Path) -> None:
    """A plan that runs the extension without `extension_resume` fails, even in a dry run."""
    parent_sha = "a" * 64
    no_ext_res = _ext_8k_spec(
        stage="all",
        extension_resume="",
        parent_path="runs/base.pt",
        parent_sha256=parent_sha,
    )
    with pytest.raises(ValueError, match="requires extension_resume"):
        _ = execute_orchestration(no_ext_res, dry_run=True, volume_probe=_StubReleaseProbe(tmp_path))


def test_extension_inherits_the_resumed_cooldown_curve() -> None:
    """The extension keeps the cooldown curve that the resumed checkpoint was trained with."""
    cd2_ext_base = replace(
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
        _ext_8k_spec(extension_resume="runs/step_160000.pt"),
        run_name="cd2_long",
        resume_training_config=cd2_ext_base.to_payload(),
        resume_step=cd2_ext_base.target_steps,
    )
    assert cd2_long.cooldown_curve == "one_minus_sqrt"


def test_reference_checkpoint_is_sent_only_to_sft_evals() -> None:
    """SFT evals on both panels require the reference report, and preference evals omit it."""
    parent_sha = "a" * 64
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

        for stage in ("pref", "rl"):
            ev = build_stage_worker_payload(
                "eval",
                ref_spec,
                parent_path="posttrain/candidate.pt",
                parent_sha256="a" * 64,
                baseline_path=str(ref_spec.parent_path),
                baseline_sha256=ref_spec.parent_sha256,
                attempt_dir=f"posttrain/eval_{stage}_{ev_panel}",
                eval_stage=stage,
                eval_panel_override=ev_panel,
            )
            assert ev["reference_checkpoint"] is None
            assert ev["reference_sha256"] is None
            assert ev["require_reference_report"] is False
            assert ev["sft_probe_sha256"] == ref_spec.sft_probe_sha256


def test_preference_only_release(tmp_path: Path) -> None:
    cfg = load_data_config(DEFAULT_DATA_CONFIG_PATH.with_name("data_pref.json"))
    probe = _StubReleaseProbe(tmp_path, pref_pairs=2048, pref_source_counts=TARGETED_SOURCE_COUNTS)
    inspection = probe.inspect_release("posttrain/data/pt_cd2_v4")
    assert inspection is not None
    full = inspection.manifest
    pairs = replace(full, buckets={}, domain_scored_tokens={}, unique_groups=0)
    assert validate_production_release(pairs, data_cfg=cfg) is None
    with pytest.raises(ValueError, match="Unexpected SFT"):
        _ = validate_production_release(full, data_cfg=cfg)
    with pytest.raises(ValueError, match="complete targeted"):
        _ = validate_production_release(replace(pairs, pref_source_counts={}), data_cfg=cfg)
    with pytest.raises(ValueError, match="occupied required SFT"):
        _ = validate_production_release(pairs, data_cfg=load_data_config(DEFAULT_DATA_CONFIG_PATH))


def test_preference_width_admission(tmp_path: Path) -> None:
    """A preference plan must match the published slot width and, when targeted, the source mixture."""
    for width in (0, -1, 4096):
        with pytest.raises(ValueError, match="pref_slot_positions"):
            _ = _spec(stage="pref", pref_slot_positions=width)

    def preview(plan: PostTrainSpec, *, source_counts: Mapping[str, int] | None = None) -> dict[str, object]:
        probe = _StubReleaseProbe(tmp_path, pref_pairs=2_048, pref_source_counts=source_counts)
        return execute_orchestration(plan, dry_run=True, volume_probe=probe)

    plan = _spec(stage="pref", pref_pairs=2_048)
    assert preview(plan)["admitted"] is True
    with pytest.raises(ValueError, match="pref_slot_positions=1024 != release width 2048"):
        _ = preview(replace(plan, pref_slot_positions=1_024))

    # The same number of pairs from other sources is not the targeted mixture.
    targeted = replace(plan, targeted_preferences=True)
    assert preview(targeted, source_counts=TARGETED_SOURCE_COUNTS)["admitted"] is True
    with pytest.raises(ValueError, match="targeted preference mixture"):
        _ = preview(targeted, source_counts={"local_verified_lines": 2_048})


def test_standalone_rl_uses_the_retained_sft_checkpoint_and_frozen_release(capsys: pytest.CaptureFixture[str]) -> None:
    pilot = load_cli_config(build_arg_parser().parse_args(["--stage", "rl_pilot"]))
    train = load_cli_config(build_arg_parser().parse_args(["--stage", "rl"]))
    assert pilot.run_name == train.run_name
    assert [j.kind for j in planned_jobs(pilot.spec)] == ["rl_pilot"]
    assert [j.kind for j in planned_jobs(train.spec)] == ["rl", "eval"]
    for cfg in (pilot, train):
        assert cfg.spec.gpu == "H100!"
        assert cfg.spec.build_id == "pt_cd2_v5_pref_v3"
        assert cfg.spec.parent_path == "posttrain/aro717_v5_c8_cd2_pt_v5_sft_19ecc924/sft/checkpoint_step_003970.pt"
        assert cfg.spec.parent_sha256 == "f448f9663460e32a5756f70f067a8416db96bdf771d8bd226d7210f1b4fe0643"
        assert cfg.spec.release_manifest_sha256 == "872a14b10be19fd2b1358cb68a8a992ffbc7162c61eedcacb0b2f9cd47c4304a"
    mp_mod.modal_main(stage="rl_pilot", dry_run=True)
    output = cast("dict[str, object]", json.loads(capsys.readouterr().out))
    assert output["plan_sha256"] == pilot.spec.canonical_sha256()
    assert output["admitted"] is True
    assert float(str(output["projected_total_usd"])) <= pilot.spec.budget_ceiling_usd
    assert pilot.spec.budget_ceiling_usd == pytest.approx(1.50)
    with pytest.raises(ValueError, match="release_manifest_sha256"):
        _ = replace(pilot.spec, release_manifest_sha256="bad")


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

    with pytest.raises(ValueError, match="does not match the pinned manifest"):
        _ = run(replace(plan, release_manifest_sha256="f" * 64))
    assert dispatched == []
    result = run(plan)
    assert result["final_parent"] == plan.parent_path
    assert load_ledger(ledger_path).phase_spent("rl") == pytest.approx(10.0)
    assert load_ledger(ledger_path).running_usd == 0
    with pytest.raises(ValueError, match="Budget admission failed: Phase 'rl'"):
        _ = run(replace(plan, phase_budgets=PhaseBudgets(rl=10.0)))
    with pytest.raises(ValueError, match="Budget admission failed: Cost admission rejected"):
        _ = run(replace(plan, budget_ceiling_usd=10.0))
    assert dispatched == ["rl_pilot"]
