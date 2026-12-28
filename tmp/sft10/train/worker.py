"""Hopper four-H100 worker for the frozen CD2 V10 full-epoch schedule."""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.posttrain_data import load_bucket_metas, read_batch
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.kernels import (
    fast_hopper_enabled,
    get_flash_alg_attn,
    get_geom_block_fusion,
    hopper_fp8_safe_enabled,
)
from aro.nn_utils import seed_all
from aro.train import posttrain_probes, train_lm
from aro.train.distributed import barrier, broadcast_module_params
from aro.train.distributed_worker import torchrun_process_group
from aro.train.posttrain_calibration import SftCalibration, trial_summary
from aro.train.posttrain_config import MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR
from aro.train.posttrain_observability import action_domains
from aro.train.posttrain_runner import (
    SftContinuation,
    StageRunConfig,
    all_gather_objects,
    run_stage,
)
from aro.train.posttrain_worker import (
    _posttrain_compile_scope,
    _validate_checkpoint_lineage,
    _verified_probe_panel,
)
from aro.train.public_eval import load_strict_fp32_master
from tmp.sft10.train.contract import (
    BASE_PATH,
    BASE_SHA,
    BUCKET,
    BUILD,
    CORPUS_SHA,
    EXECUTION,
    LOCAL_ROWS,
    PEAK_LR,
    PROBE_SHA,
    ROOT,
    SAVE_SECONDS,
    SAVE_STEPS,
    SCHEMA,
    SEED,
    SOURCE,
    SOURCE_ROOT,
    TOK_SHA,
    WORLD_SIZE,
    Record,
    attempt_relpath,
    checked_plan,
    fail,
    hash_bytes,
    read_json,
    validate_build,
    write_once,
)
from tmp.sft10.train.receipts import (
    CHECKPOINT_HEADROOM,
    HOPPER_NUMERICS,
    assert_replay,
    completion,
    replay_reference,
    step_rows,
    throughput_record,
    validate_boundary,
    verified_pilot,
    verify_request,
)


@contextmanager
def reported_probe_transforms():
    """Capture the exact transform operands consumed by the existing diagnostic."""
    original_probe = posttrain_probes.measure_probe
    original_transforms = train_lm.sim_invariance_transforms

    def measure(model, panel, initial, previous):
        actual = []

        def capture(embedding, *, seed):
            matrices = original_transforms(embedding, seed=seed)
            actual.append(
                {
                    name: hash_bytes(
                        tensor.detach()
                        .cpu()
                        .contiguous()
                        .numpy()
                        .astype("<f4", copy=False)
                        .tobytes()
                    )
                    for name, tensor in zip(
                        ("rotation", "reflection", "translation"), matrices, strict=True
                    )
                }
            )
            return matrices

        with (
            patch.object(train_lm, "sim_invariance_transforms", capture),
            patch.object(posttrain_probes, "sim_invariance_transforms", capture),
        ):
            report = original_probe(model, panel, initial, previous)
        if len(actual) != 2 or actual[0] != actual[1]:
            fail(
                "Sim(N) check and its matched diagnostic used different transform operands"
            )
        report["sim"].update(
            {
                "transform_sha256": actual[0],
                "transform_dtype": "float32 little-endian, contiguous",
                "scale_multiplier": 50.0,
            }
        )
        return report

    with patch.object(posttrain_probes, "measure_probe", measure):
        yield


def _numerical_environment(model, dev: torch.device) -> Record:
    evidence = {
        "master_dtype": str(model.token_emb.dtype),
        "fast_hopper": fast_hopper_enabled(),
        "fp8": hopper_fp8_safe_enabled(),
        "flash_alg_attn": get_flash_alg_attn(),
        "geom_block_fusion": get_geom_block_fusion(),
        "compiled_backbone": model.compiled_backbone_active,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "autocast_cuda": torch.is_autocast_enabled("cuda"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torchinductor_numerics": os.environ.get("TORCHINDUCTOR_NUMERICS"),
        "triton_default_fp_fusion": os.environ.get("TRITON_DEFAULT_FP_FUSION"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "readout_gap_version": model.cfg.readout_gap_version,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(dev),
        "device_capability": list(torch.cuda.get_device_capability(dev)),
    }
    if any(evidence[key] != value for key, value in HOPPER_NUMERICS.items()):
        fail("The actual compiled runtime differs from the compiled Hopper SFT recipe")
    return evidence


@contextmanager
def recovery(root: Path, plan: Record, request: Record, *, primary: bool):
    """Give the qualified optimizer reader a private, content-bound recovery pointer."""
    ref = request["resume"]
    if ref is None:
        yield None, None, []
        return
    if ref == SOURCE:
        old = root / SOURCE_ROOT / "attempts" / ref["attempt"]
        receipt = read_json(old / "recovery.json", expected_sha256=ref["sha256"])
        pointer = read_json(
            old / "latest_boundary.json", expected_sha256=ref["pointer_sha256"]
        )
        if (
            pointer != receipt["pointer"]
            or receipt["lineage_sha256"] != ref["lineage_sha256"]
            or request["start_step"] != receipt["step"]
            or receipt["step"] != ref["step"]
            or pointer["resume_sha256"] != ref["resume_sha256"]
            or pointer["snapshot"]["input_sha256"]
            != plan["exposure"]["manifest_sha256"]
            or pointer["snapshot"]["scored_tokens"] != ref["scored_tokens"]
        ):
            fail("Continuation differs from the settled V10 source")
        # run_stage authenticates the actual bytes and checks optimizer and schedule.
        # The unsaved FP32 tail supplies no state for this new arithmetic trajectory.
        yield old / f"resume_step_{ref['step']:06d}.pt", ref["pointer_sha256"], []
        return
    old = root / attempt_relpath(ref["attempt"])
    receipt = read_json(old / "recovery.json", expected_sha256=ref["sha256"])
    pointer = receipt["pointer"]
    step = request["start_step"]
    name = f"resume_step_{step:06d}.pt"
    infer = f"checkpoint_step_{step:06d}.pt"
    if (
        receipt["step"] != step
        or receipt["attempt"] != ref["attempt"]
        or receipt["lineage_sha256"] != plan["lineage_sha256"]
        or pointer["resume_sha256"] != ref["resume_sha256"]
        or pointer["snapshot"]["step"] != step
        or pointer["resume_path"] != f"{attempt_relpath(ref['attempt'])}/{name}"
        or pointer["infer_path"] != f"{attempt_relpath(ref['attempt'])}/{infer}"
    ):
        fail("Recovery pointer is disconnected from the authorized cursor")
    if primary:
        old_request = read_json(old / "request.json")
        result = validate_boundary(
            old,
            plan,
            old_request,
            step,
            resume_sha256=sha256_file(old / name),
            infer_sha256=sha256_file(old / infer),
            final=False,
        )
        if (
            result.pointer != pointer
            or result.milestone_sha256 != receipt["milestone_sha256"]
            or result.meta_sha256 != receipt["meta_sha256"]
            or result.audit_sha256 != receipt["audit_sha256"]
        ):
            fail("Recovery checkpoint files changed after settlement")
    # V9 performs a digest check and torch.load on the same opened file descriptor.
    # The local aliases let it validate an older durable pair if a later volume write
    # left a pointer without its matching milestone. The predecessor files stay immutable.
    with tempfile.TemporaryDirectory(prefix="aro-v10-recovery-") as scratch:
        alias = Path(scratch) / old.name
        alias.mkdir()
        for item in (
            name,
            infer,
            f"resume_step_{step:06d}.meta.json",
            "milestones",
            "probes",
        ):
            (alias / item).symlink_to(old / item)
        pointer_sha = atomic_write_json(alias / "latest_boundary.json", pointer)
        yield alias / name, pointer_sha, receipt["discarded_updates"]


def _qualification(root: Path, plan: Record, request: Record) -> Record | None:
    ref = request["qualification"]
    if ref is None:
        return None
    if "pilot" in plan:
        return verified_pilot(plan)
    path = root / attempt_relpath(ref["attempt"]) / "qualification.json"
    evidence = read_json(path, expected_sha256=ref["sha256"])
    if (
        evidence["attempt"] != ref["attempt"]
        or evidence["lineage_sha256"] != plan["lineage_sha256"]
        or evidence["plan_file_sha256"] != request["plan_file_sha256"]
        or evidence["qualified"] is not True
    ):
        fail("Mounted numerical qualification does not match the run")
    return evidence


def train(request: Record, *, data_root: Path, runs_root: Path) -> Record | None:
    began = time.perf_counter()
    attempt = runs_root / attempt_relpath(request["attempt"])
    plan = checked_plan(runs_root, request["plan_file_sha256"])
    verify_request(request, plan, request["plan_file_sha256"], current_time=time.time())
    publication = read_json(
        runs_root / ROOT / "publication.json",
        expected_sha256=request["publication_sha256"],
    )
    if (
        publication["lineage_sha256"] != plan["lineage_sha256"]
        or publication["plan_file_sha256"] != request["plan_file_sha256"]
        or publication["verified"] is not True
    ):
        fail("Cannot optimize against a release without a matching publication")
    qualification = _qualification(runs_root, plan, request)
    build = runs_root / BUILD
    tok_path = data_root / Path(plan["tokenizer_path"]).relative_to("/data")

    with torchrun_process_group("cuda") as (ctx, device):
        dev = torch.device(device)
        if ctx.world_size != WORLD_SIZE or "H100" not in torch.cuda.get_device_name(
            dev
        ):
            fail("V10 Hopper qualification requires the matched four H100 ranks")
        if ctx.is_primary:
            validate_build(build, plan, full=False)
            if sha256_file(tok_path) != TOK_SHA:
                fail("V10 tokenizer differs from the frozen B01 assets")
        panel = _verified_probe_panel(tok_path, TOK_SHA, PROBE_SHA)
        model, meta = load_strict_fp32_master(runs_root / BASE_PATH, BASE_SHA, dev)
        _validate_checkpoint_lineage(
            model,
            meta,
            enforce_c8=True,
            expected_max_seq_len=BUCKET,
            expected_tok_sha=TOK_SHA,
            expected_corpus_sha=CORPUS_SHA,
            required_milestone="21b",
        )
        broadcast_module_params(model, ctx)
        random.seed(SEED)
        seed_all(SEED)
        # Use deterministic indexed gradient reductions for exact control replay.
        torch.use_deterministic_algorithms(mode=True)
        metadata = load_bucket_metas(build, [BUCKET])[BUCKET]
        total_steps = plan["exposure"]["total_steps"]
        trial = (
            SftCalibration(began, start_step=request["start_step"])
            if request["mode"] == "calibrate"
            else None
        )
        if trial is None and qualification is None:
            fail("Production requires a disposable numerical qualification")
        training_log = attempt / "telemetry.jsonl"
        torch.cuda.reset_peak_memory_stats(dev)

        with recovery(runs_root, plan, request, primary=ctx.is_primary) as (
            resume,
            pointer_sha,
            discarded,
        ):
            reference = (
                []
                if trial is not None
                else replay_reference(
                    qualification["first_four_updates"],
                    discarded,
                    request["start_step"],
                )
            )

            def check_replay(last: int) -> None:
                expected = [r for r in reference if r["step"] <= last]
                if expected and ctx.is_primary:
                    assert_replay(
                        step_rows(training_log, tolerate_torn_tail=False), expected
                    )

            # Include real data loading, gradient reduction, optimizer and logging.
            # Exclude only first-call compilation. Do not train past the fourth
            # update unless all ranks sustain the agreed warm throughput.
            warm_start = 0.0
            check_transition = "pilot" in plan and request["resume"] == SOURCE

            def batch(step: int, rank: int) -> list[object]:
                nonlocal warm_start
                if check_transition and step == SOURCE["step"] + 1:
                    torch.cuda.synchronize(dev)
                    warm_start = time.perf_counter()
                if check_transition and step == SOURCE["step"] + 4:
                    torch.cuda.synchronize(dev)
                    times = all_gather_objects(time.perf_counter() - warm_start, ctx)
                    if ctx.is_primary:
                        record = throughput_record(
                            qualification, step_rows(training_log), times
                        )
                        write_once(attempt / "throughput.json", record)
                        print(
                            "V10 distributed throughput", json.dumps(record), flush=True
                        )
                    barrier(ctx)
                # Gate subsequent recoveries on exact same-runtime replay.
                if reference and step == reference[-1]["step"]:
                    check_replay(step)
                    barrier(ctx)
                data = read_batch(
                    build,
                    step,
                    rank,
                    world_size=WORLD_SIZE,
                    bucket_len=BUCKET,
                    local_batch=LOCAL_ROWS,
                    allow_wrap=False,
                )
                base = LOCAL_ROWS * (WORLD_SIZE * step + rank)
                labels = action_domains(
                    data.y, data.mask, metadata[base : base + LOCAL_ROWS]
                )
                return [(data.x, data.y, data.mask, labels)]

            change = None
            if request["resume"] == SOURCE:
                change = SftContinuation(
                    lineage_sha256=SOURCE["lineage_sha256"],
                    pointer_sha256=SOURCE["pointer_sha256"],
                    step=SOURCE["step"],
                    scored_tokens=SOURCE["scored_tokens"],
                )
            cfg = StageRunConfig(
                stage="sft",
                total_steps=total_steps,
                segment_end_step=request["end_step"],
                peak_lr=PEAK_LR,
                grad_clip=plan["grad_clip"],
                weight_decay=plan["weight_decay"],
                save_every=0 if trial is not None else SAVE_STEPS,
                chunk_size=BUCKET,
                parent_sha256=BASE_SHA,
                input_sha256=plan["exposure"]["manifest_sha256"],
                lineage_sha256=plan["lineage_sha256"],
                tokenizer_sha256=TOK_SHA,
                corpus_sha256=CORPUS_SHA,
                stop_deadline_unix=min(
                    float(os.environ["ARO_V10_STOP_UNIX"]),
                    request["hard_stop_unix"] - CHECKPOINT_HEADROOM,
                ),
                checkpoint_interval_s=0 if trial is not None else SAVE_SECONDS,
                hourly_usd_rate=MODAL_H100_WITH_CPU_MEM_USD_PER_HOUR * WORLD_SIZE,
                track_sft=True,
                continuation=change,
                execution_policy=EXECUTION,
                resume_pointer_sha256=pointer_sha,
            )
            with (
                _posttrain_compile_scope(
                    model,
                    stage="sft",
                    bucket_lens=[BUCKET],
                    dev=dev,
                    payload={
                        "sft_fp8": "off",
                        "sft_execution": EXECUTION,
                        "campaign_attempt": request["attempt"],
                        "approval_sha256": plan["lineage_sha256"],
                    },
                    output_root=runs_root / ROOT,
                    is_primary=ctx.is_primary,
                ),
                reported_probe_transforms(),
            ):
                rank_numerics = all_gather_objects(
                    _numerical_environment(model, dev), ctx
                )
                if (
                    qualification is not None
                    and "numerics_by_rank" in qualification
                    and rank_numerics != qualification["numerics_by_rank"]
                ):
                    fail(
                        "Production numerical runtime differs from the V10 qualification"
                    )
                result = run_stage(
                    model,
                    cfg,
                    ctx,
                    batch,
                    attempt_dir=attempt,
                    resume_from=resume,
                    runs_root=runs_root,
                    probe_panel=panel,
                    trial=trial,
                )
            check_replay(result.steps_completed)

        if result.skipped_steps or result.stopped_early_reason not in {
            None,
            "wall_clock_deadline_reached",
        }:
            fail(
                f"Invalid optimizer trajectory at {result.steps_completed}: {result.stopped_early_reason}"
            )
        if trial is not None:
            if (
                result.stopped_early_reason
                or result.steps_completed != request["end_step"]
            ):
                fail("Disposable qualification did not finish its four updates")
            evidence = trial.evidence()
            evidence.update(
                {
                    "rank": ctx.rank,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(dev),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(dev),
                    "device_bytes": torch.cuda.mem_get_info(dev)[1],
                }
            )
            ranks = all_gather_objects(evidence, ctx)
        if not ctx.is_primary:
            return None

        worker_result = {
            **asdict(result),
            "schema": SCHEMA,
            "mode": request["mode"],
            "attempt": request["attempt"],
            "start_step": request["start_step"],
            "request_sha256": stable_json_sha256(request),
            "lineage_sha256": plan["lineage_sha256"],
            "manifest_sha256": plan["exposure"]["manifest_sha256"],
            "parent_sha256": BASE_SHA,
            "tokenizer_sha256": TOK_SHA,
            "corpus_sha256": CORPUS_SHA,
            "sft_probe_sha256": PROBE_SHA,
            "sft_execution": EXECUTION,
            "world_size": WORLD_SIZE,
            "numerics_by_rank": rank_numerics,
            "elapsed_s": time.perf_counter() - began,
        }
        del worker_result["losses"]
        if result.steps_completed > request["start_step"]:
            terminal = trial is None and result.steps_completed == total_steps
            resume_name = f"resume_step_{result.steps_completed:06d}.pt"
            infer_name = f"checkpoint_step_{result.steps_completed:06d}.pt"
            readback_start = time.perf_counter()
            boundary = validate_boundary(
                attempt,
                plan,
                request,
                result.steps_completed,
                resume_sha256=sha256_file(attempt / resume_name),
                infer_sha256=sha256_file(attempt / infer_name),
                final=terminal,
                require_latest=True,
            )
            if result.final_infer_sha256 != boundary.pointer["infer_sha256"]:
                fail("Worker and saved inference checkpoint hashes disagree")
            worker_result["boundary"] = asdict(boundary)
            worker_result["checkpoint_sizes"] = {
                name: (attempt / name).stat().st_size
                for name in (resume_name, infer_name)
            }
            worker_result["readback_s"] = time.perf_counter() - readback_start
            if trial is not None:
                worker_result.update(
                    trial_summary(
                        attempt / resume_name, ranks, start_step=request["start_step"]
                    ),
                    qualified=True,
                )
            if terminal:
                write_once(
                    attempt / "completion.json", completion(plan, request, boundary)
                )
        write_once(attempt / "worker_result.json", worker_result)
        return worker_result


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description="Execute a frozen CD2 V10 GPU request under torchrun"
    )
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--result-out", required=True, type=Path)
    parser.add_argument("--runs-root", default=Path("/runs"), type=Path)
    parser.add_argument("--data-root", default=Path("/data"), type=Path)
    args = parser.parse_args()
    request = read_json(args.spec)
    try:
        result = train(request, data_root=args.data_root, runs_root=args.runs_root)
    except Exception as error:
        rank = int(os.environ["RANK"])
        failure = {
            "schema": SCHEMA,
            "attempt": request["attempt"],
            "rank": rank,
            "request_sha256": stable_json_sha256(request),
            "type": type(error).__name__,
            "errno": error.errno if isinstance(error, OSError) else None,
            "message": str(error),
        }
        write_once(
            args.runs_root
            / attempt_relpath(request["attempt"])
            / f"failure_rank_{rank}.json",
            failure,
        )
        raise
    if result is not None:
        atomic_write_json(args.result_out, result)


if __name__ == "__main__":
    main()
