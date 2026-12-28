"""Modal CLI for caching and running the offline public post-training benchmark suite.

Two strictly separated phases:
1. `--cache-only` (cheap CPU container, ~$0.002): mirrors all 4 pinned post-training benchmarks
   (`ifeval`, `gsm8k`, `openai_humaneval`, `mbpp`) into `aro-data:/eval_cache/posttrain_v1_<sha12>/`
   AND verifies/populates all 9 base public benchmarks in `aro-runs:/public_eval_cache/v3_<sha12>/`
   so NO GPU eval ever contacts Hugging Face!
2. GPU eval mode (`--checkpoint ... --run-id ...`): runs compiled batched FP32 greedy generation
   on 1xH100 reading strictly from verified offline caches + isolated `ModalSandboxBackend` for
   HumanEval & MBPP, saving `results/public_evals/<run_id>/posttrain_report.json`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import modal
import torch

from aro.data.benchmark_registry import (
    DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH,
    POSTTRAIN_BENCHMARK_SPECS_BY_TASK,
    POSTTRAIN_PUBLIC_TASKS,
    posttrain_benchmark_registry_sha256,
    validate_benchmark_rows,
    write_verified_posttrain_suite,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    sha256_file,
)
from aro.train import modal_train as mt
from aro.train.posttrain_public_eval import (
    PUBLIC_EVAL_SCORER_VERSION,
    evaluate_posttrain_public_suite,
    evaluate_public_release_gate,
    public_release_protocol,
)
from aro.train.posttrain_sandbox import ModalSandboxBackend, qualify_sandbox_backend
from aro.train.public_eval import (
    CACHE_DIR as BASE_PUBLIC_CACHE_DIR,
)
from aro.train.public_eval import (
    DEFAULT_TASKS as BASE_PUBLIC_TASKS,
)
from aro.train.public_eval import (
    DEFAULT_TOKENIZER_REL,
    RESULTS_DIR,
    _load_or_cache_task,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    encode_predictions_jsonl_gz,
    load_strict_fp32_master,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

type JsonObject = dict[str, object]

app = modal.App("aro-posttrain-public-eval")
_cpu_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install("datasets", "pyarrow", "numpy", "tokenizers>=0.23.3,<1.0", "torch==2.16.0")
    .env({"HF_HUB_DOWNLOAD_TIMEOUT": "120", "HF_HUB_ETAG_TIMEOUT": "60"})
    .add_local_python_source("aro")
)
_gpu_image = mt.build_modal_image()
_hf_secret = modal.Secret.from_name("huggingface-secret")
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=False, version=2)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=False, version=2)


def _fetch_posttrain_task_items(task: str) -> list[JsonObject]:  # pragma: no cover - live HF mirror
    spec = POSTTRAIN_BENCHMARK_SPECS_BY_TASK[task]
    datasets_mod = importlib.import_module("datasets")
    loader = cast("Callable[..., Sequence[dict[str, object]]]", datasets_mod.load_dataset)
    rows = (
        loader(spec.hf_repo, split=spec.hf_split, revision=spec.hf_revision)
        if spec.hf_config is None
        else loader(spec.hf_repo, spec.hf_config, split=spec.hf_split, revision=spec.hf_revision)
    )
    validate_benchmark_rows(spec, rows)
    if task == "ifeval":
        return [
            {
                "key": int(str(r["key"])),
                "prompt": str(r["prompt"]),
                "instruction_id_list": [str(x) for x in cast("Sequence[object]", r["instruction_id_list"])],
                "kwargs": [
                    {k: v for k, v in cast("dict[str, object]", kw).items() if v is not None}
                    for kw in cast("Sequence[object]", r["kwargs"])
                ],
            }
            for r in rows
        ]
    if task == "gsm8k":
        return [{"question": str(r["question"]), "answer": str(r["answer"])} for r in rows]
    if task == "openai_humaneval":
        return [
            {
                "task_id": str(r["task_id"]),
                "prompt": str(r["prompt"]),
                "canonical_solution": str(r["canonical_solution"]),
                "test": str(r["test"]),
                "entry_point": str(r["entry_point"]),
            }
            for r in rows
        ]
    if task == "mbpp":
        return [
            {
                "task_id": int(str(r["task_id"])),
                "text": str(r["text"]),
                "code": str(r["code"]),
                "test_list": [str(x) for x in cast("Sequence[object]", r["test_list"])],
                "test_setup_code": str(r["test_setup_code"]),
            }
            for r in rows
        ]
    raise ValueError(f"Unsupported post-training benchmark task: {task!r}")


@app.function(
    image=_cpu_image,
    cpu=2.0,
    memory=8192,
    timeout=1800,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    secrets=[_hf_secret],
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol,
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def cache_all_eval_suites_remote(
    *,
    force: bool = False,
) -> JsonObject:  # pragma: no cover - Modal CPU cache builder
    """Cache all 4 post-training suites on `aro-data` and verify/cache all 9 base suites on `aro-runs`."""
    _data_vol.reload()
    _runs_vol.reload()
    t0 = time.monotonic()

    pt_cache_dir = Path(mt.REMOTE_DATA_MOUNT) / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH
    pt_summary: dict[str, JsonObject] = {}
    for task in POSTTRAIN_PUBLIC_TASKS:
        target = pt_cache_dir / f"{task}.json"
        if target.is_file() and not force:
            raw = cast("JsonObject", json.loads(target.read_text(encoding="utf-8")))
            pt_summary[task] = {
                "reused": True,
                "count": raw.get("count"),
                "sha256": raw.get("sha256"),
            }
            print(f"[eval_cache] reuse {task} ({raw.get('count')} items)", flush=True)  # noqa: T201
            continue
        t_t = time.monotonic()
        items = _fetch_posttrain_task_items(task)
        _, sha = write_verified_posttrain_suite(pt_cache_dir, task, items)
        pt_summary[task] = {
            "reused": False,
            "count": len(items),
            "sha256": sha,
            "elapsed_s": round(time.monotonic() - t_t, 2),
        }
        print(f"[eval_cache] cached {task}: {len(items)} items sha={sha[:12]}", flush=True)  # noqa: T201
    _data_vol.commit()

    base_tasks = (*BASE_PUBLIC_TASKS, "boolq")
    base_summary: dict[str, JsonObject] = {}
    for b_task in base_tasks:
        items, sha = _load_or_cache_task(b_task, BASE_PUBLIC_CACHE_DIR)
        base_summary[b_task] = {"count": len(items), "sha256": sha}
        print(f"[eval_cache] verified base {b_task}: {len(items)} items sha={sha[:12]}", flush=True)  # noqa: T201
    _runs_vol.commit()

    return {
        "ok": True,
        "posttrain_registry_sha256": posttrain_benchmark_registry_sha256(),
        "posttrain_cache_dir": str(pt_cache_dir),
        "base_cache_dir": str(BASE_PUBLIC_CACHE_DIR),
        "posttrain_suites": pt_summary,
        "base_suites": base_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


@app.function(
    image=_gpu_image,
    gpu=mt.DEFAULT_MODAL_GPU,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    single_use_containers=True,
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol.with_mount_options(read_only=True),
    },
)
def run_posttrain_public_eval_remote(request: JsonObject) -> JsonObject:  # noqa: PLR0914  # pragma: no cover - live GPU eval
    """Run offline-cached post-training benchmarks (IFEval/GSM8K/HumanEval/MBPP) on 1xH100 (zero HF access)."""
    t0 = time.monotonic()
    _data_vol.reload()
    _runs_vol.reload()
    dev = torch.device("cuda")

    checkpoint_rel = str(request["checkpoint"])
    tokenizer_rel = str(request["tokenizer"])
    model, model_meta = load_strict_fp32_master(
        Path(mt.REMOTE_RUNS_MOUNT) / checkpoint_rel,
        str(request.get("checkpoint_sha256", "")),
        dev,
    )
    model.cfg = replace(model.cfg, readout_gap_version=2)
    tok_path = Path(mt.REMOTE_DATA_MOUNT) / tokenizer_rel
    tok = load_verified_tokenizer(tok_path)
    tok_sha = sha256_file(tok_path)
    ckpt_tok_sha = str(model_meta.get("checkpoint_tokenizer_sha256") or "")
    if ckpt_tok_sha and ckpt_tok_sha != tok_sha:
        raise ValueError(f"Tokenizer SHA mismatch: ckpt={ckpt_tok_sha[:12]} vs file={tok_sha[:12]}")

    tasks = [str(t) for t in cast("Sequence[object]", request["tasks"])]
    needs_sandbox = any(t in {"openai_humaneval", "mbpp"} for t in tasks)
    sandbox: ModalSandboxBackend | None = None
    if needs_sandbox:
        sandbox = ModalSandboxBackend()
        qualify_sandbox_backend(sandbox)

    cache_dir = Path(mt.REMOTE_DATA_MOUNT) / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH
    with torch.autocast("cuda", enabled=False):
        results, task_shas, preds = evaluate_posttrain_public_suite(
            model,
            tok,
            cache_dir=cache_dir,
            tasks=tasks,
            sandbox_backend=sandbox,
            max_examples=int(str(request.get("max_examples", 0))),
            max_new_tokens=int(str(request.get("max_new_tokens", 512))),
            batch_size=int(str(request.get("batch_size", 32))),
            use_compile=True,
            save_predictions=bool(request.get("save_predictions", True)),
            repeat_code=True,
            progress_fn=lambda msg: print(msg, flush=True),  # noqa: T201
        )

    elapsed_s = round(time.monotonic() - t0, 2)
    report: JsonObject = {
        "ok": True,
        "scorer_version": PUBLIC_EVAL_SCORER_VERSION,
        "run_id": str(request["run_id"]),
        "device": torch.cuda.get_device_name(dev),
        "checkpoint": checkpoint_rel,
        "model": model_meta,
        "tokenizer": tokenizer_rel,
        "tokenizer_sha256": tok_sha,
        "posttrain_registry_sha256": posttrain_benchmark_registry_sha256(),
        "cache_dir": str(cache_dir),
        "task_shas": task_shas,
        "protocol": public_release_protocol(),
        "sandbox_qualified": sandbox is not None,
        "batch_size": int(str(request.get("batch_size", 32))),
        "max_examples": int(str(request.get("max_examples", 0))),
        "max_new_tokens": int(str(request.get("max_new_tokens", 512))),
        "results": results,
        "elapsed_s": elapsed_s,
    }
    if preds is not None:
        archive = encode_predictions_jsonl_gz(preds)
        report["predictions_sha256"] = hashlib.sha256(archive).hexdigest()
        report["predictions_jsonl_gz"] = archive
    return report


DEFAULT_POSTTRAIN_TASKS_CSV = ",".join(POSTTRAIN_PUBLIC_TASKS)


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917  # pragma: no cover - Modal CLI entrypoint
    checkpoint: str = "",
    checkpoint_sha256: str = "",
    baseline_report: str = "",
    baseline_sha256: str = "",
    run_id: str = "posttrain-public-eval",
    tokenizer: str = DEFAULT_TOKENIZER_REL,
    tasks: str = DEFAULT_POSTTRAIN_TASKS_CSV,
    max_examples: int = 0,
    max_new_tokens: int = 512,
    batch_size: int = 32,
    cache_only: bool = False,  # noqa: FBT001, FBT002
    force_cache: bool = False,  # noqa: FBT001, FBT002
    save_predictions: bool = True,  # noqa: FBT001, FBT002
) -> None:
    """Cache all eval suites on Modal (`--cache-only`) or run offline GPU post-training benchmarks."""
    if cache_only:
        res = cache_all_eval_suites_remote.remote(force=force_cache)
        print(json.dumps(res, indent=2, sort_keys=True))  # noqa: T201
        return
    if not checkpoint:
        raise ValueError("--checkpoint is required unless --cache-only is set")
    if bool(baseline_report) != bool(baseline_sha256):
        raise ValueError("Specify both --baseline-report and --baseline-sha256 for a release comparison")
    baseline = None
    if baseline_report:
        path = Path(baseline_report)
        baseline = cast("JsonObject", json.loads(path.read_bytes()))
        if sha256_file(path.with_name("predictions.jsonl.gz")) != baseline.get("predictions_sha256"):
            raise ValueError("Baseline prediction archive digest mismatch")
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    if not task_list or set(task_list) - set(POSTTRAIN_PUBLIC_TASKS) or len(task_list) != len(set(task_list)):
        raise ValueError("Invalid or repeated public evaluation task")
    out_dir = RESULTS_DIR / run_id
    if (out_dir / "posttrain_report.json").exists() or (out_dir / "predictions.jsonl.gz").exists():
        raise FileExistsError("Use a new public evaluation run ID to preserve earlier evidence")
    req: JsonObject = {
        "checkpoint": checkpoint,
        "checkpoint_sha256": checkpoint_sha256,
        "run_id": run_id,
        "tokenizer": tokenizer,
        "tasks": task_list,
        "max_examples": max_examples,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "save_predictions": save_predictions,
    }
    report = run_posttrain_public_eval_remote.remote(req)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_gz = report.pop("predictions_jsonl_gz", None)
    if isinstance(preds_gz, bytes):
        pred_path = out_dir / "predictions.jsonl.gz"
        _ = pred_path.write_bytes(preds_gz)
        if sha256_file(pred_path) != report.get("predictions_sha256"):
            raise ValueError("Candidate prediction archive digest mismatch")
    elif save_predictions or "predictions_sha256" in report:
        raise ValueError("Missing prediction archive")
    report["release_gate"] = evaluate_public_release_gate(
        report,
        expected_checkpoint_sha256=checkpoint_sha256,
        baseline_report=baseline,
        expected_baseline_sha256=baseline_sha256,
    )
    _ = atomic_write_json(out_dir / "posttrain_report.json", report)
    if isinstance(report.get("release_gate"), dict):
        _ = atomic_write_json(out_dir / "release_gate.json", report["release_gate"])
    print(json.dumps(report, indent=2, sort_keys=True))  # noqa: T201
