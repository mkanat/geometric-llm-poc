"""Identity and data contract for the CD2 V10 one-pass SFT run."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, NoReturn

import numpy as np

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.chat_format import EOD_ID, PAD_ID
from aro.data.posttrain_data import verify_build_with_sha, verify_exclusion_payload
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train import modal_train
from aro.train.posttrain_admission import (
    BASE_PATH,
    BASE_SHA,
    CORPUS_SHA,
    TOK_SHA,
    TOKENIZER,
    runtime_identity,
)
from aro.train.posttrain_calibration import TRIAL_STEPS
from aro.train.posttrain_config import B01_SFT_PROBE_SHA256, sft_execution_policy
from aro.train.posttrain_observability import SFT_DOMAINS

SOURCE_ROOT = "posttrain/aro717-cd2-v10"
SOURCE_MANIFEST = "459dd8b645ecaca7d5e8b0b3a2221c305f237021c3bcdf38d0431997407ad048"
SOURCE = {
    "attempt": "v10-train11",
    "step": 3120,
    "scored_tokens": 80_384_029,
    "sha256": "6089d85229ae1177d40949d8670a67a9b52842ebdff8f55b6fad9dea43552585",
    "resume_sha256": "cee2efde1c750584ef4adcd8b618ee256b8229cf216e0c6df20c3707b38d8863",
    "pointer_sha256": "820e96c564e0b992e3b9bded7e238f51e26fb2a6d0bf528681be41ab00ad0076",
    "lineage_sha256": "6c8177150648423ca88291c702c5a0fa5193354a83f7c71c9bfe1dfe8f0b0631",
}
PILOT_SHA = "03de04db4375ec6c6a258d34e39d20a07440af35310fb50dc95b85586542dc47"
PILOT_REF = {"attempt": "v10-replay04", "sha256": PILOT_SHA}
CAMPAIGN = "aro717-cd2-v10-hopper2"
ROOT = f"posttrain/{CAMPAIGN}"
BUILD_ID = "pt_cd2_v10"
BUILD = f"posttrain/data/{BUILD_ID}"
GPU = "H100!:4"
WORLD_SIZE = 4
BUCKET = 2048
ROWS_PER_BATCH = 32
LOCAL_ROWS = ROWS_PER_BATCH // WORLD_SIZE
BATCH_POSITIONS = BUCKET * ROWS_PER_BATCH
SAVE_STEPS = 600
SAVE_SECONDS = 540
SEED = 42
PEAK_LR = 3.0e-5
PROBE_SHA = B01_SFT_PROBE_SHA256
EXECUTION = sft_execution_policy("off")
DEADLINE = datetime(2026, 12, 29, 17, 28, tzinfo=UTC).timestamp()
SCHEMA = "aro-cd2-v10-sft-1"
COMPLETION_SCHEMA = "aro-cd2-v10-sft-completion-1"
RUN_FILES = (
    "__init__.py",
    "contract.py",
    "receipts.py",
    "worker.py",
    "modal_v10.py",
    "control.py",
)
_ATTEMPT_PATTERN = re.compile(r"v10-[a-z0-9][a-z0-9-]{0,47}")
_SHA_PATTERN = re.compile(r"[a-f0-9]{64}")
_SHARD = f"sft_L{BUCKET}"
_REQUIRED_FILES = {
    "COMPLETE.json",
    "manifest.json",
    "build_receipt.json",
    "eval_exclusions.json",
    f"{_SHARD}/ids.bin",
    f"{_SHARD}/mask.bin",
    f"{_SHARD}/meta.jsonl",
}

# Fields of decoded JSON records get checked against their own receipt contract.
type Record = dict[str, Any]


def fail(message: str) -> NoReturn:
    raise ValueError(message)


def read_json(path: Path, *, expected_sha256: object = None) -> Record:
    raw = path.read_bytes()
    if expected_sha256 is not None and hash_bytes(raw) != digest(expected_sha256):
        fail(f"Evidence bytes differ for {path.name}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        fail(f"Expected a JSON object at {path}")
    return value


def write_once(path: Path, data: Record) -> None:
    """Allow the same immutable publication to be recovered after a local interruption."""
    if path.exists():
        if read_json(path) != data:
            fail(f"Conflicting existing record at {path}")
        return
    atomic_write_json(path, data)


def digest(value: object) -> str:
    if not isinstance(value, str) or _SHA_PATTERN.fullmatch(value) is None:
        fail("Expected a lowercase SHA-256 digest")
    return value


def attempt_id(value: object) -> str:
    if not isinstance(value, str) or _ATTEMPT_PATTERN.fullmatch(value) is None:
        fail(
            "Attempt ID must start with v10- and contain lowercase letters, digits or dashes"
        )
    return value


def attempt_relpath(value: object) -> str:
    return f"{ROOT}/attempts/{attempt_id(value)}"


def app_name(value: object) -> str:
    """Name the ephemeral app even if it exits before its local entry point starts."""
    return f"aro-{attempt_id(value)}"


def integer(value: object, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        fail(f"Invalid integer for {name}")
    return value


def number(value: object, name: str, *, minimum: float = 0.0) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        fail(f"Invalid number for {name}")
    return float(value)


def count(value: object, name: str) -> int:
    """V9 telemetry serializes integer counts as exact floating-point values."""
    parsed = number(value, name)
    if int(parsed) != parsed:
        fail(f"Fractional count for {name}")
    return int(parsed)


def relative_file(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        fail("Expected a relative file path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
        or value == "."
    ):
        fail(f"Invalid relative file path {value!r}")
    return value


def runtime_sha256() -> str:
    folder = Path(__file__).resolve().parent
    aro_root = Path(modal_train.__file__).resolve().parents[1]
    return stable_json_sha256(
        {
            "v9_runtime": runtime_identity(),
            "compiled_sources": {
                name: sha256_file(aro_root / name)
                for name in modal_train._COMPILED_SOURCE_RELPATHS
            },
            "v10": {name: sha256_file(folder / name) for name in RUN_FILES},
        }
    )


def pack_files(build: Path) -> dict[str, str]:
    if not build.is_dir() or build.is_symlink():
        fail(f"Invalid release directory {build}")
    paths = sorted(build.rglob("*"))
    if any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in paths):
        fail("Expected an ordinary release directory without links or special files")
    found = {
        p.relative_to(build).as_posix(): sha256_file(p) for p in paths if p.is_file()
    }
    if not found.keys() >= _REQUIRED_FILES:
        fail(
            f"Missing required V10 release files {sorted(_REQUIRED_FILES - found.keys())}"
        )
    return found


def _window(record: Record, seen: set[str]) -> tuple[int, Counter[str], Counter[str]]:
    rows = record["record_ids"]
    if not isinstance(rows, list) or not rows:
        fail("Missing record IDs in a packed window")
    used = integer(record["used_positions"], "used positions", minimum=1)
    scored = integer(record["scored_tokens"], "scored tokens", minimum=1)
    if not scored <= used <= BUCKET + 1:
        fail("Impossible scored/used position count")
    domains: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    for row, domain, source, size in zip(
        rows,
        record["domains"],
        record["sources"],
        record["record_scored_tokens"],
        strict=True,
    ):
        if not isinstance(row, str) or not row or row in seen:
            fail("A release record ID is missing or occurs more than once")
        if domain not in SFT_DOMAINS or not isinstance(source, str) or not source:
            fail("Missing or unknown source/domain in packed metadata")
        seen.add(row)
        targets = integer(size, "record targets", minimum=1)
        domains[domain] += targets
        sources[source] += targets
    if domains.total() != scored or sources.total() != scored:
        fail("Per-record targets do not add up to their packed window")
    return used, domains, sources


def _wire_record_counts(shard: Path, windows: int) -> Iterator[list[int]]:
    """Count true bits between the actual EOD tokens in each shifted uint16 row."""
    width = BUCKET + 1
    ids = np.memmap(shard / "ids.bin", dtype="<u2", mode="r", shape=(windows, width))
    bits = np.memmap(shard / "mask.bin", dtype=np.uint8, mode="r")
    # Chunk offsets are byte-aligned because 256 is a multiple of eight.
    chunk_size = 256
    for start in range(0, windows, chunk_size):
        stop = min(start + chunk_size, windows)
        encoded = bits[start * width // 8 : (stop * width + 7) // 8]
        masks = np.unpackbits(
            encoded, count=(stop - start) * width, bitorder="little"
        ).reshape(-1, width)
        targets = ids[start:stop, 1:]
        masks = masks[:, 1:]
        if np.any(masks & ((targets == EOD_ID) | (targets == PAD_ID))):
            fail("Packed release scores a delimiter or padding")
        cumulative = masks.cumsum(axis=1, dtype=np.int32)
        for row, prefix in zip(targets, cumulative, strict=True):
            ends = prefix[row == EOD_ID]
            if not len(ends) or ends[-1] != prefix[-1]:
                fail("Packed targets are not enclosed by document boundaries")
            yield np.diff(ends, prepend=0).tolist()


def exposure(build: Path, *, full: bool) -> Record:
    """Verify the V5 files and derive exact per-update counts for every window once."""
    if build.name != BUILD_ID:
        fail(f"Expected build directory named {BUILD_ID}")
    manifest, manifest_sha = verify_build_with_sha(
        build, require_complete=True, verify_masks=full
    )
    if (
        manifest.build_id != BUILD_ID
        or manifest.tokenizer_sha256 != TOK_SHA
        or manifest.seed != SEED
        or manifest.is_fixture
        or manifest.pref_pairs
        or set(manifest.buckets) != {BUCKET}
    ):
        fail("V10 requires one non-fixture B01 L2048 release without preference rows")
    verify_exclusion_payload(
        read_json(build / "eval_exclusions.json"), manifest, expected_seed=SEED
    )
    bucket = manifest.buckets[BUCKET]
    if bucket.bucket_len != BUCKET or bucket.num_windows % ROWS_PER_BATCH:
        fail("Every packed window must fit the single pass of 32-window batches")
    if bucket.num_windows <= TRIAL_STEPS * ROWS_PER_BATCH:
        fail("The release cannot be exhausted by disposable qualification")
    shard = build / _SHARD
    elements = bucket.num_windows * (BUCKET + 1)
    if (shard / "ids.bin").stat().st_size != elements * 2 or (
        shard / "mask.bin"
    ).stat().st_size != (elements + 7) // 8:
        fail("Packed shard sizes disagree with the manifest")
    seen: set[str] = set()
    updates: list[list[int]] = []
    domain_totals: Counter[str] = Counter()
    source_totals: Counter[str] = Counter()
    group: Counter[str] = Counter()
    used = 0
    windows = 0
    wire_counts = _wire_record_counts(shard, bucket.num_windows) if full else None
    with (shard / "meta.jsonl").open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, start=1):
            if index > bucket.num_windows:
                fail("Packed shard has excess window metadata")
            metadata = json.loads(line)
            window_used, domains, sources = _window(metadata, seen)
            if (
                wire_counts is not None
                and next(wire_counts) != metadata["record_scored_tokens"]
            ):
                fail(
                    f"Packed window {index - 1} record metadata disagrees with exact shifted masks"
                )
            used += window_used
            domain_totals.update(domains)
            source_totals.update(sources)
            group.update(domains)
            windows += 1
            if index % ROWS_PER_BATCH == 0:
                updates.append([group[d] for d in SFT_DOMAINS])
                group.clear()
    if (
        windows != bucket.num_windows
        or used != bucket.used_positions
        or len(seen) != manifest.total_records
        or bucket.total_positions != windows * BUCKET
        or domain_totals.total() != bucket.scored_tokens
        or domain_totals != Counter(manifest.domain_scored_tokens)
        or source_totals != Counter(manifest.scored_tokens_by_source)
    ):
        fail("Packed manifest aggregates disagree with the one-pass metadata")
    complete = read_json(build / "COMPLETE.json")
    if complete.get("build_receipt_sha256") != sha256_file(
        build / "build_receipt.json"
    ):
        fail("Publication marker does not bind the build receipt")
    return {
        "manifest_sha256": manifest_sha,
        "manifest_exclusion_sha256": manifest.exclusion_sha256,
        "windows": windows,
        "records": len(seen),
        "total_steps": len(updates),
        "packed_positions": len(updates) * BATCH_POSITIONS,
        "scored_tokens": bucket.scored_tokens,
        "domain_scored_tokens": dict(domain_totals),
        "source_scored_tokens": dict(source_totals),
        "domain_order": list(SFT_DOMAINS),
        "update_domain_tokens": updates,
    }


RECIPE = {
    "schema": SCHEMA,
    "campaign": CAMPAIGN,
    "build_id": BUILD_ID,
    "build_relpath": BUILD,
    "parent_checkpoint": BASE_PATH,
    "parent_sha256": BASE_SHA,
    "tokenizer_path": TOKENIZER,
    "tokenizer_sha256": TOK_SHA,
    "corpus_sha256": CORPUS_SHA,
    "probe_sha256": PROBE_SHA,
    "hardware": GPU,
    "execution": EXECUTION,
    "precision": "hopper_bf16_fp32_master",
    "sft_fp8": "off",
    "allow_tf32": False,
    "microbatch_rows": LOCAL_ROWS,
    "world_size": WORLD_SIZE,
    "sequence_length": BUCKET,
    "batch_positions": BATCH_POSITIONS,
    "checkpoint_stride_steps": SAVE_STEPS,
    "checkpoint_interval_seconds": SAVE_SECONDS,
    "seed": SEED,
    "optimizer": "AdamW",
    "peak_lr": PEAK_LR,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "passes": 1,
}


def make_plan(build: Path, *, minimum_scored: int, maximum_scored: int) -> Record:
    data = exposure(build, full=True)
    if not minimum_scored <= data["scored_tokens"] <= maximum_scored:
        fail("Verified SFT exposure is outside the caller's authorized token range")
    plan = {
        **RECIPE,
        "continuation": SOURCE,
        "pilot": read_json(
            Path(__file__).resolve().parents[1] / "fastfix/replay04-result.json"
        ),
        "files": pack_files(build),
        "exposure": data,
        "runtime_sha256": runtime_sha256(),
    }
    verify_continuation(plan)
    return {**plan, "lineage_sha256": stable_json_sha256(plan)}


def verify_continuation(plan: Record) -> None:
    data = plan["exposure"]
    if stable_json_sha256(plan.get("pilot")) != PILOT_SHA:
        fail("The fixed-kernel replay result is missing or changed")
    if (
        plan.get("continuation") != SOURCE
        or data["manifest_sha256"] != SOURCE_MANIFEST
        or data["total_steps"] != 4260
        or data["scored_tokens"] != 109_730_015
        or sum(map(sum, data["update_domain_tokens"][: SOURCE["step"]]))
        != SOURCE["scored_tokens"]
    ):
        fail(
            "V10 continuation requires the settled step 3120 and the original one-pass schedule"
        )


def verify_plan(plan: Record, *, live_runtime: bool = True) -> str:
    lineage = digest(plan["lineage_sha256"])
    if lineage != stable_json_sha256(
        {k: v for k, v in plan.items() if k != "lineage_sha256"}
    ):
        fail("Frozen V10 training lineage digest differs")
    if any(
        stable_json_sha256(plan.get(key)) != stable_json_sha256(value)
        for key, value in RECIPE.items()
    ):
        fail("Frozen plan disagrees with the V10 execution recipe")
    if live_runtime and plan["runtime_sha256"] != runtime_sha256():
        fail("Working training or controller source changed after the plan was frozen")
    digest(plan["runtime_sha256"])
    files = plan["files"]
    if not isinstance(files, dict) or not files.keys() >= _REQUIRED_FILES:
        fail("Frozen file roster is incomplete")
    for file, sha in files.items():
        relative_file(file)
        digest(sha)
    if files["manifest.json"] != plan["exposure"]["manifest_sha256"]:
        fail("Frozen manifest digests disagree")
    if "continuation" in plan or files["manifest.json"] == SOURCE_MANIFEST:
        verify_continuation(plan)
    return lineage


def validate_build(build: Path, plan: Record, *, full: bool) -> None:
    """Read shared release content rather than relying on request-provided totals."""
    if (
        pack_files(build) != plan["files"]
        or exposure(build, full=full) != plan["exposure"]
    ):
        fail("Release does not match the frozen V10 plan")


def checked_plan(root: Path, plan_sha: str) -> Record:
    path = root / ROOT / "plan.json"
    plan = read_json(path, expected_sha256=plan_sha)
    verify_plan(plan)
    verify_continuation(plan)
    return plan


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
