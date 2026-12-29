"""CPU-only Modal post-training data builder and independent readback certifier (`POST_TRAINING.md` §3, §7).

Mounts `aro-data` read-only at `/data` and `aro-runs` read-write at `/runs`, freezes dev and locked
evaluation panel exclusions before ingestion, loads the real v5 `firewall_bin/` index, routes every
conversation through the canonical v5 content-digest holdout router, streams pinned HF revisions
without remote code, enforces post-deduplication SFT domain/language/tool-loop quotas and 50/25/25
UltraFeedback/Orca/local preference shares, packs EOD-isolated SFT windows and atomic preference
pairs, writes `build_receipt.json` + `eval_exclusions.json`, commits staged shards, reloads, verifies
independently via `verify_build(require_complete=False)`, and publishes `COMPLETE.json` strictly LAST.
"""

from __future__ import annotations

import ast
import builtins
import functools
import hashlib
import importlib
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import sys
import time
import unicodedata
import warnings
from array import array
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import modal
from tokenizers import Tokenizer

from aro.data.benchmark_registry import (
    DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH,
    POSTTRAIN_BENCHMARK_SPECS_BY_TASK,
    POSTTRAIN_PUBLIC_TASKS,
    load_verified_posttrain_suite,
)
from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    IM_START_ID,
    PAD_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    TOOL_RESP_CLOSE_ID,
    TOOL_RESP_OPEN_ID,
    TOOLS_CLOSE_ID,
    TOOLS_OPEN_ID,
    ChatConversation,
    ChatTurn,
    adapt_openthoughts_row,
    adapt_smoltalk2_row,
    adapt_synth_apigen_row,
    canonical_json,
    render_training_record,
)
from aro.data.posttrain_data import (
    MAX_IDENTICAL_TESTED_SOLUTIONS,
    SFT_BUILD_POLICY,
    PostTrainBuildRecipe,
    PostTrainRow,
    build_receipt_digest,
    build_shards,
    index_sft_users,
    load_bucket_metas,
    matches_exclusion_fingerprints,
    matches_pair_exclusion_fingerprints,
    normalize_fingerprint,
    plan_bucket_schedule,
    publish_complete_marker,
    resolve_steps_for_scored_target,
    scheduled_prefix_stats,
    verified_code_config_sha256,
    verify_build,
    verify_build_with_sha,
    verify_exclusion_payload,
)
from aro.data.posttrain_eval_tasks import panel_exclusions
from aro.data.posttrain_preferences import (
    HARD_MIX,
    TARGETED_SOURCE_COUNTS,
    make_contrast,
    preference_panel,
    targeted_source,
    verify_contract_contrasts,
)
from aro.data.posttrain_quality import sft_rejection
from aro.data.posttrain_sources import (
    CURATED_CHAT_SOURCES,
    EXPLICIT_THINK_CUE,
    POSTTRAIN_SOURCES,
    UNRESOLVED_PYTHON_EXIT_REASONS,
    QuarantineCounter,
    SourceSpec,
    adapt_code,
    adapt_codefeedback,
    adapt_curated_chat,
    adapt_hotpotqa,
    adapt_math,
    adapt_pair,
    build_validated_preference_pair,
    extract_row_unit_tests,
    has_oversized_literal_expansion,
    has_unrequested_repetition,
    is_concise_code_conversation,
    is_long_form_chat_request,
    make_concise_python_conversation,
    math_problem_source_kind,
    passes_python_source_review,
    prepare_explicit_think_conversation,
    python_program_sha256,
    python_test_plan_with_reason,
    python_tests_sha256,
    verify_python_code_tests_batch_detailed,
)
from aro.data.posttrain_tasks import (
    make_broad_code,
    make_code,
    make_compositional_chat,
    make_contract_code,
    make_format_from_notes,
    make_format_only_chat,
    make_grounded,
    make_math,
    make_primitive_math,
    make_python_tool_task,
    make_tool_world,
    make_tool_world_reference_conversation,
    make_unique_broad_code_panel,
    make_unique_math_panel,
    make_unique_python_tool_panel,
    make_verified_if,
    make_word_problem,
    task_prompt_fingerprint,
)
from aro.data.scaling_corpus import (
    atomic_write_json,
    load_verified_tokenizer,
    sha256_file,
    token_id_byte_table,
)
from aro.data.sota_corpus import BenchmarkFirewall, ExactDocDeduplicator
from aro.data.v5_recipe import route_v5_group_split
from aro.data.v5_stage_helpers import conv_firewall_text
from aro.train import modal_train as mt
from aro.train.posttrain_config import (
    DEFAULT_DATA_CONFIG_PATH,
    PostTrainDataConfig,
    load_data_config,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from multiprocessing.pool import Pool as ProcessPool
    from typing import Never

    from aro.data.chat_format import TrainingRecord
    from aro.data.posttrain_data import PostTrainManifest, SftUserIndex
    from aro.data.posttrain_preferences import ContractVerifier, Contrast
    from aro.data.posttrain_sources import PreferencePair
    from aro.data.posttrain_tasks import (
        ArithmeticDifficulty,
        ContractCodeStyle,
        GroundedVariant,
        PrimitiveMathOp,
        Task,
        VerifiedIFCategory,
    )

    class _ParquetBatchProto(Protocol):
        def to_pylist(self) -> list[dict[str, object]]: ...

    class _ParquetFileProto(Protocol):
        def iter_batches(self, *, batch_size: int) -> Iterable[_ParquetBatchProto]: ...

type DatasetLoader = Callable[[SourceSpec], Iterable[Mapping[str, object]]]
type PythonTestReceipt = dict[str, object]
type PythonVerifier = Callable[[list[str], list[list[str]]], tuple[list[PythonTestReceipt], float]]
PYTHON_VERIFIER_SEEDS: tuple[int, int] = (42, 43)

# https://modal.com/pricing (4 physical cores, 16 GiB for cache/legacy and 3 GiB for legacy tests).
CPU_USD_PER_HOUR = 4 * 0.04716 + 16 * 0.007992
VERIFIER_USD_PER_HOUR = 4 * 0.04716 + 3 * 0.007992
BUILD_CPU_CORES = 16
BUILD_MEMORY_MIB = 32768
BUILD_CPU_USD_PER_HOUR = BUILD_CPU_CORES * 0.04716 + (BUILD_MEMORY_MIB / 1024.0) * 0.007992
VERIFIER_CPU_CORES = 8
VERIFIER_MEMORY_MIB = 4096
VERIFIER_MAX_CONTAINERS = 32
VERIFIER_WORKER_USD_PER_HOUR = VERIFIER_CPU_CORES * 0.04716 + (VERIFIER_MEMORY_MIB / 1024.0) * 0.007992
MIN_PRODUCTION_UTILIZATION = 0.90
DEFAULT_HF_CACHE_RELPATH = "posttrain/hf_cache"
HF_CACHE_MAX_SHARDS: dict[str, int] = {
    # Tested Python now fills the imported code budget. Preserve deterministic shard order.
    "opencodeinstruct": 32,
    "openthoughts3": 8,
}
_HF_META_JSON_NAMES: frozenset[str] = frozenset(
    {"dataset_infos.json", "dataset_dict.json", "state.json", "config.json"}
)

DEFAULT_HF_SHUFFLE_BUFFER = 2_048
_CODE_LANGS: tuple[str, ...] = ("python", "javascript", "typescript", "java", "cpp", "go", "rust", "sql")
# Keep `_GROUNDED_VARIANTS` immutable for frozen eval exclusions and seed fixtures.
_GROUNDED_VARIANTS: tuple[Literal["normal", "swapped", "missing", "reordered"], ...] = (
    "normal",
    "swapped",
    "missing",
    "reordered",
)


_DIRECT_CHAT_SMOLTALK_SOURCES: frozenset[str] = frozenset(
    {
        *CURATED_CHAT_SOURCES,
        "smoltalk2_magpie",
        "smoltalk2_everyday",
        "smoltalk2_persona_if",
        "smoltalk_constraints",
        "smoltalk2_systemchats_nothink",
        "smoltalk2_rewrite",
        "smoltalk2_summarize",
        "smoltalk2_table_gpt",
    }
)
_THINK_SMOLTALK_SOURCES: frozenset[str] = frozenset(
    {"smoltalk2_system_think", "smoltalk2_multiturn_think"}
)

# Match exact eval seed namespaces from posttrain_worker.py so frozen exclusions cover original + expanded panels.
_DEV_EVAL_SEED_OFFSET = 5_000_000
_LOCKED_EVAL_SEED_OFFSET = 9_000_000
EXPANDED_BROAD_CODE_SEED_OFFSET = 500_000
EXPANDED_COMP_CHAT_SEED_OFFSET = 600_000
EXPANDED_PYTHON_TOOL_SEED_OFFSET = 700_000

_DEFAULT_CONFIG = str(DEFAULT_DATA_CONFIG_PATH)
app = modal.App("aro-posttrain-build")
_cpu_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install("numpy", "tokenizers>=0.23.3,<1.0", "datasets", "pyarrow", "torch==2.16.0")
    .env(
        {
            "HF_HUB_DOWNLOAD_TIMEOUT": "120",
            "HF_HUB_ETAG_TIMEOUT": "60",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    .add_local_python_source("aro")
)
_hf_secret = modal.Secret.from_name("huggingface-secret")
_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=True, version=2)
_runs_vol = modal.Volume.from_name(mt.RUNS_VOLUME_NAME, create_if_missing=True, version=2)


def select_hf_source_files(
    spec: SourceSpec,
    repo_files: Sequence[str],
    *,
    max_shards: int | None = None,
) -> tuple[Literal["parquet", "json"], list[str]]:
    """Select deterministic Parquet or JSON/JSONL data files in `repo_files` matching `spec`."""
    data_files: list[str] = []
    for path in sorted(repo_files):
        low = path.lower()
        name = Path(path).name.lower()
        if low.endswith(".parquet") or (low.endswith((".jsonl", ".json")) and name not in _HF_META_JSON_NAMES):
            data_files.append(path)

    if spec.hf_config:
        cfg_matches = [p for p in data_files if spec.hf_config in Path(p).parts[:-1]]
        if cfg_matches:
            data_files = cfg_matches

    split_prefix = f"{spec.hf_split}-"
    split_dot = f"{spec.hf_split}."
    split_matches = [
        p
        for p in data_files
        if Path(p).name.startswith(split_prefix)
        or Path(p).name.startswith(split_dot)
        or Path(p).stem == spec.hf_split
    ]
    if split_matches:
        data_files = split_matches

    pq_files = [p for p in data_files if p.lower().endswith(".parquet")]
    if pq_files:
        fmt: Literal["parquet", "json"] = "parquet"
        chosen = pq_files
    else:
        json_files = [p for p in data_files if p.lower().endswith((".jsonl", ".json"))]
        if not json_files:
            raise ValueError(
                f"No parquet/json files matched source {spec.name!r} "
                + f"(repo={spec.hf_repo!r}, config={spec.hf_config!r}, split={spec.hf_split!r})"
            )
        fmt = "json"
        chosen = json_files
    if max_shards is not None and max_shards > 0:
        chosen = chosen[:max_shards]
    return fmt, chosen


def _load_hf_stream(spec: SourceSpec) -> Iterable[Mapping[str, object]]:  # pragma: no cover - live HF network
    datasets_mod = importlib.import_module("datasets")
    load_fn = cast("Callable[..., Iterable[Mapping[str, object]]]", datasets_mod.load_dataset)
    return load_fn(
        spec.hf_repo,
        spec.hf_config,
        split=spec.hf_split,
        revision=spec.hf_revision,
        streaming=True,
    )


def _iter_local_cached_rows(fmt: str, local_files: Sequence[Path]) -> Iterator[Mapping[str, object]]:
    """Stream dicts directly from local Parquet or JSON/JSONL mirror files with zero network or `datasets` overhead."""
    if fmt == "parquet":
        pq_mod = importlib.import_module("pyarrow.parquet")
        pf_cls = cast("Callable[[Path], _ParquetFileProto]", pq_mod.ParquetFile)
        for path in local_files:
            pf = pf_cls(path)
            for batch in pf.iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        return

    for path in local_files:
        with path.open("r", encoding="utf-8") as fh:
            first_ch = ""
            while True:
                ch = fh.read(1)
                if not ch or not ch.isspace():
                    first_ch = ch
                    break
            _ = fh.seek(0)
            if first_ch == "[":
                yield from cast("list[dict[str, object]]", json.load(fh))
            else:
                for line in fh:
                    if line.strip():
                        yield cast("dict[str, object]", json.loads(line))


def _cached_hf_split_matches(meta: Mapping[str, object], spec: SourceSpec) -> bool:
    """Verify a cached HF mirror's recorded split matches `spec.hf_split` (guarding split upgrades)."""
    raw_split = meta.get("hf_split")
    return isinstance(raw_split, str) and raw_split.strip() == spec.hf_split


def cached_source_files(root: Path, meta: Mapping[str, object], spec: SourceSpec) -> list[Path]:
    """Reuse only an intact mirror of the pinned source with a sufficient shard budget."""
    if (
        not _cached_hf_split_matches(meta, spec)
        or meta.get("hf_repo") != spec.hf_repo
        or meta.get("hf_revision") != spec.hf_revision
        or meta.get("hf_config") != spec.hf_config
        or str(meta.get("format")) not in {"parquet", "json"}
    ):
        return []
    files = meta.get("files")
    if not isinstance(files, list) or not files:
        return []
    paths: list[Path] = []
    for name in cast("list[object]", files):
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            return []
        paths.append(root / name)
    limit = HF_CACHE_MAX_SHARDS.get(spec.name)
    if limit is not None and len(paths) < limit and (spec.name == "opencodeinstruct" or meta.get("max_shards") != limit):
        return []
    if len(set(paths)) != len(paths) or not all(p.is_file() for p in paths):
        return []
    return paths if sum(p.stat().st_size for p in paths) == meta.get("total_bytes") else []


class _CachedHfLoader:
    """DatasetLoader reading completed local volume mirrors offline-first, else live HF."""

    def __init__(self, hf_cache_dir: Path) -> None:
        self._hf_cache_dir: Path = hf_cache_dir

    def __call__(self, spec: SourceSpec) -> Iterable[Mapping[str, object]]:
        src_dir = self._hf_cache_dir / spec.name / spec.hf_revision
        marker = src_dir / "COMPLETE.json"
        if marker.is_file():
            meta = cast("dict[str, object]", json.loads(marker.read_text(encoding="utf-8")))
            local_files = cached_source_files(src_dir, meta, spec)
            if local_files:
                return _iter_local_cached_rows(str(meta["format"]), local_files)
        return _load_hf_stream(spec)


def make_curated_loader(directory: Path, digests: Mapping[str, str]) -> DatasetLoader:
    """Read an ordered screened roster without any network or unfiltered fallback."""
    def load(spec: SourceSpec) -> Iterator[Mapping[str, object]]:
        path = directory / f"{spec.name}.jsonl"
        with path.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != digests.get(spec.name):
                raise ValueError(f"Curated source digest mismatch for {spec.name}")
            _ = fh.seek(0)
            for line in fh:
                raw = cast("object", json.loads(line))
                if not isinstance(raw, dict):
                    raise TypeError(f"Expected one JSON object per {spec.name} row")
                row = cast("dict[str, object]", raw)
                if spec.name == "opencodeinstruct" and not passes_python_source_review(row, min_edge_score=5):
                    raise ValueError("Curated OpenCodeInstruct inputs require maximum ratings")
                yield row

    return load


def make_cached_hf_loader(hf_cache_dir: Path | None) -> DatasetLoader:
    """Return a `DatasetLoader` reading completed local volume mirrors offline-first, else live HF."""
    if hf_cache_dir is None:
        return _load_hf_stream
    return _CachedHfLoader(hf_cache_dir)


_make_cached_hf_loader = make_cached_hf_loader


_PUB_WS_RE = re.compile(r"\s+")
_PUB_WORD_RE = re.compile(r"\w+", re.UNICODE)
_PUB_MATH_TOK_RE = re.compile(r"(?:\d+(?:\.\d+)?|[+\-*/=%$]|[a-zA-Z]+)")
_PUB_PY_FENCE_RE = re.compile(r"```(?:python|py|python3)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PY_BUILTINS: frozenset[str] = frozenset(dir(builtins))


def _norm_public_text(text: str) -> str:
    return _PUB_WS_RE.sub(" ", unicodedata.normalize("NFKC", text).strip().lower())


def _math_op_num_signature(norm: str) -> str:
    return " ".join(_PUB_MATH_TOK_RE.findall(norm))


def _strip_leading_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


class _AstDocstringStripper(ast.NodeTransformer):
    @override
    def visit_Module(self, node: ast.Module) -> ast.AST:
        _ = self.generic_visit(node)
        node.body = [
            s for s in _strip_leading_docstring(node.body) if not isinstance(s, (ast.Import, ast.ImportFrom))
        ]
        return node

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        _ = self.generic_visit(node)
        node.body = _strip_leading_docstring(node.body)
        return node

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        _ = self.generic_visit(node)
        node.body = _strip_leading_docstring(node.body)
        return node

    @override
    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        _ = self.generic_visit(node)
        node.body = _strip_leading_docstring(node.body)
        return node


class _AstAlphaRenamer(ast.NodeTransformer):
    def __init__(self) -> None:
        self._map: dict[str, str] = {}

    def _slot(self, name: str) -> str:
        if name in _PY_BUILTINS or name.startswith("__"):
            return name
        mapped = self._map.get(name)
        if mapped is None:
            mapped = f"v{len(self._map)}"
            self._map[name] = mapped
        return mapped

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._slot(node.name)
        node.returns = None
        return self.generic_visit(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = self._slot(node.name)
        node.returns = None
        return self.generic_visit(node)

    @override
    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._slot(node.arg)
        node.annotation = None
        return node

    @override
    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._slot(node.id)
        return node


@functools.lru_cache(maxsize=16_384)
def _python_ast_fingerprints(code: str) -> tuple[str | None, str | None]:
    """Return `(exact_ast_fp, alpha_renamed_ast_fp)` for nontrivial Python snippets after removing docstrings/imports."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return None, None
    cleaned = cast("ast.AST", _AstDocstringStripper().visit(tree))
    node_count = sum(1 for _ in ast.walk(cleaned))
    if node_count < 12:
        return None, None
    exact_fp = hashlib.sha256(ast.dump(cleaned, include_attributes=False).encode("utf-8")).hexdigest()[:24]
    if node_count < 25:
        return exact_fp, None
    renamed = cast("ast.AST", _AstAlphaRenamer().visit(cleaned))
    renamed_fp = hashlib.sha256(ast.dump(renamed, include_attributes=False).encode("utf-8")).hexdigest()[:24]
    return exact_fp, renamed_fp


def _discover_public_eval_cache_dir(data_mount: Path) -> Path | None:
    """Locate the pinned offline post-training public benchmark cache dir if all suite JSONs are present."""
    cache_dir = data_mount / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH
    if cache_dir.is_dir() and all((cache_dir / f"{t}.json").is_file() for t in POSTTRAIN_PUBLIC_TASKS):
        return cache_dir
    return None


def _collect_json_strings(val: object, out: list[str]) -> None:
    if isinstance(val, str):
        if val.strip():
            out.append(val)
    elif isinstance(val, dict):
        for v in cast("dict[object, object]", val).values():
            _collect_json_strings(v, out)
    elif isinstance(val, list):
        for item in cast("list[object]", val):
            _collect_json_strings(item, out)


_MIN_PROMPT_SUBSTR_CHARS = 20
_NORMALIZED_THINK_SUFFIX = EXPLICIT_THINK_CUE.lower()


def _call_key(text: str) -> str | None:
    """Ignore transport IDs, retain the exact tool name and all typed arguments."""
    if not text.startswith("{") or '"arguments"' not in text or '"name"' not in text:
        return None
    try:
        obj = cast("object", json.loads(text))
        if isinstance(obj, dict):
            call = cast("dict[str, object]", obj)
            name, args = call.get("name"), call.get("arguments")
            if isinstance(name, str) and isinstance(args, dict) and args:
                return canonical_json([name, cast("dict[str, object]", args)])
    except (TypeError, ValueError, RecursionError):
        return None
    return None


def _capability_spans(ids: Sequence[int], byte_table: Sequence[bytes]) -> Iterator[tuple[str, str]]:
    """Index complete turns independently of the surrounding history and tool declarations."""
    start = 0
    for pos, token in enumerate(ids):
        if token not in _DECODE_SPLIT_SPECIAL_IDS:
            continue
        marker = ids[start - 1] if start else None
        if pos <= start or marker not in {IM_START_ID, THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_OPEN_ID}:
            start = pos + 1
            continue
        text = b"".join(byte_table[t] for t in ids[start:pos]).decode("utf-8")
        start = pos + 1
        if marker == TOOL_CALL_OPEN_ID:
            if (call := _call_key(text)) is not None:
                yield "tool_call", call
            continue
        role = "assistant"
        if marker == IM_START_ID:
            role, _, text = text.partition("\n")
        norm = _norm_public_text(text).removesuffix(_NORMALIZED_THINK_SUFFIX)
        # Avoid excluding ordinary short greetings, acknowledgements and numeric answers.
        if (role == "user" and len(norm) >= 24) or (role == "assistant" and len(norm) >= 80):
            yield role, norm
        if role == "assistant":
            # A training answer can be exactly the program from a longer explanation.
            for block in _PUB_PY_FENCE_RE.finditer(text):
                code = block[1].strip()
                if len(code) >= 80:
                    yield "code", code


def _capability_rows(payload: bytes, filename: str, vocab: int) -> Iterator[tuple[str, list[int]]]:
    for line_no, line in enumerate(payload.splitlines(), 1):
        row = cast("object", json.loads(line))
        if not isinstance(row, dict):
            raise TypeError(f"Invalid capability example in {filename}:{line_no}")
        record = cast("dict[str, object]", row)
        if record.get("kind") == "fim_psm":
            continue  # Code completion examples have no chat turns.
        ids = record.get("body_ids")
        if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < vocab for t in cast("list[object]", ids)):
            raise ValueError(f"Invalid capability tokens in {filename}:{line_no}")
        tokens = cast("list[int]", ids)
        if not tokens or tokens[0] != IM_START_ID or tokens[-1] != IM_END_ID:
            raise ValueError(f"Incomplete capability example in {filename}:{line_no}")
        yield str(line_no), tokens


@dataclass(slots=True)
class PublicBenchmarkContaminationFilter:
    """Screen against the four public suites and optional pinned capability panels."""

    suite_meta: dict[str, dict[str, object]] = field(default_factory=dict)
    capability_panel_sha256: dict[str, str] = field(default_factory=dict)
    _capability_text: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    _capability_calls: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    _capability_code: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    _exact_texts: dict[str, tuple[str, str]] = field(default_factory=dict)
    _math_sigs: dict[str, tuple[str, str]] = field(default_factory=dict)
    _ast_fps: dict[str, tuple[str, str]] = field(default_factory=dict)
    _doc_ngram_lens: list[int] = field(default_factory=list)
    _doc_meta: list[tuple[str, str]] = field(default_factory=list)
    _ngram_index: dict[tuple[str, ...], list[int]] = field(default_factory=dict)
    _prompt_entries: list[tuple[str, str, str, str, tuple[str, ...]]] = field(default_factory=list)
    _prompt_trigram_index: dict[tuple[str, str, str], list[int]] = field(default_factory=dict)
    _prompt_fallback_idxs: list[int] = field(default_factory=list)
    total_checked: int = 0
    total_rejected: int = 0
    rejected_by_task: dict[str, int] = field(default_factory=dict)
    rejected_by_reason: dict[str, int] = field(default_factory=dict)
    rejected_by_source: dict[str, int] = field(default_factory=dict)
    rejected_samples: list[dict[str, str]] = field(default_factory=list)

    def index_capability_panels(self, directory: Path, pins: Mapping[str, str], tok: Tokenizer) -> None:
        """Require both original panels and bind the exact bytes checked to the build receipt."""
        if set(pins) != {"dev_capability.jsonl", "final_capability.jsonl"} or len(set(pins.values())) != 2:
            raise ValueError("Expected distinct dev and final capability panels")
        byte_table = token_id_byte_table(tok)
        texts: dict[str, tuple[str, str, str]] = {}
        calls: dict[str, tuple[str, str, str]] = {}
        code: dict[str, tuple[str, str, str]] = {}
        indexes = {"tool_call": calls, "code": code, "user": texts, "assistant": texts}
        for filename, digest in sorted(pins.items()):
            payload = (directory / filename).read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Capability panel SHA-256 mismatch for {filename}")
            found = False
            for item, ids in _capability_rows(payload, filename, len(byte_table)):
                for role, key in _capability_spans(ids, byte_table):
                    found = True
                    _ = indexes[role].setdefault(key, (Path(filename).stem, item, f"held_{role}"))
            if not found:
                raise ValueError(f"No indexable turns in capability panel {filename}")
        self._capability_text, self._capability_calls, self._capability_code = texts, calls, code
        self.capability_panel_sha256 = dict(pins)

    def _index_text(
        self,
        task: str,
        item_id: str,
        text: str,
        *,
        index_math: bool = False,
        is_prompt: bool = False,
    ) -> None:
        norm = _norm_public_text(text)
        if len(norm) >= 12 and norm not in self._exact_texts:
            self._exact_texts[norm] = (task, item_id)
        if index_math:
            sig = _math_op_num_signature(norm)
            if len(sig) >= 16 and sig not in self._math_sigs:
                self._math_sigs[sig] = (task, item_id)
        words = _PUB_WORD_RE.findall(norm)
        if is_prompt and len(norm) >= _MIN_PROMPT_SUBSTR_CHARS:
            w_tuple = tuple(words)
            w_norm = " ".join(w_tuple)
            self._prompt_entries.append((task, item_id, norm, w_norm, w_tuple))
        if len(words) >= 5:
            ngrams = frozenset(tuple(words[i : i + 5]) for i in range(len(words) - 4))
            if len(ngrams) >= 3:
                doc_idx = len(self._doc_ngram_lens)
                self._doc_ngram_lens.append(len(ngrams))
                self._doc_meta.append((task, item_id))
                for ng in ngrams:
                    self._ngram_index.setdefault(ng, []).append(doc_idx)

    def _build_prompt_index(self) -> None:
        """Build rarest-3-word-shingle inverted index over all indexed reference prompts for O(words) lookup."""
        df: Counter[tuple[str, str, str]] = Counter()
        for _task, _item_id, _norm, _w_norm, w_tuple in self._prompt_entries:
            if len(w_tuple) >= 3:
                seen_tg = {(w_tuple[i], w_tuple[i + 1], w_tuple[i + 2]) for i in range(len(w_tuple) - 2)}
                for tg in seen_tg:
                    df[tg] += 1
        for p_idx, (_task, _item_id, _norm, _w_norm, w_tuple) in enumerate(self._prompt_entries):
            if len(w_tuple) >= 3:
                rarest = min(
                    ((w_tuple[i], w_tuple[i + 1], w_tuple[i + 2]) for i in range(len(w_tuple) - 2)),
                    key=lambda tg: (df[tg], tg),
                )
                self._prompt_trigram_index.setdefault(rarest, []).append(p_idx)
            else:
                self._prompt_fallback_idxs.append(p_idx)

    def _index_code(self, task: str, item_id: str, code: str) -> None:
        exact_fp, renamed_fp = _python_ast_fingerprints(code)
        if exact_fp is not None and exact_fp not in self._ast_fps:
            self._ast_fps[exact_fp] = (task, item_id)
        if renamed_fp is not None and renamed_fp not in self._ast_fps:
            self._ast_fps[renamed_fp] = (task, item_id)

    def _index_suite_item(self, task: str, idx: int, item: Mapping[str, object]) -> None:
        if task == "ifeval":
            self._index_text(task, str(item.get("key", idx)), str(item.get("prompt", "")), is_prompt=True)
            return
        if task == "gsm8k":
            item_id = f"gsm8k:{idx}"
            self._index_text(task, item_id, str(item.get("question", "")), index_math=True, is_prompt=True)
            ans = str(item.get("answer", ""))
            if len(ans.strip()) >= 24:
                self._index_text(task, item_id, ans, index_math=True)
            return
        if task == "openai_humaneval":
            item_id = str(item.get("task_id", idx))
            prompt = str(item.get("prompt", ""))
            sol = str(item.get("canonical_solution", ""))
            test = str(item.get("test", ""))
            self._index_text(task, item_id, prompt, is_prompt=True)
            if sol.strip():
                self._index_text(task, item_id, sol)
                self._index_code(task, item_id, sol)
                self._index_code(task, item_id, f"{prompt}\n{sol}")
            if test.strip():
                self._index_text(task, item_id, test)
            return
        if task == "mbpp":
            item_id = str(item.get("task_id", idx))
            code = str(item.get("code", ""))
            setup = str(item.get("test_setup_code", ""))
            tests = "\n".join(str(t) for t in cast("list[object]", item.get("test_list", [])))
            self._index_text(task, item_id, str(item.get("text", "")), is_prompt=True)
            if code.strip():
                self._index_text(task, item_id, code)
                self._index_code(task, item_id, code)
            if tests.strip():
                self._index_text(task, item_id, tests)
            if setup.strip():
                self._index_text(task, item_id, setup)

    @classmethod
    def from_cache_dir(cls, cache_dir: Path) -> PublicBenchmarkContaminationFilter:
        """Load, revision/SHA-256 verify, and index ALL pinned public benchmark JSON files from `cache_dir`."""
        filt = cls()
        for task in POSTTRAIN_PUBLIC_TASKS:
            items, actual_sha = load_verified_posttrain_suite(cache_dir, task)
            filt.suite_meta[task] = {
                "hf_revision": POSTTRAIN_BENCHMARK_SPECS_BY_TASK[task].hf_revision,
                "count": len(items),
                "sha256": actual_sha,
            }
            for idx, item in enumerate(items):
                filt._index_suite_item(task, idx, item)
        filt._build_prompt_index()
        return filt

    def _match_prompt_substring(self, norm: str, words: Sequence[str]) -> tuple[str, str, str] | None:
        """Check word-boundary normalized substring containment using the rarest-3-word shingle index."""
        cand_padded: str | None = None
        if self._prompt_trigram_index and len(words) >= 3:
            for i in range(len(words) - 2):
                refs = self._prompt_trigram_index.get((words[i], words[i + 1], words[i + 2]))
                if refs is None:
                    continue
                if cand_padded is None:
                    cand_padded = f" {' '.join(words)} "
                for p_idx in refs:
                    task, item_id, _ref_norm, ref_word_norm, _ref_words = self._prompt_entries[p_idx]
                    if ref_word_norm and f" {ref_word_norm} " in cand_padded:
                        return task, item_id, "prompt_substring_containment"
        for p_idx in self._prompt_fallback_idxs:
            task, item_id, ref_norm, ref_word_norm, _ref_words = self._prompt_entries[p_idx]
            if ref_word_norm:
                if cand_padded is None:
                    cand_padded = f" {' '.join(words)} "
                if f" {ref_word_norm} " in cand_padded:
                    return task, item_id, "prompt_substring_containment"
            elif re.search(rf"(?<!\w){re.escape(ref_norm)}(?!\w)", norm) is not None:
                return task, item_id, "prompt_substring_containment"
        return None

    def match_text(  # noqa: PLR0911, PLR0912, PLR0914
        self,
        text: str,
        *,
        check_math: bool = False,
        check_code: bool = False,
    ) -> tuple[str, str, str] | None:
        """Return `(task, item_id, reason)` if `text` collides with any indexed public benchmark item."""
        norm = _norm_public_text(text)
        if not norm:
            return None
        if self.capability_panel_sha256:
            held = self._capability_text.get(norm.removesuffix(_NORMALIZED_THINK_SUFFIX))
            if held is None and (key := _call_key(text.strip())) is not None:
                held = self._capability_calls.get(key)
            if held is not None:
                return held
        if len(norm) >= 12:
            exact = self._exact_texts.get(norm)
            if exact is not None:
                return exact[0], exact[1], "exact_text"
        if check_math and self._math_sigs:
            sig = _math_op_num_signature(norm)
            if len(sig) >= 16:
                m_hit = self._math_sigs.get(sig)
                if m_hit is not None:
                    return m_hit[0], m_hit[1], "math_signature"
        if check_code and (self._ast_fps or self._capability_code):
            blocks = [m.group(1) for m in _PUB_PY_FENCE_RE.finditer(text)]
            if not blocks and "def " in text:
                blocks = [text]
            for blk in blocks:
                if held_code := self._capability_code.get(blk.strip()):
                    return held_code
                if not self._ast_fps:
                    continue
                exact_fp, renamed_fp = _python_ast_fingerprints(blk)
                if exact_fp is not None and exact_fp in self._ast_fps:
                    task, item_id = self._ast_fps[exact_fp]
                    return task, item_id, "ast_fingerprint"
                if renamed_fp is not None and renamed_fp in self._ast_fps:
                    task, item_id = self._ast_fps[renamed_fp]
                    return task, item_id, "ast_fingerprint"

        words = _PUB_WORD_RE.findall(norm)
        substr_hit = self._match_prompt_substring(norm, words)
        if substr_hit is not None:
            return substr_hit

        if self._ngram_index and len(words) >= 5:
            c_ngrams = frozenset(tuple(words[i : i + 5]) for i in range(len(words) - 4))
            if len(c_ngrams) >= 3:
                hits: dict[int, int] = {}
                for ng in c_ngrams:
                    doc_ids = self._ngram_index.get(ng)
                    if doc_ids is not None:
                        for doc_idx in doc_ids:
                            hits[doc_idx] = hits.get(doc_idx, 0) + 1
                c_len = len(c_ngrams)
                for doc_idx, inter in hits.items():
                    b_len = self._doc_ngram_lens[doc_idx]
                    jaccard = inter / float(c_len + b_len - inter)
                    if jaccard >= 0.80:
                        task, item_id = self._doc_meta[doc_idx]
                        return task, item_id, "jaccard_5gram"
                    if b_len >= 8 and (inter / float(b_len)) >= 0.90:
                        task, item_id = self._doc_meta[doc_idx]
                        return task, item_id, "prompt_containment"
        return None

    @staticmethod
    def _iter_conversation_spans(conv: ChatConversation) -> Iterator[tuple[str, bool, bool]]:  # noqa: PLR0912
        """Yield `(span, check_math, check_code)` covering system, user, assistant think/content/calls, and tool responses."""
        sys_parts: list[str] = []
        user_parts: list[str] = []
        asst_parts: list[str] = []
        think_parts: list[str] = []
        for t in conv.turns:
            if t.role == "system":
                if t.content:
                    sys_parts.append(t.content)
                    yield t.content, True, ("def " in t.content or "```" in t.content)
            elif t.role == "user":
                if t.content:
                    user_parts.append(t.content)
                    yield t.content, True, ("def " in t.content or "```" in t.content)
            elif t.role == "assistant":
                if t.think:
                    think_parts.append(t.think)
                    yield t.think, True, ("def " in t.think or "```" in t.think)
                if t.content:
                    asst_parts.append(t.content)
                    yield t.content, True, ("def " in t.content or "```" in t.content)
                for tc in t.tool_calls:
                    yield canonical_json(tc.to_wire_dict()), False, False
                    arg_strs: list[str] = []
                    _collect_json_strings(tc.arguments, arg_strs)
                    for s in arg_strs:
                        yield s, True, ("def " in s or "```" in s)
            else:
                for tr in t.tool_responses:
                    resp_txt = (
                        tr.content
                        if isinstance(tr.content, str)
                        else json.dumps(tr.content, ensure_ascii=False, sort_keys=True)
                    )
                    if resp_txt:
                        yield resp_txt, True, ("def " in resp_txt or "```" in resp_txt)
                    if not isinstance(tr.content, str):
                        resp_strs: list[str] = []
                        _collect_json_strings(tr.content, resp_strs)
                        for s in resp_strs:
                            yield s, True, ("def " in s or "```" in s)

        sys_text = "\n".join(sys_parts)
        user_text = "\n".join(user_parts)
        asst_text = "\n".join(asst_parts)
        think_text = "\n".join(think_parts)
        if len(user_parts) > 1:
            yield user_text, True, ("def " in user_text or "```" in user_text)
        if len(asst_parts) > 1:
            yield asst_text, True, ("def " in asst_text or "```" in asst_text)
        if sys_text and user_text:
            yield f"{sys_text}\n{user_text}", False, False
        if user_text and asst_text:
            yield f"{user_text}\n{asst_text}", False, False
        if think_text and asst_text:
            yield f"{think_text}\n{asst_text}", False, False

    def find_conversations_hit(
        self,
        convs: Sequence[ChatConversation],
    ) -> tuple[str, str, str] | None:
        """Pure read-only lookup across system, user, assistant think/content, and tool fields (safe across fork workers)."""
        seen_spans: set[tuple[str, bool, bool]] = set()
        for conv in convs:
            for span, check_math, check_code in self._iter_conversation_spans(conv):
                key = (span, check_math, check_code)
                if key in seen_spans:
                    continue
                seen_spans.add(key)
                hit = self.match_text(span, check_math=check_math, check_code=check_code)
                if hit is not None:
                    return hit
        return None

    def record_check(
        self,
        hit: tuple[str, str, str] | None,
        *,
        source: str = "",
        row_id: str = "",
    ) -> str | None:
        """Record one logical check outcome sequentially so accounting and samples match single-threaded order."""
        self.total_checked += 1
        if hit is None:
            return None
        task, item_id, reason = hit
        tag = f"{task}:{reason}"
        self.total_rejected += 1
        self.rejected_by_task[task] = self.rejected_by_task.get(task, 0) + 1
        self.rejected_by_reason[tag] = self.rejected_by_reason.get(tag, 0) + 1
        if source:
            self.rejected_by_source[source] = self.rejected_by_source.get(source, 0) + 1
        if len(self.rejected_samples) < 200:
            self.rejected_samples.append(
                {"row_id": row_id, "source": source, "task": task, "item_id": item_id, "reason": reason}
            )
        return f"{tag}:{item_id}"

    def check_conversations(
        self,
        convs: Sequence[ChatConversation],
        *,
        source: str = "",
        row_id: str = "",
    ) -> str | None:
        """Check one logical row/pair across system, user, assistant think/content, and tool fields."""
        return self.record_check(self.find_conversations_hit(convs), source=source, row_id=row_id)

    def check_conversation(
        self,
        conv: ChatConversation,
        *,
        source: str = "",
        row_id: str = "",
    ) -> str | None:
        """Check all fields of one conversation against all 4 indexed public suites."""
        return self.check_conversations((conv,), source=source, row_id=row_id)

    def summary(self) -> dict[str, object]:
        """Return structured contamination accounting for `build_receipt.json`."""
        return {
            "suites": dict(self.suite_meta),
            "capability_panel_sha256": dict(self.capability_panel_sha256),
            "total_checked": self.total_checked,
            "total_rejected": self.total_rejected,
            "rejected_by_task": dict(sorted(self.rejected_by_task.items())),
            "rejected_by_reason": dict(sorted(self.rejected_by_reason.items())),
            "rejected_by_source": dict(sorted(self.rejected_by_source.items())),
            "rejected_samples": list(self.rejected_samples),
        }


_DECODE_SPLIT_SPECIAL_IDS: frozenset[int] = frozenset(
    {
        IM_START_ID,
        IM_END_ID,
        THINK_OPEN_ID,
        THINK_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_RESP_OPEN_ID,
        TOOL_RESP_CLOSE_ID,
        TOOLS_OPEN_ID,
        TOOLS_CLOSE_ID,
    }
)
_TURN_ROLE_PREFIXES: tuple[str, ...] = ("system\n", "user\n", "assistant\n", "tool\n")


def _match_decoded_segment(
    seg_ids: Sequence[int],
    byte_table: Sequence[bytes],
    public_filter: PublicBenchmarkContaminationFilter,
) -> tuple[str, tuple[str, str, str] | None]:
    """Decode one control-delimited token segment, strip turn role prefix, and check against `public_filter`."""
    raw = b"".join(byte_table[t] for t in seg_ids).decode("utf-8", errors="replace")
    for role_pref in _TURN_ROLE_PREFIXES:
        if raw.startswith(role_pref):
            raw = raw[len(role_pref) :]
            break
    seg = raw.strip()
    if not seg:
        return "", None
    hit = public_filter.match_text(seg, check_math=True, check_code=("def " in seg or "```" in seg))
    if hit is not None:
        return seg, hit
    if seg.startswith("{") and seg.endswith("}"):
        try:
            parsed_obj = cast("object", json.loads(seg))
        except ValueError:
            parsed_obj = None
        if isinstance(parsed_obj, dict):
            nested_strs: list[str] = []
            _collect_json_strings(cast("dict[object, object]", parsed_obj), nested_strs)
            for ns in nested_strs:
                nhit = public_filter.match_text(ns, check_math=True, check_code=("def " in ns or "```" in ns))
                if nhit is not None:
                    return seg, nhit
    return seg, None


def _check_decoded_record_tokens(
    rec_ids: Sequence[int],
    byte_table: Sequence[bytes],
    public_filter: PublicBenchmarkContaminationFilter,
) -> tuple[str, str, str] | None:
    """Decode one packed record span on control-token boundaries and run `public_filter.match_text`."""
    seg_texts: list[str] = []
    seg_start = 0
    n_ids = len(rec_ids)
    for pos in range(n_ids + 1):
        if pos < n_ids and rec_ids[pos] not in _DECODE_SPLIT_SPECIAL_IDS:
            continue
        if pos > seg_start:
            seg, hit = _match_decoded_segment(rec_ids[seg_start:pos], byte_table, public_filter)
            if hit is not None:
                return hit
            if seg:
                seg_texts.append(seg)
        seg_start = pos + 1
    if len(seg_texts) > 1:
        return public_filter.match_text("\n".join(seg_texts))
    return None


def _clear_decoded_row_spans(  # noqa: PLR0913
    buf: Sequence[int],
    row_start: int,
    row_end: int,
    *,
    label: str,
    global_row_idx: int,
    byte_table: Sequence[bytes],
    public_filter: PublicBenchmarkContaminationFilter,
) -> int:
    """Check every EOD-delimited record span inside one packed window/slot row and return record count."""
    checked = 0
    pos = row_start
    while pos < row_end:
        tid = buf[pos]
        if tid == PAD_ID:
            break
        if tid == EOD_ID:
            pos += 1
            continue
        span_start = pos
        while pos < row_end and buf[pos] != EOD_ID and buf[pos] != PAD_ID:
            pos += 1
        checked += 1
        hit = _check_decoded_record_tokens(buf[span_start:pos], byte_table, public_filter)
        if hit is not None:
            task, item_id, reason = hit
            raise ValueError(
                f"Decoded-shard public benchmark contamination in {label} row {global_row_idx}: "
                + f"{task}:{reason}:{item_id}"
            )
    return checked


@dataclass(frozen=True, slots=True)
class _WorkerInitSpec:
    """Compact path-based initialization spec sent once to each `forkserver` worker."""

    tok_json: str
    firewall_dir: Path | None
    inline_firewall: BenchmarkFirewall | None
    public_eval_cache_dir: Path | None
    inline_public_filter: PublicBenchmarkContaminationFilter | None
    capability_eval_dir: Path | None
    capability_panel_sha256: dict[str, str]
    excl_fps: frozenset[str]
    data_cfg: PostTrainDataConfig | None
    use_long: bool
    need_byte_table: bool


@dataclass(slots=True)
class _WorkerSharedState:
    """Read-only lookup tables initialized once per worker process (firewall arrays mmap-shared via page cache)."""

    tok_json: str
    firewall: BenchmarkFirewall | None
    public_filter: PublicBenchmarkContaminationFilter | None
    excl_fps: frozenset[str]
    data_cfg: PostTrainDataConfig | None = None
    use_long: bool = False
    byte_table: tuple[bytes, ...] = ()


@dataclass(slots=True)
class _WorkerRuntime:
    """Process-local worker state initialized inside each `forkserver` worker."""

    shared: _WorkerSharedState | None = None
    tok: Tokenizer | None = None
    local_strata: dict[str, list[_LocalStratum]] = field(default_factory=dict)


_WORKER_RT = _WorkerRuntime()


def _init_build_worker(spec: _WorkerInitSpec) -> None:
    """Initialize tokenizer, mmap-backed firewall, and read-only public filter inside a `forkserver` worker."""
    for env_key, env_val in (
        ("TOKENIZERS_PARALLELISM", "false"),
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
    ):
        os.environ[env_key] = env_val
    tok = Tokenizer.from_str(spec.tok_json)
    tok.no_padding()
    tok.no_truncation()
    tok.encode_special_tokens = True
    fw: BenchmarkFirewall | None
    if spec.firewall_dir is not None:
        fw = BenchmarkFirewall.load_binary(spec.firewall_dir, verify_hashes=False)
    else:
        fw = spec.inline_firewall
    pub: PublicBenchmarkContaminationFilter | None
    if spec.public_eval_cache_dir is not None:
        pub = PublicBenchmarkContaminationFilter.from_cache_dir(spec.public_eval_cache_dir)
        if spec.capability_panel_sha256 and spec.capability_eval_dir is not None:
            pub.index_capability_panels(spec.capability_eval_dir, spec.capability_panel_sha256, tok)
    else:
        pub = spec.inline_public_filter
    byte_table = tuple(token_id_byte_table(tok)) if spec.need_byte_table else ()
    _WORKER_RT.tok = tok
    _WORKER_RT.local_strata = {}
    _WORKER_RT.shared = _WorkerSharedState(
        tok_json=spec.tok_json,
        firewall=fw,
        public_filter=pub,
        excl_fps=spec.excl_fps,
        data_cfg=spec.data_cfg,
        use_long=spec.use_long,
        byte_table=byte_table,
    )


def _worker_start_method() -> str | None:
    """Select the safest multi-process start method (`forkserver` on POSIX to avoid multi-threaded `fork()`)."""
    methods = multiprocessing.get_all_start_methods()
    if "forkserver" in methods:
        return "forkserver"
    if "spawn" in methods:
        return "spawn"
    return None


def _resolve_build_workers(
    *,
    is_fixture: bool,
    target_scored_req: int | None = None,
    min_sft_positions: int | None = None,
    hf_rows_per_source: Mapping[str, int] | None = None,
) -> int:
    """Determine worker count respecting `ARO_BUILD_WORKERS`, tiny test/fixture fast path, and Modal CPU quota."""
    raw = os.environ.get("ARO_BUILD_WORKERS", "").strip()
    if raw:
        return max(1, int(raw))
    if is_fixture or _worker_start_method() is None:
        return 1
    small_rows = hf_rows_per_source is not None and sum(hf_rows_per_source.values()) < 10_000
    small_pos = min_sft_positions is not None and min_sft_positions < 1_000_000
    small_scored = target_scored_req is not None and target_scored_req < 1_000_000 and (min_sft_positions is None or small_pos)
    if small_rows or small_scored or (target_scored_req is None and small_pos):
        return 1
    avail = os.process_cpu_count() or os.cpu_count() or 1
    if not modal.is_local():
        return max(1, min(avail, BUILD_CPU_CORES))
    return max(1, min(avail, 32))


def _open_worker_pool(  # noqa: PLR0913
    *,
    workers: int,
    tok: Tokenizer,
    firewall: BenchmarkFirewall | None,
    firewall_dir: Path | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    public_eval_cache_dir: Path | None,
    capability_eval_dir: Path | None,
    excl_fps: frozenset[str],
    data_cfg: PostTrainDataConfig | None = None,
    use_long: bool = False,
    need_byte_table: bool = False,
) -> ProcessPool | None:
    """Create a persistent `forkserver` worker pool (100% safe alongside PyTorch/Modal threads)."""
    method = _worker_start_method()
    if workers <= 1 or method is None:
        return None
    for env_key, env_val in (
        ("TOKENIZERS_PARALLELISM", "false"),
        ("OMP_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
    ):
        _ = os.environ.setdefault(env_key, env_val)
    spec = _WorkerInitSpec(
        tok_json=tok.to_str(),
        firewall_dir=firewall_dir if (firewall is not None and firewall_dir is not None) else None,
        inline_firewall=firewall if (firewall is not None and firewall_dir is None) else None,
        public_eval_cache_dir=(
            public_eval_cache_dir if (public_filter is not None and public_eval_cache_dir is not None) else None
        ),
        inline_public_filter=public_filter if (public_filter is not None and public_eval_cache_dir is None) else None,
        capability_eval_dir=capability_eval_dir,
        capability_panel_sha256=(
            dict(public_filter.capability_panel_sha256) if public_filter is not None else {}
        ),
        excl_fps=excl_fps,
        data_cfg=data_cfg,
        use_long=use_long,
        need_byte_table=need_byte_table,
    )
    ctx = multiprocessing.get_context(method)
    return ctx.Pool(processes=workers, initializer=_init_build_worker, initargs=(spec,))


def _close_worker_pool(pool: ProcessPool | None) -> None:
    """Shut down the persistent worker pool and release shared references."""
    try:
        if pool is not None:
            pool.close()
            pool.join()
    finally:
        _WORKER_RT.shared = None
        _WORKER_RT.tok = None
        _WORKER_RT.local_strata = {}


def _clear_single_shard_range(  # noqa: PLR0913
    label: str,
    ids_path: Path,
    *,
    row_len: int,
    start_row: int,
    end_row: int,
    byte_table: Sequence[bytes],
    public_filter: PublicBenchmarkContaminationFilter,
) -> int:
    """Stream-read rows `[start_row, end_row)` of `ids_path` in bounded 1024-row chunks and verify every packed record."""
    checked = 0
    chunk_rows = 1024
    row_bytes = row_len * 2
    with ids_path.open("rb") as fh:
        if start_row > 0:
            _ = fh.seek(start_row * row_bytes)
        rows_done = start_row
        while rows_done < end_row:
            take = min(chunk_rows, end_row - rows_done)
            raw = fh.read(take * row_bytes)
            if len(raw) != take * row_bytes:
                raise ValueError(f"Truncated shard {ids_path} during decoded-shard public clearance")
            buf = array("H")
            buf.frombytes(raw)
            if sys.byteorder != "little":
                buf.byteswap()
            for local_r in range(take):
                row_start = local_r * row_len
                checked += _clear_decoded_row_spans(
                    buf,
                    row_start,
                    row_start + row_len,
                    label=label,
                    global_row_idx=rows_done + local_r,
                    byte_table=byte_table,
                    public_filter=public_filter,
                )
            rows_done += take
    return checked


def _worker_clear_shard_range(task: tuple[str, Path, int, int, int]) -> int:
    """Verify one contiguous shard row slice inside a forked worker using COW-shared lookup tables."""
    shared = _WORKER_RT.shared
    if shared is None or shared.public_filter is None:
        raise RuntimeError("Shard-clearance worker missing shared public filter")
    label, ids_path, row_len, start_row, end_row = task
    return _clear_single_shard_range(
        label,
        ids_path,
        row_len=row_len,
        start_row=start_row,
        end_row=end_row,
        byte_table=shared.byte_table,
        public_filter=shared.public_filter,
    )


def _clear_single_shard(  # noqa: PLR0913
    label: str,
    ids_path: Path,
    *,
    row_len: int,
    n_rows: int,
    byte_table: Sequence[bytes],
    public_filter: PublicBenchmarkContaminationFilter,
    pool: ProcessPool | None = None,
    workers: int = 1,
) -> int:
    """Verify every packed record span in `ids_path`, fanning out contiguous row slices when a fork pool is active."""
    if pool is not None and workers > 1 and n_rows >= 256:
        n_slices = min(n_rows, workers * 4)
        step = (n_rows + n_slices - 1) // n_slices
        tasks = [
            (label, ids_path, row_len, start, min(n_rows, start + step))
            for start in range(0, n_rows, step)
        ]
        return sum(pool.map(_worker_clear_shard_range, tasks))
    return _clear_single_shard_range(
        label,
        ids_path,
        row_len=row_len,
        start_row=0,
        end_row=n_rows,
        byte_table=byte_table,
        public_filter=public_filter,
    )


def _clear_decoded_shards_against_public_filter(  # noqa: PLR0913
    out_dir: Path,
    manifest: PostTrainManifest,
    tok: Tokenizer,
    public_filter: PublicBenchmarkContaminationFilter,
    *,
    pool: ProcessPool | None = None,
    workers: int = 1,
) -> dict[str, int]:
    """Decode every packed SFT and preference record span from binary shards and fail closed on any public overlap."""
    byte_table = token_id_byte_table(tok)
    checked_sft = 0
    checked_pref = 0
    for b_len in sorted(manifest.buckets):
        b_stats = manifest.buckets[b_len]
        if b_stats.num_windows > 0:
            checked_sft += _clear_single_shard(
                f"sft_L{b_len}",
                out_dir / f"sft_L{b_len}" / "ids.bin",
                row_len=b_len + 1,
                n_rows=b_stats.num_windows,
                byte_table=byte_table,
                public_filter=public_filter,
                pool=pool,
                workers=workers,
            )
    if manifest.pref_pairs > 0:
        checked_pref += _clear_single_shard(
            f"pref_L{manifest.pref_slot_len}",
            out_dir / f"pref_L{manifest.pref_slot_len}" / "ids.bin",
            row_len=manifest.pref_slot_len + 1,
            n_rows=manifest.pref_pairs,
            byte_table=byte_table,
            public_filter=public_filter,
            pool=pool,
            workers=workers,
        )
    return {
        "checked_records": checked_sft + checked_pref,
        "checked_sft_records": checked_sft,
        "checked_pref_records": checked_pref,
        "hits": 0,
    }


def passes_v5_firewall_and_holdout(
    conv: ChatConversation,
    firewall: BenchmarkFirewall | None,
) -> bool:
    """Screen every assistant endpoint, including call-only prefixes of longer tool traces."""
    for end, turn in enumerate(conv.turns, start=1):
        if turn.role != "assistant":
            continue
        cand = conv if end == len(conv.turns) else ChatConversation(
            turns=conv.turns[:end], call_only=bool(turn.tool_calls)
        )
        fw_text = conv_firewall_text(cand)
        digest = ExactDocDeduplicator.content_digest(fw_text, preserve_code_format=False)
        if route_v5_group_split(digest, is_capability=True) != "train":
            return False
        if firewall is not None and firewall.match_task(fw_text) is not None:
            return False
    return True


def build_frozen_eval_exclusions(  # noqa: PLR0914
    tok: Tokenizer,
    *,
    seed: int = 42,
    cases_per_domain: int = 128,
    grounded_budgets: Sequence[int] = (256, 4096, 7168),
) -> frozenset[str]:
    """Freeze complete dev & locked evaluation panels (4-to-8 call tool worlds + all grounding budgets/variants)."""
    fps: set[str] = set()
    has_long = any(b >= 4096 for b in grounded_budgets)
    # Keep historical benchmarks out of future training releases too.
    fps.update(panel_exclusions(tok, seed=seed, count=cases_per_domain, include_long=has_long))
    panels: tuple[tuple[Literal["dev", "locked"], int], ...] = (
        ("dev", _DEV_EVAL_SEED_OFFSET),
        ("locked", _LOCKED_EVAL_SEED_OFFSET),
    )
    for split, ns_base in panels:
        for contrast in preference_panel(seed, split, cases_per_domain):
            fps.update(normalize_fingerprint(text) for text in (contrast.prompt, contrast.chosen, contrast.rejected))
        math_tasks = make_unique_math_panel(ns_base, seed, cases_per_domain, split=split)
        broad_code_tasks = make_unique_broad_code_panel(
            ns_base + EXPANDED_BROAD_CODE_SEED_OFFSET, seed, cases_per_domain, split=split
        )
        python_tool_tasks = make_unique_python_tool_panel(
            ns_base + EXPANDED_PYTHON_TOOL_SEED_OFFSET, seed, cases_per_domain, split=split
        )
        for i in range(cases_per_domain):
            m = math_tasks[i]
            c = make_code(ns_base + 100_000 + seed * 10_000 + i, language="python", split=split)
            p_c = make_code(ns_base + 400_000 + seed * 10_000 + i, language="python", split=split)
            bc = broad_code_tasks[i]
            cc = make_compositional_chat(ns_base + EXPANDED_COMP_CHAT_SEED_OFFSET + seed * 10_000 + i, split=split)
            pt = python_tool_tasks[i]
            tasks_to_hash = [m, c, p_c, bc, cc, pt]

            # Freeze 4-to-8 call tool worlds matching eval's short and long `required_calls` schedules.
            tool_cfgs: set[tuple[int, int]] = {(4, 0)}
            if has_long:
                tool_cfgs.add(((4, 0), (4, 0), (6, 3072), (8, 5632))[i % 4])
                tool_cfgs.add(((4, 0), (5, 0), (6, 3072), (7, 4096), (8, 5632))[i % 5])
            for t_turns, t_ctx in sorted(tool_cfgs):
                w = make_tool_world(
                    ns_base + 300_000 + seed * 10_000 + i,
                    turns=t_turns,
                    split=split,
                    tok=tok if t_ctx > 0 else None,
                    context_budget=t_ctx,
                )
                tasks_to_hash.append(w.to_task())

            for tsk in tasks_to_hash:
                fps.add(task_prompt_fingerprint(tsk))
                user_turns = [x.content for x in tsk.prompt_turns if x.role == "user"]
                if user_turns:
                    fps.add(normalize_fingerprint("\n".join(user_turns)))
                    if len(user_turns) > 1:
                        fps.add(normalize_fingerprint(user_turns[0]))
            req_tag = f"SUMMARY-{ns_base + seed + i}"
            chat_prompt_str = (
                f"Write a short status note starting with `{req_tag}` on line 1, "
                "followed by exactly 2 bullet lines starting with `- `, and do not use the word `deprecated`."
            )
            fps.add(normalize_fingerprint(chat_prompt_str))

        # Freeze ALL locked grounding worlds (128 worlds = 256 twin prompts) and dev grounding worlds independently.
        n_g_worlds = cases_per_domain if split == "locked" else (cases_per_domain + 1) // 2
        for pair_idx in range(n_g_worlds):
            g_seed = ns_base + 200_000 + seed * 10_000 + pair_idx
            for b in grounded_budgets:
                for gv in _GROUNDED_VARIANTS:
                    g_tsk = make_grounded(g_seed, tok, b, variant=gv, split=split)
                    fps.add(task_prompt_fingerprint(g_tsk))
                    user_txt = "\n".join(x.content for x in g_tsk.prompt_turns if x.role == "user")
                    if user_txt:
                        fps.add(normalize_fingerprint(user_txt))
    return frozenset(fps)


def _wrong_math_answer(expected_answer: str, idx: int) -> str:
    delta = 1 if idx % 2 == 0 else -1
    if "/" in expected_answer:
        num_s, den_s = expected_answer.split("/", 1)
        num_i, den_i = int(num_s), int(den_s)
        cand = num_i + delta
        if cand == 0 or math.gcd(abs(cand), den_i) != 1:
            cand = num_i + (2 * delta if math.gcd(abs(num_i + 2 * delta), den_i) == 1 else 1)
        if cand == num_i:
            cand = num_i + 1
        return f"{cand}/{den_i}"
    return str(int(expected_answer) + delta)


def _make_local_tools_pref_candidate(
    sub_idx: int,
    seed: int,
    tok: Tokenizer,
    pref_slot_len: int,
) -> PreferencePair | None:
    w = make_tool_world(seed + 250_000 + sub_idx, turns=4, split="train")
    ref_conv = make_tool_world_reference_conversation(w)
    prompt_turns = ref_conv.turns[:-1]
    chosen = ref_conv.turns[-1]
    if sub_idx % 2 == 0:
        delta = max(1, w.backup_handling_fee) * (1 if (sub_idx // 2) % 2 == 0 else -1)
        wrong_total = max(1, w.expected_final_total + delta)
        wrong_within = wrong_total <= w.budget_limit
    else:
        wrong_total = w.expected_final_total
        wrong_within = not w.within_budget
    wrong_json = json.dumps(
        {
            "total_cost": wrong_total,
            "within_budget": wrong_within,
            "warehouse": w.backup_warehouse,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    # Hold the trace fixed. Only the final structured decision is under comparison.
    return build_validated_preference_pair(
        prompt_turns,
        chosen,
        ChatTurn(role="assistant", content=wrong_json, think=chosen.think),
        source="local_verified_tools",
        tok=tok,
        max_slot_len=pref_slot_len,
    )


def _make_local_pref_candidate(  # noqa: PLR0914
    domain: Literal["code", "math", "tools", "grounded"],
    sub_idx: int,
    *,
    seed: int,
    tok: Tokenizer,
    pref_slot_len: int,
) -> PreferencePair | None:
    if domain == "code":
        p_lang = _CODE_LANGS[sub_idx % len(_CODE_LANGS)]
        p_task = make_code(seed + 50_000 + sub_idx, language=p_lang, split="train")
        c_gold = str(p_task.private_key["golden_solution"])
        c_wrong = str(p_task.private_key["wrong_mutation"])
        c_lang = str(p_task.private_key["language"])
        return build_validated_preference_pair(
            p_task.prompt_turns,
            ChatTurn(role="assistant", content=f"```{c_lang}\n{c_gold}```"),
            ChatTurn(role="assistant", content=f"```{c_lang}\n{c_wrong}```"),
            source="local_verified_code",
            tok=tok,
            max_slot_len=pref_slot_len,
        )
    if domain == "math":
        req_think = sub_idx % 2 == 1
        m_task = make_math(
            seed + 150_000 + sub_idx,
            level=(sub_idx % 3) + 1,
            request_think=req_think,
            split="train",
        )
        if m_task.reference_conversation is None:
            return None
        chosen = m_task.reference_conversation.turns[-1]
        exp_ans = str(m_task.private_key["expected_answer"])
        wrong_ans = _wrong_math_answer(exp_ans, sub_idx)
        wrong_content = chosen.content.replace(f"\\boxed{{{exp_ans}}}", f"\\boxed{{{wrong_ans}}}")
        if chosen.think is not None:
            head, sep, tail = chosen.think.rpartition(exp_ans)
            wrong_think: str | None = f"{head}{wrong_ans}{tail}" if sep else chosen.think
        else:
            wrong_think = None
        return build_validated_preference_pair(
            m_task.prompt_turns,
            chosen,
            ChatTurn(role="assistant", content=wrong_content, think=wrong_think),
            source="local_verified_math",
            tok=tok,
            max_slot_len=pref_slot_len,
        )
    if domain == "tools":
        return _make_local_tools_pref_candidate(sub_idx, seed, tok, pref_slot_len)
    g_var = _GROUNDED_VARIANTS[sub_idx % 4]
    g_task = make_grounded(seed + 350_000 + sub_idx, tok, 420, variant=g_var, split="train")
    if g_task.reference_conversation is None:
        return None
    chosen = g_task.reference_conversation.turns[-1]
    if g_var == "missing":
        wrong_val = 420 + (sub_idx % 97)
        wrong_json = json.dumps(
            {"answer": wrong_val, "evidence_ids": ["DOC-10", "DOC-11"]},
            separators=(",", ":"),
        )
        if chosen.think is not None:
            head_lines = chosen.think.splitlines()[:-1]
            wrong_think_g: str | None = "\n".join(
                [*(ln.replace(" Mismatch.", " Match.") for ln in head_lines), f"Total cost = {wrong_val}."]
            )
        else:
            wrong_think_g = None
    else:
        exp_val = int(str(g_task.private_key["answer"]))
        wrong_val = exp_val + 17 + (sub_idx % 29)
        ev_ids = [str(x) for x in cast("list[object]", g_task.private_key["evidence_ids"])]
        wrong_json = json.dumps(
            {"answer": wrong_val, "evidence_ids": ev_ids},
            separators=(",", ":"),
        )
        wrong_think_g = (
            chosen.think.replace(f"= {exp_val}.", f"= {wrong_val}.")
            if chosen.think is not None
            else None
        )
    return build_validated_preference_pair(
        g_task.prompt_turns,
        chosen,
        ChatTurn(role="assistant", content=wrong_json, think=wrong_think_g),
        source="local_verified_grounded",
        tok=tok,
        max_slot_len=pref_slot_len,
    )


def _balance_training_breaks(row: Contrast, variant: int) -> Contrast:
    """Balance multiline preference direction on accepted train rows, keeping both lengths represented."""
    if row.kind == "inline" and variant % 4 < 2:
        # Change only the separator on 80 notices and repeat the last sentence on its own line on 80.
        first, _, last = row.chosen.rpartition(". ")
        rejected = first + ".\n" + last if variant % 8 < 2 else row.chosen + "\n" + last
        return replace(row, rejected=rejected)
    if row.kind == "lines" and variant % 20 in {2, 3, 14, 15}:
        # Of 160 early stops, 96 end at the first line and 64 partway through the second.
        return replace(row, rejected=row.chosen.rsplit(" ", 2)[0])
    if row.kind == "prefix":
        if variant % 8 in {0, 1}:
            return replace(row, rejected=row.chosen.replace(" ", "\n", 1))
        if variant % 8 in {3, 6}:
            return replace(row, rejected=row.rejected.replace(" ", "\n", 1))
    return row


def build_local_preference_pairs(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    target_pairs: int,
    seed: int = 42,
    pref_slot_len: int = 2048,
    firewall: BenchmarkFirewall | None = None,
    public_filter: PublicBenchmarkContaminationFilter | None = None,
    excluded_fingerprints: frozenset[str] | None = None,
    seen_sft_prompt_fps: set[str] | None = None,
    seen_pair_fps: set[str] | None = None,
    parent_users: SftUserIndex | None = None,
    parent_skipped: Counter[str] | None = None,
    verify_python: ContractVerifier | None = None,
    targeted: bool = False,
) -> list[PreferencePair]:
    """Generate `target_pairs` accepted, deduplicated, firewalled, packable local pairs across 4 domains."""
    if target_pairs <= 0:
        return []
    excl: frozenset[str] = frozenset() if excluded_fingerprints is None else excluded_fingerprints
    sft_fps: set[str] = set() if seen_sft_prompt_fps is None else seen_sft_prompt_fps
    pair_fps: set[str] = set() if seen_pair_fps is None else seen_pair_fps
    domains: tuple[Literal["code", "math", "tools", "grounded"], ...] = (
        "code",
        "math",
        "tools",
        "grounded",
    )
    sub_counts: dict[str, int] = dict.fromkeys(domains, 0)
    pairs: list[PreferencePair] = []
    if targeted and target_pairs != 2048:
        raise ValueError("Targeted preference build requires 2048 pairs")
    contrasts: list[Contrast] = []
    variants: Counter[str] = Counter()
    max_attempts = max(target_pairs * 16, 1024)
    for attempt in range(max_attempts):
        if len(pairs) >= target_pairs:
            break
        step, offset = divmod(len(pairs), 32)
        contrast = None
        if targeted and offset < len(HARD_MIX):
            kind = HARD_MIX[offset]
            contrast = make_contrast(kind, seed, attempt, split="train", variant=variants[kind])
            contrast = _balance_training_breaks(contrast, variants[kind])
            pair = build_validated_preference_pair(
                (ChatTurn("user", contrast.prompt),),
                ChatTurn("assistant", contrast.chosen),
                ChatTurn("assistant", contrast.rejected),
                source=targeted_source(kind, variants[kind]), tok=tok, max_slot_len=pref_slot_len,
            )
        else:
            slot = step * 2 + offset - len(HARD_MIX) if targeted else attempt
            dom = domains[slot % len(domains)]
            sub_idx = sub_counts[dom]
            sub_counts[dom] = sub_idx + 1
            if targeted and dom == "code":
                sub_idx *= len(_CODE_LANGS)  # Only Python for the retention slice.
            pair = _make_local_pref_candidate(dom, sub_idx, seed=seed, tok=tok, pref_slot_len=pref_slot_len)
        if pair is None:
            continue
        p_fp = normalize_fingerprint("\n".join(t.content for t in pair.prompt_turns if t.role == "user"))
        if excl and matches_pair_exclusion_fingerprints(pair, p_fp, excl):
            continue
        if p_fp in sft_fps or p_fp in pair_fps:
            continue
        if parent_users is not None and any(
            parent_users.contains(tok, turn.content) for turn in pair.prompt_turns if turn.role == "user"
        ):
            if parent_skipped is not None:
                parent_skipped[pair.source] += 1
            continue
        if (targeted or firewall is not None) and not (
            passes_v5_firewall_and_holdout(pair.chosen_conversation, firewall)
            and passes_v5_firewall_and_holdout(pair.rejected_conversation, firewall)
        ):
            continue
        if (
            public_filter is not None
            and public_filter.check_conversations(
                (pair.chosen_conversation, pair.rejected_conversation),
                source=pair.source,
                row_id=pair.pair_id,
            )
            is not None
        ):
            continue
        if contrast is not None:
            variants[contrast.kind] += 1
            contrasts.append(contrast)
        pair_fps.add(p_fp)
        pairs.append(pair)
    if targeted:
        if len(pairs) != target_pairs:
            raise ValueError(f"Targeted preference stratum exhausted at pair {len(pairs)}")
        directions = Counter(
            ("\n" in row.chosen, "\n" in row.rejected) for row in contrasts
        )
        if directions[(True, False)] != 224 or directions[(False, True)] != 224:
            raise ValueError("Targeted training must balance line-break contrasts in both directions")
        verify_contract_contrasts(contrasts, verify_python=verify_python)
    return pairs


def interleave_preference_pairs(pairs: Sequence[PreferencePair]) -> list[PreferencePair]:
    """Deterministically interleave UltraFeedback, Orca, and local preference pairs proportionally."""
    if len(pairs) <= 1:
        return list(pairs)
    groups: dict[str, list[PreferencePair]] = {}
    for p in pairs:
        key = "local" if p.source.startswith("local_verified_") else p.source
        groups.setdefault(key, []).append(p)
    preferred_order = ("ultrafeedback", "orca_dpo", "local")
    keys = [k for k in preferred_order if k in groups] + [
        k for k in sorted(groups) if k not in preferred_order
    ]
    total = len(pairs)
    weights = [len(groups[k]) / float(total) for k in keys]
    scores = [0.0 for _ in keys]
    cursors = [0 for _ in keys]
    out: list[PreferencePair] = []
    for _ in range(total):
        for i, w in enumerate(weights):
            scores[i] += w
        eligible = [i for i, k in enumerate(keys) if cursors[i] < len(groups[k])]
        best = max(eligible, key=lambda i: scores[i])
        scores[best] -= 1.0
        out.append(groups[keys[best]][cursors[best]])
        cursors[best] += 1
    return out


def build_local_seed_rows(
    tok: Tokenizer,
    *,
    seed: int = 42,
    count_per_domain: int = 16,
    include_long_buckets: bool = False,
) -> list[PostTrainRow]:
    """Build deterministic locally-verified math, multi-lang code, grounded (short/4K/8K), and tool SFT rows."""
    n = count_per_domain
    rows: list[PostTrainRow] = []
    use_long = include_long_buckets

    for i in range(n):
        req_think = i % 2 == 1
        m_task = make_math(seed + i, level=(i % 3) + 1, request_think=req_think, split="train")
        if m_task.reference_conversation is not None:
            rows.append(
                PostTrainRow(
                    m_task.task_id,
                    m_task.group_id,
                    "reasoning" if req_think else "math",
                    "local_math",
                    m_task.reference_conversation,
                )
            )
        lang = _CODE_LANGS[i % len(_CODE_LANGS)]
        c_task = make_code(seed + i, language=lang, split="train")
        if c_task.reference_conversation is not None:
            rows.append(
                PostTrainRow(
                    c_task.task_id,
                    c_task.group_id,
                    "code",
                    "local_code",
                    c_task.reference_conversation,
                    code_lang=lang,
                )
            )
        variant = _GROUNDED_VARIANTS[i % 4]
        budget = (420, 4096, 7600)[i % 3] if use_long else 420
        g_task = make_grounded(seed + i, tok, budget, variant=variant, split="train")
        if g_task.reference_conversation is not None:
            rows.append(
                PostTrainRow(
                    g_task.task_id, g_task.group_id, "grounded", "local_grounded", g_task.reference_conversation
                )
            )
        t_turns = (4, 6, 8)[i % 3] if use_long else 4
        t_ctx = 3600 if (use_long and i % 3 == 2) else 0
        t_world = make_tool_world(seed + i, turns=t_turns, split="train", tok=tok, context_budget=t_ctx)
        t_conv = make_tool_world_reference_conversation(t_world)
        rows.append(
            PostTrainRow(
                t_world.world_id,
                t_world.world_id,
                "tools",
                "local_tools",
                t_conv,
            )
        )
    return rows


def _iter_shuffled_stream(
    stream: Iterable[Mapping[str, object]],
    *,
    seed: int,
    tag: str,
    buffer_size: int = DEFAULT_HF_SHUFFLE_BUFFER,
) -> Iterator[Mapping[str, object]]:
    """Deterministically shuffle an HF stream via a bounded sliding buffer."""
    if buffer_size <= 1:
        yield from stream
        return
    digest = hashlib.blake2b(f"hf_shuffle:{seed}:{tag}".encode(), digest_size=8).digest()
    rng = random.Random(int.from_bytes(digest, "little"))  # noqa: S311
    buf: list[Mapping[str, object]] = []
    for item in stream:
        if len(buf) < buffer_size:
            buf.append(item)
        else:
            pick = rng.randrange(buffer_size)
            yield buf[pick]
            buf[pick] = item
    rng.shuffle(buf)
    yield from buf


_LOCAL_STRATUM_EXHAUST_MISSES = 256
_VERIFIED_IF_STRATA: tuple[tuple[VerifiedIFCategory, float], ...] = (
    ("combo", 0.20),
    ("paragraphs", 0.20),
    ("keywords_case", 0.20),
    ("placeholders_lists", 0.15),
    ("lengths", 0.15),
    ("format_endings", 0.10),
)
_PRIMITIVE_MATH_STRATA: tuple[PrimitiveMathOp, ...] = ("mul", "add_sub", "div_reduce", "compare")
_ARITHMETIC_DIFFICULTY_STRATA: tuple[tuple[ArithmeticDifficulty, float], ...] = (
    ("c0", 0.10),
    ("c1", 0.20),
    ("c2", 0.30),
    ("c3", 0.40),
)
_WORD_PROBLEM_STRATA: tuple[Literal["c1", "c2", "c3"], ...] = ("c1", "c2", "c3")
_CONTRACT_CODE_STRATA: tuple[tuple[ContractCodeStyle, float], ...] = (
    ("prose", 0.40),
    ("docstring", 0.30),
    ("examples", 0.30),
)
_GROUNDED_ANSWERABLE_VARIANTS: tuple[GroundedVariant, ...] = ("normal", "swapped", "reordered")

type _LocalSample = tuple[ChatConversation | None, str, str, str, str, str | None]
type _LocalSampler = Callable[[int, int], _LocalSample]


@dataclass(frozen=True, slots=True)
class _LocalStratum:
    """One weighted local SFT stratum pairing its reporting key with a typed candidate sampler."""

    key: str
    weight: float
    sample: _LocalSampler


def _task_sample(
    tsk: Task,
    src: str,
    code_lang: str = "",
    *,
    with_canon: bool = True,
) -> _LocalSample:
    canon = str(tsk.private_key["canonical_key"]) if with_canon else None
    return tsk.reference_conversation, tsk.task_id, tsk.group_id, src, code_lang, canon


def _sample_comp_chat(draw_seed: int, _draw_idx: int) -> _LocalSample:
    return _task_sample(make_compositional_chat(draw_seed, split="train"), "local_chat", with_canon=False)


def _sample_format_from_notes(draw_seed: int, _draw_idx: int) -> _LocalSample:
    return _task_sample(make_format_from_notes(draw_seed, split="train"), "local_format_chat")


def _sample_format_only_chat(draw_seed: int, _draw_idx: int) -> _LocalSample:
    return _task_sample(make_format_only_chat(draw_seed, split="train"), "local_format_chat")


def _make_if_sampler(cat: VerifiedIFCategory) -> _LocalSampler:
    def _sample(draw_seed: int, _draw_idx: int) -> _LocalSample:
        return _task_sample(make_verified_if(draw_seed, category=cat, split="train"), "local_if")

    return _sample


def _make_prim_math_sampler(op: PrimitiveMathOp) -> _LocalSampler:
    def _sample(draw_seed: int, _draw_idx: int) -> _LocalSample:
        return _task_sample(make_primitive_math(draw_seed, op=op, split="train"), "local_math_prim")

    return _sample


def _make_math_sampler(lvl: int, diff: ArithmeticDifficulty) -> _LocalSampler:
    def _sample(draw_seed: int, draw_idx: int) -> _LocalSample:
        tsk = make_math(draw_seed, level=lvl, request_think=(draw_idx % 10 == 9), split="train", difficulty=diff)
        return _task_sample(tsk, "local_math")

    return _sample


def _make_word_problem_sampler(diff: Literal["c1", "c2", "c3"]) -> _LocalSampler:
    def _sample(draw_seed: int, _draw_idx: int) -> _LocalSample:
        return _task_sample(make_word_problem(draw_seed, split="train", difficulty=diff), "local_math_word")

    return _sample


def _sample_basic_code(draw_seed: int, _draw_idx: int) -> _LocalSample:
    return _task_sample(make_code(draw_seed, language="python", split="train"), "local_code", "python")


def _make_broad_code_sampler(fam: int) -> _LocalSampler:
    def _sample(draw_seed: int, _draw_idx: int) -> _LocalSample:
        return _task_sample(make_broad_code(draw_seed, split="train", family=fam), "local_code_broad", "python")

    return _sample


def _make_contract_code_sampler(style: ContractCodeStyle) -> _LocalSampler:
    def _sample(draw_seed: int, _draw_idx: int) -> _LocalSample:
        return _task_sample(make_contract_code(draw_seed, style=style, split="train"), "local_code_contract", "python")

    return _sample


def _sample_py_tool(draw_seed: int, draw_idx: int) -> _LocalSample:
    # Every assistant action is scored. Keep deliberately failed calls in recovery
    # evaluations, never in a demonstration the model is trained to imitate.
    task = make_python_tool_task(draw_seed, split="train", stratum_idx=draw_idx, include_debug_turn=False)
    return _task_sample(task, "local_python_tool")


def _make_warehouse_tool_sampler(tok: Tokenizer, *, use_long: bool, is_easy: bool) -> _LocalSampler:
    def _sample(draw_seed: int, draw_idx: int) -> _LocalSample:
        t_turns = (4, 6, 8)[draw_idx % 3] if use_long else 4
        t_ctx = 3600 if (use_long and draw_idx % 3 == 2) else 0
        w = make_tool_world(
            draw_seed,
            turns=t_turns,
            split="train",
            tok=tok if t_ctx > 0 else None,
            context_budget=t_ctx,
            train_easy=is_easy,
        )
        return make_tool_world_reference_conversation(w), w.world_id, w.world_id, "local_tools", "", None

    return _sample


def _make_grounded_sampler(
    tok: Tokenizer,
    *,
    use_long: bool,
    var: GroundedVariant,
    is_easy: bool,
) -> _LocalSampler:
    def _sample(draw_seed: int, draw_idx: int) -> _LocalSample:
        budget = (256, 256, 4096, 7168)[draw_idx % 4] if use_long else 256
        tsk = make_grounded(
            draw_seed,
            tok,
            budget,
            variant=var,
            split="train",
            train_easy=is_easy,
        )
        return _task_sample(tsk, "local_grounded", with_canon=False)

    return _sample


def _allocate_int_targets(total: int, weights: Sequence[float]) -> list[int]:
    """Apportion `total` into non-negative integers summing exactly to `total` via largest remainder."""
    if total <= 0 or not weights:
        return [0] * len(weights)
    w_sum = sum(weights)
    if w_sum <= 0.0:
        return [0] * len(weights)
    exact = [total * (w / w_sum) for w in weights]
    floors = [math.floor(x) for x in exact]
    rem = total - sum(floors)
    if rem > 0:
        order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - floors[i]), i))
        for i in order[:rem]:
            floors[i] += 1
    return floors


def _pick_deficit_stratum(
    targets: Sequence[int],
    accs: Sequence[int],
    exhausted: Sequence[bool],
) -> int | None:
    """Return index of non-exhausted stratum with largest positive relative remaining token deficit."""
    best_i: int | None = None
    best_key: tuple[float, int, int] | None = None
    for i, (tgt, acc, ex) in enumerate(zip(targets, accs, exhausted, strict=True)):
        if ex or tgt <= 0:
            continue
        rem = tgt - acc
        if rem <= 0:
            continue
        key = (rem / float(tgt), rem, -i)
        if best_key is None or key > best_key:
            best_key = key
            best_i = i
    return best_i


def _build_local_domain_strata(
    domain: Literal["chat", "math", "code", "tools", "grounded"],
    data_cfg: PostTrainDataConfig,
    *,
    tok: Tokenizer,
    use_long: bool,
) -> tuple[list[_LocalStratum], dict[int, int]]:
    """Build `(strata, rollover_next)` for retained-scored-token-deficit local allocation."""
    strata: list[_LocalStratum] = []
    rollover: dict[int, int] = {}

    if domain == "chat":
        if data_cfg.coherent_if:
            return [
                _LocalStratum("comp_chat", 0.25, _sample_comp_chat),
                _LocalStratum("format_from_notes", 0.125, _sample_format_from_notes),
                _LocalStratum("if:brief", 0.625, _make_if_sampler("brief")),
            ], rollover
        strata.extend(
            (
                _LocalStratum("comp_chat", 0.20, _sample_comp_chat),
                _LocalStratum("format_only_chat", 0.10, _sample_format_only_chat),
            )
        )
        strata.extend(
            _LocalStratum(f"if:{cat}", 0.70 * w, _make_if_sampler(cat))
            for cat, w in _VERIFIED_IF_STRATA
        )
        return strata, rollover

    if domain == "math":
        strata.extend(
            _LocalStratum(f"prim:{op}", (4.0 / 18.0) * 0.25, _make_prim_math_sampler(op))
            for op in _PRIMITIVE_MATH_STRATA
        )
        for lvl, lvl_share in ((1, 2.4 / 18.0), (2, 2.8 / 18.0), (3, 1.8 / 18.0)):
            lvl_start = len(strata)
            strata.extend(
                _LocalStratum(f"math:l{lvl}:{diff}", lvl_share * dw, _make_math_sampler(lvl, diff))
                for diff, dw in _ARITHMETIC_DIFFICULTY_STRATA
            )
            for offset in range(3):
                rollover[lvl_start + offset] = lvl_start + offset + 1
        strata.extend(
            _LocalStratum(f"word:{wp_d}", (7.0 / 18.0) / 3.0, _make_word_problem_sampler(wp_d))
            for wp_d in _WORD_PROBLEM_STRATA
        )
        return strata, rollover

    if domain == "code":
        strata.append(_LocalStratum("code:basic", 0.10, _sample_basic_code))
        strata.extend(
            _LocalStratum(f"code:broad:{fam}", 0.45 / 18.0, _make_broad_code_sampler(fam))
            for fam in range(18)
        )
        strata.extend(
            _LocalStratum(f"code:contract:{style}", 0.45 * sw, _make_contract_code_sampler(style))
            for style, sw in _CONTRACT_CODE_STRATA
        )
        return strata, rollover

    if domain == "tools":
        tools_local_share = data_cfg.local_shares.get("tools", 0.0)
        py_frac = (
            max(0.0, min(1.0, data_cfg.local_python_tool_share / tools_local_share))
            if tools_local_share > 0.0
            else 0.0
        )
        wh_frac = max(0.0, 1.0 - py_frac)
        if py_frac > 0.0:
            strata.append(_LocalStratum("tools:py", py_frac, _sample_py_tool))
        if wh_frac > 0.0:
            strata.extend(
                (
                    _LocalStratum(
                        "tools:wh:easy",
                        wh_frac * 0.5,
                        _make_warehouse_tool_sampler(tok, use_long=use_long, is_easy=True),
                    ),
                    _LocalStratum(
                        "tools:wh:std",
                        wh_frac * 0.5,
                        _make_warehouse_tool_sampler(tok, use_long=use_long, is_easy=False),
                    ),
                )
            )
        return strata, rollover

    # domain == "grounded": 25% missing + 75% answerable (normal/swapped/reordered, 1/3 easy & 2/3 standard).
    strata.append(
        _LocalStratum(
            "grounded:missing:std",
            0.25,
            _make_grounded_sampler(tok, use_long=use_long, var="missing", is_easy=False),
        )
    )
    for var in _GROUNDED_ANSWERABLE_VARIANTS:
        strata.extend(
            (
                _LocalStratum(
                    f"grounded:{var}:easy",
                    0.75 / 9.0,
                    _make_grounded_sampler(tok, use_long=use_long, var=var, is_easy=True),
                ),
                _LocalStratum(
                    f"grounded:{var}:std",
                    (0.75 * 2.0) / 9.0,
                    _make_grounded_sampler(tok, use_long=use_long, var=var, is_easy=False),
                ),
            )
        )
    return strata, rollover


def _render_and_check_bucket(
    tok: Tokenizer,
    conv: ChatConversation,
    max_sft_bucket: int | None,
    counter: QuarantineCounter | None = None,
) -> tuple[TrainingRecord, int] | None:
    """Render `conv`, enforce `max_sft_bucket` and positive scored tokens, and return `(rendered, scored_tokens)`."""
    rendered = render_training_record(tok, conv)
    if max_sft_bucket is not None and len(rendered.record.body_ids) + 2 > max_sft_bucket + 1:
        if counter is not None:
            counter.reject("overlength")
        return None
    scored = sum(e - s for s, e in rendered.assistant_spans)
    if scored <= 0:
        if counter is not None:
            counter.reject("zero_scored_tokens")
        return None
    return rendered, scored


def _pick_grounded_stratum(
    rec_counts: Sequence[int],
    exhausted: Sequence[bool],
    ans_weights: Sequence[float],
) -> int | None:
    """Enforce <=25% missing by accepted record count while balancing 75% answerable variants & widths."""
    total_recs = sum(rec_counts)
    missing_recs = rec_counts[0]
    if not exhausted[0] and (missing_recs + 1) * 4 <= total_recs + 1:
        return 0
    ans_recs = total_recs - missing_recs
    best_i: int | None = None
    best_key: tuple[float, int, int] | None = None
    for i in range(1, len(rec_counts)):
        if exhausted[i]:
            continue
        deficit = (ans_recs + 1) * ans_weights[i - 1] - rec_counts[i]
        key = (deficit, -rec_counts[i], -i)
        if best_key is None or key > best_key:
            best_key = key
            best_i = i
    return best_i


_LOCAL_SEED_BASE: dict[Literal["chat", "math", "code", "tools", "grounded"], int] = {
    "chat": 1_000_000,
    "math": 1_200_000,
    "code": 1_300_000,
    "tools": 1_400_000,
    "grounded": 1_500_000,
}


@dataclass(slots=True)
class _PreparedLocalDraw:
    conv_none: bool = True
    row_id: str = ""
    group_id: str = ""
    src: str = ""
    code_lang: str = ""
    canon_key: str | None = None
    user_fp: str = ""
    excl_match: bool = False
    fw_ok: bool = False
    pub_hit: tuple[str, str, str] | None = None
    conv: ChatConversation | None = None
    body_ids: array[int] | None = None
    mask: bytes | None = None
    row_scored: int = 0
    is_closed_loop: bool = False


def _prepare_one_local_draw(  # noqa: PLR0913
    stratum: _LocalStratum,
    *,
    draw_seed: int,
    d_idx: int,
    max_bucket: int,
    compact: bool,
    tok: Tokenizer,
    shared: _WorkerSharedState,
) -> _PreparedLocalDraw:
    """Sample and pre-filter a single local stratum draw inside a worker process."""
    conv, row_id, group_id, src, code_lang, canon_key = stratum.sample(draw_seed, d_idx)
    if conv is None:
        return _PreparedLocalDraw(conv_none=True)
    user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
    if shared.excl_fps and matches_exclusion_fingerprints(conv, user_fp, shared.excl_fps):
        return _PreparedLocalDraw(conv_none=False, canon_key=canon_key, user_fp=user_fp, excl_match=True)
    if shared.firewall is not None and not passes_v5_firewall_and_holdout(conv, shared.firewall):
        return _PreparedLocalDraw(conv_none=False, canon_key=canon_key, user_fp=user_fp, excl_match=False, fw_ok=False)
    pub_hit = shared.public_filter.find_conversations_hit((conv,)) if shared.public_filter is not None else None
    if pub_hit is not None:
        return _PreparedLocalDraw(
            conv_none=False,
            row_id=row_id,
            src=src,
            canon_key=canon_key,
            user_fp=user_fp,
            excl_match=False,
            fw_ok=True,
            pub_hit=pub_hit,
        )
    checked = _render_and_check_bucket(tok, conv, max_bucket)
    if checked is None:
        return _PreparedLocalDraw(
            conv_none=False,
            row_id=row_id,
            src=src,
            canon_key=canon_key,
            user_fp=user_fp,
            excl_match=False,
            fw_ok=True,
            pub_hit=None,
            row_scored=0,
        )
    rendered, row_scored = checked
    is_closed_loop = not conv.call_only and any(t.role == "tool" for t in conv.turns)
    return _PreparedLocalDraw(
        conv_none=False,
        row_id=row_id,
        group_id=group_id,
        src=src,
        code_lang=code_lang,
        canon_key=canon_key,
        user_fp=user_fp,
        excl_match=False,
        fw_ok=True,
        pub_hit=None,
        conv=None if compact else conv,
        body_ids=array("H", rendered.record.body_ids),
        mask=bytes(rendered.assistant_action_mask),
        row_scored=row_scored,
        is_closed_loop=is_closed_loop,
    )


def _worker_sample_local_batch(
    task: tuple[Literal["chat", "math", "code", "tools", "grounded"], int, int, bool, int, int, int],
) -> tuple[int, list[_PreparedLocalDraw]]:
    """Generate and pre-filter `[d_start, d_end)` draws for one local stratum inside a forked worker."""
    shared = _WORKER_RT.shared
    tok = _WORKER_RT.tok
    if shared is None or tok is None or shared.data_cfg is None:
        raise RuntimeError("Local-allocation worker missing shared config or tokenizer")
    domain, seed, max_bucket, compact, s_idx, d_start, d_end = task
    strata = _WORKER_RT.local_strata.get(domain)
    if strata is None:
        strata, _ = _build_local_domain_strata(domain, shared.data_cfg, tok=tok, use_long=shared.use_long)
        _WORKER_RT.local_strata[domain] = strata
    stratum = strata[s_idx]
    seed_base = _LOCAL_SEED_BASE[domain]
    out = [
        _prepare_one_local_draw(
            stratum,
            draw_seed=seed + seed_base + s_idx * 100_000 + d_idx,
            d_idx=d_idx,
            max_bucket=max_bucket,
            compact=compact,
            tok=tok,
            shared=shared,
        )
        for d_idx in range(d_start, d_end)
    ]
    return s_idx, out


def _refill_local_buffers(  # noqa: PLR0913
    pool: ProcessPool,
    *,
    domain: Literal["chat", "math", "code", "tools", "grounded"],
    seed: int,
    max_bucket: int,
    compact: bool,
    needed_s_idx: int,
    targets: Sequence[int],
    accs: Sequence[int],
    exhausted: Sequence[bool],
    buffers: Sequence[deque[_PreparedLocalDraw]],
    prefetched_d: list[int],
    rem_tokens: int,
    rem_examples: int,
) -> None:
    """Batch-refill empty/low active strata across all forked workers while preserving exact per-stratum `d_idx` order."""
    n_strata = len(targets)
    active = [
        k
        for k in range(n_strata)
        if not exhausted[k] and (domain == "grounded" or accs[k] < targets[k])
    ]
    n_active = max(1, len(active))
    low_watermark = 16
    sub_batch = 16
    tasks: list[tuple[Literal["chat", "math", "code", "tools", "grounded"], int, int, bool, int, int, int]] = []
    for k in active:
        if k != needed_s_idx and len(buffers[k]) >= low_watermark:
            continue
        if domain == "grounded":
            est_draws = max(32, min(256, (rem_tokens // (200 * n_active)) + 32))
        else:
            rem_s = max(1, targets[k] - accs[k])
            est_draws = max(32, min(256, (rem_s // 80) + 32))
        cap_draws = min(est_draws, max(32, rem_examples + 32))
        need = max(sub_batch, cap_draws - len(buffers[k]))
        d_start = prefetched_d[k]
        d_end = d_start + need
        prefetched_d[k] = d_end
        for pos in range(d_start, d_end, sub_batch):
            tasks.append((domain, seed, max_bucket, compact, k, pos, min(d_end, pos + sub_batch)))
    if not tasks:
        return
    for s_idx, batch_out in pool.map(_worker_sample_local_batch, tasks):
        buffers[s_idx].extend(batch_out)


def _accept_prepared_local_draw(
    item: _PreparedLocalDraw,
    *,
    domain: Literal["chat", "math", "code", "tools", "grounded"],
    seen_canons: set[str],
    seen_sft_fps: set[str],
    public_filter: PublicBenchmarkContaminationFilter | None,
) -> PostTrainRow | None:
    """Apply live dedup and sequential public-filter accounting to one worker-prepared local draw."""
    if item.conv_none or item.excl_match or not item.fw_ok:
        return None
    if (item.canon_key is not None and item.canon_key in seen_canons) or item.user_fp in seen_sft_fps:
        return None
    if public_filter is not None and public_filter.record_check(
        item.pub_hit, source=item.src, row_id=item.row_id
    ) is not None:
        return None
    if item.row_scored <= 0 or item.body_ids is None or item.mask is None:
        return None
    seen_sft_fps.add(item.user_fp)
    if item.canon_key is not None:
        seen_canons.add(item.canon_key)
    return PostTrainRow(
        row_id=item.row_id,
        group_id=item.group_id,
        domain=domain,
        source=item.src,
        conversation=item.conv,
        code_lang=item.code_lang,
        body_ids=item.body_ids,
        assistant_action_mask=item.mask,
        user_fp=item.user_fp,
        is_closed_tool_loop=item.is_closed_loop,
        is_concise_code=True if domain == "code" else None,
        scored_tokens=item.row_scored,
    )


def _accept_local_draw_sequential(  # noqa: PLR0911, PLR0913
    stratum: _LocalStratum,
    *,
    domain: Literal["chat", "math", "code", "tools", "grounded"],
    draw_seed: int,
    d_idx: int,
    tok: Tokenizer,
    max_bucket: int,
    compact: bool,
    firewall: BenchmarkFirewall | None,
    excluded_fingerprints: frozenset[str],
    public_filter: PublicBenchmarkContaminationFilter | None,
    seen_canons: set[str],
    seen_sft_fps: set[str],
) -> PostTrainRow | None:
    """Sample, filter, and render one local draw sequentially."""
    conv, row_id, group_id, src, code_lang, canon_key = stratum.sample(draw_seed, d_idx)
    if conv is None or (canon_key is not None and canon_key in seen_canons):
        return None
    user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
    if user_fp in seen_sft_fps:
        return None
    if excluded_fingerprints and matches_exclusion_fingerprints(conv, user_fp, excluded_fingerprints):
        return None
    # Local generators are split by construction. Production additionally
    # supplies the benchmark firewall and checks all capability prefixes.
    if firewall is not None and not passes_v5_firewall_and_holdout(conv, firewall):
        return None
    if public_filter is not None and public_filter.check_conversation(conv, source=src, row_id=row_id) is not None:
        return None
    checked = _render_and_check_bucket(tok, conv, max_bucket)
    if checked is None:
        return None
    rendered, row_scored = checked
    seen_sft_fps.add(user_fp)
    if canon_key is not None:
        seen_canons.add(canon_key)
    is_closed_loop = not conv.call_only and any(t.role == "tool" for t in conv.turns)
    return PostTrainRow(
        row_id=row_id,
        group_id=group_id,
        domain=domain,
        source=src,
        conversation=None if compact else conv,
        code_lang=code_lang,
        body_ids=array("H", rendered.record.body_ids),
        assistant_action_mask=bytes(rendered.assistant_action_mask),
        user_fp=user_fp,
        is_closed_tool_loop=is_closed_loop,
        is_concise_code=True if domain == "code" else None,
        scored_tokens=row_scored,
    )


def _build_local_allocated_rows(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    domain: Literal["chat", "math", "code", "tools", "grounded"],
    target_scored_tokens: int,
    seed: int,
    max_bucket: int,
    use_long: bool,
    firewall: BenchmarkFirewall | None,
    excluded_fingerprints: frozenset[str],
    seen_sft_fps: set[str],
    data_cfg: PostTrainDataConfig,
    max_examples: int | None = None,
    compact: bool = False,
    public_filter: PublicBenchmarkContaminationFilter | None = None,
    alloc_stats_out: dict[str, object] | None = None,
    fail_on_stratum_exhaustion: bool = False,
    pool: ProcessPool | None = None,
) -> tuple[list[PostTrainRow], int]:
    """Generate explicitly allocated local SFT rows without silent cross-bucket rollover."""
    if target_scored_tokens <= 0:
        return [], 0
    strata, rollover_next = _build_local_domain_strata(domain, data_cfg, tok=tok, use_long=use_long)
    if not strata:
        return [], 0
    targets = _allocate_int_targets(target_scored_tokens, [s.weight for s in strata])
    initial_targets = list(targets)
    n_strata = len(strata)
    accs = [0] * n_strata
    rec_counts = [0] * n_strata
    draw_counts = [0] * n_strata
    consec_misses = [0] * n_strata
    exhausted = [False] * n_strata
    deviations: list[dict[str, object]] = []
    exhausted_non_rollover: list[dict[str, object]] = []
    ans_weights: list[float] = []
    if domain == "grounded":
        ans_w_sum = sum(s.weight for s in strata[1:])
        ans_weights = [s.weight / ans_w_sum for s in strata[1:]] if ans_w_sum > 0.0 else []

    rows: list[PostTrainRow] = []
    scored_acc = 0
    seen_canons: set[str] = set()
    example_cap = max_examples if max_examples is not None else max(target_scored_tokens // 4, 256)
    max_attempts = max(example_cap * 8, target_scored_tokens // 2, 4_096)
    seed_base = _LOCAL_SEED_BASE[domain]
    buffers: list[deque[_PreparedLocalDraw]] = [deque() for _ in range(n_strata)]
    prefetched_d = [0] * n_strata

    for _ in range(max_attempts):
        if scored_acc >= target_scored_tokens or len(rows) >= example_cap:
            break
        s_idx = (
            _pick_grounded_stratum(rec_counts, exhausted, ans_weights)
            if domain == "grounded"
            else _pick_deficit_stratum(targets, accs, exhausted)
        )
        if s_idx is None:
            break
        d_idx = draw_counts[s_idx]
        draw_counts[s_idx] = d_idx + 1

        accepted = False
        if pool is not None:
            if not buffers[s_idx]:
                _refill_local_buffers(
                    pool,
                    domain=domain,
                    seed=seed,
                    max_bucket=max_bucket,
                    compact=compact,
                    needed_s_idx=s_idx,
                    targets=targets,
                    accs=accs,
                    exhausted=exhausted,
                    buffers=buffers,
                    prefetched_d=prefetched_d,
                    rem_tokens=max(1, target_scored_tokens - scored_acc),
                    rem_examples=max(1, example_cap - len(rows)),
                )
            new_row = _accept_prepared_local_draw(
                buffers[s_idx].popleft(),
                domain=domain,
                seen_canons=seen_canons,
                seen_sft_fps=seen_sft_fps,
                public_filter=public_filter,
            )
        else:
            new_row = _accept_local_draw_sequential(
                strata[s_idx],
                domain=domain,
                draw_seed=seed + seed_base + s_idx * 100_000 + d_idx,
                d_idx=d_idx,
                tok=tok,
                max_bucket=max_bucket,
                compact=compact,
                firewall=firewall,
                excluded_fingerprints=excluded_fingerprints,
                public_filter=public_filter,
                seen_canons=seen_canons,
                seen_sft_fps=seen_sft_fps,
            )
        if new_row is not None and new_row.scored_tokens is not None:
            row_scored = new_row.scored_tokens
            rows.append(new_row)
            accs[s_idx] += row_scored
            rec_counts[s_idx] += 1
            scored_acc += row_scored
            consec_misses[s_idx] = 0
            accepted = True

        if not accepted:
            consec_misses[s_idx] += 1
            if consec_misses[s_idx] >= _LOCAL_STRATUM_EXHAUST_MISSES:
                exhausted[s_idx] = True
                intended = targets[s_idx]
                residual = max(0, intended - accs[s_idx])
                targets[s_idx] = accs[s_idx]
                nxt: int | None = rollover_next.get(s_idx)
                while nxt is not None and exhausted[nxt]:
                    nxt = rollover_next.get(nxt)
                if nxt is not None and residual > 0:
                    targets[nxt] += residual
                    deviations.append(
                        {
                            "from": strata[s_idx].key,
                            "to": strata[nxt].key,
                            "rolled_tokens": residual,
                            "accepted_tokens": accs[s_idx],
                            "intended_tokens": intended,
                        }
                    )
                elif residual > 0 or domain == "grounded":
                    dev: dict[str, object] = {
                        "from": strata[s_idx].key,
                        "to": None,
                        "unfilled_tokens": residual,
                        "accepted_tokens": accs[s_idx],
                        "intended_tokens": intended,
                        "accepted_records": rec_counts[s_idx],
                    }
                    deviations.append(dev)
                    exhausted_non_rollover.append(dev)

    if alloc_stats_out is not None:
        dom_stats: dict[str, object] = {
            "target_tokens": target_scored_tokens,
            "actual_tokens": scored_acc,
            "records": len(rows),
            "strata_intended_tokens": {s.key: initial_targets[i] for i, s in enumerate(strata)},
            "strata_tokens": {s.key: accs[i] for i, s in enumerate(strata)},
            "strata_records": {s.key: rec_counts[i] for i, s in enumerate(strata)},
            "deviations": deviations,
        }
        if domain == "grounded":
            tot_r = len(rows)
            miss_r = rec_counts[0]
            miss_t = accs[0]
            dom_stats["allocation_mode"] = "record_capped_missing"
            dom_stats["missing_records"] = miss_r
            dom_stats["answerable_records"] = tot_r - miss_r
            dom_stats["missing_record_share"] = round(miss_r / float(tot_r), 5) if tot_r > 0 else 0.0
            dom_stats["missing_token_share"] = round(miss_t / float(scored_acc), 5) if scored_acc > 0 else 0.0
            dom_stats["strata_intended_record_shares"] = {s.key: round(s.weight, 5) for s in strata}
        alloc_stats_out[domain] = dom_stats

    if fail_on_stratum_exhaustion and exhausted_non_rollover:
        details = ", ".join(
            f"{d['from']} (realized={d['accepted_tokens']} / intended={d['intended_tokens']} tokens, "
            + f"records={d['accepted_records']})"
            for d in exhausted_non_rollover
        )
        raise ValueError(
            f"Local {domain!r} allocation exhausted non-rollover strata without silent rollover: {details}"
        )
    return rows, scored_acc


_OPENMATH_MIN_SCORED = 16
_OPENMATH_MAX_SCORED = 384
_CHAT_ORDINARY_TURN_MAX_TOKENS = 512
_CHAT_LONG_FORM_TURN_MAX_TOKENS = 768
_SYSTEM_THINK_MAX_TOKENS = 256
_OCI_TEST_VERIFY_BATCH_SIZE = 64


def _count_span_think_and_visible(body_ids: Sequence[int], span: tuple[int, int]) -> tuple[bool, int, int]:
    """Return `(has_think_block, think_body_tokens, visible_content_tokens)` for one rendered assistant turn span."""
    seg = body_ids[span[0] : span[1]]
    if not seg or seg[0] != THINK_OPEN_ID:
        return False, 0, len(seg)
    try:
        close_idx = seg.index(THINK_CLOSE_ID)
    except ValueError:
        return False, len(seg) - 1, 0
    think_toks = close_idx - 1
    tail = seg[close_idx + 1 :]
    vis_toks = len(tail) - (1 if tail and tail[-1] == IM_END_ID else 0)
    return True, think_toks, max(0, vis_toks)


def _check_chat_turn_limits_and_repetition(
    conv: ChatConversation,
    body_ids: Sequence[int] | None,
    assistant_spans: Sequence[tuple[int, int]] | None,
    *,
    is_think_source: bool,
    counter: QuarantineCounter,
) -> bool:
    """Enforce per-turn assistant scored-token limits, think-budget cap, and O(N) unrequested-repetition rejection."""
    asst_pairs: list[tuple[str, ChatTurn]] = []
    last_user = ""
    for t in conv.turns:
        if t.role == "user":
            last_user = t.content
        elif t.role == "assistant":
            asst_pairs.append((last_user, t))

    for idx, (prev_user, turn) in enumerate(asst_pairs):
        if has_unrequested_repetition(turn.content, prev_user):
            counter.reject("unrequested_repetition")
            return False
        if is_think_source and turn.think and has_unrequested_repetition(turn.think, prev_user):
            counter.reject("unrequested_repetition")
            return False
        if body_ids is not None and assistant_spans is not None and idx < len(assistant_spans):
            span = assistant_spans[idx]
            if is_think_source:
                has_blk, think_toks, vis_toks = _count_span_think_and_visible(body_ids, span)
                if not has_blk or think_toks <= 0 or think_toks > _SYSTEM_THINK_MAX_TOKENS or vis_toks <= 0:
                    counter.reject("think_overlength_or_empty")
                    return False
            else:
                turn_scored = span[1] - span[0]
                limit = (
                    _CHAT_LONG_FORM_TURN_MAX_TOKENS
                    if is_long_form_chat_request(prev_user)
                    else _CHAT_ORDINARY_TURN_MAX_TOKENS
                )
                if turn_scored > limit:
                    counter.reject("assistant_turn_overlength")
                    return False
    return True


@dataclass(slots=True)
class _OpenMathPoolEntry:
    idx: int
    row_scored: int
    row: PostTrainRow


@dataclass(slots=True)
class _PreparedOpenMathRow:
    idx: int
    src_kind: str
    raw_prob_fp: str | None = None
    adapt_reasons: tuple[tuple[str, int], ...] = ()
    conv_none: bool = True
    sft_reject: str | None = None
    user_fp: str = ""
    render_reject: str | None = None
    row_scored: int = 0
    fw_ok: bool = False
    pub_hit: tuple[str, str, str] | None = None
    excl_match: bool = False
    conv: ChatConversation | None = None
    body_ids: array[int] | None = None
    mask: bytes | None = None


def _prepare_one_openmath_row(  # noqa: PLR0911, PLR0913
    idx: int,
    raw_row: Mapping[str, object],
    *,
    max_sft_bucket: int | None,
    compact: bool,
    tok: Tokenizer,
    shared: _WorkerSharedState,
) -> _PreparedOpenMathRow:
    """Adapt, render, and run read-only contamination screening for one OpenMathInstruct-2 row."""
    src_kind = math_problem_source_kind(raw_row)
    raw_prob = raw_row.get("problem")
    raw_prob_fp = normalize_fingerprint(raw_prob) if isinstance(raw_prob, str) and raw_prob.strip() else None
    local_counter = QuarantineCounter()
    conv = adapt_math(
        raw_row,
        counter=local_counter,
        elementary_only=True,
        source_kind=src_kind,
    )
    adapt_reasons = tuple(local_counter.reasons.items())
    if conv is None:
        return _PreparedOpenMathRow(
            idx=idx, src_kind=src_kind, raw_prob_fp=raw_prob_fp, adapt_reasons=adapt_reasons, conv_none=True
        )
    if issue := sft_rejection("openmathinstruct2", conv):
        return _PreparedOpenMathRow(
            idx=idx,
            src_kind=src_kind,
            raw_prob_fp=raw_prob_fp,
            adapt_reasons=adapt_reasons,
            conv_none=False,
            sft_reject=issue,
        )
    user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
    if user_fp in shared.excl_fps:
        return _PreparedOpenMathRow(
            idx=idx,
            src_kind=src_kind,
            raw_prob_fp=raw_prob_fp,
            adapt_reasons=adapt_reasons,
            conv_none=False,
            user_fp=user_fp,
        )
    render_counter = QuarantineCounter()
    checked = _render_and_check_bucket(tok, conv, max_sft_bucket, render_counter)
    if checked is None:
        return _PreparedOpenMathRow(
            idx=idx,
            src_kind=src_kind,
            raw_prob_fp=raw_prob_fp,
            adapt_reasons=adapt_reasons,
            conv_none=False,
            user_fp=user_fp,
            render_reject=next(iter(render_counter.reasons), "overlength"),
        )
    rendered, row_scored = checked
    if row_scored < _OPENMATH_MIN_SCORED or row_scored > _OPENMATH_MAX_SCORED:
        return _PreparedOpenMathRow(
            idx=idx,
            src_kind=src_kind,
            raw_prob_fp=raw_prob_fp,
            adapt_reasons=adapt_reasons,
            conv_none=False,
            user_fp=user_fp,
            render_reject="openmath_length_out_of_range",
            row_scored=row_scored,
        )
    if not passes_v5_firewall_and_holdout(conv, shared.firewall):
        return _PreparedOpenMathRow(
            idx=idx,
            src_kind=src_kind,
            raw_prob_fp=raw_prob_fp,
            adapt_reasons=adapt_reasons,
            conv_none=False,
            user_fp=user_fp,
            row_scored=row_scored,
            fw_ok=False,
        )
    pub_hit = shared.public_filter.find_conversations_hit((conv,)) if shared.public_filter is not None else None
    if pub_hit is not None:
        return _PreparedOpenMathRow(
            idx=idx,
            src_kind=src_kind,
            raw_prob_fp=raw_prob_fp,
            adapt_reasons=adapt_reasons,
            conv_none=False,
            user_fp=user_fp,
            row_scored=row_scored,
            fw_ok=True,
            pub_hit=pub_hit,
        )
    excl_match = bool(shared.excl_fps and matches_exclusion_fingerprints(conv, user_fp, shared.excl_fps))
    return _PreparedOpenMathRow(
        idx=idx,
        src_kind=src_kind,
        raw_prob_fp=raw_prob_fp,
        adapt_reasons=adapt_reasons,
        conv_none=False,
        user_fp=user_fp,
        row_scored=row_scored,
        fw_ok=True,
        pub_hit=None,
        excl_match=excl_match,
        conv=None if (compact or excl_match) else conv,
        body_ids=None if excl_match else array("H", rendered.record.body_ids),
        mask=None if excl_match else bytes(rendered.assistant_action_mask),
    )


def _worker_prepare_openmath_chunk(
    task: tuple[list[tuple[int, Mapping[str, object]]], int | None, bool],
) -> list[_PreparedOpenMathRow]:
    """Adapt, render, and run read-only contamination checks on a chunk of OpenMathInstruct-2 rows."""
    shared = _WORKER_RT.shared
    tok = _WORKER_RT.tok
    if shared is None or tok is None:
        raise RuntimeError("OpenMath worker missing shared state or tokenizer")
    items, max_sft_bucket, compact = task
    return [
        _prepare_one_openmath_row(idx, raw_row, max_sft_bucket=max_sft_bucket, compact=compact, tok=tok, shared=shared)
        for idx, raw_row in items
    ]


def _replay_openmath_item(  # noqa: PLR0911, PLR0912, PLR0913
    item: _PreparedOpenMathRow,
    *,
    gsm_pool: dict[str, _OpenMathPoolEntry],
    math_pool: dict[str, _OpenMathPoolEntry],
    gsm_tokens: int,
    math_tokens: int,
    gsm_new_key_cap: int,
    math_cap: int,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    public_filter: PublicBenchmarkContaminationFilter | None,
    counter: QuarantineCounter,
) -> tuple[int, int]:
    """Replay one prepared OpenMathInstruct-2 row sequentially, returning updated `(gsm_tokens, math_tokens)`."""
    src_kind = item.src_kind
    cached_fp: str | None = None
    if src_kind == "augmented_math":
        if gsm_tokens >= gsm_new_key_cap or math_tokens >= math_cap:
            return gsm_tokens, math_tokens
    elif src_kind == "augmented_gsm8k" and gsm_tokens >= gsm_new_key_cap and item.raw_prob_fp is not None:
        cached_fp = item.raw_prob_fp
        if cached_fp not in gsm_pool:
            return gsm_tokens, math_tokens
    _apply_reasons(counter, item.adapt_reasons)
    if item.conv_none:
        return gsm_tokens, math_tokens
    if item.sft_reject is not None:
        counter.reject(item.sft_reject)
        return gsm_tokens, math_tokens
    user_fp = cached_fp if cached_fp is not None else item.user_fp
    if user_fp in excl_fps or user_fp in sft_fps:
        counter.reject("excluded_or_duplicate")
        return gsm_tokens, math_tokens
    if item.render_reject is not None:
        counter.reject(item.render_reject)
        return gsm_tokens, math_tokens
    pool_map = gsm_pool if src_kind == "augmented_gsm8k" else math_pool
    existing = pool_map.get(user_fp)
    if existing is not None and item.row_scored >= existing.row_scored:
        counter.reject("duplicate_longer_derivation")
        return gsm_tokens, math_tokens
    if not item.fw_ok:
        counter.reject("firewall_or_holdout")
        return gsm_tokens, math_tokens
    if public_filter is not None and (
        public_filter.record_check(
            item.pub_hit, source="openmathinstruct2", row_id=f"openmathinstruct2:{item.idx}"
        )
        is not None
    ):
        counter.reject("public_benchmark_contamination")
        return gsm_tokens, math_tokens
    if item.excl_match or item.body_ids is None or item.mask is None:
        counter.reject("excluded_or_duplicate")
        return gsm_tokens, math_tokens
    row_obj = PostTrainRow(
        row_id=f"openmathinstruct2:{item.idx}",
        group_id=f"openmathinstruct2:{item.idx}",
        domain="math",
        source="openmathinstruct2",
        conversation=item.conv,
        code_lang="",
        body_ids=item.body_ids,
        assistant_action_mask=item.mask,
        user_fp=user_fp,
        is_closed_tool_loop=False,
        is_concise_code=None,
        scored_tokens=item.row_scored,
    )
    delta = item.row_scored - (existing.row_scored if existing is not None else 0)
    first_idx = existing.idx if existing is not None else item.idx
    pool_map[user_fp] = _OpenMathPoolEntry(idx=first_idx, row_scored=item.row_scored, row=row_obj)
    if src_kind == "augmented_gsm8k":
        gsm_tokens += delta
        if gsm_tokens >= gsm_new_key_cap and math_pool:
            math_pool.clear()
            math_tokens = 0
    else:
        math_tokens += delta
    return gsm_tokens, math_tokens


def _apply_reasons(counter: QuarantineCounter, reasons: Sequence[tuple[str, int]]) -> None:
    """Replay worker-collected rejection reasons into the parent `QuarantineCounter` in exact order."""
    for reason, count in reasons:
        for _ in range(count):
            counter.reject(reason)


def _ingest_openmath_scored(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    stream: Iterable[Mapping[str, object]],
    eff_limit: int,
    max_sft_bucket: int | None,
    firewall: BenchmarkFirewall | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    counter: QuarantineCounter,
    compact: bool,
    pool: ProcessPool | None = None,
    workers: int = 1,
) -> tuple[list[PostTrainRow], int, dict[str, int]]:
    """Ingest OpenMathInstruct-2 in scored mode: known augmented sources only, 16..384 tokens, shortest tokenized dedup, GSM-first."""
    gsm_pool: dict[str, _OpenMathPoolEntry] = {}
    math_pool: dict[str, _OpenMathPoolEntry] = {}
    gsm_tokens = 0
    math_tokens = 0
    gsm_new_key_cap = max(int(eff_limit * 1.25), eff_limit + 50_000)
    math_cap = min(eff_limit, max(int(eff_limit * 0.25), 50_000))

    if pool is not None and workers > 1:
        enum_stream = enumerate(stream)
        chunk_size = max(4_096, workers * 256)
        while True:
            chunk = list(itertools.islice(enum_stream, chunk_size))
            if not chunk:
                break
            n_slices = min(len(chunk), workers * 2)
            step = (len(chunk) + n_slices - 1) // n_slices
            tasks = [
                (chunk[pos : pos + step], max_sft_bucket, compact)
                for pos in range(0, len(chunk), step)
            ]
            for batch_res in pool.map(_worker_prepare_openmath_chunk, tasks):
                for item in batch_res:
                    gsm_tokens, math_tokens = _replay_openmath_item(
                        item,
                        gsm_pool=gsm_pool,
                        math_pool=math_pool,
                        gsm_tokens=gsm_tokens,
                        math_tokens=math_tokens,
                        gsm_new_key_cap=gsm_new_key_cap,
                        math_cap=math_cap,
                        excl_fps=excl_fps,
                        sft_fps=sft_fps,
                        public_filter=public_filter,
                        counter=counter,
                    )
    else:
        for idx, raw_row in enumerate(stream):
            src_kind = math_problem_source_kind(raw_row)
            cached_fp = None
            if src_kind == "augmented_math":
                if gsm_tokens >= gsm_new_key_cap or math_tokens >= math_cap:
                    continue
            elif src_kind == "augmented_gsm8k" and gsm_tokens >= gsm_new_key_cap:
                raw_prob = raw_row.get("problem")
                if isinstance(raw_prob, str) and raw_prob.strip():
                    cached_fp = normalize_fingerprint(raw_prob)
                    if cached_fp not in gsm_pool:
                        continue
            conv = adapt_math(
                raw_row,
                counter=counter,
                elementary_only=True,
                source_kind=src_kind,
            )
            if conv is None:
                continue
            if issue := sft_rejection("openmathinstruct2", conv):
                counter.reject(issue)
                continue
            user_fp = (
                cached_fp
                if cached_fp is not None
                else normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
            )
            if user_fp in excl_fps or user_fp in sft_fps:
                counter.reject("excluded_or_duplicate")
                continue

            pool_map = gsm_pool if src_kind == "augmented_gsm8k" else math_pool
            existing = pool_map.get(user_fp)
            checked = _render_and_check_bucket(tok, conv, max_sft_bucket, counter)
            if checked is None:
                continue
            rendered, row_scored = checked
            if row_scored < _OPENMATH_MIN_SCORED or row_scored > _OPENMATH_MAX_SCORED:
                counter.reject("openmath_length_out_of_range")
                continue
            if existing is not None and row_scored >= existing.row_scored:
                counter.reject("duplicate_longer_derivation")
                continue
            if not passes_v5_firewall_and_holdout(conv, firewall):
                counter.reject("firewall_or_holdout")
                continue
            if public_filter is not None and public_filter.check_conversation(
                conv, source="openmathinstruct2", row_id=f"openmathinstruct2:{idx}"
            ) is not None:
                counter.reject("public_benchmark_contamination")
                continue
            if excl_fps and matches_exclusion_fingerprints(conv, user_fp, excl_fps):
                counter.reject("excluded_or_duplicate")
                continue

            row_obj = PostTrainRow(
                row_id=f"openmathinstruct2:{idx}",
                group_id=f"openmathinstruct2:{idx}",
                domain="math",
                source="openmathinstruct2",
                conversation=None if compact else conv,
                code_lang="",
                body_ids=array("H", rendered.record.body_ids),
                assistant_action_mask=bytes(rendered.assistant_action_mask),
                user_fp=user_fp,
                is_closed_tool_loop=False,
                is_concise_code=None,
                scored_tokens=row_scored,
            )
            delta = row_scored - (existing.row_scored if existing is not None else 0)
            first_idx = existing.idx if existing is not None else idx
            pool_map[user_fp] = _OpenMathPoolEntry(idx=first_idx, row_scored=row_scored, row=row_obj)
            if src_kind == "augmented_gsm8k":
                gsm_tokens += delta
                if gsm_tokens >= gsm_new_key_cap and math_pool:
                    math_pool.clear()
                    math_tokens = 0
            else:
                math_tokens += delta

    selected: list[PostTrainRow] = []
    kept_scored = 0
    src_tokens: dict[str, int] = {}
    ordered_pools: tuple[tuple[str, list[_OpenMathPoolEntry]], ...] = (
        ("augmented_gsm8k", sorted(gsm_pool.values(), key=lambda e: e.idx)),
        ("augmented_math", sorted(math_pool.values(), key=lambda e: (e.row_scored, e.idx))),
    )
    for kind, entries in ordered_pools:
        for entry in entries:
            if kept_scored >= eff_limit:
                break
            if entry.row.user_fp in sft_fps:
                continue
            sft_fps.add(entry.row.user_fp)
            selected.append(entry.row)
            kept_scored += entry.row_scored
            src_tokens[kind] = src_tokens.get(kind, 0) + entry.row_scored
        if kept_scored >= eff_limit:
            break
    return selected, kept_scored, src_tokens


@dataclass(slots=True)
class _PendingOciRewrite:
    idx: int
    orig_conv: ChatConversation | None
    concise_conv: ChatConversation | None
    rewritten_code: str
    tests: tuple[str, ...]
    user_fp: str
    concise_body: Sequence[int]
    concise_mask: Sequence[bool] | bytes
    concise_scored: int
    is_concise: bool
    allow_fallback: bool
    solution_digest: bytes | None
    prompt_assertions: int


@dataclass(slots=True)
class _StandardSourceCounts:
    kept: int = 0
    kept_scored: int = 0
    kept_py: int = 0
    kept_non_py: int = 0
    kept_concise_py: int = 0
    kept_py_for_concise: int = 0
    tested_rows: int = 0
    tested_scored: int = 0
    verifier_elapsed_s: float = 0.0
    solution_counts: Counter[bytes] = field(default_factory=Counter)
    prompt_tested_rows: int = 0
    prompt_assertions: int = 0
    exit_reason_counts: Counter[str] = field(default_factory=Counter)
    verification_receipts: list[dict[str, object]] = field(default_factory=list)

    def accept_solution(self, item: _PendingOciRewrite) -> bool:
        """Count distinct tested Python bodies only when accepting a row."""
        if item.solution_digest is None:
            return True
        if self.solution_counts[item.solution_digest] >= MAX_IDENTICAL_TESTED_SOLUTIONS:
            return False
        self.solution_counts[item.solution_digest] += 1
        self.prompt_tested_rows += int(item.prompt_assertions > 0)
        self.prompt_assertions += item.prompt_assertions
        return True


@app.function(
    image=_cpu_image,
    cpu=float(VERIFIER_CPU_CORES),
    memory=VERIFIER_MEMORY_MIB,
    timeout=60,
    max_containers=VERIFIER_MAX_CONTAINERS,
    min_containers=0,
    scaledown_window=2,
    retries=0,
    block_network=True,
    restrict_modal_access=True,
    allow_pickle=False,
)
def run_python_tests(programs: list[str], suites: list[list[str]]) -> tuple[list[PythonTestReceipt], float]:
    """Keep imported Python and tests off the builder's credentials and mounted volumes."""
    start = time.perf_counter()
    batch = list(zip(programs, suites, strict=True))
    # Vary hash iteration and pseudorandom choices without making admission depend on process startup.
    isolated = not modal.is_local()
    s1, s2 = PYTHON_VERIFIER_SEEDS
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_first = ex.submit(verify_python_code_tests_batch_detailed, batch, seed=s1, isolated_container=isolated)
        fut_second = ex.submit(verify_python_code_tests_batch_detailed, batch, seed=s2, isolated_container=isolated)
        first = fut_first.result()
        second = fut_second.result()
    receipts: list[PythonTestReceipt] = []
    for r1, r2 in zip(first, second, strict=True):
        if r1.verdict is True and r2.verdict is True:
            verdict: bool | None = True
            reason = "pass"
        elif r1.verdict is None or r2.verdict is None:
            verdict = None
            reason = r1.reason if r1.verdict is None else r2.reason
        else:
            verdict = False
            reason = r1.reason if r1.verdict is False else r2.reason
        receipts.append(
            {
                "program_sha256": r1.program_sha256,
                "tests_sha256": r1.tests_sha256,
                "seeds": [s1, s2],
                "seed_reasons": {str(s1): r1.reason, str(s2): r2.reason},
                "reason": reason,
                "verdict": verdict,
            }
        )
    return receipts, time.perf_counter() - start


def _run_python_test_batches_parallel(
    test_keys: Sequence[tuple[str, tuple[str, ...]]],
    *,
    verdict_cache: dict[tuple[str, tuple[str, ...]], PythonTestReceipt],
    python_verifier: PythonVerifier | None = None,
) -> float:
    """Run unique cases on the isolated Modal verifier or an explicitly supplied backend."""
    if not test_keys:
        return 0.0
    batches = [
        test_keys[pos : pos + _OCI_TEST_VERIFY_BATCH_SIZE]
        for pos in range(0, len(test_keys), _OCI_TEST_VERIFY_BATCH_SIZE)
    ]
    prog_batches = [[code for code, _ in b] for b in batches]
    suite_batches = [[list(tests) for _, tests in b] for b in batches]
    total_elapsed = 0.0
    if python_verifier is not None:
        results = map(python_verifier, prog_batches, suite_batches, strict=True)
    elif len(batches) == 1:
        results = [run_python_tests.remote(prog_batches[0], suite_batches[0])]
    else:
        results = cast("Iterable[tuple[list[PythonTestReceipt], float]]", run_python_tests.map(prog_batches, suite_batches))
    for batch_keys, (receipts, elapsed_s) in zip(batches, results, strict=True):
        total_elapsed += elapsed_s
        verdict_cache.update(zip(batch_keys, receipts, strict=True))
    return total_elapsed


def _resolve_oci_batch_verdicts(
    pending: Sequence[_PendingOciRewrite],
    verdict_cache: Mapping[tuple[str, tuple[str, ...]], PythonTestReceipt] | None,
    counts: _StandardSourceCounts,
    *,
    python_verifier: PythonVerifier | None = None,
) -> list[PythonTestReceipt]:
    """Return cached batch test receipts when available, else invoke the isolated Python test worker."""
    if verdict_cache is not None and all((p.rewritten_code, p.tests) in verdict_cache for p in pending):
        return [verdict_cache[(p.rewritten_code, p.tests)] for p in pending]
    run = python_verifier if python_verifier is not None else run_python_tests.remote
    receipts, elapsed_s = run([p.rewritten_code for p in pending], [list(p.tests) for p in pending])
    counts.verifier_elapsed_s += elapsed_s
    return receipts


def _unresolved_rejection_reason(reason: str) -> str:
    if reason == "wall_timeout":
        return "python_test_timeout"
    if reason == "cpu_limit":
        return "python_test_cpu_limit"
    if reason == "memory_limit":
        return "python_test_memory_limit"
    if reason == "work_budget":
        return "python_test_work_budget"
    return "python_test_signal_killed"


def validate_python_receipt(program: str, tests: Sequence[str], receipt: PythonTestReceipt) -> None:
    """Bind both fresh and cached decisions to the actual emitted bytes and both outcomes."""
    if receipt.get("program_sha256") != python_program_sha256(program) or receipt.get("tests_sha256") != python_tests_sha256(tests):
        raise ValueError("Python verifier returned a receipt for different program or test bytes")
    if receipt.get("seeds") != list(PYTHON_VERIFIER_SEEDS):
        raise ValueError("Python verifier seed mismatch")
    reasons = receipt.get("seed_reasons")
    if not isinstance(reasons, dict) or set(cast("dict[str, object]", reasons)) != {str(seed) for seed in PYTHON_VERIFIER_SEEDS}:
        raise ValueError("Python verifier missing per-seed outcomes")
    outcomes = cast("dict[str, object]", reasons)
    ordered = [str(outcomes[str(seed)]) for seed in PYTHON_VERIFIER_SEEDS]
    if any(r not in UNRESOLVED_PYTHON_EXIT_REASONS and r not in {"pass", "test_fail", "sandbox_blocked", "empty_input"} for r in ordered):
        raise ValueError("Python verifier returned an unknown outcome")
    unresolved = next((r for r in ordered if r in UNRESOLVED_PYTHON_EXIT_REASONS), None)
    reason = unresolved or next((r for r in ordered if r != "pass"), "pass")
    verdict = None if unresolved else reason == "pass"
    if receipt.get("reason") != reason or "verdict" not in receipt or receipt["verdict"] is not verdict:
        raise ValueError("Python verifier verdict does not match seed outcomes")


def _record_python_verification_receipt(
    counts: _StandardSourceCounts,
    row_id: str,
    receipt: PythonTestReceipt,
) -> tuple[object, str, dict[str, object]]:
    passed = receipt.get("verdict")
    reason = str(receipt.get("reason", "pass" if passed is True else ("wall_timeout" if passed is None else "test_fail")))
    counts.exit_reason_counts[reason] += 1
    log_entry: dict[str, object] = {
        "row_id": row_id,
        "program_sha256": receipt.get("program_sha256", ""),
        "tests_sha256": receipt.get("tests_sha256", ""),
        "seeds": receipt.get("seeds", list(PYTHON_VERIFIER_SEEDS)),
        "seed_reasons": receipt.get("seed_reasons", {}),
        "reason": reason,
        "verdict": passed,
        "accepted": False,
    }
    counts.verification_receipts.append(log_entry)
    return passed, reason, log_entry


def _flush_oci_rewrite_batch(  # noqa: PLR0912, PLR0913, PLR0915
    pending: list[_PendingOciRewrite],
    *,
    source_name: str,
    split_magicoder: bool,
    tok: Tokenizer,
    eff_limit: int,
    py_limit: int,
    non_concise_py_limit: int,
    max_sft_bucket: int | None,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    counter: QuarantineCounter,
    compact: bool,
    rows: list[PostTrainRow],
    counts: _StandardSourceCounts,
    verdict_cache: Mapping[tuple[str, tuple[str, ...]], PythonTestReceipt] | None = None,
    python_verifier: PythonVerifier | None = None,
) -> None:
    """Test the emitted Python, including unchanged and explanatory rows in strict builds."""
    if not pending:
        return
    receipts = _resolve_oci_batch_verdicts(pending, verdict_cache, counts, python_verifier=python_verifier)
    for item, receipt in zip(pending, receipts, strict=True):
        if (split_magicoder and counts.kept_py >= py_limit) or (not split_magicoder and counts.kept_scored >= eff_limit):
            break
        if item.user_fp in sft_fps:
            counter.reject("excluded_or_duplicate")
            continue
        row_id = f"{source_name}:{item.idx}"
        validate_python_receipt(item.rewritten_code, item.tests, receipt)
        passed, reason, log_entry = _record_python_verification_receipt(counts, row_id, receipt)
        if passed is True:
            if not item.is_concise and counts.kept_py_for_concise - counts.kept_concise_py >= non_concise_py_limit:
                counter.reject("non_concise_quota_full")
                continue
            if not counts.accept_solution(item):
                counter.reject("repeated_python_solution")
                continue
            log_entry["accepted"] = True
            sft_fps.add(item.user_fp)
            rows.append(
                PostTrainRow(
                    row_id=row_id,
                    group_id=row_id,
                    domain="code",
                    source=source_name,
                    conversation=None if compact else item.concise_conv,
                    code_lang="python",
                    body_ids=item.concise_body,
                    assistant_action_mask=item.concise_mask,
                    user_fp=item.user_fp,
                    is_closed_tool_loop=False,
                    is_concise_code=item.is_concise,
                    scored_tokens=item.concise_scored,
                )
            )
            counts.kept += 1
            counts.kept_scored += item.concise_scored
            counts.kept_py_for_concise += item.concise_scored
            if item.is_concise:
                counts.kept_concise_py += item.concise_scored
            counts.tested_rows += 1
            counts.tested_scored += item.concise_scored
            if split_magicoder:
                counts.kept_py += item.concise_scored
            continue

        if passed is None:
            counter.reject(_unresolved_rejection_reason(reason))
            continue
        rej = (
            "python_sandbox_blocked"
            if reason == "sandbox_blocked"
            else ("python_failed_tests" if not item.allow_fallback else "concise_rewrite_failed_tests")
        )
        counter.reject(rej)
        if not item.allow_fallback or item.orig_conv is None:
            continue
        if (counts.kept_py_for_concise - counts.kept_concise_py) >= non_concise_py_limit:
            continue
        # Fall back to original ONLY inside the non-concise explanatory quota (firewall/public_filter already verified).
        orig_checked = _render_and_check_bucket(tok, item.orig_conv, max_sft_bucket, counter)
        if orig_checked is None:
            continue
        orig_rendered, orig_scored = orig_checked
        if excl_fps and matches_exclusion_fingerprints(item.orig_conv, item.user_fp, excl_fps):
            counter.reject("excluded_or_duplicate")
            continue
        sft_fps.add(item.user_fp)
        rows.append(
            PostTrainRow(
                row_id=f"{source_name}:{item.idx}",
                group_id=f"{source_name}:{item.idx}",
                domain="code",
                source=source_name,
                conversation=None if compact else item.orig_conv,
                code_lang="python",
                body_ids=array("H", orig_rendered.record.body_ids),
                assistant_action_mask=bytes(orig_rendered.assistant_action_mask),
                user_fp=item.user_fp,
                is_closed_tool_loop=False,
                is_concise_code=False,
                scored_tokens=orig_scored,
            )
        )
        counts.kept += 1
        counts.kept_scored += orig_scored
        counts.kept_py_for_concise += orig_scored
        if split_magicoder:
            counts.kept_py += orig_scored
    pending.clear()


def _conv_text_chars(conv: ChatConversation) -> int:
    return sum(len(t.content) + (len(t.think) if t.think is not None else 0) for t in conv.turns)


def _adapt_sft_hf_row(  # noqa: PLR0911
    name: str,
    raw_row: Mapping[str, object],
    counter: QuarantineCounter,
) -> tuple[ChatConversation | None, str]:
    """Dispatch one raw HF row to its pinned strict adapter, returning `(conv, code_lang)`."""
    if name in CURATED_CHAT_SOURCES:
        return adapt_curated_chat(name, raw_row), ""
    if name in _DIRECT_CHAT_SMOLTALK_SOURCES:
        return adapt_smoltalk2_row(raw_row, forbid_think=True), ""
    if name in _THINK_SMOLTALK_SOURCES:
        return adapt_smoltalk2_row(raw_row, require_think=True), ""
    if name == "smoltalk2_hermes":
        return adapt_smoltalk2_row(raw_row, forbid_think=True, require_closed_tool_loop=True), ""
    if name == "smoltalk2_smolagents":
        return (
            adapt_smoltalk2_row(
                raw_row,
                require_closed_tool_loop=True,
                translate_smolagents_final_answer=True,
            ),
            "",
        )
    if name == "openthoughts3":
        return adapt_openthoughts_row(raw_row), ""
    if name == "synth_apigen":
        return adapt_synth_apigen_row(raw_row), ""
    if name == "openmathinstruct2":
        return adapt_math(raw_row, counter=counter), ""
    if name == "hotpotqa":
        return adapt_hotpotqa(raw_row, counter=counter), ""
    if name in {"magicoder_oss", "opencodeinstruct"}:
        adapted = adapt_code(raw_row, source_name=name, counter=counter)
        return (adapted[0], adapted[1]) if adapted is not None else (None, "")
    if name == "codefeedback":
        adapted = adapt_codefeedback(raw_row, counter=counter)
        return (adapted[0], adapted[1]) if adapted is not None else (None, "")
    return None, ""


_SELF_COUNTING_ADAPTERS: frozenset[str] = frozenset(
    {"openmathinstruct2", "magicoder_oss", "opencodeinstruct", "codefeedback", "hotpotqa"}
)


def _try_make_pending_oci_rewrite(  # noqa: PLR0911, PLR0913
    *,
    idx: int,
    name: str,
    conv: ChatConversation,
    concise_cand: ChatConversation,
    row_tests: tuple[str, ...],
    require_tests: bool,
    is_concise: bool,
    allow_fallback: bool,
    user_fp: str,
    tok: Tokenizer,
    max_sft_bucket: int | None,
    firewall: BenchmarkFirewall | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    counter: QuarantineCounter,
) -> _PendingOciRewrite | None:
    if issue := sft_rejection(name, concise_cand):
        counter.reject(issue)
        return None
    extra_tests: tuple[str, ...] = ()
    if require_tests:
        plan, plan_reject = python_test_plan_with_reason(concise_cand, row_tests)
        if plan is None:
            counter.reject(plan_reject or "missing_or_weak_python_tests")
            return None
        code, extra_tests = plan
    else:
        code = concise_cand.turns[-1].content.removeprefix("```python\n").removesuffix("\n```")
        if has_oversized_literal_expansion(code, row_tests):
            counter.reject("python_oversized_literal_expansion")
            return None
    c_checked = _render_and_check_bucket(tok, concise_cand, max_sft_bucket, counter)
    if c_checked is None:
        return None
    c_rendered, c_scored = c_checked
    if not passes_v5_firewall_and_holdout(conv, firewall) or not passes_v5_firewall_and_holdout(concise_cand, firewall):
        counter.reject("firewall_or_holdout")
        return None
    if (
        public_filter is not None
        and public_filter.check_conversations((conv, concise_cand), source=name, row_id=f"{name}:{idx}") is not None
    ):
        counter.reject("public_benchmark_contamination")
        return None
    if excl_fps and matches_exclusion_fingerprints(concise_cand, user_fp, excl_fps):
        counter.reject("excluded_or_duplicate")
        return None
    return _PendingOciRewrite(
        idx=idx,
        orig_conv=conv,
        concise_conv=concise_cand,
        rewritten_code=code,
        is_concise=is_concise,
        allow_fallback=allow_fallback,
        tests=(*row_tests, *extra_tests),
        solution_digest=hashlib.sha256(code.strip().encode()).digest() if require_tests else None,
        prompt_assertions=len(extra_tests),
        user_fp=user_fp,
        concise_body=array("H", c_rendered.record.body_ids),
        concise_mask=bytes(c_rendered.assistant_action_mask),
        concise_scored=c_scored,
    )


def _adapt_and_precheck_hf_row(  # noqa: PLR0911, PLR0913
    name: str,
    raw_row: Mapping[str, object],
    *,
    use_scored_budget: bool,
    split_magicoder: bool,
    py_limit: int,
    non_py_limit: int,
    counts: _StandardSourceCounts,
    max_sft_bucket: int | None,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    is_sys_think: bool,
    counter: QuarantineCounter,
) -> tuple[ChatConversation, ChatConversation, str, bool, str] | None:
    """Adapt one HF row and run cheap pre-render filters, returning `(orig, final, code_lang, converted, user_fp)`."""
    conv, code_lang = _adapt_sft_hf_row(name, raw_row, counter)
    if conv is None:
        if name not in _SELF_COUNTING_ADAPTERS:
            counter.reject("invalid_row")
        return None
    if use_scored_budget and name == "codefeedback" and code_lang == "python":
        counter.reject("python_skipped_for_non_python_quota")
        return None
    if split_magicoder and code_lang == "python" and counts.kept_py >= py_limit:
        counter.reject("python_quota_full")
        return None
    if split_magicoder and code_lang != "python" and counts.kept_non_py >= non_py_limit:
        counter.reject("non_python_quota_full")
        return None
    if max_sft_bucket is not None and _conv_text_chars(conv) > max_sft_bucket * 8:
        counter.reject("overlength")
        return None
    orig_user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
    if orig_user_fp in excl_fps or orig_user_fp in sft_fps:
        counter.reject("excluded_or_duplicate")
        return None
    if not is_sys_think:
        return conv, conv, code_lang, False, orig_user_fp
    prepped = prepare_explicit_think_conversation(conv)
    if prepped is None:
        counter.reject("think_format_or_content_rejected")
        return None
    if prepped is conv:
        return conv, conv, code_lang, False, orig_user_fp
    user_fp = normalize_fingerprint("\n".join(t.content for t in prepped.turns if t.role == "user"))
    if user_fp in excl_fps or user_fp in sft_fps:
        counter.reject("excluded_or_duplicate")
        return None
    return conv, prepped, code_lang, True, user_fp


@dataclass(frozen=True, slots=True)
class _HfChunkCfg:
    name: str
    spec_domain: str
    use_scored_budget: bool
    split_magicoder: bool
    opencodeinstruct_concise_share: float
    require_tests: bool
    max_sft_bucket: int | None
    compact: bool
    non_concise_already_full: bool


@dataclass(slots=True)
class _PreparedOciCand:
    reject: str | None = None
    pub_checked: bool = False
    pub_hit: tuple[str, str, str] | None = None
    pending: _PendingOciRewrite | None = None


@dataclass(slots=True)
class _PreparedStdCand:
    reject: str | None = None
    pub_checked: bool = False
    pub_hit: tuple[str, str, str] | None = None
    conv: ChatConversation | None = None
    body_ids: array[int] | None = None
    mask: bytes | None = None
    row_scored: int = 0
    has_rendered: bool = False
    is_closed_loop: bool = False


@dataclass(slots=True)
class _PreparedHfRow:
    idx: int
    adapt_reasons: tuple[tuple[str, int], ...] = ()
    conv_none: bool = True
    code_lang: str = ""
    skip_codefeedback_py: bool = False
    pre_sft_reject: str | None = None
    orig_user_fp: str = ""
    orig_excluded: bool = False
    think_reject: str | None = None
    converted: bool = False
    user_fp: str = ""
    conv_excluded: bool = False
    rating_reject: bool = False
    questions: frozenset[str] = frozenset()
    sft_reject: str | None = None
    must_clean: bool = False
    is_py_code_branch: bool = False
    is_concise: bool | None = None
    has_row_tests: bool = False
    has_rewritten: bool = False
    oci_rewritten: _PreparedOciCand | None = None
    oci_orig: _PreparedOciCand | None = None
    std_cand: _PreparedStdCand | None = None


def _prepare_oci_candidate(  # noqa: PLR0911, PLR0913
    *,
    idx: int,
    name: str,
    conv: ChatConversation,
    concise_cand: ChatConversation,
    row_tests: tuple[str, ...],
    require_tests: bool,
    is_concise: bool,
    allow_fallback: bool,
    user_fp: str,
    tok: Tokenizer,
    max_sft_bucket: int | None,
    firewall: BenchmarkFirewall | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    compact: bool,
    fw_ok_conv: bool | None = None,
) -> tuple[_PreparedOciCand, bool | None]:
    """Pure read-only version of `_try_make_pending_oci_rewrite` for forked workers."""
    if issue := sft_rejection(name, concise_cand):
        return _PreparedOciCand(reject=issue), fw_ok_conv
    extra_tests: tuple[str, ...] = ()
    if require_tests:
        plan, plan_reject = python_test_plan_with_reason(concise_cand, row_tests)
        if plan is None:
            return _PreparedOciCand(reject=plan_reject or "missing_or_weak_python_tests"), fw_ok_conv
        code, extra_tests = plan
    else:
        code = concise_cand.turns[-1].content.removeprefix("```python\n").removesuffix("\n```")
        if has_oversized_literal_expansion(code, row_tests):
            return _PreparedOciCand(reject="python_oversized_literal_expansion"), fw_ok_conv
    render_counter = QuarantineCounter()
    c_checked = _render_and_check_bucket(tok, concise_cand, max_sft_bucket, render_counter)
    if c_checked is None:
        return _PreparedOciCand(reject=next(iter(render_counter.reasons), "overlength")), fw_ok_conv
    c_rendered, c_scored = c_checked
    if fw_ok_conv is None:
        fw_ok_conv = passes_v5_firewall_and_holdout(conv, firewall)
    if not fw_ok_conv or (concise_cand is not conv and not passes_v5_firewall_and_holdout(concise_cand, firewall)):
        return _PreparedOciCand(reject="firewall_or_holdout"), fw_ok_conv
    pub_checked = public_filter is not None
    pub_hit = public_filter.find_conversations_hit((conv, concise_cand)) if public_filter is not None else None
    if pub_hit is not None:
        return (
            _PreparedOciCand(reject="public_benchmark_contamination", pub_checked=True, pub_hit=pub_hit),
            fw_ok_conv,
        )
    if excl_fps and matches_exclusion_fingerprints(concise_cand, user_fp, excl_fps):
        return (
            _PreparedOciCand(reject="excluded_or_duplicate", pub_checked=pub_checked, pub_hit=None),
            fw_ok_conv,
        )
    pending = _PendingOciRewrite(
        idx=idx,
        orig_conv=conv if (allow_fallback or not compact) else None,
        concise_conv=None if compact else concise_cand,
        rewritten_code=code,
        is_concise=is_concise,
        allow_fallback=allow_fallback,
        tests=(*row_tests, *extra_tests),
        solution_digest=hashlib.sha256(code.strip().encode()).digest() if require_tests else None,
        prompt_assertions=len(extra_tests),
        user_fp=user_fp,
        concise_body=array("H", c_rendered.record.body_ids),
        concise_mask=bytes(c_rendered.assistant_action_mask),
        concise_scored=c_scored,
    )
    return _PreparedOciCand(pub_checked=pub_checked, pub_hit=None, pending=pending), fw_ok_conv


def _prepare_std_candidate(  # noqa: PLR0913
    *,
    conv: ChatConversation,
    final_conv: ChatConversation,
    converted: bool,
    user_fp: str,
    use_scored_budget: bool,
    max_sft_bucket: int | None,
    is_direct_chat: bool,
    is_sys_think: bool,
    tok: Tokenizer,
    firewall: BenchmarkFirewall | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    compact: bool,
    fw_ok_conv: bool | None = None,
) -> _PreparedStdCand:
    """Pure read-only standard rendering, turn-limit, firewall, and contamination check for forked workers."""
    rendered: TrainingRecord | None = None
    row_scored = 0
    if use_scored_budget or max_sft_bucket is not None:
        render_counter = QuarantineCounter()
        checked = _render_and_check_bucket(tok, final_conv, max_sft_bucket, render_counter)
        if checked is None:
            return _PreparedStdCand(reject=next(iter(render_counter.reasons), "overlength"))
        rendered, row_scored = checked
    if is_direct_chat or is_sys_think:
        chat_counter = QuarantineCounter()
        if not _check_chat_turn_limits_and_repetition(
            final_conv,
            rendered.record.body_ids if rendered is not None else None,
            rendered.assistant_spans if rendered is not None else None,
            is_think_source=is_sys_think,
            counter=chat_counter,
        ):
            return _PreparedStdCand(reject=next(iter(chat_counter.reasons), "assistant_turn_overlength"))
    if fw_ok_conv is None:
        fw_ok_conv = passes_v5_firewall_and_holdout(conv, firewall)
    if not fw_ok_conv or (converted and not passes_v5_firewall_and_holdout(final_conv, firewall)):
        return _PreparedStdCand(reject="firewall_or_holdout")
    pub_checked = public_filter is not None
    pub_hit = (
        public_filter.find_conversations_hit((conv, final_conv) if converted else (conv,))
        if public_filter is not None
        else None
    )
    if pub_hit is not None:
        return _PreparedStdCand(reject="public_benchmark_contamination", pub_checked=True, pub_hit=pub_hit)
    if excl_fps and matches_exclusion_fingerprints(final_conv, user_fp, excl_fps):
        return _PreparedStdCand(reject="excluded_or_duplicate", pub_checked=pub_checked, pub_hit=None)
    pre_body = array("H", rendered.record.body_ids) if rendered is not None else None
    pre_mask = bytes(rendered.assistant_action_mask) if rendered is not None else None
    is_closed_loop = not final_conv.call_only and any(t.role == "tool" for t in final_conv.turns)
    keep_conv = None if (compact and pre_body is not None and pre_mask is not None) else final_conv
    return _PreparedStdCand(
        pub_checked=pub_checked,
        pub_hit=None,
        conv=keep_conv,
        body_ids=pre_body,
        mask=pre_mask,
        row_scored=row_scored,
        has_rendered=rendered is not None,
        is_closed_loop=is_closed_loop,
    )


def _worker_prepare_standard_hf_chunk(  # noqa: PLR0912, PLR0914, PLR0915
    task: tuple[list[tuple[int, Mapping[str, object]]], _HfChunkCfg],
) -> list[_PreparedHfRow]:
    """Adapt, screen, render, and prepare candidate branches for a chunk of HF rows inside a forked worker."""
    shared = _WORKER_RT.shared
    tok = _WORKER_RT.tok
    if shared is None or tok is None:
        raise RuntimeError("HF ingestion worker missing shared state or tokenizer")
    items, cfg = task
    name = cfg.name
    is_direct_chat = name in _DIRECT_CHAT_SMOLTALK_SOURCES
    is_sys_think = name == "smoltalk2_system_think"
    concise_source = name in {"opencodeinstruct", "magicoder_oss"}
    firewall = shared.firewall
    public_filter = shared.public_filter
    excl_fps = shared.excl_fps
    out: list[_PreparedHfRow] = []

    for idx, raw_row in items:
        local_counter = QuarantineCounter()
        conv, code_lang = _adapt_sft_hf_row(name, raw_row, local_counter)
        if conv is None:
            if name not in _SELF_COUNTING_ADAPTERS:
                local_counter.reject("invalid_row")
            out.append(_PreparedHfRow(idx=idx, adapt_reasons=tuple(local_counter.reasons.items()), conv_none=True))
            continue
        adapt_reasons = tuple(local_counter.reasons.items())
        if cfg.use_scored_budget and name == "codefeedback" and code_lang == "python":
            out.append(
                _PreparedHfRow(
                    idx=idx,
                    adapt_reasons=adapt_reasons,
                    conv_none=False,
                    code_lang=code_lang,
                    skip_codefeedback_py=True,
                )
            )
            continue
        if cfg.max_sft_bucket is not None and _conv_text_chars(conv) > cfg.max_sft_bucket * 8:
            out.append(
                _PreparedHfRow(
                    idx=idx,
                    adapt_reasons=adapt_reasons,
                    conv_none=False,
                    code_lang=code_lang,
                    pre_sft_reject="overlength",
                )
            )
            continue
        orig_user_fp = normalize_fingerprint("\n".join(t.content for t in conv.turns if t.role == "user"))
        if orig_user_fp in excl_fps:
            out.append(
                _PreparedHfRow(
                    idx=idx,
                    adapt_reasons=adapt_reasons,
                    conv_none=False,
                    code_lang=code_lang,
                    orig_user_fp=orig_user_fp,
                    orig_excluded=True,
                )
            )
            continue
        final_conv = conv
        converted = False
        user_fp = orig_user_fp
        if is_sys_think:
            prepped = prepare_explicit_think_conversation(conv)
            if prepped is None:
                out.append(
                    _PreparedHfRow(
                        idx=idx,
                        adapt_reasons=adapt_reasons,
                        conv_none=False,
                        code_lang=code_lang,
                        orig_user_fp=orig_user_fp,
                        think_reject="think_format_or_content_rejected",
                    )
                )
                continue
            if prepped is not conv:
                final_conv = prepped
                converted = True
                user_fp = normalize_fingerprint("\n".join(t.content for t in prepped.turns if t.role == "user"))
                if user_fp in excl_fps:
                    out.append(
                        _PreparedHfRow(
                            idx=idx,
                            adapt_reasons=adapt_reasons,
                            conv_none=False,
                            code_lang=code_lang,
                            orig_user_fp=orig_user_fp,
                            converted=True,
                            user_fp=user_fp,
                            conv_excluded=True,
                        )
                    )
                    continue
        if cfg.require_tests and not passes_python_source_review(raw_row):
            out.append(
                _PreparedHfRow(
                    idx=idx,
                    adapt_reasons=adapt_reasons,
                    conv_none=False,
                    code_lang=code_lang,
                    orig_user_fp=orig_user_fp,
                    converted=converted,
                    user_fp=user_fp,
                    rating_reject=True,
                )
            )
            continue
        questions = frozenset(
            normalize_fingerprint(t.content)
            for t in final_conv.turns
            if name == "smoltalk2_magpie" and t.role == "user" and len(t.content.strip()) >= 100
        )
        issue = sft_rejection(name, final_conv)
        must_clean = (
            issue == "python_unused_fixture"
            and cfg.use_scored_budget
            and concise_source
            and code_lang == "python"
        )
        if issue and not must_clean:
            out.append(
                _PreparedHfRow(
                    idx=idx,
                    adapt_reasons=adapt_reasons,
                    conv_none=False,
                    code_lang=code_lang,
                    orig_user_fp=orig_user_fp,
                    converted=converted,
                    user_fp=user_fp,
                    questions=questions,
                    sft_reject=issue,
                )
            )
            continue

        is_concise: bool | None = None
        if cfg.spec_domain == "code" and code_lang == "python":
            is_concise = is_concise_code_conversation(conv)
            can_rewrite = (
                not is_concise
                and cfg.use_scored_budget
                and cfg.opencodeinstruct_concise_share > 0.0
                and concise_source
            )
            if cfg.require_tests or must_clean or can_rewrite:
                row_tests = extract_row_unit_tests(raw_row)
                has_row_tests = bool(row_tests)
                rewritten_conv = (
                    make_concise_python_conversation(conv)
                    if has_row_tests and (must_clean or not is_concise)
                    else None
                )
                has_rewritten = rewritten_conv is not None
                allow_fallback = not (cfg.require_tests or must_clean)
                fw_ok_conv: bool | None = None
                oci_rewritten: _PreparedOciCand | None = None
                oci_orig: _PreparedOciCand | None = None
                std_cand: _PreparedStdCand | None = None
                if rewritten_conv is not None:
                    oci_rewritten, fw_ok_conv = _prepare_oci_candidate(
                        idx=idx,
                        name=name,
                        conv=conv,
                        concise_cand=rewritten_conv,
                        row_tests=row_tests,
                        require_tests=cfg.require_tests,
                        is_concise=True,
                        allow_fallback=allow_fallback,
                        user_fp=user_fp,
                        tok=tok,
                        max_sft_bucket=cfg.max_sft_bucket,
                        firewall=firewall,
                        public_filter=public_filter,
                        excl_fps=excl_fps,
                        compact=cfg.compact,
                        fw_ok_conv=fw_ok_conv,
                    )
                if cfg.require_tests and not must_clean and (is_concise or not cfg.non_concise_already_full):
                    oci_orig, fw_ok_conv = _prepare_oci_candidate(
                        idx=idx,
                        name=name,
                        conv=conv,
                        concise_cand=conv,
                        row_tests=row_tests,
                        require_tests=True,
                        is_concise=is_concise,
                        allow_fallback=False,
                        user_fp=user_fp,
                        tok=tok,
                        max_sft_bucket=cfg.max_sft_bucket,
                        firewall=firewall,
                        public_filter=public_filter,
                        excl_fps=excl_fps,
                        compact=cfg.compact,
                        fw_ok_conv=fw_ok_conv,
                    )
                if not cfg.require_tests and not must_clean and not cfg.non_concise_already_full:
                    std_cand = _prepare_std_candidate(
                        conv=conv,
                        final_conv=final_conv,
                        converted=converted,
                        user_fp=user_fp,
                        use_scored_budget=cfg.use_scored_budget,
                        max_sft_bucket=cfg.max_sft_bucket,
                        is_direct_chat=is_direct_chat,
                        is_sys_think=is_sys_think,
                        tok=tok,
                        firewall=firewall,
                        public_filter=public_filter,
                        excl_fps=excl_fps,
                        compact=cfg.compact,
                        fw_ok_conv=fw_ok_conv,
                    )
                out.append(
                    _PreparedHfRow(
                        idx=idx,
                        adapt_reasons=adapt_reasons,
                        conv_none=False,
                        code_lang=code_lang,
                        orig_user_fp=orig_user_fp,
                        converted=converted,
                        user_fp=user_fp,
                        questions=questions,
                        must_clean=must_clean,
                        is_py_code_branch=True,
                        is_concise=is_concise,
                        has_row_tests=has_row_tests,
                        has_rewritten=has_rewritten,
                        oci_rewritten=oci_rewritten,
                        oci_orig=oci_orig,
                        std_cand=std_cand,
                    )
                )
                continue

        std_cand = _prepare_std_candidate(
            conv=conv,
            final_conv=final_conv,
            converted=converted,
            user_fp=user_fp,
            use_scored_budget=cfg.use_scored_budget,
            max_sft_bucket=cfg.max_sft_bucket,
            is_direct_chat=is_direct_chat,
            is_sys_think=is_sys_think,
            tok=tok,
            firewall=firewall,
            public_filter=public_filter,
            excl_fps=excl_fps,
            compact=cfg.compact,
        )
        out.append(
            _PreparedHfRow(
                idx=idx,
                adapt_reasons=adapt_reasons,
                conv_none=False,
                code_lang=code_lang,
                orig_user_fp=orig_user_fp,
                converted=converted,
                user_fp=user_fp,
                questions=questions,
                is_concise=is_concise,
                std_cand=std_cand,
            )
        )
    return out


def _standard_hf_budget_reached(  # noqa: PLR0913
    counts: _StandardSourceCounts,
    *,
    use_scored_budget: bool,
    split_magicoder: bool,
    eff_limit: int,
    py_limit: int,
    non_py_limit: int,
) -> bool:
    """Return True when the active row or scored-token budget for one HF source is satisfied."""
    if not use_scored_budget:
        return counts.kept >= eff_limit
    if split_magicoder:
        return counts.kept_py >= py_limit and counts.kept_non_py >= non_py_limit
    return counts.kept_scored >= eff_limit


def _collect_chunk_python_tests(
    prepared_batches: Sequence[Sequence[_PreparedHfRow]],
    verdict_cache: Mapping[tuple[str, tuple[str, ...]], PythonTestReceipt],
) -> list[tuple[str, tuple[str, ...]]]:
    """Collect unique uncached `(code, tests)` pairs across all prepared Python candidates in a chunk."""
    needed: list[tuple[str, tuple[str, ...]]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set(verdict_cache)
    for batch in prepared_batches:
        for item in batch:
            if not item.is_py_code_branch:
                continue
            for cand in (item.oci_rewritten, item.oci_orig):
                if cand is not None and cand.pending is not None:
                    key = (cand.pending.rewritten_code, cand.pending.tests)
                    if key not in seen:
                        seen.add(key)
                        needed.append(key)
    return needed


def _replay_prepared_hf_item(  # noqa: PLR0911, PLR0912, PLR0913, PLR0915
    item: _PreparedHfRow,
    *,
    name: str,
    spec_domain: str,
    split_magicoder: bool,
    concise_source: bool,
    require_tests: bool,
    opencodeinstruct_concise_share: float,
    eff_limit: int,
    py_limit: int,
    non_py_limit: int,
    non_concise_py_limit: int,
    tok: Tokenizer,
    max_sft_bucket: int | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    seen_questions: set[str],
    counter: QuarantineCounter,
    compact: bool,
    rows: list[PostTrainRow],
    counts: _StandardSourceCounts,
    pending_oci: list[_PendingOciRewrite],
    pending_oci_tokens: int,
    verdict_cache: Mapping[tuple[str, tuple[str, ...]], PythonTestReceipt],
    python_verifier: PythonVerifier | None = None,
) -> int:
    """Replay one prepared HF row sequentially and return updated `pending_oci_tokens`."""
    _apply_reasons(counter, item.adapt_reasons)
    if item.conv_none:
        return pending_oci_tokens
    if item.skip_codefeedback_py:
        counter.reject("python_skipped_for_non_python_quota")
        return pending_oci_tokens
    if split_magicoder and item.code_lang == "python" and counts.kept_py >= py_limit:
        counter.reject("python_quota_full")
        return pending_oci_tokens
    if split_magicoder and item.code_lang != "python" and counts.kept_non_py >= non_py_limit:
        counter.reject("non_python_quota_full")
        return pending_oci_tokens
    if item.pre_sft_reject is not None:
        counter.reject(item.pre_sft_reject)
        return pending_oci_tokens
    if item.orig_excluded or item.orig_user_fp in sft_fps:
        counter.reject("excluded_or_duplicate")
        return pending_oci_tokens
    if item.think_reject is not None:
        counter.reject(item.think_reject)
        return pending_oci_tokens
    if item.converted and (item.conv_excluded or item.user_fp in sft_fps):
        counter.reject("excluded_or_duplicate")
        return pending_oci_tokens
    if item.rating_reject:
        counter.reject("missing_or_low_python_ratings")
        return pending_oci_tokens
    if item.questions and not seen_questions.isdisjoint(item.questions):
        counter.reject("duplicate_user_turn")
        return pending_oci_tokens
    if item.sft_reject is not None:
        counter.reject(item.sft_reject)
        return pending_oci_tokens

    if item.is_py_code_branch:
        non_concise_full = (counts.kept_py_for_concise - counts.kept_concise_py) >= non_concise_py_limit
        want_concise = (
            non_concise_full
            or counts.kept_py_for_concise == 0
            or (counts.kept_concise_py / float(counts.kept_py_for_concise)) < opencodeinstruct_concise_share
        )
        has_rt = item.has_row_tests if (require_tests or item.must_clean or want_concise) else False
        rewrite = item.must_clean or (want_concise and not item.is_concise)
        chosen_oci: _PreparedOciCand | None = None
        if rewrite and has_rt and item.has_rewritten:
            chosen_oci = item.oci_rewritten
        elif item.must_clean:
            counter.reject("python_unused_fixture")
            return pending_oci_tokens
        elif require_tests and (item.is_concise or not non_concise_full):
            chosen_oci = item.oci_orig
        if chosen_oci is not None:
            if chosen_oci.pub_checked and public_filter is not None:
                _ = public_filter.record_check(chosen_oci.pub_hit, source=name, row_id=f"{name}:{item.idx}")
            if chosen_oci.reject is not None:
                counter.reject(chosen_oci.reject)
            elif chosen_oci.pending is not None:
                pending_oci.append(chosen_oci.pending)
                pending_oci_tokens += chosen_oci.pending.concise_scored
            flush_budget_reached = (
                counts.kept_py + pending_oci_tokens >= py_limit
                if split_magicoder
                else counts.kept_scored + pending_oci_tokens >= eff_limit
            )
            if len(pending_oci) >= _OCI_TEST_VERIFY_BATCH_SIZE or (pending_oci and flush_budget_reached):
                _flush_oci_rewrite_batch(
                    pending_oci,
                    source_name=name,
                    split_magicoder=split_magicoder,
                    tok=tok,
                    eff_limit=eff_limit,
                    py_limit=py_limit,
                    non_concise_py_limit=non_concise_py_limit,
                    max_sft_bucket=max_sft_bucket,
                    excl_fps=excl_fps,
                    sft_fps=sft_fps,
                    counter=counter,
                    compact=compact,
                    rows=rows,
                    counts=counts,
                    verdict_cache=verdict_cache,
                    python_verifier=python_verifier,
                )
                return 0
            return pending_oci_tokens
        if non_concise_full:
            counter.reject("missing_unit_tests_for_concise_rewrite" if not has_rt else "non_concise_quota_full")
            return pending_oci_tokens

    std = item.std_cand
    if std is None:
        raise RuntimeError(f"Prepared HF row {name}:{item.idx} missing standard candidate")
    if std.pub_checked and public_filter is not None:
        _ = public_filter.record_check(std.pub_hit, source=name, row_id=f"{name}:{item.idx}")
    if std.reject is not None:
        counter.reject(std.reject)
        return pending_oci_tokens
    rows.append(
        PostTrainRow(
            row_id=f"{name}:{item.idx}",
            group_id=f"{name}:{item.idx}",
            domain=spec_domain,
            source=name,
            conversation=std.conv,
            code_lang=item.code_lang,
            body_ids=std.body_ids,
            assistant_action_mask=std.mask,
            user_fp=item.user_fp,
            is_closed_tool_loop=std.is_closed_loop,
            is_concise_code=item.is_concise,
            scored_tokens=std.row_scored if std.has_rendered else None,
        )
    )
    sft_fps.add(item.user_fp)
    seen_questions.update(item.questions)
    counts.kept += 1
    if std.has_rendered:
        counts.kept_scored += std.row_scored
        if spec_domain == "code" and item.code_lang == "python" and concise_source:
            counts.kept_py_for_concise += std.row_scored
            if item.is_concise:
                counts.kept_concise_py += std.row_scored
        if split_magicoder:
            if item.code_lang == "python":
                counts.kept_py += std.row_scored
            else:
                counts.kept_non_py += std.row_scored
    return pending_oci_tokens


def _ingest_standard_hf_source_parallel(  # noqa: PLR0912, PLR0913, PLR0914
    tok: Tokenizer,
    *,
    pool: ProcessPool,
    workers: int,
    name: str,
    spec: SourceSpec,
    stream: Iterator[Mapping[str, object]],
    use_scored_budget: bool,
    split_magicoder: bool,
    eff_limit: int,
    py_limit: int,
    non_py_limit: int,
    opencodeinstruct_concise_share: float,
    require_tested_imported_code: bool,
    max_sft_bucket: int | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    counter: QuarantineCounter,
    compact: bool,
    rows: list[PostTrainRow],
    python_verifier: PythonVerifier | None = None,
) -> _StandardSourceCounts:
    """Chunked Stage-A (fork workers) + Stage-B (parallel Python tests) + Stage-C (exact sequential replay)."""
    counts = _StandardSourceCounts()
    py_concise_budget_base = py_limit if split_magicoder else eff_limit
    non_concise_py_limit = (
        max(0, round(py_concise_budget_base * (1.0 - opencodeinstruct_concise_share)))
        if (use_scored_budget and opencodeinstruct_concise_share > 0.0)
        else py_concise_budget_base
    )
    pending_oci: list[_PendingOciRewrite] = []
    pending_oci_tokens = 0
    concise_source = name in {"opencodeinstruct", "magicoder_oss"}
    seen_questions: set[str] = set()
    require_tests = require_tested_imported_code and spec.domain == "code"
    verdict_cache: dict[tuple[str, tuple[str, ...]], PythonTestReceipt] = {}
    enum_stream = enumerate(stream)
    done = False

    while not done:
        if _standard_hf_budget_reached(
            counts,
            use_scored_budget=use_scored_budget,
            split_magicoder=split_magicoder,
            eff_limit=eff_limit,
            py_limit=py_limit,
            non_py_limit=non_py_limit,
        ):
            break

        if require_tests:
            rem_tok = max(0, eff_limit - counts.kept_scored)
            chunk_size = 2_048 if rem_tok < 500_000 else 16_384
        elif use_scored_budget:
            rem_tok = max(0, eff_limit - counts.kept_scored)
            chunk_size = 1_024 if rem_tok < 150_000 else max(2_048, workers * 128)
        else:
            chunk_size = max(256, min(2_048, max(1, eff_limit - counts.kept) * 4))

        raw_chunk = list(itertools.islice(enum_stream, chunk_size))
        if not raw_chunk:
            break

        non_concise_already_full = (counts.kept_py_for_concise - counts.kept_concise_py) >= non_concise_py_limit
        chunk_cfg = _HfChunkCfg(
            name=name,
            spec_domain=spec.domain,
            use_scored_budget=use_scored_budget,
            split_magicoder=split_magicoder,
            opencodeinstruct_concise_share=opencodeinstruct_concise_share,
            require_tests=require_tests,
            max_sft_bucket=max_sft_bucket,
            compact=compact,
            non_concise_already_full=non_concise_already_full,
        )
        n_slices = min(len(raw_chunk), workers * 2)
        step = (len(raw_chunk) + n_slices - 1) // n_slices
        worker_tasks = [(raw_chunk[pos : pos + step], chunk_cfg) for pos in range(0, len(raw_chunk), step)]
        prepared_batches = pool.map(_worker_prepare_standard_hf_chunk, worker_tasks)

        # Stage B: collect and execute all candidate Python test batches in parallel across containers/cores.
        if require_tests or concise_source:
            needed_tests = _collect_chunk_python_tests(prepared_batches, verdict_cache)
            if needed_tests:
                counts.verifier_elapsed_s += _run_python_test_batches_parallel(
                    needed_tests,
                    verdict_cache=verdict_cache,
                    python_verifier=python_verifier,
                )

        # Stage C: exact sequential replay preserving all quotas, dedup, quarantine counts, and 64-item flushes.
        for batch in prepared_batches:
            for item in batch:
                if _standard_hf_budget_reached(
                    counts,
                    use_scored_budget=use_scored_budget,
                    split_magicoder=split_magicoder,
                    eff_limit=eff_limit,
                    py_limit=py_limit,
                    non_py_limit=non_py_limit,
                ):
                    done = True
                    break
                pending_oci_tokens = _replay_prepared_hf_item(
                    item,
                    name=name,
                    spec_domain=spec.domain,
                    split_magicoder=split_magicoder,
                    concise_source=concise_source,
                    require_tests=require_tests,
                    opencodeinstruct_concise_share=opencodeinstruct_concise_share,
                    eff_limit=eff_limit,
                    py_limit=py_limit,
                    non_py_limit=non_py_limit,
                    non_concise_py_limit=non_concise_py_limit,
                    tok=tok,
                    max_sft_bucket=max_sft_bucket,
                    public_filter=public_filter,
                    excl_fps=excl_fps,
                    sft_fps=sft_fps,
                    seen_questions=seen_questions,
                    counter=counter,
                    compact=compact,
                    rows=rows,
                    counts=counts,
                    pending_oci=pending_oci,
                    pending_oci_tokens=pending_oci_tokens,
                    verdict_cache=verdict_cache,
                    python_verifier=python_verifier,
                )
            if done:
                break

        if pending_oci:
            keep_keys = {(p.rewritten_code, p.tests) for p in pending_oci}
            verdict_cache = {k: v for k, v in verdict_cache.items() if k in keep_keys}
        else:
            verdict_cache.clear()

    if pending_oci and (counts.kept_py < py_limit if split_magicoder else counts.kept_scored < eff_limit):
        _flush_oci_rewrite_batch(
            pending_oci,
            source_name=name,
            split_magicoder=split_magicoder,
            tok=tok,
            eff_limit=eff_limit,
            py_limit=py_limit,
            non_concise_py_limit=non_concise_py_limit,
            max_sft_bucket=max_sft_bucket,
            excl_fps=excl_fps,
            sft_fps=sft_fps,
            counter=counter,
            compact=compact,
            rows=rows,
            counts=counts,
            verdict_cache=verdict_cache,
            python_verifier=python_verifier,
        )
    return counts


def _ingest_standard_hf_source(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    name: str,
    spec: SourceSpec,
    stream: Iterator[Mapping[str, object]],
    use_scored_budget: bool,
    split_magicoder: bool,
    eff_limit: int,
    py_limit: int,
    non_py_limit: int,
    opencodeinstruct_concise_share: float,
    require_tested_imported_code: bool,
    max_sft_bucket: int | None,
    firewall: BenchmarkFirewall | None,
    public_filter: PublicBenchmarkContaminationFilter | None,
    excl_fps: frozenset[str],
    sft_fps: set[str],
    counter: QuarantineCounter,
    compact: bool,
    rows: list[PostTrainRow],
    pool: ProcessPool | None = None,
    workers: int = 1,
    python_verifier: PythonVerifier | None = None,
) -> _StandardSourceCounts:
    """Stream, filter, optionally rewrite/test, and collect rows for one standard SFT HF source."""
    require_tests = require_tested_imported_code and spec.domain == "code"
    if require_tests and (not use_scored_budget or name != "opencodeinstruct"):
        raise ValueError(f"Tested code requires scored OpenCodeInstruct ingestion, got {name!r}")
    concise_source = name in {"opencodeinstruct", "magicoder_oss"}
    if pool is not None and workers > 1:
        return _ingest_standard_hf_source_parallel(
            tok,
            pool=pool,
            workers=workers,
            name=name,
            spec=spec,
            stream=stream,
            use_scored_budget=use_scored_budget,
            split_magicoder=split_magicoder,
            eff_limit=eff_limit,
            py_limit=py_limit,
            non_py_limit=non_py_limit,
            opencodeinstruct_concise_share=opencodeinstruct_concise_share,
            require_tested_imported_code=require_tested_imported_code,
            max_sft_bucket=max_sft_bucket,
            public_filter=public_filter,
            excl_fps=excl_fps,
            sft_fps=sft_fps,
            counter=counter,
            compact=compact,
            rows=rows,
            python_verifier=python_verifier,
        )
    counts = _StandardSourceCounts()
    py_concise_budget_base = py_limit if split_magicoder else eff_limit
    non_concise_py_limit = (
        max(0, round(py_concise_budget_base * (1.0 - opencodeinstruct_concise_share)))
        if (use_scored_budget and opencodeinstruct_concise_share > 0.0)
        else py_concise_budget_base
    )
    pending_oci: list[_PendingOciRewrite] = []
    pending_oci_tokens = 0
    is_direct_chat = name in _DIRECT_CHAT_SMOLTALK_SOURCES
    is_sys_think = name == "smoltalk2_system_think"
    concise_source = name in {"opencodeinstruct", "magicoder_oss"}
    seen_questions: set[str] = set()

    for idx, raw_row in enumerate(stream):
        if use_scored_budget:
            if split_magicoder and counts.kept_py >= py_limit and counts.kept_non_py >= non_py_limit:
                break
            if not split_magicoder and counts.kept_scored >= eff_limit:
                break
        elif counts.kept >= eff_limit:
            break

        prechecked = _adapt_and_precheck_hf_row(
            name,
            raw_row,
            use_scored_budget=use_scored_budget,
            split_magicoder=split_magicoder,
            py_limit=py_limit,
            non_py_limit=non_py_limit,
            counts=counts,
            max_sft_bucket=max_sft_bucket,
            excl_fps=excl_fps,
            sft_fps=sft_fps,
            is_sys_think=is_sys_think,
            counter=counter,
        )
        if prechecked is None:
            continue
        conv, final_conv, code_lang, converted, user_fp = prechecked
        if require_tests and not passes_python_source_review(raw_row):
            counter.reject("missing_or_low_python_ratings")
            continue
        # A synthetic dialogue can splice a popular exercise into otherwise
        # unrelated conversations. The whole-dialogue fingerprint misses it.
        questions = {
            normalize_fingerprint(t.content)
            for t in final_conv.turns
            if name == "smoltalk2_magpie" and t.role == "user" and len(t.content.strip()) >= 100
        }
        if not seen_questions.isdisjoint(questions):
            counter.reject("duplicate_user_turn")
            continue
        issue = sft_rejection(name, final_conv)
        must_clean = issue == "python_unused_fixture" and use_scored_budget and concise_source and code_lang == "python"
        if issue and not must_clean:
            counter.reject(issue)
            continue
        is_concise: bool | None = None

        if spec.domain == "code" and code_lang == "python":
            is_concise = is_concise_code_conversation(conv)
            can_rewrite = not is_concise and use_scored_budget and opencodeinstruct_concise_share > 0.0 and concise_source
            if require_tests or must_clean or can_rewrite:
                non_concise_full = (counts.kept_py_for_concise - counts.kept_concise_py) >= non_concise_py_limit
                want_concise = (
                    non_concise_full
                    or counts.kept_py_for_concise == 0
                    or (counts.kept_concise_py / float(counts.kept_py_for_concise)) < opencodeinstruct_concise_share
                )
                row_tests = extract_row_unit_tests(raw_row) if (require_tests or must_clean or want_concise) else ()
                rewrite = must_clean or (want_concise and not is_concise)
                concise_cand = make_concise_python_conversation(conv) if rewrite and row_tests else None
                if must_clean and concise_cand is None:
                    counter.reject("python_unused_fixture")
                    continue
                if require_tests and concise_cand is None and (is_concise or not non_concise_full):
                    concise_cand = conv
                if concise_cand is not None:
                    pending_item = _try_make_pending_oci_rewrite(
                        idx=idx,
                        name=name,
                        conv=conv,
                        concise_cand=concise_cand,
                        row_tests=row_tests,
                        require_tests=require_tests,
                        is_concise=is_concise or concise_cand is not conv,
                        allow_fallback=not (require_tests or must_clean),
                        user_fp=user_fp,
                        tok=tok,
                        max_sft_bucket=max_sft_bucket,
                        firewall=firewall,
                        public_filter=public_filter,
                        excl_fps=excl_fps,
                        counter=counter,
                    )
                    if pending_item is not None:
                        pending_oci.append(pending_item)
                        pending_oci_tokens += pending_item.concise_scored
                    flush_budget_reached = (
                        counts.kept_py + pending_oci_tokens >= py_limit
                        if split_magicoder
                        else counts.kept_scored + pending_oci_tokens >= eff_limit
                    )
                    if len(pending_oci) >= _OCI_TEST_VERIFY_BATCH_SIZE or (pending_oci and flush_budget_reached):
                        _flush_oci_rewrite_batch(
                            pending_oci,
                            source_name=name,
                            split_magicoder=split_magicoder,
                            tok=tok,
                            eff_limit=eff_limit,
                            py_limit=py_limit,
                            non_concise_py_limit=non_concise_py_limit,
                            max_sft_bucket=max_sft_bucket,
                            excl_fps=excl_fps,
                            sft_fps=sft_fps,
                            counter=counter,
                            compact=compact,
                            rows=rows,
                            counts=counts,
                            python_verifier=python_verifier,
                        )
                        pending_oci_tokens = 0
                    continue
                if non_concise_full:
                    counter.reject(
                        "missing_unit_tests_for_concise_rewrite" if not row_tests else "non_concise_quota_full"
                    )
                    continue

        rendered: TrainingRecord | None = None
        row_scored = 0
        if use_scored_budget or max_sft_bucket is not None:
            checked = _render_and_check_bucket(tok, final_conv, max_sft_bucket, counter)
            if checked is None:
                continue
            rendered, row_scored = checked
        if (is_direct_chat or is_sys_think) and not _check_chat_turn_limits_and_repetition(
            final_conv,
            rendered.record.body_ids if rendered is not None else None,
            rendered.assistant_spans if rendered is not None else None,
            is_think_source=is_sys_think,
            counter=counter,
        ):
            continue
        if not passes_v5_firewall_and_holdout(conv, firewall) or (
            converted and not passes_v5_firewall_and_holdout(final_conv, firewall)
        ):
            counter.reject("firewall_or_holdout")
            continue
        if (
            public_filter is not None
            and public_filter.check_conversations(
                (conv, final_conv) if converted else (conv,),
                source=name,
                row_id=f"{name}:{idx}",
            )
            is not None
        ):
            counter.reject("public_benchmark_contamination")
            continue
        if excl_fps and matches_exclusion_fingerprints(final_conv, user_fp, excl_fps):
            counter.reject("excluded_or_duplicate")
            continue

        pre_body: Sequence[int] | None = array("H", rendered.record.body_ids) if rendered is not None else None
        pre_mask: Sequence[bool] | bytes | None = (
            bytes(rendered.assistant_action_mask) if rendered is not None else None
        )
        is_closed_loop = not final_conv.call_only and any(t.role == "tool" for t in final_conv.turns)
        rows.append(
            PostTrainRow(
                row_id=f"{name}:{idx}",
                group_id=f"{name}:{idx}",
                domain=spec.domain,
                source=name,
                conversation=None if (compact and pre_body is not None and pre_mask is not None) else final_conv,
                code_lang=code_lang,
                body_ids=pre_body,
                assistant_action_mask=pre_mask,
                user_fp=user_fp,
                is_closed_tool_loop=is_closed_loop,
                is_concise_code=is_concise,
                scored_tokens=row_scored if rendered is not None else None,
            )
        )
        sft_fps.add(user_fp)
        seen_questions.update(questions)
        counts.kept += 1
        if rendered is not None:
            counts.kept_scored += row_scored
            if spec.domain == "code" and code_lang == "python" and concise_source:
                counts.kept_py_for_concise += row_scored
                if is_concise:
                    counts.kept_concise_py += row_scored
            if split_magicoder:
                if code_lang == "python":
                    counts.kept_py += row_scored
                else:
                    counts.kept_non_py += row_scored

    if pending_oci and (counts.kept_py < py_limit if split_magicoder else counts.kept_scored < eff_limit):
        _flush_oci_rewrite_batch(
            pending_oci,
            source_name=name,
            split_magicoder=split_magicoder,
            tok=tok,
            eff_limit=eff_limit,
            py_limit=py_limit,
            non_concise_py_limit=non_concise_py_limit,
            max_sft_bucket=max_sft_bucket,
            excl_fps=excl_fps,
            sft_fps=sft_fps,
            counter=counter,
            compact=compact,
            rows=rows,
            counts=counts,
            python_verifier=python_verifier,
        )
    return counts


def ingest_pinned_hf_sources(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    tok: Tokenizer,
    *,
    target_rows_per_source: Mapping[str, int] | None = None,
    target_scored_tokens_per_source: Mapping[str, int] | None = None,
    magicoder_python_target: int | None = None,
    magicoder_non_python_target: int | None = None,
    opencodeinstruct_concise_share: float = 0.40,
    require_tested_imported_code: bool = False,
    max_sft_bucket: int | None = None,
    target_pref_pairs: int,
    pref_slot_len: int = 2048,
    firewall: BenchmarkFirewall | None = None,
    public_filter: PublicBenchmarkContaminationFilter | None = None,
    excluded_fingerprints: frozenset[str] | None = None,
    seen_sft_prompt_fps: set[str] | None = None,
    seen_pair_fps: set[str] | None = None,
    loader: DatasetLoader = _load_hf_stream,
    python_verifier: PythonVerifier | None = None,
    seed: int = 42,
    shuffle_buffer_size: int = DEFAULT_HF_SHUFFLE_BUFFER,
    shortfalls_out: dict[str, int] | None = None,
    verification_receipts_out: list[dict[str, object]] | None = None,
    compact: bool = False,
    pool: ProcessPool | None = None,
    workers: int = 1,
) -> tuple[list[PostTrainRow], list[PreferencePair], dict[str, str], dict[str, dict[str, object]]]:
    """Stream pinned HF datasets with deterministic shuffle buffers, v5 cleaning/verification, and same-domain redistribution."""
    rows: list[PostTrainRow] = []
    pairs: list[PreferencePair] = []
    pair_fps: set[str] = set() if seen_pair_fps is None else seen_pair_fps
    excl_fps: frozenset[str] = frozenset() if excluded_fingerprints is None else excluded_fingerprints
    sft_fps: set[str] = set() if seen_sft_prompt_fps is None else seen_sft_prompt_fps
    consumed_revs: dict[str, str] = {}
    quarantine_stats: dict[str, dict[str, object]] = {}

    use_scored_budget = target_scored_tokens_per_source is not None
    source_limits = (
        target_scored_tokens_per_source
        if target_scored_tokens_per_source is not None
        else (target_rows_per_source or {})
    )

    # Track same-domain HF shortfalls so exhausted sources redistribute strictly to compatible HF sources.
    domain_shortfall: dict[str, int] = {}
    code_py_shortfall = 0
    code_non_py_shortfall = 0

    for name, base_limit in source_limits.items():
        spec = POSTTRAIN_SOURCES[name]
        eff_limit = base_limit
        py_limit = 0
        non_py_limit = 0
        split_magicoder = (
            use_scored_budget
            and name == "magicoder_oss"
            and (magicoder_python_target is not None or magicoder_non_python_target is not None)
        )
        if use_scored_budget:
            if spec.domain == "code":
                if split_magicoder:
                    py_limit = max(0, magicoder_python_target or 0) + code_py_shortfall
                    non_py_limit = max(0, magicoder_non_python_target or 0) + code_non_py_shortfall
                    code_py_shortfall = 0
                    code_non_py_shortfall = 0
                    eff_limit = py_limit + non_py_limit
                elif name == "opencodeinstruct":
                    eff_limit = base_limit + code_py_shortfall + code_non_py_shortfall
                    code_py_shortfall = 0
                    code_non_py_shortfall = 0
                elif name == "codefeedback":
                    eff_limit = base_limit + code_non_py_shortfall
                    code_non_py_shortfall = 0
            else:
                eff_limit = base_limit + domain_shortfall.pop(spec.domain, 0)
        if eff_limit <= 0:
            continue
        tests_code = require_tested_imported_code or (
            name in {"opencodeinstruct", "magicoder_oss"} and use_scored_budget and opencodeinstruct_concise_share > 0.0
        )
        if spec.domain == "code" and tests_code and python_verifier is None and modal.is_local():
            raise RuntimeError(
                "Refusing to execute untrusted external HF dataset Python tests locally. "
                + "Run the build on Modal with the isolated verifier."
            )

        counter = QuarantineCounter()
        kept = 0
        kept_scored = 0
        kept_py = 0
        kept_non_py = 0
        kept_concise_py = 0
        openmath_src_tokens: dict[str, int] | None = None

        stream = _iter_shuffled_stream(
            loader(spec), seed=seed, tag=name, buffer_size=shuffle_buffer_size
        )

        src_counts: _StandardSourceCounts | None = None
        if use_scored_budget and name == "openmathinstruct2":
            om_rows, kept_scored, openmath_src_tokens = _ingest_openmath_scored(
                tok,
                stream=stream,
                eff_limit=eff_limit,
                max_sft_bucket=max_sft_bucket,
                firewall=firewall,
                public_filter=public_filter,
                excl_fps=excl_fps,
                sft_fps=sft_fps,
                counter=counter,
                compact=compact,
                pool=pool,
                workers=workers,
            )
            rows.extend(om_rows)
            kept = len(om_rows)
        else:
            src_counts = _ingest_standard_hf_source(
                tok,
                name=name,
                spec=spec,
                stream=stream,
                use_scored_budget=use_scored_budget,
                split_magicoder=split_magicoder,
                eff_limit=eff_limit,
                py_limit=py_limit,
                non_py_limit=non_py_limit,
                opencodeinstruct_concise_share=opencodeinstruct_concise_share,
                require_tested_imported_code=require_tested_imported_code,
                max_sft_bucket=max_sft_bucket,
                firewall=firewall,
                public_filter=public_filter,
                excl_fps=excl_fps,
                sft_fps=sft_fps,
                counter=counter,
                compact=compact,
                rows=rows,
                pool=pool,
                workers=workers,
                python_verifier=python_verifier,
            )
            kept = src_counts.kept
            kept_scored = src_counts.kept_scored
            kept_py = src_counts.kept_py
            kept_non_py = src_counts.kept_non_py
            kept_concise_py = src_counts.kept_concise_py

        if use_scored_budget:
            if split_magicoder:
                py_sf = max(0, py_limit - kept_py)
                non_py_sf = max(0, non_py_limit - kept_non_py)
                code_py_shortfall += py_sf
                code_non_py_shortfall += non_py_sf
                if shortfalls_out is not None:
                    if py_sf > 0:
                        shortfalls_out["magicoder_oss_python"] = py_sf
                    if non_py_sf > 0:
                        shortfalls_out["magicoder_oss_non_python"] = non_py_sf
            elif kept_scored < eff_limit:
                sf = eff_limit - kept_scored
                if shortfalls_out is not None:
                    shortfalls_out[name] = sf
                if name == "codefeedback":
                    code_non_py_shortfall += sf
                elif name == "opencodeinstruct":
                    code_py_shortfall += sf
                else:
                    domain_shortfall[spec.domain] = domain_shortfall.get(spec.domain, 0) + sf

        if kept > 0:
            consumed_revs[name] = spec.hf_revision
        q_entry: dict[str, object] = {"accepted": kept, "rejected": dict(counter.reasons)}
        if src_counts is not None and src_counts.verifier_elapsed_s:
            q_entry["verifier_elapsed_s"] = round(src_counts.verifier_elapsed_s, 3)
        if src_counts is not None and src_counts.exit_reason_counts:
            q_entry["python_verifier_seeds"] = list(PYTHON_VERIFIER_SEEDS)
            q_entry["python_exit_reasons"] = dict(sorted(src_counts.exit_reason_counts.items()))
            q_entry["python_unresolved_count"] = sum(
                cnt for rsn, cnt in src_counts.exit_reason_counts.items() if rsn in UNRESOLVED_PYTHON_EXIT_REASONS
            )
            if verification_receipts_out is not None:
                verification_receipts_out.extend(src_counts.verification_receipts)
        if use_scored_budget:
            q_entry["scored_tokens"] = kept_scored
            if openmath_src_tokens is not None:
                q_entry["openmath_source_tokens"] = dict(openmath_src_tokens)
                om_total_tok = sum(openmath_src_tokens.values())
                om_gsm_tok = openmath_src_tokens.get("augmented_gsm8k", 0)
                q_entry["gsm_derived_token_share"] = (
                    round(om_gsm_tok / float(om_total_tok), 5) if om_total_tok > 0 else 0.0
                )
            if name == "opencodeinstruct" and opencodeinstruct_concise_share > 0.0:
                q_entry["concise_scored_tokens"] = kept_concise_py
            if name == "opencodeinstruct" and require_tested_imported_code:
                if src_counts is None or src_counts.tested_rows != kept or src_counts.tested_scored != kept_scored:
                    raise ValueError("Imported code bypassed Python verification")
                q_entry["tested_rows"] = src_counts.tested_rows
                q_entry["tested_scored_tokens"] = src_counts.tested_scored
                q_entry["prompt_tested_rows"] = src_counts.prompt_tested_rows
                q_entry["prompt_assertions"] = src_counts.prompt_assertions
                q_entry["distinct_solutions"] = len(src_counts.solution_counts)
                q_entry["max_solution_repeats"] = max(src_counts.solution_counts.values(), default=0)
            if split_magicoder:
                q_entry["python_scored_tokens"] = kept_py
                q_entry["non_python_scored_tokens"] = kept_non_py
                if opencodeinstruct_concise_share > 0.0:
                    q_entry["concise_python_scored_tokens"] = kept_concise_py
        quarantine_stats[name] = q_entry

    # Collect post-dedup packable preference survivors ONLY when `target_pref_pairs > 0`.
    if target_pref_pairs > 0:
        pref_targets: tuple[tuple[str, int], ...] = (
            ("ultrafeedback", round(target_pref_pairs * 0.50)),
            ("orca_dpo", round(target_pref_pairs * 0.25)),
        )
        for p_name, p_limit in pref_targets:
            if p_limit <= 0:
                continue
            spec = POSTTRAIN_SOURCES[p_name]
            counter = QuarantineCounter()
            kept_p = 0
            p_stream = _iter_shuffled_stream(
                loader(spec), seed=seed, tag=p_name, buffer_size=shuffle_buffer_size
            )
            for raw_row in p_stream:
                if kept_p >= p_limit:
                    break
                pair = adapt_pair(
                    raw_row,
                    source=p_name,
                    tok=tok,
                    max_slot_len=pref_slot_len,
                    counter=counter,
                )
                if pair is None:
                    continue
                p_fp = normalize_fingerprint("\n".join(t.content for t in pair.prompt_turns if t.role == "user"))
                if (
                    (excl_fps and matches_pair_exclusion_fingerprints(pair, p_fp, excl_fps))
                    or p_fp in sft_fps
                    or p_fp in pair_fps
                ):
                    counter.reject("duplicate_or_excluded_pair")
                    continue
                if not passes_v5_firewall_and_holdout(pair.chosen_conversation, firewall):
                    counter.reject("firewall_or_holdout")
                    continue
                if not passes_v5_firewall_and_holdout(pair.rejected_conversation, firewall):
                    counter.reject("firewall_or_holdout")
                    continue
                if (
                    public_filter is not None
                    and public_filter.check_conversations(
                        (pair.chosen_conversation, pair.rejected_conversation),
                        source=p_name,
                        row_id=pair.pair_id,
                    )
                    is not None
                ):
                    counter.reject("public_benchmark_contamination")
                    continue
                pair_fps.add(p_fp)
                pairs.append(pair)
                kept_p += 1
            if kept_p > 0:
                consumed_revs[p_name] = spec.hf_revision
            quarantine_stats[p_name] = {"accepted": kept_p, "rejected": dict(counter.reasons)}

    return rows, pairs, consumed_revs, quarantine_stats


def validate_production_release(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    manifest: PostTrainManifest,
    *,
    data_cfg: PostTrainDataConfig,
    min_sft_positions: int | None = None,
    min_sft_scored_tokens: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    include_long_buckets: bool | None = None,
    enforce_domain_shares: bool = True,
    batch_positions: int | None = None,
    build_dir: Path | None = None,
    meta_by_bucket: Mapping[int, Sequence[dict[str, object]]] | None = None,
) -> int | None:
    """Enforce production SFT volume, complete schedulable batches, domain shares, local caps, and preference mix."""
    need_pairs = data_cfg.pref_pairs if min_pref_pairs is None else min_pref_pairs
    if data_cfg.targeted_preferences:
        if any((min_sft_positions, min_sft_scored_tokens, required_bucket, manifest.buckets,
                manifest.domain_scored_tokens, manifest.total_records)):
            raise ValueError("Unexpected SFT data or target for a preference-only production release")
        if (
            need_pairs != 2048
            or manifest.pref_pairs != need_pairs or manifest.pref_slot_len != 2048
            or manifest.pref_source_counts != TARGETED_SOURCE_COUNTS
        ):
            raise ValueError("Expected a preference-only production release with the complete targeted mixture")
        return None
    use_long = (
        data_cfg.use_long_buckets
        if include_long_buckets is None
        else (include_long_buckets or data_cfg.max_seq_len >= 4096)
    )
    need_bucket = (
        (8192 if use_long else data_cfg.max_seq_len)
        if required_bucket is None
        else required_bucket
    )
    eff_max_seq = 8192 if use_long else data_cfg.max_seq_len
    eff_long_frac = 0.125 if use_long else None

    if need_bucket not in manifest.buckets or manifest.buckets[need_bucket].num_windows == 0:
        raise ValueError(
            f"Production build {manifest.build_id!r} missing occupied required SFT bucket L={need_bucket}"
        )
    if use_long and not any(
        b >= 4096 and st.num_windows > 0 for b, st in manifest.buckets.items()
    ):
        raise ValueError(f"Production build {manifest.build_id!r} requires occupied >=4096 long SFT buckets")

    planned_steps: int | None = None
    total_pos = sum(b.total_positions for b in manifest.buckets.values())
    total_bucket_scored = sum(b.scored_tokens for b in manifest.buckets.values())
    if min_sft_scored_tokens is not None:
        if total_bucket_scored < min_sft_scored_tokens:
            raise ValueError(
                f"Production build {manifest.build_id!r} has {total_bucket_scored} SFT scored tokens "
                + f"< required {min_sft_scored_tokens}"
            )
        eff_batch_pos = (
            batch_positions
            if batch_positions is not None
            else min(data_cfg.batch_positions, max(need_bucket, total_pos))
        )
        eff_world_size = data_cfg.world_size if eff_batch_pos >= data_cfg.batch_positions else 1
        if build_dir is not None:
            planned_steps = resolve_steps_for_scored_target(
                manifest,
                build_dir,
                min_sft_scored_tokens,
                eff_batch_pos,
                eff_world_size,
                max_seq_len=eff_max_seq,
                long_fraction=eff_long_frac,
                allow_wrap=False,
                meta_by_bucket=meta_by_bucket,
            )
    if min_sft_positions is not None or min_sft_scored_tokens is None:
        need_pos = data_cfg.nominal_sft_positions if min_sft_positions is None else min_sft_positions
        if total_pos < need_pos:
            raise ValueError(
                f"Production build {manifest.build_id!r} has {total_pos} packed SFT positions < required {need_pos}"
            )
        eff_batch_pos = (
            batch_positions
            if batch_positions is not None
            else min(data_cfg.batch_positions, need_pos)
        )
        eff_world_size = data_cfg.world_size if eff_batch_pos >= data_cfg.batch_positions else 1
        eff_steps = max(1, need_pos // eff_batch_pos)
        _ = plan_bucket_schedule(
            manifest,
            total_steps=eff_steps,
            batch_positions=eff_batch_pos,
            world_size=eff_world_size,
            max_seq_len=eff_max_seq,
            long_fraction=eff_long_frac,
            allow_wrap=False,
        )

    if need_pairs > 0 and manifest.pref_pairs < need_pairs:
        raise ValueError(
            f"Production build {manifest.build_id!r} has {manifest.pref_pairs} preference pairs < required {need_pairs}"
        )
    required_domains = data_cfg.required_domains
    missing_domains = [
        d for d in required_domains if manifest.domain_scored_tokens.get(d, 0) <= 0
    ]
    if missing_domains:
        raise ValueError(
            f"Production build {manifest.build_id!r} missing scored tokens for domains: {missing_domains}"
        )
    total_scored = sum(manifest.domain_scored_tokens.get(d, 0) for d in required_domains)
    if enforce_domain_shares:
        tol = data_cfg.share_tolerance
        bad_shares: list[str] = []
        for dom, target_share in data_cfg.domain_shares.items():
            actual = manifest.domain_scored_tokens.get(dom, 0) / float(total_scored)
            if abs(actual - target_share) > tol + 1e-9:
                bad_shares.append(f"{dom}={actual:.3f} (target {target_share:.2f}±{tol:.2f})")
        if bad_shares:
            raise ValueError(
                f"Production build {manifest.build_id!r} SFT scored-token shares outside "
                + f"±{tol * 100:.0f}pp tolerance: {', '.join(bad_shares)}"
            )
        local_scored_share = manifest.local_scored_tokens / float(total_scored)
        if local_scored_share > data_cfg.max_local_scored_share + 1e-6:
            raise ValueError(
                f"Production build {manifest.build_id!r} local scored-token share {local_scored_share:.3f} "
                + f"exceeds max {data_cfg.max_local_scored_share:.2f}"
            )
        if manifest.total_records > 0:
            local_rec_share = manifest.local_records / float(manifest.total_records)
            if local_rec_share > data_cfg.max_local_record_share + 1e-6:
                raise ValueError(
                    f"Production build {manifest.build_id!r} local record share {local_rec_share:.3f} "
                    + f"exceeds max {data_cfg.max_local_record_share:.2f}"
                )
    # Enforce closed tool loops out of tools scored tokens.
    if manifest.tools_total_scored_tokens > 0:
        closed_share = manifest.tools_closed_scored_tokens / float(manifest.tools_total_scored_tokens)
        if closed_share < data_cfg.min_closed_tool_loop_share - 1e-6:
            raise ValueError(
                f"Production build {manifest.build_id!r} closed tool-loop share {closed_share:.3f} "
                + f"< required {data_cfg.min_closed_tool_loop_share:.2f}"
            )
    if data_cfg.require_tested_imported_code and manifest.python_scored_tokens != manifest.domain_scored_tokens.get("code", 0):
        raise ValueError("Tested-code release contains non-Python or unclassified code tokens")
    # Enforce realized concise Python share when Python scored tokens are tracked in scored builds.
    if enforce_domain_shares and manifest.python_scored_tokens > 0:
        concise_py_share = manifest.concise_python_scored_tokens / float(manifest.python_scored_tokens)
        if concise_py_share < data_cfg.min_concise_python_share - 1e-6:
            raise ValueError(
                f"Production build {manifest.build_id!r} concise Python share {concise_py_share:.3f} "
                + f"< required {data_cfg.min_concise_python_share:.2f}"
            )
    # Enforce locally verified preference pairs share ONLY when preference pairs are required/present.
    if need_pairs > 0 and manifest.pref_pairs > 0 and manifest.pref_source_counts:
        local_pref = sum(
            cnt for src, cnt in manifest.pref_source_counts.items() if src.startswith("local_verified_")
        )
        local_share = local_pref / float(manifest.pref_pairs)
        if local_share < data_cfg.min_local_pref_share - 1e-6:
            raise ValueError(
                f"Production build {manifest.build_id!r} local verified preference share {local_share:.3f} "
                + f"< required {data_cfg.min_local_pref_share:.2f}"
            )
    return planned_steps


def _row_scored_tokens(row: PostTrainRow, tok: Tokenizer) -> int:
    if row.scored_tokens is not None:
        return row.scored_tokens
    mask = row.assistant_action_mask
    if mask is not None:
        return mask.count(1) if isinstance(mask, (bytes, bytearray)) else sum(1 for m in mask if m)
    if row.conversation is not None:
        return sum(e - s for s, e in render_training_record(tok, row.conversation).assistant_spans)
    return 0


def _check_unrecoverable_ingestion_deficits(  # noqa: PLR0913, PLR0914
    rows: Sequence[PostTrainRow],
    tok: Tokenizer,
    *,
    data_cfg: PostTrainDataConfig,
    target_total_scored: int,
    target_scored_req: int | None,
    quarantine_stats: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Fail closed immediately after ingestion (before packing) if any domain has an unrecoverable deficit."""
    domain_scored: dict[str, int] = {}
    hf_domain_scored: dict[str, int] = {}
    for row in rows:
        sc = _row_scored_tokens(row, tok)
        domain_scored[row.domain] = domain_scored.get(row.domain, 0) + sc
        if not (row.source == "local" or row.source.startswith("local_")):
            hf_domain_scored[row.domain] = hf_domain_scored.get(row.domain, 0) + sc
    total_ingested = sum(domain_scored.get(d, 0) for d in data_cfg.required_domains)
    if total_ingested <= 0:
        raise ValueError(
            "Unrecoverable SFT ingestion deficit before packing: zero scored tokens ingested"
        )
    tol = data_cfg.share_tolerance
    bad_deficits: list[str] = []
    # A scored build allocates extra rows to cover the last complete update.
    # Only the requested total is mandatory. Check the actual mix below and
    # keep the separate source quotas tied to their allocated budgets.
    required = target_total_scored if target_scored_req is None else target_scored_req
    for dom, target_share in data_cfg.domain_shares.items():
        actual_tok = domain_scored.get(dom, 0)
        expected_tok = round(required * target_share)
        deficit_share = (expected_tok - actual_tok) / required if required > 0 else 0.0
        hf_expected_tok = round(target_total_scored * sum(data_cfg.hf_source_shares[dom].values()))
        hf_actual_tok = hf_domain_scored.get(dom, 0)
        hf_deficit_share = (
            (hf_expected_tok - hf_actual_tok) / float(target_total_scored) if target_total_scored > 0 else 0.0
        )
        actual_share = actual_tok / float(total_ingested)
        if (
            actual_tok <= 0
            or deficit_share > tol + 1e-9
            or hf_deficit_share > tol + 1e-9
            or abs(actual_share - target_share) > tol + 1e-9
        ):
            bad_deficits.append(
                f"{dom}={actual_tok}/{expected_tok} (hf={hf_actual_tok}/{hf_expected_tok}, "
                + f"share={actual_share:.3f}, target={target_share:.2f}±{tol:.2f})"
            )
    if bad_deficits:
        raise ValueError(
            f"Unrecoverable SFT ingestion deficit before packing: {', '.join(bad_deficits)}"
        )
    if quarantine_stats is not None:
        om_q = quarantine_stats.get("openmathinstruct2")
        if om_q is not None and "gsm_derived_token_share" in om_q:
            om_scored = int(str(om_q.get("scored_tokens", 0)))
            gsm_share = float(str(om_q["gsm_derived_token_share"]))
            if om_scored > 0 and gsm_share < 0.80 - 1e-6:
                raise ValueError(
                    f"OpenMathInstruct-2 gsm_derived_token_share={gsm_share:.4f} < required 0.80"
                )
    if target_scored_req is not None and total_ingested < target_scored_req:
        dom_summary = ", ".join(f"{d}={domain_scored.get(d, 0)}" for d in data_cfg.required_domains)
        raise ValueError(
            "Unrecoverable SFT ingestion deficit before packing: "
            + f"ingested {total_ingested} scored tokens < required {target_scored_req} ({dom_summary})"
        )


def _verify_exclusion_artifact(out_dir: Path, manifest: PostTrainManifest) -> None:
    excl_path = out_dir / "eval_exclusions.json"
    if not excl_path.is_file():
        raise ValueError(
            f"Build {manifest.build_id!r} missing required eval_exclusions.json "
            + f"(expected SHA {manifest.exclusion_sha256[:12]})"
        )
    raw = cast("dict[str, object]", json.loads(excl_path.read_text(encoding="utf-8")))
    _ = verify_exclusion_payload(raw, manifest)


def _require_admission_receipt(
    manifest: PostTrainManifest, data_cfg: PostTrainDataConfig, receipt: Mapping[str, object],
) -> None:
    if not manifest.is_fixture and data_cfg.capability_panel_sha256:
        summary = receipt.get("public_contamination")
        if (
            not isinstance(summary, dict)
            or cast("dict[str, object]", summary).get("capability_panel_sha256") != data_cfg.capability_panel_sha256
        ):
            raise ValueError("Missing or mismatched capability panel hashes in build receipt")
    if (
        not manifest.is_fixture
        and data_cfg.require_tested_imported_code
        and verified_code_config_sha256(manifest, receipt) != data_cfg.canonical_sha256()
    ):
        raise ValueError("Imported Python test coverage does not reconcile with packed code")


def _verify_reused_release(  # noqa: PLR0913
    out_dir: Path,
    *,
    expected_tok_sha: str,
    data_cfg: PostTrainDataConfig,
    seed: int,
    is_fixture: bool,
    min_sft_positions: int | None = None,
    min_sft_scored_tokens: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    include_long_buckets: bool | None = None,
    batch_positions: int | None = None,
    enforce_domain_shares: bool = True,
) -> PostTrainManifest:
    verified = verify_build(out_dir, require_complete=True)
    _verify_exclusion_artifact(out_dir, verified)
    if verified.tokenizer_sha256 != expected_tok_sha:
        raise ValueError(
            f"Existing build {verified.build_id!r} tokenizer_sha256={verified.tokenizer_sha256[:12]} "
            + f"!= requested {expected_tok_sha[:12]}"
        )
    if verified.is_fixture != is_fixture:
        raise ValueError(
            f"Existing build {verified.build_id!r} is_fixture={verified.is_fixture} != requested {is_fixture}"
        )
    receipt_path = out_dir / "build_receipt.json"
    if not receipt_path.is_file():
        raise ValueError(f"Existing build {verified.build_id!r} missing required build_receipt.json")
    old_rec = cast("dict[str, object]", json.loads(receipt_path.read_text(encoding="utf-8")))
    expected_cfg_sha = data_cfg.canonical_sha256()
    if old_rec.get("data_config_sha256") != expected_cfg_sha or int(str(old_rec.get("seed", -1))) != seed:
        raise ValueError(
            f"Existing build {verified.build_id!r} has data_config_sha256={old_rec.get('data_config_sha256')!r}, "
            + f"seed={old_rec.get('seed')!r}; requested data_config_sha256={expected_cfg_sha!r}, seed={seed}"
        )
    if old_rec.get("sft_build_policy") != SFT_BUILD_POLICY:
        raise ValueError(
            f"Existing build {verified.build_id!r} predates the current SFT build policy. Use a new build ID."
        )
    _require_admission_receipt(verified, data_cfg, old_rec)
    if data_cfg.targeted_preferences:
        parent = cast("dict[str, object] | None", old_rec.get("preference_parent"))
        if not isinstance(parent, dict) or (
            parent.get("manifest_sha256") != data_cfg.preference_parent_manifest_sha256
            or parent.get("build_id") != data_cfg.preference_parent_build_id
        ):
            raise ValueError("Missing or incorrect SFT parent exclusion receipt")
    if not is_fixture:
        pub_c = old_rec.get("public_contamination")
        dec_c = old_rec.get("decoded_shard_public_clearance")
        if (
            not isinstance(pub_c, dict)
            or not isinstance(dec_c, dict)
            or int(str(cast("dict[str, object]", dec_c).get("hits", -1))) != 0
        ):
            raise ValueError(
                f"Existing production build {verified.build_id!r} missing verified public_contamination "
                + "or decoded_shard_public_clearance in build_receipt.json"
            )
        _ = validate_production_release(
            verified,
            data_cfg=data_cfg,
            min_sft_positions=min_sft_positions,
            min_sft_scored_tokens=min_sft_scored_tokens,
            min_pref_pairs=min_pref_pairs,
            required_bucket=required_bucket,
            include_long_buckets=include_long_buckets,
            enforce_domain_shares=enforce_domain_shares,
            batch_positions=batch_positions,
            build_dir=out_dir,
        )
        return verified
    if min_sft_scored_tokens is not None:
        actual_scored = sum(b.scored_tokens for b in verified.buckets.values())
        if actual_scored < min_sft_scored_tokens:
            raise ValueError(
                f"Existing build {verified.build_id!r} has {actual_scored} SFT scored tokens "
                + f"< requested {min_sft_scored_tokens}"
            )
    if min_pref_pairs is not None and verified.pref_pairs < min_pref_pairs:
        raise ValueError(
            f"Existing build {verified.build_id!r} has {verified.pref_pairs} preference pairs "
            + f"< requested {min_pref_pairs}"
        )
    return verified


def build_cost_usd(
    builder_s: float,
    cache_s: float,
    verifier_s: float,
    *,
    builder_usd_per_hour: float = CPU_USD_PER_HOUR,
    verifier_usd_per_hour: float = VERIFIER_USD_PER_HOUR,
) -> float:
    """Estimate compute for the builder, its cache preflight and the concurrent test worker."""
    return round(
        (builder_s * builder_usd_per_hour + cache_s * CPU_USD_PER_HOUR + verifier_s * verifier_usd_per_hour) / 3600,
        4,
    )


def _row_prompt_fingerprint(row: PostTrainRow) -> str:
    if row.conversation is None:
        return row.user_fp
    return normalize_fingerprint("\n".join(t.content for t in row.conversation.turns if t.role == "user"))


def build_posttrain_release(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    *,
    data_cfg: PostTrainDataConfig,
    build_id: str,
    tokenizer_path: Path,
    out_root: Path,
    extra_rows: Sequence[PostTrainRow] = (),
    benchmark_firewall_dir: Path | None = None,
    public_eval_cache_dir: Path | None = None,
    capability_eval_dir: Path | None = None,
    preference_parent_dir: Path | None = None,
    require_firewall: bool = False,
    seed: int = 42,
    local_count_per_domain: int | None = None,
    is_fixture: bool = False,
    include_long_buckets: bool | None = None,
    hf_loader: DatasetLoader | None = None,
    curated_dir: Path | None = None,
    preview: Callable[[Sequence[PostTrainRow]], Never] | None = None,
    python_verifier: PythonVerifier | None = None,
    hf_rows_per_source: Mapping[str, int] | None = None,
    sft_scored_tokens: int | None = None,
    pref_pairs: int | None = None,
    min_sft_positions: int | None = None,
    min_pref_pairs: int | None = None,
    required_bucket: int | None = None,
    eval_exclusion_cases: int | None = None,
    enforce_domain_shares: bool | None = None,
    shuffle_buffer_size: int = DEFAULT_HF_SHUFFLE_BUFFER,
    pre_publish_hook: Callable[[], None] | None = None,
    cache_elapsed_s: float = 0.0,
    builder_usd_per_hour: float = CPU_USD_PER_HOUR,
    verifier_usd_per_hour: float = VERIFIER_USD_PER_HOUR,
) -> tuple[PostTrainManifest, dict[str, object]]:
    """Build, verify staged shards, write `build_receipt.json`, and publish `COMPLETE.json` strictly LAST."""
    _ = os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    t0 = time.perf_counter()
    if data_cfg.curated_sft_sha256:
        if curated_dir is None or hf_loader is not None or extra_rows or is_fixture or hf_rows_per_source is not None:
            raise ValueError("Curated SFT requires the pinned directory without overriding sources")
        hf_loader = make_curated_loader(curated_dir, data_cfg.curated_sft_sha256)
    elif curated_dir is not None:
        raise ValueError("Missing curated SFT input hashes")
    tok = load_verified_tokenizer(tokenizer_path)
    tok_sha = sha256_file(tokenizer_path)
    data_cfg_sha = data_cfg.canonical_sha256()
    target_pairs_total = (
        pref_pairs
        if pref_pairs is not None
        else (min_pref_pairs if min_pref_pairs is not None else data_cfg.pref_pairs)
    )
    if data_cfg.targeted_preferences and target_pairs_total != 2048:
        raise ValueError("Targeted preference build requires 2048 pairs")
    if data_cfg.targeted_preferences and any((
        sft_scored_tokens is not None, min_sft_positions is not None, required_bucket is not None,
        hf_rows_per_source is not None, extra_rows, local_count_per_domain,
    )):
        raise ValueError("Targeted preference builds do not accept new SFT rows or targets")
    hf_pref_pairs = 0 if data_cfg.targeted_preferences else target_pairs_total
    if target_pairs_total < 0:
        raise ValueError(f"pref_pairs must be >= 0, got {target_pairs_total}")
    if sft_scored_tokens is not None:
        if sft_scored_tokens <= 0:
            raise ValueError(f"sft_scored_tokens must be positive, got {sft_scored_tokens}")
        target_scored_req: int | None = sft_scored_tokens
    elif min_sft_positions is None:
        target_scored_req = data_cfg.sft_scored_tokens or None
    else:
        target_scored_req = None

    use_long = (
        data_cfg.use_long_buckets
        if include_long_buckets is None
        else (include_long_buckets or data_cfg.max_seq_len >= 4096)
    )
    base_buckets: tuple[int, ...] = (2048, 4096, 8192) if use_long else (2048,)
    if required_bucket is not None and required_bucket not in base_buckets:
        buckets = tuple(sorted((*base_buckets, required_bucket)))
    else:
        buckets = base_buckets
    max_bucket = max(buckets)

    eff_batch_pos = data_cfg.batch_positions
    if min_sft_positions is not None:
        eff_batch_pos = min(eff_batch_pos, min_sft_positions)
    elif target_scored_req is not None and target_scored_req < eff_batch_pos:
        # Small test/smoke builds: pick the largest multiple of `max_bucket` <= `eff_batch_pos` that fits.
        eff_batch_pos = max(max_bucket, min(eff_batch_pos, (max(1, target_scored_req // max_bucket) * max_bucket)))
    if eff_batch_pos % max_bucket != 0:
        eff_batch_pos = max(max_bucket, (eff_batch_pos // max_bucket) * max_bucket)
    check_shares = (
        (hf_rows_per_source is None) if enforce_domain_shares is None else enforce_domain_shares
    )

    sub_dir = "fixtures" if is_fixture else "data"
    out_dir = out_root / "posttrain" / sub_dir / build_id
    if (out_dir / "COMPLETE.json").is_file():
        reuse_min_pairs = (
            (pref_pairs if pref_pairs is not None else min_pref_pairs)
            if is_fixture
            else target_pairs_total
        )
        verified = _verify_reused_release(
            out_dir,
            expected_tok_sha=tok_sha,
            data_cfg=data_cfg,
            seed=seed,
            is_fixture=is_fixture,
            min_sft_positions=min_sft_positions,
            min_sft_scored_tokens=(
                sft_scored_tokens
                if is_fixture
                else (target_scored_req if min_sft_positions is None else None)
            ),
            min_pref_pairs=reuse_min_pairs,
            required_bucket=required_bucket,
            include_long_buckets=use_long,
            batch_positions=eff_batch_pos,
            enforce_domain_shares=check_shares,
        )
        elapsed_s = time.perf_counter() - t0
        receipt: dict[str, object] = {
            "build_id": build_id,
            "sft_build_policy": SFT_BUILD_POLICY,
            "data_config_sha256": data_cfg_sha,
            "seed": seed,
            "is_fixture": is_fixture,
            "tokenizer_sha256": tok_sha,
            "reused": True,
            "elapsed_s": round(elapsed_s, 3),
            "cache_elapsed_s": cache_elapsed_s,
            "cost_usd": build_cost_usd(
                elapsed_s,
                cache_elapsed_s,
                0.0,
                builder_usd_per_hour=builder_usd_per_hour,
                verifier_usd_per_hour=verifier_usd_per_hour,
            ),
            "source_revisions": {},
        }
        return verified, receipt

    fw: BenchmarkFirewall | None = None
    if benchmark_firewall_dir is not None:
        if (benchmark_firewall_dir / "firewall_index.json").is_file():
            fw = BenchmarkFirewall.load_binary(benchmark_firewall_dir, verify_hashes=True)
        elif require_firewall:
            raise ValueError(f"Required v5 BenchmarkFirewall index missing at {benchmark_firewall_dir}")
    elif require_firewall:
        raise ValueError("Production build requires benchmark_firewall_dir pointing to v5 firewall_bin")

    if not is_fixture:
        if public_eval_cache_dir is None:
            raise ValueError(
                "Production build requires public_eval_cache_dir containing all 4 verified public benchmark suites"
            )
        pub_filter: PublicBenchmarkContaminationFilter | None = (
            PublicBenchmarkContaminationFilter.from_cache_dir(public_eval_cache_dir)
        )
        if data_cfg.capability_panel_sha256:
            pub_filter.index_capability_panels(
                capability_eval_dir or tokenizer_path.parent / "eval", data_cfg.capability_panel_sha256, tok
            )
    elif public_eval_cache_dir is not None:
        pub_filter = PublicBenchmarkContaminationFilter.from_cache_dir(public_eval_cache_dir)
    else:
        pub_filter = None

    # Freeze complete dev and locked evaluation panels (original + expanded) BEFORE building training shards!
    excl_n = (8 if is_fixture else 128) if eval_exclusion_cases is None else eval_exclusion_cases
    excl_budgets = (256, 4096, 7168) if (not is_fixture or use_long) else (256,)
    frozen_eval_fps: frozenset[str] = (
        build_frozen_eval_exclusions(
            tok,
            seed=seed,
            cases_per_domain=excl_n,
            grounded_budgets=excl_budgets,
        )
        if excl_n > 0
        else frozenset()
    )

    contract_seconds = 0.0

    def _verify_contracts(checks: Sequence[tuple[str, Sequence[str]]]) -> list[bool | None]:
        nonlocal contract_seconds
        keys = [(code, tuple(tests)) for code, tests in checks]
        cache: dict[tuple[str, tuple[str, ...]], PythonTestReceipt] = {}
        contract_seconds += _run_python_test_batches_parallel(
            list(dict.fromkeys(keys)), verdict_cache=cache, python_verifier=python_verifier,
        )
        for (program, tests), receipt in cache.items():
            validate_python_receipt(program, tests, receipt)
        return [cast("bool | None", cache[key]["verdict"]) for key in keys]

    contract_verifier = _verify_contracts if python_verifier is not None or not modal.is_local() else None
    parent_users = None
    parent_skipped: Counter[str] = Counter()
    if data_cfg.targeted_preferences:
        parent_id = data_cfg.preference_parent_build_id
        if not parent_id:
            raise ValueError("Missing preference parent build ID")
        prior_dir = preference_parent_dir or out_root / "posttrain" / "data" / parent_id
        prior, prior_sha = verify_build_with_sha(prior_dir)
        if (prior_sha != data_cfg.preference_parent_manifest_sha256 or prior.build_id != parent_id
            or prior.tokenizer_sha256 != tok_sha or (prior.is_fixture and not is_fixture)):
            raise ValueError("SFT parent release does not match targeted preference configuration")
        parent_users = index_sft_users(prior_dir, prior, tok)
        for split in ("dev", "locked"):
            panel = preference_panel(seed, split, excl_n)
            verify_contract_contrasts(panel, verify_python=contract_verifier)
            if any(parent_users.contains(tok, row.prompt) for row in panel):
                raise ValueError("Targeted evaluation prompt found in the parent SFT release")
    elif preference_parent_dir is not None:
        raise ValueError("Preference parent overrides require targeted preferences")

    ingest_sft = not is_fixture and not data_cfg.targeted_preferences and (hf_loader is not None or not extra_rows)
    use_scored_sft = ingest_sft and hf_rows_per_source is None

    local_seed = seed + data_cfg.local_seed_offset
    seed_count_per_domain = (
        0
        if data_cfg.targeted_preferences or (use_scored_sft and local_count_per_domain is None)
        else (16 if local_count_per_domain is None else local_count_per_domain)
    )
    local_rows = build_local_seed_rows(
        tok,
        seed=local_seed,
        count_per_domain=seed_count_per_domain,
        include_long_buckets=use_long,
    )
    if fw is not None:
        local_rows = [
            r
            for r in local_rows
            if r.conversation is None or passes_v5_firewall_and_holdout(r.conversation, fw)
        ]
    if pub_filter is not None:
        local_rows = [
            r
            for r in local_rows
            if r.conversation is None
            or pub_filter.check_conversation(r.conversation, source=r.source, row_id=r.row_id) is None
        ]
    # External production rows need the same reviewable conversation as source
    # adapters. Always pack it afresh so supplied token IDs cannot bypass the checks.
    filtered_extra_rows: list[PostTrainRow] = []
    extra_rejected = QuarantineCounter()
    for row in extra_rows:
        if data_cfg.require_tested_imported_code and row.domain == "code" and not is_fixture:
            raise ValueError("Extra code rows lack verified tests")
        if row.conversation is None:
            if not is_fixture:
                raise ValueError("Production extra rows require a conversation for SFT screening")
            filtered_extra_rows.append(row)
            continue
        if issue := sft_rejection(row.source, row.conversation):
            extra_rejected.reject(issue)
            continue
        if (fw is not None or not is_fixture) and not passes_v5_firewall_and_holdout(row.conversation, fw):
            extra_rejected.reject("firewall_or_holdout")
            continue
        filtered_extra_rows.append(replace(row, body_ids=None, assistant_action_mask=None, user_fp="", scored_tokens=None))
    if pub_filter is not None:
        filtered_extra_rows = [
            r
            for r in filtered_extra_rows
            if r.conversation is None
            or pub_filter.check_conversation(r.conversation, source=r.source, row_id=r.row_id) is None
        ]
    sft_fps = {_row_prompt_fingerprint(r) for r in (*local_rows, *filtered_extra_rows)}
    # A known faulty or unresolved prompt stays excluded across generators,
    # source changes, corrected answers and all worker counts.
    excluded_prompts = frozenset(data_cfg.excluded_sft_prompts)
    if not sft_fps.isdisjoint(excluded_prompts):
        raise ValueError("A seed or extra row contains an excluded SFT prompt")
    sft_fps.update(excluded_prompts)

    consumed_revs: dict[str, str] = {}
    quarantine_stats: dict[str, dict[str, object]] = {}
    local_alloc_stats: dict[str, object] = {}
    shortfalls: dict[str, int] = {}
    python_verification_receipts: list[dict[str, object]] = []
    hf_rows: list[PostTrainRow] = []
    hf_pairs: list[PreferencePair] = []
    pair_fps: set[str] = set()
    allocated_local_rows: list[PostTrainRow] = []

    cap_dir = capability_eval_dir or tokenizer_path.parent / "eval"
    build_workers = 1 if data_cfg.targeted_preferences else _resolve_build_workers(
        is_fixture=is_fixture,
        target_scored_req=target_scored_req,
        min_sft_positions=min_sft_positions,
        hf_rows_per_source=hf_rows_per_source,
    )
    worker_pool = _open_worker_pool(
        workers=build_workers,
        tok=tok,
        firewall=fw,
        firewall_dir=benchmark_firewall_dir if fw is not None else None,
        public_filter=pub_filter,
        public_eval_cache_dir=public_eval_cache_dir if pub_filter is not None else None,
        capability_eval_dir=cap_dir,
        excl_fps=frozen_eval_fps,
        data_cfg=data_cfg,
        use_long=use_long,
        need_byte_table=build_workers > 1 and pub_filter is not None,
    )
    try:
        if ingest_sft:
            loader_fn = _load_hf_stream if hf_loader is None else hf_loader
            if use_scored_sft:
                if target_scored_req is not None:
                    # Add one complete batch of scored headroom so non-wrapping scheduled updates cover target_scored_req.
                    headroom = max(512, round(eff_batch_pos * 0.55))
                    target_total_scored = target_scored_req + headroom
                else:
                    assert min_sft_positions is not None  # noqa: S101
                    target_positions = min_sft_positions + len(buckets) * eff_batch_pos
                    target_total_scored = max(2_000, round(target_positions * 0.45))

                scored_targets: dict[str, int] = {
                    src_name: max(1, round(target_total_scored * total_share))
                    for src_map in data_cfg.hf_source_shares.values()
                    for src_name, total_share in src_map.items()
                    if total_share > 0.0
                }
                if max_bucket <= 2048 and "openthoughts3" in scored_targets:
                    # Most OpenThoughts3 traces exceed L=2048; shift its reasoning share to L=2048-friendly SmolTalk2 think.
                    ot_tok = scored_targets.pop("openthoughts3")
                    scored_targets["smoltalk2_system_think"] = (
                        scored_targets.get("smoltalk2_system_think", 0) + ot_tok
                    )
                mag_py_target = (
                    max(1, round(target_total_scored * data_cfg.magicoder_python_share))
                    if data_cfg.magicoder_python_share > 0.0
                    else 0
                )
                mag_non_py_target = (
                    max(1, round(target_total_scored * data_cfg.magicoder_non_python_share))
                    if data_cfg.magicoder_non_python_share > 0.0
                    else 0
                )

                # Generate capped local code FIRST so any cap shortfall shifts cleanly to HF OpenCodeInstruct.
                local_code_budget = round(target_total_scored * data_cfg.local_shares.get("code", 0.0))
                local_code_rows, local_code_scored = _build_local_allocated_rows(
                    tok,
                    domain="code",
                    target_scored_tokens=local_code_budget,
                    seed=local_seed,
                    max_bucket=max_bucket,
                    use_long=use_long,
                    firewall=fw,
                    excluded_fingerprints=frozen_eval_fps,
                    seen_sft_fps=sft_fps,
                    data_cfg=data_cfg,
                    max_examples=data_cfg.max_local_code_examples,
                    compact=True,
                    public_filter=pub_filter,
                    alloc_stats_out=local_alloc_stats,
                    fail_on_stratum_exhaustion=check_shares,
                    pool=worker_pool,
                )
                allocated_local_rows.extend(local_code_rows)
                local_code_shortfall = max(0, local_code_budget - local_code_scored)
                if local_code_shortfall > 0:
                    scored_targets["opencodeinstruct"] = (
                        scored_targets.get("opencodeinstruct", 0) + local_code_shortfall
                    )

                hf_rows, hf_pairs, consumed_revs, quarantine_stats = ingest_pinned_hf_sources(
                    tok,
                    target_scored_tokens_per_source=scored_targets,
                    magicoder_python_target=mag_py_target,
                    magicoder_non_python_target=mag_non_py_target,
                    opencodeinstruct_concise_share=data_cfg.opencodeinstruct_concise_share,
                    require_tested_imported_code=data_cfg.require_tested_imported_code,
                    max_sft_bucket=max_bucket,
                    target_pref_pairs=hf_pref_pairs,
                    firewall=fw,
                    public_filter=pub_filter,
                    excluded_fingerprints=frozen_eval_fps,
                    seen_sft_prompt_fps=sft_fps,
                    seen_pair_fps=pair_fps,
                    loader=loader_fn,
                    python_verifier=python_verifier,
                    seed=seed,
                    shuffle_buffer_size=shuffle_buffer_size,
                    shortfalls_out=shortfalls,
                    verification_receipts_out=python_verification_receipts,
                    compact=True,
                    pool=worker_pool,
                    workers=build_workers,
                )

                # Generate remaining explicit local SFT allocations (never unrestricted deficit backfill!).
                for dom_name in ("chat", "math", "tools", "grounded"):
                    local_budget = round(target_total_scored * data_cfg.local_shares.get(dom_name, 0.0))
                    added, _ = _build_local_allocated_rows(
                        tok,
                        domain=dom_name,
                        target_scored_tokens=local_budget,
                        seed=local_seed,
                        max_bucket=max_bucket,
                        use_long=use_long,
                        firewall=fw,
                        excluded_fingerprints=frozen_eval_fps,
                        seen_sft_fps=sft_fps,
                        data_cfg=data_cfg,
                        compact=True,
                        public_filter=pub_filter,
                        alloc_stats_out=local_alloc_stats,
                        fail_on_stratum_exhaustion=check_shares,
                        pool=worker_pool,
                    )
                    allocated_local_rows.extend(added)

                if check_shares:
                    _check_unrecoverable_ingestion_deficits(
                        (*local_rows, *hf_rows, *allocated_local_rows, *filtered_extra_rows),
                        tok,
                        data_cfg=data_cfg,
                        target_total_scored=target_total_scored,
                        target_scored_req=target_scored_req,
                        quarantine_stats=quarantine_stats,
                    )
            else:
                hf_rows, hf_pairs, consumed_revs, quarantine_stats = ingest_pinned_hf_sources(
                    tok,
                    target_rows_per_source=hf_rows_per_source,
                    opencodeinstruct_concise_share=data_cfg.opencodeinstruct_concise_share,
                    require_tested_imported_code=data_cfg.require_tested_imported_code,
                    target_pref_pairs=hf_pref_pairs,
                    firewall=fw,
                    public_filter=pub_filter,
                    excluded_fingerprints=frozen_eval_fps,
                    seen_sft_prompt_fps=sft_fps,
                    seen_pair_fps=pair_fps,
                    loader=loader_fn,
                    python_verifier=python_verifier,
                    seed=seed,
                    shuffle_buffer_size=shuffle_buffer_size,
                    verification_receipts_out=python_verification_receipts,
                    compact=True,
                    pool=worker_pool,
                    workers=build_workers,
                )

        # Generate accepted, deduplicated, packable local preference pairs ONLY when target_pairs_total > 0.
        if target_pairs_total > 0:
            uf_orca_target = round(target_pairs_total * 0.50) + round(target_pairs_total * 0.25)
            local_pair_target = (
                max(1, target_pairs_total - uf_orca_target)
                if not is_fixture
                else (local_count_per_domain or 8)
            )
            local_pairs = build_local_preference_pairs(
                tok,
                targeted=data_cfg.targeted_preferences,
                parent_users=parent_users,
                parent_skipped=parent_skipped,
                verify_python=contract_verifier,
                target_pairs=target_pairs_total if data_cfg.targeted_preferences else local_pair_target,
                seed=local_seed,
                firewall=fw,
                public_filter=pub_filter,
                excluded_fingerprints=frozen_eval_fps,
                seen_sft_prompt_fps=sft_fps,
                seen_pair_fps=pair_fps,
            )
        else:
            local_pairs = []

        all_rows: list[PostTrainRow] = []
        all_rows.extend(local_rows)
        local_rows.clear()
        all_rows.extend(hf_rows)
        hf_rows.clear()
        all_rows.extend(allocated_local_rows)
        allocated_local_rows.clear()
        all_rows.extend(filtered_extra_rows)
        filtered_extra_rows.clear()
        all_pairs = interleave_preference_pairs([*hf_pairs, *local_pairs])
        hf_pairs.clear()
        local_pairs.clear()

        if excluded_prompts and any(
            not (fp := _row_prompt_fingerprint(row)) or fp in excluded_prompts for row in all_rows
        ):
            raise ValueError("An SFT row lacks a verified prompt fingerprint or contains an excluded prompt")
        recipe = PostTrainBuildRecipe(
            build_id=build_id,
            buckets=buckets,
            min_utilization=0.0 if is_fixture else MIN_PRODUCTION_UTILIZATION,
            seed=seed,
            firewall_fingerprints=frozen_eval_fps,
            batch_positions=eff_batch_pos,
            exclusion_cases_per_domain=excl_n,
        )
        if preview is not None:
            preview(all_rows)
        _ = build_shards(
            all_rows,
            recipe,
            tok,
            out_dir,
            pairs=all_pairs,
            tokenizer_sha256=tok_sha,
            is_fixture=is_fixture,
        )
        all_rows.clear()
        all_pairs.clear()
        _ = atomic_write_json(
            out_dir / "eval_exclusions.json",
            {
                "seed": seed,
                "cases_per_domain": excl_n,
                "count": len(frozen_eval_fps),
                "fingerprints": sorted(frozen_eval_fps),
            },
        )
        python_verification_log_sha256: str | None = None
        if python_verification_receipts:
            log_path = out_dir / "python_verification_log.jsonl"
            tmp_log = out_dir / ".python_verification_log.jsonl.tmp"
            with tmp_log.open("w", encoding="utf-8") as fh:
                for rec in python_verification_receipts:
                    _ = fh.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            _ = tmp_log.replace(log_path)
            python_verification_log_sha256 = sha256_file(log_path)
        if pre_publish_hook is not None:
            pre_publish_hook()
        staged = verify_build(out_dir, require_complete=False, verify_masks=True)
        _verify_exclusion_artifact(out_dir, staged)
        if data_cfg.targeted_preferences and (
            staged.pref_pairs != 2048 or staged.pref_source_counts != TARGETED_SOURCE_COUNTS
        ):
            raise ValueError("Targeted preference mixture changed during packing")
        decoded_shard_clearance: dict[str, int] | None = (
            _clear_decoded_shards_against_public_filter(
                out_dir, staged, tok, pub_filter, pool=worker_pool, workers=build_workers
            )
            if pub_filter is not None
            else None
        )
    finally:
        _close_worker_pool(worker_pool)
    meta_by_bucket: dict[int, list[dict[str, object]]] | None = None
    planned_steps: int | None = None
    if not is_fixture:
        if target_scored_req is not None and staged.buckets:
            meta_by_bucket = load_bucket_metas(out_dir, sorted(staged.buckets))
        planned_steps = validate_production_release(
            staged,
            data_cfg=data_cfg,
            min_sft_positions=min_sft_positions,
            min_sft_scored_tokens=target_scored_req if min_sft_positions is None else None,
            min_pref_pairs=target_pairs_total,
            required_bucket=required_bucket,
            include_long_buckets=use_long,
            enforce_domain_shares=check_shares,
            batch_positions=eff_batch_pos,
            build_dir=out_dir,
            meta_by_bucket=meta_by_bucket,
        )

    tot_scored = sum(staged.domain_scored_tokens.values())
    sched_prefix_summary: dict[str, object] | None = None
    if staged.buckets and target_scored_req is not None and not is_fixture:
        eff_max_seq = 8192 if use_long else data_cfg.max_seq_len
        eff_long_frac = 0.125 if use_long else None
        eff_world_size = data_cfg.world_size if eff_batch_pos >= data_cfg.batch_positions else 1
        if planned_steps is None:
            planned_steps = resolve_steps_for_scored_target(
                staged,
                out_dir,
                target_scored_req,
                eff_batch_pos,
                eff_world_size,
                max_seq_len=eff_max_seq,
                long_fraction=eff_long_frac,
                allow_wrap=False,
                meta_by_bucket=meta_by_bucket,
            )
        sched_prefix_summary = scheduled_prefix_stats(
            staged,
            out_dir,
            total_steps=planned_steps,
            batch_positions=eff_batch_pos,
            world_size=eff_world_size,
            max_seq_len=eff_max_seq,
            long_fraction=eff_long_frac,
            allow_wrap=False,
            meta_by_bucket=meta_by_bucket,
        )

    om_q_receipt = quarantine_stats.get("openmathinstruct2")
    om_gsm_share: float | None = (
        float(str(om_q_receipt["gsm_derived_token_share"]))
        if om_q_receipt is not None and "gsm_derived_token_share" in om_q_receipt
        else None
    )
    elapsed_s = time.perf_counter() - t0
    verifier_s = contract_seconds + sum(float(str(stats.get("verifier_elapsed_s", 0))) for stats in quarantine_stats.values())
    receipt = {
        "build_id": build_id,
        "sft_build_policy": SFT_BUILD_POLICY,
        "data_config_sha256": data_cfg_sha,
        **({"curated_sft_sha256": data_cfg.curated_sft_sha256} if data_cfg.curated_sft_sha256 else {}),
        **({"excluded_sft_prompts": len(excluded_prompts)} if excluded_prompts else {}),
        "seed": seed,
        "is_fixture": is_fixture,
        "include_long_buckets": use_long,
        "tokenizer_sha256": tok_sha,
        "reused": False,
        "elapsed_s": round(elapsed_s, 3),
        "cache_elapsed_s": cache_elapsed_s,
        "verifier_elapsed_s": verifier_s,
        "cost_usd": build_cost_usd(
            elapsed_s,
            cache_elapsed_s,
            verifier_s,
            builder_usd_per_hour=builder_usd_per_hour,
            verifier_usd_per_hour=verifier_usd_per_hour,
        ),
        "manifest_digest": build_receipt_digest(staged),
        "sft_scored_tokens_target": target_scored_req,
        "sft_scored_tokens_actual": tot_scored,
        "pref_pairs_target": target_pairs_total,
        "preference_parent": {
            "build_id": data_cfg.preference_parent_build_id,
            "manifest_sha256": data_cfg.preference_parent_manifest_sha256,
            "user_turns": parent_users.turn_count,
            "distinct_user_turns": len(parent_users.digests),
            "excluded_candidates": dict(parent_skipped),
        } if parent_users is not None else None,
        "local_scored_share": round(staged.local_scored_tokens / float(tot_scored), 5) if tot_scored > 0 else 0.0,
        "local_record_share": (
            round(staged.local_records / float(staged.total_records), 5) if staged.total_records > 0 else 0.0
        ),
        "think_scored_tokens": staged.think_scored_tokens,
        "think_scored_share": round(staged.think_scored_tokens / float(tot_scored), 5) if tot_scored > 0 else 0.0,
        "python_scored_tokens": staged.python_scored_tokens,
        "concise_python_scored_tokens": staged.concise_python_scored_tokens,
        "concise_python_share": (
            round(staged.concise_python_scored_tokens / float(staged.python_scored_tokens), 5)
            if staged.python_scored_tokens > 0
            else 0.0
        ),
        "gsm_derived_token_share": om_gsm_share,
        "source_revisions": consumed_revs,
        "quarantine": quarantine_stats,
        "python_verification_log_sha256": python_verification_log_sha256,
        "python_verification_log_rows": len(python_verification_receipts),
        "extra_rejections": extra_rejected.reasons,
        "local_allocation": local_alloc_stats,
        "public_contamination": pub_filter.summary() if pub_filter is not None else None,
        "decoded_shard_public_clearance": decoded_shard_clearance,
        "shortfalls": shortfalls,
        "scheduled_prefix": sched_prefix_summary,
    }
    _require_admission_receipt(staged, data_cfg, receipt)
    _ = atomic_write_json(out_dir / "build_receipt.json", receipt)
    _ = publish_complete_marker(out_dir)
    return staged, receipt


@app.function(
    image=_cpu_image,
    cpu=4.0,
    memory=16384,
    timeout=3600,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    secrets=[_hf_secret],
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def run_modal_cache_hf(  # noqa: PLR0914  # pragma: no cover - Modal remote HF mirror
    source_names: list[str] | None = None,
    force: bool = False,  # noqa: FBT001, FBT002
) -> dict[str, object]:
    """Mirror pinned post-training HF dataset shards onto `aro-data:/posttrain/hf_cache` once for offline builds."""
    _data_vol.reload()
    hf_hub = importlib.import_module("huggingface_hub")
    list_files_fn = cast("Callable[..., Sequence[str]]", hf_hub.list_repo_files)
    dl_fn = cast("Callable[..., str]", hf_hub.hf_hub_download)
    cache_root = Path(mt.REMOTE_DATA_MOUNT) / DEFAULT_HF_CACHE_RELPATH
    names = [name for name in POSTTRAIN_SOURCES if name not in CURATED_CHAT_SOURCES] if source_names is None else list(source_names)
    t_all = time.perf_counter()
    results: dict[str, dict[str, object]] = {}

    for name in names:
        spec = POSTTRAIN_SOURCES[name]
        src_dir = cache_root / spec.name / spec.hf_revision
        marker = src_dir / "COMPLETE.json"
        if marker.is_file() and not force:
            existing = cast("dict[str, object]", json.loads(marker.read_text(encoding="utf-8")))
            if cached_source_files(src_dir, existing, spec):
                results[name] = {
                    "cached": True,
                    "reused": True,
                    "hf_split": spec.hf_split,
                    "format": existing.get("format"),
                    "num_files": len(cast("list[object]", existing.get("files", []))),
                }
                print(f"[hf_cache] reuse {name} ({results[name]['num_files']} files, split={spec.hf_split})", flush=True)  # noqa: T201
                continue

        t0 = time.perf_counter()
        repo_files = list(list_files_fn(spec.hf_repo, repo_type="dataset", revision=spec.hf_revision))
        fmt, chosen = select_hf_source_files(spec, repo_files, max_shards=HF_CACHE_MAX_SHARDS.get(name))
        src_dir.mkdir(parents=True, exist_ok=True)

        def _download_one(rel_path: str, *, _spec: SourceSpec = spec, _dir: Path = src_dir) -> int:
            local_path = Path(
                dl_fn(
                    repo_id=_spec.hf_repo,
                    filename=rel_path,
                    repo_type="dataset",
                    revision=_spec.hf_revision,
                    local_dir=str(_dir),
                )
            )
            return local_path.stat().st_size

        with ThreadPoolExecutor(max_workers=4) as pool:
            sizes = list(pool.map(_download_one, chosen))

        total_bytes = sum(sizes)
        _ = atomic_write_json(
            marker,
            {
                "source": spec.name,
                "hf_repo": spec.hf_repo,
                "hf_config": spec.hf_config,
                "hf_split": spec.hf_split,
                "hf_revision": spec.hf_revision,
                "format": fmt,
                "files": chosen,
                "max_shards": HF_CACHE_MAX_SHARDS.get(name),
                "total_bytes": total_bytes,
            },
        )
        _data_vol.commit()
        elapsed = round(time.perf_counter() - t0, 2)
        results[name] = {
            "cached": True,
            "reused": False,
            "format": fmt,
            "num_files": len(chosen),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "elapsed_s": elapsed,
        }
        print(  # noqa: T201
            f"[hf_cache] cached {name}: {len(chosen)} {fmt} files, "
            + f"{results[name]['total_mb']} MiB in {elapsed}s",
            flush=True,
        )

    return {
        "cache_root": str(cache_root),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "sources": results,
    }


@app.function(
    image=_cpu_image,
    cpu=float(BUILD_CPU_CORES),
    memory=BUILD_MEMORY_MIB,
    timeout=7_200,
    retries=0,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
    secrets=[_hf_secret],
    volumes={
        mt.REMOTE_DATA_MOUNT: _data_vol.with_mount_options(read_only=True),
        mt.REMOTE_RUNS_MOUNT: _runs_vol,
    },
)
def run_modal_build(  # pragma: no cover - Modal remote entrypoint
    data_config: dict[str, object],
    build_id: str,
    seed: int = 42,
    is_fixture: bool = False,  # noqa: FBT001, FBT002
    cache_elapsed_s: float = 0.0,
) -> dict[str, object]:
    """Execute CPU-only post-training build on Modal with reload-before-check and two-phase commit -> reload -> verify -> complete."""
    _data_vol.reload()
    _runs_vol.reload()
    data_cfg = PostTrainDataConfig.from_dict(data_config)
    data_mount = Path(mt.REMOTE_DATA_MOUNT)
    tok_path = data_mount / data_cfg.tokenizer_relpath
    fw_dir = data_mount / data_cfg.firewall_relpath
    hf_cache_dir = data_mount / DEFAULT_HF_CACHE_RELPATH
    public_eval_cache_dir = (
        data_mount / DEFAULT_POSTTRAIN_EVAL_CACHE_RELPATH
        if not is_fixture
        else _discover_public_eval_cache_dir(data_mount)
    )
    runs_root = Path(mt.REMOTE_RUNS_MOUNT)

    def _commit_and_reload() -> None:
        _runs_vol.commit()
        _runs_vol.reload()

    manifest, receipt = build_posttrain_release(
        data_cfg=data_cfg,
        build_id=build_id,
        tokenizer_path=tok_path,
        out_root=runs_root,
        benchmark_firewall_dir=fw_dir,
        public_eval_cache_dir=public_eval_cache_dir,
        require_firewall=not is_fixture,
        seed=seed,
        is_fixture=is_fixture,
        hf_loader=_make_cached_hf_loader(hf_cache_dir),
        pre_publish_hook=_commit_and_reload,
        cache_elapsed_s=cache_elapsed_s,
        builder_usd_per_hour=CPU_USD_PER_HOUR if data_cfg.targeted_preferences else BUILD_CPU_USD_PER_HOUR,
        verifier_usd_per_hour=VERIFIER_WORKER_USD_PER_HOUR,
    )
    _runs_vol.commit()
    return {"manifest": asdict(manifest), "receipt": receipt}


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917  # pragma: no cover - Modal local entrypoint
    config: str = _DEFAULT_CONFIG,
    build_id: str = "pt_cd2_v8",
    seed: int = 42,
    fixture: bool = False,  # noqa: FBT001, FBT002
    cache_hf: bool = False,  # noqa: FBT001, FBT002
    force_cache: bool = False,  # noqa: FBT001, FBT002
) -> None:
    """Trigger the CPU-only Modal post-training HF cache mirror and/or data build."""
    if cache_hf:
        cache_res = run_modal_cache_hf.remote(force=force_cache)
        print(json.dumps(cache_res, indent=2, sort_keys=True))  # noqa: T201
        return
    data_cfg = load_data_config(Path(config))
    cache_elapsed_s = 0.0
    if (
        not fixture
        and not data_cfg.targeted_preferences
        and data_cfg.require_tested_imported_code
        and data_cfg.hf_source_shares.get("code", {}).get("opencodeinstruct")
    ):
        # A v6 mirror may contain only eight shards. Check/extend it before the
        # builder mounts the data volume read-only and starts the expensive scan.
        cache_res = run_modal_cache_hf.remote(source_names=["opencodeinstruct"], force=force_cache)
        cache_elapsed_s = float(str(cache_res["elapsed_s"]))
    builder = run_modal_build
    if data_cfg.targeted_preferences:
        builder = builder.with_options(cpu=4.0, memory=16384, timeout=600, retries=0, scaledown_window=2)
    res = builder.remote(
        data_cfg.to_dict(),
        build_id,
        seed,
        fixture,
        cache_elapsed_s=cache_elapsed_s,
    )
    print(json.dumps(res, indent=2, sort_keys=True))  # noqa: T201
