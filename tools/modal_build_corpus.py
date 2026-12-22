r"""Durable parallel Modal CPU builder for Corpus v5 (`sota_v5_21b`) on ARO Arm C.

Builds reproducible, capability-complete multi-phase corpora (`L=512` main + `L=2,048` extension
+ `L=8,192` long_extension) directly on the Modal `aro-data` volume under
`scaling_v5/<run_name>/<build_id>/` (leaving `scaling_v4` untouched):
  - Stage 1: Pinned benchmark registry (`benchmark_registry.py`) & compact mmap-able 128-bit
             n-gram + small Rust AC decontamination firewall (frozen 8 + BoolQ + GSM8K +
             HumanEval + full PG-19 val/test books).
  - Stage 2: Upfront Parquet schema preflight + train-only stratified 1.0 GB Tokenizer v5 fit
             (`V=49,152`, 32 specials, Qwen-style ` ?\\p{N}` regex, independently UTF-8-trimmed
             strata, fail-closed exact vocab verification before receipt publication).
  - Stage 3: Parallel Modal CPU ingestion of raw web/math/books, multi-language permissive code
             (`codeparrot/github-code`, 20 curated languages, independent LTR/long/PSM quotas),
             sharded capability adapters (SmolTalk2, sharded OpenThoughts3, Synth-APIGen), and
             locally-authored verified tool loops with family-level split isolation.
  - Stage 4: Global cluster dedup (including held-out overflow quarantine), non-destructive
             replenishable filler pools, exact joint predicate census, proportional raw mixing,
             block-boundary-aware atomic scheduling, post-pack composition gates, fresh-volume
             full-binary certification, and `COMPLETE.json` publication last.

Usage:
  uv run modal run tools/modal_build_corpus.py --preset smoke_v5 --build-id smoke01
  uv run modal run tools/modal_build_corpus.py --preset sota_v5_21b --build-id b01
"""

from __future__ import annotations

import hashlib
import importlib
import json
import random
import resource
import shutil
import string
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import modal
import numpy as np

from aro.data.benchmark_registry import (
    PINNED_BENCHMARK_SPECS,
    benchmark_registry_sha256,
    extract_firewall_spans,
    validate_benchmark_rows,
)
from aro.data.chat_format import (
    EOD_ID,
    FORMATTER_VERSION,
    IM_END_ID,
    IM_START_ID,
    V5_SPECIAL_TOKENS,
    EncodedStructuredRecord,
    adapt_openthoughts_row,
    adapt_smoltalk2_row,
    adapt_synth_apigen_row,
    build_psm_fim_example,
    canonical_json,
    encode_literal,
    render_conversation,
)
from aro.data.local_tool_fixtures import generate_local_tool_loops
from aro.data.scaling_corpus import (
    LongDocumentRecord,
    atomic_write_json,
    collect_exact_utf8_byte_prefix,
    decode_token_ids_to_bytes,
    load_verified_tokenizer,
    sha256_file,
    token_id_byte_table,
    verify_corpus_manifest,
)
from aro.data.sota_corpus import (
    BenchmarkFirewall,
    ExactDocDeduplicator,
    SotaTokenizerReport,
    accept_code_document,
    exact_token_bytes,
    extract_github_code_row,
    train_sota_byte_bpe,
)
from aro.data.v5_packer import (
    ProportionalRawMixer,
    allocate_integer_quotas,
    compute_schedulable_atomic_capacity,
    pack_v5_block,
    schedule_atomic_updates_with_report,
    stable_pack_digest,
    write_v5_blocks_manifest,
)
from aro.data.v5_recipe import (
    V5_CODE_LANGUAGES,
    V5_COOLDOWN_V2_PPM,
    V5_COOLDOWN_V2_VERSION,
    V5_EXT_PPM,
    V5_FIT_BYTES,
    V5_LONG_EXT_PPM,
    V5_MAIN_PPM,
    V5_RAW_EVAL_PPM,
    V5_SEED,
    V5_SMOLTALK2_SPLITS,
    V5_SOURCE_CAPABILITY_CLASS,
    V5_SOURCE_REVISIONS,
    build_v5_preset,
    compute_v5_phase_atomic_capacity,
    compute_v5_surplus_filler_caps,
    cooldown_v2_recipe_sha256,
    max_cluster_uses,
    plan_feasible_phase_quotas,
    plan_v5_long_eval_doc_quotas,
    route_v5_group_split,
    verify_cooldown_v2_tail_composition,
    verify_global_parent_exposures,
    verify_packed_phase_composition,
    verify_reader_order_prefix_composition,
    write_v5_capability_eval_panel,
    write_v5_complete_marker,
    write_v5_raw_eval_split,
    write_v5_root_manifest,
    write_v5_update_composition,
)
from aro.data.v5_stage_helpers import (
    KIND_TO_U8,
    SPLIT_TO_U8,
    build_non_destructive_filler_pool,
    canonical_cap_cluster_key,
    canonical_raw_cluster_key,
    census_staged_predicate,
    collect_held_out_summary,
    commit_staged_record,
    conv_firewall_text,
    extract_fineweb_row,
    iter_staged_candidates,
    iter_staged_uncommitted,
    load_digest_set,
    load_valid_stage_receipt,
    mix_raw_eval_docs_with_accounting,
    release_uncommitted_record,
    release_unused_filler,
    rendered_conv_digest,
    rendered_token_ids_digest,
    write_digest_set,
    write_stage_receipt,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from numpy.typing import NDArray
    from tokenizers import Tokenizer

    from aro.data.chat_format import ChatConversation
    from aro.data.v5_packer import (
        AtomicPlacement,
        PackableRecord,
        PackedBlockResult,
    )
    from aro.data.v5_recipe import FeasibleQuotaPlan, V5CorpusPreset, V5PhaseName

app = modal.App("aro-build-corpus-v5")

_DATA_VOLUME_NAME = "aro-data"
_REMOTE_DATA_MOUNT = "/data"
_CD2_FILE_ORDER_SEED_OFFSET = 1009
_CD2_COSMOPEDIA_FORMATS = frozenset({"textbook", "textbook_unconditionned_topic"})

_cpu_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install(
        "ahocorasick-rs>=0.22.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.28.0",
        "numpy",
        "pyarrow>=18.0.0",
        "tokenizers==0.23.3",
        "tqdm",
    )
    .add_local_python_source("aro")
)

_data_vol = modal.Volume.from_name(_DATA_VOLUME_NAME, create_if_missing=True, version=2)
_ENCODE_BATCH_SIZE = 2048
_ENCODE_BATCH_MAX_CHARS = 4_000_000


class _LoadDatasetFn(Protocol):
    def __call__(
        self,
        path: str,
        name: str | None = None,
        *,
        split: str | None = None,
        streaming: bool = False,
        revision: str | None = None,
    ) -> Iterable[Mapping[str, object]]: ...


class _HfApiProto(Protocol):
    def list_repo_files(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        repo_type: str | None = None,
    ) -> list[str]: ...


class _HfDownloadFn(Protocol):
    def __call__(
        self,
        *,
        repo_id: str,
        filename: str,
        repo_type: str,
        revision: str,
        local_dir: str,
    ) -> str: ...


class _ArrowColumn(Protocol):
    def to_pylist(self) -> list[object]: ...


class _ArrowBatch(Protocol):
    def column(self, name: str) -> _ArrowColumn: ...


class _ParquetSchema(Protocol):
    @property
    def names(self) -> list[str]: ...


class _ParquetFileProto(Protocol):
    def __init__(self, source: str) -> None: ...

    @property
    def schema_arrow(self) -> _ParquetSchema: ...

    def iter_batches(
        self,
        *,
        batch_size: int = 65536,
        columns: Sequence[str] | None = None,
    ) -> Iterable[_ArrowBatch]: ...


def _peak_rss_mib() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def _load_hf_dataset(
    repo: str,
    config: str | None = None,
    *,
    split: str,
    streaming: bool = False,
    revision: str | None = None,
) -> Iterable[Mapping[str, object]]:
    ds_mod = importlib.import_module("datasets")
    load_fn = cast("_LoadDatasetFn", ds_mod.load_dataset)
    if revision is not None:
        return load_fn(repo, config, split=split, streaming=streaming, revision=revision)
    return load_fn(repo, config, split=split, streaming=streaming)


def _discover_strict_files(  # noqa: PLR0913
    repo_id: str,
    *,
    revision: str,
    suffix: str,
    config_prefix: str | None = None,
    split_substr: str | None = None,
    seed: int = V5_SEED,
) -> list[str]:
    """List deterministic shuffled data files; fail loudly on missing expected config/split."""
    hub_mod = importlib.import_module("huggingface_hub")
    api_cls = cast("type[_HfApiProto]", hub_mod.HfApi)
    files = sorted(
        f for f in api_cls().list_repo_files(repo_id, revision=revision, repo_type="dataset")
        if f.endswith(suffix)
    )
    if config_prefix:
        pfx = f"{config_prefix}/"
        files = [f for f in files if f.startswith(pfx) or f"/{pfx}" in f]
        if not files:
            raise RuntimeError(
                f"No {suffix} files matching config {config_prefix!r} in {repo_id}@{revision}"
            )
    if split_substr:
        by_split = [f for f in files if split_substr in Path(f).name]
        if not by_split:
            raise RuntimeError(
                f"No {suffix} files matching split {split_substr!r} in {repo_id}@{revision}"
            )
        files = by_split
    if not files:
        raise RuntimeError(f"No {suffix} files found in {repo_id}@{revision}")
    rng = random.Random(f"{seed}:{repo_id}:{config_prefix}:{split_substr}")  # noqa: S311
    rng.shuffle(files)
    return files


def _preflight_parquet_schema(
    repo_id: str,
    revision: str,
    files: Sequence[str],
    required_columns: Sequence[str],
) -> list[str]:
    """Verify the first Parquet shard exposes all `required_columns` before expensive work."""
    hub_mod = importlib.import_module("huggingface_hub")
    pq_mod = importlib.import_module("pyarrow.parquet")
    dl_fn = cast("_HfDownloadFn", hub_mod.hf_hub_download)
    pq_cls = cast("type[_ParquetFileProto]", pq_mod.ParquetFile)
    with tempfile.TemporaryDirectory(prefix="aro_v5_preflight_") as tmp_dir:
        local_path = Path(
            dl_fn(
                repo_id=repo_id,
                filename=files[0],
                repo_type="dataset",
                revision=revision,
                local_dir=tmp_dir,
            )
        )
        pf = pq_cls(str(local_path))
        avail = sorted(pf.schema_arrow.names)
        missing = [c for c in required_columns if c not in avail]
        if missing:
            raise RuntimeError(
                f"Preflight schema failure in {repo_id}@{revision[:10]} ({files[0]}): "
                + f"missing {missing}, available {avail}"
            )
        return avail


def _iter_parquet_rows(  # noqa: PLR0913
    repo_id: str,
    revision: str,
    files: Sequence[str],
    columns: Sequence[str],
    *,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> Iterator[dict[str, object]]:
    hub_mod = importlib.import_module("huggingface_hub")
    pq_mod = importlib.import_module("pyarrow.parquet")
    dl_fn = cast("_HfDownloadFn", hub_mod.hf_hub_download)
    pq_cls = cast("type[_ParquetFileProto]", pq_mod.ParquetFile)
    my_files = files[shard_idx::num_shards]
    with tempfile.TemporaryDirectory(prefix="aro_v5_pq_") as tmp_dir:
        for rel_file in my_files:
            local_path = Path(
                dl_fn(
                    repo_id=repo_id,
                    filename=rel_file,
                    repo_type="dataset",
                    revision=revision,
                    local_dir=tmp_dir,
                )
            )
            try:
                pf = pq_cls(str(local_path))
                avail = set(pf.schema_arrow.names)
                missing = [c for c in columns if c not in avail]
                if missing:
                    raise RuntimeError(
                        f"Schema drift in {repo_id}/{rel_file}: missing columns {missing}, have {sorted(avail)}"
                    )
                for batch in pf.iter_batches(batch_size=_ENCODE_BATCH_SIZE, columns=list(columns)):
                    cols_data = {c: batch.column(c).to_pylist() for c in columns}
                    n_rows = len(cols_data[columns[0]])
                    for idx in range(n_rows):
                        yield {c: cols_data[c][idx] for c in columns}
            finally:
                local_path.unlink(missing_ok=True)


def _conv_fit_payloads(conv: ChatConversation) -> list[str]:
    """Extract validated literal text and canonical JSON payloads without role glue/wrappers."""
    out: list[str] = []
    for t in conv.turns:
        if t.content:
            out.append(t.content)
        if t.think:
            out.append(t.think)
        if t.tools:
            out.append(canonical_json([d.to_wire_dict() for d in t.tools]))
        for call in t.tool_calls:
            out.append(canonical_json(call.to_wire_dict()))
        for resp in t.tool_responses:
            out.append(canonical_json(resp.to_wire_dict()))
    return out


def _iter_raw_source_rows(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    src_name: str,
    *,
    seed: int,
    shard_idx: int = 0,
    num_shards: int = 1,
    file_order_seed: int | None = None,
    cosmopedia_formats: frozenset[str] | None = None,
) -> Iterator[tuple[str, str | None, str | None, str | None, str | None, str | None, int | None]]:
    """Shared raw-source iterator yielding `(text, url, repo_name, path_str, license, language, int_score)`.

    Used identically by Stage 2 tokenizer fitting and Stage 3 raw ingestion so Parquet
    schemas and canonical cluster/provenance metadata NEVER drift between stages (`P0-A`, `P1-B`).
    """
    order_seed = seed if file_order_seed is None else file_order_seed
    if src_name == "fineweb":
        repo = "HuggingFaceTB/smollm-corpus"
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(
            repo, revision=rev, suffix=".parquet", config_prefix="fineweb-edu-dedup",
            split_substr="train", seed=order_seed,
        )
        for r in _iter_parquet_rows(repo, rev, files, ("text", "metadata"), shard_idx=shard_idx, num_shards=num_shards):
            extracted = extract_fineweb_row(r)
            if extracted is not None:
                text, url = extracted
                meta_obj = r.get("metadata")
                raw_score = cast("Mapping[str, object]", meta_obj).get("int_score") if isinstance(meta_obj, dict) else None
                int_score = int(raw_score) if isinstance(raw_score, (int, float)) else None
                yield text, url, None, None, None, None, int_score
        return

    if src_name == "dclm":
        repo = "mlfoundations/dclm-baseline-1.0-parquet"
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(repo, revision=rev, suffix=".parquet", seed=order_seed)
        for r in _iter_parquet_rows(repo, rev, files, ("text", "url"), shard_idx=shard_idx, num_shards=num_shards):
            if isinstance(r.get("text"), str) and r["text"]:
                u = str(r["url"]) if isinstance(r.get("url"), str) and r["url"] else None
                yield str(r["text"]), u, None, None, None, None, None
        return

    if src_name == "cosmopedia":
        repo = "HuggingFaceTB/smollm-corpus"
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(
            repo, revision=rev, suffix=".parquet", config_prefix="cosmopedia-v2",
            split_substr="train", seed=order_seed,
        )
        cols: tuple[str, ...] = ("text", "format") if cosmopedia_formats is not None else ("text",)
        for r in _iter_parquet_rows(repo, rev, files, cols, shard_idx=shard_idx, num_shards=num_shards):
            if cosmopedia_formats is not None and r.get("format") not in cosmopedia_formats:
                continue
            if isinstance(r.get("text"), str) and r["text"]:
                yield str(r["text"]), None, None, None, None, None, None
        return

    if src_name == "finemath":
        repo = "HuggingFaceTB/finemath"
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(
            repo, revision=rev, suffix=".parquet", config_prefix="finemath-4plus",
            split_substr="train", seed=order_seed,
        )
        for r in _iter_parquet_rows(repo, rev, files, ("text", "url"), shard_idx=shard_idx, num_shards=num_shards):
            if isinstance(r.get("text"), str) and r["text"]:
                u = str(r["url"]) if isinstance(r.get("url"), str) and r["url"] else None
                yield str(r["text"]), u, None, None, None, None, None
        return

    if src_name == "code":
        repo = "codeparrot/github-code"
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(repo, revision=rev, suffix=".parquet", split_substr="train", seed=order_seed)
        # Physical Parquet schema of `codeparrot/github-code` exposes `content`, `repo_name`, `path`, `license`
        # (NOT `code`/`language`, which were synthesized by the legacy dataset script) (`P0-A`, `P1-B`).
        for r in _iter_parquet_rows(
            repo, rev, files, ("content", "repo_name", "path", "license"),
            shard_idx=shard_idx, num_shards=num_shards,
        ):
            extracted = extract_github_code_row(r)
            if extracted is not None:
                code_txt, repo_n, path_str, lic, lang = extracted
                yield code_txt, None, repo_n, path_str, lic, lang, None
        return

    if src_name == "pg19":
        repo = "emozilla/pg19"
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(repo, revision=rev, suffix=".parquet", split_substr="train", seed=order_seed)
        for r in _iter_parquet_rows(repo, rev, files, ("text",), shard_idx=shard_idx, num_shards=num_shards):
            txt = r.get("text")
            if isinstance(txt, str) and txt:
                yield txt, None, None, None, None, None, None
        return

    raise ValueError(f"Unknown raw source {src_name!r}")


def _verify_or_init_build_spec(out_dir: Path, build_spec: Mapping[str, object]) -> str:
    """Bind a build directory immutably to one `build_spec_sha256` (refuse incompatible reuse)."""
    spec_sha = stable_pack_digest(dict(build_spec))
    spec_path = out_dir / "build_spec.json"
    if spec_path.is_file():
        existing = cast("dict[str, object]", json.loads(spec_path.read_text(encoding="utf-8")))
        if str(existing.get("build_spec_sha256", "")) != spec_sha:
            raise RuntimeError(
                f"Build directory {out_dir} already belongs to build_spec_sha256="
                + f"{existing.get('build_spec_sha256')!r}, refusing reuse for {spec_sha!r}"
            )
        return spec_sha
    if (out_dir / "COMPLETE.json").is_file():
        raise RuntimeError(f"Refusing to initialize build_spec over completed release {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _ = atomic_write_json(spec_path, {**dict(build_spec), "build_spec_sha256": spec_sha})
    return spec_sha


_STAGE1_EXPECTED_OUTPUTS = (
    "firewall_bin/firewall_index.json",
    "firewall_bin/ngram_hi.npy",
    "firewall_bin/ngram_lo.npy",
    "firewall_bin/ngram_task.npy",
)
_STAGE2_EXPECTED_OUTPUTS = (
    "tokenizer.json",
    "token_byte_lengths.bin",
    "tokenizer_report.json",
    "tokenizer_fit_manifest.json",
    "fit_content_digests.bin",
    "fit_group_digests.bin",
    "fit_rendered_digests.bin",
)
_STAGE3_RAW_EXPECTED_OUTPUTS = (
    "tokens.u16",
    "lengths.u32",
    "digests.bin",
    "group_digests.bin",
    "rendered_digests.bin",
    "splits.u8",
    "kinds.u8",
    "overflow_held_content.bin",
    "overflow_held_groups.bin",
    "eval_dev_fim.json",
    "eval_final_fim.json",
)


_UPSTREAM_HASH_KEYS = (
    "tokenizer_sha256",
    "byte_table_sha256",
    "firewall_index_sha256",
    "fit_content_digests_sha256",
    "fit_group_digests_sha256",
    "fit_rendered_digests_sha256",
)


def _upstream_hashes_from(expected_map: Mapping[str, object]) -> dict[str, str]:
    """Extract Stage 1/2 upstream hashes supplied by the driver job payload."""
    return {k: str(expected_map.get(k, "")) for k in _UPSTREAM_HASH_KEYS}


_STAGE3_CAP_EXPECTED_OUTPUTS = (
    "tokens.u16",
    "lengths.u32",
    "digests.bin",
    "group_digests.bin",
    "rendered_digests.bin",
    "splits.u8",
    "kinds.u8",
    "overflow_held_content.bin",
    "overflow_held_groups.bin",
    "overflow_held_rendered.bin",
    "eval_dev.json",
    "eval_final.json",
)


@app.function(
    image=_cpu_image,
    cpu=2.0,
    memory=4096,
    timeout=600,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage0_check_existing_complete(
    run_dir_rel: str,
    preset_name: str,
    build_spec: dict[str, object],
) -> dict[str, object] | None:
    """Verify and return immediately if `run_dir_rel` already holds a complete certified v5 release (`P1-A`)."""
    _data_vol.reload()
    out_dir = Path(_REMOTE_DATA_MOUNT) / run_dir_rel
    if not (out_dir / "COMPLETE.json").is_file():
        return None
    spec_sha = stable_pack_digest(dict(build_spec))
    spec_path = out_dir / "build_spec.json"
    if spec_path.is_file():
        existing = cast("dict[str, object]", json.loads(spec_path.read_text(encoding="utf-8")))
        if str(existing.get("build_spec_sha256", "")) != spec_sha:
            raise RuntimeError(
                f"Completed release at {out_dir} belongs to build_spec_sha256="
                + f"{existing.get('build_spec_sha256')!r}, refusing reuse for {spec_sha!r}"
            )
    raw_m = cast("dict[str, object]", json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")))
    tok_sha = str(raw_m["tokenizer_sha256"])
    for phase_chk in ("main", "extension", "long_extension"):
        _ = verify_corpus_manifest(
            out_dir,
            phase=phase_chk,
            expected_tokenizer_sha256=tok_sha,
            verify_train=True,
            require_complete=True,
        )
    return {
        "manifest_root_sha256": str(raw_m["manifest_root_sha256"]),
        "recipe_sha256": str(raw_m["recipe_sha256"]),
        "tokenizer_sha256": tok_sha,
        "main_tokens": raw_m["main_tokens"],
        "extension_tokens": raw_m["extension_tokens"],
        "long_extension_tokens": raw_m.get("long_extension_tokens", 0),
        "preset_name": preset_name,
        "already_complete": True,
    }


# ---------------------------------------------------------------------------
# Stage 1: Pinned Benchmark Registry & Compact Mmap Binary Firewall
# ---------------------------------------------------------------------------


@app.function(
    image=_cpu_image,
    cpu=8.0,
    memory=24576,
    timeout=1800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage1_build_firewall(  # noqa: PLR0914, PLR0915
    run_dir_rel: str,
    build_spec: dict[str, object],
    ngram_words: int = 13,
) -> dict[str, object]:
    """Build pinned compact binary decontamination firewall from `benchmark_registry.py`."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(_REMOTE_DATA_MOUNT) / run_dir_rel
    spec_sha = _verify_or_init_build_spec(out_dir, build_spec)
    fw_bin_dir = out_dir / "firewall_bin"
    receipt_path = out_dir / "stage1_done.json"

    cached = load_valid_stage_receipt(
        receipt_path,
        expected_build_spec_sha256=spec_sha,
        base_dir=out_dir,
        expected_output_keys=_STAGE1_EXPECTED_OUTPUTS,
    )
    if cached is not None:
        return cached

    fw = BenchmarkFirewall(ngram_words=ngram_words)
    task_counts: dict[str, int] = {}
    reg_sha = benchmark_registry_sha256()

    for spec in PINNED_BENCHMARK_SPECS:
        rows = list(
            _load_hf_dataset(
                spec.hf_repo,
                spec.hf_config,
                split=spec.hf_split,
                streaming=False,
                revision=spec.hf_revision,
            )
        )
        validate_benchmark_rows(spec, rows)
        task_counts[spec.task] = len(rows)
        if spec.task == "wikitext103":
            # Assemble complete WikiText-103 articles matching `public_eval.py`.
            wt_articles: list[str] = []
            buf: list[str] = []
            for r in rows:
                ln = str(r["text"])
                if ln.startswith(" = ") and not ln.startswith(" = = ") and buf:
                    txt = "".join(buf).strip()
                    if txt:
                        wt_articles.append(txt)
                    buf = [ln]
                else:
                    buf.append(ln)
            if buf:
                txt = "".join(buf).strip()
                if txt:
                    wt_articles.append(txt)
            _ = fw.add_benchmark_record(spec.task, wt_articles)
            continue

        fields_all: list[str] = []
        pairs_all: list[str] = []
        math_all: list[str] = []
        code_all: list[str] = []
        for r in rows:
            spans = extract_firewall_spans(spec.task, r)
            fields_all.extend(spans.fields)
            pairs_all.extend(spans.disambiguated_pairs)
            math_all.extend(spans.math_spans)
            code_all.extend(spans.code_spans)
        _ = fw.add_benchmark_record(
            spec.task,
            fields_all,
            disambiguated_pairs=pairs_all,
            math_spans=math_all,
            code_spans=code_all,
        )

    _ = fw.save_binary(
        fw_bin_dir,
        extra_meta={
            "benchmark_registry_sha256": reg_sha,
            "task_counts": task_counts,
        },
    )
    fw_json_path = fw_bin_dir / "firewall_index.json"
    fw_json_sha = sha256_file(fw_json_path)
    rep = fw.report()
    fw.close()

    # Verify reload + throughput on a 256-doc synthetic benchmark before committing.
    fw_check = BenchmarkFirewall.load_binary(fw_bin_dir, verify_hashes=True)
    t_probe = time.perf_counter()
    for i in range(256):
        _ = fw_check.match_task(f"synthetic throughput probe document number {i} " * 30)
    probe_dps = round(256.0 / max(1e-6, time.perf_counter() - t_probe), 1)
    fw_check.close()

    receipt = write_stage_receipt(
        receipt_path,
        build_spec_sha256=spec_sha,
        output_files={
            "firewall_bin/firewall_index.json": fw_json_path,
            "firewall_bin/ngram_hi.npy": fw_bin_dir / "ngram_hi.npy",
            "firewall_bin/ngram_lo.npy": fw_bin_dir / "ngram_lo.npy",
            "firewall_bin/ngram_task.npy": fw_bin_dir / "ngram_task.npy",
        },
        payload={
            "firewall_index_sha256": fw_json_sha,
            "benchmark_registry_sha256": reg_sha,
            "task_counts": task_counts,
            "report": asdict(rep),
            "probe_docs_per_sec": probe_dps,
            "peak_rss_mib": _peak_rss_mib(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    _data_vol.commit()
    return receipt


# ---------------------------------------------------------------------------
# Stage 2: Schema Preflight + Train-Only Stratified Tokenizer v5 Fit
# ---------------------------------------------------------------------------


@app.function(
    image=_cpu_image,
    cpu=16.0,
    memory=65536,
    timeout=3600,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage2_fit_tokenizer(  # noqa: PLR0914, PLR0915
    run_dir_rel: str,
    preset_name: str,
    build_spec: dict[str, object],
    fw_index_sha256: str = "",
) -> dict[str, object]:
    """Run upfront Parquet schema preflight, then fit & certify Tokenizer v5 on train-only strata."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(_REMOTE_DATA_MOUNT) / run_dir_rel
    spec_sha = _verify_or_init_build_spec(out_dir, build_spec)
    receipt_path = out_dir / "stage2_done.json"
    expected_fw_sha = fw_index_sha256 or sha256_file(out_dir / "firewall_bin" / "firewall_index.json")
    upstream = {"firewall_index_sha256": expected_fw_sha}

    cached = load_valid_stage_receipt(
        receipt_path,
        expected_build_spec_sha256=spec_sha,
        base_dir=out_dir,
        expected_upstream_hashes=upstream,
        expected_output_keys=_STAGE2_EXPECTED_OUTPUTS,
    )
    if cached is not None:
        return {
            **cast("dict[str, object]", cached["tokenizer_report"]),
            "fit_content_digests_sha256": str(cached["fit_content_digests_sha256"]),
            "fit_group_digests_sha256": str(cached["fit_group_digests_sha256"]),
            "fit_rendered_digests_sha256": str(cached["fit_rendered_digests_sha256"]),
        }

    preset = build_v5_preset("smoke_v5" if preset_name == "smoke_v5" else "sota_v5_21b")

    # 1. Upfront schema preflight for ALL Parquet sources BEFORE any expensive fitting (`P0-A`, `P0-B`).
    preflight_specs: list[tuple[str, str | None, str | None, tuple[str, ...]]] = [
        ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train", ("text", "metadata")),
        ("mlfoundations/dclm-baseline-1.0-parquet", None, None, ("text", "url")),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", ("text",)),
        ("HuggingFaceTB/finemath", "finemath-4plus", "train", ("text", "url")),
        ("codeparrot/github-code", None, "train", ("content", "repo_name", "path", "license")),
        ("emozilla/pg19", None, "train", ("text",)),
        ("HuggingFaceTB/smoltalk2", "Mid", "OpenThoughts3_1.2M", ("messages",)),
    ]
    preflight_schemas: dict[str, list[str]] = {}
    for repo, cfg_pfx, spl_sub, req_cols in preflight_specs:
        rev = V5_SOURCE_REVISIONS[repo]
        files = _discover_strict_files(
            repo, revision=rev, suffix=".parquet", config_prefix=cfg_pfx, split_substr=spl_sub, seed=preset.seed
        )
        preflight_schemas[f"{repo}:{cfg_pfx or 'default'}:{spl_sub or 'all'}"] = _preflight_parquet_schema(
            repo, rev, files, req_cols
        )

    fw = BenchmarkFirewall.load_binary(out_dir / "firewall_bin", verify_hashes=True)
    dedup = ExactDocDeduplicator()
    total_fit_ref = sum(V5_FIT_BYTES.values())
    scale = float(preset.tokenizer_fit_bytes) / float(total_fit_ref)
    target_by_src = {k: max(10_000, round(v * scale)) for k, v in V5_FIT_BYTES.items()}

    sample_texts: list[str] = []
    fit_bytes_actual: dict[str, int] = dict.fromkeys(target_by_src, 0)
    fit_parents_accepted: dict[str, int] = dict.fromkeys(target_by_src, 0)
    fit_content_digests: set[bytes] = set()
    fit_group_digests: set[bytes] = set()
    fit_rendered_digests: set[bytes] = set()
    shortfall_bytes = 0

    def _collect_raw_stratum(src_key: str, *, is_code: bool = False) -> None:
        nonlocal shortfall_bytes
        budget = target_by_src[src_key]
        raw_texts: list[str] = []
        raw_bytes = 0
        parents = 0
        for text, url, repo_name, _path_str, lic, lang, _int_score in _iter_raw_source_rows(
            src_key, seed=preset.seed
        ):
            if is_code and not accept_code_document(
                text, lic, language=lang, allowed_languages=V5_CODE_LANGUAGES
            ):
                continue
            if fw.match_task(text) is not None:
                continue
            d_dig, g_key = canonical_raw_cluster_key(text, url=url, repo_name=repo_name, is_code=is_code)
            if not dedup.accept_digest(d_dig, url_digest=g_key if (not is_code and g_key != d_dig) else None):
                continue
            # Route by canonical cluster group (`g_key` == repo/URL when present, else content) so
            # fit agrees 100% with Stage 3 raw group routing (`P0-4`).
            if (
                route_v5_group_split(
                    g_key,
                    is_capability=False,
                    seed=preset.seed,
                    raw_holdout_bucket_size=preset.raw_holdout_bucket_size,
                    cap_holdout_bucket_size=preset.cap_holdout_bucket_size,
                )
                != "train"
            ):
                continue
            raw_texts.append(text)
            fit_content_digests.add(d_dig)
            fit_group_digests.add(g_key)
            parents += 1
            raw_bytes += len(text.encode("utf-8"))
            if raw_bytes >= budget:
                break
        trimmed, used = collect_exact_utf8_byte_prefix(raw_texts, budget)
        sample_texts.extend(trimmed)
        fit_bytes_actual[src_key] = used
        fit_parents_accepted[src_key] = parents
        if used < budget:
            shortfall_bytes += budget - used

    def _collect_cap_stratum(src_key: str) -> None:  # noqa: PLR0912, PLR0914
        nonlocal shortfall_bytes
        budget = target_by_src[src_key]
        cfg_name, split_name = V5_SMOLTALK2_SPLITS[src_key]
        ds = _load_hf_dataset(
            "HuggingFaceTB/smoltalk2",
            cfg_name,
            split=split_name,
            streaming=True,
            revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        )
        raw_segs: list[str] = []
        raw_bytes = 0
        parents = 0
        for row in ds:
            if src_key == "magpie":
                conv_full = adapt_smoltalk2_row(row, first_exchange_only=False, forbid_think=True)
                if conv_full is None:
                    continue
                id_txt = conv_firewall_text(conv_full)
                conv_fit = adapt_smoltalk2_row(row, first_exchange_only=True, forbid_think=True) or conv_full
            elif src_key == "system_think":
                conv_full = adapt_smoltalk2_row(row, require_think=True)
                if conv_full is None:
                    continue
                id_txt = conv_firewall_text(conv_full)
                conv_fit = conv_full
            else:
                conv_full = adapt_smoltalk2_row(row, require_closed_tool_loop=True)
                if conv_full is None:
                    continue
                id_txt = conv_firewall_text(conv_full)
                conv_fit = conv_full

            if fw.match_task(id_txt) is not None:
                continue
            d_dig, g_key = canonical_cap_cluster_key(source=src_key, raw_identity_text=id_txt)
            if not dedup.accept_digest(d_dig):
                continue
            r_dig = d_dig if conv_fit is conv_full else rendered_conv_digest(conv_fit)
            # Route conservatively on BOTH full parent/group AND rendered payload so identical
            # first-exchange renderings can NEVER cross fit -> dev/final (`P0-4`)!
            if (
                route_v5_group_split(
                    g_key,
                    is_capability=True,
                    seed=preset.seed,
                    raw_holdout_bucket_size=preset.raw_holdout_bucket_size,
                    cap_holdout_bucket_size=preset.cap_holdout_bucket_size,
                )
                != "train"
                or route_v5_group_split(
                    r_dig,
                    is_capability=True,
                    seed=preset.seed,
                    raw_holdout_bucket_size=preset.raw_holdout_bucket_size,
                    cap_holdout_bucket_size=preset.cap_holdout_bucket_size,
                )
                != "train"
            ):
                continue
            fit_content_digests.add(d_dig)
            fit_group_digests.add(g_key)
            fit_rendered_digests.add(r_dig)
            parents += 1
            for seg in _conv_fit_payloads(conv_fit):
                raw_segs.append(seg)
                raw_bytes += len(seg.encode("utf-8"))
            if raw_bytes >= budget:
                break
        trimmed, used = collect_exact_utf8_byte_prefix(raw_segs, budget)
        sample_texts.extend(trimmed)
        fit_bytes_actual[src_key] = used
        fit_parents_accepted[src_key] = parents
        if used < budget:
            shortfall_bytes += budget - used

    try:
        for src_key, is_code in (
            ("dclm", False),
            ("cosmopedia", False),
            ("finemath", False),
            ("code", True),
            ("pg19", False),
        ):
            _collect_raw_stratum(src_key, is_code=is_code)
        for cap_key in ("magpie", "system_think", "hermes"):
            _collect_cap_stratum(cap_key)
        target_by_src["fineweb"] += shortfall_bytes
        _collect_raw_stratum("fineweb", is_code=False)
    finally:
        fw.close()

    total_actual_bytes = sum(fit_bytes_actual.values())
    if total_actual_bytes < int(preset.tokenizer_fit_bytes * 0.90):
        raise RuntimeError(
            f"Tokenizer fit corpus underfilled: {total_actual_bytes:,} < 90% of {preset.tokenizer_fit_bytes:,}"
        )
    fit_content_path = out_dir / "fit_content_digests.bin"
    fit_group_path = out_dir / "fit_group_digests.bin"
    fit_rendered_path = out_dir / "fit_rendered_digests.bin"
    fit_content_sha = write_digest_set(fit_content_path, fit_content_digests)
    fit_group_sha = write_digest_set(fit_group_path, fit_group_digests)
    fit_rendered_sha = write_digest_set(fit_rendered_path, fit_rendered_digests)

    rep = train_sota_byte_bpe(
        sample_texts,
        out_dir,
        vocab_size=preset.vocab_size,
        max_utf8_bytes=max(preset.tokenizer_fit_bytes, total_actual_bytes),
        special_tokens=V5_SPECIAL_TOKENS,
        require_exact_vocab=True,
    )
    fit_manifest_path = out_dir / "tokenizer_fit_manifest.json"
    _ = atomic_write_json(
        fit_manifest_path,
        {
            "preset_name": preset.preset_name,
            "formatter_version": FORMATTER_VERSION,
            "preflight_schemas": preflight_schemas,
            "target_bytes": target_by_src,
            "actual_bytes": fit_bytes_actual,
            "total_actual_bytes": total_actual_bytes,
            "accepted_parents": fit_parents_accepted,
            "fit_content_digests_count": len(fit_content_digests),
            "fit_content_digests_sha256": fit_content_sha,
            "fit_group_digests_sha256": fit_group_sha,
            "fit_rendered_digests_sha256": fit_rendered_sha,
            "redirected_shortfall_bytes": shortfall_bytes,
            "report": asdict(rep),
        },
    )
    _ = write_stage_receipt(
        receipt_path,
        build_spec_sha256=spec_sha,
        upstream_hashes=upstream,
        output_files={
            "tokenizer.json": out_dir / "tokenizer.json",
            "token_byte_lengths.bin": out_dir / "token_byte_lengths.bin",
            "tokenizer_report.json": out_dir / "tokenizer_report.json",
            "tokenizer_fit_manifest.json": fit_manifest_path,
            "fit_content_digests.bin": fit_content_path,
            "fit_group_digests.bin": fit_group_path,
            "fit_rendered_digests.bin": fit_rendered_path,
        },
        payload={
            "tokenizer_report": asdict(rep),
            "fit_content_digests_sha256": fit_content_sha,
            "fit_group_digests_sha256": fit_group_sha,
            "fit_rendered_digests_sha256": fit_rendered_sha,
            "peak_rss_mib": _peak_rss_mib(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    _data_vol.commit()
    return {
        **asdict(rep),
        "fit_content_digests_sha256": fit_content_sha,
        "fit_group_digests_sha256": fit_group_sha,
        "fit_rendered_digests_sha256": fit_rendered_sha,
    }


# ---------------------------------------------------------------------------
# Stage 3: Parallel Ingestion + Multi-Language Code FIM + Sharded Capabilities
# ---------------------------------------------------------------------------


def _natural_excerpt_ids(ids: list[int], max_len: int, digest: bytes) -> list[int]:
    if len(ids) <= max_len:
        return ids
    start = int.from_bytes(digest[:4], "little") % (len(ids) - max_len + 1)
    return ids[start : start + max_len]


@app.function(
    image=_cpu_image,
    cpu=8.0,
    memory=16384,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    max_containers=48,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage3_ingest_raw_shard(job: dict[str, object]) -> dict[str, object]:  # noqa: PLR0912, PLR0914, PLR0915
    """Ingest one raw source shard with independent train/dev/final/long and code-FIM quotas."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(_REMOTE_DATA_MOUNT) / str(job["run_dir_rel"])
    spec_sha = str(job["build_spec_sha256"])
    src_name = str(job["source"])
    shard_idx = int(cast("int", job["shard_idx"]))
    num_shards = int(cast("int", job["num_shards"]))
    target_train_tokens = int(cast("int", job["target_train_tokens"]))
    target_dev_tokens = int(cast("int", job.get("target_dev_tokens", 0)))
    target_final_tokens = int(cast("int", job.get("target_final_tokens", 0)))
    target_long_docs = int(cast("int", job.get("target_long_docs", 0)))
    target_long_train_tokens = int(cast("int", job.get("target_long_train_tokens", 0)))
    target_fim_main = int(cast("int", job.get("target_fim_main_tokens", 0)))
    target_fim_ext = int(cast("int", job.get("target_fim_ext_tokens", 0)))
    target_fim_long = int(cast("int", job.get("target_fim_long_tokens", 0)))
    target_fim_eval = int(cast("int", job.get("target_fim_eval_docs", 0)))
    long_eval_min_tokens = int(cast("int", job.get("long_eval_min_tokens", 2080)))
    raw_bucket_sz = int(cast("int", job["raw_holdout_bucket_size"]))
    cap_bucket_sz = int(cast("int", job["cap_holdout_bucket_size"]))
    seed = int(cast("int", job["seed"]))
    file_order_seed = int(cast("int", job.get("file_order_seed", seed)))
    cooldown_v2 = bool(job.get("cooldown_v2"))
    target_short_train_tokens = int(cast("int", job.get("target_short_train_tokens", 0)))
    target_high_score_tokens = int(cast("int", job.get("target_high_score_tokens", 0)))
    fineweb_min_int_score = int(cast("int", job.get("fineweb_min_int_score", 0)))
    python_only_short_code = bool(job.get("python_only_short_code"))
    cosmopedia_formats_raw = job.get("cosmopedia_formats")
    cosmopedia_formats = (
        frozenset(cast("list[str]", cosmopedia_formats_raw)) if cosmopedia_formats_raw else None
    )
    frozen_long_prefix_len = int(cast("int", job.get("frozen_long_prefix_len", 0)))

    stage_dir = out_dir / "staging" / "raw" / src_name / f"shard_{shard_idx:03d}"
    done_marker = stage_dir / "done.json"
    job_sha = stable_pack_digest(job)
    upstream_hashes = {
        "job_sha256": job_sha,
        **_upstream_hashes_from(job),
    }
    cached = load_valid_stage_receipt(
        done_marker,
        expected_build_spec_sha256=spec_sha,
        base_dir=stage_dir,
        expected_upstream_hashes=upstream_hashes,
        expected_output_keys=_STAGE3_RAW_EXPECTED_OUTPUTS,
    )
    if cached is not None:
        return cached

    stage_dir.mkdir(parents=True, exist_ok=True)
    tok = load_verified_tokenizer(
        out_dir / "tokenizer.json",
        expected_vocab_size=int(cast("int", job["vocab_size"])),
        expected_eod_id=EOD_ID,
        expected_special_tokens=V5_SPECIAL_TOKENS,
    )
    fw = BenchmarkFirewall.load_binary(out_dir / "firewall_bin", verify_hashes=True)
    fit_content = load_digest_set(out_dir / "fit_content_digests.bin")
    fit_groups = load_digest_set(out_dir / "fit_group_digests.bin")
    frozen_content: set[bytes] = load_digest_set(out_dir / "frozen_eval_content_digests.bin") if cooldown_v2 else set()
    frozen_tokens: set[bytes] = load_digest_set(out_dir / "frozen_eval_token_digests.bin") if cooldown_v2 else set()
    frozen_long_prefixes: set[bytes] = (
        load_digest_set(out_dir / "frozen_eval_long_prefix_digests.bin") if cooldown_v2 else set()
    )
    dedup = ExactDocDeduplicator()
    is_code = src_name == "code"
    max_doc_len = int(cast("int", job.get("max_doc_len", 65_536 if src_name == "pg19" else 32_768)))
    min_doc_len = 4_096 if src_name == "pg19" else 64

    tok_path = stage_dir / "tokens.u16"
    len_path = stage_dir / "lengths.u32"
    hash_path = stage_dir / "digests.bin"
    grp_path = stage_dir / "group_digests.bin"
    rend_path = stage_dir / "rendered_digests.bin"
    split_path = stage_dir / "splits.u8"
    kind_path = stage_dir / "kinds.u8"
    ov_c_path = stage_dir / "overflow_held_content.bin"
    ov_g_path = stage_dir / "overflow_held_groups.bin"
    overflow_held_content: set[bytes] = set()
    overflow_held_groups: set[bytes] = set()

    train_toks = 0
    short_train_toks = 0
    high_score_short_toks = 0
    low_score_short_toks = 0
    filler_train_toks = 0
    long_train_toks = 0
    dev_toks = 0
    final_toks = 0
    long_eval_docs_got = 0
    fim_main_toks = 0
    fim_ext_toks = 0
    fim_long_toks = 0
    kept_docs = 0
    scanned_docs = 0
    eval_dev_fim: list[dict[str, object]] = []
    eval_final_fim: list[dict[str, object]] = []
    fim_main_aliases: list[list[object]] = []
    max_low_score_short_toks = max(0, target_short_train_tokens - target_high_score_tokens)
    filler_target = max(200_000, target_short_train_tokens // 4) if (cooldown_v2 and src_name in {"fineweb", "dclm"}) else 0

    def _all_quotas_met() -> bool:
        if cooldown_v2:
            raw_ok = (
                train_toks >= target_train_tokens
                and short_train_toks >= target_short_train_tokens
                and high_score_short_toks >= target_high_score_tokens
                and long_train_toks >= target_long_train_tokens
            )
            if not raw_ok:
                return False
            if not is_code:
                return True
            return fim_main_toks >= target_fim_main and fim_ext_toks >= target_fim_ext
        raw_ok = (
            train_toks >= target_train_tokens
            and long_train_toks >= target_long_train_tokens
            and dev_toks >= target_dev_tokens
            and final_toks >= target_final_tokens
            and long_eval_docs_got >= target_long_docs
        )
        if not raw_ok:
            return False
        if not is_code:
            return True
        return (
            fim_main_toks >= target_fim_main
            and fim_ext_toks >= target_fim_ext
            and fim_long_toks >= target_fim_long
            and len(eval_dev_fim) >= target_fim_eval
            and len(eval_final_fim) >= target_fim_eval
        )

    try:  # noqa: PLR1702
        with (
            tok_path.open("wb") as f_tok,
            len_path.open("wb") as f_len,
            hash_path.open("wb") as f_hash,
            grp_path.open("wb") as f_grp,
            rend_path.open("wb") as f_rend,
            split_path.open("wb") as f_spl,
            kind_path.open("wb") as f_knd,
        ):
            def _emit(ids: Sequence[int], digest: bytes, g_key: bytes, split: str, kind: str) -> bytes:
                nonlocal train_toks, long_train_toks, dev_toks, final_toks, long_eval_docs_got, kept_docs
                arr = np.asarray(ids, dtype="<u2")
                r_dig = rendered_token_ids_digest(arr)
                lbl_len = len(arr) + 1
                _ = f_tok.write(memoryview(arr).cast("B"))
                _ = f_len.write(np.asarray([len(arr)], dtype="<u4").tobytes())
                _ = f_hash.write(digest)
                _ = f_grp.write(g_key)
                _ = f_rend.write(r_dig)
                _ = f_spl.write(bytes([SPLIT_TO_U8[split]]))
                _ = f_knd.write(bytes([KIND_TO_U8[kind]]))
                kept_docs += 1
                if split == "train" and kind == "raw":
                    train_toks += lbl_len
                    if len(arr) >= 4_096:
                        long_train_toks += lbl_len
                elif split == "dev" and kind == "raw":
                    dev_toks += lbl_len
                elif split == "final" and kind == "raw":
                    final_toks += lbl_len
                elif split == "long" and kind == "raw" and len(arr) >= long_eval_min_tokens:
                    long_eval_docs_got += 1
                return r_dig

            batch_texts: list[str] = []
            batch_digests: list[bytes] = []
            batch_groups: list[bytes] = []
            batch_splits: list[str] = []
            batch_scores: list[int | None] = []
            batch_langs: list[str | None] = []
            batch_chars = 0

            def _flush_raw_batch() -> None:  # noqa: PLR0912, PLR0914, PLR0915
                nonlocal batch_chars, short_train_toks, high_score_short_toks, low_score_short_toks, filler_train_toks
                if not batch_texts:
                    return
                encs = tok.encode_batch(batch_texts, add_special_tokens=False)
                for b_idx, enc in enumerate(encs):
                    digest = batch_digests[b_idx]
                    g_key = batch_groups[b_idx]
                    split = batch_splits[b_idx]
                    doc_score = batch_scores[b_idx]
                    doc_lang = batch_langs[b_idx]
                    ids = enc.ids
                    if len(ids) < min_doc_len:
                        continue
                    if any(tid < len(V5_SPECIAL_TOKENS) for tid in ids):
                        continue
                    if cooldown_v2:
                        ids = _natural_excerpt_ids(ids, max_doc_len, digest)
                        if rendered_token_ids_digest(ids) in frozen_tokens:
                            continue
                        if (
                            frozen_long_prefix_len > 0
                            and len(ids) >= frozen_long_prefix_len
                            and rendered_token_ids_digest(ids[:frozen_long_prefix_len]) in frozen_long_prefixes
                        ):
                            continue
                        lbl_len = len(ids) + 1
                        if src_name == "fineweb":
                            if len(ids) >= 4_096:
                                if long_train_toks >= target_long_train_tokens:
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                            elif len(ids) >= 512:
                                if doc_score is not None and doc_score >= 4:
                                    if (
                                        short_train_toks >= target_short_train_tokens
                                        and high_score_short_toks >= target_high_score_tokens
                                    ):
                                        continue
                                    _ = _emit(ids, digest, g_key, split, "raw")
                                    high_score_short_toks += lbl_len
                                    short_train_toks += lbl_len
                                else:
                                    if low_score_short_toks >= max_low_score_short_toks:
                                        continue
                                    _ = _emit(ids, digest, g_key, split, "raw")
                                    low_score_short_toks += lbl_len
                                    short_train_toks += lbl_len
                            else:
                                if filler_train_toks >= filler_target:
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                                filler_train_toks += lbl_len
                        elif src_name == "dclm":
                            if len(ids) >= 4_096:
                                if long_train_toks >= target_long_train_tokens:
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                            elif len(ids) >= 512:
                                if short_train_toks >= target_short_train_tokens:
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                                short_train_toks += lbl_len
                            else:
                                if filler_train_toks >= filler_target:
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                                filler_train_toks += lbl_len
                        elif is_code:
                            if len(ids) >= 4_096:
                                if long_train_toks >= target_long_train_tokens:
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                            else:
                                if (python_only_short_code and doc_lang != "Python") or (
                                    short_train_toks >= target_short_train_tokens
                                ):
                                    continue
                                _ = _emit(ids, digest, g_key, split, "raw")
                                short_train_toks += lbl_len
                        else:
                            if train_toks >= target_train_tokens:
                                continue
                            _ = _emit(ids, digest, g_key, split, "raw")
                        if _all_quotas_met():
                            break
                        continue
                    # Preserve COMPLETE held-out raw eval docs without training random excerpt clipping (`P1-06`).
                    if split == "train" and src_name == "pg19" and len(ids) > max_doc_len:
                        for chunk_idx, off in enumerate(range(0, len(ids), max_doc_len)):
                            chunk_ids = ids[off : off + max_doc_len]
                            if len(chunk_ids) < min_doc_len:
                                break
                            chunk_digest = (
                                digest
                                if chunk_idx == 0
                                else hashlib.blake2b(digest + f":{chunk_idx}".encode(), digest_size=16).digest()
                            )
                            _ = _emit(chunk_ids, chunk_digest, g_key, split, "raw")
                            if _all_quotas_met():
                                break
                    else:
                        if split == "train":
                            ids = _natural_excerpt_ids(ids, max_doc_len, digest)
                        _ = _emit(ids, digest, g_key, split, "raw")
                    if _all_quotas_met():
                        break
                batch_texts.clear()
                batch_digests.clear()
                batch_groups.clear()
                batch_splits.clear()
                batch_scores.clear()
                batch_langs.clear()
                batch_chars = 0

            for text, url, repo_name, _path_str, lic, lang, int_score in _iter_raw_source_rows(
                src_name,
                seed=seed,
                shard_idx=shard_idx,
                num_shards=num_shards,
                file_order_seed=file_order_seed,
                cosmopedia_formats=cosmopedia_formats,
            ):
                scanned_docs += 1
                if len(text.encode("utf-8")) < min_doc_len:
                    continue
                if cooldown_v2:
                    if src_name == "fineweb" and fineweb_min_int_score > 0:
                        if int_score is None or int_score < fineweb_min_int_score:
                            continue
                        if int_score < 4:
                            need_long = long_train_toks < target_long_train_tokens and len(text) >= 8_000
                            need_low_short = (
                                low_score_short_toks < max_low_score_short_toks
                                or filler_train_toks < filler_target
                            )
                            if not need_long and not need_low_short:
                                continue
                    if is_code and python_only_short_code:
                        if lang != "Python":
                            if long_train_toks >= target_long_train_tokens or len(text) < 8_000:
                                continue
                        elif (
                            fim_main_toks >= target_fim_main
                            and fim_ext_toks >= target_fim_ext
                            and short_train_toks >= target_short_train_tokens
                            and (long_train_toks >= target_long_train_tokens or len(text) < 8_000)
                        ):
                            continue
                if is_code and not accept_code_document(
                    text, lic, language=lang, allowed_languages=V5_CODE_LANGUAGES
                ):
                    continue
                digest, g_key = canonical_raw_cluster_key(
                    text, url=url, repo_name=repo_name, is_code=(src_name == "code")
                )
                split = route_v5_group_split(
                    g_key,
                    is_capability=False,
                    seed=seed,
                    raw_holdout_bucket_size=raw_bucket_sz,
                    cap_holdout_bucket_size=cap_bucket_sz,
                )
                if cooldown_v2:
                    if split != "train":
                        overflow_held_content.add(digest)
                        overflow_held_groups.add(g_key)
                        continue
                    if digest in frozen_content:
                        continue
                    if src_name == "dclm":
                        need_short_d = short_train_toks < target_short_train_tokens or filler_train_toks < filler_target
                        need_long_d = long_train_toks < target_long_train_tokens
                        if not need_short_d and not need_long_d:
                            continue
                        if not need_short_d and need_long_d and len(text) < 8_000:
                            continue
                    elif src_name == "fineweb":
                        need_short_f = (
                            short_train_toks < target_short_train_tokens
                            or high_score_short_toks < target_high_score_tokens
                            or filler_train_toks < filler_target
                        )
                        need_long_f = long_train_toks < target_long_train_tokens
                        if not need_short_f and not need_long_f:
                            continue
                        if not need_short_f and need_long_f and len(text) < 8_000:
                            continue
                elif split == "train":
                    need_fim = is_code and (
                        fim_main_toks < target_fim_main
                        or fim_ext_toks < target_fim_ext
                        or fim_long_toks < target_fim_long
                    )
                    if (
                        not need_fim
                        and train_toks >= target_train_tokens
                        and long_train_toks >= target_long_train_tokens
                    ):
                        continue
                    if (
                        not need_fim
                        and train_toks >= target_train_tokens
                        and long_train_toks < target_long_train_tokens
                        and len(text) < 8_000
                    ):
                        continue
                elif split == "long" and (
                    long_eval_docs_got >= target_long_docs or len(text) < long_eval_min_tokens * 2
                ):
                    overflow_held_content.add(digest)
                    overflow_held_groups.add(g_key)
                    continue
                if fw.match_task(text) is not None:
                    continue
                if not dedup.accept_digest(
                    digest, url_digest=g_key if (not is_code and g_key != digest) else None
                ):
                    continue
                # Quarantine any held-out candidate whose content or group was used in Stage 2 tokenizer fit (`P0-G`)!
                if split != "train" and (digest in fit_content or g_key in fit_groups):
                    overflow_held_content.add(digest)
                    overflow_held_groups.add(g_key)
                    continue

                # Record EVERY overflow held-out identity BEFORE skipping so Stage 4 quarantines it globally (`P0-G`).
                if split == "dev" and dev_toks >= target_dev_tokens and not (is_code and len(eval_dev_fim) < target_fim_eval):
                    overflow_held_content.add(digest)
                    overflow_held_groups.add(g_key)
                    continue
                if split == "final" and final_toks >= target_final_tokens and not (is_code and len(eval_final_fim) < target_fim_eval):
                    overflow_held_content.add(digest)
                    overflow_held_groups.add(g_key)
                    continue

                # Dynamic quota-driven code PSM FIM routing (`P0-03`, `P1-06`) — disjoint per file!
                if is_code and (not python_only_short_code or lang == "Python"):
                    want_fim_eval = (
                        not cooldown_v2
                        and (
                            (split == "dev" and len(eval_dev_fim) < target_fim_eval and dev_toks >= target_dev_tokens // 2)
                            or (split == "final" and len(eval_final_fim) < target_fim_eval and final_toks >= target_final_tokens // 2)
                        )
                    )
                    need_fim_main = split == "train" and fim_main_toks < target_fim_main
                    need_fim_ext = split == "train" and fim_ext_toks < target_fim_ext
                    need_fim_long = split == "train" and fim_long_toks < target_fim_long
                    need_ltr = (
                        split == "train"
                        and (
                            short_train_toks < target_short_train_tokens
                            if cooldown_v2
                            else (train_toks < target_train_tokens or long_train_toks < target_long_train_tokens)
                        )
                    )
                    fim_mod = 4 if cooldown_v2 else 5
                    do_fim = want_fim_eval or (
                        (need_fim_main or need_fim_ext or need_fim_long)
                        and (not need_ltr or (digest[0] % 10) < fim_mod)
                    )
                    if do_fim:
                        if want_fim_eval:
                            min_l, max_l = 128, 512
                        elif cooldown_v2:
                            if need_fim_main and (not need_fim_ext or (digest[1] % 5) == 0):
                                min_l, max_l = 128, 512
                            else:
                                min_l, max_l = 513, 2048
                        elif need_fim_long and (not need_fim_main or (digest[1] % 5) == 0):
                            min_l, max_l = 2049, 8192
                        elif need_fim_ext and (not need_fim_main or (digest[1] % 4) == 0):
                            min_l, max_l = 513, 2048
                        else:
                            min_l, max_l = 128, 512
                        fim = build_psm_fim_example(
                            tok, text, digest.hex(), min_total_labels=min_l, max_total_labels=max_l, seed=file_order_seed
                        )
                        if fim is not None:
                            if cooldown_v2 and rendered_token_ids_digest(fim.body_ids) in frozen_tokens:
                                continue
                            orig_fim_alias = (
                                build_cd2_fim_main_alias(tok, text, digest.hex(), seed=seed)
                                if (cooldown_v2 and not want_fim_eval)
                                else None
                            )
                            if orig_fim_alias is not None and bytes.fromhex(str(orig_fim_alias[1])) in frozen_tokens:
                                continue
                            if want_fim_eval:
                                fim_r_dig = _emit(fim.body_ids, digest, g_key, split, "fim_psm")
                                dest = eval_dev_fim if split == "dev" else eval_final_fim
                                dest.append(
                                    {
                                        "source": "code_psm",
                                        "parent_id": digest.hex(),
                                        "content_digest": digest.hex(),
                                        "group_digest": g_key.hex(),
                                        "rendered_digest": fim_r_dig.hex(),
                                        "kind": "fim_psm",
                                        "body_ids": list(fim.body_ids),
                                        "control_mask": [1 if c else 0 for c in fim.control_mask],
                                        "assistant_payload_mask": [1 if a else 0 for a in fim.assistant_payload_mask],
                                    }
                                )
                            else:
                                _ = _emit(fim.body_ids, digest, g_key, "train", "fim_psm")
                                if orig_fim_alias is not None:
                                    fim_main_aliases.append(orig_fim_alias)
                                tl = fim.total_labels_with_eod
                                if tl <= 512:
                                    fim_main_toks += tl
                                elif tl <= 2048:
                                    fim_ext_toks += tl
                                else:
                                    fim_long_toks += tl
                            if _all_quotas_met():
                                break
                        continue

                # Skip extra train docs if train LTR & long_train quotas are already met.
                if not cooldown_v2 and split == "train" and train_toks >= target_train_tokens and long_train_toks >= target_long_train_tokens:
                    continue

                batch_texts.append(text)
                batch_digests.append(digest)
                batch_groups.append(g_key)
                batch_splits.append(split)
                batch_scores.append(int_score)
                batch_langs.append(lang)
                batch_chars += len(text)
                if len(batch_texts) >= _ENCODE_BATCH_SIZE or batch_chars >= _ENCODE_BATCH_MAX_CHARS:
                    _flush_raw_batch()
                    if _all_quotas_met():
                        break
            if not _all_quotas_met():
                _flush_raw_batch()
    finally:
        fw_rep = asdict(fw.report())
        fw.close()

    _ = write_digest_set(ov_c_path, overflow_held_content)
    _ = write_digest_set(ov_g_path, overflow_held_groups)
    dev_fim_path = stage_dir / "eval_dev_fim.json"
    fin_fim_path = stage_dir / "eval_final_fim.json"
    _ = atomic_write_json(dev_fim_path, eval_dev_fim, indent=0)
    _ = atomic_write_json(fin_fim_path, eval_final_fim, indent=0)
    fim_aliases_path = stage_dir / "cd2_fim_main_aliases.json"
    if cooldown_v2 and src_name == "code":
        _ = atomic_write_json(fim_aliases_path, fim_main_aliases, indent=0)
    deficits: dict[str, list[int]] = {}
    for q_name, got_v, req_v in (
        ("train_tokens", train_toks, target_train_tokens),
        ("short_train_tokens", short_train_toks, target_short_train_tokens),
        ("high_score_short_tokens", high_score_short_toks, target_high_score_tokens),
        ("long_train_tokens", long_train_toks, target_long_train_tokens),
        ("dev_tokens", dev_toks, target_dev_tokens),
        ("final_tokens", final_toks, target_final_tokens),
        ("long_eval_docs", long_eval_docs_got, target_long_docs),
        ("fim_main_tokens", fim_main_toks, target_fim_main),
        ("fim_ext_tokens", fim_ext_toks, target_fim_ext),
        ("fim_long_tokens", fim_long_toks, target_fim_long),
        ("eval_dev_fim", len(eval_dev_fim), target_fim_eval),
        ("eval_final_fim", len(eval_final_fim), target_fim_eval),
    ):
        if req_v > 0 and got_v < req_v:
            deficits[q_name] = [got_v, req_v]
    # Fail loudly on ANY required supply deficit (train, long, FIM, or held-out) (`P1-C`).
    hard_fail_reasons: list[str] = []
    for req_name, got_v, req_v, min_frac in (
        ("train_tokens", train_toks, target_train_tokens, 0.90),
        ("short_train_tokens", short_train_toks, target_short_train_tokens, 0.90),
        ("high_score_short_tokens", high_score_short_toks, target_high_score_tokens, 0.90),
        ("long_train_tokens", long_train_toks, target_long_train_tokens, 0.90),
        ("fim_main_tokens", fim_main_toks, target_fim_main, 0.90),
        ("fim_ext_tokens", fim_ext_toks, target_fim_ext, 0.90),
        ("fim_long_tokens", fim_long_toks, target_fim_long, 0.90),
        ("dev_tokens", dev_toks, target_dev_tokens, 0.95),
        ("final_tokens", final_toks, target_final_tokens, 0.95),
    ):
        if req_v > 0 and got_v < int(req_v * min_frac):
            hard_fail_reasons.append(f"{req_name} {got_v:,} < {min_frac:.0%} of {req_v:,}")
    if target_long_docs > 0 and long_eval_docs_got < target_long_docs:
        hard_fail_reasons.append(f"long_eval_docs {long_eval_docs_got} < {target_long_docs}")
    if target_fim_eval > 0 and (
        len(eval_dev_fim) < target_fim_eval or len(eval_final_fim) < target_fim_eval
    ):
        hard_fail_reasons.append(
            f"fim_eval dev={len(eval_dev_fim)}/{target_fim_eval}, final={len(eval_final_fim)}/{target_fim_eval}"
        )
    if hard_fail_reasons:
        raise RuntimeError(
            f"Raw shard {src_name}[{shard_idx}/{num_shards}] hit EOF with required deficits: "
            + "; ".join(hard_fail_reasons)
        )
    elapsed = max(1e-6, time.perf_counter() - t0)
    raw_out_files: dict[str, Path] = {
        "tokens.u16": tok_path,
        "lengths.u32": len_path,
        "digests.bin": hash_path,
        "group_digests.bin": grp_path,
        "rendered_digests.bin": rend_path,
        "splits.u8": split_path,
        "kinds.u8": kind_path,
        "overflow_held_content.bin": ov_c_path,
        "overflow_held_groups.bin": ov_g_path,
        "eval_dev_fim.json": dev_fim_path,
        "eval_final_fim.json": fin_fim_path,
    }
    if cooldown_v2 and src_name == "code":
        raw_out_files["cd2_fim_main_aliases.json"] = fim_aliases_path
    receipt = write_stage_receipt(
        done_marker,
        build_spec_sha256=spec_sha,
        upstream_hashes=upstream_hashes,
        output_files=raw_out_files,
        payload={
            "source": src_name,
            "shard_idx": shard_idx,
            "quotas_met": not deficits,
            "required_quotas_met": True,
            "deficits": deficits,
            "train_tokens": train_toks,
            "short_train_tokens": short_train_toks,
            "high_score_short_tokens": high_score_short_toks,
            "low_score_short_tokens": low_score_short_toks,
            "long_train_tokens": long_train_toks,
            "dev_tokens": dev_toks,
            "final_tokens": final_toks,
            "long_eval_docs": long_eval_docs_got,
            "fim_main_tokens": fim_main_toks,
            "fim_ext_tokens": fim_ext_toks,
            "fim_long_tokens": fim_long_toks,
            "eval_dev_fim_count": len(eval_dev_fim),
            "eval_final_fim_count": len(eval_final_fim),
            "overflow_held_count": len(overflow_held_content),
            "kept_docs": kept_docs,
            "scanned_docs": scanned_docs,
            "docs_per_sec": round(scanned_docs / elapsed, 1),
            "peak_rss_mib": _peak_rss_mib(),
            "firewall": fw_rep,
            "elapsed_s": round(elapsed, 2),
        },
    )
    _data_vol.commit()
    return receipt


@app.function(
    image=_cpu_image,
    cpu=8.0,
    memory=16384,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    max_containers=32,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage3_ingest_capability_source(job: dict[str, object]) -> dict[str, object]:  # noqa: PLR0914, PLR0915
    """Ingest, adapt, firewall, and tokenize one (optionally sharded) capability source."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(_REMOTE_DATA_MOUNT) / str(job["run_dir_rel"])
    spec_sha = str(job["build_spec_sha256"])
    src_name = str(job["source"])
    shard_idx = int(cast("int", job.get("shard_idx", 0)))
    num_shards = int(cast("int", job.get("num_shards", 1)))
    seed = int(cast("int", job["seed"]))
    file_order_seed = int(cast("int", job.get("file_order_seed", seed)))
    cooldown_v2 = bool(job.get("cooldown_v2"))
    max_cap_label_len = int(cast("int", job.get("max_cap_label_len", 2048 if cooldown_v2 else 8192)))
    target_accepted_train = int(cast("int", job.get("target_accepted_train", 0)))
    target_accepted_eval = int(cast("int", job.get("target_accepted_eval", 0)))
    target_main_tokens = int(cast("int", job.get("target_main_tokens", 0)))
    target_ext_tokens = int(cast("int", job.get("target_ext_tokens", 0)))
    target_long_ext_tokens = int(cast("int", job.get("target_long_ext_tokens", 0)))
    raw_bucket_sz = int(cast("int", job["raw_holdout_bucket_size"]))
    cap_bucket_sz = int(cast("int", job["cap_holdout_bucket_size"]))
    local_count = int(cast("int", job.get("local_tool_loop_count", 2000)))

    stage_dir = out_dir / "staging" / "capability" / src_name / f"shard_{shard_idx:03d}"
    done_marker = stage_dir / "done.json"
    job_sha = stable_pack_digest(job)
    upstream_hashes = {
        "job_sha256": job_sha,
        **_upstream_hashes_from(job),
    }
    cached = load_valid_stage_receipt(
        done_marker,
        expected_build_spec_sha256=spec_sha,
        base_dir=stage_dir,
        expected_upstream_hashes=upstream_hashes,
        expected_output_keys=_STAGE3_CAP_EXPECTED_OUTPUTS,
    )
    if cached is not None:
        return cached

    stage_dir.mkdir(parents=True, exist_ok=True)
    tok = load_verified_tokenizer(
        out_dir / "tokenizer.json",
        expected_vocab_size=int(cast("int", job["vocab_size"])),
        expected_eod_id=EOD_ID,
        expected_special_tokens=V5_SPECIAL_TOKENS,
    )
    fw = BenchmarkFirewall.load_binary(out_dir / "firewall_bin", verify_hashes=True)
    fit_content = load_digest_set(out_dir / "fit_content_digests.bin")
    fit_groups = load_digest_set(out_dir / "fit_group_digests.bin")
    fit_rendered = load_digest_set(out_dir / "fit_rendered_digests.bin")
    frozen_content: set[bytes] = load_digest_set(out_dir / "frozen_eval_content_digests.bin") if cooldown_v2 else set()
    frozen_tokens: set[bytes] = load_digest_set(out_dir / "frozen_eval_token_digests.bin") if cooldown_v2 else set()
    sys_turn_prefix: tuple[int, ...] = _system_turn_prefix(tok) if cooldown_v2 else ()
    dedup = ExactDocDeduplicator()
    ov_c_path = stage_dir / "overflow_held_content.bin"
    ov_g_path = stage_dir / "overflow_held_groups.bin"
    ov_r_path = stage_dir / "overflow_held_rendered.bin"
    overflow_held_content: set[bytes] = set()
    overflow_held_groups: set[bytes] = set()
    overflow_held_rendered: set[bytes] = set()

    main_train_tokens = 0
    ext_train_tokens = 0
    long_ext_train_tokens = 0
    kept_main = 0
    kept_ext = 0
    kept_long_ext = 0
    quarantined_overlength = 0
    scanned_rows = 0
    eval_dev_records: list[dict[str, object]] = []
    eval_final_records: list[dict[str, object]] = []

    def _cap_done() -> bool:
        # Require BOTH phase-specific token targets AND held-out eval targets (`P1-C`).
        phase_ok = (
            main_train_tokens >= target_main_tokens
            and ext_train_tokens >= target_ext_tokens
            and long_ext_train_tokens >= target_long_ext_tokens
        )
        eval_ok = (
            len(eval_dev_records) >= target_accepted_eval
            and len(eval_final_records) >= target_accepted_eval
        )
        if target_accepted_train > 0:
            return phase_ok and eval_ok and (kept_main + kept_ext + kept_long_ext) >= target_accepted_train
        if target_main_tokens > 0 or target_ext_tokens > 0 or target_long_ext_tokens > 0:
            return phase_ok and eval_ok
        return False

    def _iter_candidates() -> Iterator[  # noqa: PLR0912, PLR0914, PLR0915
        tuple[str, ChatConversation, str, str | None, EncodedStructuredRecord | None, bool]
    ]:
        """Yield `(parent_id, conv_to_render, raw_identity_text, template_family, pre_rendered, is_modified)`."""
        nonlocal scanned_rows
        if src_name == "local_loops":
            for ex in generate_local_tool_loops(seed=seed, count=local_count):
                scanned_rows += 1
                yield ex.parent_id, ex.conversation, conv_firewall_text(ex.conversation), ex.template_family, None, False
            return
        if src_name == "synth_apigen":
            ds = _load_hf_dataset(
                "argilla/Synth-APIGen-v0.1",
                split="train",
                streaming=True,
                revision=V5_SOURCE_REVISIONS["argilla/Synth-APIGen-v0.1"],
            )
            for idx, r in enumerate(ds):
                if (idx % num_shards) != shard_idx:
                    continue
                scanned_rows += 1
                conv = adapt_synth_apigen_row(r)
                if conv is not None:
                    yield f"apigen_{idx}", conv, conv_firewall_text(conv), None, None, False
            return
        cfg_name, split_name = V5_SMOLTALK2_SPLITS[src_name]
        # Shard OpenThoughts3 by native Parquet files under `Mid/` (`P0-B`, `P1-02`).
        if src_name == "openthoughts" and num_shards > 1:
            repo = "HuggingFaceTB/smoltalk2"
            rev = V5_SOURCE_REVISIONS[repo]
            files = _discover_strict_files(
                repo,
                revision=rev,
                suffix=".parquet",
                config_prefix=cfg_name,
                split_substr=split_name,
                seed=file_order_seed,
            )
            row_iter: Iterable[Mapping[str, object]] = _iter_parquet_rows(
                repo, rev, files, ("messages",), shard_idx=shard_idx, num_shards=num_shards
            )
        else:
            row_iter = _load_hf_dataset(
                "HuggingFaceTB/smoltalk2",
                cfg_name,
                split=split_name,
                streaming=True,
                revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
            )
        for idx, r in enumerate(row_iter):
            if src_name != "openthoughts" and num_shards > 1 and (idx % num_shards) != shard_idx:
                continue
            scanned_rows += 1
            if src_name == "openthoughts":
                conv = adapt_openthoughts_row(r)
                if conv is not None:
                    yield f"ot_{shard_idx}_{idx}", conv, conv_firewall_text(conv), None, None, False
            elif src_name == "magpie":
                # Derive identity from FULL raw conversation FIRST (`P0-04`), then pick
                # first-exchange vs full according to main vs extension deficit (`P1-03`).
                conv_full = adapt_smoltalk2_row(r, first_exchange_only=False, forbid_think=True)
                if conv_full is None:
                    continue
                id_txt = conv_firewall_text(conv_full)
                prefer_main = (
                    (target_main_tokens > 0 and main_train_tokens < target_main_tokens)
                    or (target_accepted_train > 0 and kept_main < max(1, target_accepted_train // 2))
                )
                chosen = conv_full
                pre_rendered: EncodedStructuredRecord | None = None
                is_modified = False
                if prefer_main:
                    conv_first = adapt_smoltalk2_row(r, first_exchange_only=True, forbid_think=True)
                    if conv_first is not None:
                        chosen = conv_first
                        is_modified = True
                else:
                    rec_full = render_conversation(tok, conv_full)
                    if rec_full.total_labels_with_eod > max_cap_label_len:
                        conv_first = adapt_smoltalk2_row(r, first_exchange_only=True, forbid_think=True)
                        if conv_first is None:
                            continue
                        chosen = conv_first
                        is_modified = True
                    else:
                        pre_rendered = rec_full
                yield f"magpie_{idx}", chosen, id_txt, None, pre_rendered, is_modified
            elif src_name in {"persona_if", "everyday"}:
                conv = adapt_smoltalk2_row(r, forbid_think=True)
                if conv is not None:
                    yield f"{src_name}_{idx}", conv, conv_firewall_text(conv), None, None, False
            elif src_name in {"system_think", "multiturn_think"}:
                conv = adapt_smoltalk2_row(r, require_think=True)
                if conv is not None:
                    yield f"{src_name}_{idx}", conv, conv_firewall_text(conv), None, None, False
            elif src_name == "hermes":
                conv = adapt_smoltalk2_row(r, require_closed_tool_loop=True, allow_call_only=True)
                if conv is not None:
                    yield f"hermes_{idx}", conv, conv_firewall_text(conv), None, None, False
            elif src_name == "smolagents":
                conv = adapt_smoltalk2_row(
                    r, require_closed_tool_loop=True, translate_smolagents_final_answer=True
                )
                if conv is not None:
                    yield f"smolagents_{idx}", conv, conv_firewall_text(conv), None, None, False
            else:
                raise ValueError(f"Unknown capability source {src_name!r}")

    tok_path = stage_dir / "tokens.u16"
    len_path = stage_dir / "lengths.u32"
    hash_path = stage_dir / "digests.bin"
    grp_path = stage_dir / "group_digests.bin"
    rend_path = stage_dir / "rendered_digests.bin"
    split_path = stage_dir / "splits.u8"
    kind_path = stage_dir / "kinds.u8"

    def _ingest_magpie_cd2(write_staged: Callable[[EncodedStructuredRecord, bytes, bytes, bytes, str], None]) -> None:
        nonlocal scanned_rows, quarantined_overlength, ext_train_tokens, kept_ext
        cfg_m, split_m = V5_SMOLTALK2_SPLITS["magpie"]
        magpie_rows = _load_hf_dataset(
            "HuggingFaceTB/smoltalk2",
            cfg_m,
            split=split_m,
            streaming=True,
            revision=V5_SOURCE_REVISIONS["HuggingFaceTB/smoltalk2"],
        )
        for idx, row_m in enumerate(magpie_rows):
            if num_shards > 1 and (idx % num_shards) != shard_idx:
                continue
            scanned_rows += 1
            decision = evaluate_magpie_cd2_row(
                row_m,
                tok=tok,
                fw=fw,
                max_cap_label_len=max_cap_label_len,
                seed=seed,
                raw_bucket_sz=raw_bucket_sz,
                cap_bucket_sz=cap_bucket_sz,
                frozen_content=frozen_content,
                frozen_tokens=frozen_tokens,
                system_turn_prefix=sys_turn_prefix,
            )
            if decision is None:
                continue
            if decision.overlength:
                quarantined_overlength += 1
                continue
            if not dedup.accept_digest(decision.content_digest):
                continue
            if not decision.accepted:
                if decision.routed_holdout:
                    overflow_held_content.add(decision.content_digest)
                    overflow_held_groups.add(decision.group_digest)
                    overflow_held_rendered.add(decision.rendered_digest)
                    if decision.first_exchange_rendered_digest is not None:
                        overflow_held_rendered.add(decision.first_exchange_rendered_digest)
                continue
            rec_m = decision.record
            if rec_m is None:
                continue
            write_staged(
                rec_m, decision.content_digest, decision.group_digest, decision.rendered_digest, "train"
            )
            ext_train_tokens += rec_m.total_labels_with_eod
            kept_ext += 1
            if _cap_done():
                break

    def _ingest_standard_cap(write_staged: Callable[[EncodedStructuredRecord, bytes, bytes, bytes, str], None]) -> None:  # noqa: PLR0912, PLR0914
        nonlocal quarantined_overlength, main_train_tokens, ext_train_tokens, long_ext_train_tokens, kept_main, kept_ext, kept_long_ext
        for parent_id, conv, id_txt, tmpl_fam, pre_rendered, is_modified in _iter_candidates():
            if cooldown_v2 and pre_rendered is None and len(id_txt) > max_cap_label_len * 16:
                quarantined_overlength += 1
                continue
            if fw.match_task(id_txt) is not None:
                continue
            digest, g_key = canonical_cap_cluster_key(
                source=src_name, raw_identity_text=id_txt, template_family=tmpl_fam
            )
            if not dedup.accept_digest(digest):
                continue
            r_dig = rendered_conv_digest(conv) if is_modified else digest
            rec = pre_rendered if pre_rendered is not None else render_conversation(tok, conv)
            total_l = rec.total_labels_with_eod
            if total_l > max_cap_label_len:
                quarantined_overlength += 1
                continue
            # Route truncated/first-exchange renderings (where rendered != full parent) by `r_dig`
            # so identical rendered exchanges ALWAYS land in ONE split (`P0-4`)!
            route_key = r_dig if (tmpl_fam is None and r_dig != digest) else g_key
            split = route_v5_group_split(
                route_key,
                is_capability=True,
                seed=seed,
                raw_holdout_bucket_size=raw_bucket_sz,
                cap_holdout_bucket_size=cap_bucket_sz,
            )
            if cooldown_v2:
                if split != "train":
                    overflow_held_content.add(digest)
                    overflow_held_groups.add(g_key)
                    overflow_held_rendered.add(r_dig)
                    continue
                if digest in frozen_content or rendered_token_ids_digest(rec.body_ids) in frozen_tokens:
                    continue
            # Quarantine any held-out capability record whose parent, group, OR rendered payload
            # appeared in Stage 2 tokenizer fit (`P0-4`, `P0-G`)!
            if split != "train" and (
                digest in fit_content or g_key in fit_groups or r_dig in fit_rendered
            ):
                overflow_held_content.add(digest)
                overflow_held_groups.add(g_key)
                overflow_held_rendered.add(r_dig)
                continue
            # Always stage ALL records (including held-out overflow) so Stage 4 records full quarantine.
            write_staged(rec, digest, g_key, r_dig, split)

            if split in {"dev", "final"}:
                bucket = eval_dev_records if split == "dev" else eval_final_records
                if len(bucket) < 512:
                    len_bucket = "short" if total_l <= 512 else ("ext" if total_l <= 2048 else "long")
                    bucket.append(
                        {
                            "source": src_name,
                            "parent_id": parent_id,
                            "content_digest": digest.hex(),
                            "group_digest": g_key.hex(),
                            "rendered_digest": r_dig.hex(),
                            "kind": rec.kind,
                            "length_bucket": len_bucket,
                            "body_ids": list(rec.body_ids),
                            "control_mask": [1 if c else 0 for c in rec.control_mask],
                            "assistant_payload_mask": [1 if a else 0 for a in rec.assistant_payload_mask],
                        }
                    )
            elif cooldown_v2:
                ext_train_tokens += total_l
                kept_ext += 1
            elif total_l <= 512:
                main_train_tokens += total_l
                kept_main += 1
            elif total_l <= 2048:
                ext_train_tokens += total_l
                kept_ext += 1
            else:
                long_ext_train_tokens += total_l
                kept_long_ext += 1

            if _cap_done():
                break

    try:
        with (
            tok_path.open("wb") as f_tok,
            len_path.open("wb") as f_len,
            hash_path.open("wb") as f_hash,
            grp_path.open("wb") as f_grp,
            rend_path.open("wb") as f_rend,
            split_path.open("wb") as f_spl,
            kind_path.open("wb") as f_knd,
        ):
            def _write_staged(
                rec_w: EncodedStructuredRecord,
                d_w: bytes,
                g_w: bytes,
                r_w: bytes,
                sp_w: str,
            ) -> None:
                arr_w = np.asarray(rec_w.body_ids, dtype="<u2")
                _ = f_tok.write(memoryview(arr_w).cast("B"))
                _ = f_len.write(np.asarray([len(arr_w)], dtype="<u4").tobytes())
                _ = f_hash.write(d_w)
                _ = f_grp.write(g_w)
                _ = f_rend.write(r_w)
                _ = f_spl.write(bytes([SPLIT_TO_U8[sp_w]]))
                _ = f_knd.write(bytes([KIND_TO_U8[rec_w.kind]]))

            if cooldown_v2 and src_name == "magpie":
                _ingest_magpie_cd2(_write_staged)
            else:
                _ingest_standard_cap(_write_staged)
    finally:
        fw_rep = asdict(fw.report())
        fw.close()

    _ = write_digest_set(ov_c_path, overflow_held_content)
    _ = write_digest_set(ov_g_path, overflow_held_groups)
    _ = write_digest_set(ov_r_path, overflow_held_rendered)
    dev_path = stage_dir / "eval_dev.json"
    fin_path = stage_dir / "eval_final.json"
    _ = atomic_write_json(dev_path, eval_dev_records, indent=0)
    _ = atomic_write_json(fin_path, eval_final_records, indent=0)
    total_kept_train = kept_main + kept_ext + kept_long_ext
    if total_kept_train == 0:
        raise RuntimeError(
            f"Capability shard {src_name}[{shard_idx}/{num_shards}] accepted ZERO train rows "
            + f"after scanning {scanned_rows:,} rows"
        )
    if target_accepted_eval > 0 and (len(eval_dev_records) < 1 or len(eval_final_records) < 1):
        raise RuntimeError(
            f"Capability shard {src_name}[{shard_idx}/{num_shards}] underfilled held-out eval: "
            + f"dev={len(eval_dev_records)}, final={len(eval_final_records)}, target={target_accepted_eval}"
        )
    cap_deficits: dict[str, list[int]] = {}
    required_deficits: dict[str, list[int]] = {}
    for q_name, got_v, req_v in (
        ("accepted_train", total_kept_train, target_accepted_train),
        ("eval_dev", len(eval_dev_records), target_accepted_eval),
        ("eval_final", len(eval_final_records), target_accepted_eval),
        ("main_tokens", main_train_tokens, target_main_tokens),
        ("ext_tokens", ext_train_tokens, target_ext_tokens),
        ("long_ext_tokens", long_ext_train_tokens, target_long_ext_tokens),
    ):
        if req_v > 0 and got_v < req_v:
            cap_deficits[q_name] = [got_v, req_v]
            # Eval counts are ALWAYS strictly required; token/train targets require >=90% when require_all_quotas.
            if q_name in {"eval_dev", "eval_final"} or (
                bool(job.get("require_all_quotas", True)) and got_v < int(req_v * 0.90)
            ):
                required_deficits[q_name] = [got_v, req_v]
    if required_deficits:
        raise RuntimeError(
            f"Capability shard {src_name}[{shard_idx}/{num_shards}] missed required quotas: {required_deficits}"
        )
    elapsed = max(1e-6, time.perf_counter() - t0)
    receipt = write_stage_receipt(
        done_marker,
        build_spec_sha256=spec_sha,
        upstream_hashes=upstream_hashes,
        output_files={
            "tokens.u16": tok_path,
            "lengths.u32": len_path,
            "digests.bin": hash_path,
            "group_digests.bin": grp_path,
            "rendered_digests.bin": rend_path,
            "splits.u8": split_path,
            "kinds.u8": kind_path,
            "overflow_held_content.bin": ov_c_path,
            "overflow_held_groups.bin": ov_g_path,
            "overflow_held_rendered.bin": ov_r_path,
            "eval_dev.json": dev_path,
            "eval_final.json": fin_path,
        },
        payload={
            "source": src_name,
            "shard_idx": shard_idx,
            "quotas_met": not cap_deficits,
            "required_quotas_met": not required_deficits,
            "deficits": cap_deficits,
            "main_train_tokens": main_train_tokens,
            "ext_train_tokens": ext_train_tokens,
            "long_ext_train_tokens": long_ext_train_tokens,
            "kept_main": kept_main,
            "kept_ext": kept_ext,
            "kept_long_ext": kept_long_ext,
            "quarantined_overlength": quarantined_overlength,
            "eval_dev_count": len(eval_dev_records),
            "eval_final_count": len(eval_final_records),
            "scanned_rows": scanned_rows,
            "docs_per_sec": round(scanned_rows / elapsed, 1),
            "peak_rss_mib": _peak_rss_mib(),
            "firewall": fw_rep,
            "elapsed_s": round(elapsed, 2),
        },
    )
    _data_vol.commit()
    return receipt


# ---------------------------------------------------------------------------
# Stage 4: Global Dedup + Exact Census + Proportional Packing + Certified Root
# ---------------------------------------------------------------------------


@app.function(
    image=_cpu_image,
    cpu=16.0,
    memory=65536,
    timeout=10800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage4_plan_and_pack(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
    run_dir_rel: str,
    preset_name: str,
    tok_payload: dict[str, object],
    fw_payload: dict[str, object],
    build_spec: dict[str, object],
    expected_raw_jobs: list[dict[str, object]] | None = None,
    expected_cap_jobs: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Run global cluster dedup, exact census, dry-run simulation, proportional packing, and certified publish."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(_REMOTE_DATA_MOUNT) / run_dir_rel
    spec_sha = _verify_or_init_build_spec(out_dir, build_spec)
    preset = build_v5_preset("smoke_v5" if preset_name == "smoke_v5" else "sota_v5_21b")
    tok_rep = SotaTokenizerReport.from_dict(tok_payload)

    # 0. Treat completed releases as strictly immutable: verify and return without touching a byte (`P1-A`).
    if (out_dir / "COMPLETE.json").is_file():
        m_exist = verify_corpus_manifest(
            out_dir,
            phase="main",
            expected_tokenizer_sha256=tok_rep.tokenizer_sha256,
            verify_train=False,
            require_complete=True,
        )
        raw_m = cast("dict[str, object]", json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")))
        return {
            "manifest_root_sha256": m_exist.train.sha256,
            "recipe_sha256": str(raw_m["recipe_sha256"]),
            "tokenizer_sha256": tok_rep.tokenizer_sha256,
            "main_tokens": raw_m["main_tokens"],
            "extension_tokens": raw_m["extension_tokens"],
            "long_extension_tokens": raw_m.get("long_extension_tokens", 0),
            "already_complete": True,
            "stage4_elapsed_s": round(time.perf_counter() - t0, 2),
        }

    byte_lengths = np.frombuffer(Path(tok_rep.byte_table_path).read_bytes(), dtype="<u2")
    recipe_sha = preset.recipe_sha256()
    raw_root = out_dir / "staging" / "raw"
    cap_root = out_dir / "staging" / "capability"

    # 0b. Re-validate EVERY expected Stage 3 shard receipt against build_spec, upstream hashes,
    #     complete output inventories, and required_quotas_met (`P1-A`, `P1-C`).
    if expected_raw_jobs is None or expected_cap_jobs is None:
        raise RuntimeError(
            "Certified Stage 4 build requires explicit expected_raw_jobs and expected_cap_jobs "
            + "(silent staging directory discovery is forbidden)"
        )
    expected_raw_by_src: dict[str, list[Path]] = {}
    expected_cap_by_src: dict[str, list[Path]] = {}
    base_upstream = _upstream_hashes_from(
        {
            "tokenizer_sha256": tok_rep.tokenizer_sha256,
            "byte_table_sha256": tok_rep.byte_table_sha256,
            "firewall_index_sha256": fw_payload["firewall_index_sha256"],
            "fit_content_digests_sha256": tok_payload.get("fit_content_digests_sha256", ""),
            "fit_group_digests_sha256": tok_payload.get("fit_group_digests_sha256", ""),
            "fit_rendered_digests_sha256": tok_payload.get("fit_rendered_digests_sha256", ""),
        }
    )
    for j in expected_raw_jobs:
        s_name = str(j["source"])
        s_idx = int(cast("int", j["shard_idx"]))
        sdir = raw_root / s_name / f"shard_{s_idx:03d}"
        valid_rec = load_valid_stage_receipt(
            sdir / "done.json",
            expected_build_spec_sha256=spec_sha,
            base_dir=sdir,
            expected_upstream_hashes={**base_upstream, "job_sha256": stable_pack_digest(j)},
            expected_output_keys=_STAGE3_RAW_EXPECTED_OUTPUTS,
        )
        if valid_rec is None or valid_rec.get("required_quotas_met") is not True:
            raise RuntimeError(f"Missing, stale, or underfilled Stage 3 raw shard receipt: {sdir}")
        expected_raw_by_src.setdefault(s_name, []).append(sdir)
    for j in expected_cap_jobs:
        s_name = str(j["source"])
        s_idx = int(cast("int", j.get("shard_idx", 0)))
        sdir = cap_root / s_name / f"shard_{s_idx:03d}"
        valid_rec = load_valid_stage_receipt(
            sdir / "done.json",
            expected_build_spec_sha256=spec_sha,
            base_dir=sdir,
            expected_upstream_hashes={**base_upstream, "job_sha256": stable_pack_digest(j)},
            expected_output_keys=_STAGE3_CAP_EXPECTED_OUTPUTS,
        )
        if valid_rec is None or valid_rec.get("required_quotas_met") is not True:
            raise RuntimeError(f"Missing, stale, or underfilled Stage 3 capability shard receipt: {sdir}")
        expected_cap_by_src.setdefault(s_name, []).append(sdir)

    def _raw_dirs(src: str) -> list[Path]:
        return sorted(expected_raw_by_src.get(src, []))

    def _cap_dirs(src: str) -> list[Path]:
        return sorted(expected_cap_by_src.get(src, []))

    all_staged_dirs: list[Path] = []
    for src in ("fineweb", "dclm", "cosmopedia", "finemath", "code", "pg19"):
        all_staged_dirs.extend(_raw_dirs(src))
    for src in sorted(k for k in V5_SOURCE_CAPABILITY_CLASS if k != "code_psm"):
        all_staged_dirs.extend(_cap_dirs(src))

    # 1. Quarantine ALL held-out clusters & rendered payloads globally BEFORE touching train (`P0-4`, `P0-G`),
    #    and certify ZERO intersection between Stage 2 tokenizer fit and held-out splits!
    fit_content = load_digest_set(out_dir / "fit_content_digests.bin")
    fit_groups = load_digest_set(out_dir / "fit_group_digests.bin")
    fit_rendered = load_digest_set(out_dir / "fit_rendered_digests.bin")
    held = collect_held_out_summary(all_staged_dirs)
    tok_eval_overlap = fit_content & held.staged_eval_content
    if tok_eval_overlap:
        raise RuntimeError(
            f"Tokenizer-to-eval leakage detected: {len(tok_eval_overlap)} content digests in BOTH fit and held-out eval!"
        )
    tok_rend_overlap = fit_rendered & held.staged_eval_rendered
    if tok_rend_overlap:
        raise RuntimeError(
            f"Tokenizer-to-eval rendered payload leakage detected: {len(tok_rend_overlap)} rendered digests!"
        )
    dev_final_grp_overlap = held.dev_eval_groups & held.final_eval_groups
    if dev_final_grp_overlap:
        raise RuntimeError(
            f"Held-out dev/final group collision detected: {len(dev_final_grp_overlap)} shared cluster groups!"
        )

    # 2. Collect raw eval splits (complete docs, proportional mix + realized share accounting).
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_used_content: set[bytes] = set()
    dev_by_src: dict[str, list[NDArray[np.uint16]]] = {}
    final_by_src: dict[str, list[NDArray[np.uint16]]] = {}
    long_records: list[LongDocumentRecord] = []

    for raw_src, eval_key in (
        ("fineweb", "fineweb"),
        ("dclm", "dclm"),
        ("cosmopedia", "cosmopedia"),
        ("finemath", "finemath"),
        ("code", "code_ltr"),
    ):
        sdirs = _raw_dirs(raw_src)
        dev_cap_toks = int(preset.dev_raw_targets * V5_RAW_EVAL_PPM[eval_key] / 1_000_000 * 1.30) + 4096
        fin_cap_toks = int(preset.final_raw_targets * V5_RAW_EVAL_PPM[eval_key] / 1_000_000 * 1.30) + 4096
        d_list: list[NDArray[np.uint16]] = []
        d_toks = 0
        for cand in iter_staged_candidates(
            sdirs, eval_key, blocked_content=eval_used_content, want_split="dev", want_kind="raw"
        ):
            eval_used_content.add(cand.content_digest)
            assert isinstance(cand.record.body_ids, np.ndarray)  # noqa: S101
            d_list.append(cand.record.body_ids)
            d_toks += cand.record.label_len
            if d_toks >= dev_cap_toks:
                break
        dev_by_src[eval_key] = d_list

        f_list: list[NDArray[np.uint16]] = []
        f_toks = 0
        for cand in iter_staged_candidates(
            sdirs, eval_key, blocked_content=eval_used_content, want_split="final", want_kind="raw"
        ):
            eval_used_content.add(cand.content_digest)
            assert isinstance(cand.record.body_ids, np.ndarray)  # noqa: S101
            f_list.append(cand.record.body_ids)
            f_toks += cand.record.label_len
            if f_toks >= fin_cap_toks:
                break
        final_by_src[eval_key] = f_list

        for cand in iter_staged_candidates(
            sdirs,
            eval_key,
            blocked_content=eval_used_content,
            want_split="long",
            want_kind="raw",
            min_label_len=preset.long_eval_tokens + 1,
        ):
            if len(long_records) >= preset.long_eval_docs:
                break
            eval_used_content.add(cand.content_digest)
            assert isinstance(cand.record.body_ids, np.ndarray)  # noqa: S101
            trimmed = cand.record.body_ids[: preset.long_eval_tokens]
            tup = tuple(cast("list[int]", trimmed.tolist()))
            long_records.append(
                LongDocumentRecord(
                    doc_id=len(long_records),
                    num_tokens=len(tup),
                    num_utf8_bytes=exact_token_bytes(trimmed, byte_lengths),
                    token_ids=tup,
                )
            )
    if len(long_records) < preset.long_eval_docs:
        raise RuntimeError(
            f"Long eval docs underfilled: {len(long_records)} < {preset.long_eval_docs}"
        )

    dev_iter, dev_realized = mix_raw_eval_docs_with_accounting(dev_by_src, V5_RAW_EVAL_PPM)
    dev_stats = write_v5_raw_eval_split(
        eval_dir / "dev.bin", dev_iter, min_labels=preset.dev_raw_targets, byte_lengths=byte_lengths
    )
    final_iter, final_realized = mix_raw_eval_docs_with_accounting(final_by_src, V5_RAW_EVAL_PPM)
    final_stats = write_v5_raw_eval_split(
        eval_dir / "final.bin", final_iter, min_labels=preset.final_raw_targets, byte_lengths=byte_lengths
    )
    del dev_by_src, final_by_src
    long_docs_sha = atomic_write_json(
        eval_dir / "long_docs.json", [asdict(r) for r in long_records], indent=0
    )

    # 2b. Build dedicated pinned PG-19 evaluation artifact (`eval/pg19_eval.json`) (`P1-I`).
    pg19_rev = V5_SOURCE_REVISIONS["emozilla/pg19"]
    tok_for_pg19 = load_verified_tokenizer(
        out_dir / "tokenizer.json",
        expected_vocab_size=preset.vocab_size,
        expected_eod_id=EOD_ID,
        expected_special_tokens=V5_SPECIAL_TOKENS,
    )
    pg19_val_ds = _load_hf_dataset("emozilla/pg19", split="validation", streaming=True, revision=pg19_rev)
    pg19_eval_docs: list[dict[str, object]] = []
    max_pg19_docs = 8 if preset.preset_name == "smoke_v5" else 50
    for idx_pg, pg_row in enumerate(pg19_val_ds):
        txt_pg = pg_row.get("text")
        if not isinstance(txt_pg, str) or not txt_pg.strip():
            continue
        enc_pg = tok_for_pg19.encode(txt_pg, add_special_tokens=False)
        ids_pg = [int(t) for t in enc_pg.ids[: max(8192, preset.long_eval_tokens)]]
        if len(ids_pg) < 2048:
            continue
        arr_pg = np.asarray(ids_pg, dtype="<u2")
        pg19_eval_docs.append(
            {
                "doc_id": idx_pg,
                "num_tokens": len(ids_pg),
                "num_utf8_bytes": exact_token_bytes(arr_pg, byte_lengths),
                "token_ids": ids_pg,
            }
        )
        if len(pg19_eval_docs) >= max_pg19_docs:
            break
    if not pg19_eval_docs:
        raise RuntimeError("Failed to build pinned PG-19 validation eval artifact")
    pg19_eval_payload: dict[str, object] = {
        "schema": "v5_pg19_eval_v1",
        "source_repo": "emozilla/pg19",
        "source_revision": pg19_rev,
        "split": "validation",
        "tokenizer_sha256": tok_rep.tokenizer_sha256,
        "count": len(pg19_eval_docs),
        "docs": pg19_eval_docs,
    }
    pg19_eval_sha = atomic_write_json(eval_dir / "pg19_eval.json", pg19_eval_payload, indent=0)
    pg19_eval_meta: dict[str, object] = {
        "filename": "pg19_eval.json",
        "count": len(pg19_eval_docs),
        "source_repo": "emozilla/pg19",
        "source_revision": pg19_rev,
        "split": "validation",
        "sha256": pg19_eval_sha,
    }

    # 3. Collect structured capability eval panels INCLUDING held-out `code_psm` FIM, globally deduplicated (`P0-4`, `P1-I`).
    cap_dev_items: list[tuple[str, str, EncodedStructuredRecord]] = []
    cap_final_items: list[tuple[str, str, EncodedStructuredRecord]] = []
    panel_seen_digests: set[str] = set()
    panel_seen_rendered: set[str] = set()
    panel_blocked_content: set[bytes] = set()
    panel_blocked_groups: set[bytes] = set()
    panel_blocked_rendered: set[bytes] = set()

    def _append_panel_file(fpath: Path, dest: list[tuple[str, str, EncodedStructuredRecord]]) -> None:
        if not fpath.is_file():
            return
        rows = cast("list[dict[str, object]]", json.loads(fpath.read_text(encoding="utf-8")))
        for row in rows:
            c_hex = str(row.get("content_digest") or row.get("parent_id", ""))
            g_hex = str(row.get("group_digest", ""))
            r_hex = str(row.get("rendered_digest", ""))
            if (c_hex and c_hex in panel_seen_digests) or (r_hex and r_hex in panel_seen_rendered):
                continue
            if len(c_hex) == 32:
                c_b = bytes.fromhex(c_hex)
                if c_b in fit_content:
                    continue
                panel_blocked_content.add(c_b)
            if len(g_hex) == 32:
                g_b = bytes.fromhex(g_hex)
                if g_b in fit_groups:
                    continue
                panel_blocked_groups.add(g_b)
            if len(r_hex) == 32:
                r_b = bytes.fromhex(r_hex)
                if r_b in fit_rendered:
                    continue
                panel_blocked_rendered.add(r_b)
            if c_hex:
                panel_seen_digests.add(c_hex)
            if r_hex:
                panel_seen_rendered.add(r_hex)
            dest.append(
                (
                    str(row["source"]),
                    str(row["parent_id"]),
                    EncodedStructuredRecord(
                        body_ids=tuple(cast("list[int]", row["body_ids"])),
                        control_mask=tuple(bool(x) for x in cast("list[int]", row["control_mask"])),
                        assistant_payload_mask=tuple(
                            bool(x) for x in cast("list[int]", row["assistant_payload_mask"])
                        ),
                        kind=cast(
                            "Literal['chat', 'reasoning', 'tool_loop', 'tool_call_only', 'fim_psm']",
                            str(row["kind"]),
                        ),
                    ),
                )
            )

    for cap_src in sorted(k for k in V5_SOURCE_CAPABILITY_CLASS if k != "code_psm"):
        for sdir in _cap_dirs(cap_src):
            _append_panel_file(sdir / "eval_dev.json", cap_dev_items)
            _append_panel_file(sdir / "eval_final.json", cap_final_items)
    for code_sdir in _raw_dirs("code"):
        _append_panel_file(code_sdir / "eval_dev_fim.json", cap_dev_items)
        _append_panel_file(code_sdir / "eval_final_fim.json", cap_final_items)

    min_panel_kinds = {"chat": 1, "reasoning": 1, "tool_loop": 1, "tool_call_only": 1, "fim_psm": 1}
    dev_cap_meta = write_v5_capability_eval_panel(
        eval_dir / "dev_capability.jsonl", cap_dev_items, min_per_kind=min_panel_kinds
    )
    final_cap_meta = write_v5_capability_eval_panel(
        eval_dir / "final_capability.jsonl", cap_final_items, min_per_kind=min_panel_kinds
    )

    # 4. Load disjoint train capability & FIM pools into main (<=512), ext (513..2048), long_ext (2049..8192),
    #    also filtering out ANY record whose rendered payload digest appeared in held-out eval (`P0-4`)!
    blocked_content = held.held_content
    blocked_content.update(panel_blocked_content)
    blocked_groups = held.held_groups
    blocked_groups.update(panel_blocked_groups)
    blocked_rendered = held.held_rendered
    blocked_rendered.update(panel_blocked_rendered)

    main_atomic: dict[str, list[PackableRecord]] = {}
    ext_atomic: dict[str, list[PackableRecord]] = {}
    long_ext_atomic: dict[str, list[PackableRecord]] = {}

    for cap_src in sorted(V5_SOURCE_CAPABILITY_CLASS.keys()):
        if cap_src == "code_psm":
            sdirs = _raw_dirs("code")
            want_k: str | None = "fim_psm"
            m_min = 128
        else:
            sdirs = _cap_dirs(cap_src)
            want_k = None
            m_min = 2

        m_recs: list[PackableRecord] = []
        e_recs: list[PackableRecord] = []
        le_recs: list[PackableRecord] = []
        for cand in iter_staged_candidates(
            sdirs,
            cap_src,
            blocked_content=blocked_content,
            blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered,
            want_split="train",
            want_kind=want_k,
            min_label_len=m_min,
            max_label_len=8192,
            atomic=True,
        ):
            blocked_content.add(cand.content_digest)
            if cand.rendered_digest is not None:
                blocked_rendered.add(cand.rendered_digest)
            lbl = cand.record.label_len
            if lbl <= 512:
                m_recs.append(cand.record)
            elif lbl <= 2048:
                e_recs.append(cand.record)
            else:
                le_recs.append(cand.record)
        main_atomic[cap_src] = m_recs
        ext_atomic[cap_src] = e_recs
        long_ext_atomic[cap_src] = le_recs

    # 5. Progressive identity-exact census + simulation (`materialize_binary=False`) FIRST across all phases
    #    (`NEW-P0-1`, `P0-1`, `P0-3`, `P1-E`, `P1-F`), freezing exact feasible plans & filler caps, then
    #    materializing binaries and asserting bit-exact `doc_order_sha256` + placement parity!
    filler_sources = {k: _raw_dirs(k) for k in ("fineweb", "dclm", "cosmopedia", "finemath")}
    web_dedup_sources = frozenset({"fineweb", "dclm", "cosmopedia", "finemath"})
    cap_source_set = frozenset(V5_SOURCE_CAPABILITY_CLASS)
    is_smoke = preset.preset_name == "smoke_v5"
    ext_max_raw = preset.max_placeable_raw_label_len("extension", is_pg19=False)
    ext_max_pg19 = preset.max_placeable_raw_label_len("extension", is_pg19=True)
    le_max_raw = preset.max_placeable_raw_label_len("long_extension", is_pg19=False)
    le_max_pg19 = preset.max_placeable_raw_label_len("long_extension", is_pg19=True)
    main_max_raw = preset.max_placeable_raw_label_len("main", is_pg19=False)
    shared_long_max_raw = min(ext_max_raw, le_max_raw)
    shared_long_max_pg19 = min(ext_max_pg19, le_max_pg19)
    max_uses_all = {s: max_cluster_uses(s) for s in V5_SOURCE_CAPABILITY_CLASS}

    # Surplus-only bounded filler caps (`P0-1`): NEVER eat into requested phase quotas or exceed eligible filler len!
    def _surplus_filler_caps(  # noqa: PLR0913, PLR0917
        phase_name: V5PhaseName,
        seq_len: int,
        avail_by_src: Mapping[str, int],
        req_by_src: Mapping[str, int],
        cur_blocked_c: set[bytes],
        cur_blocked_g: set[bytes],
    ) -> dict[str, int]:
        elig_by_src: dict[str, int] = {}
        for src in ("fineweb", "dclm", "cosmopedia", "finemath"):
            if int(avail_by_src.get(src, 0)) <= int(req_by_src.get(src, 0)):
                elig_by_src[src] = 0
                continue
            elig_by_src[src], _ = census_staged_predicate(
                _raw_dirs(src),
                blocked_content=cur_blocked_c,
                blocked_groups=cur_blocked_g,
                blocked_rendered=blocked_rendered,
                dedup_group=True,
                min_label_len=65,
                max_label_len=min(seq_len, 1024),
            )
        return compute_v5_surplus_filler_caps(
            preset, phase_name, avail_by_src, req_by_src, elig_by_src
        )

    def _closed_loop_only_supply(  # noqa: PLR0913
        pools: Mapping[str, list[PackableRecord]],
        *,
        total_updates: int,
        streams: int,
        updates_per_block: int,
        seq_len: int,
        parent_uses: Mapping[tuple[str, str], int],
    ) -> tuple[dict[str, int], dict[str, int]]:
        loop_pools = {
            src: [r for r in recs if r.kind == "tool_loop"]
            for src, recs in pools.items()
            if any(r.kind == "tool_loop" for r in recs)
        }
        if not loop_pools:
            return {}, {}
        loop_cap = compute_schedulable_atomic_capacity(
            loop_pools,
            total_updates=total_updates,
            streams=streams,
            updates_per_block=updates_per_block,
            seq_len=seq_len,
            max_uses_by_source=max_uses_all,
            global_parent_uses=parent_uses,
            seed=preset.seed,
        )
        loop_min_len = {src: min(r.label_len for r in recs) for src, recs in loop_pools.items() if recs}
        return loop_cap, loop_min_len

    def _min_rec_lens(pools: Mapping[str, list[PackableRecord]]) -> dict[str, int]:
        return {src: min(r.label_len for r in recs) for src, recs in pools.items() if recs}

    le_pools: dict[str, list[PackableRecord]] = {}
    if preset.long_ext_updates > 0:
        for k in V5_LONG_EXT_PPM:
            if k not in V5_SOURCE_CAPABILITY_CLASS:
                continue
            pool_k: list[PackableRecord] = list(long_ext_atomic[k])
            if k != "code_psm":
                pool_k.extend(ext_atomic[k])
            if k == "local_loops":
                # Reserve a non-empty closed-loop slice for `main` (`max_uses=1`) while supplying `long_extension`.
                reserve_tok = 2_000 if is_smoke else 150_000
                reserved = 0
                for rec in main_atomic[k]:
                    if reserved < reserve_tok:
                        reserved += rec.label_len
                    else:
                        pool_k.append(rec)
            elif k not in V5_MAIN_PPM:
                pool_k.extend(main_atomic[k])
            le_pools[k] = pool_k

    def _pack_one_phase(  # noqa: PLR0913, PLR0914, PLR0915, PLR0917
        phase_name: V5PhaseName,
        total_updates: int,
        seq_len: int,
        plan_obj: FeasibleQuotaPlan,
        atomic_pools: Mapping[str, list[PackableRecord]],
        raw_iters: Mapping[str, Iterator[PackableRecord]],
        record_meta: dict[int, tuple[bytes, bytes, bool]],
        reserved_c: set[bytes],
        reserved_g: set[bytes],
        run_blocked_content: set[bytes],
        run_blocked_groups: set[bytes],
        global_parent_uses: dict[tuple[str, str], int],
        placements_by_phase: dict[str, list[AtomicPlacement]],
        filler_max_labels: Mapping[str, int],
    ) -> tuple[list[PackedBlockResult], str, str, dict[str, object]]:
        streams = preset.phase_streams(phase_name)
        u_per_blk = min(preset.phase_updates_per_block(phase_name), total_updates)
        plan_targets = plan_obj.feasible_targets
        filler_grp_map: dict[str, bytes] = {}
        filler_pool, _ = build_non_destructive_filler_pool(
            filler_sources,
            blocked_content=run_blocked_content,
            blocked_groups=run_blocked_groups,
            blocked_rendered=blocked_rendered,
            min_label_len=65,
            max_label_len=min(seq_len, 1024),
            per_len_cap=16 if is_smoke else 120,
            max_labels_by_source=filler_max_labels,
            dedup_group_sources=web_dedup_sources,
            group_by_parent_id_out=filler_grp_map,
        )
        atomic_budgets = {s: int(plan_targets.get(s, 0)) for s in atomic_pools}
        full_schedule, sched_rep = schedule_atomic_updates_with_report(
            atomic_pools,
            total_updates=total_updates,
            streams=streams,
            updates_per_block=u_per_blk,
            seq_len=seq_len,
            budget_by_source=atomic_budgets,
            max_uses_by_source={s: max_cluster_uses(s) for s in atomic_pools},
            global_parent_uses=global_parent_uses,
            seed=preset.seed,
        )
        raw_quotas = {k: plan_targets[k] for k in raw_iters if plan_targets.get(k, 0) > 0}
        mixer = ProportionalRawMixer(
            raw_quotas,
            raw_iters,
            allow_exhaustion_tolerance=0.05,
        )

        def _on_record_commit(rec: PackableRecord) -> None:
            mixer.record_committed(rec)
            commit_staged_record(
                rec,
                record_meta,
                run_blocked_content,
                run_blocked_groups,
                reserved_content=reserved_c,
                reserved_groups=reserved_g,
            )

        pending_raw: deque[PackableRecord] = deque()
        seen_atomic_parents: set[tuple[str, str]] = set()
        results: list[PackedBlockResult] = []
        all_placements: list[AtomicPlacement] = []
        prev_sha: str | None = None
        rem_updates = total_updates
        total_blocks = preset.phase_num_blocks(phase_name)
        block_id = 0
        u_offset = 0
        while rem_updates > 0:
            t_blk = time.perf_counter()
            u_this = min(u_per_blk, rem_updates)
            block_atomic = {
                u - u_offset: recs
                for u, recs in full_schedule.items()
                if u_offset <= u < u_offset + u_this
            }
            res = pack_v5_block(
                root_dir=out_dir,
                subdir=phase_name,
                block_id=block_id,
                updates=u_this,
                streams=streams,
                seq_len=seq_len,
                atomic_by_update=block_atomic,
                raw_stream=mixer,
                filler_records=filler_pool,
                byte_lengths=byte_lengths,
                tokenizer_sha256=tok_rep.tokenizer_sha256,
                byte_table_sha256=tok_rep.byte_table_sha256,
                source_revision=recipe_sha,
                provenance=f"v5_{preset.preset_name}_{phase_name}",
                deduplication="global_cluster_dedup+mmap_firewall_v1",
                previous_manifest_sha256=prev_sha,
                eod_id=EOD_ID,
                pending_raw=pending_raw,
                on_commit=_on_record_commit,
                seen_atomic_parents=seen_atomic_parents,
            )
            prev_sha = res.record.manifest_sha256()
            results.append(res)
            all_placements.extend(res.placements)
            rem_updates -= u_this
            u_offset += u_this
            block_id += 1
            if total_blocks <= 12 or block_id % 8 == 0 or rem_updates == 0:
                _ = sys.stdout.write(
                    f"[stage4] {phase_name} block {block_id}/{total_blocks} "
                    + f"({time.perf_counter() - t_blk:.1f}s, rss={_peak_rss_mib():.0f}MiB)\n"
                )
                _ = sys.stdout.flush()

        for unconsumed in pending_raw:
            mixer.release_unconsumed(unconsumed)
            release_uncommitted_record(unconsumed, record_meta, reserved_c, reserved_g)
        pending_raw.clear()
        reserved_c.clear()
        reserved_g.clear()
        mixer.verify_final_exhaustion()
        for it in raw_iters.values():
            close_fn = getattr(it, "close", None)
            if callable(close_fn):
                _ = close_fn()

        blocks_sha = write_v5_blocks_manifest(out_dir, phase_name, results)
        actual_by_src: dict[str, int] = {}
        for b in results:
            for k, v in b.targets_by_source.items():
                actual_by_src[k] = actual_by_src.get(k, 0) + v
        comp_check = verify_packed_phase_composition(
            plan_obj,
            actual_by_src,
            all_placements,
            min_class_fulfillment=0.50 if is_smoke else 0.80,
            min_long_raw_fulfillment=0.60 if (is_smoke and phase_name == "long_extension") else 0.80,
            max_raw_abs_share_drift=(
                (0.10 if phase_name == "long_extension" else 0.05)
                if is_smoke
                else (0.05 if phase_name == "long_extension" else 0.03)
            ),
            allowed_filler_sources=frozenset({"fineweb", "dclm", "cosmopedia", "finemath"}),
        )
        all_u_targets = [u_map for b in results for u_map in b.targets_by_source_by_update]
        u_comp_sha = write_v5_update_composition(out_dir, phase_name, all_u_targets)
        if is_smoke:
            prefix_cps = (
                [total_updates]
                if total_updates <= u_per_blk
                else sorted({u_per_blk, total_updates})
            )
        elif phase_name == "main":
            prefix_cps = [500, 4_000, 10_800, 96_000, total_updates]
        elif phase_name == "extension":
            prefix_cps = [500, 4_000, 10_800, total_updates]
        else:
            prefix_cps = [500, 4_000, total_updates]
        comp_check["prefix_report"] = verify_reader_order_prefix_composition(
            plan_obj,
            all_u_targets,
            prefix_update_checkpoints=prefix_cps,
            max_raw_abs_share_drift=(0.15 if phase_name == "long_extension" else 0.08) if is_smoke else 0.05,
            max_cap_abs_share_drift=0.08 if is_smoke else 0.05,
        )
        comp_check["schedule_report"] = asdict(sched_rep)
        comp_check["filler_committed_by_source"] = dict(mixer.filler_committed_by_source)
        placements_by_phase[phase_name] = all_placements
        _ = release_unused_filler(
            filler_pool,
            run_blocked_content,
            blocked_groups=run_blocked_groups,
            group_by_parent_id=filler_grp_map,
        )
        return results, blocks_sha, u_comp_sha, comp_check

    # 6. Progressive single-pass plan & pack (`extension -> long_extension -> main`):
    #    each phase commits exact consumed doc identities into `blocked_content`/`blocked_groups` before the next census.
    mat_parent_uses: dict[tuple[str, str], int] = {}
    mat_placements: dict[str, list[AtomicPlacement]] = {}

    # Phase A: Extension plan + pack.
    ext_req = allocate_integer_quotas(preset.ext_targets, V5_EXT_PPM)
    ext_u_blk = min(preset.phase_updates_per_block("extension"), preset.ext_updates)
    ext_atomic_cap = compute_v5_phase_atomic_capacity(
        preset, "extension", ext_req, ext_atomic, mat_parent_uses
    )
    ext_c_seen: set[bytes] = set()
    ext_g_seen: set[bytes] = set()
    ext_long_supply = {
        "long_fineweb": census_staged_predicate(_raw_dirs("fineweb"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen, dedup_group=True, min_label_len=4_097, max_label_len=shared_long_max_raw)[0],
        "long_dclm": census_staged_predicate(_raw_dirs("dclm"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen, dedup_group=True, min_label_len=4_097, max_label_len=shared_long_max_raw)[0],
        "long_code": census_staged_predicate(_raw_dirs("code"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, min_label_len=4_097, max_label_len=shared_long_max_raw)[0],
        "pg19": census_staged_predicate(_raw_dirs("pg19"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, min_label_len=4_097, max_label_len=shared_long_max_pg19)[0],
    }
    ext_fresh_supply = {
        "fineweb": census_staged_predicate(_raw_dirs("fineweb"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen, dedup_group=True, min_label_len=513, max_label_len=min(4_096, ext_max_raw))[0],
        "dclm": census_staged_predicate(_raw_dirs("dclm"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen, dedup_group=True, min_label_len=513, max_label_len=min(4_096, ext_max_raw))[0],
        "cosmopedia": census_staged_predicate(_raw_dirs("cosmopedia"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen, dedup_group=True, min_label_len=65, max_label_len=min(main_max_raw, ext_max_raw))[0],
        "finemath": census_staged_predicate(_raw_dirs("finemath"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen, dedup_group=True, min_label_len=65, max_label_len=min(main_max_raw, ext_max_raw))[0],
    }
    ext_filler_caps = _surplus_filler_caps("extension", preset.ext_seq_len, ext_fresh_supply, ext_req, blocked_content, blocked_groups)
    ext_loop_cap, ext_loop_min = _closed_loop_only_supply(
        ext_atomic, total_updates=preset.ext_updates, streams=preset.phase_streams("extension"),
        updates_per_block=ext_u_blk, seq_len=preset.ext_seq_len, parent_uses=mat_parent_uses,
    )
    ext_plan = plan_feasible_phase_quotas(
        "extension",
        preset.ext_targets,
        V5_EXT_PPM,
        {
            **ext_long_supply,
            **{k: max(0, ext_fresh_supply[k] - ext_filler_caps.get(k, 0)) for k in ext_fresh_supply},
            **ext_atomic_cap,
        },
        min_class_fulfillment=0.50 if is_smoke else 0.80,
        closed_tool_loop_supply_by_source=ext_loop_cap,
        min_record_len_by_source=_min_rec_lens(ext_atomic),
        pre_multiplied_sources=cap_source_set,
        min_closed_tool_loop_len_by_source=ext_loop_min,
    )
    mat_e_meta: dict[int, tuple[bytes, bytes, bool]] = {}
    mat_e_rc: set[bytes] = set()
    mat_e_rg: set[bytes] = set()
    mat_e_iters: dict[str, Iterator[PackableRecord]] = {
        "long_fineweb": iter_staged_uncommitted(_raw_dirs("fineweb"), "long_fineweb", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=4_097, max_label_len=shared_long_max_raw, dedup_group_on_commit=True),
        "long_dclm": iter_staged_uncommitted(_raw_dirs("dclm"), "long_dclm", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=4_097, max_label_len=shared_long_max_raw, dedup_group_on_commit=True),
        "long_code": iter_staged_uncommitted(_raw_dirs("code"), "long_code", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=4_097, max_label_len=shared_long_max_raw),
        "pg19": iter_staged_uncommitted(_raw_dirs("pg19"), "pg19", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=4_097, max_label_len=shared_long_max_pg19),
        "fineweb": iter_staged_uncommitted(_raw_dirs("fineweb"), "fineweb", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=513, max_label_len=min(4_096, ext_max_raw), dedup_group_on_commit=True),
        "dclm": iter_staged_uncommitted(_raw_dirs("dclm"), "dclm", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=513, max_label_len=min(4_096, ext_max_raw), dedup_group_on_commit=True),
        "cosmopedia": iter_staged_uncommitted(_raw_dirs("cosmopedia"), "cosmopedia", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=65, max_label_len=min(main_max_raw, ext_max_raw), dedup_group_on_commit=True),
        "finemath": iter_staged_uncommitted(_raw_dirs("finemath"), "finemath", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_e_meta, reserved_content=mat_e_rc, reserved_groups=mat_e_rg, min_label_len=65, max_label_len=min(main_max_raw, ext_max_raw), dedup_group_on_commit=True),
    }
    ext_blocks, ext_blocks_sha, ext_u_comp_sha, ext_comp = _pack_one_phase(
        "extension", preset.ext_updates, preset.ext_seq_len, ext_plan, ext_atomic, mat_e_iters,
        mat_e_meta, mat_e_rc, mat_e_rg, blocked_content, blocked_groups, mat_parent_uses, mat_placements,
        ext_filler_caps,
    )

    # Phase B: Long-extension plan from exact post-extension `blocked_*` + pack.
    long_ext_plan: FeasibleQuotaPlan | None = None
    long_ext_blocks: list[PackedBlockResult] = []
    long_ext_blocks_sha = ""
    long_ext_u_comp_sha = ""
    long_ext_comp: dict[str, object] | None = None
    if preset.long_ext_updates > 0:
        le_req = allocate_integer_quotas(preset.long_ext_targets, V5_LONG_EXT_PPM)
        le_u_blk = min(preset.phase_updates_per_block("long_extension"), preset.long_ext_updates)
        le_atomic_cap = compute_v5_phase_atomic_capacity(
            preset, "long_extension", le_req, le_pools, mat_parent_uses
        )
        le_c_seen: set[bytes] = set()
        le_g_seen: set[bytes] = set()
        le_long_supply = {
            "long_fineweb": census_staged_predicate(_raw_dirs("fineweb"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=le_c_seen, seen_groups_out=le_g_seen, dedup_group=True, min_label_len=4_097, max_label_len=shared_long_max_raw)[0],
            "long_dclm": census_staged_predicate(_raw_dirs("dclm"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=le_c_seen, seen_groups_out=le_g_seen, dedup_group=True, min_label_len=4_097, max_label_len=shared_long_max_raw)[0],
            "long_code": census_staged_predicate(_raw_dirs("code"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=le_c_seen, min_label_len=4_097, max_label_len=shared_long_max_raw)[0],
            "pg19": census_staged_predicate(_raw_dirs("pg19"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=le_c_seen, min_label_len=4_097, max_label_len=shared_long_max_pg19)[0],
        }
        le_short_avail = {
            src: census_staged_predicate(_raw_dirs(src), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, dedup_group=True, min_label_len=65, max_label_len=min(preset.long_ext_seq_len, 1024))[0]
            for src in ("fineweb", "dclm", "cosmopedia", "finemath")
        }
        le_filler_caps = compute_v5_surplus_filler_caps(preset, "long_extension", le_short_avail, {}, le_short_avail)
        le_loop_cap, le_loop_min = _closed_loop_only_supply(
            le_pools, total_updates=preset.long_ext_updates, streams=preset.phase_streams("long_extension"),
            updates_per_block=le_u_blk, seq_len=preset.long_ext_seq_len, parent_uses=mat_parent_uses,
        )
        long_ext_plan = plan_feasible_phase_quotas(
            "long_extension",
            preset.long_ext_targets,
            V5_LONG_EXT_PPM,
            {**le_long_supply, **le_atomic_cap},
            min_class_fulfillment=0.50 if is_smoke else 0.80,
            closed_tool_loop_supply_by_source=le_loop_cap,
            min_record_len_by_source=_min_rec_lens(le_pools),
            pre_multiplied_sources=cap_source_set,
            min_closed_tool_loop_len_by_source=le_loop_min,
        )
        mat_le_meta: dict[int, tuple[bytes, bytes, bool]] = {}
        mat_le_rc: set[bytes] = set()
        mat_le_rg: set[bytes] = set()
        mat_le_iters: dict[str, Iterator[PackableRecord]] = {
            "long_fineweb": iter_staged_uncommitted(_raw_dirs("fineweb"), "long_fineweb", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_le_meta, reserved_content=mat_le_rc, reserved_groups=mat_le_rg, min_label_len=4_097, max_label_len=shared_long_max_raw, dedup_group_on_commit=True),
            "long_dclm": iter_staged_uncommitted(_raw_dirs("dclm"), "long_dclm", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_le_meta, reserved_content=mat_le_rc, reserved_groups=mat_le_rg, min_label_len=4_097, max_label_len=shared_long_max_raw, dedup_group_on_commit=True),
            "long_code": iter_staged_uncommitted(_raw_dirs("code"), "long_code", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_le_meta, reserved_content=mat_le_rc, reserved_groups=mat_le_rg, min_label_len=4_097, max_label_len=shared_long_max_raw),
            "pg19": iter_staged_uncommitted(_raw_dirs("pg19"), "pg19", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_le_meta, reserved_content=mat_le_rc, reserved_groups=mat_le_rg, min_label_len=4_097, max_label_len=shared_long_max_pg19),
        }
        long_ext_blocks, long_ext_blocks_sha, long_ext_u_comp_sha, long_ext_comp = _pack_one_phase(
            "long_extension", preset.long_ext_updates, preset.long_ext_seq_len, long_ext_plan,
            le_pools, mat_le_iters, mat_le_meta, mat_le_rc, mat_le_rg, blocked_content, blocked_groups,
            mat_parent_uses, mat_placements, le_filler_caps,
        )

    # Phase C: Main plan from exact remaining supply (`blocked_*` post-ext & post-long-ext) + pack.
    main_req = allocate_integer_quotas(preset.main_targets, V5_MAIN_PPM)
    main_u_blk = min(preset.phase_updates_per_block("main"), preset.main_updates)
    main_atomic_cap = compute_v5_phase_atomic_capacity(
        preset, "main", main_req, main_atomic, mat_parent_uses
    )
    m_c_seen: set[bytes] = set()
    m_g_seen: set[bytes] = set()
    main_raw_avail_pre_filler = {
        "fineweb": census_staged_predicate(_raw_dirs("fineweb"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=m_c_seen, seen_groups_out=m_g_seen, dedup_group=True, min_label_len=65, max_label_len=main_max_raw)[0],
        "dclm": census_staged_predicate(_raw_dirs("dclm"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=m_c_seen, seen_groups_out=m_g_seen, dedup_group=True, min_label_len=65, max_label_len=main_max_raw)[0],
        "cosmopedia": census_staged_predicate(_raw_dirs("cosmopedia"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=m_c_seen, seen_groups_out=m_g_seen, dedup_group=True, min_label_len=65, max_label_len=main_max_raw)[0],
        "finemath": census_staged_predicate(_raw_dirs("finemath"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=m_c_seen, seen_groups_out=m_g_seen, dedup_group=True, min_label_len=65, max_label_len=main_max_raw)[0],
        "code_ltr": census_staged_predicate(_raw_dirs("code"), blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, seen_out=m_c_seen, min_label_len=65, max_label_len=main_max_raw)[0],
    }
    main_filler_caps = _surplus_filler_caps("main", preset.main_seq_len, main_raw_avail_pre_filler, main_req, blocked_content, blocked_groups)
    main_loop_cap, main_loop_min = _closed_loop_only_supply(
        main_atomic, total_updates=preset.main_updates, streams=preset.phase_streams("main"),
        updates_per_block=main_u_blk, seq_len=preset.main_seq_len, parent_uses=mat_parent_uses,
    )
    main_plan = plan_feasible_phase_quotas(
        "main",
        preset.main_targets,
        V5_MAIN_PPM,
        {
            **{k: max(0, main_raw_avail_pre_filler[k] - main_filler_caps.get(k, 0)) for k in main_raw_avail_pre_filler},
            **main_atomic_cap,
        },
        min_class_fulfillment=0.50 if is_smoke else 0.80,
        closed_tool_loop_supply_by_source=main_loop_cap,
        min_record_len_by_source=_min_rec_lens(main_atomic),
        pre_multiplied_sources=cap_source_set,
        min_closed_tool_loop_len_by_source=main_loop_min,
    )
    mat_m_meta: dict[int, tuple[bytes, bytes, bool]] = {}
    mat_m_rc: set[bytes] = set()
    mat_m_rg: set[bytes] = set()
    mat_m_iters: dict[str, Iterator[PackableRecord]] = {
        "fineweb": iter_staged_uncommitted(_raw_dirs("fineweb"), "fineweb", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_m_meta, reserved_content=mat_m_rc, reserved_groups=mat_m_rg, min_label_len=65, max_label_len=main_max_raw, dedup_group_on_commit=True),
        "dclm": iter_staged_uncommitted(_raw_dirs("dclm"), "dclm", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_m_meta, reserved_content=mat_m_rc, reserved_groups=mat_m_rg, min_label_len=65, max_label_len=main_max_raw, dedup_group_on_commit=True),
        "cosmopedia": iter_staged_uncommitted(_raw_dirs("cosmopedia"), "cosmopedia", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_m_meta, reserved_content=mat_m_rc, reserved_groups=mat_m_rg, min_label_len=65, max_label_len=main_max_raw, dedup_group_on_commit=True),
        "finemath": iter_staged_uncommitted(_raw_dirs("finemath"), "finemath", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_m_meta, reserved_content=mat_m_rc, reserved_groups=mat_m_rg, min_label_len=65, max_label_len=main_max_raw, dedup_group_on_commit=True),
        "code_ltr": iter_staged_uncommitted(_raw_dirs("code"), "code_ltr", blocked_content=blocked_content, blocked_groups=blocked_groups, blocked_rendered=blocked_rendered, record_meta_out=mat_m_meta, reserved_content=mat_m_rc, reserved_groups=mat_m_rg, min_label_len=65, max_label_len=main_max_raw),
    }
    main_blocks, main_blocks_sha, main_u_comp_sha, main_comp = _pack_one_phase(
        "main", preset.main_updates, preset.main_seq_len, main_plan, main_atomic, mat_m_iters,
        mat_m_meta, mat_m_rc, mat_m_rg, blocked_content, blocked_groups, mat_parent_uses, mat_placements,
        main_filler_caps,
    )
    _ = verify_global_parent_exposures(mat_placements)

    census_sha = atomic_write_json(
        out_dir / "census.json",
        {
            "main_plan": asdict(main_plan),
            "ext_plan": asdict(ext_plan),
            "long_ext_plan": None if long_ext_plan is None else asdict(long_ext_plan),
        },
    )

    def _sum_by_src(blks: Sequence[PackedBlockResult]) -> dict[str, int]:
        acc: dict[str, int] = {}
        for b in blks:
            for k, v in b.targets_by_source.items():
                acc[k] = acc.get(k, 0) + v
        return acc

    manifest_fields: dict[str, object] = {
        "schema": "sota_v5",
        "preset_name": preset.preset_name,
        "recipe_sha256": recipe_sha,
        "benchmark_registry_sha256": benchmark_registry_sha256(),
        "formatter_version": FORMATTER_VERSION,
        "seed": preset.seed,
        "vocab_size": tok_rep.vocab_size,
        "eod_token_id": EOD_ID,
        "tokenizer_sha256": tok_rep.tokenizer_sha256,
        "byte_table_sha256": tok_rep.byte_table_sha256,
        "firewall_index_sha256": fw_payload["firewall_index_sha256"],
        "census_sha256": census_sha,
        "main_blocks_sha256": main_blocks_sha,
        "main_update_composition_sha256": main_u_comp_sha,
        "extension_blocks_sha256": ext_blocks_sha,
        "extension_update_composition_sha256": ext_u_comp_sha,
        "main_tokens": sum(b.scored_targets for b in main_blocks),
        "main_stored_ids": sum(b.stored_ids for b in main_blocks),
        "main_replay_tokens": sum(b.replay_targets for b in main_blocks),
        "main_utf8_bytes": sum(b.record.utf8_bytes for b in main_blocks),
        "main_shards": len(main_blocks),
        "extension_tokens": sum(b.scored_targets for b in ext_blocks),
        "extension_stored_ids": sum(b.stored_ids for b in ext_blocks),
        "extension_replay_tokens": sum(b.replay_targets for b in ext_blocks),
        "extension_utf8_bytes": sum(b.record.utf8_bytes for b in ext_blocks),
        "extension_shards": len(ext_blocks),
        "dev_stats": asdict(dev_stats),
        "final_stats": asdict(final_stats),
        "dev_realized_labels_by_source": dev_realized,
        "final_realized_labels_by_source": final_realized,
        "dev_capability_panel": dev_cap_meta,
        "final_capability_panel": final_cap_meta,
        "pg19_eval_panel": pg19_eval_meta,
        "long_eval_docs": len(long_records),
        "long_docs_sha256": long_docs_sha,
        "main_tokens_by_source": _sum_by_src(main_blocks),
        "extension_tokens_by_source": _sum_by_src(ext_blocks),
        "composition_checks": {
            "main": main_comp,
            "extension": ext_comp,
            "long_extension": long_ext_comp,
        },
        "raw_eval_ppm": V5_RAW_EVAL_PPM,
    }
    if long_ext_blocks:
        manifest_fields["long_extension_blocks_sha256"] = long_ext_blocks_sha
        manifest_fields["long_extension_update_composition_sha256"] = long_ext_u_comp_sha
        manifest_fields["long_extension_tokens"] = sum(b.scored_targets for b in long_ext_blocks)
        manifest_fields["long_extension_stored_ids"] = sum(b.stored_ids for b in long_ext_blocks)
        manifest_fields["long_extension_replay_tokens"] = sum(b.replay_targets for b in long_ext_blocks)
        manifest_fields["long_extension_utf8_bytes"] = sum(b.record.utf8_bytes for b in long_ext_blocks)
        manifest_fields["long_extension_shards"] = len(long_ext_blocks)
        manifest_fields["long_extension_tokens_by_source"] = _sum_by_src(long_ext_blocks)

    # 8. Write manifest WITHOUT COMPLETE.json, commit + reload, verify binaries,
    #    then publish COMPLETE.json LAST and clean up staging/.
    root_sha, _ = write_v5_root_manifest(out_dir, manifest_fields, write_complete_marker=False)
    _data_vol.commit()
    _data_vol.reload()

    phases_to_certify: list[V5PhaseName] = ["main", "extension"]
    if long_ext_blocks:
        phases_to_certify.append("long_extension")
    for phase_chk in phases_to_certify:
        _ = verify_corpus_manifest(
            out_dir,
            phase=phase_chk,
            expected_tokenizer_sha256=tok_rep.tokenizer_sha256,
            verify_train=True,
            require_complete=False,
        )

    _ = write_v5_complete_marker(out_dir, manifest_fields, root_sha)
    shutil.rmtree(out_dir / "staging", ignore_errors=True)
    _data_vol.commit()

    return {
        "manifest_root_sha256": root_sha,
        "recipe_sha256": recipe_sha,
        "tokenizer_sha256": tok_rep.tokenizer_sha256,
        "main_tokens": manifest_fields["main_tokens"],
        "extension_tokens": manifest_fields["extension_tokens"],
        "long_extension_tokens": manifest_fields.get("long_extension_tokens", 0),
        "peak_rss_mib": _peak_rss_mib(),
        "stage4_elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Cooldown V2 (`v5_cd2_1`): Extension-Only Child Release Builder
# ---------------------------------------------------------------------------


def _system_turn_prefix(tok: Tokenizer) -> tuple[int, ...]:
    """Return exact token prefix for a system chat turn header."""
    return (IM_START_ID, *encode_literal(tok, "system\n"))


def _extract_first_exchange_body_ids(
    body_ids: Sequence[int] | NDArray[np.uint16],
    *,
    system_turn_prefix: Sequence[int],
) -> NDArray[np.uint16] | None:
    """Extract the exact first-exchange `(system?, user_0, assistant_0)` token slice of a chat record."""
    arr: NDArray[np.uint16] = np.asarray(body_ids, dtype="<u2")
    if arr.size == 0:
        return None
    pfx_len = len(system_turn_prefix)
    has_system = (
        pfx_len > 0
        and arr.size >= pfx_len
        and bool(np.array_equal(arr[:pfx_len], np.asarray(system_turn_prefix, dtype="<u2")))
    )
    target_im_ends = 3 if has_system else 2
    im_ends: list[int] = np.flatnonzero(np.equal(arr, IM_END_ID)).tolist()
    if len(im_ends) < target_im_ends:
        return None
    end_idx = im_ends[target_im_ends - 1] + 1
    return arr[:end_idx]


@dataclass(frozen=True, slots=True)
class MagpieCd2Decision:
    """Result of dual full + first-exchange routing and frozen-eval exclusion for a Magpie V2 row."""

    accepted: bool
    record: EncodedStructuredRecord | None
    content_digest: bytes
    group_digest: bytes
    rendered_digest: bytes
    first_exchange_rendered_digest: bytes | None
    routed_holdout: bool = False
    overlength: bool = False


def evaluate_magpie_cd2_row(  # noqa: PLR0911, PLR0913
    row: Mapping[str, object],
    *,
    tok: Tokenizer,
    fw: BenchmarkFirewall | None = None,
    max_cap_label_len: int = 2048,
    seed: int = V5_SEED,
    raw_bucket_sz: int = 50,
    cap_bucket_sz: int = 200,
    frozen_content: AbstractSet[bytes] | None = None,
    frozen_tokens: AbstractSet[bytes] | None = None,
    system_turn_prefix: Sequence[int] | None = None,
) -> MagpieCd2Decision | None:
    """Evaluate BOTH full and first-exchange Magpie renderings before accepting either for Cooldown V2."""
    fc_set: AbstractSet[bytes] = frozen_content if frozen_content is not None else frozenset()
    ft_set: AbstractSet[bytes] = frozen_tokens if frozen_tokens is not None else frozenset()
    conv_full = adapt_smoltalk2_row(row, first_exchange_only=False, forbid_think=True)
    if conv_full is None:
        return None
    id_txt = conv_firewall_text(conv_full)
    if fw is not None and fw.match_task(id_txt) is not None:
        return None
    digest_full, g_key_full = canonical_cap_cluster_key(
        source="magpie", raw_identity_text=id_txt, template_family=None
    )
    conv_first = adapt_smoltalk2_row(row, first_exchange_only=True, forbid_think=True)
    r_dig_first = rendered_conv_digest(conv_first) if conv_first is not None else None

    split_full = route_v5_group_split(
        g_key_full,
        is_capability=True,
        seed=seed,
        raw_holdout_bucket_size=raw_bucket_sz,
        cap_holdout_bucket_size=cap_bucket_sz,
    )
    split_first = (
        route_v5_group_split(
            r_dig_first,
            is_capability=True,
            seed=seed,
            raw_holdout_bucket_size=raw_bucket_sz,
            cap_holdout_bucket_size=cap_bucket_sz,
        )
        if (r_dig_first is not None and r_dig_first != g_key_full)
        else split_full
    )
    if split_full != "train" or split_first != "train":
        return MagpieCd2Decision(
            accepted=False,
            record=None,
            content_digest=digest_full,
            group_digest=g_key_full,
            rendered_digest=digest_full,
            first_exchange_rendered_digest=r_dig_first,
            routed_holdout=True,
        )
    if digest_full in fc_set or (r_dig_first is not None and r_dig_first in fc_set):
        return MagpieCd2Decision(
            accepted=False,
            record=None,
            content_digest=digest_full,
            group_digest=g_key_full,
            rendered_digest=digest_full,
            first_exchange_rendered_digest=r_dig_first,
        )

    sys_pfx = _system_turn_prefix(tok) if system_turn_prefix is None else system_turn_prefix
    rec_full: EncodedStructuredRecord | None = None
    if len(id_txt) <= max_cap_label_len * 16:
        rec_full = render_conversation(tok, conv_full)
        if rendered_token_ids_digest(rec_full.body_ids) in ft_set:
            return MagpieCd2Decision(
                accepted=False,
                record=None,
                content_digest=digest_full,
                group_digest=g_key_full,
                rendered_digest=digest_full,
                first_exchange_rendered_digest=r_dig_first,
            )
        if rec_full.total_labels_with_eod <= max_cap_label_len:
            first_body = _extract_first_exchange_body_ids(rec_full.body_ids, system_turn_prefix=sys_pfx)
            if first_body is not None and rendered_token_ids_digest(first_body) in ft_set:
                return MagpieCd2Decision(
                    accepted=False,
                    record=None,
                    content_digest=digest_full,
                    group_digest=g_key_full,
                    rendered_digest=digest_full,
                    first_exchange_rendered_digest=r_dig_first,
                )
            return MagpieCd2Decision(
                accepted=True,
                record=rec_full,
                content_digest=digest_full,
                group_digest=g_key_full,
                rendered_digest=digest_full,
                first_exchange_rendered_digest=r_dig_first,
            )

    if conv_first is None or len(conv_firewall_text(conv_first)) > max_cap_label_len * 16:
        return MagpieCd2Decision(
            accepted=False,
            record=None,
            content_digest=digest_full,
            group_digest=g_key_full,
            rendered_digest=digest_full,
            first_exchange_rendered_digest=r_dig_first,
            overlength=True,
        )
    rec_first = render_conversation(tok, conv_first)
    if rendered_token_ids_digest(rec_first.body_ids) in ft_set:
        return MagpieCd2Decision(
            accepted=False,
            record=None,
            content_digest=digest_full,
            group_digest=g_key_full,
            rendered_digest=r_dig_first if r_dig_first is not None else digest_full,
            first_exchange_rendered_digest=r_dig_first,
        )
    if rec_first.total_labels_with_eod > max_cap_label_len:
        return MagpieCd2Decision(
            accepted=False,
            record=None,
            content_digest=digest_full,
            group_digest=g_key_full,
            rendered_digest=r_dig_first if r_dig_first is not None else digest_full,
            first_exchange_rendered_digest=r_dig_first,
            overlength=True,
        )
    return MagpieCd2Decision(
        accepted=True,
        record=rec_first,
        content_digest=digest_full,
        group_digest=g_key_full,
        rendered_digest=r_dig_first if r_dig_first is not None else digest_full,
        first_exchange_rendered_digest=r_dig_first,
    )


def _verify_cd2_parent_artifacts(parent_dir: Path) -> tuple[dict[str, object], Path, str]:
    """Verify parent `b01` manifest, root `firewall_index.json`, binary firewall, and `main/blocks.json`."""
    parent_manifest_path = parent_dir / "manifest.json"
    if not (parent_dir / "COMPLETE.json").is_file() or not parent_manifest_path.is_file():
        raise RuntimeError(f"Parent release incomplete or missing manifest: {parent_dir}")
    parent_raw = cast("dict[str, object]", json.loads(parent_manifest_path.read_text(encoding="utf-8")))
    _ = verify_corpus_manifest(parent_dir, phase="extension", verify_train=False, require_complete=True)
    fw_idx_path = parent_dir / "firewall_index.json"
    parent_fw_sha = str(parent_raw["firewall_index_sha256"])
    if not fw_idx_path.is_file() or sha256_file(fw_idx_path) != parent_fw_sha:
        raise RuntimeError(f"Parent firewall_index.json missing or mismatched in {parent_dir}")
    fw_chk = BenchmarkFirewall.load_binary(parent_dir / "firewall_bin", verify_hashes=True)
    fw_chk.close()
    parent_main_blocks_sha = str(parent_raw["main_blocks_sha256"])
    main_blocks_path = parent_dir / "main" / "blocks.json"
    if not main_blocks_path.is_file() or sha256_file(main_blocks_path) != parent_main_blocks_sha:
        raise RuntimeError(f"Parent main/blocks.json missing or mismatched in {parent_dir}")
    return parent_raw, fw_idx_path, parent_main_blocks_sha


def build_cd2_fim_main_alias(
    tok: Tokenizer,
    text: str,
    parent_id_hex: str,
    *,
    seed: int = V5_SEED,
) -> list[object] | None:
    """Recompute the original `b01` main FIM identity (`seed=42`, 128..512 labels) for a CD2 code parent."""
    orig = build_psm_fim_example(
        tok, text, parent_id_hex, min_total_labels=128, max_total_labels=512, seed=seed
    )
    if orig is None or not orig.body_ids:
        return None
    orig_dig = rendered_token_ids_digest(orig.body_ids).hex()
    return [parent_id_hex, orig_dig, len(orig.body_ids), int(orig.body_ids[0]), int(orig.body_ids[-1])]


def load_cd2_fim_main_aliases(
    code_stage_dirs: Sequence[Path],
) -> dict[tuple[str, str], list[tuple[bytes, int, int, int]]]:
    """Load per-parent historical `b01` main FIM span identities persisted by CD2 Stage 3 code shards."""
    aliases: dict[tuple[str, str], list[tuple[bytes, int, int, int]]] = {}
    for sdir in code_stage_dirs:
        alias_path = sdir / "cd2_fim_main_aliases.json"
        if not alias_path.is_file():
            continue
        rows = cast("list[list[object]]", json.loads(alias_path.read_text(encoding="utf-8")))
        for row in rows:
            pid_hex = str(row[0])
            dig = bytes.fromhex(str(row[1]))
            span_len = int(cast("int", row[2]))
            first_tok = int(cast("int", row[3]))
            last_tok = int(cast("int", row[4]))
            aliases.setdefault(("code_psm", pid_hex), []).append((dig, span_len, first_tok, last_tok))
    return aliases


def reconstruct_parent_main_exposures(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    parent_dir: Path,
    candidates_by_source: Mapping[str, Sequence[PackableRecord]],
    *,
    expected_main_blocks_sha256: str | None = None,
    system_turn_prefix: Sequence[int] | None = None,
    extra_parent_spans: Mapping[tuple[str, str], Sequence[tuple[bytes, int, int, int]]] | None = None,
    eod_id: int = EOD_ID,
    max_workers: int = 8,
) -> dict[tuple[str, str], int]:
    """Scan parent `main` binary shards to reconstruct exact historical exposures for V2 candidates."""
    main_blocks_path = parent_dir / "main" / "blocks.json"
    if not main_blocks_path.is_file():
        raise RuntimeError(f"Parent main/blocks.json missing: {main_blocks_path}")
    if expected_main_blocks_sha256 is not None and sha256_file(main_blocks_path) != expected_main_blocks_sha256:
        raise RuntimeError(f"Parent main/blocks.json SHA-256 mismatch: {main_blocks_path}")
    blocks_raw = cast("list[dict[str, object]]", json.loads(main_blocks_path.read_text(encoding="utf-8")))
    if not blocks_raw:
        raise RuntimeError(f"Parent main/blocks.json is empty: {main_blocks_path}")

    block_paths: list[Path] = []
    max_main_body_len = 0
    for blk in blocks_raw:
        blk_path = parent_dir / str(blk["filename"])
        if not blk_path.is_file():
            raise RuntimeError(f"Missing parent main block binary: {blk_path}")
        block_paths.append(blk_path)
        max_main_body_len = max(max_main_body_len, int(str(blk["seq_len"])) - 1)

    digest_to_parents: dict[bytes, list[tuple[str, str]]] = {}
    valid_lens: set[int] = set()
    valid_first_toks: set[int] = set()
    valid_last_toks: set[int] = set()

    def _register_identity(
        span_id: tuple[bytes, int, int, int],
        parent_key: tuple[str, str],
        seen_for_parent: set[bytes],
    ) -> None:
        dig, n, first_tok, last_tok = span_id
        if n <= 0 or n > max_main_body_len or dig in seen_for_parent:
            return
        seen_for_parent.add(dig)
        digest_to_parents.setdefault(dig, []).append(parent_key)
        valid_lens.add(n)
        valid_first_toks.add(first_tok)
        valid_last_toks.add(last_tok)

    def _register_span(
        span_arr: NDArray[np.uint16],
        parent_key: tuple[str, str],
        seen_for_parent: set[bytes],
    ) -> None:
        n = int(span_arr.size)
        if n <= 0 or n > max_main_body_len:
            return
        span_mv = memoryview(np.ascontiguousarray(span_arr, dtype="<u2")).cast("B").cast("H")
        _register_identity(
            (rendered_token_ids_digest(span_arr), n, span_mv[0], span_mv[-1]),
            parent_key,
            seen_for_parent,
        )

    for src, recs in candidates_by_source.items():
        for rec in recs:
            body_arr = np.asarray(rec.body_ids, dtype="<u2")
            pkey = (src, rec.parent_id)
            seen_d: set[bytes] = set()
            _register_span(body_arr, pkey, seen_d)
            if src == "magpie" and system_turn_prefix is not None:
                first_ex = _extract_first_exchange_body_ids(body_arr, system_turn_prefix=system_turn_prefix)
                if first_ex is not None:
                    _register_span(first_ex, pkey, seen_d)
            if extra_parent_spans is not None:
                for span_id in extra_parent_spans.get(pkey, ()):
                    _register_identity(span_id, pkey, seen_d)

    if not digest_to_parents:
        return {}

    min_len = min(valid_lens)
    max_len = max(valid_lens)
    len_lut = np.zeros(max_len + 1, dtype=np.bool_)
    len_lut[list(valid_lens)] = True
    first_lut = np.zeros(65_536, dtype=np.bool_)
    first_lut[list(valid_first_toks)] = True
    last_lut = np.zeros(65_536, dtype=np.bool_)
    last_lut[list(valid_last_toks)] = True

    def _scan_one_block(blk_path: Path) -> dict[tuple[str, str], int]:  # noqa: PLR0914
        local_counts: dict[tuple[str, str], int] = {}
        mm = np.memmap(blk_path, dtype="<u2", mode="r")
        try:
            n_tok = int(mm.size)
            if n_tok < 3:
                return local_counts
            if memoryview(mm[:1]).cast("B").cast("H")[0] != eod_id:
                raise RuntimeError(f"Parent main block {blk_path} does not start with EOD seed {eod_id}")
            last_eod = 0
            chunk_size = 16_777_216
            for chunk_start in range(1, n_tok, chunk_size):
                chunk_end = min(n_tok, chunk_start + chunk_size)
                rel_eods = np.flatnonzero(np.equal(mm[chunk_start:chunk_end], eod_id))
                if rel_eods.size == 0:
                    continue
                eods = rel_eods.astype(np.int64, copy=False) + chunk_start
                starts = np.empty(eods.size, dtype=np.int64)
                starts[0] = last_eod + 1
                if eods.size > 1:
                    starts[1:] = eods[:-1] + 1
                last_eod = memoryview(eods[-1:]).cast("B").cast("q")[0]
                lens = eods - starts
                in_range = (lens >= min_len) & (lens <= max_len)
                if not bool(np.any(in_range)):
                    continue
                c_starts = starts[in_range]
                c_ends = eods[in_range]
                c_lens = lens[in_range]
                keep = len_lut[c_lens] & first_lut[mm[c_starts]] & last_lut[mm[c_ends - 1]]
                if not bool(np.any(keep)):
                    continue
                for s_i, e_i in zip(
                    cast("list[int]", c_starts[keep].tolist()),
                    cast("list[int]", c_ends[keep].tolist()),
                    strict=True,
                ):
                    span_bytes = memoryview(mm[s_i:e_i]).cast("B")
                    dig = hashlib.blake2b(span_bytes, digest_size=16).digest()
                    parents = digest_to_parents.get(dig)
                    if parents is not None:
                        for pk in parents:
                            local_counts[pk] = local_counts.get(pk, 0) + 1
        finally:
            close_mm = getattr(getattr(mm, "_mmap", None), "close", None)
            if callable(close_mm):
                _ = close_mm()
        return local_counts

    totals: dict[tuple[str, str], int] = {}
    if len(block_paths) == 1 or max_workers <= 1:
        partials = [_scan_one_block(p) for p in block_paths]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(block_paths))) as pool:
            partials = list(pool.map(_scan_one_block, block_paths))
    for part in partials:
        for pk, cnt in part.items():
            totals[pk] = totals.get(pk, 0) + cnt
    return totals


def _build_frozen_eval_exclusion_digests(  # noqa: PLR0912, PLR0914
    eval_dir: Path,
    tok: Tokenizer,
) -> tuple[set[bytes], set[bytes], set[bytes], int]:
    """Extract content, rendered-token, and long-prefix exclusion digests from frozen `eval/` artifacts."""
    byte_table = token_id_byte_table(tok)
    sys_prefix = _system_turn_prefix(tok)
    frozen_content: set[bytes] = set()
    frozen_tokens: set[bytes] = set()
    frozen_long_prefixes: set[bytes] = set()
    long_prefix_len = 0

    for split_name in ("dev.bin", "final.bin"):
        arr: NDArray[np.uint16] = np.fromfile(eval_dir / split_name, dtype="<u2")
        eod_idxs: list[int] = np.flatnonzero(np.equal(arr, EOD_ID)).tolist()
        for i in range(len(eod_idxs) - 1):
            lo = eod_idxs[i] + 1
            hi = eod_idxs[i + 1]
            if hi <= lo:
                continue
            body = arr[lo:hi]
            frozen_tokens.add(rendered_token_ids_digest(body))
            text = decode_token_ids_to_bytes(cast("list[int]", body.tolist()), byte_table).decode(
                "utf-8", errors="ignore"
            )
            if text:
                frozen_content.add(ExactDocDeduplicator.content_digest(text, preserve_code_format=False))
                frozen_content.add(ExactDocDeduplicator.content_digest(text, preserve_code_format=True))

    long_rows = cast(
        "list[dict[str, object]]",
        json.loads((eval_dir / "long_docs.json").read_text(encoding="utf-8")),
    )
    for row in long_rows:
        tids = cast("list[int]", row["token_ids"])
        if not tids:
            continue
        arr_l = np.asarray(tids, dtype="<u2")
        dig_l = rendered_token_ids_digest(arr_l)
        frozen_tokens.add(dig_l)
        frozen_long_prefixes.add(dig_l)
        long_prefix_len = len(tids)

    for cap_name in ("dev_capability.jsonl", "final_capability.jsonl"):
        for line in (eval_dir / cap_name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = cast("dict[str, object]", json.loads(line))
            body_ids = cast("list[int]", row["body_ids"])
            if body_ids:
                frozen_tokens.add(rendered_token_ids_digest(body_ids))
                if str(row.get("source", "")) == "magpie":
                    first_ex = _extract_first_exchange_body_ids(body_ids, system_turn_prefix=sys_prefix)
                    if first_ex is not None and first_ex.size > 0:
                        frozen_tokens.add(rendered_token_ids_digest(first_ex))
            pid = str(row.get("parent_id", ""))
            if len(pid) == 32 and all(ch in string.hexdigits for ch in pid):
                frozen_content.add(bytes.fromhex(pid))

    return frozen_content, frozen_tokens, frozen_long_prefixes, long_prefix_len


def _copy_file_verified(src: Path, dst: Path) -> str:
    """Copy one frozen artifact byte-for-byte and verify identical SHA-256."""
    src_sha = sha256_file(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or sha256_file(dst) != src_sha:
        _ = shutil.copy2(src, dst)
        if sha256_file(dst) != src_sha:
            raise RuntimeError(f"Copied artifact SHA-256 mismatch: {src} -> {dst}")
    return src_sha


def _copy_tree_verified(src_dir: Path, dst_dir: Path) -> dict[str, str]:
    """Copy a frozen artifact directory byte-for-byte and verify every file SHA-256."""
    if not src_dir.is_dir():
        raise RuntimeError(f"Missing parent artifact directory: {src_dir}")
    digests: dict[str, str] = {}
    for src_file in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        rel = src_file.relative_to(src_dir).as_posix()
        digests[rel] = _copy_file_verified(src_file, dst_dir / rel)
    if not digests:
        raise RuntimeError(f"Parent artifact directory is empty: {src_dir}")
    return digests


def build_cooldown_v2_stage3_jobs(  # noqa: PLR0914
    cfg: V5CorpusPreset,
    *,
    run_dir_rel: str,
    build_spec_sha256: str,
    stage3_upstream: Mapping[str, str],
    frozen_long_prefix_len: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Construct Cooldown V2 Stage 3 raw & capability ingestion jobs from `V5_COOLDOWN_V2_PPM`."""
    is_smoke = cfg.preset_name == "smoke_v5"
    file_order_seed = cfg.seed + _CD2_FILE_ORDER_SEED_OFFSET
    ext_max_doc_len = cfg.max_placeable_raw_label_len("extension", is_pg19=False) - 1

    raw_worker_counts = (
        {"fineweb": 1, "dclm": 1, "code": 1, "cosmopedia": 1, "finemath": 1}
        if is_smoke
        else {"fineweb": 10, "dclm": 5, "code": 10, "cosmopedia": 2, "finemath": 2}
    )

    def _ppm_toks(src_key: str, mult: float) -> int:
        return int(cfg.ext_targets * V5_COOLDOWN_V2_PPM[src_key] / 1_000_000 * mult)

    raw_jobs: list[dict[str, object]] = []
    for src, n_shards in raw_worker_counts.items():
        short_tgt = 0
        high_score_tgt = 0
        long_tgt = 0
        train_tgt = 0
        fim_short_tgt = 0
        fim_ext_tgt = 0
        fw_min_score = 0
        py_only_short = False
        cosmo_fmts: list[str] | None = None

        if src == "fineweb":
            short_tgt = max(50_000, _ppm_toks("fineweb", 1.35) // n_shards)
            high_score_tgt = int(short_tgt * 0.55)
            long_tgt = max(50_000, _ppm_toks("long_fineweb", 1.25) // n_shards)
            fw_min_score = 3
        elif src == "dclm":
            short_tgt = max(50_000, _ppm_toks("dclm", 1.35) // n_shards)
            long_tgt = max(50_000, _ppm_toks("long_dclm", 1.25) // n_shards)
        elif src == "code":
            short_tgt = max(50_000, _ppm_toks("code_ltr", 1.30) // n_shards)
            long_tgt = max(50_000, _ppm_toks("long_code", 1.25) // n_shards)
            psm_total = _ppm_toks("code_psm", 1.30)
            fim_short_tgt = max(2_000, int(psm_total * 0.20) // n_shards)
            fim_ext_tgt = max(8_000, int(psm_total * 0.80) // n_shards)
            py_only_short = True
        elif src == "cosmopedia":
            train_tgt = max(50_000, _ppm_toks("cosmopedia", 1.30) // n_shards)
            cosmo_fmts = sorted(_CD2_COSMOPEDIA_FORMATS)
        elif src == "finemath":
            train_tgt = max(50_000, _ppm_toks("finemath", 1.30) // n_shards)

        for s_idx in range(n_shards):
            job: dict[str, object] = {
                "run_dir_rel": run_dir_rel,
                "build_spec_sha256": build_spec_sha256,
                **dict(stage3_upstream),
                "cooldown_v2": True,
                "source": src,
                "shard_idx": s_idx,
                "num_shards": n_shards,
                "max_doc_len": ext_max_doc_len,
                "target_train_tokens": train_tgt,
                "target_short_train_tokens": short_tgt,
                "target_high_score_tokens": high_score_tgt,
                "target_long_train_tokens": long_tgt,
                "target_dev_tokens": 0,
                "target_final_tokens": 0,
                "target_long_docs": 0,
                "target_fim_main_tokens": fim_short_tgt,
                "target_fim_ext_tokens": fim_ext_tgt,
                "target_fim_long_tokens": 0,
                "target_fim_eval_docs": 0,
                "fineweb_min_int_score": fw_min_score,
                "python_only_short_code": py_only_short,
                "cosmopedia_formats": cosmo_fmts,
                "frozen_long_prefix_len": frozen_long_prefix_len,
                "long_eval_min_tokens": cfg.long_eval_tokens,
                "raw_holdout_bucket_size": cfg.raw_holdout_bucket_size,
                "cap_holdout_bucket_size": cfg.cap_holdout_bucket_size,
                "vocab_size": cfg.vocab_size,
                "seed": cfg.seed,
                "file_order_seed": file_order_seed,
            }
            raw_jobs.append(job)

    cap_sources = sorted(
        k for k in V5_COOLDOWN_V2_PPM if k in V5_SOURCE_CAPABILITY_CLASS and k != "code_psm"
    )
    cap_jobs: list[dict[str, object]] = []
    for src in cap_sources:
        n_cap_shards = (2 if is_smoke else 6) if src == "openthoughts" else 1
        ext_tgt = max(1, _ppm_toks(src, 1.40) // n_cap_shards)
        for s_idx in range(n_cap_shards):
            cap_jobs.append(
                {
                    "run_dir_rel": run_dir_rel,
                    "build_spec_sha256": build_spec_sha256,
                    **dict(stage3_upstream),
                    "cooldown_v2": True,
                    "max_cap_label_len": cfg.ext_seq_len,
                    "source": src,
                    "shard_idx": s_idx,
                    "num_shards": n_cap_shards,
                    "vocab_size": cfg.vocab_size,
                    "seed": cfg.seed,
                    "file_order_seed": file_order_seed,
                    "raw_holdout_bucket_size": cfg.raw_holdout_bucket_size,
                    "cap_holdout_bucket_size": cfg.cap_holdout_bucket_size,
                    "target_accepted_train": (40 // n_cap_shards) if is_smoke else 0,
                    "target_accepted_eval": 0,
                    "target_main_tokens": 0,
                    "target_ext_tokens": ext_tgt,
                    "target_long_ext_tokens": 0,
                    "require_all_quotas": False,
                    "local_tool_loop_count": cfg.local_tool_loop_count,
                }
            )
    return raw_jobs, cap_jobs


@app.function(
    image=_cpu_image,
    cpu=4.0,
    memory=16384,
    timeout=1800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage0_cd2_prepare_from_parent(  # noqa: PLR0914
    run_dir_rel: str,
    parent_build_rel: str,
    preset_name: str,
) -> dict[str, object]:
    """Verify parent `b01`, copy frozen artifacts byte-for-byte, and build frozen-eval exclusions."""
    _data_vol.reload()
    t0 = time.perf_counter()
    preset = build_v5_preset("smoke_v5" if preset_name == "smoke_v5" else "sota_v5_21b")
    parent_dir = Path(_REMOTE_DATA_MOUNT) / parent_build_rel
    out_dir = Path(_REMOTE_DATA_MOUNT) / run_dir_rel

    # 1. Verify parent release integrity before copying anything.
    parent_raw, fw_idx_path, parent_main_blocks_sha = _verify_cd2_parent_artifacts(parent_dir)
    parent_fw_sha = str(parent_raw["firewall_index_sha256"])
    parent_root = str(parent_raw["manifest_root_sha256"])
    tok_sha = str(parent_raw["tokenizer_sha256"])
    bt_sha = str(parent_raw["byte_table_sha256"])
    cd2_recipe_sha = cooldown_v2_recipe_sha256(preset, parent_root)
    build_spec: dict[str, object] = {
        "mode": "cooldown_v2",
        "cooldown_v2_version": V5_COOLDOWN_V2_VERSION,
        "preset": preset.preset_name,
        "run_dir_rel": run_dir_rel,
        "parent_build": parent_build_rel,
        "parent_manifest_root_sha256": parent_root,
        "parent_main_blocks_sha256": parent_main_blocks_sha,
        "recipe_sha256": cd2_recipe_sha,
        "benchmark_registry_sha256": benchmark_registry_sha256(),
        "ext_targets": preset.ext_targets,
        "vocab_size": preset.vocab_size,
    }
    spec_sha = stable_pack_digest(build_spec)

    # 2. Fast-path return if child release is already complete and verified.
    if (out_dir / "COMPLETE.json").is_file():
        spec_path = out_dir / "build_spec.json"
        if spec_path.is_file():
            existing = cast("dict[str, object]", json.loads(spec_path.read_text(encoding="utf-8")))
            if str(existing.get("build_spec_sha256", "")) != spec_sha:
                raise RuntimeError(
                    f"Completed child release {out_dir} belongs to build_spec_sha256="
                    + f"{existing.get('build_spec_sha256')!r}, refusing reuse for {spec_sha!r}"
                )
        m_exist = verify_corpus_manifest(
            out_dir,
            phase="extension",
            expected_tokenizer_sha256=tok_sha,
            verify_train=True,
            require_complete=True,
        )
        raw_m = cast("dict[str, object]", json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")))
        return {
            "already_complete": True,
            "manifest_root_sha256": m_exist.train.sha256,
            "parent_manifest_root_sha256": m_exist.parent_manifest_root_sha256,
            "recipe_sha256": str(raw_m["recipe_sha256"]),
            "tokenizer_sha256": tok_sha,
            "extension_tokens": raw_m["extension_tokens"],
        }

    _ = _verify_or_init_build_spec(out_dir, build_spec)

    # 3. Copy frozen artifacts byte-for-byte from parent into child dir.
    _ = _copy_file_verified(parent_dir / "tokenizer.json", out_dir / "tokenizer.json")
    _ = _copy_file_verified(parent_dir / "token_byte_lengths.bin", out_dir / "token_byte_lengths.bin")
    _ = _copy_tree_verified(parent_dir / "firewall_bin", out_dir / "firewall_bin")
    _ = _copy_file_verified(fw_idx_path, out_dir / "firewall_index.json")
    fit_shas: dict[str, str] = {}
    for fit_name in ("fit_content_digests.bin", "fit_group_digests.bin", "fit_rendered_digests.bin"):
        fit_src = parent_dir / fit_name
        if not fit_src.is_file():
            raise RuntimeError(f"Parent release missing required {fit_name}: {parent_dir}")
        fit_shas[fit_name] = _copy_file_verified(fit_src, out_dir / fit_name)
    _ = _copy_tree_verified(parent_dir / "eval", out_dir / "eval")

    # 4. Build and persist frozen-eval exclusion digest sets from copied `eval/` artifacts.
    tok = load_verified_tokenizer(
        out_dir / "tokenizer.json",
        expected_sha256=tok_sha,
        expected_vocab_size=preset.vocab_size,
        expected_eod_id=EOD_ID,
        expected_special_tokens=V5_SPECIAL_TOKENS,
    )
    frozen_content, frozen_tokens, frozen_long_prefixes, long_prefix_len = _build_frozen_eval_exclusion_digests(
        out_dir / "eval", tok
    )
    fc_sha = write_digest_set(out_dir / "frozen_eval_content_digests.bin", frozen_content)
    ft_sha = write_digest_set(out_dir / "frozen_eval_token_digests.bin", frozen_tokens)
    fl_sha = write_digest_set(out_dir / "frozen_eval_long_prefix_digests.bin", frozen_long_prefixes)

    parent_eval_fields = {
        k: parent_raw[k]
        for k in (
            "dev_stats",
            "final_stats",
            "dev_realized_labels_by_source",
            "final_realized_labels_by_source",
            "dev_capability_panel",
            "final_capability_panel",
            "pg19_eval_panel",
            "long_eval_docs",
            "long_docs_sha256",
            "raw_eval_ppm",
        )
        if k in parent_raw
    }
    stage3_upstream = {
        "tokenizer_sha256": tok_sha,
        "byte_table_sha256": bt_sha,
        "firewall_index_sha256": parent_fw_sha,
        "fit_content_digests_sha256": fit_shas["fit_content_digests.bin"],
        "fit_group_digests_sha256": fit_shas["fit_group_digests.bin"],
        "fit_rendered_digests_sha256": fit_shas["fit_rendered_digests.bin"],
        "frozen_eval_content_digests_sha256": fc_sha,
        "frozen_eval_token_digests_sha256": ft_sha,
        "frozen_eval_long_prefix_digests_sha256": fl_sha,
    }
    _data_vol.commit()
    return {
        "already_complete": False,
        "parent_manifest_root_sha256": parent_root,
        "parent_main_blocks_sha256": parent_main_blocks_sha,
        "recipe_sha256": cd2_recipe_sha,
        "build_spec": build_spec,
        "build_spec_sha256": spec_sha,
        "tokenizer_sha256": tok_sha,
        "byte_table_sha256": bt_sha,
        "firewall_index_sha256": parent_fw_sha,
        "stage3_upstream": stage3_upstream,
        "frozen_long_prefix_len": long_prefix_len,
        "frozen_eval_exclusion_counts": {
            "content_digests": len(frozen_content),
            "token_digests": len(frozen_tokens),
            "long_prefix_digests": len(frozen_long_prefixes),
            "long_prefix_len": long_prefix_len,
        },
        "parent_eval_fields": parent_eval_fields,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.function(
    image=_cpu_image,
    cpu=16.0,
    memory=65536,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={_REMOTE_DATA_MOUNT: _data_vol},
)
def stage4_pack_cooldown_v2(  # noqa: PLR0912, PLR0914, PLR0915
    run_dir_rel: str,
    preset_name: str,
    prep: dict[str, object],
    expected_raw_jobs: list[dict[str, object]],
    expected_cap_jobs: list[dict[str, object]],
) -> dict[str, object]:
    """Run extension-only Cooldown V2 census, packing, tail verification, and certified publish."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(_REMOTE_DATA_MOUNT) / run_dir_rel
    preset = build_v5_preset("smoke_v5" if preset_name == "smoke_v5" else "sota_v5_21b")
    is_smoke = preset.preset_name == "smoke_v5"
    build_spec = cast("dict[str, object]", prep["build_spec"])
    spec_sha = _verify_or_init_build_spec(out_dir, build_spec)
    tok_sha = str(prep["tokenizer_sha256"])
    bt_sha = str(prep["byte_table_sha256"])
    fw_sha = str(prep["firewall_index_sha256"])
    parent_root = str(prep["parent_manifest_root_sha256"])
    parent_main_blocks_sha = str(prep["parent_main_blocks_sha256"])
    cd2_recipe_sha = str(prep["recipe_sha256"])

    if (out_dir / "COMPLETE.json").is_file():
        m_exist = verify_corpus_manifest(
            out_dir,
            phase="extension",
            expected_tokenizer_sha256=tok_sha,
            verify_train=False,
            require_complete=True,
        )
        raw_m = cast("dict[str, object]", json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")))
        return {
            "manifest_root_sha256": m_exist.train.sha256,
            "parent_manifest_root_sha256": m_exist.parent_manifest_root_sha256,
            "recipe_sha256": str(raw_m["recipe_sha256"]),
            "tokenizer_sha256": tok_sha,
            "extension_tokens": raw_m["extension_tokens"],
            "already_complete": True,
        }

    # 1. Re-validate all Stage 3 shard receipts.
    raw_root = out_dir / "staging" / "raw"
    cap_root = out_dir / "staging" / "capability"
    stage3_upstream = cast("Mapping[str, object]", prep["stage3_upstream"])
    base_upstream = _upstream_hashes_from(stage3_upstream)
    expected_raw_by_src: dict[str, list[Path]] = {}
    expected_cap_by_src: dict[str, list[Path]] = {}
    for j in expected_raw_jobs:
        s_name = str(j["source"])
        s_idx = int(cast("int", j["shard_idx"]))
        sdir = raw_root / s_name / f"shard_{s_idx:03d}"
        valid_rec = load_valid_stage_receipt(
            sdir / "done.json",
            expected_build_spec_sha256=spec_sha,
            base_dir=sdir,
            expected_upstream_hashes={**base_upstream, "job_sha256": stable_pack_digest(j)},
            expected_output_keys=_STAGE3_RAW_EXPECTED_OUTPUTS,
        )
        if valid_rec is None or valid_rec.get("required_quotas_met") is not True:
            raise RuntimeError(f"Missing, stale, or underfilled Stage 3 raw shard receipt: {sdir}")
        expected_raw_by_src.setdefault(s_name, []).append(sdir)
    for j in expected_cap_jobs:
        s_name = str(j["source"])
        s_idx = int(cast("int", j.get("shard_idx", 0)))
        sdir = cap_root / s_name / f"shard_{s_idx:03d}"
        valid_rec = load_valid_stage_receipt(
            sdir / "done.json",
            expected_build_spec_sha256=spec_sha,
            base_dir=sdir,
            expected_upstream_hashes={**base_upstream, "job_sha256": stable_pack_digest(j)},
            expected_output_keys=_STAGE3_CAP_EXPECTED_OUTPUTS,
        )
        if valid_rec is None or valid_rec.get("required_quotas_met") is not True:
            raise RuntimeError(f"Missing, stale, or underfilled Stage 3 capability shard receipt: {sdir}")
        expected_cap_by_src.setdefault(s_name, []).append(sdir)

    def _raw_dirs(src: str) -> list[Path]:
        return sorted(expected_raw_by_src.get(src, []))

    def _cap_dirs(src: str) -> list[Path]:
        return sorted(expected_cap_by_src.get(src, []))

    all_staged_dirs: list[Path] = []
    for src in ("fineweb", "dclm", "cosmopedia", "finemath", "code"):
        all_staged_dirs.extend(_raw_dirs(src))
    cd2_cap_sources = sorted(k for k in V5_COOLDOWN_V2_PPM if k in V5_SOURCE_CAPABILITY_CLASS)
    for src in cd2_cap_sources:
        if src != "code_psm":
            all_staged_dirs.extend(_cap_dirs(src))

    # 2. Load frozen-eval exclusions and held-out quarantine digests.
    held = collect_held_out_summary(all_staged_dirs)
    frozen_content = load_digest_set(out_dir / "frozen_eval_content_digests.bin")
    frozen_tokens = load_digest_set(out_dir / "frozen_eval_token_digests.bin")
    blocked_content = set(held.held_content) | frozen_content
    blocked_groups = set(held.held_groups)
    blocked_rendered = set(held.held_rendered) | frozen_tokens

    # Persist V2 held-out quarantine sets alongside the child release (Codex §8.3).
    _ = write_digest_set(out_dir / "cd2_quarantine_held_content.bin", held.held_content)
    _ = write_digest_set(out_dir / "cd2_quarantine_held_groups.bin", held.held_groups)
    _ = write_digest_set(out_dir / "cd2_quarantine_held_rendered.bin", held.held_rendered)

    # 3. Load 2K atomic capability pools (rejecting any frozen-eval token digest or Magpie first-exchange match).
    tok = load_verified_tokenizer(
        out_dir / "tokenizer.json",
        expected_sha256=tok_sha,
        expected_vocab_size=preset.vocab_size,
        expected_eod_id=EOD_ID,
        expected_special_tokens=V5_SPECIAL_TOKENS,
    )
    sys_turn_prefix = _system_turn_prefix(tok)
    ext_atomic: dict[str, list[PackableRecord]] = {}
    for cap_src in cd2_cap_sources:
        if cap_src == "code_psm":
            sdirs = _raw_dirs("code")
            want_k: str | None = "fim_psm"
            m_min = 128
        else:
            sdirs = _cap_dirs(cap_src)
            want_k = None
            m_min = 2
        recs: list[PackableRecord] = []
        for cand in iter_staged_candidates(
            sdirs,
            cap_src,
            blocked_content=blocked_content,
            blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered,
            want_split="train",
            want_kind=want_k,
            min_label_len=m_min,
            max_label_len=preset.ext_seq_len,
            atomic=True,
        ):
            if rendered_token_ids_digest(cand.record.body_ids) in frozen_tokens:
                continue
            if cap_src == "magpie":
                first_ex = _extract_first_exchange_body_ids(
                    cand.record.body_ids, system_turn_prefix=sys_turn_prefix
                )
                if first_ex is not None and rendered_token_ids_digest(first_ex) in frozen_tokens:
                    continue
            blocked_content.add(cand.content_digest)
            if cand.rendered_digest is not None:
                blocked_rendered.add(cand.rendered_digest)
            recs.append(cand.record)
        ext_atomic[cap_src] = recs

    # 3b. Reconstruct historical exposure ledger from parent `main/` binaries (`P1-1`).
    t_hist = time.perf_counter()
    parent_dir = Path(_REMOTE_DATA_MOUNT) / str(build_spec["parent_build"])
    fim_main_aliases = load_cd2_fim_main_aliases(_raw_dirs("code"))
    historical_parent_uses = reconstruct_parent_main_exposures(
        parent_dir,
        ext_atomic,
        expected_main_blocks_sha256=parent_main_blocks_sha,
        system_turn_prefix=sys_turn_prefix,
        extra_parent_spans=fim_main_aliases,
    )
    historical_seen_parents: set[tuple[str, str]] = {
        k for k, v in historical_parent_uses.items() if v > 0
    }
    hist_parents_by_src: dict[str, int] = {}
    hist_exposures_by_src: dict[str, int] = {}
    for (h_src, _h_pid), h_cnt in historical_parent_uses.items():
        if h_cnt > 0:
            hist_parents_by_src[h_src] = hist_parents_by_src.get(h_src, 0) + 1
            hist_exposures_by_src[h_src] = hist_exposures_by_src.get(h_src, 0) + h_cnt
    _ = sys.stdout.write(
        "[stage4_cd2] reconstructed historical main exposures: "
        + f"{len(historical_seen_parents):,} parents ({sum(hist_exposures_by_src.values()):,} exposures) "
        + f"in {time.perf_counter() - t_hist:.1f}s\n"
    )
    _ = sys.stdout.flush()

    # 4. Extension-only census & feasible quota planning for `V5_COOLDOWN_V2_PPM`.
    ext_req = allocate_integer_quotas(preset.ext_targets, V5_COOLDOWN_V2_PPM)
    ext_u_blk = min(preset.phase_updates_per_block("extension"), preset.ext_updates)
    ext_streams = preset.phase_streams("extension")
    ext_max_raw = preset.max_placeable_raw_label_len("extension", is_pg19=False)
    parent_uses: dict[tuple[str, str], int] = dict(historical_parent_uses)
    ext_atomic_cap = compute_v5_phase_atomic_capacity(
        preset, "extension", ext_req, ext_atomic, parent_uses
    )
    ext_c_seen: set[bytes] = set()
    ext_g_seen: set[bytes] = set()
    ext_long_supply = {
        "long_fineweb": census_staged_predicate(
            _raw_dirs("fineweb"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen,
            dedup_group=True, min_label_len=4_097, max_label_len=ext_max_raw,
        )[0],
        "long_dclm": census_staged_predicate(
            _raw_dirs("dclm"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen,
            dedup_group=True, min_label_len=4_097, max_label_len=ext_max_raw,
        )[0],
        "long_code": census_staged_predicate(
            _raw_dirs("code"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen,
            min_label_len=4_097, max_label_len=ext_max_raw,
        )[0],
    }
    ext_short_supply = {
        "fineweb": census_staged_predicate(
            _raw_dirs("fineweb"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen,
            dedup_group=True, min_label_len=513, max_label_len=min(4_096, ext_max_raw),
        )[0],
        "dclm": census_staged_predicate(
            _raw_dirs("dclm"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen,
            dedup_group=True, min_label_len=513, max_label_len=min(4_096, ext_max_raw),
        )[0],
        "cosmopedia": census_staged_predicate(
            _raw_dirs("cosmopedia"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen,
            dedup_group=True, min_label_len=65, max_label_len=ext_max_raw,
        )[0],
        "finemath": census_staged_predicate(
            _raw_dirs("finemath"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen, seen_groups_out=ext_g_seen,
            dedup_group=True, min_label_len=65, max_label_len=ext_max_raw,
        )[0],
        "code_ltr": census_staged_predicate(
            _raw_dirs("code"), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, seen_out=ext_c_seen,
            min_label_len=65, max_label_len=min(4_096, ext_max_raw),
        )[0],
    }

    filler_sources = {k: _raw_dirs(k) for k in ("fineweb", "dclm", "cosmopedia", "finemath")}
    web_dedup_sources = frozenset({"fineweb", "dclm", "cosmopedia", "finemath"})
    elig_filler_by_src: dict[str, int] = {}
    avail_for_filler: dict[str, int] = {}
    for src in ("fineweb", "dclm", "cosmopedia", "finemath"):
        elig_filler_by_src[src], _ = census_staged_predicate(
            _raw_dirs(src), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, dedup_group=True,
            min_label_len=65, max_label_len=min(preset.ext_seq_len, 1024),
        )
        avail_for_filler[src], _ = census_staged_predicate(
            _raw_dirs(src), blocked_content=blocked_content, blocked_groups=blocked_groups,
            blocked_rendered=blocked_rendered, dedup_group=True,
            min_label_len=65, max_label_len=min(4_096, ext_max_raw),
        )
    ext_filler_caps = compute_v5_surplus_filler_caps(
        preset, "extension", avail_for_filler, ext_req, elig_filler_by_src
    )
    eligible_atomic = {
        src: [r for r in recs if historical_parent_uses.get((src, r.parent_id), 0) < max_cluster_uses(src)]
        for src, recs in ext_atomic.items()
    }
    loop_pools = {
        src: [r for r in recs if r.kind == "tool_loop"]
        for src, recs in eligible_atomic.items()
        if any(r.kind == "tool_loop" for r in recs)
    }
    max_uses_map = {s: max_cluster_uses(s) for s in ext_atomic}
    loop_cap = compute_schedulable_atomic_capacity(
        loop_pools,
        total_updates=preset.ext_updates,
        streams=ext_streams,
        updates_per_block=ext_u_blk,
        seq_len=preset.ext_seq_len,
        max_uses_by_source=max_uses_map,
        global_parent_uses=parent_uses,
        seed=preset.seed,
    )
    loop_min = {src: min(r.label_len for r in recs) for src, recs in loop_pools.items() if recs}
    min_rec_lens = {src: min(r.label_len for r in recs) for src, recs in eligible_atomic.items() if recs}
    cap_source_set = frozenset(V5_SOURCE_CAPABILITY_CLASS)
    ext_plan = plan_feasible_phase_quotas(
        "extension",
        preset.ext_targets,
        V5_COOLDOWN_V2_PPM,
        {
            **ext_long_supply,
            **{k: max(0, ext_short_supply[k] - ext_filler_caps.get(k, 0)) for k in ext_short_supply},
            **ext_atomic_cap,
        },
        min_class_fulfillment=0.50 if is_smoke else 0.80,
        closed_tool_loop_supply_by_source=loop_cap,
        min_record_len_by_source=min_rec_lens,
        pre_multiplied_sources=cap_source_set,
        min_closed_tool_loop_len_by_source=loop_min,
    )

    # 5. Pack extension blocks.
    byte_lengths = np.frombuffer((out_dir / "token_byte_lengths.bin").read_bytes(), dtype="<u2")
    filler_grp_map: dict[str, bytes] = {}
    filler_pool, _ = build_non_destructive_filler_pool(
        filler_sources,
        blocked_content=blocked_content,
        blocked_groups=blocked_groups,
        blocked_rendered=blocked_rendered,
        min_label_len=65,
        max_label_len=min(preset.ext_seq_len, 1024),
        per_len_cap=16 if is_smoke else 120,
        max_labels_by_source=ext_filler_caps,
        dedup_group_sources=web_dedup_sources,
        group_by_parent_id_out=filler_grp_map,
    )
    atomic_budgets = {s: int(ext_plan.feasible_targets.get(s, 0)) for s in ext_atomic}
    full_schedule, sched_rep = schedule_atomic_updates_with_report(
        ext_atomic,
        total_updates=preset.ext_updates,
        streams=ext_streams,
        updates_per_block=ext_u_blk,
        seq_len=preset.ext_seq_len,
        budget_by_source=atomic_budgets,
        max_uses_by_source=max_uses_map,
        global_parent_uses=parent_uses,
        seed=preset.seed,
    )
    rec_meta: dict[int, tuple[bytes, bytes, bool]] = {}
    res_c: set[bytes] = set()
    res_g: set[bytes] = set()
    raw_iters: dict[str, Iterator[PackableRecord]] = {
        "long_fineweb": iter_staged_uncommitted(
            _raw_dirs("fineweb"), "long_fineweb", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=4_097, max_label_len=ext_max_raw, dedup_group_on_commit=True,
        ),
        "long_dclm": iter_staged_uncommitted(
            _raw_dirs("dclm"), "long_dclm", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=4_097, max_label_len=ext_max_raw, dedup_group_on_commit=True,
        ),
        "long_code": iter_staged_uncommitted(
            _raw_dirs("code"), "long_code", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=4_097, max_label_len=ext_max_raw,
        ),
        "fineweb": iter_staged_uncommitted(
            _raw_dirs("fineweb"), "fineweb", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=513, max_label_len=min(4_096, ext_max_raw), dedup_group_on_commit=True,
        ),
        "dclm": iter_staged_uncommitted(
            _raw_dirs("dclm"), "dclm", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=513, max_label_len=min(4_096, ext_max_raw), dedup_group_on_commit=True,
        ),
        "cosmopedia": iter_staged_uncommitted(
            _raw_dirs("cosmopedia"), "cosmopedia", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=65, max_label_len=ext_max_raw, dedup_group_on_commit=True,
        ),
        "finemath": iter_staged_uncommitted(
            _raw_dirs("finemath"), "finemath", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=65, max_label_len=ext_max_raw, dedup_group_on_commit=True,
        ),
        "code_ltr": iter_staged_uncommitted(
            _raw_dirs("code"), "code_ltr", blocked_content=blocked_content,
            blocked_groups=blocked_groups, blocked_rendered=blocked_rendered,
            record_meta_out=rec_meta, reserved_content=res_c, reserved_groups=res_g,
            min_label_len=65, max_label_len=min(4_096, ext_max_raw),
        ),
    }
    raw_quotas = {k: ext_plan.feasible_targets[k] for k in raw_iters if ext_plan.feasible_targets.get(k, 0) > 0}
    mixer = ProportionalRawMixer(raw_quotas, raw_iters, allow_exhaustion_tolerance=0.05)

    def _on_commit(rec: PackableRecord) -> None:
        mixer.record_committed(rec)
        commit_staged_record(
            rec, rec_meta, blocked_content, blocked_groups, reserved_content=res_c, reserved_groups=res_g
        )

    pending_raw: deque[PackableRecord] = deque()
    seen_atomic_parents: set[tuple[str, str]] = set(historical_seen_parents)
    ext_blocks: list[PackedBlockResult] = []
    all_placements: list[AtomicPlacement] = []
    prev_sha: str | None = None
    rem_updates = preset.ext_updates
    total_blocks = preset.phase_num_blocks("extension")
    block_id = 0
    u_offset = 0
    while rem_updates > 0:
        t_blk = time.perf_counter()
        u_this = min(ext_u_blk, rem_updates)
        block_atomic = {
            u - u_offset: recs
            for u, recs in full_schedule.items()
            if u_offset <= u < u_offset + u_this
        }
        res = pack_v5_block(
            root_dir=out_dir,
            subdir="extension",
            block_id=block_id,
            updates=u_this,
            streams=ext_streams,
            seq_len=preset.ext_seq_len,
            atomic_by_update=block_atomic,
            raw_stream=mixer,
            filler_records=filler_pool,
            byte_lengths=byte_lengths,
            tokenizer_sha256=tok_sha,
            byte_table_sha256=bt_sha,
            source_revision=cd2_recipe_sha,
            provenance=f"v5_{preset.preset_name}_cooldown_v2_extension",
            deduplication="global_cluster_dedup+mmap_firewall_v1+frozen_eval_excl",
            previous_manifest_sha256=prev_sha,
            eod_id=EOD_ID,
            pending_raw=pending_raw,
            on_commit=_on_commit,
            seen_atomic_parents=seen_atomic_parents,
        )
        prev_sha = res.record.manifest_sha256()
        ext_blocks.append(res)
        all_placements.extend(res.placements)
        rem_updates -= u_this
        u_offset += u_this
        block_id += 1
        _ = sys.stdout.write(
            f"[stage4_cd2] extension block {block_id}/{total_blocks} "
            + f"({time.perf_counter() - t_blk:.1f}s, rss={_peak_rss_mib():.0f}MiB)\n"
        )
        _ = sys.stdout.flush()

    for unconsumed in pending_raw:
        mixer.release_unconsumed(unconsumed)
        release_uncommitted_record(unconsumed, rec_meta, res_c, res_g)
    pending_raw.clear()
    res_c.clear()
    res_g.clear()
    mixer.verify_final_exhaustion()
    for it in raw_iters.values():
        close_fn = getattr(it, "close", None)
        if callable(close_fn):
            _ = close_fn()
    _ = release_unused_filler(
        filler_pool, blocked_content, blocked_groups=blocked_groups, group_by_parent_id=filler_grp_map
    )

    # 6. Certify packed phase composition, reader-order prefixes, reasoning tail, and exposures.
    ext_blocks_sha = write_v5_blocks_manifest(out_dir, "extension", ext_blocks)
    actual_by_src: dict[str, int] = {}
    for b in ext_blocks:
        for k, v in b.targets_by_source.items():
            actual_by_src[k] = actual_by_src.get(k, 0) + v
    ext_comp = verify_packed_phase_composition(
        ext_plan,
        actual_by_src,
        all_placements,
        min_class_fulfillment=0.50 if is_smoke else 0.80,
        min_long_raw_fulfillment=0.80,
        max_raw_abs_share_drift=0.05 if is_smoke else 0.03,
        allowed_filler_sources=web_dedup_sources,
    )
    all_u_targets = [u_map for b in ext_blocks for u_map in b.targets_by_source_by_update]
    ext_u_comp_sha = write_v5_update_composition(out_dir, "extension", all_u_targets)
    prefix_cps = (
        ([preset.ext_updates] if preset.ext_updates <= ext_u_blk else sorted({ext_u_blk, preset.ext_updates}))
        if is_smoke
        else [500, 4_000, 10_800, 24_000, preset.ext_updates]
    )
    ext_comp["prefix_report"] = verify_reader_order_prefix_composition(
        ext_plan,
        all_u_targets,
        prefix_update_checkpoints=prefix_cps,
        max_raw_abs_share_drift=0.08 if is_smoke else 0.05,
        max_cap_abs_share_drift=0.08 if is_smoke else 0.05,
    )
    ext_comp["schedule_report"] = asdict(sched_rep)
    ext_comp["filler_committed_by_source"] = dict(mixer.filler_committed_by_source)
    blocks_meta: list[dict[str, object]] = [
        {
            "block_id": b.record.block_id,
            "scored_targets": b.scored_targets,
            "targets_by_source": b.targets_by_source,
        }
        for b in ext_blocks
    ]
    tail_check = verify_cooldown_v2_tail_composition(
        blocks_meta,
        update_targets_by_source=all_u_targets,
    )
    global_max_exposures = verify_global_parent_exposures(
        {"extension": all_placements},
        prior_parent_uses=historical_parent_uses,
    )

    ext_uses_by_src: dict[str, dict[str, int]] = {}
    for pl in all_placements:
        src_map = ext_uses_by_src.setdefault(pl.source, {})
        src_map[pl.parent_id] = src_map.get(pl.parent_id, 0) + 1
    parent_exposure_ledger_sha = atomic_write_json(
        out_dir / "parent_exposure_ledger.json",
        {
            "schema": "v5_parent_exposure_ledger_v1",
            "cooldown_v2_version": V5_COOLDOWN_V2_VERSION,
            "parent_manifest_root_sha256": parent_root,
            "parent_main_blocks_sha256": parent_main_blocks_sha,
            "historical_main_summary": {
                "matched_parents_by_source": dict(sorted(hist_parents_by_src.items())),
                "matched_exposures_by_source": dict(sorted(hist_exposures_by_src.items())),
                "total_matched_parents": len(historical_seen_parents),
                "total_matched_exposures": sum(hist_exposures_by_src.values()),
            },
            "extension_summary": {
                "placed_parents_by_source": {
                    src: len(pid_map) for src, pid_map in sorted(ext_uses_by_src.items())
                },
                "placed_exposures_by_source": {
                    src: sum(pid_map.values()) for src, pid_map in sorted(ext_uses_by_src.items())
                },
                "max_global_exposures_by_source": global_max_exposures,
            },
            "selected_extension_parents": {
                src: {
                    pid: {
                        "main_uses": historical_parent_uses.get((src, pid), 0),
                        "extension_uses": ext_cnt,
                        "total_uses": historical_parent_uses.get((src, pid), 0) + ext_cnt,
                    }
                    for pid, ext_cnt in sorted(pid_map.items())
                }
                for src, pid_map in sorted(ext_uses_by_src.items())
            },
        },
        indent=0,
    )

    census_sha = atomic_write_json(
        out_dir / "census.json",
        {
            "cooldown_v2_version": V5_COOLDOWN_V2_VERSION,
            "parent_manifest_root_sha256": parent_root,
            "parent_exposure_ledger_sha256": parent_exposure_ledger_sha,
            "historical_main_matched_parents_by_source": dict(sorted(hist_parents_by_src.items())),
            "ext_plan": asdict(ext_plan),
            "cooldown_v2_tail": tail_check,
        },
    )

    parent_eval_fields = cast("dict[str, object]", prep["parent_eval_fields"])
    manifest_fields: dict[str, object] = {
        "schema": "sota_v5",
        "preset_name": preset.preset_name,
        "cooldown_v2_version": V5_COOLDOWN_V2_VERSION,
        "parent_manifest_root_sha256": parent_root,
        "parent_main_blocks_sha256": parent_main_blocks_sha,
        "recipe_sha256": cd2_recipe_sha,
        "benchmark_registry_sha256": benchmark_registry_sha256(),
        "formatter_version": FORMATTER_VERSION,
        "seed": preset.seed,
        "vocab_size": preset.vocab_size,
        "eod_token_id": EOD_ID,
        "tokenizer_sha256": tok_sha,
        "byte_table_sha256": bt_sha,
        "firewall_index_sha256": fw_sha,
        "census_sha256": census_sha,
        "parent_exposure_ledger_sha256": parent_exposure_ledger_sha,
        "extension_blocks_sha256": ext_blocks_sha,
        "extension_update_composition_sha256": ext_u_comp_sha,
        "extension_tokens": sum(b.scored_targets for b in ext_blocks),
        "extension_stored_ids": sum(b.stored_ids for b in ext_blocks),
        "extension_replay_tokens": sum(b.replay_targets for b in ext_blocks),
        "extension_utf8_bytes": sum(b.record.utf8_bytes for b in ext_blocks),
        "extension_shards": len(ext_blocks),
        "extension_tokens_by_source": actual_by_src,
        "frozen_eval_exclusion_counts": prep["frozen_eval_exclusion_counts"],
        "composition_checks": {
            "extension": ext_comp,
            "cooldown_v2_tail": tail_check,
        },
        **parent_eval_fields,
    }

    # 7. Write manifest WITHOUT COMPLETE.json, commit + reload, verify extension binaries,
    #    then publish COMPLETE.json LAST and remove staging/.
    root_sha, _ = write_v5_root_manifest(out_dir, manifest_fields, write_complete_marker=False)
    if root_sha == parent_root:
        raise RuntimeError("Cooldown V2 child manifest_root_sha256 collided with parent root")
    _data_vol.commit()
    _data_vol.reload()

    verified_child = verify_corpus_manifest(
        out_dir,
        phase="extension",
        expected_tokenizer_sha256=tok_sha,
        verify_train=True,
        require_complete=False,
    )
    if verified_child.parent_manifest_root_sha256 != parent_root:
        raise RuntimeError(
            f"Verified child parent_manifest_root_sha256={verified_child.parent_manifest_root_sha256!r} "
            + f"!= expected {parent_root!r}"
        )

    _ = write_v5_complete_marker(out_dir, manifest_fields, root_sha)
    shutil.rmtree(out_dir / "staging", ignore_errors=True)
    _data_vol.commit()

    return {
        "manifest_root_sha256": root_sha,
        "parent_manifest_root_sha256": parent_root,
        "recipe_sha256": cd2_recipe_sha,
        "tokenizer_sha256": tok_sha,
        "extension_tokens": manifest_fields["extension_tokens"],
        "extension_replay_tokens": manifest_fields["extension_replay_tokens"],
        "cooldown_v2_tail": tail_check,
        "peak_rss_mib": _peak_rss_mib(),
        "stage4_elapsed_s": round(time.perf_counter() - t0, 2),
    }


@app.local_entrypoint()
def main(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    *,
    preset: str = "smoke_v5",
    run_name: str = "",
    build_id: str = "b01",
    dry_run: bool = False,
    cooldown_v2: bool = False,
    parent_build: str = "",
) -> None:
    """Build an immutable Corpus v5 release under `scaling_v5/<run_name>/<build_id>/`."""
    if preset not in {"smoke_v5", "sota_v5_21b"}:
        raise ValueError(f"Unsupported preset {preset!r}; expected 'smoke_v5' or 'sota_v5_21b'")
    p_typed: Literal["smoke_v5", "sota_v5_21b"] = "smoke_v5" if preset == "smoke_v5" else "sota_v5_21b"
    cfg = build_v5_preset(p_typed)
    name = run_name or cfg.preset_name
    if "scaling_v4" in name or ".." in name or "/" in name or "/" in build_id or ".." in build_id:
        raise ValueError("Invalid run_name or build_id (scaling_v4 paths are forbidden on v5 builds)")
    run_dir_rel = f"scaling_v5/{name}/{build_id}"

    if cooldown_v2:
        parent_rel = parent_build.strip("/")
        if not parent_rel or ".." in parent_rel or "scaling_v4" in parent_rel:
            raise ValueError("--cooldown-v2 requires a valid --parent-build (e.g. 'scaling_v5/sota_v5_21b/b01')")
        if parent_rel == run_dir_rel:
            raise ValueError(f"Child build {run_dir_rel!r} must not overwrite parent_build {parent_rel!r}")
        if dry_run:
            dry_raw, dry_cap = build_cooldown_v2_stage3_jobs(
                cfg,
                run_dir_rel=run_dir_rel,
                build_spec_sha256="dry_run",
                stage3_upstream={},
                frozen_long_prefix_len=cfg.long_eval_tokens,
            )
            dry_plan = {
                "mode": "cooldown_v2",
                "cooldown_v2_version": V5_COOLDOWN_V2_VERSION,
                "preset": cfg.preset_name,
                "run_dir_rel": run_dir_rel,
                "parent_build": parent_rel,
                "ext_updates": cfg.ext_updates,
                "ext_targets": cfg.ext_targets,
                "file_order_seed": cfg.seed + _CD2_FILE_ORDER_SEED_OFFSET,
                "holdout_routing_seed": cfg.seed,
                "raw_workers": len(dry_raw),
                "cap_workers": len(dry_cap),
                "cooldown_v2_ppm": V5_COOLDOWN_V2_PPM,
            }
            _ = sys.stdout.write(f"[modal_build_v5_cd2] plan={json.dumps(dry_plan)}\n")
            return

        prep = stage0_cd2_prepare_from_parent.remote(run_dir_rel, parent_rel, cfg.preset_name)
        if prep.get("already_complete"):
            _ = sys.stdout.write(f"[modal_build_v5_cd2] ALREADY_COMPLETE {json.dumps(prep)}\n")
            return
        _ = sys.stdout.write(
            f"[modal_build_v5_cd2] stage0 parent={str(prep['parent_manifest_root_sha256'])[:16]} "
            + f"recipe={str(prep['recipe_sha256'])[:16]} "
            + f"exclusions={json.dumps(prep['frozen_eval_exclusion_counts'])}\n"
        )
        cd2_raw_jobs, cd2_cap_jobs = build_cooldown_v2_stage3_jobs(
            cfg,
            run_dir_rel=run_dir_rel,
            build_spec_sha256=str(prep["build_spec_sha256"]),
            stage3_upstream=cast("Mapping[str, str]", prep["stage3_upstream"]),
            frozen_long_prefix_len=int(cast("int", prep["frozen_long_prefix_len"])),
        )
        raw_handles_cd2 = [stage3_ingest_raw_shard.spawn(j) for j in cd2_raw_jobs]
        cap_handles_cd2 = [stage3_ingest_capability_source.spawn(j) for j in cd2_cap_jobs]
        raw_reps_cd2 = [h.get() for h in raw_handles_cd2]
        cap_reps_cd2 = [h.get() for h in cap_handles_cd2]
        _ = sys.stdout.write(
            f"[modal_build_v5_cd2] stage3 complete: {len(raw_reps_cd2)} raw shards, {len(cap_reps_cd2)} cap shards\n"
        )
        cd2_summary = stage4_pack_cooldown_v2.remote(
            run_dir_rel, cfg.preset_name, prep, cd2_raw_jobs, cd2_cap_jobs
        )
        _ = sys.stdout.write(f"[modal_build_v5_cd2] DONE {json.dumps(cd2_summary)}\n")
        return

    if parent_build:
        raise ValueError("--parent-build is only valid with --cooldown-v2")
    build_spec: dict[str, object] = {
        "preset": cfg.preset_name,
        "run_dir_rel": run_dir_rel,
        "recipe_sha256": cfg.recipe_sha256(),
        "benchmark_registry_sha256": benchmark_registry_sha256(),
        "main_targets": cfg.main_targets,
        "ext_targets": cfg.ext_targets,
        "long_ext_targets": cfg.long_ext_targets,
        "vocab_size": cfg.vocab_size,
    }
    spec_sha = stable_pack_digest(build_spec)
    _ = sys.stdout.write(f"[modal_build_v5] plan={json.dumps({**build_spec, 'build_spec_sha256': spec_sha})}\n")
    if dry_run:
        return

    # 0. Check & verify any existing completed release BEFORE launching Stage 1-3 (`P1-A`).
    already_done = stage0_check_existing_complete.remote(run_dir_rel, cfg.preset_name, build_spec)
    if already_done is not None:
        _ = sys.stdout.write(f"[modal_build_v5] ALREADY_COMPLETE {json.dumps(already_done)}\n")
        return

    fw_rep = stage1_build_firewall.remote(run_dir_rel, build_spec, 13)
    fw_idx_sha = str(fw_rep["firewall_index_sha256"])
    _ = sys.stdout.write(f"[modal_build_v5] stage1 firewall={fw_idx_sha[:16]}\n")

    tok_rep = stage2_fit_tokenizer.remote(run_dir_rel, cfg.preset_name, build_spec, fw_idx_sha)
    _ = sys.stdout.write(f"[modal_build_v5] stage2 tokenizer={str(tok_rep['tokenizer_sha256'])[:16]}\n")
    stage3_upstream = {
        "tokenizer_sha256": str(tok_rep["tokenizer_sha256"]),
        "byte_table_sha256": str(tok_rep["byte_table_sha256"]),
        "firewall_index_sha256": fw_idx_sha,
        "fit_content_digests_sha256": str(tok_rep["fit_content_digests_sha256"]),
        "fit_group_digests_sha256": str(tok_rep["fit_group_digests_sha256"]),
        "fit_rendered_digests_sha256": str(tok_rep["fit_rendered_digests_sha256"]),
    }

    # Stage 3 fan-out with independent train/long/eval/FIM quotas & phase-compatible max_doc_len (`P0-D`, `P1-A`, `P1-C`).
    is_smoke = cfg.preset_name == "smoke_v5"
    raw_train_targets = {
        "fineweb": int((cfg.main_targets * 0.48 + cfg.ext_targets * 0.45 + cfg.long_ext_targets * 0.30) * 1.30),
        "dclm": int((cfg.main_targets * 0.32 + cfg.ext_targets * 0.30 + cfg.long_ext_targets * 0.20) * 1.30),
        "cosmopedia": int((cfg.main_targets * 0.10 + cfg.ext_targets * 0.02) * 1.30),
        "finemath": int((cfg.main_targets * 0.05 + cfg.ext_targets * 0.01) * 1.30),
        "code": int((cfg.main_targets * 0.035 + cfg.ext_targets * 0.04 + cfg.long_ext_targets * 0.12) * 1.35),
        "pg19": int((cfg.ext_targets * 0.15 + cfg.long_ext_targets * 0.20) * 1.35),
    }
    raw_long_train_targets = {
        "fineweb": int((cfg.ext_targets * 0.36 + cfg.long_ext_targets * 0.30) * 1.25),
        "dclm": int((cfg.ext_targets * 0.24 + cfg.long_ext_targets * 0.20) * 1.25),
        "code": int((cfg.ext_targets * 0.04 + cfg.long_ext_targets * 0.12) * 1.25),
        "pg19": int((cfg.ext_targets * 0.15 + cfg.long_ext_targets * 0.20) * 1.25),
    }
    eval_key_map = {
        "fineweb": "fineweb",
        "dclm": "dclm",
        "cosmopedia": "cosmopedia",
        "finemath": "finemath",
        "code": "code_ltr",
    }
    raw_jobs: list[dict[str, object]] = []
    for src, total_tok in raw_train_targets.items():
        n_shards = (
            1
            if is_smoke
            else (
                min(16, max(6, total_tok // 200_000_000))
                if src == "code"
                else (7 if src == "pg19" else min(16, max(1, total_tok // 400_000_000)))
            )
        )
        eval_k = eval_key_map.get(src)
        dev_t = int(cfg.dev_raw_targets * V5_RAW_EVAL_PPM[eval_k] / 1_000_000 * 1.35) + 4096 if eval_k else 0
        fin_t = int(cfg.final_raw_targets * V5_RAW_EVAL_PPM[eval_k] / 1_000_000 * 1.35) + 4096 if eval_k else 0
        long_d = plan_v5_long_eval_doc_quotas(cfg).get(src, 0)
        # Phase-placeable max body length so ZERO unplaceable docs enter staging (`P0-D`)!
        if src == "pg19":
            max_doc_len_src = min(
                cfg.max_placeable_raw_label_len("extension", is_pg19=True),
                cfg.max_placeable_raw_label_len("long_extension", is_pg19=True),
            ) - 1
        elif src in {"cosmopedia", "finemath"}:
            max_doc_len_src = min(
                cfg.max_placeable_raw_label_len("main", is_pg19=False),
                cfg.max_placeable_raw_label_len("extension", is_pg19=False),
            ) - 1
        else:
            max_doc_len_src = min(
                cfg.max_placeable_raw_label_len("extension", is_pg19=False),
                cfg.max_placeable_raw_label_len("long_extension", is_pg19=False),
            ) - 1
        for s_idx in range(n_shards):
            raw_jobs.append(
                {
                    "run_dir_rel": run_dir_rel,
                    "build_spec_sha256": spec_sha,
                    **stage3_upstream,
                    "source": src,
                    "shard_idx": s_idx,
                    "num_shards": n_shards,
                    "max_doc_len": max_doc_len_src,
                    "target_train_tokens": max(100_000, total_tok // n_shards),
                    "target_long_train_tokens": raw_long_train_targets.get(src, 0) // n_shards,
                    "target_dev_tokens": (dev_t + n_shards - 1) // n_shards,
                    "target_final_tokens": (fin_t + n_shards - 1) // n_shards,
                    "target_long_docs": (long_d + n_shards - 1) // n_shards,
                    "target_fim_main_tokens": (int(cfg.main_targets * 0.015 * 1.30) // n_shards) if src == "code" else 0,
                    "target_fim_ext_tokens": (int(cfg.ext_targets * 0.010 * 1.30) // n_shards) if src == "code" else 0,
                    "target_fim_long_tokens": (int(cfg.long_ext_targets * 0.030 * 1.30) // n_shards) if src == "code" else 0,
                    "target_fim_eval_docs": (8 if is_smoke else 64) if (src == "code" and s_idx == 0) else 0,
                    "long_eval_min_tokens": cfg.long_eval_tokens,
                    "raw_holdout_bucket_size": cfg.raw_holdout_bucket_size,
                    "cap_holdout_bucket_size": cfg.cap_holdout_bucket_size,
                    "vocab_size": cfg.vocab_size,
                    "seed": cfg.seed,
                }
            )

    cap_sources = sorted(k for k in V5_SOURCE_CAPABILITY_CLASS if k != "code_psm")
    cap_jobs: list[dict[str, object]] = []
    for src in cap_sources:
        n_cap_shards = (2 if is_smoke else 16) if src == "openthoughts" else 1
        for s_idx in range(n_cap_shards):
            cap_jobs.append(
                {
                    "run_dir_rel": run_dir_rel,
                    "build_spec_sha256": spec_sha,
                    **stage3_upstream,
                    "source": src,
                    "shard_idx": s_idx,
                    "num_shards": n_cap_shards,
                    "vocab_size": cfg.vocab_size,
                    "seed": cfg.seed,
                    "raw_holdout_bucket_size": cfg.raw_holdout_bucket_size,
                    "cap_holdout_bucket_size": cfg.cap_holdout_bucket_size,
                    "target_accepted_train": (120 // n_cap_shards) if is_smoke else 0,
                    "target_accepted_eval": 4 if (is_smoke and s_idx == 0) else 0,
                    "target_main_tokens": (int(cfg.main_targets * V5_MAIN_PPM.get(src, 0) / 1_000_000 * 1.40) // n_cap_shards),
                    "target_ext_tokens": (int(cfg.ext_targets * V5_EXT_PPM.get(src, 0) / 1_000_000 * 1.40) // n_cap_shards),
                    # local_loops synthetic fixtures are short/medium (<=2048) and feed long_extension via fallback.
                    "target_long_ext_tokens": (
                        0
                        if src == "local_loops"
                        else (int(cfg.long_ext_targets * V5_LONG_EXT_PPM.get(src, 0) / 1_000_000 * 1.40) // n_cap_shards)
                    ),
                    "require_all_quotas": False,
                    "local_tool_loop_count": cfg.local_tool_loop_count,
                }
            )

    raw_handles = [stage3_ingest_raw_shard.spawn(j) for j in raw_jobs]
    cap_handles = [stage3_ingest_capability_source.spawn(j) for j in cap_jobs]
    raw_reports = [h.get() for h in raw_handles]
    cap_reports = [h.get() for h in cap_handles]
    _ = sys.stdout.write(
        f"[modal_build_v5] stage3 complete: {len(raw_reports)} raw shards, {len(cap_reports)} cap shards\n"
    )

    final_summary = stage4_plan_and_pack.remote(
        run_dir_rel, cfg.preset_name, tok_rep, fw_rep, build_spec, raw_jobs, cap_jobs
    )
    _ = sys.stdout.write(f"[modal_build_v5] DONE {json.dumps(final_summary)}\n")
