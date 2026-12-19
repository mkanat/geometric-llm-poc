"""Durable parallel Modal CPU builder for SOTA V=49,152 lossless packed corpora.

Builds reproducible two-phase corpora (`L=512` main + `L=2,048` long-context extension)
directly on the Modal `aro-data` volume under `scaling_v4/<run_name>/`:
  - Stage 1: Build conservative benchmark decontamination firewall from real HF eval tasks.
  - Stage 2: Fit and certify a fresh lossless V=49,152 Byte-BPE tokenizer on a stratified
             training-only decontaminated sample (with individual digit splitting & EOD=0).
  - Stage 3: Stream, filter, decontaminate, and Rust-batch-tokenize all 10 sources in parallel
             into exclusive per-source staging files (zero concurrent Volume write conflicts).
  - Stage 4: Global cross-source dedup + deterministic token-share mixing + `uint16` `EOD=0`
             sharding (`StridedBlock`-compatible `blocks.json`, exact byte accounting, `eval/`).

Usage:
  uv run modal run tools/modal_build_corpus.py --preset smoke100m
  uv run modal run tools/modal_build_corpus.py --preset sota10b --run-name sota_v4_10b
  uv run modal run tools/modal_build_corpus.py --preset sota21b --run-name sota_v4_21b
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

import modal
import numpy as np
from tokenizers import Tokenizer

from aro.data.scaling_corpus import LongDocumentRecord, atomic_write_json
from aro.data.sota_corpus import (
    BenchmarkFirewall,
    ExactDocDeduplicator,
    ExactFlatWriter,
    ShardedSplitWriter,
    SotaBuildSummary,
    SotaCorpusRecipe,
    SotaSourceSpec,
    SotaTokenizerReport,
    accept_code_document,
    build_sota_recipe,
    exact_token_bytes,
    mix_token_streams,
    route_cluster_split,
    train_sota_byte_bpe,
)
from aro.train import modal_train as mt

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

app = modal.App("aro-build-corpus")

_cpu_image = (
    modal.Image.debian_slim(python_version="3.15")
    .uv_pip_install(
        "datasets>=3.0.0",
        "huggingface_hub>=0.28.0",
        "numpy",
        "pyarrow>=18.0.0",
        "tokenizers>=0.23.3,<1.0",
        "tqdm",
    )
    .add_local_python_source("aro")
)

_data_vol = modal.Volume.from_name(mt.DATA_VOLUME_NAME, create_if_missing=True, version=2)
_ENCODE_BATCH_SIZE = 256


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


def _load_hf_dataset(
    repo: str,
    config: str | None = None,
    *,
    split: str,
    streaming: bool = False,
    revision: str | None = None,
) -> Iterable[Mapping[str, object]]:
    """Dynamically load `datasets.load_dataset` inside the Modal container image."""
    ds_mod = importlib.import_module("datasets")
    load_fn = cast("_LoadDatasetFn", ds_mod.load_dataset)
    if revision is not None:
        return load_fn(repo, config, split=split, streaming=streaming, revision=revision)
    return load_fn(repo, config, split=split, streaming=streaming)


def _iter_hf_source(spec: SotaSourceSpec) -> Iterator[tuple[str, str | None, str | None]]:
    """Stream `(text, url, license)` tuples from HuggingFace without downloading full repos."""
    ds = _load_hf_dataset(
        spec.hf_repo,
        spec.hf_config,
        split=spec.hf_split,
        streaming=True,
        revision=spec.hf_revision,
    )
    for rec in ds:
        text = str(rec.get(spec.text_field) or "")
        if not text:
            continue
        url = str(rec.get(spec.url_field) or "") if spec.url_field else None
        lic = str(rec.get(spec.license_field) or "") if spec.license_field else None
        yield text, url, lic


def _extract_field_strings(val: object) -> list[str]:
    if isinstance(val, str):
        return [val] if val else []
    if isinstance(val, list):
        return [str(item) for item in cast("list[object]", val) if item]
    if isinstance(val, dict):
        txt_list = cast("dict[str, object]", val).get("text")
        if isinstance(txt_list, list):
            return [str(item) for item in cast("list[object]", txt_list) if item]
    return []


def _load_firewall_from_json(path: Path) -> BenchmarkFirewall:
    raw = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    fw = BenchmarkFirewall(ngram_words=int(cast("int", raw["ngram_words"])))
    tasks = cast("dict[str, list[str]]", raw["task_texts"])
    for task_name, texts in tasks.items():
        _ = fw.add_benchmark_texts(task_name, texts)
    return fw


@app.function(
    image=_cpu_image,
    cpu=8.0,
    memory=16384,
    timeout=1800,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def stage1_build_firewall(run_dir_rel: str, ngram_words: int) -> dict[str, object]:
    """Download public benchmark test/val snapshots and persist `firewall_index.json`."""
    out_dir = Path(mt.REMOTE_DATA_MOUNT) / run_dir_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    fw_path = out_dir / "firewall_index.json"
    if fw_path.is_file():
        fw = _load_firewall_from_json(fw_path)
        return asdict(fw.report())

    task_texts: dict[str, list[str]] = {}

    def _collect(name: str, repo: str, cfg: str | None, split: str, fields: tuple[str, ...]) -> None:
        ds = _load_hf_dataset(repo, cfg, split=split)
        buf: list[str] = []
        for rec in ds:
            parts: list[str] = []
            for f in fields:
                parts.extend(_extract_field_strings(rec.get(f)))
            if parts:
                buf.append(" ".join(parts))
        task_texts[name] = buf

    _collect("lambada_test", "EleutherAI/lambada_openai", "default", "test", ("text",))
    _collect("hellaswag_val", "Rowan/hellaswag", None, "validation", ("ctx", "endings"))
    _collect("piqa_val", "baber/piqa", None, "validation", ("goal", "sol1", "sol2"))
    _collect("arc_easy_test", "allenai/ai2_arc", "ARC-Easy", "test", ("question", "choices"))
    _collect("arc_challenge_test", "allenai/ai2_arc", "ARC-Challenge", "test", ("question", "choices"))
    _collect("sciq_test", "allenai/sciq", None, "test", ("question", "support", "correct_answer"))
    _collect("winogrande_val", "allenai/winogrande", "winogrande_xl", "validation", ("sentence",))
    _collect("wikitext103_test", "Salesforce/wikitext", "wikitext-103-raw-v1", "test", ("text",))
    # Reserve PG-19 validation + test openings/segments against train leakage.
    for pg_split in ("validation", "test"):
        ds = _load_hf_dataset("emozilla/pg19", split=pg_split, streaming=True)
        pg_buf: list[str] = []
        for rec in ds:
            txt = str(rec.get("text") or "")
            if txt:
                pg_buf.append(txt[:4096])
        task_texts[f"pg19_{pg_split}"] = pg_buf

    _ = atomic_write_json(
        fw_path, {"ngram_words": ngram_words, "task_texts": task_texts}, indent=0
    )
    fw = _load_firewall_from_json(fw_path)
    _data_vol.commit()
    return asdict(fw.report())


@app.function(
    image=_cpu_image,
    cpu=16.0,
    memory=49152,
    timeout=3600,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def stage2_fit_tokenizer(run_dir_rel: str, recipe_payload: dict[str, object]) -> dict[str, object]:
    """Fit and certify the fresh lossless V=49,152 Byte-BPE on a stratified training-only sample."""
    _data_vol.reload()
    out_dir = Path(mt.REMOTE_DATA_MOUNT) / run_dir_rel
    rep_path = out_dir / "tokenizer_report.json"
    if rep_path.is_file():
        return cast("dict[str, object]", json.loads(rep_path.read_text(encoding="utf-8")))

    fw = _load_firewall_from_json(out_dir / "firewall_index.json")
    dedup = ExactDocDeduplicator()
    recipe = SotaCorpusRecipe.from_dict(recipe_payload)
    sample_texts: list[str] = []
    for src in recipe.main_sources:
        src_budget = max(1_000_000, int(recipe.tokenizer_fit_bytes * src.share))
        collected = 0
        is_code = src.domain == "code"
        for text, url, lic in _iter_hf_source(src):
            if is_code and not accept_code_document(text, lic):
                continue
            if fw.match_task(text) is not None:
                continue
            ok, digest = dedup.accept(text, url=url, preserve_code_format=is_code)
            if not ok or route_cluster_split(digest, recipe.eval_holdout_mod) != "train":
                continue
            sample_texts.append(text)
            collected += len(text.encode("utf-8"))
            if collected >= src_budget:
                break

    rep = train_sota_byte_bpe(
        sample_texts,
        out_dir,
        vocab_size=recipe.vocab_size,
        max_utf8_bytes=recipe.tokenizer_fit_bytes,
    )
    _data_vol.commit()
    return asdict(rep)


@app.function(
    image=_cpu_image,
    cpu=8.0,
    memory=16384,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    max_containers=10,
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def stage3_ingest_source(job: dict[str, object]) -> dict[str, object]:  # noqa: PLR0914, PLR0915
    """Stream, filter, decontaminate, and Rust-batch-tokenize one source into exclusive staging."""
    _data_vol.reload()
    t0 = time.perf_counter()
    out_dir = Path(mt.REMOTE_DATA_MOUNT) / str(job["run_dir_rel"])
    phase = str(job["phase"])
    src = SotaSourceSpec.from_dict(cast("Mapping[str, object]", job["source"]))
    target_tokens = int(cast("int", job["target_tokens"]))
    stage_dir = out_dir / "staging" / phase / src.name
    done_marker = stage_dir / "done.json"
    if done_marker.is_file():
        return cast("dict[str, object]", json.loads(done_marker.read_text(encoding="utf-8")))

    stage_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    tok.encode_special_tokens = True
    fw = _load_firewall_from_json(out_dir / "firewall_index.json")
    dedup = ExactDocDeduplicator()
    is_code = src.domain == "code"

    tok_path = stage_dir / "tokens.u16"
    len_path = stage_dir / "lengths.u32"
    hash_path = stage_dir / "digests.bin"
    total_toks = 0
    kept_docs = 0

    batch_texts: list[str] = []
    batch_digests: list[bytes] = []

    with (
        tok_path.open("wb") as f_tok,
        len_path.open("wb") as f_len,
        hash_path.open("wb") as f_hash,
    ):
        def _flush() -> None:
            nonlocal total_toks, kept_docs
            if not batch_texts:
                return
            encs = tok.encode_batch(batch_texts, add_special_tokens=False)
            for enc, digest in zip(encs, batch_digests, strict=True):
                ids = enc.ids
                if len(ids) < src.min_tokens:
                    continue
                if src.max_tokens_per_doc is not None and len(ids) > src.max_tokens_per_doc:
                    ids = ids[: src.max_tokens_per_doc]
                _ = f_tok.write(np.asarray(ids, dtype="<u2").tobytes())
                _ = f_len.write(np.asarray([len(ids)], dtype="<u4").tobytes())
                _ = f_hash.write(digest)
                total_toks += len(ids) + 1
                kept_docs += 1
                if total_toks >= target_tokens:
                    break
            batch_texts.clear()
            batch_digests.clear()

        for text, url, lic in _iter_hf_source(src):
            if is_code and not accept_code_document(text, lic):
                continue
            if fw.match_task(text) is not None:
                continue
            ok, digest = dedup.accept(text, url=url, preserve_code_format=is_code)
            if not ok:
                continue
            batch_texts.append(text)
            batch_digests.append(digest)
            if len(batch_texts) >= _ENCODE_BATCH_SIZE:
                _flush()
                if total_toks >= target_tokens:
                    break
        if total_toks < target_tokens:
            _flush()

    meta: dict[str, object] = {
        "phase": phase,
        "source": src.name,
        "tokens": total_toks,
        "docs": kept_docs,
        "dedup_seen": dedup.seen_docs,
        "dedup_dropped_content": dedup.dropped_content,
        "dedup_dropped_url": dedup.dropped_url,
        "firewall": asdict(fw.report()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _ = atomic_write_json(done_marker, meta)
    _data_vol.commit()
    return meta


def _iter_staged_docs(
    stage_dir: Path, global_seen: set[bytes]
) -> Iterator[tuple[list[int], bytes]]:
    lengths = cast("list[int]", np.fromfile(stage_dir / "lengths.u32", dtype="<u4").tolist())
    digests_raw = (stage_dir / "digests.bin").read_bytes()
    tokens_mm = np.memmap(stage_dir / "tokens.u16", dtype="<u2", mode="r")
    offset = 0
    for idx, doc_len in enumerate(lengths):
        digest = digests_raw[idx * 16 : (idx + 1) * 16]
        end = offset + doc_len
        if digest not in global_seen:
            global_seen.add(digest)
            yield cast("list[int]", tokens_mm[offset:end].tolist()), digest
        offset = end


@app.function(
    image=_cpu_image,
    cpu=8.0,
    memory=32768,
    timeout=7200,
    retries=0,
    min_containers=0,
    scaledown_window=2,
    volumes={mt.REMOTE_DATA_MOUNT: _data_vol},
)
def stage4_mix_and_shard(  # noqa: PLR0914, PLR0915
    run_dir_rel: str,
    recipe_payload: dict[str, object],
    tok_payload: dict[str, object],
    stage3_reports: list[dict[str, object]],
) -> dict[str, object]:
    """Mix all staged sources deterministically into `main/`, `extension/`, `eval/`, and manifest."""
    _data_vol.reload()
    out_dir = Path(mt.REMOTE_DATA_MOUNT) / run_dir_rel
    recipe = SotaCorpusRecipe.from_dict(recipe_payload)
    tok_rep = SotaTokenizerReport.from_dict(tok_payload)
    byte_lengths = np.frombuffer(Path(tok_rep.byte_table_path).read_bytes(), dtype=np.uint16)
    eod_id = tok_rep.eod_token_id
    recipe_sha = recipe.recipe_sha256()
    _ = atomic_write_json(out_dir / "recipe.json", asdict(recipe))

    global_seen: set[bytes] = set()
    eval_dir = out_dir / "eval"
    dev_w = ExactFlatWriter(eval_dir / "dev.bin", recipe.dev_tokens, byte_lengths, eod_id)
    final_w = ExactFlatWriter(eval_dir / "final.bin", recipe.final_tokens, byte_lengths, eod_id)
    long_records: list[LongDocumentRecord] = []

    main_w = ShardedSplitWriter(
        out_dir,
        "main",
        target_tokens=recipe.main_tokens,
        shard_tokens=recipe.shard_tokens,
        byte_lengths=byte_lengths,
        tokenizer_sha256=tok_rep.tokenizer_sha256,
        byte_table_sha256=tok_rep.byte_table_sha256,
        streams=recipe.update_tokens // recipe.main_seq_len,
        seq_len=recipe.main_seq_len,
        source_revision=recipe_sha,
        provenance=f"sota_{recipe.preset_name}_main",
        deduplication="global_exact_128b_content+canonical_url+benchmark_firewall",
        eod_token_id=eod_id,
    )
    main_streams = {
        s.name: _iter_staged_docs(out_dir / "staging" / "main" / s.name, global_seen)
        for s in recipe.main_sources
    }
    main_by_src: dict[str, int] = {s.name: 0 for s in recipe.main_sources}
    for src_name, ids, digest in mix_token_streams(
        recipe.main_sources,
        main_streams,
    ):
        split = route_cluster_split(digest, recipe.eval_holdout_mod)
        if split == "dev" and not dev_w.is_full:
            _ = dev_w.write_doc(ids)
            continue
        if split == "final" and not final_w.is_full:
            _ = final_w.write_doc(ids)
            continue
        if (
            split != "train"
            and len(long_records) < recipe.long_eval_docs
            and len(ids) >= recipe.long_eval_min_tokens
        ):
            trimmed = tuple(ids[: recipe.long_eval_min_tokens])
            long_records.append(
                LongDocumentRecord(
                    doc_id=len(long_records),
                    num_tokens=len(trimmed),
                    num_utf8_bytes=exact_token_bytes(trimmed, byte_lengths),
                    token_ids=trimmed,
                )
            )
            continue
        if not main_w.is_full:
            main_by_src[src_name] += main_w.write_doc(ids)
        if main_w.is_full and dev_w.is_full and final_w.is_full:
            break

    ext_w = ShardedSplitWriter(
        out_dir,
        "extension",
        target_tokens=recipe.extension_tokens,
        shard_tokens=recipe.shard_tokens,
        byte_lengths=byte_lengths,
        tokenizer_sha256=tok_rep.tokenizer_sha256,
        byte_table_sha256=tok_rep.byte_table_sha256,
        streams=recipe.update_tokens // recipe.extension_seq_len,
        seq_len=recipe.extension_seq_len,
        source_revision=recipe_sha,
        provenance=f"sota_{recipe.preset_name}_extension",
        deduplication="global_exact_128b_content+canonical_url+benchmark_firewall",
        eod_token_id=eod_id,
    )
    ext_streams = {
        s.name: _iter_staged_docs(out_dir / "staging" / "extension" / s.name, global_seen)
        for s in recipe.extension_sources
    }
    ext_by_src: dict[str, int] = {s.name: 0 for s in recipe.extension_sources}
    for src_name, ids, digest in mix_token_streams(
        recipe.extension_sources,
        ext_streams,
    ):
        split = route_cluster_split(digest, recipe.eval_holdout_mod)
        if (
            split != "train"
            and len(long_records) < recipe.long_eval_docs
            and len(ids) >= recipe.long_eval_min_tokens
        ):
            trimmed = tuple(ids[: recipe.long_eval_min_tokens])
            long_records.append(
                LongDocumentRecord(
                    doc_id=len(long_records),
                    num_tokens=len(trimmed),
                    num_utf8_bytes=exact_token_bytes(trimmed, byte_lengths),
                    token_ids=trimmed,
                )
            )
            continue
        if not ext_w.is_full:
            ext_by_src[src_name] += ext_w.write_doc(ids)
        if ext_w.is_full and len(long_records) >= recipe.long_eval_docs:
            break

    main_shards = main_w.finalize()
    ext_shards = ext_w.finalize()
    dev_stats = dev_w.finalize()
    final_stats = final_w.finalize()
    _ = atomic_write_json(
        eval_dir / "long_docs.json", [asdict(rec) for rec in long_records], indent=0
    )

    fw_checked = sum(int(cast("int", cast("dict[str, object]", r["firewall"])["checked_docs"])) for r in stage3_reports)
    fw_rejected = sum(int(cast("int", cast("dict[str, object]", r["firewall"])["rejected_docs"])) for r in stage3_reports)
    rej_by_task: dict[str, int] = {}
    for rep_s3 in stage3_reports:
        fw_d = cast("dict[str, object]", rep_s3["firewall"])
        for tname, cnt in cast("dict[str, int]", fw_d["rejections_by_task"]).items():
            rej_by_task[tname] = rej_by_task.get(tname, 0) + int(cnt)
    fw_idx_rep = _load_firewall_from_json(out_dir / "firewall_index.json").report()
    merged_fw = asdict(fw_idx_rep)
    merged_fw["checked_docs"] = fw_checked
    merged_fw["rejected_docs"] = fw_rejected
    merged_fw["rejections_by_task"] = dict(sorted(rej_by_task.items()))
    _ = atomic_write_json(out_dir / "decontamination.json", merged_fw)

    manifest_payload: dict[str, object] = {
        "recipe_sha256": recipe_sha,
        "preset_name": recipe.preset_name,
        "vocab_size": tok_rep.vocab_size,
        "eod_token_id": eod_id,
        "tokenizer_sha256": tok_rep.tokenizer_sha256,
        "byte_table_sha256": tok_rep.byte_table_sha256,
        "main_tokens": main_w.total_tokens,
        "main_utf8_bytes": main_w.total_utf8_bytes,
        "main_shards": len(main_shards),
        "extension_tokens": ext_w.total_tokens,
        "extension_utf8_bytes": ext_w.total_utf8_bytes,
        "extension_shards": len(ext_shards),
        "dev_stats": asdict(dev_stats),
        "final_stats": asdict(final_stats),
        "long_eval_docs": len(long_records),
        "main_tokens_by_source": main_by_src,
        "extension_tokens_by_source": ext_by_src,
        "firewall": merged_fw,
        "stage3_reports": stage3_reports,
        "summary_schema": SotaBuildSummary.__name__,
    }
    _ = atomic_write_json(out_dir / "manifest.json", manifest_payload)
    _ = atomic_write_json(out_dir / "COMPLETE.json", {"complete": True, "recipe_sha256": recipe_sha})
    _data_vol.commit()
    return manifest_payload


@app.local_entrypoint()
def main(
    *,
    preset: str = "smoke100m",
    run_name: str = "",
) -> None:
    """Execute the 4-stage resumable Modal CPU corpus pipeline."""
    if preset not in {"smoke100m", "sota10b", "sota21b"}:
        raise ValueError(f"Unsupported preset {preset!r}; expected smoke100m, sota10b, or sota21b")
    typed_preset: Literal["smoke100m", "sota10b", "sota21b"] = (
        "smoke100m" if preset == "smoke100m" else ("sota10b" if preset == "sota10b" else "sota21b")
    )
    recipe = build_sota_recipe(typed_preset)
    run_dir_rel = f"scaling_v4/{run_name or f'{preset}_{recipe.recipe_sha256()}'}"
    recipe_payload = asdict(recipe)
    _ = sys.stdout.write(
        f"[modal_build_corpus] preset={preset} dir={run_dir_rel} "
        + f"main={recipe.main_tokens:,} ext={recipe.extension_tokens:,}\n"
    )
    fw_rep = stage1_build_firewall.remote(run_dir_rel, recipe.firewall_ngram_words)
    _ = sys.stdout.write(f"[stage1] firewall indexed: {json.dumps(fw_rep)}\n")
    tok_rep = stage2_fit_tokenizer.remote(run_dir_rel, recipe_payload)
    _ = sys.stdout.write(
        f"[stage2] tokenizer V={tok_rep['vocab_size']} sha={str(tok_rep['tokenizer_sha256'])[:12]}\n"
    )
    # Oversample each source by 10% during staging to cover eval holdouts + cross-source dedup.
    main_budget = int((recipe.main_tokens + recipe.dev_tokens + recipe.final_tokens) * 1.10)
    ext_budget = int((recipe.extension_tokens + recipe.long_eval_docs * recipe.long_eval_min_tokens) * 1.15)
    jobs: list[dict[str, object]] = []
    for phase, srcs, budget in (
        ("main", recipe.main_sources, main_budget),
        ("extension", recipe.extension_sources, ext_budget),
    ):
        for src in srcs:
            jobs.append(
                {
                    "run_dir_rel": run_dir_rel,
                    "phase": phase,
                    "source": asdict(src),
                    "target_tokens": max(100_000, int(budget * src.share)),
                }
            )
    handles = [stage3_ingest_source.spawn(j) for j in jobs]
    s3_reports = [h.get() for h in handles]
    for rep_s3 in s3_reports:
        _ = sys.stdout.write(
            f"[stage3] {rep_s3['phase']}/{rep_s3['source']}: "
            + f"{rep_s3['tokens']:,} tok in {rep_s3['elapsed_s']}s\n"
        )
    summary = stage4_mix_and_shard.remote(run_dir_rel, recipe_payload, tok_rep, s3_reports)
    _ = sys.stdout.write(
        f"[stage4] COMPLETE main={summary['main_tokens']:,} ({summary['main_shards']} shards) "
        + f"ext={summary['extension_tokens']:,} ({summary['extension_shards']} shards) "
        + f"long_eval={summary['long_eval_docs']}\n"
    )
