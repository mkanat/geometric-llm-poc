"""Comprehensive regression gate suite for Codex Loop #1 findings (P0-01..P0-17, P1-01..P1-13).

Exercises every verified failure mode directly on CPU:
  - P0-01: FineWeb nested `metadata["url"]` extraction
  - P0-04/05: Canonical cluster keys + zero local-tool question leakage across splits
  - P0-06: Exact 17-document non-destructive filler reservation reproduction
  - P0-07/10: Long-context raw gate, `kind == "tool_loop"` gate, exact doc count, budget-exact replay
  - P0-08: Multi-block internal boundary `u=3,999` + 2-stream transactional filler contention
  - P0-09/11: Exact raw gap with empty filler pool + `ProportionalRawMixer` prefix accuracy + 80-block simulation
  - P0-12: v5 manifest tamper rejections (shortened blocks, COMPLETE.json, tokenizer, byte table)
  - P0-13: Stage receipt build-spec guard + fail-closed `train_sota_byte_bpe(..., require_exact_vocab=True)`
  - P0-15/P1-09/P1-12: Exposure-invariant GA4 vs GA8 717M schedules, arch promotion, collision-free LR sweep
  - P0-16/P0-17/P1-13: Adversarial resume lineage checks + crash recovery + `failure.json` receipt
  - P1-01/P1-04: Compact mmap binary `BenchmarkFirewall` + pinned `benchmark_registry` spans
  - P1-06: `evaluate_capability_panel` over all 5 kinds including `fim_psm`
  - P1-07: Tool response mismatch, envelope unwrap, surrounding prose, duplicate call IDs, null final_answer
  - Multi-language code allowlist + `long_extension` (`L=8,192`) + zero-transcendentals AST audit
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from tests.tiny_corpus import fill_gap, pack_block, train_tiny_v5_tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from aro.data.v5_packer import PackedBlockResult
    from aro.data.v5_recipe import FeasibleQuotaPlan

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from aro.data.benchmark_registry import (
    BENCHMARK_SPECS_BY_TASK,
    PINNED_BENCHMARK_SPECS,
    BenchmarkFirewallSpans,
    benchmark_registry_sha256,
    extract_firewall_spans,
    format_arc_prompt,
    format_boolq_prompt,
    format_piqa_prompt,
    format_sciq_prompt,
    validate_benchmark_rows,
)
from aro.data.chat_format import (
    EOD_ID,
    TOOL_CALL_CLOSE_ID,
    V5_SPECIAL_TOKENS,
    ChatConversation,
    ChatTurn,
    EncodedStructuredRecord,
    ToolDeclaration,
    ToolResponse,
    adapt_smoltalk2_row,
    parse_assistant_turn_ids,
    render_conversation,
    render_generation_prefix,
)
from aro.data.local_tool_fixtures import generate_local_tool_loops
from aro.data.scaling_corpus import (
    LongDocumentRecord,
    atomic_write_json,
    collect_exact_utf8_byte_prefix,
    sha256_file,
    token_id_byte_table,
    verify_corpus_manifest,
)
from aro.data.sota_corpus import (
    BenchmarkFirewall,
    accept_code_document,
    derive_github_code_language,
    extract_github_code_row,
    spdx_expression_is_permissive,
    train_sota_byte_bpe,
)
from aro.data.v5_packer import (
    AtomicPlacement,
    LengthIndexedFillerPool,
    PackableRecord,
    ProportionalRawMixer,
    _find_exact_raw_subset_indices,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    _find_hybrid_raw_plus_filler_indices,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    compute_schedulable_atomic_capacity,
    schedule_atomic_updates_with_report,
    write_v5_blocks_manifest,
)
from aro.data.v5_recipe import (
    V5_CODE_LANGUAGES,
    V5_EXT_PPM,
    V5_LONG_EXT_PPM,
    V5_MAIN_PPM,
    V5_SOURCE_CAPABILITY_CLASS,
    V5CorpusPreset,
    build_v5_preset,
    plan_feasible_phase_quotas,
    route_v5_group_split,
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
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train import modal_train as mt_mod
from aro.train import public_eval as pe_mod
from aro.train import scaling_runner as sr_mod
from aro.train.public_eval import (
    LambadaExample,
    _load_or_cache_task,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    _load_verified_tokenizer,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    _require_cuda,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    _score_single_task,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    evaluate_capability_panel,
    evaluate_lambada,
    load_pg19_eval,
)
from aro.train.scaling_runner import (
    ScalingJobSpec,
    compute_run_lineage_sha256,
    dev_eval_shape,
    prepare_segment_runtime,
    replay_prefix_sums_from_blocks,
    run_scaling_segment,
)
from aro.train.sota_717m import (
    ARCH_717M_SPECS,
    build_717m_aro_cfg,
    lr_sweep_run_name,
    make_717m_phase_spec,
    resolve_717m_preset,
)
from aro.train.train_lm import exact_masked_text_bpb


def _write_staged_shard(
    sdir: Path,
    docs: list[tuple[list[int], bytes, bytes, str, str]],
) -> None:
    sdir.mkdir(parents=True, exist_ok=True)
    with (
        (sdir / "tokens.u16").open("wb") as ft,
        (sdir / "lengths.u32").open("wb") as fl,
        (sdir / "digests.bin").open("wb") as fd,
        (sdir / "group_digests.bin").open("wb") as fg,
        (sdir / "rendered_digests.bin").open("wb") as fr,
        (sdir / "splits.u8").open("wb") as fs,
        (sdir / "kinds.u8").open("wb") as fk,
    ):
        for body, d_dig, g_dig, sp, kd in docs:
            arr = np.asarray(body, dtype="<u2")
            _ = ft.write(memoryview(arr).cast("B"))
            _ = fl.write(np.asarray([len(arr)], dtype="<u4").tobytes())
            _ = fd.write(d_dig)
            _ = fg.write(g_dig)
            _ = fr.write(d_dig)
            _ = fs.write(bytes([SPLIT_TO_U8[sp]]))
            _ = fk.write(bytes([KIND_TO_U8[kd]]))


# ---------------------------------------------------------------------------
# P0-01, P0-04, P0-05, P0-06, P0-13: FineWeb schema, clusters, 17-doc filler, receipts
# ---------------------------------------------------------------------------


def test_p0_01_fineweb_nested_metadata_extraction() -> None:
    row: dict[str, object] = {
        "text": "Educational science passage.",
        "id": "fw-1",
        "metadata": {"url": "https://www.example.org/science/"},
    }
    assert extract_fineweb_row(row) == ("Educational science passage.", "https://www.example.org/science/")
    assert extract_fineweb_row({"text": "No url", "metadata": None}) == ("No url", None)
    assert extract_fineweb_row({"text": ""}) is None
    with pytest.raises(TypeError, match="FineWeb metadata"):
        _ = extract_fineweb_row({"text": "Bad meta", "metadata": "not-a-dict"})


def test_p0_04_p0_05_canonical_clusters_and_zero_local_tool_question_leakage() -> None:
    # Code repository cluster stays consistent regardless of file content.
    _, g1 = canonical_raw_cluster_key("def a(): return 1", repo_name="Org/RepoA", is_code=True)
    _, g2 = canonical_raw_cluster_key("def b(): return 2", repo_name="org/repoa", is_code=True)
    assert g1 == g2
    # Web URL cluster canonicalizes scheme/www/trailing slash.
    _, wu1 = canonical_raw_cluster_key("doc v1", url="https://www.Example.COM/page/")
    _, wu2 = canonical_raw_cluster_key("doc v2", url="http://example.com/page")
    assert wu1 == wu2
    # Local tool fixtures grouped by template_family have ZERO identical user questions across splits!
    train_qs: set[str] = set()
    eval_qs: set[str] = set()
    for ex in generate_local_tool_loops(seed=42, count=2_000):
        id_txt = conv_firewall_text(ex.conversation)
        _, g_key = canonical_cap_cluster_key(
            source="local_loops", raw_identity_text=id_txt, template_family=ex.template_family
        )
        sp = route_v5_group_split(g_key, is_capability=True, seed=42, cap_holdout_bucket_size=1_000)
        user_q = next(t.content for t in ex.conversation.turns if t.role == "user")
        if sp == "train":
            train_qs.add(user_q)
        else:
            eval_qs.add(user_q)
    assert train_qs
    assert eval_qs
    assert train_qs.isdisjoint(eval_qs)


def test_p0_06_exact_17_doc_non_destructive_filler_reproduction(tmp_path: Path) -> None:
    """Exact reproduction of Codex P0-06: 17 same-length docs with cap=2 leaves 15 available."""
    sdir = tmp_path / "shard_000"
    docs: list[tuple[list[int], bytes, bytes, str, str]] = []
    for i in range(17):
        d = hashlib.blake2b(f"doc_{i}".encode(), digest_size=16).digest()
        docs.append(([40 + (i % 20)] * 99, d, d, "train", "raw"))  # label_len = 100
    # Add 1 held-out doc to also verify overflow quarantine via collect_held_out_summary.
    h_dig = hashlib.blake2b(b"held_0", digest_size=16).digest()
    docs.append(([55] * 99, h_dig, h_dig, "dev", "raw"))
    _write_staged_shard(sdir, docs)

    held_s = collect_held_out_summary([sdir])
    assert h_dig in held_s.held_content
    assert h_dig in held_s.held_groups
    blocked_c = set(held_s.held_content)
    blocked_g = set(held_s.held_groups)

    pool, reserved = build_non_destructive_filler_pool(
        {"fineweb": [sdir]},
        blocked_content=blocked_c,
        blocked_groups=blocked_g,
        min_label_len=65,
        max_label_len=200,
        per_len_cap=2,
        max_labels_by_source={"fineweb": 10**9},
        group_by_parent_id_out={},
    )
    assert pool.total_docs == 2
    assert reserved["fineweb"] == 200
    # Critically: 15 of the 17 train docs MUST still be available for subsequent iteration!
    remaining = list(
        iter_staged_candidates(
            [sdir], "fineweb", blocked_content=blocked_c, blocked_groups=blocked_g, want_split="train"
        )
    )
    assert len(remaining) == 15
    lbls, cnt = census_staged_predicate(
        [sdir], blocked_content=blocked_c, blocked_groups=blocked_g, min_label_len=65, max_label_len=200
    )
    assert (lbls, cnt) == (1500, 15)


def test_p0_13_stage_receipt_and_fail_closed_exact_vocab(tmp_path: Path) -> None:
    artifact = tmp_path / "out.txt"
    _ = artifact.write_text("hello", encoding="utf-8")
    rpath = tmp_path / "done.json"
    _ = write_stage_receipt(rpath, build_spec_sha256="spec_a", output_files={"out.txt": artifact}, payload={"k": 1})
    assert load_valid_stage_receipt(rpath, expected_build_spec_sha256="spec_a", base_dir=tmp_path) is not None
    with pytest.raises(RuntimeError, match="Incompatible build_id reuse"):
        _ = load_valid_stage_receipt(rpath, expected_build_spec_sha256="spec_b", base_dir=tmp_path)
    # Fail-closed exact vocab check never leaves tokenizer_report.json behind on shortfall!
    tok_dir = tmp_path / "tok_fail"
    with pytest.raises(ValueError, match="vocab"):
        _ = train_sota_byte_bpe(
            ["tiny text only"],
            tok_dir,
            vocab_size=4096,
            special_tokens=V5_SPECIAL_TOKENS,
            require_exact_vocab=True,
        )
    assert not (tok_dir / "tokenizer_report.json").exists()
    assert not (tok_dir / "tokenizer.json").exists()
    # Exact per-stratum UTF-8 trimming.
    trimmed, used = collect_exact_utf8_byte_prefix(["a" * 50, "b" * 80], 70)
    assert used == 70
    assert "".join(trimmed) == "a" * 50 + "b" * 20


# ---------------------------------------------------------------------------
# P0-07, P0-08, P0-09, P0-10, P0-11: Block-aware scheduling, contention, mixer, 80-block sim
# ---------------------------------------------------------------------------


def test_p0_08_internal_block_boundary_and_transactional_contention(tmp_path: Path) -> None:
    """Codex P0-08: internal block boundaries and 2-stream filler contention."""
    recs = [PackableRecord("chat", f"p{i}", (40,) * 499, atomic=True, kind="chat") for i in range(36)]
    sched, rep = schedule_atomic_updates_with_report(
        {"chat": recs},
        total_updates=8_000,
        streams=128,
        updates_per_block=4_000,
        seq_len=512,
        budget_by_source={"chat": 36 * 500},
    )
    assert 3_999 not in sched
    assert 7_999 not in sched
    assert rep.total_unique_labels == 36 * 500
    assert rep.total_replay_labels == 0

    # 2-stream adjacent contention with only ONE closing filler record of len=65!
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    one_filler = LengthIndexedFillerPool([PackableRecord("raw", "f0", (50,) * 64, atomic=False)])
    # seq_len=128, streams=2, updates=3; update 0 fills BOTH streams with partial len=63 (gap=65),
    # update 1 ALSO requests BOTH streams -> needs TWO 65-label closers, only ONE exists!
    p_recs = [PackableRecord("c", f"a{i}", (40,) * 62, atomic=True, kind="chat") for i in range(4)]
    with pytest.raises(RuntimeError, match="Unable to place atomic record"):
        _ = pack_block(
            root_dir=tmp_path,
            subdir="main",
            block_id=0,
            updates=3,
            streams=2,
            seq_len=128,
            atomic_by_update={0: p_recs[:2], 1: p_recs[2:]},
            raw_stream=[],
            filler_records=one_filler,
            byte_lengths=blens,
            tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64,
            source_revision="r",
            provenance="p",
            deduplication="d",
        )


def test_p0_09_p0_10_p0_11_exact_raw_gap_proportional_mixer_and_budget_exact_replay(tmp_path: Path) -> None:  # noqa: PLR0914
    """Verify exact raw gaps, exact num_docs, ProportionalRawMixer, budget-exact replay, and 80-block sim."""
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    # 1. Exact 512-label raw doc closes gap=512 with EMPTY filler pool, and records exact num_docs=4!
    raw_docs = [PackableRecord("fw", f"r{i}", (40,) * 511, atomic=False) for i in range(4)]
    res = pack_block(
        root_dir=tmp_path,
        subdir="main",
        block_id=0,
        updates=2,
        streams=2,
        seq_len=512,
        atomic_by_update={},
        raw_stream=raw_docs,
        filler_records=[],
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r",
        provenance="p",
        deduplication="d",
    )
    assert res.record.num_docs == 4
    assert res.scored_targets == 2048

    # 2. ProportionalRawMixer tracks 50/30/20 shares at EVERY prefix (no FineWeb front-loading!).
    targets = {"fw": 50_000, "dclm": 30_000, "code": 20_000}

    def _make_raw_iter(src_name: str, count: int = 2_000) -> Iterator[PackableRecord]:
        return iter(PackableRecord(src_name, f"{src_name}_{i}", (40,) * 99, atomic=False) for i in range(count))

    iters: dict[str, Iterator[PackableRecord]] = {k: _make_raw_iter(k) for k in targets}
    mixer = ProportionalRawMixer(targets, iters)
    for step in range(1, 1_001):
        rec = mixer.next_fitting(10**9)
        assert rec is not None
        mixer.record_committed(rec)
        if step in {100, 500, 1_000}:
            committed_total = sum(mixer.committed_by_source.values())
            for k, tgt in targets.items():
                actual_share = mixer.committed_by_source[k] / float(committed_total)
                expected_share = tgt / 100_000.0
                assert abs(actual_share - expected_share) < 0.02
    # Premature source exhaustion raises loudly at verify_final_exhaustion.
    short_mixer = ProportionalRawMixer(
        {"fw": 10_000, "dclm": 10_000},
        {"fw": iter([PackableRecord("fw", "x0", (40,) * 99, atomic=False)]), "dclm": iter([PackableRecord("dclm", "y0", (40,) * 99, atomic=False)])},
    )
    for _ in range(2):
        assert short_mixer.next_fitting(10**9) is not None
    assert short_mixer.next_fitting(10**9) is None
    with pytest.raises(RuntimeError, match="exhausted prematurely"):
        short_mixer.verify_final_exhaustion()
    with pytest.raises(ValueError, match="at least one positive"):
        _ = ProportionalRawMixer({"fw": 0}, {})

    # 3. Budget-exact Pass 1 + Pass 2 replay: abundant source does NOT overshoot to 1.75x,
    #    scarce source replays ONLY up to its remaining deficit, tiny budget (< record len) takes 0.
    abundant = [PackableRecord("magpie", f"m{i}", (40,) * 99, atomic=True, kind="chat") for i in range(20)]
    scarce = [PackableRecord("hermes", f"h{i}", (40,) * 99, atomic=True, kind="tool_loop") for i in range(4)]
    tiny_src = [PackableRecord("everyday", "e0", (40,) * 99, atomic=True, kind="chat")]
    _, rep = schedule_atomic_updates_with_report(
        {"magpie": abundant, "hermes": scarce, "everyday": tiny_src},
        total_updates=40,
        streams=4,
        updates_per_block=20,
        seq_len=512,
        budget_by_source={"magpie": 500, "hermes": 600, "everyday": 5},
        max_uses_by_source={"magpie": 2, "hermes": 2, "everyday": 2},
    )
    assert rep.unique_labels_by_source["magpie"] == 500
    assert rep.replay_labels_by_source["magpie"] == 0
    assert rep.unique_labels_by_source["hermes"] == 400
    assert rep.replay_labels_by_source["hermes"] == 200
    assert "everyday" not in rep.total_labels_by_source

    # 4. Full 80-block deterministic dry-run packing simulation (zero binary writes, <0.2s!).
    pending: deque[PackableRecord] = deque()
    sim_targets = {"fw": 80 * 2 * 2 * 128}
    sim_mixer = ProportionalRawMixer(
        sim_targets,
        {"fw": iter(PackableRecord("fw", f"s{i}", (40,) * 127, atomic=False) for i in range(1000))},
    )
    for b_id in range(80):
        sim_res = pack_block(
            root_dir=tmp_path,
            subdir="sim",
            block_id=b_id,
            updates=2,
            streams=2,
            seq_len=128,
            atomic_by_update={},
            raw_stream=sim_mixer,
            filler_records=[],
            byte_lengths=blens,
            tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64,
            source_revision="r",
            provenance="p",
            deduplication="d",
            pending_raw=pending,
            on_commit=sim_mixer.record_committed,
        )
        assert sim_res.scored_targets == 512


def test_p0_07_long_raw_gate_and_tool_loop_kind_gate() -> None:
    # Long-context raw shortage cannot silently redirect to short web (`P0-07`).
    rich_ext = dict.fromkeys(V5_EXT_PPM, 10_000_000)
    short_long = {**rich_ext, "long_fineweb": 0, "long_dclm": 0, "pg19": 0, "long_code": 0}
    with pytest.raises(ValueError, match="long-context raw sources fulfilled only"):
        _ = plan_feasible_phase_quotas("extension", 1_000_000, V5_EXT_PPM, short_long)

    # Zero `kind == "tool_loop"` supply MUST fail even if `local_loops` has non-loop supply (`P0-10`).
    rich_main = dict.fromkeys(V5_MAIN_PPM, 10_000_000)
    with pytest.raises(ValueError, match="zero closed-loop tool"):
        _ = plan_feasible_phase_quotas(
            "main",
            1_000_000,
            V5_MAIN_PPM,
            rich_main,
            closed_tool_loop_supply_by_source={"local_loops": 0},
        )
    # Multi-language code + long_extension L=8192 recipe sum to 1,000,000 and plan cleanly.
    assert sum(V5_LONG_EXT_PPM.values()) == 1_000_000
    rich_le = dict.fromkeys(V5_LONG_EXT_PPM, 10_000_000)
    le_plan = plan_feasible_phase_quotas("long_extension", 1_000_000, V5_LONG_EXT_PPM, rich_le)
    assert sum(le_plan.feasible_targets.values()) == 1_000_000
    assert accept_code_document("fn main() {}", "mit", language="Rust", allowed_languages=V5_CODE_LANGUAGES)
    assert not accept_code_document("<html></html>", "mit", language="HTML", allowed_languages=V5_CODE_LANGUAGES)

    # Post-pack composition gate catches missing placements and missing tool_loop placements.
    plan = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, rich_main)
    with pytest.raises(ValueError, match="placement sum"):
        _ = verify_packed_phase_composition(plan, plan.feasible_targets, [])
    non_loop_pls = [
        AtomicPlacement(0, 0, 0, 1, cnt, s, f"p_{s}", "chat")
        for s, cnt in plan.feasible_targets.items()
        if s in V5_SOURCE_CAPABILITY_CLASS and cnt > 0
    ]
    with pytest.raises(ValueError, match="zero kind=='tool_loop'"):
        _ = verify_packed_phase_composition(plan, plan.feasible_targets, non_loop_pls)


# ---------------------------------------------------------------------------
# P0-12: v5 manifest tamper tests
# ---------------------------------------------------------------------------


def _build_certified_tiny_v5_release(root: Path) -> tuple[str, Tokenizer]:  # noqa: PLR0914
    root.mkdir(parents=True, exist_ok=True)
    tok = train_tiny_v5_tokenizer(384)
    tok_path = root / "tokenizer.json"
    tok.save(str(tok_path))
    tok_sha = sha256_file(tok_path)
    blens = np.full(384, 2, dtype="<u2")
    blens[:32] = 0
    bt_path = root / "token_byte_lengths.bin"
    _ = bt_path.write_bytes(blens.tobytes())
    bt_sha = sha256_file(bt_path)
    recipe_sha = "r" * 64

    def _pack_two(subdir: str, seq_len: int) -> tuple[list[object], str, int, int]:
        raw0 = [PackableRecord("fineweb", f"{subdir}_0_{i}", (40 + i,) * (seq_len - 1), atomic=False) for i in range(4)]
        raw1 = [PackableRecord("fineweb", f"{subdir}_1_{i}", (50 + i,) * (seq_len - 1), atomic=False) for i in range(4)]
        b0 = pack_block(
            root_dir=root, subdir=subdir, block_id=0, updates=2, streams=2, seq_len=seq_len,
            atomic_by_update={}, raw_stream=raw0, filler_records=[], byte_lengths=blens,
            tokenizer_sha256=tok_sha, byte_table_sha256=bt_sha, source_revision=recipe_sha,
            provenance="test", deduplication="test", previous_manifest_sha256=None,
        )
        b1 = pack_block(
            root_dir=root, subdir=subdir, block_id=1, updates=2, streams=2, seq_len=seq_len,
            atomic_by_update={}, raw_stream=raw1, filler_records=[], byte_lengths=blens,
            tokenizer_sha256=tok_sha, byte_table_sha256=bt_sha, source_revision=recipe_sha,
            provenance="test", deduplication="test", previous_manifest_sha256=b0.record.manifest_sha256(),
        )
        b_sha = write_v5_blocks_manifest(root, subdir, [b0, b1])
        return [b0, b1], b_sha, b0.scored_targets + b1.scored_targets, b0.record.utf8_bytes + b1.record.utf8_bytes

    _, m_sha, m_toks, m_bytes = _pack_two("main", 16)
    _, e_sha, e_toks, e_bytes = _pack_two("extension", 16)
    dev_stats = write_v5_raw_eval_split(root / "eval/dev.bin", [[40] * 64], min_labels=32, byte_lengths=blens)
    fin_stats = write_v5_raw_eval_split(root / "eval/final.bin", [[41] * 64], min_labels=32, byte_lengths=blens)
    long_sha = atomic_write_json(
        root / "eval/long_docs.json",
        [asdict(LongDocumentRecord(0, 32, 64, (40,) * 32))],
    )
    cap_rec = EncodedStructuredRecord((40, 41), (False, False), (True, True), "chat")
    dev_cap = write_v5_capability_eval_panel(root / "eval/dev_capability.jsonl", [("magpie", "p0", cap_rec)])
    fin_cap = write_v5_capability_eval_panel(root / "eval/final_capability.jsonl", [("magpie", "p1", cap_rec)])
    fields: dict[str, object] = {
        "schema": "sota_v5",
        "preset_name": "tiny_v5",
        "recipe_sha256": recipe_sha,
        "seed": 42,
        "vocab_size": 384,
        "eod_token_id": EOD_ID,
        "tokenizer_sha256": tok_sha,
        "byte_table_sha256": bt_sha,
        "main_blocks_sha256": m_sha,
        "extension_blocks_sha256": e_sha,
        "main_tokens": m_toks,
        "main_utf8_bytes": m_bytes,
        "extension_tokens": e_toks,
        "extension_utf8_bytes": e_bytes,
        "dev_stats": asdict(dev_stats),
        "final_stats": asdict(fin_stats),
        "dev_capability_panel": dev_cap,
        "final_capability_panel": fin_cap,
        "long_eval_docs": 1,
        "long_docs_sha256": long_sha,
    }
    root_sha = write_v5_root_manifest(root, fields)
    _ = write_v5_complete_marker(root, fields, root_sha)
    return root_sha, tok


def test_p0_12_v5_manifest_rejects_tampered_release_files(tmp_path: Path) -> None:
    """Deleted COMPLETE.json, shortened blocks, swapped tokenizer, and zeroed byte table fail verification."""
    root = tmp_path / "rel"
    root_sha, _ = _build_certified_tiny_v5_release(root)
    verified = verify_corpus_manifest(root, phase="main", verify_train=True, require_complete=True)
    assert verified.train.sha256 == root_sha

    # 1. Deleted COMPLETE.json
    comp = root / "COMPLETE.json"
    comp_bytes = comp.read_bytes()
    comp.unlink()
    with pytest.raises(ValueError, match=r"COMPLETE\.json"):
        _ = verify_corpus_manifest(root, phase="main")
    _ = comp.write_bytes(comp_bytes)

    # 2. Shortened main/blocks.json (last block dropped)
    bpath = root / "main/blocks.json"
    orig_b = bpath.read_text(encoding="utf-8")
    blks = cast("list[object]", json.loads(orig_b))
    _ = bpath.write_text(json.dumps(blks[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match=r"blocks\.json"):
        _ = verify_corpus_manifest(root, phase="main")
    _ = bpath.write_text(orig_b, encoding="utf-8")

    # 3. Swapped tokenizer.json
    tpath = root / "tokenizer.json"
    orig_t = tpath.read_bytes()
    _ = tpath.write_bytes(b"{}")
    with pytest.raises(ValueError, match=r"tokenizer\.json"):
        _ = verify_corpus_manifest(root, phase="main")
    _ = tpath.write_bytes(orig_t)

    # 4. Zeroed token_byte_lengths.bin
    btpath = root / "token_byte_lengths.bin"
    orig_bt = btpath.read_bytes()
    _ = btpath.write_bytes(b"\x00" * len(orig_bt))
    with pytest.raises(ValueError, match=r"token_byte_lengths\.bin"):
        _ = verify_corpus_manifest(root, phase="main")
    _ = btpath.write_bytes(orig_bt)


# ---------------------------------------------------------------------------
# P0-14, P0-15, P1-09, P1-12: Exposure-invariant 717M schedules & smoke alignment
# ---------------------------------------------------------------------------


def test_p0_14_p0_15_p1_09_p1_12_717m_schedules_ga_invariance_and_lr_sweep() -> None:
    smoke_corpus = build_v5_preset("smoke_v5")
    arch_c6, smoke_sched = resolve_717m_preset("717m_smoke")
    assert smoke_corpus.main_updates == smoke_sched.main_updates == 40
    assert smoke_corpus.ext_updates == smoke_sched.ext_updates == 16
    assert smoke_corpus.dev_raw_targets == smoke_sched.eval_tokens == 131_072

    # Promote C8 and 14L directly to 7B and 21B!
    arch_c8, sched_7b = resolve_717m_preset("717m_7b", arch_override="c8")
    arch_14l, sched_21b = resolve_717m_preset("717m_21b", arch_override="14l")
    assert build_717m_aro_cfg(arch_c8).num_channels == 8
    assert build_717m_aro_cfg(arch_14l).n_layers == 14

    # GA4 (65,536) and GA8 (131,072) produce IDENTICAL token exposure, warmup, cooldown, and eval_tokens!
    for sched in (resolve_717m_preset("717m_pilot_c6")[1], sched_7b, sched_21b):
        s64 = make_717m_phase_spec(arch_c6, sched, run_name="r", corpus_subdir="scaling_v5/s/b01", phase="main", global_batch_tokens=65_536)
        s128 = make_717m_phase_spec(arch_c6, sched, run_name="r", corpus_subdir="scaling_v5/s/b01", phase="main", global_batch_tokens=131_072)
        assert s64.target_steps * 65_536 == s128.target_steps * 131_072
        assert s64.warmup_steps * 65_536 == s128.warmup_steps * 131_072
        assert s64.cooldown_steps * 65_536 == s128.cooldown_steps * 131_072
        assert s64.eval_tokens == s128.eval_tokens
        assert dev_eval_shape(s64)[0] * dev_eval_shape(s64)[1] == dev_eval_shape(s128)[0] * dev_eval_shape(s128)[1]
        assert s64.milestone_steps[-1] == s64.target_steps
        assert s128.milestone_steps[-1] == s128.target_steps

    # 7B extension ends at exact target_steps in milestones even when not divisible by segment_steps!
    ext_7b = make_717m_phase_spec(arch_c6, sched_7b, run_name="r_ext", corpus_subdir="scaling_v5/s/b01", phase="extension")
    assert ext_7b.milestone_steps[-1] == ext_7b.target_steps == 106_800
    assert ext_7b.segment_steps == 4_000  # Safe under 14,400s Modal timeout

    # Invalid non-65k global_batch_tokens rejected.
    with pytest.raises(ValueError, match="65536"):
        _ = make_717m_phase_spec(arch_c6, sched_7b, run_name="r", corpus_subdir="scaling_v5/s/b01", phase="main", global_batch_tokens=32_768)

    # Collision-resistant LR sweep names distinguish 0.0036 vs 0.0044!
    p1 = make_717m_phase_spec(ARCH_717M_SPECS["c6"], sched_7b, run_name="b", corpus_subdir="scaling_v5/s/b01", phase="main", peak_lr=0.0036).to_payload()
    p2 = make_717m_phase_spec(ARCH_717M_SPECS["c6"], sched_7b, run_name="b", corpus_subdir="scaling_v5/s/b01", phase="main", peak_lr=0.0044).to_payload()
    assert lr_sweep_run_name("b", 0.0036, p1) != lr_sweep_run_name("b", 0.0044, p2)


# ---------------------------------------------------------------------------
# P0-16, P0-17, P1-10, P1-13: Adversarial resume lineage + crash receipt + exact BPB
# ---------------------------------------------------------------------------


def test_p0_16_p0_17_p1_13_adversarial_resume_lineage_and_failure_receipt(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    corpus_dir = data_root / "tiny_v5"
    _ = _build_certified_tiny_v5_release(corpus_dir)
    out_root = tmp_path / "runs"

    cfg = asdict(
        AROLMConfig(
            vocab_size=384, eod_token_id=0, max_seq_len=16, n_layers=1,
            scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
            scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
            emergent_frame_dim=4, readout_log2_power=4,
        )
    )
    base = ScalingJobSpec(
        run_name="r_main", model_kind="aro", model_cfg=cfg, corpus_subdir="tiny_v5",
        corpus_phase="main", target_steps=2, segment_steps=2, microbatch_size=2,
        grad_accum_steps=1, seq_len=16, peak_lr=1e-3, warmup_steps=1,
        optimizer_mode="adamw", eval_every=1, eval_batches=1, eval_tokens=32,
        use_cuda_graph=False, batch_reader_mode="strided",
    )
    first = run_scaling_segment(base, data_root=data_root, output_root=out_root, device="cpu")
    assert first.completed is True
    # eval_tokens=32 over dev.bin `[0, 40 x 64, 0]`: 32 ordinary 2-byte targets, no EOD targets.
    assert first.dev_scored_targets == 32
    assert first.dev_scored_utf8_bytes == 64
    assert first.history[-1].dev_bpb_kind == "exact_target_bytes"
    assert first.lineage_sha256 == compute_run_lineage_sha256(
        base, verify_corpus_manifest(corpus_dir, phase="main", verify_train=False)
    )

    # Changing phase without reset_data_cursor=True MUST fail!
    with pytest.raises(ValueError, match="reset_data_cursor=True"):
        _ = run_scaling_segment(
            replace(base, run_name="r_ext", corpus_phase="extension", target_steps=4, resume_from="r_main/resume_latest.pt"),
            data_root=data_root, output_root=out_root, device="cpu",
        )
    # Overshot target_steps (< resumed_step) MUST fail!
    with pytest.raises(ValueError, match="overshoots"):
        _ = run_scaling_segment(
            replace(base, target_steps=1, resume_from="r_main/resume_latest.pt"),
            data_root=data_root, output_root=out_root, device="cpu",
        )
    # Adversarial 5: valid main -> extension transition succeeds AND records parent_checkpoint_sha256!
    ext_res = run_scaling_segment(
        replace(
            base,
            run_name="r_ext",
            corpus_phase="extension",
            target_steps=4,
            segment_steps=2,
            resume_from="r_main/resume_latest.pt",
            reset_data_cursor=True,
        ),
        data_root=data_root, output_root=out_root, device="cpu",
    )
    assert ext_res.completed is True
    assert ext_res.end_step == 4
    assert ext_res.parent_checkpoint_sha256 is not None
    assert len(ext_res.parent_checkpoint_sha256) == 64

    # Adversarial 6: crash during segment writes structured `failure.json` receipt!
    with pytest.raises(ValueError, match="usable updates"):
        _ = run_scaling_segment(
            replace(base, run_name="fail_run", target_steps=999, segment_steps=999),
            data_root=data_root, output_root=out_root, device="cpu",
        )
    fail_doc = cast("dict[str, object]", json.loads((out_root / "fail_run/failure.json").read_text(encoding="utf-8")))
    assert fail_doc["error_type"] == "ValueError"
    assert fail_doc["run_name"] == "fail_run"


# ---------------------------------------------------------------------------
# P1-01, P1-04, P1-06, P1-07, P1-08, Zero-Transcendentals Audit
# ---------------------------------------------------------------------------


def test_p1_01_p1_04_compact_mmap_firewall_and_pinned_benchmark_registry(tmp_path: Path) -> None:
    assert len(PINNED_BENCHMARK_SPECS) == 13
    assert all(len(s.hf_revision) == 40 for s in PINNED_BENCHMARK_SPECS)
    assert len(benchmark_registry_sha256()) == 64
    # SciQ distractors & HellaSwag cleaned activity_label prompt are both extracted.
    sciq_spans = extract_firewall_spans(
        "sciq",
        {
            "support": "Gravity pulls objects down.",
            "question": "What force keeps planets in orbit?",
            "correct_answer": "gravity",
            "distractor1": "magnetism",
            "distractor2": "friction",
            "distractor3": "buoyancy",
        },
    )
    assert "magnetism" in sciq_spans.fields
    hs_spans = extract_firewall_spans(
        "hellaswag",
        {
            "activity_label": "Baking",
            "ctx": "a person mixes flour",
            "ctx_a": "a person mixes",
            "ctx_b": "flour [title] carefully",
            "endings": ["into a bowl", "on the roof"],
            "label": "0",
        },
    )
    assert any("Baking:" in f for f in hs_spans.fields)
    with pytest.raises(RuntimeError, match="expected_min_rows"):
        validate_benchmark_rows(BENCHMARK_SPECS_BY_TASK["sciq"], [{"question": "x"}])

    # Compact binary firewall save/load round-trip preserves 13-gram, short, math, and code hits!
    fw = BenchmarkFirewall(ngram_words=13)
    long_bench = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    _ = fw.add_benchmark_record(
        "t_bench",
        [long_bench, "alpha beta gamma delta epsilon zeta"],
        math_spans=["12 + 34 * 56 - 78 = 1838"],
        code_spans=["def solve(x, y): return x * y + 1"],
    )
    _ = fw.save_binary(tmp_path / "fw_bin")
    fw.close()

    loaded = BenchmarkFirewall.load_binary(tmp_path / "fw_bin", verify_hashes=True)
    try:
        assert loaded.match_task(f"prefix {long_bench} suffix") == "t_bench"
        assert loaded.match_task("before alpha beta gamma delta epsilon zeta after") == "t_bench"
        assert loaded.match_task("problem: 12 + 34 * 56 - 78 = 1838 done") == "t_bench"
        assert loaded.match_task("def solve(x, y): return x * y + 1") == "t_bench"
        assert loaded.match_task("completely unrelated clean training text here") is None
    finally:
        loaded.close()

    # Tool declaration parameter schemas are included in conv_firewall_text!
    conv = ChatConversation(
        turns=(
            ChatTurn(
                role="system",
                tools=(ToolDeclaration("fn", "desc", {"type": "object", "properties": {"secret_param_key": {"type": "string"}}}),),
            ),
            ChatTurn(role="user", content="hi"),
            ChatTurn(role="assistant", content="hello"),
        )
    )
    assert "secret_param_key" in conv_firewall_text(conv)


def test_p1_06_capability_panel_scorer_and_raw_eval_accounting(tmp_path: Path) -> None:
    cfg = AROLMConfig(
        vocab_size=384, eod_token_id=0, max_seq_len=64, n_layers=1,
        scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
        scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
        emergent_frame_dim=4, readout_log2_power=4,
    )
    model = AROLanguageModel(cfg).float().eval()
    recs = [
        ("magpie", "p0", EncodedStructuredRecord((1, 40, 2, 1, 41, 2), (True, False, True, True, False, True), (False, False, False, False, True, False), "chat")),
        ("code_psm", "p1", EncodedStructuredRecord((15, 40, 16, 41, 17, 42), (True, False, True, False, True, False), (False, False, False, False, False, True), "fim_psm")),
    ]
    panel_path = tmp_path / "dev_cap.jsonl"
    meta = write_v5_capability_eval_panel(panel_path, recs, min_per_kind={"chat": 1, "fim_psm": 1})
    assert meta["count"] == 2
    rows = [cast("dict[str, object]", json.loads(ln)) for ln in panel_path.read_text(encoding="utf-8").splitlines()]
    assert "middle_mask" in rows[1]
    scored = evaluate_capability_panel(model, rows)
    assert scored["count"] == 2
    by_kind = cast("dict[str, dict[str, object]]", scored["by_kind"])
    assert set(by_kind.keys()) == {"chat", "fim_psm"}
    assert float(str(by_kind["fim_psm"]["payload_nll"])) > 0.0
    # Control tokens include the closing EOD target; payload tokens are exactly the masked positions.
    assert (by_kind["chat"]["control_tokens"], by_kind["chat"]["payload_tokens"]) == (5, 1)
    assert (by_kind["fim_psm"]["control_tokens"], by_kind["fim_psm"]["payload_tokens"]) == (4, 1)

    # exact_masked_text_bpb on-device single-sync check
    blens = [0] * 32 + [2] * (384 - 32)
    data = torch.tensor([0] + [40, 41, 42, 0] * 16, dtype=torch.long)
    m = exact_masked_text_bpb(model, data, blens, n_batches=1, batch_size=2, seq_len=16)
    # 32 targets `data[1:33]` follow the pattern 40, 41, 42, 0: the 8 EOD targets are excluded.
    assert m.scored_targets == 24
    assert m.scored_utf8_bytes == 48

    # Raw eval mixer accounting tracks realized labels accurately.
    gen, realized = mix_raw_eval_docs_with_accounting(
        {"a": [np.full(9, 40, dtype="<u2")] * 5, "b": [np.full(9, 41, dtype="<u2")] * 5},
        {"a": 500_000, "b": 500_000},
    )
    _ = list(gen)
    assert realized == {"a": 50, "b": 50}


def test_p1_07_tool_supervision_validation_rejects_corruption() -> None:
    # 1. Response explicitly naming tool `b` after calling tool `a` MUST be rejected!
    mismatched_row = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "run a"},
            {"role": "assistant", "content": '<tool_call>{"name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '{"name":"b","content":4}'},
            {"role": "assistant", "content": "done"},
        ]
    }
    assert adapt_smoltalk2_row(mismatched_row, require_closed_tool_loop=True) is None

    # 2. Matching Hermes response envelope unwraps cleanly instead of double-nesting!
    matched_row = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "run a"},
            {"role": "assistant", "content": '<tool_call>{"name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '{"name":"a","content":4}'},
            {"role": "assistant", "content": "result is 4"},
        ]
    }
    adapted = adapt_smoltalk2_row(matched_row, require_closed_tool_loop=True)
    assert adapted is not None
    assert adapted.turns[3].tool_responses[0].content == 4

    # 3. Prose outside <tool_call> tags MUST be rejected!
    prose_outside = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "run a"},
            {"role": "assistant", "content": 'Sure, calling now: <tool_call>{"name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": "4"},
            {"role": "assistant", "content": "done"},
        ]
    }
    assert adapt_smoltalk2_row(prose_outside, require_closed_tool_loop=True) is None

    # 4. Missing final_answer.answer MUST be rejected (not turned into "null")!
    null_final = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"final_answer","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": '<tool_call>{"name":"final_answer","arguments":{}}</tool_call>'},
        ]
    }
    assert adapt_smoltalk2_row(null_final, translate_smolagents_final_answer=True) is None

    # 5. Assistant tool-call turn truncated before <|/tool_call|> stops on max_tokens with no calls.
    tok = train_tiny_v5_tokenizer(384)
    rec = render_conversation(tok, adapted)
    gen_start = len(render_generation_prefix(tok, adapted.turns[:2]))
    call_close = rec.body_ids.index(TOOL_CALL_CLOSE_ID, gen_start)
    btable = token_id_byte_table(tok)
    full_turn = parse_assistant_turn_ids(rec.body_ids[gen_start : call_close + 2], btable)
    assert full_turn.stop_reason == "im_end"
    assert [c.name for c in full_turn.tool_calls] == ["a"]
    parsed = parse_assistant_turn_ids(rec.body_ids[gen_start:call_close], btable)
    assert parsed.stop_reason == "max_tokens"
    assert parsed.tool_calls == ()


def test_zero_transcendentals_ast_audit_in_triton_kernels() -> None:
    """Automated AST audit enforcing the §7.5 zero-transcendentals boundary across all Triton kernels."""
    forbidden_funcs = {"exp", "exp2", "sin", "cos", "tan", "tanh", "sinh", "cosh", "erf", "sigmoid", "silu", "gelu", "softmax"}
    aro_dir = Path(__file__).resolve().parents[1] / "src" / "aro"
    for py_file in sorted(aro_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_triton = any(
                (isinstance(d, ast.Attribute) and d.attr in {"jit", "autotune"})
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in {"jit", "autotune"})
                for d in node.decorator_list
            )
            if not is_triton:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    assert attr not in forbidden_funcs, f"Forbidden transcendental {attr!r} in {py_file.name}:{node.name}"
                    if attr in {"log", "log2"}:
                        assert node.name == "_vocab_alg_gap_nll_fwd_kernel", (
                            f"Unexpected log call in Triton kernel {py_file.name}:{node.name}"
                        )


def _digest(label: str) -> bytes:
    return hashlib.blake2b(label.encode(), digest_size=16).digest()


def _doc(label: str, body_len: int, *, token: int = 40, split: str = "train", kind: str = "raw") -> tuple[list[int], bytes, bytes, str, str]:
    """One staged document whose content and group digests both derive from the label."""
    return [token] * body_len, _digest(label), _digest(label), split, kind


def _tiny_cfg(max_seq_len: int = 16) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=384, eod_token_id=0, max_seq_len=max_seq_len, n_layers=1,
        scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
        scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
        emergent_frame_dim=4, readout_log2_power=4,
    )


def _tiny_spec(run_name: str, *, max_seq_len: int = 16) -> ScalingJobSpec:
    return ScalingJobSpec(
        run_name=run_name, model_kind="aro", model_cfg=asdict(_tiny_cfg(max_seq_len)), corpus_subdir="tiny_v5",
        corpus_phase="main", target_steps=2, segment_steps=2, microbatch_size=2,
        grad_accum_steps=1, seq_len=16, peak_lr=1e-3, warmup_steps=1,
        optimizer_mode="adamw", eval_every=1, eval_batches=1, eval_tokens=32,
        use_cuda_graph=False, batch_reader_mode="strided",
    )


TINY_BYTE_LENGTHS = np.full(128, 2, dtype=np.uint16)
TINY_BYTE_LENGTHS[:32] = 0


def _raw(name: str, label_len: int, source: str = "fw", token: int = 40) -> PackableRecord:
    return PackableRecord(source, name, (token,) * (label_len - 1), atomic=False)


def _chat(name: str, label_len: int) -> PackableRecord:
    return PackableRecord("chat", name, (45,) * (label_len - 1), atomic=True, kind="chat")


def _pack16(  # noqa: PLR0913
    root: Path,
    subdir: str,
    *,
    updates: int,
    streams: int = 1,
    atomic: dict[int, list[PackableRecord]] | None = None,
    raw: list[PackableRecord] | None = None,
    fillers: LengthIndexedFillerPool | None = None,
    pending: deque[PackableRecord] | None = None,
) -> PackedBlockResult:
    """Pack one seq_len=16 block with placeholder provenance."""
    return pack_block(
        root_dir=root, subdir=subdir, block_id=0, updates=updates, streams=streams, seq_len=16,
        atomic_by_update=atomic or {}, raw_stream=raw or [],
        filler_records=fillers if fillers is not None else LengthIndexedFillerPool([]),
        byte_lengths=TINY_BYTE_LENGTHS, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d", pending_raw=pending,
    )


def _cap_placements(actual: Mapping[str, int]) -> list[AtomicPlacement]:
    """One atomic placement per capability source carrying that source's whole packed count."""
    return [
        AtomicPlacement(0, 0, 0, 1, cnt, s, f"p_{s}", "tool_loop" if s in {"local_loops", "hermes", "smolagents"} else "chat")
        for s, cnt in actual.items()
        if s in V5_SOURCE_CAPABILITY_CLASS and cnt > 0
    ]


@pytest.mark.parametrize(
    ("task", "row", "expected"),
    [
        ("lambada_openai", {"text": "hello world"}, BenchmarkFirewallSpans(fields=("hello world",), disambiguated_pairs=(), math_spans=(), code_spans=())),
        ("piqa", {"goal": "g", "sol1": "a", "sol2": "b"}, BenchmarkFirewallSpans(
            fields=("g", "a", "b"),
            disambiguated_pairs=("g a", "g b", "Goal: g Solution: a", "Goal: g Solution: b", "Question: g\nAnswer: a", "Question: g\nAnswer: b"),
            math_spans=(), code_spans=(),
        )),
        ("arc_easy", {"question": "q", "choices": {"text": ["a", "b"]}}, BenchmarkFirewallSpans(
            fields=("q", "a", "b"), disambiguated_pairs=("q a", "q b", "Question: q\nAnswer: a", "Question: q\nAnswer: b"), math_spans=(), code_spans=(),
        )),
        ("winogrande", {"sentence": "A _ B", "option1": "x", "option2": "y"}, BenchmarkFirewallSpans(
            fields=("A _ B", "A x B", "A y B"), disambiguated_pairs=(), math_spans=(), code_spans=(),
        )),
        ("boolq", {"passage": "p", "question": "q"}, BenchmarkFirewallSpans(
            fields=("p", "q"),
            disambiguated_pairs=("p q", "q yes", "q no", "p\nQuestion: q\nAnswer: yes", "p\nQuestion: q\nAnswer: no"),
            math_spans=(), code_spans=(),
        )),
        ("gsm8k", {"question": "2+2", "answer": "4"}, BenchmarkFirewallSpans(
            fields=("2+2", "4"), disambiguated_pairs=("2+2 4",), math_spans=("2+2", "4"), code_spans=(),
        )),
        ("openai_humaneval", {"prompt": "def f():", "canonical_solution": "return 1", "test": "assert f()==1"}, BenchmarkFirewallSpans(
            fields=("def f():", "return 1"), disambiguated_pairs=(), math_spans=(),
            code_spans=("def f():", "return 1", "def f():\nreturn 1", "assert f()==1"),
        )),
        ("pg19_val", {"text": "book"}, BenchmarkFirewallSpans(fields=("book",), disambiguated_pairs=(), math_spans=(), code_spans=())),
    ],
)
def test_firewall_spans_per_benchmark(task: str, row: dict[str, object], expected: BenchmarkFirewallSpans) -> None:
    assert extract_firewall_spans(task, row) == expected


def test_firewall_spans_reject_unknown_task() -> None:
    with pytest.raises(ValueError, match="Unknown benchmark task"):
        _ = extract_firewall_spans("unknown_task", {})


def test_benchmark_rows_need_every_required_column() -> None:
    spec_he = BENCHMARK_SPECS_BY_TASK["openai_humaneval"]
    full_row = {"prompt": "x", "canonical_solution": "y", "test": "z"}
    validate_benchmark_rows(spec_he, [full_row] * spec_he.expected_min_rows)
    with pytest.raises(RuntimeError, match="missing required columns"):
        validate_benchmark_rows(spec_he, [{"prompt": "x"}] * spec_he.expected_min_rows)


def test_filler_pool_refills_from_stage_and_shares_the_blocked_set_with_the_iterator(tmp_path: Path) -> None:
    sdir = tmp_path / "stage_refill"
    _write_staged_shard(sdir, [_doc(f"rf_{i}", 99, token=40 + (i % 5)) for i in range(6)])
    bc: set[bytes] = set()
    bg: set[bytes] = set()
    pool, _ = build_non_destructive_filler_pool(
        {"fw": [sdir]}, blocked_content=bc, blocked_groups=bg, min_label_len=65, max_label_len=150, per_len_cap=1,
        max_labels_by_source={"fw": 10**9}, group_by_parent_id_out={},
    )
    assert pool.total_docs == 1
    first = pool.pop_exact(100)
    # The pool held one 100-label doc; the second request refills from the stage.
    refilled = pool.pop_exact(100)
    assert len(first) == len(refilled) == 1
    assert first[0].parent_id != refilled[0].parent_id
    assert len(bc) == 2
    meta_rf: dict[int, tuple[bytes, bytes, bool]] = {}
    rc_rf: set[bytes] = set()
    rg_rf: set[bytes] = set()
    committed = list(iter_staged_uncommitted([sdir], "fw", blocked_content=bc, blocked_groups=bg, record_meta_out=meta_rf, blocked_rendered=set(), reserved_content=rc_rf, reserved_groups=rg_rf, min_label_len=65, max_label_len=150))
    for rec_rf in committed:
        commit_staged_record(rec_rf, meta_rf, bc, bg, reserved_content=rc_rf, reserved_groups=rg_rf)
    assert len(committed) == 4
    assert bc == {_digest(f"rf_{i}") for i in range(6)}


def test_stage_receipt_is_invalid_when_missing_or_an_output_changes(tmp_path: Path) -> None:
    assert load_valid_stage_receipt(tmp_path / "missing.json", expected_build_spec_sha256="x", base_dir=tmp_path) is None
    f_out = tmp_path / "a.txt"
    _ = f_out.write_text("v1", encoding="utf-8")
    r_p = tmp_path / "r.json"
    _ = write_stage_receipt(r_p, build_spec_sha256="s1", output_files={"a.txt": f_out}, payload={})
    assert load_valid_stage_receipt(r_p, expected_build_spec_sha256="s1", base_dir=tmp_path) is not None
    _ = f_out.write_text("tampered", encoding="utf-8")
    assert load_valid_stage_receipt(r_p, expected_build_spec_sha256="s1", base_dir=tmp_path) is None


@pytest.mark.parametrize(
    ("docs", "budget", "expected"),
    [
        (["abc", "def"], 3, (["abc"], 3)),
        (["café world"], 5, (["café"], 5)),
    ],
)
def test_utf8_byte_prefix_stops_at_the_byte_budget(docs: list[str], budget: int, expected: tuple[list[str], int]) -> None:
    assert collect_exact_utf8_byte_prefix(docs, budget) == expected


def test_extension_pg19_shortfall_moves_to_long_code() -> None:
    rich_ext = dict.fromkeys(V5_EXT_PPM, 10_000_000)
    full = plan_feasible_phase_quotas("extension", 1_000_000, V5_EXT_PPM, rich_ext).feasible_targets
    short = plan_feasible_phase_quotas("extension", 1_000_000, V5_EXT_PPM, {**rich_ext, "pg19": 100_000})
    assert short.long_raw_fulfillment == pytest.approx(1.0)
    shortfall = full["pg19"] - 100_000
    assert short.feasible_targets == {**full, "pg19": 100_000, "long_code": full["long_code"] + shortfall}


def test_quota_smaller_than_one_record_moves_to_the_same_class() -> None:
    rich_main = dict.fromkeys(V5_MAIN_PPM, 10_000_000)
    full = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, rich_main).feasible_targets
    tiny = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, rich_main, min_record_len_by_source={"everyday": 50})
    assert full["everyday"] < 50
    assert tiny.feasible_targets == {**full, "everyday": 0, "magpie": full["magpie"] + full["everyday"]}


def test_long_extension_reasoning_shortfall_moves_within_its_class() -> None:
    rich = dict.fromkeys(V5_LONG_EXT_PPM, 10_000_000)
    full = plan_feasible_phase_quotas("long_extension", 1_000_000, V5_LONG_EXT_PPM, rich).feasible_targets
    short = plan_feasible_phase_quotas("long_extension", 1_000_000, V5_LONG_EXT_PPM, {**rich, "openthoughts": 50_000})
    moved = full["openthoughts"] - 50_000
    assert short.feasible_targets == {**full, "openthoughts": 50_000, "multiturn_think": full["multiturn_think"] + moved}


def test_quota_planner_cannot_redirect_without_a_raw_fallback() -> None:
    with pytest.raises(ValueError, match="cannot redirect"):
        _ = plan_feasible_phase_quotas(
            "main", 10_000, {"wikipedia": 800_000, "local_loops": 200_000},
            {"wikipedia": 50_000, "local_loops": 1_800},
        )


def test_capability_panel_writer_rejects_empty_or_underfilled_panels(tmp_path: Path) -> None:
    rec_chat = EncodedStructuredRecord((40,), (False,), (True,), "chat")
    ok = write_v5_capability_eval_panel(tmp_path / "ok.jsonl", [("m", "p0", rec_chat)], min_per_kind={"chat": 1})
    assert (ok["count"], ok["by_kind"]) == (1, {"chat": 1})
    with pytest.raises(ValueError, match="cannot be empty"):
        _ = write_v5_capability_eval_panel(tmp_path / "empty.jsonl", [])
    with pytest.raises(ValueError, match="per-kind minimums"):
        _ = write_v5_capability_eval_panel(tmp_path / "bad_panel.jsonl", [("m", "p0", rec_chat)], min_per_kind={"fim_psm": 1})


@pytest.fixture(scope="module")
def ext_plan() -> FeasibleQuotaPlan:
    return plan_feasible_phase_quotas("extension", 1_000_000, V5_EXT_PPM, dict.fromkeys(V5_EXT_PPM, 10_000_000))


@pytest.fixture(scope="module")
def small_main_plan() -> FeasibleQuotaPlan:
    return plan_feasible_phase_quotas(
        "main", 10_000, {"fineweb": 800_000, "dclm": 100_000, "local_loops": 100_000},
        {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000},
    )


def test_packed_composition_report_for_an_exact_pack(ext_plan: FeasibleQuotaPlan, small_main_plan: FeasibleQuotaPlan) -> None:
    t = ext_plan.feasible_targets
    rep = verify_packed_phase_composition(ext_plan, t, _cap_placements(t))
    assert rep["closed_loop_targets"] == t["hermes"] + t["local_loops"] + t["smolagents"]
    assert rep["actual_class_fulfillment"] == {"chat": 1.0, "reasoning": 1.0, "tools": 1.0, "fim_psm": 1.0}
    assert rep["max_raw_abs_share_drift"] == pytest.approx(0.0)
    # Classes with no planned targets are left out of the fulfilment report.
    small = small_main_plan.feasible_targets
    rep_small = verify_packed_phase_composition(small_main_plan, small, _cap_placements(small))
    assert rep_small["actual_class_fulfillment"] == {"tools": 1.0}
    assert rep_small["closed_loop_targets"] == small["local_loops"]


def _moved(targets: Mapping[str, int], src: str, dst: str, amount: int | None = None) -> dict[str, int]:
    n = targets[src] if amount is None else amount
    return {**targets, src: targets[src] - n, dst: targets[dst] + n}


@pytest.mark.parametrize(
    ("src", "dst", "amount", "match"),
    [
        pytest.param("magpie", "fineweb", None, "post-pack capability class", id="capability-shortfall"),
        pytest.param("dclm", "fineweb", 50_000, "raw source 'dclm' drifted", id="raw-share-drift"),
        pytest.param("long_fineweb", "fineweb", None, "post-pack long-context raw", id="long-raw-shortfall"),
    ],
)
def test_packed_composition_rejects_targets_moved_between_sources(
    ext_plan: FeasibleQuotaPlan, src: str, dst: str, amount: int | None, match: str
) -> None:
    actual = _moved(ext_plan.feasible_targets, src, dst, amount)
    assert sum(actual.values()) == sum(ext_plan.feasible_targets.values())
    with pytest.raises(ValueError, match=match):
        _ = verify_packed_phase_composition(ext_plan, actual, _cap_placements(actual))


def test_packed_composition_rejects_a_different_total(ext_plan: FeasibleQuotaPlan) -> None:
    with pytest.raises(ValueError, match="packed"):
        _ = verify_packed_phase_composition(ext_plan, {"fineweb": 1}, [])


@pytest.mark.parametrize(
    ("actual", "placements", "match"),
    [
        pytest.param({"fineweb": 9_001, "dclm": -1, "local_loops": 1_000}, None, "negative target count", id="negative-count"),
        pytest.param(None, [AtomicPlacement(0, 0, 0, 1, 100, "hermes", "p", "tool_loop")], "zero-budget/unplanned source", id="unplanned-source"),
        pytest.param({"fineweb": 7_000, "dclm": 1_000, "local_loops": 2_000}, None, "exceeded budget", id="over-budget"),
    ],
)
def test_packed_composition_rejects_invalid_counts_and_placements(
    small_main_plan: FeasibleQuotaPlan,
    actual: dict[str, int] | None,
    placements: list[AtomicPlacement] | None,
    match: str,
) -> None:
    counts = small_main_plan.feasible_targets if actual is None else actual
    pls = _cap_placements(counts) if placements is None else placements
    with pytest.raises(ValueError, match=match):
        _ = verify_packed_phase_composition(small_main_plan, counts, pls)


def test_717m_presets_reject_unknown_names() -> None:
    assert resolve_717m_preset("717m_7b")[0] is not None
    with pytest.raises(ValueError, match="Unsupported preset"):
        _ = resolve_717m_preset("unknown_preset")
    with pytest.raises(ValueError, match="Unsupported arch"):
        _ = resolve_717m_preset("717m_7b", arch_override="c99")


def test_717m_phase_spec_validation_and_milestone_override() -> None:
    arch, sched = resolve_717m_preset("717m_smoke")
    ok = make_717m_phase_spec(arch, sched, run_name="ok", corpus_subdir="scaling_v5/s/b01", phase="main")
    assert ok.grad_accum_steps * ok.microbatch_size * ok.seq_len == 65_536
    with pytest.raises(ValueError, match="must be divisible by reads_per_step"):
        _ = make_717m_phase_spec(
            arch, sched, run_name="bad", corpus_subdir="scaling_v5/s/b01", phase="main", global_batch_tokens=65_536 * 3,
        )
    sw_spec = make_717m_phase_spec(
        arch, resolve_717m_preset("717m_7b")[1], run_name="sw", corpus_subdir="scaling_v5/s/b01",
        phase="main", target_updates_override=100,
    )
    assert (sw_spec.target_steps, sw_spec.milestone_steps) == (100, (100,))
    arch_p, sched_p = resolve_717m_preset("717m_pilot_c6")
    with pytest.raises(ValueError, match="ext_updates=0"):
        _ = make_717m_phase_spec(arch_p, sched_p, run_name="r", corpus_subdir="s/b/01", phase="extension")
    with pytest.raises(ValueError, match="long_ext_updates=0"):
        _ = make_717m_phase_spec(arch_p, sched_p, run_name="r", corpus_subdir="s/b/01", phase="long_extension")


FIM_PANEL_RECORD: dict[str, object] = {
    "kind": "fim_psm", "body_ids": [40] * 6, "control_mask": [True, False, False, False, False, False],
    "assistant_payload_mask": [False, True, True, False, False, False], "middle_mask": [False, True, True, False, False, False],
}


@pytest.mark.parametrize(
    ("override", "match"),
    [
        pytest.param({"control_mask": [True]}, "mask length mismatch", id="short-control-mask"),
        pytest.param({"middle_mask": [True]}, "middle_mask length mismatch", id="short-middle-mask"),
        pytest.param({"middle_mask": None}, "missing mandatory middle_mask", id="missing-middle-mask"),
        pytest.param({"middle_mask": [False, False, False, True, True, False]}, "middle_mask disagrees", id="middle-mask-elsewhere"),
    ],
)
def test_capability_panel_rejects_malformed_records(override: dict[str, object], match: str) -> None:
    model = AROLanguageModel(_tiny_cfg()).float().eval()
    rep = evaluate_capability_panel(model, [FIM_PANEL_RECORD])
    assert (rep["scored_count"], rep["control_tokens"], rep["payload_tokens"]) == (1, 2, 2)
    bad = {k: v for k, v in {**FIM_PANEL_RECORD, **override}.items() if v is not None}
    with pytest.raises(ValueError, match=match):
        _ = evaluate_capability_panel(model, [bad])


def test_capability_panel_needs_records_and_skips_ones_longer_than_the_context() -> None:
    model = AROLanguageModel(_tiny_cfg(max_seq_len=8)).float().eval()
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_capability_panel(model, [])
    panel_skip = evaluate_capability_panel(
        model,
        [
            {"kind": "chat", "body_ids": [40] * 10, "control_mask": [0] * 10, "assistant_payload_mask": [1] * 10},
            {"kind": "chat", "body_ids": [40, 41], "control_mask": [0, 0], "assistant_payload_mask": [0, 1]},
        ],
    )
    assert (panel_skip["count"], panel_skip["scored_count"], panel_skip["skipped_overlength"]) == (2, 1, 1)


def _saved_firewall(root: Path) -> Path:
    fw = BenchmarkFirewall(ngram_words=4)
    _ = fw.add_benchmark_texts("t", ["a b c d e"])
    _ = fw.save_binary(root)
    fw.close()
    return root


def _set_index_field(root: Path, key: str, value: object) -> None:
    idx = cast("dict[str, object]", json.loads((root / "firewall_index.json").read_text(encoding="utf-8")))
    idx[key] = value
    _ = (root / "firewall_index.json").write_text(json.dumps(idx), encoding="utf-8")


@pytest.mark.parametrize(
    ("index_field", "match"),
    [
        pytest.param(None, "digest mismatch", id="array-bytes"),
        pytest.param(("schema", "bad"), "Unsupported firewall index schema", id="schema"),
        pytest.param(("indexed_ngrams", 999), "array lengths disagree", id="ngram-count"),
    ],
)
def test_firewall_binary_load_rejects_corruption(tmp_path: Path, index_field: tuple[str, object] | None, match: str) -> None:
    root = _saved_firewall(tmp_path / "fw")
    loaded = BenchmarkFirewall.load_binary(root, verify_hashes=True)
    assert loaded.match_task("a b c d") == "t"
    loaded.close()
    if index_field is None:
        _ = (root / "ngram_hi.npy").write_bytes(b"corrupt")
    else:
        _set_index_field(root, *index_field)
    with pytest.raises(ValueError, match=match):
        _ = BenchmarkFirewall.load_binary(root, verify_hashes=index_field is None)


def test_firewall_indexes_texts_added_after_finalize() -> None:
    fw2 = BenchmarkFirewall(ngram_words=4)
    _ = fw2.add_benchmark_texts("t1", ["alpha beta gamma delta epsilon", "alpha beta gamma delta epsilon", ""])
    fw2.finalize()
    _ = fw2.add_benchmark_texts("t2", ["zeta eta theta iota kappa"])
    assert fw2.report().indexed_ngrams == 4
    assert fw2.match_task("alpha beta gamma delta") == "t1"
    assert fw2.match_task("zeta eta theta iota") == "t2"
    assert fw2.match_task("   ") is None
    fw2.close()


def test_firewall_dedups_repeated_spans_and_requires_the_whole_span() -> None:
    fw3 = BenchmarkFirewall(ngram_words=13)
    _ = fw3.add_benchmark_record(
        "t_dup",
        ["one two three four five six", "one two three four five six"],
        math_spans=["1 + 2 + 3 + 4 + 5 = 15", "1 + 2 + 3 + 4 + 5 = 15"],
        code_spans=["def f(a, b, c): return a + b + c", "def f(a, b, c): return a + b + c"],
    )
    rep = fw3.report()
    assert (rep.indexed_short_strings, rep.indexed_math_spans, rep.indexed_code_spans) == (1, 1, 1)
    assert fw3.match_task("one two three four five six") == "t_dup"
    assert fw3.match_task("1 + 2 + 3 + 4 + 5 = 15") == "t_dup"
    assert fw3.match_task("def f(a, b, c): return a + b + c") == "t_dup"
    assert fw3.match_task("one two three unrelated other words here now") is None
    assert fw3.match_task("1 + 2 + 3 + 9 + 9 = 24") is None
    assert fw3.match_task("def f(a, b, z): return z") is None
    fw3.close()


@pytest.fixture(scope="module")
def trained_main(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, ScalingJobSpec]:
    """Build a certified tiny release and finish a 2-step main run (model max_seq_len=32)."""
    root = tmp_path_factory.mktemp("trained_main")
    data_root = root / "data"
    _ = _build_certified_tiny_v5_release(data_root / "tiny_v5")
    spec = _tiny_spec("r_main", max_seq_len=32)
    res = run_scaling_segment(spec, data_root=data_root, output_root=root / "runs", device="cpu")
    assert (res.completed, res.end_step) == (True, 2)
    return data_root, root / "runs", spec


def _extension_from(spec: ScalingJobSpec, run_name: str, **overrides: object) -> ScalingJobSpec:
    ext = replace(
        spec, run_name=run_name, corpus_phase="extension", target_steps=4, reset_data_cursor=True,
        resume_from=f"{spec.run_name}/resume_latest.pt", expected_parent_phase="main", expected_parent_step=2,
    )
    return replace(ext, **overrides)


def test_phase_transition_may_grow_max_seq_len(trained_main: tuple[Path, Path, ScalingJobSpec]) -> None:
    data_root, out_root, spec = trained_main
    grown = _extension_from(spec, "ext_grow", model_cfg=asdict(_tiny_cfg(max_seq_len=64)))
    res = run_scaling_segment(grown, data_root=data_root, output_root=out_root, device="cpu")
    assert (res.completed, res.end_step) == (True, 4)
    assert res.parent_checkpoint_sha256 == sha256_file(out_root / "r_main/resume_latest.pt")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"model_cfg": asdict(_tiny_cfg(max_seq_len=16))}, "model_config", id="shrinks-max-seq-len"),
        pytest.param({"expected_parent_phase": "extension"}, "parent phase mismatch", id="wrong-parent-phase"),
        pytest.param({"expected_parent_step": 99}, "parent step mismatch", id="wrong-parent-step"),
        pytest.param({"corpus_phase": "auto"}, "Unsupported phase transition", id="unsupported-target-phase"),
        pytest.param({"reset_data_cursor": False}, "requires reset_data_cursor=True", id="keeps-data-cursor"),
    ],
)
def test_phase_transition_rejects_each_lineage_violation(
    trained_main: tuple[Path, Path, ScalingJobSpec], overrides: dict[str, object], match: str
) -> None:
    data_root, out_root, spec = trained_main
    with pytest.raises(ValueError, match=match):
        _ = run_scaling_segment(_extension_from(spec, "ext_bad", **overrides), data_root=data_root, output_root=out_root, device="cpu")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"model_cfg": asdict(_tiny_cfg(max_seq_len=64))}, "model_config", id="grows-max-seq-len"),
        pytest.param({"reset_data_cursor": True}, "reset_data_cursor=True is forbidden", id="resets-data-cursor"),
    ],
)
def test_same_phase_resume_rejects_config_changes(
    tmp_path: Path, trained_main: tuple[Path, Path, ScalingJobSpec], overrides: dict[str, object], match: str
) -> None:
    data_root, out_root, spec = trained_main
    resumed = replace(spec, target_steps=4, resume_from="r_main/resume_latest.pt")
    with pytest.raises(ValueError, match=match):
        _ = run_scaling_segment(replace(resumed, **overrides), data_root=data_root, output_root=out_root, device="cpu")
    # The unchanged spec resumes and finishes in a separate output root.
    copy_root = tmp_path / "runs"
    copy_root.mkdir()
    _ = shutil.copytree(out_root / "r_main", copy_root / "r_main")
    res = run_scaling_segment(resumed, data_root=data_root, output_root=copy_root, device="cpu")
    assert (res.completed, res.end_step) == (True, 4)


def test_dev_eval_shape_requires_whole_sequences() -> None:
    spec = _tiny_spec("shape")
    assert dev_eval_shape(spec) == (1, 2)
    with pytest.raises(ValueError, match="eval_tokens"):
        _ = dev_eval_shape(replace(spec, eval_tokens=17))


def test_resume_without_result_or_history_cannot_recover(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _ = _build_certified_tiny_v5_release(data_root / "tiny_v5")
    out_root = tmp_path / "runs"
    spec = _tiny_spec("sr_main")
    _ = run_scaling_segment(spec, data_root=data_root, output_root=out_root, device="cpu")
    ck_raw = cast("dict[str, object]", torch.load(out_root / "sr_main/resume_latest.pt", map_location="cpu", weights_only=True))
    empty_hist: list[object] = []
    torch.save({**ck_raw, "history": empty_hist}, out_root / "sr_main/no_hist.pt")
    (out_root / "sr_main/segment_result.json").unlink()
    (out_root / "sr_main/segment_result_step_000002.json").unlink()
    with pytest.raises(ValueError, match="cannot recover"):
        _ = run_scaling_segment(replace(spec, resume_from="sr_main/no_hist.pt"), data_root=data_root, output_root=out_root, device="cpu")


def test_runtime_rejects_byte_table_of_the_wrong_length(tmp_path: Path) -> None:
    corpus = tmp_path / "tiny_v5"
    _ = _build_certified_tiny_v5_release(corpus)
    short_bt = corpus / "token_byte_lengths.bin"
    _ = short_bt.write_bytes(b"\x01\x00" * 10)
    m_bt = cast("dict[str, object]", json.loads((corpus / "manifest.json").read_text(encoding="utf-8")))
    m_bt["byte_table_sha256"] = sha256_file(short_bt)
    _ = (corpus / "manifest.json").write_text(json.dumps(m_bt), encoding="utf-8")
    with pytest.raises(ValueError, match=r"token_byte_lengths\.bin length"):
        _ = prepare_segment_runtime(_tiny_spec("bt"), data_root=tmp_path, device="cpu")


def test_manifest_rejects_a_changed_resized_or_missing_training_binary(tmp_path: Path) -> None:
    rel = tmp_path / "v5_tamper2"
    _ = _build_certified_tiny_v5_release(rel)
    assert verify_corpus_manifest(rel, phase="main", verify_train=True).train.num_tokens == 128
    bin0 = rel / "main/train-00000.bin"
    orig_bin0 = bin0.read_bytes()
    _ = bin0.write_bytes(b"\x00" * len(orig_bin0))
    with pytest.raises(ValueError, match="Binary SHA-256 mismatch"):
        _ = verify_corpus_manifest(rel, phase="main", verify_train=True)
    _ = bin0.write_bytes(b"\x00" * 4)
    with pytest.raises(ValueError, match="Size mismatch"):
        _ = verify_corpus_manifest(rel, phase="main", verify_train=True)
    bin0.unlink()
    with pytest.raises(ValueError, match="Missing training shard binary"):
        _ = verify_corpus_manifest(rel, phase="main", verify_train=True)


@pytest.mark.parametrize(
    ("missing", "match"),
    [
        ("main/blocks.json", r"Missing or mismatched main/blocks\.json"),
        ("tokenizer.json", "missing or SHA-256 mismatch"),
        ("token_byte_lengths.bin", "missing or SHA-256 mismatch"),
    ],
)
def test_manifest_rejects_a_missing_release_file(tmp_path: Path, missing: str, match: str) -> None:
    _ = _build_certified_tiny_v5_release(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(ValueError, match=match):
        _ = verify_corpus_manifest(tmp_path, phase="main")


def test_manifest_verifies_extension_and_an_added_long_extension_phase(tmp_path: Path) -> None:
    rel_full = tmp_path / "rel_full"
    _ = _build_certified_tiny_v5_release(rel_full)
    assert verify_corpus_manifest(rel_full, phase="extension", verify_train=True).train.num_tokens == 128
    m_raw = cast("dict[str, object]", json.loads((rel_full / "manifest.json").read_text(encoding="utf-8")))
    le_raw = [PackableRecord("fineweb", f"le_{i}", (60 + i,) * 15, atomic=False) for i in range(4)]
    blens384 = np.full(384, 2, dtype="<u2")
    blens384[:32] = 0
    le_b0 = pack_block(
        root_dir=rel_full, subdir="long_extension", block_id=0, updates=2, streams=2, seq_len=16,
        atomic_by_update={}, raw_stream=le_raw, filler_records=[], byte_lengths=blens384,
        tokenizer_sha256=str(m_raw["tokenizer_sha256"]), byte_table_sha256=str(m_raw["byte_table_sha256"]),
        source_revision=str(m_raw["recipe_sha256"]), provenance="test", deduplication="test",
    )
    m_raw["long_extension_blocks_sha256"] = write_v5_blocks_manifest(rel_full, "long_extension", [le_b0])
    m_raw["long_extension_tokens"] = le_b0.scored_targets
    m_raw["long_extension_utf8_bytes"] = le_b0.record.utf8_bytes
    _ = m_raw.pop("manifest_root_sha256")
    r_sha2 = write_v5_root_manifest(rel_full, m_raw)
    _ = write_v5_complete_marker(rel_full, m_raw, r_sha2)
    m_le = verify_corpus_manifest(rel_full, phase="long_extension", verify_train=True)
    assert (m_le.train.num_tokens, m_le.train.num_utf8_bytes) == (64, 120)


def test_manifest_rejects_a_non_v5_schema(tmp_path: Path) -> None:
    _ = atomic_write_json(tmp_path / "manifest.json", {"schema": "sota_v4", "vocab_size": 384})
    with pytest.raises(ValueError, match="Expected schema=='sota_v5'"):
        _ = verify_corpus_manifest(tmp_path, phase="main")


def test_pack_rotates_an_oversized_pending_doc_and_closes_a_last_update_partial(tmp_path: Path) -> None:
    pending_q: deque[PackableRecord] = deque([_raw("big", 61), _raw("sm", 16)])
    fillers = LengthIndexedFillerPool([_raw(f"f{i}", 16, "filler") for i in range(10)])
    fillers.add(_raw("tail8", 8, "filler"))
    fillers.add(_raw("mid8", 8, "filler"))
    at0 = _chat("same_p", 8)
    res_p = _pack16(tmp_path, "p_cov", updates=4, atomic={0: [at0], 3: [at0]}, fillers=fillers, pending=pending_q)
    # The second placement of the same parent is a replay.
    assert res_p.replay_targets == 8
    assert res_p.targets_by_source == {"chat": 16, "fw": 16, "filler": 32}
    assert [(p.update_idx, p.label_len) for p in res_p.placements] == [(0, 8), (3, 8)]
    # The doc too long for any gap stays pending for the next block.
    assert [r.parent_id for r in pending_q] == ["big"]


def test_pack_closes_streams_with_exact_pending_and_raw_docs(tmp_path: Path) -> None:
    pend: deque[PackableRecord] = deque([_raw("pe0", 16)])
    res_ex = _pack16(tmp_path, "ex_cov", updates=1, streams=2, raw=[_raw("se_big", 21), _raw("se_fit", 16)], pending=pend)
    assert (res_ex.targets_by_source, res_ex.record.num_docs) == ({"fw": 32}, 2)
    assert not pend


@pytest.mark.parametrize(
    ("raw", "fillers", "expected"),
    [
        pytest.param([], [_raw(f"sh{i}", 16, "filler") for i in range(6)], ({"filler": 64}, 4, 2), id="fillers-only"),
        pytest.param([_raw("ov0", 81), *[_raw(f"ok{i}", 16) for i in range(3)]], [], ({"fw": 48}, 3, 0), id="skip-oversized-raw"),
        pytest.param([_raw("ex48", 48)], [], ({"fw": 48}, 1, 0), id="one-raw-doc-fills-the-block"),
        pytest.param(
            [_raw(f"ov{i}", 61) for i in range(9)], [_raw(f"fo{i}", 16, "filler") for i in range(6)], ({"filler": 48}, 3, 3),
            id="fillers-after-oversized-raw",
        ),
    ],
)
def test_pack_closes_a_single_stream_block(
    tmp_path: Path, raw: list[PackableRecord], fillers: list[PackableRecord], expected: tuple[dict[str, int], int, int]
) -> None:
    """Expected is (targets by source, docs written, fillers left in the pool)."""
    pool = LengthIndexedFillerPool(fillers)
    res = _pack16(tmp_path, "blk", updates=4 if not raw else 3, raw=raw, fillers=pool)
    assert (res.targets_by_source, res.record.num_docs, pool.total_docs) == expected


def test_pack_closes_a_raw_remainder_with_one_filler(tmp_path: Path) -> None:
    pool = LengthIndexedFillerPool([_raw("cl6", 6, "filler")])
    res_cl = _pack16(tmp_path, "cl_cov", updates=1, raw=[_raw("r10", 10)], fillers=pool)
    assert res_cl.targets_by_source == {"fw": 10, "filler": 6}
    assert pool.total_docs == 0


def test_pack_raises_when_no_filler_partition_closes_the_gap(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = _pack16(tmp_path, "pk_nf", updates=1, raw=[_raw("b20", 20)])


def test_filler_pool_rejects_gaps_beyond_its_length_index() -> None:
    pool = LengthIndexedFillerPool([_raw("x", 10)])
    assert pool.reserve_exact(0) == []
    assert pool.can_exact_fill(10)
    assert not pool.can_exact_fill(20_000)
    assert pool.reserve_exact(20_000) is None
    assert pool.reserve_exact(999) is None


def test_mixer_stops_at_target_and_ignores_atomic_commits() -> None:
    mixer = ProportionalRawMixer({"fw": 10}, {"fw": iter([_raw("d0", 10)])})
    r0 = mixer.next_fitting(10**9)
    assert r0 is not None
    mixer.record_committed(r0)
    mixer.record_committed(_chat("a0", 6))
    assert mixer.committed_by_source == {"fw": 10}
    assert mixer.filler_committed_by_source == {}
    assert mixer.next_fitting(10**9) is None


def test_mixer_counts_filler_commits_separately() -> None:
    mixer = ProportionalRawMixer({"fineweb": 200}, {"fineweb": iter([_raw("p1", 100, "fineweb")])})
    got_m = mixer.next_fitting(10**9)
    assert got_m is not None
    mixer.record_committed(got_m)
    mixer.record_committed(_raw("f1", 50, "fineweb"))
    assert mixer.committed_by_source["fineweb"] == 150
    assert mixer.filler_committed_by_source["fineweb"] == 50


def test_mixer_ignores_unknown_releases_and_accepts_overshoot() -> None:
    mix_e = ProportionalRawMixer({"fw": 100}, {"fw": iter([_raw("r0", 20)])})
    mix_e.release_unconsumed(_raw("u", 10, "unknown_src"))
    mix_e.record_committed(_raw("r0", 100))
    assert mix_e.committed_by_source == {"fw": 100}
    mix_e.verify_final_exhaustion()


@pytest.mark.parametrize(
    ("records", "total_updates", "budget", "expected"),
    [
        pytest.param([_chat("full0", 16)], 1, None, (16, 0, ("full0",)), id="full-length-record-in-a-one-update-phase"),
        pytest.param([_chat(f"q{i}", 16) for i in range(4)], 4, None, (64, 0, ("q0", "q1", "q2", "q3")), id="no-free-slot-for-replay"),
        pytest.param([_chat(f"q{i}", 16) for i in range(4)], 5, 80, (64, 16, ("q0", "q1", "q2", "q3")), id="one-replay-fits-budget"),
        pytest.param([_chat("p0", 16), _chat("p1", 16)], 4, 40, (32, 0, ("p0", "p1")), id="budget-too-small-for-replay"),
        pytest.param([_chat("rb", 16), _chat("rs", 8)], 4, 32, (24, 0, ("rb", "rs")), id="replay-would-land-on-last-update"),
        pytest.param([_chat("z0", 10)], 4, 0, (0, 0, ()), id="zero-budget"),
    ],
)
def test_scheduler_pass2_replays_only_within_budget_and_free_slots(
    records: list[PackableRecord], total_updates: int, budget: int | None, expected: tuple[int, int, tuple[str, ...]]
) -> None:
    """Expected is (unique labels, replay labels, distinct parents placed)."""
    unique, replay, placed = expected
    sched, rep = schedule_atomic_updates_with_report(
        {"chat": records}, total_updates=total_updates, streams=1, updates_per_block=total_updates, seq_len=16,
        max_uses_by_source={"chat": 2}, budget_by_source=None if budget is None else {"chat": budget},
    )
    assert (rep.total_unique_labels, rep.total_replay_labels) == (unique, replay)
    uses = [r.parent_id for recs in sched.values() for r in recs]
    assert tuple(sorted(set(uses))) == placed
    assert len(uses) == len(placed) + (1 if replay else 0)


def test_scheduler_rejects_zero_updates_per_block() -> None:
    with pytest.raises(ValueError, match="updates_per_block"):
        _ = schedule_atomic_updates_with_report({}, total_updates=2, streams=1, updates_per_block=0)


@pytest.mark.parametrize("dirname", ["empty_s", "missing_s"])
def test_staged_readers_treat_empty_or_missing_shards_as_empty(tmp_path: Path, dirname: str) -> None:
    sdir = tmp_path / dirname
    if dirname == "empty_s":
        sdir.mkdir()
    assert list(iter_staged_candidates([sdir], "fw", blocked_content=set(), want_split="train")) == []
    assert census_staged_predicate([sdir], blocked_content=set(), blocked_groups=set()) == (0, 0)
    held = collect_held_out_summary([sdir])
    assert (held.held_content, held.held_groups) == (set(), set())
    pool, _ = build_non_destructive_filler_pool(
        {"fw": [sdir]}, blocked_content=set(), blocked_groups=set(),
        max_labels_by_source={"fw": 10**9}, group_by_parent_id_out={},
    )
    assert pool.reserve_exact(100) is None


def test_staged_candidates_filter_by_group_split_kind_and_length(tmp_path: Path) -> None:
    sdir = tmp_path / "filter_s"
    g1 = _digest("g1")
    _write_staged_shard(sdir, [([40] * 10, _digest("f1"), g1, "train", "raw"), _doc("f2", 100, token=41, kind="fim_psm"), _doc("d3", 10, split="dev")])

    def _ids(**kw: object) -> list[str]:
        return [c.record.parent_id for c in iter_staged_candidates([sdir], "fw", blocked_content=set(), **kw)]  # pyright: ignore[reportArgumentType]

    assert _ids(want_split="train") == [_digest("f1").hex(), _digest("f2").hex()]
    assert _ids(want_split="dev") == [_digest("d3").hex()]
    assert _ids(want_split="train", want_kind="raw") == [_digest("f1").hex()]
    assert _ids(blocked_groups={g1}, want_split="train", want_kind="raw") == []
    assert _ids(want_split="train", min_label_len=50, max_label_len=80) == []
    assert census_staged_predicate([sdir], blocked_content=set(), blocked_groups=set(), min_label_len=5, max_label_len=50) == (11, 1)
    assert census_staged_predicate([sdir], blocked_content=set(), blocked_groups={g1}, min_label_len=5, max_label_len=50) == (0, 0)


@pytest.mark.parametrize(
    ("per_len_cap", "max_docs", "expected_docs"),
    [
        pytest.param(10, 100, 4, id="uncapped"),
        pytest.param(10, 1, 1, id="max-docs-per-source"),
        pytest.param(1, 100, 1, id="per-length-cap"),
    ],
)
def test_filler_pool_build_honours_document_caps(tmp_path: Path, per_len_cap: int, max_docs: int, expected_docs: int) -> None:
    sdir = tmp_path / "cap_s"
    _write_staged_shard(sdir, [_doc(f"f{i}", 10, token=40 + i) for i in range(4)])
    pool, _ = build_non_destructive_filler_pool(
        {"fw": [sdir]}, blocked_content=set(), blocked_groups=set(),
        min_label_len=11, max_label_len=11, per_len_cap=per_len_cap, max_docs_per_source=max_docs,
        max_labels_by_source={"fw": 10**9}, group_by_parent_id_out={},
    )
    assert pool.total_docs == expected_docs


def test_raw_cluster_key_without_repo_or_url_groups_by_content() -> None:
    d_c, g_c = canonical_raw_cluster_key("x = 1", is_code=True)
    d_w, g_w = canonical_raw_cluster_key("plain text", url="   ")
    assert d_c == g_c
    assert d_w == g_w
    assert d_c != d_w


def test_raw_eval_mix_accounts_labels_per_source() -> None:
    gen_m, real_m = mix_raw_eval_docs_with_accounting(
        {"a": [np.full(5, 40, dtype="<u2")], "b": []}, {"a": 500_000, "b": 500_000}
    )
    assert [d.tolist() for d in gen_m] == [[40] * 5]
    assert real_m == {"a": 6, "b": 0}


def test_v5_preset_rejects_invalid_geometry() -> None:
    args = ("b", 49_152, 8, 4, 2, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, 8, 8)
    assert V5CorpusPreset(*args).long_ext_updates == 2
    with pytest.raises(ValueError, match="long_ext_updates"):
        _ = V5CorpusPreset(*args[:4], -1, *args[5:])
    with pytest.raises(ValueError, match="raw_holdout_bucket_size"):
        _ = V5CorpusPreset(*args, raw_holdout_bucket_size=4000)
    with pytest.raises(ValueError, match="cap_holdout_bucket_size"):
        _ = V5CorpusPreset(*args, cap_holdout_bucket_size=6000)


def test_v5_preset_phase_geometry() -> None:
    prod = build_v5_preset("sota_v5_21b")
    assert prod.phase_num_blocks("main") == 72
    assert prod.phase_num_blocks("long_extension") == 2
    assert prod.phase_streams("long_extension") == 8
    assert prod.phase_targets("main") == prod.main_targets
    no_le = V5CorpusPreset("x", 49_152, 8, 4, 0, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, 8, 8)
    assert no_le.phase_num_blocks("long_extension") == 0


def test_smoltalk2_tool_response_json_object_is_parsed() -> None:
    row = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": '<tool_call>{"name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '{"result": 42}'},
            {"role": "assistant", "content": "42"},
        ]
    }
    adapted = adapt_smoltalk2_row(row, require_closed_tool_loop=True)
    assert adapted is not None
    (call,) = adapted.turns[2].tool_calls
    (resp,) = adapted.turns[3].tool_responses
    assert (resp.id, resp.name, resp.content) == (call.id, "a", {"result": 42})


def test_parser_rejects_duplicate_tool_call_ids() -> None:
    tok_v5 = train_tiny_v5_tokenizer(384)
    btable = token_id_byte_table(tok_v5)
    tc_s = V5_SPECIAL_TOKENS.index("<|tool_call|>")
    tc_e = V5_SPECIAL_TOKENS.index("<|/tool_call|>")
    im_e = V5_SPECIAL_TOKENS.index("<|im_end|>")
    c_body = tok_v5.encode('{"arguments":{},"id":"c0","name":"a"}', add_special_tokens=False).ids
    single = parse_assistant_turn_ids([tc_s, *c_body, tc_e, im_e], btable)
    assert single.stop_reason == "im_end"
    assert [c.id for c in single.tool_calls] == ["c0"]
    parsed_dup = parse_assistant_turn_ids([tc_s, *c_body, tc_e, tc_s, *c_body, tc_e, im_e], btable)
    assert parsed_dup.stop_reason == "invalid_control"
    assert parsed_dup.tool_calls == ()


# ---------------------------------------------------------------------------
# Codex Loop #2 -> Loop #3 Adversarial Regression Gates (P0-A..P0-J, P1-A..P1-K)
# ---------------------------------------------------------------------------


def test_loop3_p0_a_p1_b_github_code_schema_and_spdx_parser() -> None:
    assert derive_github_code_language("src/main.c") == "C"
    assert derive_github_code_language("src/main.C") == "C++"
    assert derive_github_code_language("cmd/app/main.go") == "GO"
    assert derive_github_code_language("docker/Dockerfile") == "Dockerfile"
    assert derive_github_code_language("Makefile") == "Makefile"
    assert derive_github_code_language("README.unknown") is None

    extracted = extract_github_code_row(
        {"content": "fn main() {}\n", "repo_name": "org/r", "path": "src/main.rs", "license": "mit"}
    )
    assert extracted == ("fn main() {}\n", "org/r", "src/main.rs", "mit", "Rust")
    assert extract_github_code_row({"content": "", "path": "a.py"}) is None

    # P1-B: Contradictory SPDX headers under repo metadata='mit' MUST fail closed!
    assert spdx_expression_is_permissive("MIT") is True
    assert spdx_expression_is_permissive("MIT OR Apache-2.0") is True
    assert spdx_expression_is_permissive("Apache-2.0 WITH LLVM-exception") is True
    assert spdx_expression_is_permissive("(MIT AND BSD-3-Clause)") is True
    assert spdx_expression_is_permissive("MPL-2.0") is False
    assert spdx_expression_is_permissive("EPL-2.0") is False
    assert spdx_expression_is_permissive("MIT AND GPL-3.0-only") is False
    assert not accept_code_document(
        "// SPDX-License-Identifier: MPL-2.0\nint x = 1;\n", "mit",
        language="C", allowed_languages=V5_CODE_LANGUAGES,
    )
    assert not accept_code_document(
        "// SPDX-License-Identifier: EPL-2.0\nclass A {}\n", "mit",
        language="Java", allowed_languages=V5_CODE_LANGUAGES,
    )


def test_loop3_p1_g_short_pair_firewall_and_exact_span_counts(tmp_path: Path) -> None:
    fw = BenchmarkFirewall(ngram_words=13)
    spans = extract_firewall_spans("piqa", {"goal": "Dry shoes", "sol1": "use fan", "sol2": "use mud"})
    added = fw.add_benchmark_record("piqa", spans.fields, disambiguated_pairs=spans.disambiguated_pairs)
    assert added == len(spans.disambiguated_pairs)  # Every pair indexed; <6-word standalone fields discarded!
    rep = fw.report()
    assert rep.indexed_short_pairs == 2  # The two <6-word "goal solution" pairs.
    assert rep.discarded_spans == 3
    assert fw.match_task("How to Dry shoes use fan quickly.") == "piqa"
    assert fw.match_task("Goal: Dry shoes Solution: use mud.") == "piqa"
    # Round-trip binary save/load preserves short_pair_exact!
    _ = fw.save_binary(tmp_path / "fw_sp")
    fw2 = BenchmarkFirewall.load_binary(tmp_path / "fw_sp", verify_hashes=True)
    try:
        assert fw2.match_task("Tip: Dry shoes use fan today") == "piqa"
    finally:
        fw2.close()


def test_loop3_p1_h_upstream_tool_id_validation() -> None:
    # Mismatched upstream call ID 'real' vs response ID 'wrong' with matching name 'a' MUST be rejected!
    row_mismatch = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{"type":"object","properties":{}}}]</tools>'},
            {"role": "user", "content": "Run tool a"},
            {"role": "assistant", "content": '<tool_call>{"id":"real","name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '<tool_response>{"id":"wrong","name":"a","content":"ok"}</tool_response>'},
            {"role": "assistant", "content": "Done."},
        ]
    }
    assert adapt_smoltalk2_row(row_mismatch, require_closed_tool_loop=True) is None

    # Duplicate upstream call IDs in same turn MUST be rejected!
    row_dup = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{"type":"object","properties":{}}}]</tools>'},
            {"role": "user", "content": "Run tool a twice"},
            {"role": "assistant", "content": '<tool_call>{"id":"dup","name":"a","arguments":{}}</tool_call><tool_call>{"id":"dup","name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '<tool_response>{"id":"dup","name":"a","content":"1"}</tool_response><tool_response>{"id":"dup","name":"a","content":"2"}</tool_response>'},
            {"role": "assistant", "content": "Done."},
        ]
    }
    assert adapt_smoltalk2_row(row_dup, require_closed_tool_loop=True) is None

    # Valid matching upstream IDs (even out of order) succeed and renumber cleanly!
    row_ok = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{"type":"object","properties":{}}}]</tools>'},
            {"role": "user", "content": "Run a"},
            {"role": "assistant", "content": '<tool_call>{"id":"u1","name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '<tool_response>{"id":"u1","name":"a","content":"ok"}</tool_response>'},
            {"role": "assistant", "content": "Done."},
        ]
    }
    assert adapt_smoltalk2_row(row_ok, require_closed_tool_loop=True) is not None


def test_loop3_p0_c_p0_e_p0_f_p1_d_packer_scheduler_and_replay(tmp_path: Path) -> None:  # noqa: PLR0914
    # P0-C: Zero-budget & omitted atomic sources get ZERO placements!
    hermes_recs = [PackableRecord("hermes", f"h{i}", (40,) * 299, atomic=True, kind="tool_loop") for i in range(40)]
    everyday_recs = [PackableRecord("everyday", f"e{i}", (41,) * 299, atomic=True, kind="chat") for i in range(40)]
    sched, rep = schedule_atomic_updates_with_report(
        {"hermes": hermes_recs, "everyday": everyday_recs},
        total_updates=40, streams=128, updates_per_block=20, seq_len=512,
        budget_by_source={"everyday": 0},  # hermes omitted, everyday=0!
        max_uses_by_source={"hermes": 2, "everyday": 2},
    )
    assert sched == {}
    assert rep.total_unique_labels == 0
    assert rep.total_replay_labels == 0

    # P0-C: verify_packed_phase_composition rejects unplanned Hermes labels!
    plan = plan_feasible_phase_quotas(
        "main", 10_000, {"fineweb": 800_000, "dclm": 100_000, "local_loops": 100_000},
        {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000},
    )
    with pytest.raises(ValueError, match="unexpected/zero-budget"):
        _ = verify_packed_phase_composition(
            plan, {"fineweb": 7_000, "dclm": 1_000, "local_loops": 1_000, "hermes": 1_000},
            [AtomicPlacement(0, 0, 0, 1, 1000, "local_loops", "p0", "tool_loop")],
        )

    # P0-E: Oversized initial raw record does NOT block fresh fitting raw records!
    blens = np.ones(384, dtype="<u2")
    blens[:32] = 0
    oversized = [PackableRecord("fw", "huge", (40,) * 20_000, atomic=False)]
    fitting = [PackableRecord("fw", f"fit{i}", (41,) * 511, atomic=False) for i in range(64)]
    filler = [PackableRecord("filler_src", f"fl{i}", (42,) * 511, atomic=False) for i in range(64)]
    res = pack_block(
        root_dir=tmp_path, subdir="p0e_ov", block_id=0, updates=4, streams=4, seq_len=512,
        atomic_by_update={}, raw_stream=oversized + fitting, filler_records=filler,
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d",
    )
    assert res.targets_by_source.get("fw", 0) == 4 * 4 * 512
    assert res.targets_by_source.get("filler_src", 0) == 0

    # P0-E: Exact raw multi-doc closure `[128, 128, 256] -> 512` & 17x65 -> 1105 filler DP (no 16-copy cap)!
    fp17 = LengthIndexedFillerPool([PackableRecord("fl", f"x{i}", (40,) * 64, atomic=False) for i in range(17)])
    assert fp17.can_exact_fill(17 * 65) is True
    assert len(fp17.pop_exact(17 * 65)) == 17
    raw_multi = [
        PackableRecord("fw", "m0", (40,) * 127, atomic=False),
        PackableRecord("fw", "m1", (40,) * 127, atomic=False),
        PackableRecord("fw", "m2", (40,) * 255, atomic=False),
    ]
    res_m = pack_block(
        root_dir=tmp_path, subdir="p0e_multi", block_id=0, updates=1, streams=1, seq_len=512,
        atomic_by_update={}, raw_stream=raw_multi, filler_records=[],
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d",
    )
    assert res_m.targets_by_source == {"fw": 512}

    # P0-F: Shared global_parent_uses prevents cross-phase double exposure on max_uses=1 & >2x on max_uses=2!
    ledger: dict[tuple[str, str], int] = {}
    ll_recs = [PackableRecord("local_loops", f"ll{i}", (40,) * 99, atomic=True, kind="tool_loop") for i in range(4)]
    _, rep_e = schedule_atomic_updates_with_report(
        {"local_loops": ll_recs}, total_updates=8, streams=4, updates_per_block=8, seq_len=512,
        budget_by_source={"local_loops": 200}, max_uses_by_source={"local_loops": 1}, global_parent_uses=ledger,
    )
    _, rep_le = schedule_atomic_updates_with_report(
        {"local_loops": ll_recs}, total_updates=4, streams=4, updates_per_block=4, seq_len=512,
        budget_by_source={"local_loops": 400}, max_uses_by_source={"local_loops": 1}, global_parent_uses=ledger,
    )
    assert rep_e.total_unique_labels == 200
    assert rep_le.total_unique_labels == 200
    assert max(ledger.values()) == 1
    with pytest.raises(ValueError, match="Global parent exposure cap violated"):
        _ = verify_global_parent_exposures(
            {
                "extension": [AtomicPlacement(0, 0, 0, 1, 100, "local_loops", "p0", "tool_loop")],
                "long_extension": [AtomicPlacement(0, 0, 0, 1, 100, "local_loops", "p0", "tool_loop")],
            }
        )

    # P0-D: Smoke preset stream capacities bound max_placeable_raw_label_len cleanly!
    sm = build_v5_preset("smoke_v5")
    assert sm.phase_num_blocks("extension") == 2
    assert sm.max_placeable_raw_label_len("extension", is_pg19=True) < sm.phase_stream_capacity("extension")
    assert sm.max_placeable_raw_label_len("long_extension", is_pg19=True) < sm.phase_stream_capacity("long_extension")

    # P1-F: Reader-order prefix certification catches front-loaded block drift!
    with pytest.raises(ValueError, match="drifted by"):
        _ = verify_reader_order_prefix_composition(
            plan,
            [{"fineweb": 500, "dclm": 0, "local_loops": 0}] * 10
            + [{"fineweb": 300, "dclm": 100, "local_loops": 100}] * 10,
            prefix_update_checkpoints=[10, 20],
            max_raw_abs_share_drift=0.05,
        )


def test_loop3_manifest_long_ext_resume_and_eval(tmp_path: Path) -> None:  # noqa: PLR0914
    # 717M long_extension (L=8,192, mb=2, streams=8, cumulative steps 328k/164k & 60/30 in smoke).
    arch_c6, sched_21b = resolve_717m_preset("717m_21b")
    arch_sm, sched_sm = resolve_717m_preset("717m_smoke")
    assert sched_sm.default_corpus_subdir == "scaling_v5/smoke_v5/b01"
    le_21b_64 = make_717m_phase_spec(arch_c6, sched_21b, run_name="r_le", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="long_extension")
    le_21b_128 = make_717m_phase_spec(arch_c6, sched_21b, run_name="r_le", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="long_extension", global_batch_tokens=131_072)
    le_sm_64 = make_717m_phase_spec(arch_sm, sched_sm, run_name="s_le", corpus_subdir="scaling_v5/smoke_v5/b01", phase="long_extension")
    assert (le_21b_64.seq_len, le_21b_64.microbatch_size, le_21b_64.target_steps, le_21b_64.expected_parent_step) == (8192, 2, 328_000, 320_000)
    assert (le_21b_128.seq_len, le_21b_128.microbatch_size, le_21b_128.target_steps, le_21b_128.expected_parent_step) == (8192, 2, 164_000, 160_000)
    assert (le_sm_64.seq_len, le_sm_64.microbatch_size, le_sm_64.target_steps, le_sm_64.expected_parent_step) == (8192, 2, 60, 56)
    assert le_21b_64.model_cfg["max_seq_len"] == 8192

    # Exact per-update replay prefix sums.
    b_dir = tmp_path / "rep_exact"
    (b_dir / "main").mkdir(parents=True)
    empty_rbu: dict[str, int] = {}
    blks_json: list[dict[str, object]] = [
        {
            "streams": 128, "seq_len": 512, "scored_targets": 262_144_000,
            "token_count": 262_144_001, "replay_targets": 0, "replay_by_update": empty_rbu,
        }
        for _ in range(71)
    ]
    blks_json.append(
        {
            "streams": 128, "seq_len": 512, "scored_targets": 262_144_000,
            "token_count": 262_144_001, "replay_targets": 1_000_000,
            "replay_by_update": {"3999": 1_000_000},
        }
    )
    pref = replay_prefix_sums_from_blocks(blks_json)
    assert 500 * 65_536 - pref[500] == 32_768_000
    assert 288_000 * 65_536 - pref[288_000] == 18_873_368_000

    # Segment run, parent boundary check, and failure receipt persistence.
    d_root = tmp_path / "p0j_data"
    _ = _build_certified_tiny_v5_release(d_root / "tiny_v5")
    o_root = tmp_path / "p0j_runs"
    cfg = asdict(
        AROLMConfig(
            vocab_size=384, eod_token_id=0, max_seq_len=16, n_layers=1,
            scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
            scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
            emergent_frame_dim=4, readout_log2_power=4,
        )
    )
    sp = ScalingJobSpec(
        run_name="j_main", model_kind="aro", model_cfg=cfg, corpus_subdir="tiny_v5",
        corpus_phase="main", target_steps=2, segment_steps=2, microbatch_size=2,
        grad_accum_steps=1, seq_len=16, peak_lr=1e-3, warmup_steps=1,
        optimizer_mode="adamw", eval_every=1, eval_batches=1, eval_tokens=32,
        use_cuda_graph=False, batch_reader_mode="strided",
    )
    res_ok = run_scaling_segment(sp, data_root=d_root, output_root=o_root, device="cpu")
    assert res_ok.telemetry_schema_version == "aro_scaling_v2"
    assert len(res_ok.probe_manifest_sha256) == 64

    with pytest.raises(ValueError, match="expected_parent_step"):
        _ = run_scaling_segment(
            replace(
                sp, run_name="j_ext", corpus_phase="extension", target_steps=100_000,
                expected_parent_step=96_000, resume_from="j_main/resume_latest.pt", reset_data_cursor=True,
            ),
            data_root=d_root, output_root=o_root, device="cpu",
        )
    assert (o_root / "j_ext" / "failure.json").is_file()

    # Oversized capability panel and mismatched middle_mask raise cleanly.
    m_small = AROLanguageModel(AROLMConfig.from_dict(cfg))
    with pytest.raises(ValueError, match="zero scorable tokens"):
        _ = evaluate_capability_panel(
            m_small,
            [{"kind": "chat", "body_ids": [40] * 30, "control_mask": [False] * 30, "assistant_payload_mask": [True] * 30}],
        )
    with pytest.raises(ValueError, match="middle_mask disagrees"):
        _ = evaluate_capability_panel(
            m_small,
            [{"kind": "fim_psm", "body_ids": [40] * 6, "control_mask": [True, False, False, False, False, False], "assistant_payload_mask": [False, True, True, False, False, False], "middle_mask": [False, False, False, True, True, False]}],
        )


@pytest.mark.parametrize(
    ("expr", "permissive"),
    [
        ("MIT", True),
        ("MIT OR Apache-2.0", True),
        ("MIT AND Apache-2.0 */", True),
        ("MIT WITH LLVM-exception OR BSD-3-Clause", True),
        ("", False),
        ("AND MIT", False),
        ("MIT OR", False),
        ("MIT WITH", False),
        ("MIT WITH Unknown-Exc", False),
        ("MIT ||", False),
        ("MIT ; AND LicenseRef-Restricted", False),
    ],
)
def test_spdx_expression_permissiveness(expr: str, permissive: bool) -> None:  # noqa: FBT001
    assert spdx_expression_is_permissive(expr) is permissive


def test_code_language_comes_from_a_known_extension() -> None:
    assert derive_github_code_language("a.py") == "Python"
    assert derive_github_code_language("noext") is None
    assert derive_github_code_language(None) is None


@pytest.mark.parametrize(
    ("code", "accepted"),
    [
        ("int main() { return 0; }\n", True),
        ("// SPDX-License-Identifier: MIT\nint main() { return 0; }\n", True),
        ("// SPDX-License-Identifier:\nint main() { return 0; }\n", False),
        ("int main() { return 0; }\n// SPDX-License-Identifier:", False),
    ],
)
def test_code_document_with_an_empty_spdx_tag_is_rejected(code: str, accepted: bool) -> None:  # noqa: FBT001
    assert accept_code_document(code, "mit") is accepted


def test_firewall_skips_spans_too_short_to_index() -> None:
    fw = BenchmarkFirewall(ngram_words=13)
    long_pair = " ".join(f"w{i}" for i in range(15))
    assert fw.add_benchmark_pairs("t", ["one", "alpha beta gamma delta epsilon zeta", long_pair]) == 2
    assert fw.match_task("alpha beta gamma delta epsilon zeta") == "t"
    assert fw.match_task(long_pair) == "t"
    assert fw.match_task("one") is None
    assert fw.add_benchmark_record("t", [], math_spans=["1+1"], code_spans=["x=1"]) == 0
    fw.close()


def test_piqa_question_answer_prompt_matches_the_firewall_before_and_after_saving(tmp_path: Path) -> None:
    assert format_piqa_prompt("dresser") == "Question: dresser\nAnswer:"
    assert format_arc_prompt("q") == "Question: q\nAnswer:"
    assert format_sciq_prompt("s", "q") == "s\nQuestion: q\nAnswer:"
    assert format_boolq_prompt("p", "q") == "p\nQuestion: q\nAnswer:"
    fw_piqa = BenchmarkFirewall(ngram_words=13)
    sp_piqa = extract_firewall_spans("piqa", {"goal": "dresser", "sol1": "replace drawer with bobby pin", "sol2": "buy new"})
    _ = fw_piqa.add_benchmark_record("piqa", sp_piqa.fields, disambiguated_pairs=sp_piqa.disambiguated_pairs)
    piqa_hit = format_piqa_prompt("dresser") + " replace drawer with bobby pin"
    assert fw_piqa.match_task(piqa_hit) == "piqa"
    fw_bin = tmp_path / "fw_piqa_dir"
    _ = fw_piqa.save_binary(fw_bin)
    fw_loaded = BenchmarkFirewall.load_binary(fw_bin, verify_hashes=True)
    assert fw_loaded.match_task(piqa_hit) == "piqa"
    fw_loaded.close()


def test_digest_set_round_trip_and_corruption(tmp_path: Path) -> None:
    assert load_digest_set(tmp_path / "missing.bin") == set()
    d0, d1 = _digest("d0"), _digest("d1")
    _ = write_digest_set(tmp_path / "ok_dig.bin", {d0, d1})
    assert load_digest_set(tmp_path / "ok_dig.bin") == {d0, d1}
    _ = (tmp_path / "bad_dig.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="Corrupt 16-byte digest"):
        _ = load_digest_set(tmp_path / "bad_dig.bin")
    with pytest.raises(ValueError, match="Expected 16-byte digest"):
        _ = write_digest_set(tmp_path / "bad_len.bin", {b"123"})


def test_held_out_summary_includes_overflow_content_and_groups(tmp_path: Path) -> None:
    ov_dir = tmp_path / "ov_shard"
    ov_dir.mkdir()
    _ = write_digest_set(ov_dir / "overflow_held_content.bin", {_digest("d0")})
    _ = write_digest_set(ov_dir / "overflow_held_groups.bin", {_digest("g0")})
    ov_held = collect_held_out_summary([ov_dir])
    assert ov_held.held_content == {_digest("d0")}
    assert ov_held.held_groups == {_digest("g0")}


def test_held_out_rendered_digests_cover_held_splits_and_overflow(tmp_path: Path) -> None:
    # Identical first exchanges render to the same digest.
    c1 = ChatConversation(turns=(ChatTurn("user", "What is 2+2?"), ChatTurn("assistant", "Four.")))
    c2 = ChatConversation(turns=(ChatTurn("user", "What is 2+2?"), ChatTurn("assistant", "Four.")))
    assert rendered_conv_digest(c1) == rendered_conv_digest(c2)
    r_sdir = tmp_path / "rend_stage"
    g_same = _digest("rg_shared")
    _write_staged_shard(r_sdir, [([40] * 10, _digest("rc1"), g_same, "dev", "raw"), ([41] * 10, _digest("rc2"), g_same, "train", "raw")])
    r_dev, r_train, r_ov = rendered_conv_digest(c1), _digest("rend2"), _digest("rend_ov")
    _ = (r_sdir / "rendered_digests.bin").write_bytes(r_dev + r_train)
    _ = (r_sdir / "overflow_held_rendered.bin").write_bytes(r_ov)
    assert collect_held_out_summary([r_sdir]).held_rendered == {r_dev, r_ov}


def test_stage_receipt_requires_matching_upstream_hashes(tmp_path: Path) -> None:
    out_f = tmp_path / "stage_out.txt"
    _ = out_f.write_text("ok", encoding="utf-8")
    rec_p = tmp_path / "rec.json"
    _ = write_stage_receipt(rec_p, build_spec_sha256="s", output_files={"stage_out.txt": out_f}, payload={}, upstream_hashes={"tok": "abc"})
    assert load_valid_stage_receipt(rec_p, expected_build_spec_sha256="s", base_dir=tmp_path, expected_upstream_hashes={"tok": "abc"}) is not None
    assert load_valid_stage_receipt(rec_p, expected_build_spec_sha256="s", base_dir=tmp_path, expected_upstream_hashes={"tok": "xyz"}) is None
    assert load_valid_stage_receipt(rec_p, expected_build_spec_sha256="s", base_dir=tmp_path, expected_output_keys={"stage_out.txt"}) is not None
    assert load_valid_stage_receipt(
        rec_p, expected_build_spec_sha256="s", base_dir=tmp_path, expected_output_keys={"stage_out.txt", "missing.txt"}
    ) is None


@pytest.mark.parametrize(
    ("receipt", "expected_upstream"),
    [
        pytest.param({"build_spec_sha256": "sp", "upstream_hashes": "bad", "output_sizes": {}}, {"k": "v"}, id="upstream-not-a-dict"),
        pytest.param({"build_spec_sha256": "sp", "output_sizes": "bad"}, None, id="output-sizes-not-a-dict"),
    ],
)
def test_stage_receipt_rejects_malformed_json(tmp_path: Path, receipt: dict[str, object], expected_upstream: dict[str, str] | None) -> None:
    rec_a = tmp_path / "rec_a.json"
    _ = atomic_write_json(rec_a, {"build_spec_sha256": "sp", "upstream_hashes": {"k": "v"}, "output_sizes": {}})
    assert load_valid_stage_receipt(rec_a, expected_build_spec_sha256="sp", base_dir=tmp_path, expected_upstream_hashes={"k": "v"}) is not None
    _ = atomic_write_json(rec_a, receipt)
    assert load_valid_stage_receipt(rec_a, expected_build_spec_sha256="sp", base_dir=tmp_path, expected_upstream_hashes=expected_upstream) is None


def test_release_unused_filler_unblocks_its_content() -> None:
    d0 = _digest("d0")
    blocked_c = {d0, _digest("other")}
    pool = LengthIndexedFillerPool([PackableRecord("fw", d0.hex(), (40,) * 9, atomic=False)])
    release_unused_filler(pool, blocked_c, blocked_groups=set(), group_by_parent_id={})
    assert blocked_c == {_digest("other")}


def test_uncommitted_iterator_dedups_by_group_on_commit(tmp_path: Path) -> None:
    sdir_url = tmp_path / "url_dedup"
    g0 = _digest("g0")
    _write_staged_shard(sdir_url, [([40] * 10, _digest("d0"), g0, "train", "raw"), ([41] * 10, _digest("d1"), g0, "train", "raw")])
    bc_u: set[bytes] = set()
    bg_u: set[bytes] = set()
    meta_url: dict[int, tuple[bytes, bytes, bool]] = {}
    rc_url: set[bytes] = set()
    rg_url: set[bytes] = set()
    got_u = list(iter_staged_uncommitted([sdir_url], "fw", blocked_content=bc_u, blocked_groups=bg_u, record_meta_out=meta_url, blocked_rendered=set(), reserved_content=rc_url, reserved_groups=rg_url, dedup_group_on_commit=True))
    for rec_u in got_u:
        commit_staged_record(rec_u, meta_url, bc_u, bg_u, reserved_content=rc_url, reserved_groups=rg_url)
    assert [r.parent_id for r in got_u] == [_digest("d0").hex()]
    assert (bc_u, bg_u) == ({_digest("d0")}, {g0})


def test_uncommitted_iterator_blocks_only_what_is_committed(tmp_path: Path) -> None:
    unc_dir = tmp_path / "unc_stage"
    d_a, d_b, d_c = _digest("ua"), _digest("ub"), _digest("uc")
    g_ab, g_c = _digest("gab"), _digest("gc")
    _write_staged_shard(
        unc_dir,
        [
            ([40] * 15, d_a, g_ab, "train", "raw"),
            ([40] * 15, d_a, g_ab, "train", "raw"),  # duplicate content in stream
            ([41] * 15, d_b, g_ab, "train", "raw"),  # duplicate URL group in stream
            ([42] * 15, d_c, g_c, "train", "raw"),
        ],
    )
    bc_u: set[bytes] = set()
    bg_u: set[bytes] = set()
    meta_u: dict[int, tuple[bytes, bytes, bool]] = {}
    rc_u: set[bytes] = set()
    rg_u: set[bytes] = set()
    yielded_u = list(
        iter_staged_uncommitted(
            [unc_dir], "fw", blocked_content=bc_u, blocked_groups=bg_u,
            record_meta_out=meta_u, blocked_rendered=set(), reserved_content=rc_u, reserved_groups=rg_u,
            dedup_group_on_commit=True,
        )
    )
    assert [r.parent_id for r in yielded_u] == [d_a.hex(), d_c.hex()]
    assert bc_u == set()
    assert bg_u == set()
    commit_staged_record(yielded_u[0], meta_u, bc_u, bg_u, reserved_content=rc_u, reserved_groups=rg_u)
    commit_staged_record(yielded_u[0], meta_u, bc_u, bg_u, reserved_content=rc_u, reserved_groups=rg_u)  # idempotent on already-popped id
    assert (bc_u, bg_u) == ({d_a}, {g_ab})


def test_shared_reservation_ledger_blocks_cross_source_duplicates(tmp_path: Path) -> None:
    dup_c = _digest("shared_raw_doc")
    dup_g = _digest("shared_url")
    body_dup = [45] * 80
    fw_sdir = tmp_path / "fw_p03"
    dclm_sdir = tmp_path / "dclm_p03"
    _write_staged_shard(fw_sdir, [(body_dup, dup_c, dup_g, "train", "raw")])
    _write_staged_shard(dclm_sdir, [(body_dup, dup_c, dup_g, "train", "raw")])
    bc_s: set[bytes] = set()
    bg_s: set[bytes] = set()
    rc_s: set[bytes] = set()
    rg_s: set[bytes] = set()
    meta_s: dict[int, tuple[bytes, bytes, bool]] = {}

    def _iter(sdir: Path, source: str) -> Iterator[PackableRecord]:
        return iter_staged_uncommitted(
            [sdir], source, blocked_content=bc_s, blocked_groups=bg_s, blocked_rendered=set(),
            reserved_content=rc_s, reserved_groups=rg_s, dedup_group_on_commit=True, record_meta_out=meta_s,
        )

    rec_fw = next(_iter(fw_sdir, "fineweb"))
    assert list(_iter(dclm_sdir, "dclm")) == []
    release_uncommitted_record(rec_fw, record_meta=meta_s, reserved_content=rc_s, reserved_groups=rg_s)
    assert (rc_s, rg_s) == (set(), set())
    rec_fw2 = next(_iter(fw_sdir, "fineweb"))
    commit_staged_record(rec_fw2, blocked_content=bc_s, blocked_groups=bg_s, record_meta=meta_s, reserved_content=rc_s, reserved_groups=rg_s)
    assert (bc_s, bg_s) == ({dup_c}, {dup_g})
    assert list(_iter(dclm_sdir, "dclm")) == []


def test_rendered_digest_blocks_identical_token_bodies(tmp_path: Path) -> None:
    body = [45] * 80
    r_dig = rendered_token_ids_digest(body)
    fw_rd = tmp_path / "fw_p04"
    _write_staged_shard(fw_rd, [(body, _digest("other_c"), _digest("other_g"), "train", "raw")])
    _ = (fw_rd / "rendered_digests.bin").write_bytes(r_dig)

    def _uncommitted(blocked_rendered: set[bytes]) -> list[PackableRecord]:
        return list(iter_staged_uncommitted([fw_rd], "fineweb", blocked_content=set(), blocked_groups=set(), blocked_rendered=blocked_rendered, reserved_content=set(), reserved_groups=set(), record_meta_out={}))

    assert len(_uncommitted(set())) == 1
    assert _uncommitted({r_dig}) == []
    assert census_staged_predicate([fw_rd], blocked_content=set(), blocked_groups=set(), blocked_rendered=set()) == (81, 1)
    assert census_staged_predicate([fw_rd], blocked_content=set(), blocked_groups=set(), blocked_rendered={r_dig}) == (0, 0)


def test_filler_reserve_respects_the_label_cap_and_leaves_fresh_supply(tmp_path: Path) -> None:
    # Sparse lengths 513..4096 (one doc per length) bounded by max_labels_by_source.
    sparse_dir = tmp_path / "sparse_fw"
    sparse_rows: list[tuple[list[int], bytes, bytes, str, str]] = []
    total_sparse_labels = 0
    for lbl_len in range(513, 4097, 4):
        sparse_rows.append(([40] * (lbl_len - 1), _digest(f"sp_{lbl_len}"), _digest(f"sp_grp_{lbl_len}"), "train", "raw"))
        total_sparse_labels += lbl_len
    _write_staged_shard(sparse_dir, sparse_rows)
    bc_sp: set[bytes] = set()
    bg_sp: set[bytes] = set()
    grp_map: dict[str, bytes] = {}
    cap_reserve = 5_000
    pool_sp, res_sp = build_non_destructive_filler_pool(
        {"fineweb": [sparse_dir], "empty_src": [sparse_dir]},
        blocked_content=bc_sp,
        blocked_groups=bg_sp,
        min_label_len=513,
        max_label_len=4096,
        per_len_cap=200,
        max_labels_by_source={"fineweb": cap_reserve, "empty_src": 0},
        group_by_parent_id_out=grp_map,
    )
    assert res_sp["empty_src"] == 0
    assert 0 < res_sp["fineweb"] <= cap_reserve
    rem_labels, _ = census_staged_predicate(
        [sparse_dir], blocked_content=bc_sp, blocked_groups=bg_sp, dedup_group=True, min_label_len=513, max_label_len=4096
    )
    assert rem_labels >= int(0.85 * total_sparse_labels)
    # Refill obeys cap_reserve: doc 517 is within the reserve, doc 561 is past it.
    _ = pool_sp.pop_exact(513)
    assert len(pool_sp.pop_exact(517)) == 1
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = pool_sp.pop_exact(561)
    blocked_before = len(bc_sp)
    release_unused_filler(pool_sp, bc_sp, blocked_groups=bg_sp, group_by_parent_id=grp_map)
    assert len(bc_sp) < blocked_before
    assert len(bg_sp) < len(grp_map)


def test_zero_cap_filler_pool_never_reserves_or_refills(tmp_path: Path) -> None:
    z_dir = tmp_path / "zero_cap_stage"
    _write_staged_shard(z_dir, [([40] * 255, _digest(f"z_{i}"), _digest(f"zg_{i}"), "train", "raw") for i in range(4)])
    z_bc: set[bytes] = set()
    z_pool, z_res = build_non_destructive_filler_pool(
        {"fineweb": [z_dir]}, blocked_content=z_bc, blocked_groups=set(), min_label_len=65, max_label_len=512,
        per_len_cap=10, max_labels_by_source={"fineweb": 0}, group_by_parent_id_out={},
    )
    assert z_res["fineweb"] == 0
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = z_pool.pop_exact(256)
    assert len(z_bc) == 0


def test_filler_refill_callback_results() -> None:
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = LengthIndexedFillerPool([], refill_fn=lambda _g: []).pop_exact(128)
    refilled_once = [False]

    def _refill_pair(_g: int) -> list[PackableRecord]:
        if refilled_once[0]:
            return []
        refilled_once[0] = True
        return [_raw("rf_a", 64), _raw("rf_b", 64, token=41)]

    assert {r.parent_id for r in LengthIndexedFillerPool([], refill_fn=_refill_pair).pop_exact(128)} == {"rf_a", "rf_b"}


def _gap(
    gap: int,
    *,
    deferred: list[PackableRecord] | None = None,
    raw: Iterator[PackableRecord] | ProportionalRawMixer | None = None,
    fillers: list[PackableRecord] | None = None,
    seq_len: int = 16,
) -> tuple[tuple[int, int], dict[str, int], list[str], int]:
    """Fill one gap; return (end position, docs written), targets by source, deferred ids left, fillers left."""
    dq = deque(deferred or [])
    pool = LengthIndexedFillerPool(fillers or [])
    committed: dict[str, int] = {}
    end = fill_gap(np.zeros(max(gap, 1), dtype=np.uint16), 0, gap, dq, raw, pool, committed, seq_len=seq_len)
    return end, committed, [r.parent_id for r in dq], pool.total_docs


def test_gap_fill_of_zero_writes_nothing() -> None:
    assert _gap(0) == ((0, 0), {}, [], 0)


def test_gap_fill_takes_an_exact_deferred_doc() -> None:
    assert _gap(48, deferred=[_raw("e", 48)]) == ((48, 1), {"fw": 48}, [], 0)


def test_gap_fill_picks_the_deferred_subset_that_sums_to_the_gap() -> None:
    assert _gap(10, deferred=[_raw("r20", 20), _raw("a", 5), _raw("b", 5)]) == ((10, 2), {"fw": 10}, ["r20"], 0)


def test_gap_fill_falls_back_to_fillers_after_many_oversized_raw_docs() -> None:
    oversized = iter([_raw(f"o{i}", 51) for i in range(34)])
    assert _gap(64, raw=oversized, fillers=[_raw(f"f{i}", 16, "filler") for i in range(6)]) == ((64, 4), {"filler": 64}, [], 2)


def test_gap_fill_uses_a_fresh_doc_when_all_deferred_docs_are_too_long() -> None:
    deferred_32 = [_raw(f"def_{i}", 1025) for i in range(32)]
    end, committed, left, _ = _gap(512, deferred=deferred_32, raw=iter([_raw("fresh_fit", 512, token=41)]), seq_len=512)
    assert (end, committed) == ((512, 1), {"fw": 512})
    assert left == [r.parent_id for r in deferred_32]


def test_gap_fill_combines_raw_docs_with_a_filler() -> None:
    hyb = [_raw("h0", 200), _raw("h1", 200, token=41)]
    assert _gap(512, deferred=hyb, fillers=[_raw("fl112", 112, token=42)], seq_len=512) == ((512, 3), {"fw": 512}, [], 0)


def test_gap_fill_second_search_wave_finds_a_pair_beyond_the_first_32_docs() -> None:
    wave2 = iter([_raw(f"w300_{i}", 300) for i in range(33)] + [_raw("w256_a", 256, token=41), _raw("w256_b", 256, token=41)])
    end, committed, left, _ = _gap(512, raw=wave2, seq_len=512)
    assert (end, committed) == ((512, 2), {"fw": 512})
    assert left == [f"w300_{i}" for i in range(33)]


def test_gap_fill_drains_a_proportional_mixer_to_its_target() -> None:
    mixer = ProportionalRawMixer(
        {"fineweb": 512}, {"fineweb": iter([_raw("r0", 200, "fineweb"), _raw("r1", 200, "fineweb", 41)])}, allow_exhaustion_tolerance=0.05
    )
    filler = [_raw("f112", 112, "fineweb", 42)]
    end, committed, _, fillers_left = _gap(512, raw=mixer, fillers=filler, seq_len=512)
    assert (end, committed, fillers_left) == ((512, 3), {"fineweb": 512}, 0)
    mixer.verify_final_exhaustion()


def test_raw_subset_search_guards() -> None:
    r5, r10, r20 = _raw("r5", 5), _raw("r10", 10), _raw("r20", 20)
    empty_pool = LengthIndexedFillerPool([])
    assert _find_exact_raw_subset_indices([], 10) is None
    assert _find_exact_raw_subset_indices([r10], 10) == [0]
    assert _find_exact_raw_subset_indices([r10], 40_000) is None
    assert _find_exact_raw_subset_indices([r20, r5, r5], 10) == [1, 2]
    assert _find_hybrid_raw_plus_filler_indices([], 100, empty_pool) is None
    assert _find_hybrid_raw_plus_filler_indices([_raw("big", 200)], 100, empty_pool) is None
    assert _find_hybrid_raw_plus_filler_indices([r20], 100, empty_pool) is None
    assert _find_hybrid_raw_plus_filler_indices([r20], 100, LengthIndexedFillerPool([_raw("f80", 80)])) == [0]


@pytest.mark.parametrize(
    ("gap", "deferred", "fillers"),
    [
        pytest.param(100, [], [], id="nothing-available"),
        pytest.param(100, [_raw("big", 200)], [], id="only-an-oversized-doc"),
        pytest.param(100, [_raw("s0", 20)], [], id="docs-too-short-in-total"),
        pytest.param(40_000, [_raw("r10", 10)], [], id="gap-beyond-filler-index"),
        pytest.param(48, [], [_raw("big_f", 40)], id="filler-without-exact-fit"),
    ],
)
def test_gap_fill_raises_when_no_exact_partition_exists(gap: int, deferred: list[PackableRecord], fillers: list[PackableRecord]) -> None:
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = _gap(gap, deferred=deferred, fillers=fillers)


@pytest.mark.parametrize(("label", "updates", "streams", "seq_len"), [("le_smoke", 4, 8, 8192), ("ext_smoke", 8, 32, 2048)])
def test_smoke_geometries_pack_exactly_to_the_mixer_targets(tmp_path: Path, label: str, updates: int, streams: int, seq_len: int) -> None:
    blens = np.full(384, 2, dtype="<u2")
    blens[:32] = 0
    tot_t = updates * streams * seq_len
    src_targets = {"fineweb": (tot_t * 3) // 4, "dclm": tot_t - (tot_t * 3) // 4}
    raw_iters = {
        "fineweb": iter([_raw(f"{label}_fw_{i}", 1024, "fineweb") for i in range(600)]),
        "dclm": iter([_raw(f"{label}_dc_{i}", 1024, "dclm", 41) for i in range(300)]),
    }
    mix_sm = ProportionalRawMixer(src_targets, raw_iters, allow_exhaustion_tolerance=0.05)
    pend_sm: deque[PackableRecord] = deque()
    dry_res = pack_block(
        root_dir=tmp_path, subdir="extension", block_id=0, updates=updates, streams=streams, seq_len=seq_len,
        atomic_by_update={}, raw_stream=mix_sm,
        filler_records=LengthIndexedFillerPool([_raw(f"{label}_fl_{i}", 512, "fineweb", 42) for i in range(32)]),
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64, source_revision="r",
        provenance="p", deduplication="d", pending_raw=pend_sm, on_commit=mix_sm.record_committed,
    )
    for u_rec in pend_sm:
        mix_sm.release_unconsumed(u_rec)
    mix_sm.verify_final_exhaustion()
    assert dry_res.targets_by_source == src_targets
    assert len(dry_res.targets_by_source_by_update) == updates


def test_mixer_detects_premature_exhaustion_after_an_unconsumed_release() -> None:
    short_mix = ProportionalRawMixer({"fw": 100}, {"fw": iter([_raw("x0", 100)])})
    rec_x0 = short_mix.next_fitting(10**9)
    assert rec_x0 is not None
    assert short_mix.next_fitting(10**9) is None
    short_mix.release_unconsumed(rec_x0)
    with pytest.raises(RuntimeError, match="exhausted"):
        short_mix.verify_final_exhaustion()


def _ll_records(count: int, label_len: int = 300) -> list[PackableRecord]:
    return [PackableRecord("local_loops", f"ll_{i}", (40,) * (label_len - 1), atomic=True, kind="tool_loop") for i in range(count)]


def test_schedulable_capacity_matches_two_passes_and_saturates_on_slots() -> None:
    docs_1k = [_chat(f"p{i}", 300) for i in range(1000)]
    sched_cap = compute_schedulable_atomic_capacity(
        {"chat": docs_1k}, total_updates=288_000, streams=128, updates_per_block=4000, seq_len=512, max_uses_by_source={"chat": 2},
    )
    assert sched_cap["chat"] == 600_000
    sat_cap = compute_schedulable_atomic_capacity(
        {"chat": docs_1k[:20]}, total_updates=12, streams=2, updates_per_block=12, seq_len=512, max_uses_by_source={"chat": 2},
    )
    assert sat_cap["chat"] == 11 * 2 * 300  # 11 non-final updates x 2 streams, not 20 x 300 x 2.


def test_schedulable_capacity_joint_saturation_and_budget() -> None:
    kwargs: dict[str, object] = {
        "total_updates": 4, "streams": 8, "updates_per_block": 4, "seq_len": 8192,
        "max_uses_by_source": {"local_loops": 2}, "joint": True,
    }
    assert compute_schedulable_atomic_capacity({"local_loops": _ll_records(25)}, **kwargs)["local_loops"] == 24 * 300  # pyright: ignore[reportArgumentType]
    budgeted = compute_schedulable_atomic_capacity(
        {"local_loops": _ll_records(25)}, budget_by_source={"local_loops": 3_000}, **kwargs  # pyright: ignore[reportArgumentType]
    )
    assert budgeted["local_loops"] == 3_000


def test_schedulable_capacity_counts_global_parent_uses_and_empty_sources() -> None:
    assert compute_schedulable_atomic_capacity({}, total_updates=4, streams=1) == {}
    assert compute_schedulable_atomic_capacity({"chat": []}, total_updates=4, streams=1, max_uses_by_source={"chat": 1})["chat"] == 0
    rec_a = _chat("p0", 16)

    def _cap(uses: dict[tuple[str, str], int]) -> int:
        return compute_schedulable_atomic_capacity(
            {"chat": [rec_a]}, total_updates=4, streams=1, updates_per_block=4, seq_len=16,
            max_uses_by_source={"chat": 2}, global_parent_uses=uses,
        )["chat"]

    assert _cap({}) == 32
    assert _cap({("chat", "p0"): 1}) == 16


def test_scheduler_overflow_and_saturation() -> None:
    with pytest.raises(RuntimeError, match="Atomic schedule overflow"):
        _ = schedule_atomic_updates_with_report(
            {"chat": [_chat(f"p{i}", 6) for i in range(5)]}, total_updates=4, streams=1, updates_per_block=4, seq_len=16,
        )
    recs_ov = _ll_records(6)
    with pytest.raises(RuntimeError, match="Atomic schedule overflow"):
        _ = schedule_atomic_updates_with_report({"local_loops": recs_ov}, total_updates=2, streams=2, updates_per_block=2, seq_len=512, saturate_on_overflow=False)
    sched_sat, rep_sat = schedule_atomic_updates_with_report({"local_loops": recs_ov}, total_updates=2, streams=2, updates_per_block=2, seq_len=512, saturate_on_overflow=True)
    # Only update 0 may take partial records; it has one slot per stream.
    assert {u: len(v) for u, v in sched_sat.items()} == {0: 2}
    assert rep_sat.placed_count_by_source["local_loops"] == 2
    with pytest.raises(RuntimeError, match="No safe non-boundary update"):
        _ = schedule_atomic_updates_with_report({"local_loops": recs_ov[:1]}, total_updates=1, streams=2, updates_per_block=1, seq_len=512)
    with pytest.raises(ValueError, match="total_updates"):
        _ = schedule_atomic_updates_with_report({"chat": [_chat("p0", 16)]}, total_updates=0, streams=1)


def test_quota_planner_caps_atomic_sources_at_supply() -> None:
    kwargs: dict[str, object] = {
        "total_targets": 262_144,
        "ppm_by_source": {"long_fineweb": 530_000, "long_dclm": 400_000, "hermes": 35_000, "local_loops": 35_000},
        "min_record_len_by_source": {"hermes": 300, "local_loops": 300},
        "min_closed_tool_loop_len_by_source": {"hermes": 300, "local_loops": 300},
    }

    def _plan(tool_supply: int) -> dict[str, int]:
        return plan_feasible_phase_quotas(
            "long_extension",
            supply_by_source={"long_fineweb": 500_000, "long_dclm": 500_000, "hermes": tool_supply, "local_loops": tool_supply},
            closed_tool_loop_supply_by_source={"hermes": tool_supply, "local_loops": tool_supply},
            **kwargs,  # pyright: ignore[reportArgumentType]
        ).feasible_targets

    uncapped = _plan(800_000)
    assert uncapped["hermes"] > 8_400
    capped = _plan(8_400)
    assert (capped["hermes"], capped["local_loops"]) == (8_400, 8_400)
    assert sum(capped.values()) == sum(uncapped.values()) == 262_144


def test_quota_planner_rejects_tool_loops_shorter_than_the_closed_loop_minimum() -> None:
    kwargs: dict[str, object] = {
        "total_targets": 10_000,
        "ppm_by_source": {"fineweb": 990_000, "local_loops": 10_000},
        "supply_by_source": {"fineweb": 50_000, "local_loops": 5_000},
        "closed_tool_loop_supply_by_source": {"local_loops": 5_000},
        "min_record_len_by_source": {"local_loops": 100},
    }
    ok = plan_feasible_phase_quotas("main", min_closed_tool_loop_len_by_source={"local_loops": 100}, **kwargs)  # pyright: ignore[reportArgumentType]
    assert ok.feasible_targets["local_loops"] == 100
    with pytest.raises(ValueError, match="zero closed-loop tool targets"):
        _ = plan_feasible_phase_quotas("main", min_closed_tool_loop_len_by_source={"local_loops": 600}, **kwargs)  # pyright: ignore[reportArgumentType]


def test_reader_order_prefix_report_and_input_validation(small_main_plan: FeasibleQuotaPlan) -> None:
    balanced = [{"fineweb": 400, "dclm": 50, "local_loops": 50}] * 20
    balanced_rep = verify_reader_order_prefix_composition(small_main_plan, balanced, prefix_update_checkpoints=[10, 20])
    assert set(balanced_rep) == {"u10", "u20"}
    assert all(d <= 0.05 for d in balanced_rep["u20"].values())
    one = [{"fineweb": 100, "dclm": 10, "local_loops": 10}]
    with pytest.raises(ValueError, match="empty"):
        _ = verify_reader_order_prefix_composition(small_main_plan, [], prefix_update_checkpoints=[1])
    for bad_checkpoint in ([0], [2]):
        with pytest.raises(ValueError, match="outside reachable update range"):
            _ = verify_reader_order_prefix_composition(small_main_plan, one, prefix_update_checkpoints=bad_checkpoint)
    with pytest.raises(ValueError, match="checkpoint"):
        _ = verify_reader_order_prefix_composition(small_main_plan, one, prefix_update_checkpoints=[])
    with pytest.raises(ValueError, match="drifted by"):
        _ = verify_reader_order_prefix_composition(small_main_plan, [{}], prefix_update_checkpoints=[1])


def test_reader_order_prefix_catches_front_loaded_raw_imbalance() -> None:
    plan_f = plan_feasible_phase_quotas(
        "main", 40_000, {"fineweb": 450_000, "dclm": 450_000, "local_loops": 100_000},
        {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000},
    )
    even = [{"fineweb": 45, "dclm": 45, "local_loops": 10}] * 4000
    assert set(verify_reader_order_prefix_composition(plan_f, even, prefix_update_checkpoints=[500, 4000])) == {"u500", "u4000"}
    unbal_updates = [{"fineweb": 90, "dclm": 0, "local_loops": 10}] * 500 + [{"fineweb": 39, "dclm": 51, "local_loops": 10}] * 3500
    with pytest.raises(ValueError, match="prefix @500"):
        _ = verify_reader_order_prefix_composition(plan_f, unbal_updates, prefix_update_checkpoints=[500, 4000], max_raw_abs_share_drift=0.05)


def test_reader_order_prefix_catches_capability_drift() -> None:
    p_cap = plan_feasible_phase_quotas(
        "main", total_targets=100_000,
        ppm_by_source={"fineweb": 800_000, "hermes": 100_000, "local_loops": 100_000},
        supply_by_source={"fineweb": 200_000, "hermes": 50_000, "local_loops": 50_000},
        closed_tool_loop_supply_by_source={"hermes": 50_000, "local_loops": 50_000},
    )
    even = [{"fineweb": 800, "hermes": 100, "local_loops": 100}] * 1000
    assert set(verify_reader_order_prefix_composition(p_cap, even, prefix_update_checkpoints=[500, 1000])) == {"u500", "u1000"}
    with pytest.raises(ValueError, match=r"capability source '(?:hermes|local_loops)' drifted"):
        _ = verify_reader_order_prefix_composition(
            p_cap,
            [{"fineweb": 800, "hermes": 200, "local_loops": 0}] * 500 + [{"fineweb": 800, "hermes": 0, "local_loops": 200}] * 500,
            prefix_update_checkpoints=[500, 1000],
        )


def test_update_composition_file_lists_sources_with_counts(tmp_path: Path) -> None:
    comp_sha = write_v5_update_composition(
        tmp_path, "main", [{"fineweb": 100, "local_loops": 10}, {"fineweb": 90, "dclm": 0, "local_loops": 20}]
    )
    comp_path = tmp_path / "main" / "update_composition.json"
    assert comp_sha == sha256_file(comp_path)
    comp_doc = cast("dict[str, object]", json.loads(comp_path.read_text(encoding="utf-8")))
    assert comp_doc["num_updates"] == 2
    assert comp_doc["sources"] == ["fineweb", "local_loops"]
    assert comp_doc["counts"] == [[100, 10], [90, 20]]


def test_pg19_eval_loader_checks_tokenizer_and_documents(tmp_path: Path) -> None:
    pg_p = tmp_path / "pg19_eval.json"
    docs = [{"doc_id": 0, "token_ids": [40] * 10}]
    _ = atomic_write_json(pg_p, {"schema": "v5_pg19_eval_v1", "tokenizer_sha256": "t" * 64, "docs": docs})
    pg_items, _ = load_pg19_eval(pg_p, "t" * 64)
    assert pg_items == docs
    with pytest.raises(ValueError, match="tokenizer_sha256 mismatch"):
        _ = load_pg19_eval(pg_p, "0" * 64)
    _ = atomic_write_json(pg_p, {"schema": "v5_pg19_eval_v1", "tokenizer_sha256": "t" * 64, "docs": []})
    with pytest.raises(ValueError, match="no documents"):
        _ = load_pg19_eval(pg_p, "t" * 64)


def test_verified_tokenizer_loads_from_the_data_mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good_vocab = {tok: i for i, tok in enumerate(V5_SPECIAL_TOKENS)}
    for i in range(len(V5_SPECIAL_TOKENS), 49_152):
        good_vocab[f"w{i}"] = i
    tok_ok = Tokenizer(WordLevel(good_vocab, unk_token=V5_SPECIAL_TOKENS[0]))
    tok_dir = tmp_path / "scaling_v5" / "smoke" / "b01"
    tok_dir.mkdir(parents=True)
    tok_ok.save(str(tok_dir / "tokenizer.json"))
    tok_sha = sha256_file(tok_dir / "tokenizer.json")
    monkeypatch.setattr(mt_mod, "REMOTE_DATA_MOUNT", str(tmp_path))
    loaded_tok, loaded_sha = _load_verified_tokenizer("scaling_v5/smoke/b01/tokenizer.json", 49_152, expected_eod_id=0, expected_sha256=tok_sha)
    assert loaded_sha == tok_sha
    assert loaded_tok.get_vocab_size() == 49_152
    with pytest.raises(ValueError, match="SHA-256"):
        _ = _load_verified_tokenizer("scaling_v5/smoke/b01/tokenizer.json", 49_152, expected_eod_id=0, expected_sha256="0" * 64)


def test_public_eval_requires_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _require_cuda() == torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU required"):
        _ = _require_cuda()


def test_lambada_task_scoring_matches_evaluate_lambada() -> None:
    model = AROLanguageModel(_tiny_cfg())
    tok = train_tiny_v5_tokenizer(384)
    items: list[dict[str, object]] = [{"prompt": "hello world", "target": " test"}, {"prompt": "The quick brown", "target": " fox"}]
    direct = evaluate_lambada(model, tok, [LambadaExample(str(r["prompt"]), str(r["target"])) for r in items])
    scored = _score_single_task(model, tok, "lambada_openai", items)
    assert scored == direct
    assert (scored["n_examples"], scored["target_utf8_bytes"]) == (2, 9)


def test_eval_task_cache_reuses_verified_rows_and_rejects_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_root = tmp_path / "eval_cache"
    called_fresh = [0]
    rows: list[dict[str, object]] = [{"prompt": "fresh", "choices": ["x", "y"], "label": 1}]

    def _fake_fetch() -> list[dict[str, object]]:
        called_fresh[0] += 1
        return rows

    monkeypatch.setitem(pe_mod._TASK_FETCHERS, "hellaswag", _fake_fetch)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pe_mod.runs_vol, "commit", lambda: None)
    fresh_rows, fresh_sha = _load_or_cache_task("hellaswag", cache_root)
    assert (called_fresh[0], fresh_rows) == (1, rows)
    cached = cast("dict[str, object]", json.loads((cache_root / "hellaswag.json").read_text(encoding="utf-8")))
    assert cached == {"task": "hellaswag", "sha256": fresh_sha, "items": rows}
    cached_rows, cached_sha = _load_or_cache_task("hellaswag", cache_root)
    assert (called_fresh[0], cached_rows, cached_sha) == (1, rows, fresh_sha)
    _ = (cache_root / "hellaswag.json").write_text(
        json.dumps({"task": "hellaswag", "sha256": "0" * 64, "items": [{"prompt": "x"}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="corrupt cached benchmark"):
        _ = _load_or_cache_task("hellaswag", cache_root)
    with pytest.raises(ValueError, match="unsupported task"):
        _ = _load_or_cache_task("nonexistent_task_xyz", cache_root)


def test_chunked_bpb_matches_unchunked() -> None:
    model = AROLanguageModel(_tiny_cfg())
    ids = torch.tensor([0, 40, 41, 42, 43, 44, 45, 46, 47], dtype=torch.long)
    byte_table = [0] * 32 + [2] * (384 - 32)
    chunked = exact_masked_text_bpb(model, ids, byte_table, n_batches=1, batch_size=1, seq_len=8, max_eval_tokens=4)
    unchunked = exact_masked_text_bpb(model, ids, byte_table, n_batches=1, batch_size=1, seq_len=8)
    assert chunked.scored_targets == unchunked.scored_targets == 8
    assert chunked.scored_utf8_bytes == unchunked.scored_utf8_bytes == 16
    assert chunked.mean_nll == pytest.approx(unchunked.mean_nll, rel=1e-6)
    assert chunked.bpb == pytest.approx(unchunked.bpb, rel=1e-6)


SMOLTALK_CALC_TOOLS: dict[str, object] = {
    "xml_tools": [
        json.dumps({"type": "function", "function": {"name": "calc", "description": "math", "parameters": {"type": "object", "properties": {}}}})
    ]
}
SMOLTALK_CALC_RESPONSE: dict[str, object] = {"role": "tool", "id": "u1", "tool_call_id": "u1", "name": "calc", "content": "4"}


def _calc_row(tool_message: dict[str, object]) -> dict[str, object]:
    return {
        "chat_template_kwargs": SMOLTALK_CALC_TOOLS,
        "messages": [
            {"role": "user", "content": "calc"},
            {"role": "assistant", "content": '<tool_call>{"id":"u1","name":"calc","arguments":{}}</tool_call>'},
            tool_message,
            {"role": "assistant", "content": "4"},
        ],
    }


def test_smoltalk2_tool_response_with_consistent_aliases_is_accepted() -> None:
    conv = adapt_smoltalk2_row(_calc_row(SMOLTALK_CALC_RESPONSE))
    assert conv is not None
    (call,) = conv.turns[-3].tool_calls
    assert conv.turns[-2].tool_responses == (ToolResponse(call.id, "calc", 4),)


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"name": "wrong"}, id="wrong-name"),
        pytest.param({"id": "wrong"}, id="id-alias-conflict"),
        pytest.param({"tool_call_id": 123}, id="non-string-call-id"),
        pytest.param({"name": 99}, id="non-string-name"),
        pytest.param({"content": '{"name":"wrong","content":"4"}'}, id="wrong-name-in-envelope"),
    ],
)
def test_smoltalk2_tool_response_alias_conflicts_are_rejected(override: dict[str, object]) -> None:
    assert adapt_smoltalk2_row(_calc_row({**SMOLTALK_CALC_RESPONSE, **override})) is None


@pytest.fixture
def tiny_run(tmp_path: Path) -> tuple[Path, Path, ScalingJobSpec]:
    data_root = tmp_path / "data"
    _ = _build_certified_tiny_v5_release(data_root / "tiny_v5")
    return data_root, tmp_path / "runs", _tiny_spec("cov_r")


def test_segmented_run_resumes_repairs_its_latest_checkpoint_and_is_idempotent(tiny_run: tuple[Path, Path, ScalingJobSpec]) -> None:
    d_root, o_root, base = tiny_run
    sp_seg = replace(base, segment_steps=1)
    res_s1 = run_scaling_segment(sp_seg, data_root=d_root, output_root=o_root, device="cpu")
    assert (res_s1.end_step, res_s1.completed) == (1, False)
    assert (o_root / "cov_r" / "telemetry.json").is_file()
    res_s2 = run_scaling_segment(replace(sp_seg, resume_from="cov_r/resume_step_000001.pt"), data_root=d_root, output_root=o_root, device="cpu")
    assert (res_s2.end_step, res_s2.completed) == (2, True)
    (o_root / "cov_r" / "resume_latest.pt").unlink()
    (o_root / "cov_r" / "segment_result_step_000002.json").unlink()
    (o_root / "cov_r" / "segment_result.json").unlink()
    res_rep = run_scaling_segment(replace(sp_seg, resume_from="cov_r/resume_step_000002.pt"), data_root=d_root, output_root=o_root, device="cpu")
    assert res_rep.end_step == 2
    assert res_rep.probe_manifest_sha256 == res_s2.probe_manifest_sha256
    assert (o_root / "cov_r" / "resume_latest.pt").is_file()
    res_idem = run_scaling_segment(replace(sp_seg, resume_from="cov_r/resume_step_000002.pt"), data_root=d_root, output_root=o_root, device="cpu")
    assert (res_idem.end_step, res_idem.history) == (2, res_s2.history)


def test_microbatch_must_be_a_multiple_of_block_streams(tiny_run: tuple[Path, Path, ScalingJobSpec]) -> None:
    d_root, o_root, base = tiny_run
    with pytest.raises(ValueError, match="positive multiple of block streams"):
        _ = run_scaling_segment(replace(base, run_name="cov_bad_mb", microbatch_size=3), data_root=d_root, output_root=o_root, device="cpu")


def test_run_lineage_hash_covers_fast_hopper(tiny_run: tuple[Path, Path, ScalingJobSpec]) -> None:
    d_root, _, base = tiny_run
    man_c = verify_corpus_manifest(d_root / "tiny_v5", phase="main", verify_train=False)
    h0 = compute_run_lineage_sha256(base, man_c)
    assert compute_run_lineage_sha256(replace(base), man_c) == h0
    assert compute_run_lineage_sha256(replace(base, fast_hopper=not base.fast_hopper), man_c) != h0


def test_717m_long_extension_smoke_dev_eval_shape() -> None:
    arch_sm, sched_sm = resolve_717m_preset("717m_smoke")
    sp_le_sm = make_717m_phase_spec(arch_sm, sched_sm, run_name="pr", corpus_subdir="scaling_v5/smoke_v5/b01", phase="long_extension")
    assert dev_eval_shape(sp_le_sm) == (16, 1)


def test_phase_transition_writes_telemetry_with_ancestry(tmp_path: Path) -> None:
    d_root = tmp_path / "data"
    o_root = tmp_path / "out"
    _ = _build_certified_tiny_v5_release(d_root / "tiny_v5")
    # Optional model fields left at None must survive the checkpoint round trip.
    cfg_defaults = AROLMConfig(
        vocab_size=384, max_seq_len=32, num_channels=4, spatial_dim=8,
        emergent_frame_dim=8, n_layers=1, n_heads=2, scalar_dim=16, eod_token_id=0,
    )
    sp_main = replace(
        _tiny_spec("p06_main"), model_cfg=asdict(cfg_defaults), cooldown_start_step=2, cooldown_steps=0, min_lr=1e-4, seed=42
    )
    res_main = run_scaling_segment(sp_main, data_root=d_root, output_root=o_root, device="cpu")
    assert res_main.completed
    tel = cast("dict[str, object]", json.loads((o_root / "p06_main" / "telemetry.json").read_text(encoding="utf-8")))
    assert cast("dict[str, object]", tel["ancestry"])["corpus_phase"] == "main"
    assert set(cast("dict[str, object]", cast("dict[str, object]", tel["optimization"])["module_grad_norms"])) == {
        "body_grad_norm", "embedding_grad_norm", "readout_grad_norm",
    }
    sp_ext = replace(
        sp_main, run_name="p06_ext", corpus_phase="extension", target_steps=4, cooldown_start_step=4,
        expected_parent_phase="main", expected_parent_step=2, reset_data_cursor=True, resume_from="p06_main/resume_step_000002.pt",
    )
    res_ext = run_scaling_segment(sp_ext, data_root=d_root, output_root=o_root, device="cpu")
    assert (res_ext.completed, res_ext.end_step) == (True, 4)
    ext_tel = cast("dict[str, object]", json.loads((o_root / "p06_ext" / "telemetry.json").read_text(encoding="utf-8")))
    ancestry = cast("dict[str, object]", ext_tel["ancestry"])
    assert (ancestry["corpus_phase"], ancestry["expected_parent_phase"], ancestry["expected_parent_step"]) == ("extension", "main", 2)
    assert ancestry["parent_checkpoint_sha256"] == res_ext.parent_checkpoint_sha256


def test_nonfinite_training_step_writes_failure_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d_root = tmp_path / "data"
    o_root = tmp_path / "out"
    _ = _build_certified_tiny_v5_release(d_root / "tiny_v5")

    def _nan_step(
        rt: object, spec: object, step_idx: int, cursor: int, *, count_eods: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
        _ = (rt, spec, step_idx, count_eods)
        return torch.tensor(float("nan")), torch.tensor(float("nan")), 1e-3, cursor + 1, 0

    monkeypatch.setattr(sr_mod, "execute_step_update", _nan_step)
    with pytest.raises(RuntimeError, match="Non-finite"):
        _ = run_scaling_segment(_tiny_spec("p07_nonfinite"), data_root=d_root, output_root=o_root, device="cpu")
    nf_dir = o_root / "p07_nonfinite"
    nf_tel = cast("dict[str, object]", json.loads((nf_dir / "telemetry.json").read_text(encoding="utf-8")))
    assert cast("dict[str, object]", nf_tel["counters"])["nonfinite_events"] == 1
    nf_rec = cast("dict[str, object]", json.loads((nf_dir / "failure.json").read_text(encoding="utf-8")))
    assert (nf_rec["nonfinite_events"], nf_rec["error_type"], nf_rec["run_name"]) == (1, "RuntimeError", "p07_nonfinite")


def test_cooldown_v2_scheduler_residual_replay_uniform_tail_and_packed_accounting(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Regression gates for Codex §1.1 & §5 reasoning-starvation fix and scheduled-vs-packed parity."""
    from aro.data.v5_recipe import verify_cooldown_v2_tail_composition  # noqa: PLC0415

    # 1. Exact 1-label residual reproduction (`budget = 1,000,001` for 1,000 x 1,000-label records):
    #    MUST place 0 replay labels AND populate the final quarter uniformly (~250 records, NOT 0!).
    total_updates = 32_000
    updates_per_block = 4_000
    recs_1k = [
        PackableRecord("system_think", f"st_{i}", (40,) * 999, atomic=True, kind="reasoning")
        for i in range(1_000)
    ]
    sched_res, rep_res = schedule_atomic_updates_with_report(
        {"system_think": recs_1k},
        total_updates=total_updates,
        streams=32,
        updates_per_block=updates_per_block,
        seq_len=2048,
        budget_by_source={"system_think": 1_000_001},
        max_uses_by_source={"system_think": 2},
        seed=42,
    )
    assert rep_res.unique_labels_by_source["system_think"] == 1_000_000
    assert rep_res.replay_labels_by_source["system_think"] == 0
    final_q_count = sum(len(v) for u, v in sched_res.items() if u >= 24_000)
    assert 240 <= final_q_count <= 260
    # Verify block-end safety across all 8 blocks.
    assert all((u + 1) % updates_per_block != 0 for u in sched_res)
    per_block_counts = [
        sum(r.label_len for u, recs in sched_res.items() if b * updates_per_block <= u < (b + 1) * updates_per_block for r in recs)
        for b in range(8)
    ]
    assert all(c > 0 for c in per_block_counts)
    res_blocks_meta: list[dict[str, object]] = [
        {"block_id": b, "scored_targets": 262_144_000, "targets_by_source": {"system_think": per_block_counts[b]}}
        for b in range(8)
    ]
    tail_res = verify_cooldown_v2_tail_composition(res_blocks_meta, reasoning_sources=("system_think",))
    assert float(cast("float", tail_res["tail_relative_drift"])) < 0.05

    # 2. Genuine partial replay (`100` unique records, `budget = 150,000` -> 50 single-use + 50 replayed):
    #    Replayed copies stay in `[0, U//2)` and `[U//2, U)` with `>= U//4` separation AND uniform quarters.
    recs_100 = [
        PackableRecord("multiturn_think", f"mt_{i}", (41,) * 999, atomic=True, kind="reasoning")
        for i in range(100)
    ]
    sched_rep, rep_partial = schedule_atomic_updates_with_report(
        {"multiturn_think": recs_100},
        total_updates=800,
        streams=16,
        updates_per_block=100,
        seq_len=2048,
        budget_by_source={"multiturn_think": 150_000},
        max_uses_by_source={"multiturn_think": 2},
        seed=42,
    )
    assert rep_partial.unique_labels_by_source["multiturn_think"] == 100_000
    assert rep_partial.replay_labels_by_source["multiturn_think"] == 50_000
    by_parent: dict[str, list[int]] = {}
    for u, u_recs in sched_rep.items():
        for r in u_recs:
            by_parent.setdefault(r.parent_id, []).append(u)
    replayed_parents = [sorted(us) for us in by_parent.values() if len(us) == 2]
    assert len(replayed_parents) == 50
    for u1, u2 in replayed_parents:
        assert u1 < 400
        assert u2 >= 400
        assert u2 - u1 >= 200
    quarter_counts = [
        sum(len(v) for u, v in sched_rep.items() if q * 200 <= u < (q + 1) * 200)
        for q in range(4)
    ]
    assert sum(quarter_counts) == 150
    for qc in quarter_counts:
        assert abs(qc - 37.5) <= 3.0

    # 3. Exact scheduled-vs-packed label & replay accounting across 4 packed blocks (mixed residual + replay).
    u_per_blk = 8
    n_blks = 4
    tot_u = u_per_blk * n_blks
    streams = 4
    seq_len = 64
    pools: dict[str, list[PackableRecord]] = {
        "system_think": [PackableRecord("system_think", f"s_{i}", (40,) * 19, atomic=True, kind="reasoning") for i in range(16)],
        "multiturn_think": [PackableRecord("multiturn_think", f"m_{i}", (41,) * 19, atomic=True, kind="reasoning") for i in range(8)],
        "openthoughts": [PackableRecord("openthoughts", f"o_{i}", (42,) * 19, atomic=True, kind="reasoning") for i in range(8)],
    }
    budgets = {"system_think": 16 * 20 + 1, "multiturn_think": 12 * 20, "openthoughts": 8 * 20}
    max_uses = {"system_think": 2, "multiturn_think": 2, "openthoughts": 1}
    cap_est = compute_schedulable_atomic_capacity(
        pools,
        total_updates=tot_u,
        streams=streams,
        updates_per_block=u_per_blk,
        seq_len=seq_len,
        max_uses_by_source=max_uses,
        budget_by_source=budgets,
        joint=True,
        seed=42,
    )
    full_sched, full_rep = schedule_atomic_updates_with_report(
        pools,
        total_updates=tot_u,
        streams=streams,
        updates_per_block=u_per_blk,
        seq_len=seq_len,
        max_uses_by_source=max_uses,
        budget_by_source=budgets,
        seed=42,
    )
    assert cap_est == full_rep.total_labels_by_source
    assert full_rep.total_labels_by_source == {
        "system_think": 320,
        "multiturn_think": 240,
        "openthoughts": 160,
    }
    assert full_rep.replay_labels_by_source == {
        "system_think": 0,
        "multiturn_think": 80,
        "openthoughts": 0,
    }

    blens = np.full(128, 2, dtype="<u2")
    blens[:32] = 0
    raw_stream = iter(
        PackableRecord("fineweb", f"fw_{i}", (50,) * 15, atomic=False) for i in range(2_000)
    )
    filler_pool = LengthIndexedFillerPool(
        [PackableRecord("fineweb", f"fl_{k}_{j}", (60,) * (k - 1), atomic=False) for k in range(2, 65) for j in range(16)]
    )
    seen_parents: set[tuple[str, str]] = set()
    packed_by_src: dict[str, int] = {}
    packed_replay = 0
    packed_meta: list[dict[str, object]] = []
    for b_id in range(n_blks):
        u_lo = b_id * u_per_blk
        blk_atom = {u - u_lo: recs for u, recs in full_sched.items() if u_lo <= u < u_lo + u_per_blk}
        res = pack_block(
            root_dir=tmp_path / "cd2_pack",
            subdir="extension",
            block_id=b_id,
            updates=u_per_blk,
            streams=streams,
            seq_len=seq_len,
            atomic_by_update=blk_atom,
            raw_stream=raw_stream,
            filler_records=filler_pool,
            byte_lengths=blens,
            tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64,
            source_revision="cd2",
            provenance="test",
            deduplication="test",
            seen_atomic_parents=seen_parents,
        )
        packed_replay += res.replay_targets
        for k, v in res.targets_by_source.items():
            packed_by_src[k] = packed_by_src.get(k, 0) + v
        packed_meta.append(
            {"block_id": b_id, "scored_targets": res.scored_targets, "targets_by_source": res.targets_by_source}
        )
    for src, expected_lbls in full_rep.total_labels_by_source.items():
        assert packed_by_src[src] == expected_lbls
    assert packed_replay == full_rep.total_replay_labels
    _ = verify_cooldown_v2_tail_composition(packed_meta)
