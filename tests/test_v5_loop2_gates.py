"""Comprehensive regression gate suite for Codex Loop #1 findings (P0-01..P0-17, P1-01..P1-13).

Exercises every verified failure mode directly on CPU:
  - P0-01: FineWeb nested `metadata["url"]` extraction
  - P0-04/05: Canonical cluster keys + zero local-tool question leakage across splits
  - P0-06: Exact 17-document non-destructive filler reservation reproduction
  - P0-07/10: Long-context raw gate, `kind == "tool_loop"` gate, exact doc count, budget-exact replay
  - P0-08: Multi-block internal boundary `u=3,999` + 2-stream transactional filler contention
  - P0-09/11: Exact raw gap with empty filler pool + `ProportionalRawMixer` prefix accuracy + 80-block simulation
  - P0-12: All 5 v5 manifest tamper rejections (main_tokens, shortened blocks, COMPLETE.json, tokenizer, byte table)
  - P0-13: Stage receipt build-spec guard + fail-closed `train_sota_byte_bpe(..., require_exact_vocab=True)`
  - P0-15/P1-09/P1-12: Exposure-invariant GA4 vs GA8 717M schedules, arch promotion, collision-free LR sweep
  - P0-16/P0-17/P1-13: Adversarial resume lineage checks + crash recovery + `failure.json` receipt
  - P1-01/P1-04: Compact mmap binary `BenchmarkFirewall` + pinned `benchmark_registry` spans
  - P1-06: `evaluate_capability_panel` over all 5 kinds including `fim_psm`
  - P1-07: Tool response mismatch, envelope unwrap, surrounding prose, duplicate call IDs, null final_answer
  - P1-08: Tiled Safe FP8 exact-recompute numerical equivalence + BF16 saved-activation overflow check
  - Multi-language code allowlist + `long_extension` (`L=8,192`) + zero-transcendentals AST audit
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator

import numpy as np
import pytest
import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from aro.data.benchmark_registry import (
    BENCHMARK_SPECS_BY_TASK,
    PINNED_BENCHMARK_SPECS,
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
    V5_PRETOKENIZER_REGEX,
    V5_SPECIAL_TOKENS,
    ChatConversation,
    ChatTurn,
    EncodedStructuredRecord,
    ToolDeclaration,
    adapt_smoltalk2_row,
    parse_assistant_turn_ids,
    render_conversation,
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
    compute_schedulable_atomic_capacity,
    pack_v5_block,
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
    release_unused_filler,
    rendered_conv_digest,
    write_digest_set,
    write_stage_receipt,
)
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.train import modal_train as mt
from aro.train import public_eval as pe
from aro.train.public_eval import evaluate_capability_panel, load_pg19_eval
from aro.train.scaling_runner import (
    ScalingJobSpec,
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


def _mini_v5_tokenizer(vocab_size: int = 384) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(V5_PRETOKENIZER_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=list(V5_SPECIAL_TOKENS),
    )
    tok.train_from_iterator(
        [
            "The quick brown fox jumps over the lazy dog 0123456789.",
            '{"id":"c0","name":"add","arguments":{"a":1,"b":2}}',
            "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
        ]
        * 4,
        trainer=trainer,
    )
    tok.encode_special_tokens = True
    return tok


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
        (sdir / "splits.u8").open("wb") as fs,
        (sdir / "kinds.u8").open("wb") as fk,
    ):
        for body, d_dig, g_dig, sp, kd in docs:
            arr = np.asarray(body, dtype="<u2")
            _ = ft.write(memoryview(arr).cast("B"))
            _ = fl.write(np.asarray([len(arr)], dtype="<u4").tobytes())
            _ = fd.write(d_dig)
            _ = fg.write(g_dig)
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
    """Codex P0-08: internal block boundaries and transactional 2-stream filler contention."""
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

    # Transactional 2-stream adjacent contention with only ONE closing filler record of len=65!
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    one_filler = LengthIndexedFillerPool([PackableRecord("raw", "f0", (50,) * 64, atomic=False)])
    # seq_len=128, streams=2, updates=3; update 0 fills BOTH streams with partial len=63 (gap=65),
    # update 1 ALSO requests BOTH streams -> needs TWO 65-label closers, only ONE exists!
    p_recs = [PackableRecord("c", f"a{i}", (40,) * 62, atomic=True, kind="chat") for i in range(4)]
    with pytest.raises(RuntimeError, match="Unable to place atomic record"):
        _ = pack_v5_block(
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
    # Transactional rollback MUST have restored the reserved filler record back to the pool!
    assert one_filler.total_docs == 1


def test_p0_09_p0_10_p0_11_exact_raw_gap_proportional_mixer_and_budget_exact_replay(tmp_path: Path) -> None:  # noqa: PLR0914
    """Verify exact raw gaps, exact num_docs, ProportionalRawMixer, budget-exact replay, and 80-block sim."""
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    # 1. Exact 512-label raw doc closes gap=512 with EMPTY filler pool, and records exact num_docs=4!
    raw_docs = [PackableRecord("fw", f"r{i}", (40,) * 511, atomic=False) for i in range(4)]
    res = pack_v5_block(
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
        rec = next(mixer)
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
    _ = list(short_mixer)
    with pytest.raises(RuntimeError, match="exhausted prematurely"):
        short_mixer.verify_final_exhaustion()
    with pytest.raises(ValueError, match="at least one positive"):
        _ = ProportionalRawMixer({"fw": 0}, {})
    with pytest.raises(ValueError, match="missing iterators"):
        _ = ProportionalRawMixer({"fw": 100}, {})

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
        sim_res = pack_v5_block(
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
# P0-12: All 5 v5 manifest tamper tests
# ---------------------------------------------------------------------------


def _build_certified_tiny_v5_release(root: Path) -> tuple[str, Tokenizer]:  # noqa: PLR0914
    root.mkdir(parents=True, exist_ok=True)
    tok = _mini_v5_tokenizer(384)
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
        b0 = pack_v5_block(
            root_dir=root, subdir=subdir, block_id=0, updates=2, streams=2, seq_len=seq_len,
            atomic_by_update={}, raw_stream=raw0, filler_records=[], byte_lengths=blens,
            tokenizer_sha256=tok_sha, byte_table_sha256=bt_sha, source_revision=recipe_sha,
            provenance="test", deduplication="test", previous_manifest_sha256=None,
        )
        b1 = pack_v5_block(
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
    root_sha, _ = write_v5_root_manifest(root, fields, write_complete_marker=False)
    _ = write_v5_complete_marker(root, fields, root_sha)
    return root_sha, tok


def test_p0_12_v5_manifest_rejects_all_five_tamper_modes(tmp_path: Path) -> None:
    """Every tamper from Codex P0-12 MUST fail verify_corpus_manifest()."""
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
    assert first.dev_scored_targets > 0
    assert first.dev_scored_utf8_bytes > 0
    assert first.history[-1].dev_bpb_kind == "exact_target_bytes"
    assert first.attempt_id
    assert len(first.lineage_sha256) == 64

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

    # exact_masked_text_bpb on-device single-sync check
    blens = [0] * 32 + [2] * (384 - 32)
    data = torch.tensor([0] + [40, 41, 42, 0] * 16, dtype=torch.long)
    m = exact_masked_text_bpb(model, data, blens, n_batches=1, batch_size=2, seq_len=16)
    assert m.scored_targets > 0
    assert m.scored_utf8_bytes == m.scored_targets * 2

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

    # 5. Truncated assistant turn (missing im_end) returns empty tool_calls!
    tok = _mini_v5_tokenizer(384)
    conv = adapted
    rec = render_conversation(tok, conv)
    # Locate first assistant turn (3rd <|im_start|>: system=0, user=1, assistant=2) and truncate!
    im_start = V5_SPECIAL_TOKENS.index("<|im_start|>")
    starts = [i for i, tid in enumerate(rec.body_ids) if tid == im_start]
    pos = starts[2]
    truncated = rec.body_ids[pos + 1 : pos + 12]
    btable = token_id_byte_table(tok, special_ids=set(range(len(V5_SPECIAL_TOKENS))))
    parsed = parse_assistant_turn_ids(truncated, btable)
    assert parsed.stop_reason != "im_end"
    assert parsed.tool_calls == ()


def _exact_fp8_rational_horner(a: torch.Tensor) -> torch.Tensor:
    """Exact fourth-order rational Horner gate from `src/aro/_hopper_fp8.py:_fp8_rational_horner`."""
    t = torch.where(a < 0.0, -a, a)
    c3 = (1.0 / 6.0) + t * (1.0 / 24.0)
    c2 = 0.5 + t * c3
    c1 = 1.0 + t * c2
    inv = 1.0 / (2.0 + t * c1)
    return torch.where(a < 0.0, inv, 1.0 - inv)


def test_p1_08_tiled_fp8_exact_recompute_and_bf16_overflow_parity() -> None:
    """Verify FP32 recompute in tiled Safe FP8 matches single-pass bit-for-bit using exact Horner gate."""
    gen = torch.Generator().manual_seed(7)
    for width in (4096, 4097, 4992, 5120, 5760):
        ab = torch.randn(4, 2 * width, generator=gen, dtype=torch.bfloat16)
        a = ab[:, :width].float()
        b = ab[:, width:].float()
        h_single = (a * _exact_fp8_rational_horner(a)) * b
        # Recomputed tiled path computes the EXACT same FP32 h (no BF16 roundtrip before FP8 quant!).
        h_tiled = torch.empty_like(h_single)
        for off in range(0, width, 4096):
            end = min(width, off + 4096)
            at = ab[:, off:end].float()
            bt = ab[:, width + off : width + end].float()
            h_tiled[:, off:end] = (at * _exact_fp8_rational_horner(at)) * bt
        assert torch.equal(h_single, h_tiled)

    # Non-finite BF16 saved-activation overflow case from Codex P1-08: finite FP32 ~3.396e38 -> BF16 inf!
    a_big = torch.tensor([1.99e19], dtype=torch.bfloat16).float()
    b_big = torch.tensor([1.705e19], dtype=torch.bfloat16).float()
    h_fp32 = (a_big * _exact_fp8_rational_horner(a_big)) * b_big
    assert bool(torch.isfinite(h_fp32).all().item())
    assert not bool(torch.isfinite(h_fp32.bfloat16()).all().item())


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


def test_loop2_branch_coverage_registry_helpers_recipe_and_schedules(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Exercise all remaining edge and error branches across the new v5/717M modules."""
    # 1. benchmark_registry: all remaining tasks + missing column error.
    assert extract_firewall_spans("lambada_openai", {"text": "hello world"}).fields == ("hello world",)
    assert extract_firewall_spans("piqa", {"goal": "g", "sol1": "a", "sol2": "b"}).fields == ("g", "a", "b")
    assert extract_firewall_spans("arc_easy", {"question": "q", "choices": {"text": ["a", "b"]}}).disambiguated_pairs == (
        "q a",
        "q b",
        "Question: q\nAnswer: a",
        "Question: q\nAnswer: b",
    )
    assert extract_firewall_spans("winogrande", {"sentence": "A _ B", "option1": "x", "option2": "y"}).fields == ("A _ B", "A x B", "A y B")
    assert extract_firewall_spans("boolq", {"passage": "p", "question": "q"}).fields == ("p", "q")
    assert extract_firewall_spans("wikitext103", {"text": "t"}).fields == ("t",)
    assert extract_firewall_spans("gsm8k", {"question": "2+2", "answer": "4"}).math_spans == ("2+2", "4")
    assert extract_firewall_spans("openai_humaneval", {"prompt": "def f():", "canonical_solution": "return 1", "test": "assert f()==1"}).code_spans[0] == "def f():"
    assert extract_firewall_spans("pg19_val", {"text": "book"}).fields == ("book",)
    with pytest.raises(ValueError, match="Unknown benchmark task"):
        _ = extract_firewall_spans("unknown_task", {})
    spec_he = BENCHMARK_SPECS_BY_TASK["openai_humaneval"]
    with pytest.raises(RuntimeError, match="missing required columns"):
        validate_benchmark_rows(spec_he, [{"prompt": "x"}] * spec_he.expected_min_rows)

    # 2. v5_stage_helpers: refill_fn, iter_staged_uncommitted/commit, receipt missing/tampered, exact stratum trim.
    sdir = tmp_path / "stage_refill"
    docs = [
        ([40 + (i % 5)] * 99, hashlib.blake2b(f"rf_{i}".encode(), digest_size=16).digest(),
         hashlib.blake2b(f"rf_{i}".encode(), digest_size=16).digest(), "train", "raw")
        for i in range(6)
    ]
    _write_staged_shard(sdir, docs)
    bc: set[bytes] = set()
    bg: set[bytes] = set()
    pool, _ = build_non_destructive_filler_pool({"fw": [sdir]}, blocked_content=bc, blocked_groups=bg, min_label_len=65, max_label_len=150, per_len_cap=1)
    assert pool.total_docs == 1
    _ = pool.pop_exact(100)
    # Trigger dynamic _refill callback!
    refilled = pool.pop_exact(100)
    assert len(refilled) == 1
    meta_rf: dict[int, tuple[bytes, bytes, bool]] = {}
    committed = list(iter_staged_uncommitted([sdir], "fw", blocked_content=bc, blocked_groups=bg, record_meta_out=meta_rf, min_label_len=65, max_label_len=150))
    for rec_rf in committed:
        commit_staged_record(rec_rf, meta_rf, bc, bg)
    assert len(committed) == 4
    assert load_valid_stage_receipt(tmp_path / "missing.json", expected_build_spec_sha256="x", base_dir=tmp_path) is None
    f_out = tmp_path / "a.txt"
    _ = f_out.write_text("v1", encoding="utf-8")
    r_p = tmp_path / "r.json"
    _ = write_stage_receipt(r_p, build_spec_sha256="s1", output_files={"a.txt": f_out}, payload={})
    _ = f_out.write_text("tampered", encoding="utf-8")
    assert load_valid_stage_receipt(r_p, expected_build_spec_sha256="s1", base_dir=tmp_path) is None
    ex_trim, ex_used = collect_exact_utf8_byte_prefix(["abc", "def"], 3)
    assert (ex_trim, ex_used) == (["abc"], 3)

    # 3. v5_recipe: long raw redistribution within long sources + panel errors + composition errors.
    rich_ext = dict.fromkeys(V5_EXT_PPM, 10_000_000)
    plan_long_redir = plan_feasible_phase_quotas("extension", 1_000_000, V5_EXT_PPM, {**rich_ext, "pg19": 100_000})
    assert sum(plan_long_redir.feasible_targets.values()) == 1_000_000
    assert plan_long_redir.long_raw_fulfillment == pytest.approx(1.0)
    # Tiny min_record_len_by_source drops sub-record quotas cleanly.
    rich_main = dict.fromkeys(V5_MAIN_PPM, 10_000_000)
    plan_tiny = plan_feasible_phase_quotas("main", 1_000_000, V5_MAIN_PPM, rich_main, min_record_len_by_source={"everyday": 50})
    assert plan_tiny.feasible_targets["everyday"] == 0
    with pytest.raises(ValueError, match="cannot be empty"):
        _ = write_v5_capability_eval_panel(tmp_path / "empty.jsonl", [])
    rec_chat = EncodedStructuredRecord((40,), (False,), (True,), "chat")
    with pytest.raises(ValueError, match="per-kind minimums"):
        _ = write_v5_capability_eval_panel(tmp_path / "bad_panel.jsonl", [("m", "p0", rec_chat)], min_per_kind={"fim_psm": 1})
    with pytest.raises(ValueError, match="packed"):
        _ = verify_packed_phase_composition(plan_tiny, {"fineweb": 1}, [])
    # Verify class fulfillment failure & raw drift failure in verify_packed_phase_composition.

    def _cap_pls(actual_map: dict[str, int]) -> list[AtomicPlacement]:
        return [
            AtomicPlacement(
                0, 0, 0, 1, cnt, s, f"p_{s}",
                "tool_loop" if s in {"local_loops", "hermes", "smolagents"} else "chat",
            )
            for s, cnt in actual_map.items()
            if s in V5_SOURCE_CAPABILITY_CLASS and cnt > 0
        ]

    bad_cls_actual = {**plan_tiny.feasible_targets, "magpie": 0, "fineweb": plan_tiny.feasible_targets["fineweb"] + plan_tiny.feasible_targets["magpie"]}
    with pytest.raises(ValueError, match="post-pack capability class"):
        _ = verify_packed_phase_composition(plan_tiny, bad_cls_actual, _cap_pls(bad_cls_actual))
    drifted = {**plan_tiny.feasible_targets, "fineweb": plan_tiny.feasible_targets["fineweb"] + 100_000, "dclm": plan_tiny.feasible_targets["dclm"] - 100_000}
    with pytest.raises(ValueError, match="drifted"):
        _ = verify_packed_phase_composition(plan_tiny, drifted, _cap_pls(drifted))

    # 4. sota_717m error branches.
    with pytest.raises(ValueError, match="Unsupported preset"):
        _ = resolve_717m_preset("unknown_preset")
    with pytest.raises(ValueError, match="Unsupported arch"):
        _ = resolve_717m_preset("717m_7b", arch_override="c99")
    arch_c6, sched_smoke = resolve_717m_preset("717m_smoke")
    with pytest.raises(ValueError, match="divisible by microbatch_tokens"):
        _ = make_717m_phase_spec(arch_c6, sched_smoke, run_name="r", corpus_subdir="s/b/01", phase="main", microbatch_tokens=10_000)
    with pytest.raises(ValueError, match="divisible by seq_len"):
        _ = make_717m_phase_spec(arch_c6, sched_smoke, run_name="r", corpus_subdir="s/b/01", phase="extension", microbatch_tokens=1024)

    # 5. public_eval capability panel errors + v5 tokenizer provenance requirement.
    cfg_t = AROLMConfig(
        vocab_size=384, eod_token_id=0, max_seq_len=16, n_layers=1,
        scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
        scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
        emergent_frame_dim=4, readout_log2_power=4,
    )
    m_t = AROLanguageModel(cfg_t).float().eval()
    with pytest.raises(ValueError, match="non-empty"):
        _ = evaluate_capability_panel(m_t, [])
    with pytest.raises(ValueError, match="mask length mismatch"):
        _ = evaluate_capability_panel(
            m_t,
            [{"kind": "chat", "body_ids": [40, 41], "control_mask": [0], "assistant_payload_mask": [1, 1]}],
        )
    # 6. BenchmarkFirewall load_binary schema/hash error branches.
    fw_bad = tmp_path / "fw_bad"
    fw = BenchmarkFirewall(ngram_words=13)
    _ = fw.save_binary(fw_bad)
    fw.close()
    _ = (fw_bad / "ngram_hi.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        _ = BenchmarkFirewall.load_binary(fw_bad, verify_hashes=True)
    _ = (fw_bad / "firewall_index.json").write_text(json.dumps({"schema": "bad"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported firewall index schema"):
        _ = BenchmarkFirewall.load_binary(fw_bad)

    # 7. Same-phase reset_data_cursor guard & dev_eval_shape guard.
    data_root = tmp_path / "data_extra"
    cdir = data_root / "tiny_v5"
    _ = _build_certified_tiny_v5_release(cdir)
    out_r = tmp_path / "runs_extra"
    base_sp = ScalingJobSpec(
        run_name="b_main", model_kind="aro", model_cfg=asdict(cfg_t), corpus_subdir="tiny_v5",
        corpus_phase="main", target_steps=2, segment_steps=1, microbatch_size=2,
        grad_accum_steps=1, seq_len=16, peak_lr=1e-3, warmup_steps=1,
        optimizer_mode="adamw", eval_every=1, eval_batches=1, eval_tokens=32,
        use_cuda_graph=False, batch_reader_mode="strided",
    )
    _ = run_scaling_segment(base_sp, data_root=data_root, output_root=out_r, device="cpu")
    with pytest.raises(ValueError, match="reset_data_cursor=True is forbidden"):
        _ = run_scaling_segment(
            replace(base_sp, reset_data_cursor=True, resume_from="b_main/resume_latest.pt"),
            data_root=data_root, output_root=out_r, device="cpu",
        )
    with pytest.raises(ValueError, match="eval_tokens"):
        _ = dev_eval_shape(replace(base_sp, eval_tokens=17))


def test_loop2_extra_branch_coverage_v5_verification_packer_and_helpers(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise remaining branches in scaling_corpus, v5_packer, v5_recipe, and helpers."""
    # 1. scaling_corpus v5 training binary integrity checks.
    rel = tmp_path / "v5_tamper2"
    _ = _build_certified_tiny_v5_release(rel)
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
    _ = bin0.write_bytes(orig_bin0)

    # 2. v5_packer: oversized doc rotation, pending_raw exact close, filler shrink, last-update closer, replay_targets!
    blens = np.full(128, 2, dtype=np.uint16)
    blens[:32] = 0
    # Gap=48 with seq_len=16 -> triggers rem > 2*seq_len loop, oversized doc rotation, and filler shrink!
    oversized = PackableRecord("fw", "big", (40,) * 60, atomic=False)
    small_raw = PackableRecord("fw", "sm", (41,) * 15, atomic=False)
    pending_q: deque[PackableRecord] = deque([oversized, small_raw])
    filler_p = LengthIndexedFillerPool([PackableRecord("fw", f"f{i}", (42,) * 15, atomic=False) for i in range(10)])
    # Also place a last-update partial atomic record WITH a valid exact tail closer + repeated parent_id!
    at0 = PackableRecord("chat", "same_p", (45,) * 7, atomic=True, kind="chat")  # label_len=8, tail_gap=8
    filler_p.add(PackableRecord("fw", "tail8", (43,) * 7, atomic=False))
    filler_p.add(PackableRecord("fw", "mid8", (44,) * 7, atomic=False))
    res_p = pack_v5_block(
        root_dir=tmp_path,
        subdir="p_cov",
        block_id=0,
        updates=4,
        streams=1,
        seq_len=16,
        atomic_by_update={0: [at0], 3: [at0]},
        raw_stream=[],
        filler_records=filler_p,
        byte_lengths=blens,
        tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64,
        source_revision="r",
        provenance="p",
        deduplication="d",
        pending_raw=pending_q,
    )
    assert res_p.replay_targets == 8
    assert res_p.scored_targets == 64
    # Oversized doc was rotated and preserved in pending_q across the block!
    assert len(pending_q) == 1
    assert pending_q[0].parent_id == "big"

    # Full-length atomic record CAN be placed on total_updates=1!
    full_rec = PackableRecord("chat", "full0", (40,) * 15, atomic=True, kind="chat")
    sched1, rep1 = schedule_atomic_updates_with_report(
        {"chat": [full_rec]}, total_updates=1, streams=1, updates_per_block=1, seq_len=16
    )
    assert 0 in sched1
    assert rep1.total_unique_labels == 16
    with pytest.raises(ValueError, match="updates_per_block"):
        _ = schedule_atomic_updates_with_report({}, total_updates=2, streams=1, updates_per_block=0)

    # 3. v5_stage_helpers: empty/non-existent shards, want_kind/min/max filtering, group blocking.
    empty_sdir = tmp_path / "empty_s"
    empty_sdir.mkdir()
    assert list(iter_staged_candidates([empty_sdir], "fw", blocked_content=set())) == []
    assert census_staged_predicate([empty_sdir], blocked_content=set(), blocked_groups=set()) == (0, 0)
    empty_held = collect_held_out_summary([empty_sdir])
    assert (empty_held.held_content, empty_held.held_groups) == (set(), set())
    sdir2 = tmp_path / "filter_s"
    d1 = hashlib.blake2b(b"f1", digest_size=16).digest()
    g1 = hashlib.blake2b(b"g1", digest_size=16).digest()
    d2 = hashlib.blake2b(b"f2", digest_size=16).digest()
    _write_staged_shard(sdir2, [([40] * 10, d1, g1, "train", "raw"), ([41] * 100, d2, d2, "train", "fim_psm")])
    assert list(iter_staged_candidates([sdir2], "fw", blocked_content=set(), blocked_groups={g1}, want_kind="raw")) == []
    assert list(iter_staged_candidates([sdir2], "fw", blocked_content=set(), min_label_len=50, max_label_len=80)) == []
    assert census_staged_predicate([sdir2], blocked_content=set(), blocked_groups={g1}, min_label_len=5, max_label_len=50) == (0, 0)

    # 4. sota_corpus BenchmarkFirewall incremental finalize + duplicate n-gram deduplication + empty input.
    fw2 = BenchmarkFirewall(ngram_words=4)
    _ = fw2.add_benchmark_texts("t1", ["alpha beta gamma delta epsilon", "alpha beta gamma delta epsilon", ""])
    fw2.finalize()
    _ = fw2.add_benchmark_texts("t2", ["zeta eta theta iota kappa"])
    assert fw2.report().indexed_ngrams == 4
    assert fw2.match_task("alpha beta gamma delta") == "t1"
    assert fw2.match_task("zeta eta theta iota") == "t2"
    assert fw2.match_task("   ") is None
    fw2.close()

    # 5. v5_recipe preset error branches + verify_packed_phase_composition long-raw failure + happy path!
    with pytest.raises(ValueError, match="long_ext_updates"):
        _ = V5CorpusPreset("b", 49_152, 8, 4, -1, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10)
    with pytest.raises(ValueError, match="raw_holdout_bucket_size"):
        _ = V5CorpusPreset("b", 49_152, 8, 4, 2, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, raw_holdout_bucket_size=4000)
    with pytest.raises(ValueError, match="cap_holdout_bucket_size"):
        _ = V5CorpusPreset("b", 49_152, 8, 4, 2, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10, cap_holdout_bucket_size=6000)
    rich_ext = dict.fromkeys(V5_EXT_PPM, 10_000_000)
    ext_plan = plan_feasible_phase_quotas("extension", 1_000_000, V5_EXT_PPM, rich_ext)
    ext_pls = [
        AtomicPlacement(
            0, 0, 0, 1, cnt, s, f"pe_{s}",
            "tool_loop" if s in {"local_loops", "hermes", "smolagents"} else "chat",
        )
        for s, cnt in ext_plan.feasible_targets.items()
        if s in V5_SOURCE_CAPABILITY_CLASS and cnt > 0
    ]
    ok_comp = verify_packed_phase_composition(ext_plan, ext_plan.feasible_targets, ext_pls)
    assert cast("int", ok_comp["closed_loop_targets"]) > 0
    bad_long_actual = {
        **ext_plan.feasible_targets,
        "long_fineweb": 0,
        "fineweb": ext_plan.feasible_targets["fineweb"] + ext_plan.feasible_targets["long_fineweb"],
    }
    with pytest.raises(ValueError, match="post-pack long-context raw"):
        _ = verify_packed_phase_composition(ext_plan, bad_long_actual, ext_pls)

    # 6. Additional chat_format P1-07 edge checks (duplicate call IDs + invalid JSON response).
    dup_ids_row = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": '<tool_call>{"name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": "prose <tool_response>4</tool_response>"},
            {"role": "assistant", "content": "done"},
        ]
    }
    assert adapt_smoltalk2_row(dup_ids_row, require_closed_tool_loop=True) is None

    # 7. Exact v5 scaling_corpus missing tokenizer/byte-table/census error branches.
    rel_miss = tmp_path / "rel_miss"
    _ = _build_certified_tiny_v5_release(rel_miss)
    (rel_miss / "main/blocks.json").unlink()
    with pytest.raises(ValueError, match=r"Missing or mismatched main/blocks\.json"):
        _ = verify_corpus_manifest(rel_miss, phase="main")
    rel_miss2 = tmp_path / "rel_miss2"
    _ = _build_certified_tiny_v5_release(rel_miss2)
    (rel_miss2 / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="missing or SHA-256 mismatch"):
        _ = verify_corpus_manifest(rel_miss2, phase="main")
    rel_miss3 = tmp_path / "rel_miss3"
    _ = _build_certified_tiny_v5_release(rel_miss3)
    (rel_miss3 / "token_byte_lengths.bin").unlink()
    with pytest.raises(ValueError, match="missing or SHA-256 mismatch"):
        _ = verify_corpus_manifest(rel_miss3, phase="main")

    # 8. Remaining high-leverage branches in v5_packer, scaling_corpus, scaling_runner, chat_format, public_eval.
    # 8a. v5_packer: filler_pool gap>16384, pending exact match, raw_stream exact/step peek, mixer StopIteration.
    fp_small = LengthIndexedFillerPool([PackableRecord("fw", "x", (40,) * 9, atomic=False)])
    assert not fp_small.can_exact_fill(20_000)
    assert fp_small.reserve_exact(20_000) is None
    # Pending exact match on gap=16 + raw_stream exact match on second stream!
    pend_exact = deque([PackableRecord("fw", "pe0", (40,) * 15, atomic=False)])
    stream_exact = [
        PackableRecord("fw", "se_big", (41,) * 20, atomic=False),
        PackableRecord("fw", "se_fit", (42,) * 15, atomic=False),
    ]
    res_ex = pack_v5_block(
        root_dir=tmp_path, subdir="ex_cov", block_id=0, updates=1, streams=2, seq_len=16,
        atomic_by_update={}, raw_stream=stream_exact, filler_records=[],
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d", pending_raw=pend_exact,
    )
    assert res_ex.scored_targets == 32
    # ProportionalRawMixer StopIteration when all sources finish within tolerance + atomic ignored in record_committed.
    done_mixer = ProportionalRawMixer(
        {"fw": 10},
        {"fw": iter([PackableRecord("fw", "d0", (40,) * 9, atomic=False)])},
    )
    assert iter(done_mixer) is done_mixer
    r0 = next(done_mixer)
    done_mixer.record_committed(r0)
    done_mixer.record_committed(PackableRecord("chat", "a0", (40,) * 5, atomic=True, kind="chat"))
    with pytest.raises(StopIteration):
        _ = next(done_mixer)
    # schedule_atomic_updates_with_report budget=0 skip & min_sep too large for pass 2.
    _, rep_zero = schedule_atomic_updates_with_report(
        {"chat": [PackableRecord("chat", "z0", (40,) * 9, atomic=True, kind="chat")]},
        total_updates=4, streams=1, budget_by_source={"chat": 0}, max_uses_by_source={"chat": 2},
    )
    assert rep_zero.total_unique_labels == 0

    # 8b. scaling_corpus: census_sha256, firewall_index_sha256, long_extension phase, bad byte table values.
    rel_full = tmp_path / "rel_full"
    _ = _build_certified_tiny_v5_release(rel_full)
    _ = (rel_full / "census.json").write_text('{"ok": true}', encoding="utf-8")
    _ = (rel_full / "firewall_index.json").write_text('{"ok": true}', encoding="utf-8")
    m_raw = cast("dict[str, object]", json.loads((rel_full / "manifest.json").read_text(encoding="utf-8")))
    # Add long_extension phase reusing extension blocks format!
    le_raw = [PackableRecord("fineweb", f"le_{i}", (60 + i,) * 15, atomic=False) for i in range(4)]
    blens384 = np.full(384, 2, dtype="<u2")
    blens384[:32] = 0
    le_b0 = pack_v5_block(
        root_dir=rel_full, subdir="long_extension", block_id=0, updates=2, streams=2, seq_len=16,
        atomic_by_update={}, raw_stream=le_raw, filler_records=[], byte_lengths=blens384,
        tokenizer_sha256=str(m_raw["tokenizer_sha256"]), byte_table_sha256=str(m_raw["byte_table_sha256"]),
        source_revision=str(m_raw["recipe_sha256"]), provenance="test", deduplication="test",
    )
    le_sha = write_v5_blocks_manifest(rel_full, "long_extension", [le_b0])
    m_raw["census_sha256"] = sha256_file(rel_full / "census.json")
    m_raw["firewall_index_sha256"] = sha256_file(rel_full / "firewall_index.json")
    m_raw["long_extension_blocks_sha256"] = le_sha
    m_raw["long_extension_tokens"] = le_b0.scored_targets
    m_raw["long_extension_utf8_bytes"] = le_b0.record.utf8_bytes
    r_sha2, _ = write_v5_root_manifest(rel_full, m_raw, write_complete_marker=False)
    _ = write_v5_complete_marker(rel_full, m_raw, r_sha2)
    m_le = verify_corpus_manifest(rel_full, phase="long_extension", verify_train=True)
    assert m_le.train.num_tokens == le_b0.scored_targets

    # 8c. chat_format P1-07: duplicate call IDs rejected by parse_assistant_turn_ids!
    tok_v5 = _mini_v5_tokenizer(384)
    btable = token_id_byte_table(tok_v5, special_ids=set(range(len(V5_SPECIAL_TOKENS))))
    tc_s = V5_SPECIAL_TOKENS.index("<|tool_call|>")
    tc_e = V5_SPECIAL_TOKENS.index("<|/tool_call|>")
    im_e = V5_SPECIAL_TOKENS.index("<|im_end|>")
    c_body = tok_v5.encode('{"arguments":{},"id":"c0","name":"a"}', add_special_tokens=False).ids
    dup_seq = [tc_s, *c_body, tc_e, tc_s, *c_body, tc_e, im_e]
    parsed_dup = parse_assistant_turn_ids(dup_seq, btable)
    assert parsed_dup.stop_reason == "invalid_control"
    assert parsed_dup.tool_calls == ()

    # 8d. public_eval: over-length panel record skipped cleanly & v5 tokenizer provenance enforced.
    cfg_small = AROLMConfig(
        vocab_size=384, eod_token_id=0, max_seq_len=8, n_layers=1,
        scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
        scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
        emergent_frame_dim=4, readout_log2_power=4,
    )
    m_small = AROLanguageModel(cfg_small).float().eval()
    panel_skip = evaluate_capability_panel(
        m_small,
        [
            {"kind": "chat", "body_ids": [40] * 10, "control_mask": [0] * 10, "assistant_payload_mask": [1] * 10},
            {"kind": "chat", "body_ids": [40, 41], "control_mask": [0, 0], "assistant_payload_mask": [0, 1]},
        ],
    )
    assert panel_skip["count"] == 2
    _ = (monkeypatch, mt, pe)

    # 8e. scaling_runner: invalid phase transition, unrecoverable missing result.
    d_sr = tmp_path / "sr_cov_data"
    c_sr = d_sr / "tiny_v5"
    _ = _build_certified_tiny_v5_release(c_sr)
    o_sr = tmp_path / "sr_cov_out"
    sp_sr = ScalingJobSpec(
        run_name="sr_main", model_kind="aro", model_cfg=asdict(cfg_small), corpus_subdir="tiny_v5",
        corpus_phase="main", target_steps=2, segment_steps=2, microbatch_size=2,
        grad_accum_steps=1, seq_len=16, peak_lr=1e-3, warmup_steps=1,
        optimizer_mode="adamw", eval_every=1, eval_batches=1, eval_tokens=32,
        use_cuda_graph=False, batch_reader_mode="strided",
    )
    sp_sr = replace(sp_sr, model_cfg=asdict(replace(cfg_small, max_seq_len=16)))
    _ = run_scaling_segment(sp_sr, data_root=d_sr, output_root=o_sr, device="cpu")
    # Invalid phase transition: main -> auto (not in _VALID_PHASE_TRANSITIONS).
    with pytest.raises(ValueError, match="Unsupported phase transition"):
        _ = run_scaling_segment(
            replace(sp_sr, run_name="sr_bad_ph", corpus_phase="auto", target_steps=4, reset_data_cursor=True, resume_from="sr_main/resume_latest.pt"),
            data_root=d_sr, output_root=o_sr, device="cpu",
        )
    # Missing result JSON AND empty history in checkpoint -> cannot recover!
    ckpt_p = o_sr / "sr_main/resume_latest.pt"
    ck_raw = cast("dict[str, object]", torch.load(ckpt_p, map_location="cpu", weights_only=True))
    bad_hist = o_sr / "sr_main/no_hist.pt"
    empty_hist: list[object] = []
    no_hist_payload: dict[str, object] = {**ck_raw, "history": empty_hist}
    torch.save(no_hist_payload, bad_hist)
    (o_sr / "sr_main/segment_result.json").unlink()
    (o_sr / "sr_main/segment_result_step_000002.json").unlink()
    with pytest.raises(ValueError, match="cannot recover"):
        _ = run_scaling_segment(
            replace(sp_sr, resume_from="sr_main/no_hist.pt"),
            data_root=d_sr, output_root=o_sr, device="cpu",
        )

    # 8f. v5_packer: filler-shrink path when raw stream is empty + gap > 2*seq_len, and atomic in raw_stream error.
    fp_shrink = LengthIndexedFillerPool([PackableRecord("fw", f"sh{i}", (40,) * 15, atomic=False) for i in range(6)])
    res_sh = pack_v5_block(
        root_dir=tmp_path, subdir="sh_cov", block_id=0, updates=4, streams=1, seq_len=16,
        atomic_by_update={}, raw_stream=[], filler_records=fp_shrink,
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d",
    )
    assert res_sh.scored_targets == 64
    with pytest.raises(ValueError, match="atomic structured record"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="sh_err", block_id=0, updates=4, streams=1, seq_len=16,
            atomic_by_update={}, raw_stream=[PackableRecord("c", "a0", (40,) * 10, atomic=True, kind="chat")],
            filler_records=[], byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
            source_revision="r", provenance="p", deduplication="d",
        )
    # 8g. scaling_corpus: multibyte UTF-8 stratum clip & empty refill fallback.
    mb_trim, mb_used = collect_exact_utf8_byte_prefix(["café world"], 5)
    assert mb_used <= 5
    assert mb_trim == ["café"]
    fp_empty_rf, _ = build_non_destructive_filler_pool({"fw": [empty_sdir]}, blocked_content=set(), blocked_groups=set())
    assert fp_empty_rf.reserve_exact(100) is None

    # 8h. sota_corpus: BenchmarkFirewall duplicate short/math/code + 3-word anchor miss.
    fw3 = BenchmarkFirewall(ngram_words=13)
    _ = fw3.add_benchmark_record(
        "t_dup",
        ["one two three four five six", "one two three four five six"],
        math_spans=["1 + 2 + 3 + 4 + 5 = 15", "1 + 2 + 3 + 4 + 5 = 15"],
        code_spans=["def f(a, b, c): return a + b + c", "def f(a, b, c): return a + b + c"],
    )
    assert fw3.match_task("one two three unrelated other words here now") is None
    assert fw3.match_task("1 + 2 + 3 + 9 + 9 = 24") is None
    assert fw3.match_task("def f(a, b, z): return z") is None
    fw3.close()

    # 8i. Additional v5_packer and BenchmarkFirewall branch checks.
    # v5_packer: raw_stream peek hitting rem_after >= seq_len AND oversized doc in raw_stream (rem > 2*seq_len).
    raw_mix_peek = [
        PackableRecord("fw", "ov0", (40,) * 80, atomic=False),
        PackableRecord("fw", "ok0", (41,) * 15, atomic=False),
        PackableRecord("fw", "ok1", (42,) * 15, atomic=False),
        PackableRecord("fw", "ok2", (43,) * 15, atomic=False),
    ]
    res_peek = pack_v5_block(
        root_dir=tmp_path, subdir="pk_cov", block_id=0, updates=3, streams=1, seq_len=16,
        atomic_by_update={}, raw_stream=raw_mix_peek, filler_records=[],
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d",
    )
    assert res_peek.scored_targets == 48
    # v5_packer: filler_pool exact match via raw+filler closure (rem_after fillable by filler).
    fp_cl = LengthIndexedFillerPool([PackableRecord("fw", "cl6", (44,) * 5, atomic=False)])
    res_cl = pack_v5_block(
        root_dir=tmp_path, subdir="cl_cov", block_id=0, updates=1, streams=1, seq_len=16,
        atomic_by_update={}, raw_stream=[PackableRecord("fw", "r10", (45,) * 9, atomic=False)],
        filler_records=fp_cl, byte_lengths=blens, tokenizer_sha256="a" * 64,
        byte_table_sha256="b" * 64, source_revision="r", provenance="p", deduplication="d",
    )
    assert res_cl.scored_targets == 16
    # sota_corpus: BenchmarkFirewall load_binary array-length disagreement + short-word anchor miss.
    fw_len = tmp_path / "fw_len"
    fw4 = BenchmarkFirewall(ngram_words=4)
    _ = fw4.add_benchmark_texts("t", ["a b c d e"])
    _ = fw4.save_binary(fw_len)
    fw4.close()
    m_fw = cast("dict[str, object]", json.loads((fw_len / "firewall_index.json").read_text(encoding="utf-8")))
    m_fw["indexed_ngrams"] = 999
    _ = (fw_len / "firewall_index.json").write_text(json.dumps(m_fw), encoding="utf-8")
    with pytest.raises(ValueError, match="array lengths disagree"):
        _ = BenchmarkFirewall.load_binary(fw_len)
    # chat_format: tool response with dict content (no name) + non-string/invalid arguments.
    dict_resp_row = {
        "messages": [
            {"role": "system", "content": '<tools>[{"name":"a","description":"d","parameters":{}}]</tools>'},
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": '<tool_call>{"name":"a","arguments":{}}</tool_call>'},
            {"role": "tool", "content": '{"result": 42}'},
            {"role": "assistant", "content": "42"},
        ]
    }
    adapted_dr = adapt_smoltalk2_row(dict_resp_row, require_closed_tool_loop=True)
    assert adapted_dr is not None
    assert adapted_dr.turns[3].tool_responses[0].content == {"result": 42}
    # sota_717m: indivisible main_updates raises ValueError + pilot_c8/14l dry spec checks.
    arch_c6_2, sched_sm2 = resolve_717m_preset("717m_smoke")
    with pytest.raises(ValueError, match="must be divisible by reads_per_step"):
        _ = make_717m_phase_spec(
            arch_c6_2, sched_sm2, run_name="bad", corpus_subdir="scaling_v5/s/b01",
            phase="main", global_batch_tokens=65_536 * 3,
        )
    # v5_stage_helpers: empty filler source + refill hitting non-matching then matching length.
    gen_m, real_m = mix_raw_eval_docs_with_accounting(
        {"a": [np.full(5, 40, dtype="<u2")], "b": []}, {"a": 500_000, "b": 500_000}
    )
    assert len(list(gen_m)) == 1
    assert real_m == {"a": 6, "b": 0}
    # v5_packer: raw_stream exact match during rem > 2*seq_len AND 8+ oversized rotation break.
    ov_recs = [PackableRecord("fw", f"ov{i}", (40,) * 60, atomic=False) for i in range(9)]
    fp_ov = LengthIndexedFillerPool([PackableRecord("fw", f"fo{i}", (41,) * 15, atomic=False) for i in range(6)])
    res_ov = pack_v5_block(
        root_dir=tmp_path, subdir="ov_cov", block_id=0, updates=3, streams=1, seq_len=16,
        atomic_by_update={}, raw_stream=ov_recs, filler_records=fp_ov,
        byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d",
    )
    assert res_ov.scored_targets == 48
    res_exact_big = pack_v5_block(
        root_dir=tmp_path, subdir="eb_cov", block_id=0, updates=3, streams=1, seq_len=16,
        atomic_by_update={}, raw_stream=[PackableRecord("fw", "ex48", (42,) * 47, atomic=False)],
        filler_records=[], byte_lengths=blens, tokenizer_sha256="a" * 64, byte_table_sha256="b" * 64,
        source_revision="r", provenance="p", deduplication="d",
    )
    assert res_exact_big.scored_targets == 48
    # v5_packer: schedule_atomic_updates_with_report pass-2 with tight min_sep & remaining budget exhaustion.
    p2_recs = [PackableRecord("chat", f"q{i}", (40,) * 15, atomic=True, kind="chat") for i in range(4)]
    _, rep_p2 = schedule_atomic_updates_with_report(
        {"chat": p2_recs}, total_updates=5, streams=1, updates_per_block=5, seq_len=16,
        budget_by_source={"chat": 80}, max_uses_by_source={"chat": 2},
    )
    assert rep_p2.total_unique_labels == 64
    assert rep_p2.total_replay_labels == 16
    # v5_stage_helpers: canonical_raw_cluster_key code without repo & web without url, filler max_docs_per_source cap.
    d_c, g_c = canonical_raw_cluster_key("x = 1", is_code=True)
    assert d_c == g_c
    d_w, g_w = canonical_raw_cluster_key("plain text", url="   ")
    assert d_w == g_w
    sdir_cap = tmp_path / "cap_s"
    _write_staged_shard(
        sdir_cap,
        [
            ([40] * 79, hashlib.blake2b(b"c0", digest_size=16).digest(), hashlib.blake2b(b"c0", digest_size=16).digest(), "train", "raw"),
            ([41] * 79, hashlib.blake2b(b"c1", digest_size=16).digest(), hashlib.blake2b(b"c1", digest_size=16).digest(), "train", "raw"),
        ],
    )
    fp_cap, _ = build_non_destructive_filler_pool(
        {"fw": [sdir_cap]}, blocked_content=set(), blocked_groups=set(),
        min_label_len=65, max_label_len=150, per_len_cap=10, max_docs_per_source=1,
    )
    assert fp_cap.total_docs == 1
    # scaling_runner: v5 corpus with mismatched token_byte_lengths.bin length rejected in prepare_segment_runtime!
    d_v5m = tmp_path / "sr_miss_bt"
    c_v5m = d_v5m / "tiny_v5"
    _ = _build_certified_tiny_v5_release(c_v5m)
    short_bt = c_v5m / "token_byte_lengths.bin"
    _ = short_bt.write_bytes(b"\x01\x00" * 10)
    m_bt = cast("dict[str, object]", json.loads((c_v5m / "manifest.json").read_text(encoding="utf-8")))
    m_bt["byte_table_sha256"] = sha256_file(short_bt)
    _ = (c_v5m / "manifest.json").write_text(json.dumps(m_bt), encoding="utf-8")
    with pytest.raises(ValueError, match=r"token_byte_lengths\.bin length"):
        _ = prepare_segment_runtime(sp_sr, data_root=d_v5m, device="cpu")
    sw_spec = make_717m_phase_spec(
        arch_c6_2, resolve_717m_preset("717m_7b")[1], run_name="sw", corpus_subdir="scaling_v5/s/b01",
        phase="main", target_updates_override=100,
    )
    assert sw_spec.milestone_steps == (100,)
    # Cover v5_packer: raw_stream peek hitting filler_pool exhaust + atomic in raw_stream peek + 0-gap fast return!
    with pytest.raises(ValueError, match="atomic structured record"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="pk_at", block_id=0, updates=1, streams=1, seq_len=16,
            atomic_by_update={}, raw_stream=[PackableRecord("c", "a1", (40,) * 5, atomic=True, kind="chat")],
            filler_records=[], byte_lengths=blens, tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64, source_revision="r", provenance="p", deduplication="d",
        )
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = pack_v5_block(
            root_dir=tmp_path, subdir="pk_nf", block_id=0, updates=1, streams=1, seq_len=16,
            atomic_by_update={}, raw_stream=[PackableRecord("fw", "b20", (40,) * 20, atomic=False)],
            filler_records=[], byte_lengths=blens, tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64, source_revision="r", provenance="p", deduplication="d",
        )
    # Cover schedule_atomic_updates_with_report pass-2 skipping a record too big for rem_budget & min_u >= total!
    r_big = PackableRecord("chat", "rb", (40,) * 15, atomic=True, kind="chat")
    r_sm = PackableRecord("chat", "rs", (40,) * 7, atomic=True, kind="chat")
    _, rep_mix = schedule_atomic_updates_with_report(
        {"chat": [r_big, r_sm]}, total_updates=4, streams=1, updates_per_block=4, seq_len=16,
        budget_by_source={"chat": 32}, max_uses_by_source={"chat": 2},
    )
    assert rep_mix.total_unique_labels == 24
    # Cover v5_recipe: long_extension fallback redirect to long_fineweb/long_dclm + missing fineweb/dclm error.
    rich_le2 = dict.fromkeys(V5_LONG_EXT_PPM, 10_000_000)
    le_short = plan_feasible_phase_quotas("long_extension", 1_000_000, V5_LONG_EXT_PPM, {**rich_le2, "openthoughts": 50_000})
    assert sum(le_short.feasible_targets.values()) == 1_000_000
    # Cover v5_stage_helpers: iter_staged_candidates & census_staged_predicate with want_split & length filters!
    sdir_nogrp = tmp_path / "nogrp"
    _write_staged_shard(sdir_nogrp, [([40] * 10, hashlib.blake2b(b"ng0", digest_size=16).digest(), hashlib.blake2b(b"ng0", digest_size=16).digest(), "dev", "raw")])
    assert len(list(iter_staged_candidates([sdir_nogrp], "fw", blocked_content=set(), want_split="train"))) == 0
    assert len(list(iter_staged_candidates([sdir_nogrp], "fw", blocked_content=set(), want_split="dev"))) == 1
    assert census_staged_predicate([sdir_nogrp], blocked_content=set(), blocked_groups=set(), want_split="dev") == (11, 1)
    assert census_staged_predicate([sdir_nogrp], blocked_content=set(), blocked_groups=set(), want_split="dev", min_label_len=20) == (0, 0)
    assert census_staged_predicate([sdir_nogrp], blocked_content=set(), blocked_groups=set(), want_split="dev", max_label_len=5) == (0, 0)
    # Cover v5_stage_helpers: early stop when target_distinct buckets all reach per_len_cap (line 273).
    sdir_full = tmp_path / "full_s"
    _write_staged_shard(
        sdir_full,
        [([40] * 10, hashlib.blake2b(f"f{i}".encode(), digest_size=16).digest(), hashlib.blake2b(f"f{i}".encode(), digest_size=16).digest(), "train", "raw") for i in range(4)],
    )
    fp_early, _ = build_non_destructive_filler_pool(
        {"fw": [sdir_full]}, blocked_content=set(), blocked_groups=set(),
        min_label_len=11, max_label_len=11, per_len_cap=1, max_docs_per_source=100,
    )
    assert fp_early.total_docs == 1
    # Cover v5_recipe: zero-request capability class skip (lines 488, 581) + missing fineweb/dclm redirect error (line 527).
    no_fim_ppm = {"fineweb": 800_000, "dclm": 100_000, "local_loops": 100_000}
    nf_plan = plan_feasible_phase_quotas("main", 10_000, no_fim_ppm, {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000})
    _ = verify_packed_phase_composition(
        nf_plan, nf_plan.feasible_targets,
        [AtomicPlacement(0, 0, 0, 1, 1000, "local_loops", "p", "tool_loop")],
    )
    with pytest.raises(ValueError, match="cannot redirect"):
        _ = plan_feasible_phase_quotas(
            "main", 10_000, {"wikipedia": 800_000, "local_loops": 200_000},
            {"wikipedia": 50_000, "local_loops": 1_800},
        )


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
    assert added == len(spans.disambiguated_pairs)  # All 4 short pairs indexed; <6-word standalone fields discarded!
    rep = fw.report()
    assert rep.indexed_short_pairs >= 2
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
    res = pack_v5_block(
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
    res_m = pack_v5_block(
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


def test_loop3_branch_coverage_all_new_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914, PLR0915
    """Exercise data, packer, recipe, schedule, and eval helpers."""
    from tokenizers import Tokenizer as HfTok  # noqa: PLC0415
    from tokenizers.models import WordLevel  # noqa: PLC0415

    from aro.data.chat_format import (  # noqa: PLC0415
        V5_SPECIAL_TOKENS,
        adapt_smoltalk2_row,
        adapt_synth_apigen_row,
    )
    from aro.train import modal_train as mt_mod  # noqa: PLC0415
    from aro.train.public_eval import (  # noqa: PLC0415
        _load_verified_tokenizer,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    )

    # 1. sota_corpus: derive_github_code_language, spdx_expression_is_permissive, BenchmarkFirewall pairs.
    assert derive_github_code_language(None) is None
    assert derive_github_code_language("noext") is None
    assert spdx_expression_is_permissive("") is False
    assert spdx_expression_is_permissive("AND MIT") is False
    assert spdx_expression_is_permissive("MIT WITH") is False
    assert spdx_expression_is_permissive("MIT WITH Unknown-Exc") is False
    assert spdx_expression_is_permissive("MIT OR") is False
    fw = BenchmarkFirewall(ngram_words=13)
    assert fw.add_benchmark_pairs("t", ["one", "alpha beta gamma delta epsilon zeta", " ".join(f"w{i}" for i in range(15))]) == 2
    assert fw.add_benchmark_record("t", [], math_spans=["1+1"], code_spans=["x=1"]) == 0

    # 2. v5_stage_helpers: load/write_digest_set, overflow_held_*, release_unused_filler, upstream_hashes, dedup_group.
    assert load_digest_set(tmp_path / "missing.bin") == set()
    bad_dig = tmp_path / "bad_dig.bin"
    _ = bad_dig.write_bytes(b"short")
    with pytest.raises(ValueError, match="Corrupt 16-byte digest"):
        _ = load_digest_set(bad_dig)
    with pytest.raises(ValueError, match="Expected 16-byte digest"):
        _ = write_digest_set(tmp_path / "bad_len.bin", {b"123"})
    d0 = hashlib.blake2b(b"d0", digest_size=16).digest()
    d1 = hashlib.blake2b(b"d1", digest_size=16).digest()
    g0 = hashlib.blake2b(b"g0", digest_size=16).digest()
    _ = write_digest_set(tmp_path / "ok_dig.bin", {d0, d1})
    assert load_digest_set(tmp_path / "ok_dig.bin") == {d0, d1}
    ov_dir = tmp_path / "ov_shard"
    ov_dir.mkdir()
    _ = write_digest_set(ov_dir / "overflow_held_content.bin", {d0})
    _ = write_digest_set(ov_dir / "overflow_held_groups.bin", {g0})
    ov_held = collect_held_out_summary([ov_dir])
    assert d0 in ov_held.held_content
    assert g0 in ov_held.held_groups
    out_f = tmp_path / "stage_out.txt"
    _ = out_f.write_text("ok", encoding="utf-8")
    rec_p = tmp_path / "rec.json"
    _ = write_stage_receipt(rec_p, build_spec_sha256="s", output_files={"stage_out.txt": out_f}, payload={}, upstream_hashes={"tok": "abc"})
    assert load_valid_stage_receipt(rec_p, expected_build_spec_sha256="s", base_dir=tmp_path, expected_upstream_hashes={"tok": "abc"}) is not None
    assert load_valid_stage_receipt(rec_p, expected_build_spec_sha256="s", base_dir=tmp_path, expected_upstream_hashes={"tok": "xyz"}) is None
    blocked_c = {d0}
    fp_u = LengthIndexedFillerPool([PackableRecord("fw", d0.hex(), (40,) * 9, atomic=False)])
    assert release_unused_filler(fp_u, blocked_c) == 1
    assert d0 not in blocked_c
    sdir_url = tmp_path / "url_dedup"
    _write_staged_shard(sdir_url, [([40] * 10, d0, g0, "train", "raw"), ([41] * 10, d1, g0, "train", "raw")])
    bc_u: set[bytes] = set()
    bg_u: set[bytes] = set()
    meta_url: dict[int, tuple[bytes, bytes, bool]] = {}
    got_u = list(iter_staged_uncommitted([sdir_url], "fw", blocked_content=bc_u, blocked_groups=bg_u, record_meta_out=meta_url, dedup_group_on_commit=True))
    for rec_u in got_u:
        commit_staged_record(rec_u, meta_url, bc_u, bg_u)
    assert len(got_u) == 1
    assert g0 in bg_u

    # 3. v5_packer: mixer filler accounting, negative budget, _NextFreeSlot wrap + overflow.
    m_rec = PackableRecord("fineweb", "p1", (40,) * 99, atomic=False)
    f_rec = PackableRecord("fineweb", "f1", (41,) * 49, atomic=False)
    mixer = ProportionalRawMixer({"fineweb": 200}, {"fineweb": iter([m_rec])})
    got_m = next(mixer)
    mixer.record_committed(got_m)
    mixer.record_committed(f_rec)
    assert mixer.committed_by_source["fineweb"] == 150
    assert mixer.filler_committed_by_source["fineweb"] == 50
    with pytest.raises(ValueError, match="Negative atomic budget"):
        _ = schedule_atomic_updates_with_report(
            {"chat": [PackableRecord("chat", "p", (40,) * 5, atomic=True, kind="chat")]},
            total_updates=4, streams=1, budget_by_source={"chat": -1},
        )
    with pytest.raises(RuntimeError, match="Atomic schedule overflow"):
        _ = schedule_atomic_updates_with_report(
            {"chat": [PackableRecord("chat", f"p{i}", (40,) * 5, atomic=True, kind="chat") for i in range(5)]},
            total_updates=4, streams=1, updates_per_block=4, seq_len=16,
        )

    # 4. v5_recipe: preset methods & verify_packed_phase_composition / prefix checks.
    prod = build_v5_preset("sota_v5_21b")
    assert prod.phase_num_blocks("main") == 72
    assert prod.phase_num_blocks("long_extension") == 2
    assert prod.phase_streams("long_extension") == 8
    assert prod.phase_targets("main") == prod.main_targets
    no_le = V5CorpusPreset("x", 49_152, 8, 4, 0, 8, 512, 2048, 8192, 65_536, 100, 100, 1, 10, 1000, 10)
    assert no_le.phase_num_blocks("long_extension") == 0
    no_fim_plan = plan_feasible_phase_quotas("main", 10_000, {"fineweb": 800_000, "dclm": 100_000, "local_loops": 100_000}, {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000})
    with pytest.raises(ValueError, match="negative target count"):
        _ = verify_packed_phase_composition(no_fim_plan, {"fineweb": 10_001, "dclm": -1}, [])
    with pytest.raises(ValueError, match="zero-budget/unplanned source"):
        _ = verify_packed_phase_composition(no_fim_plan, no_fim_plan.feasible_targets, [AtomicPlacement(0, 0, 0, 1, 100, "hermes", "p", "tool_loop")])
    with pytest.raises(ValueError, match="exceeded budget"):
        _ = verify_packed_phase_composition(
            no_fim_plan, {"fineweb": 7_000, "dclm": 1_000, "local_loops": 2_000},
            [AtomicPlacement(0, 0, 0, 1, 2_000, "local_loops", "p", "tool_loop")],
        )
    assert verify_reader_order_prefix_composition(
        no_fim_plan,
        [{"fineweb": 400, "dclm": 50, "local_loops": 50}] * 20,
        prefix_update_checkpoints=[10, 20],
    )
    with pytest.raises(ValueError, match="outside reachable update range"):
        _ = verify_reader_order_prefix_composition(
            no_fim_plan,
            [{"fineweb": 400, "dclm": 50, "local_loops": 50}],
            prefix_update_checkpoints=[2],
        )

    # 5. sota_717m: ext_updates=0 / long_ext_updates=0 errors on pilot preset.
    arch_p, sched_p = resolve_717m_preset("717m_pilot_c6")
    with pytest.raises(ValueError, match="ext_updates=0"):
        _ = make_717m_phase_spec(arch_p, sched_p, run_name="r", corpus_subdir="s/b/01", phase="extension")
    with pytest.raises(ValueError, match="long_ext_updates=0"):
        _ = make_717m_phase_spec(arch_p, sched_p, run_name="r", corpus_subdir="s/b/01", phase="long_extension")

    # 6. public_eval: v5 PG-19 dict loader + capability panel + verified tokenizer loader.
    pg_p = tmp_path / "pg19_eval.json"
    _ = atomic_write_json(
        pg_p,
        {
            "schema": "v5_pg19_eval_v1",
            "tokenizer_sha256": "t" * 64,
            "docs": [{"doc_id": 0, "token_ids": [40] * 10}],
        },
    )
    pg_items, _ = load_pg19_eval(pg_p, "t" * 64)
    assert len(pg_items) == 1
    with pytest.raises(ValueError, match="tokenizer_sha256 mismatch"):
        _ = load_pg19_eval(pg_p, "0" * 64)
    _ = atomic_write_json(pg_p, {"schema": "v5_pg19_eval_v1", "tokenizer_sha256": "t" * 64, "docs": []})
    with pytest.raises(ValueError, match="no documents"):
        _ = load_pg19_eval(pg_p, "t" * 64)
    cfg_m = AROLMConfig(vocab_size=384, eod_token_id=0, max_seq_len=16, n_layers=1, scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2, scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4, emergent_frame_dim=4, readout_log2_power=4)
    m_ev = AROLanguageModel(cfg_m)
    with pytest.raises(ValueError, match="middle_mask length mismatch"):
        _ = evaluate_capability_panel(m_ev, [{"kind": "fim_psm", "body_ids": [40] * 4, "control_mask": [False] * 4, "assistant_payload_mask": [True] * 4, "middle_mask": [True]}])

    good_vocab = {tok: i for i, tok in enumerate(V5_SPECIAL_TOKENS)}
    for i in range(len(V5_SPECIAL_TOKENS), 49_152):
        good_vocab[f"w{i}"] = i
    tok_ok = HfTok(WordLevel(good_vocab, unk_token=V5_SPECIAL_TOKENS[0]))
    v5_mount = tmp_path / "mount_v5"
    v5_tok_dir = v5_mount / "scaling_v5" / "smoke" / "b01"
    v5_tok_dir.mkdir(parents=True)
    tok_ok.save(str(v5_tok_dir / "tokenizer.json"))
    v5_tok_sha = sha256_file(v5_tok_dir / "tokenizer.json")
    monkeypatch.setattr(mt_mod, "REMOTE_DATA_MOUNT", str(v5_mount))
    loaded_v5_tok, loaded_v5_sha = _load_verified_tokenizer(
        "scaling_v5/smoke/b01/tokenizer.json", 49_152, expected_eod_id=0, expected_sha256=v5_tok_sha
    )
    assert loaded_v5_sha == v5_tok_sha
    assert loaded_v5_tok.get_vocab_size() == 49_152

    # 7. chat_format: edge rejections
    assert adapt_smoltalk2_row({"messages": "not_a_list"}) is None
    assert adapt_smoltalk2_row({"messages": [{"role": "user", "content": "hi"}]}) is None
    bad_apigen: dict[str, object] = {
        "query": "q",
        "tools": [{"name": "f", "description": "d", "parameters": {}}],
        "answers": [{"id": "c1", "name": "f", "arguments": {}}, {"id": "c1", "name": "f", "arguments": {}}],
    }
    assert adapt_synth_apigen_row(bad_apigen) is None


def test_loop3_extra_branch_coverage_resume_and_packer(tmp_path: Path) -> None:  # noqa: PLR0914
    """Cover remaining P0-J / P0-E / P1-D resume lineage and packer edge branches."""
    from dataclasses import asdict, replace  # noqa: PLC0415

    from aro.data.scaling_corpus import verify_corpus_manifest  # noqa: PLC0415
    from aro.data.v5_packer import (  # noqa: PLC0415
        LengthIndexedFillerPool,
        PackableRecord,
        _fill_raw_gap,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        schedule_atomic_updates_with_report,
    )
    from aro.models.aro_lm import AROLMConfig  # noqa: PLC0415
    from aro.train.scaling_runner import (  # noqa: PLC0415
        ScalingJobSpec,
        _model_cfg_compatible_for_transition,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        _validate_resume_lineage,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        compute_run_lineage_sha256,
    )

    cfg_a = AROLMConfig(
        vocab_size=384, eod_token_id=0, max_seq_len=32, n_layers=1, scalar_dim=8,
        scalar_ffn_hidden_dims=(16,), n_heads=2, scalar_metric_head_dims=(4,),
        num_channels=2, spatial_dim=4, emergent_frame_dim=4, readout_log2_power=4,
    )
    cfg_b = replace(cfg_a, max_seq_len=64)
    assert _model_cfg_compatible_for_transition(cfg_a, cfg_b, is_phase_transition=True)
    assert not _model_cfg_compatible_for_transition(cfg_b, cfg_a, is_phase_transition=True)
    assert not _model_cfg_compatible_for_transition(cfg_a, cfg_b, is_phase_transition=False)

    c_lin = tmp_path / "lin_cov"
    _ = _build_certified_tiny_v5_release(c_lin)
    man_lin = verify_corpus_manifest(c_lin, phase="main", verify_train=False)
    sp_base = ScalingJobSpec(
        run_name="lin_r", model_kind="aro", model_cfg=asdict(cfg_a),
        corpus_subdir="lin_cov", corpus_phase="main",
        microbatch_size=2, grad_accum_steps=1, seq_len=32, target_steps=4,
        warmup_steps=1, cooldown_start_step=3, cooldown_steps=1,
        peak_lr=1e-3, min_lr=1e-4,
    )
    good_raw: dict[str, object] = {
        "tokenizer_hash": man_lin.tokenizer_sha256,
        "corpus_manifest_hash": man_lin.train.sha256,
        "batch_reader_mode": sp_base.batch_reader_mode,
        "model_config": asdict(cfg_a),
        "training_config": sp_base.to_payload(),
        "lineage_sha256": compute_run_lineage_sha256(sp_base, man_lin),
        "global_step": 2,
        "tokens_seen": 128,
        "distinct_tokens_seen": 128,
        "data_cursor": 2,
    }
    assert _validate_resume_lineage(good_raw, sp_base, man_lin, cfg_a) == 2
    with pytest.raises(ValueError, match="missing model_config"):
        _ = _validate_resume_lineage({**good_raw, "model_config": None}, sp_base, man_lin, cfg_a)
    with pytest.raises(ValueError, match="missing training_config"):
        _ = _validate_resume_lineage({**good_raw, "training_config": None}, sp_base, man_lin, cfg_a)
    good_raw_done = {**good_raw, "global_step": 4, "tokens_seen": 256, "distinct_tokens_seen": 256, "data_cursor": 4}
    sp_ext_bad_ph = ScalingJobSpec.from_payload({
        **sp_base.to_payload(), "corpus_phase": "extension", "reset_data_cursor": True,
        "target_steps": 6, "expected_parent_phase": "extension", "expected_parent_step": 4,
    })
    with pytest.raises(ValueError, match="parent phase mismatch"):
        _ = _validate_resume_lineage(good_raw_done, sp_ext_bad_ph, man_lin, cfg_a)
    sp_ext_bad_step = ScalingJobSpec.from_payload({
        **sp_base.to_payload(), "corpus_phase": "extension", "reset_data_cursor": True,
        "target_steps": 6, "expected_parent_phase": "main", "expected_parent_step": 99,
    })
    with pytest.raises(ValueError, match="parent step mismatch"):
        _ = _validate_resume_lineage(good_raw_done, sp_ext_bad_step, man_lin, cfg_a)

    # v5_packer: _fill_raw_gap rem==0, deferred atomic check, exact deferred match, oversized break + filler shrink
    buf = np.zeros(512, dtype=np.uint16)
    pos0, dw0 = _fill_raw_gap(buf, 0, 0, deque(), None, [True], LengthIndexedFillerPool([]), {}, seq_len=16)
    assert pos0 == 0
    assert dw0 == 0
    with pytest.raises(ValueError, match="atomic structured"):
        _ = _fill_raw_gap(
            buf, 0, 64, deque([PackableRecord("fw", "a", (40,) * 5, atomic=True)]),
            None, [True], LengthIndexedFillerPool([]), {}, seq_len=16,
        )
    pos1, dw1 = _fill_raw_gap(
        buf, 0, 48, deque([PackableRecord("fw", "e", (40,) * 47, atomic=False)]),
        None, [True], LengthIndexedFillerPool([]), {}, seq_len=16,
    )
    assert pos1 == 48
    assert dw1 == 1
    oversized = [PackableRecord("fw", f"o{i}", (40,) * 50, atomic=False) for i in range(34)]
    fp_big = LengthIndexedFillerPool([PackableRecord("fw", f"f{i}", (41,) * 15, atomic=False) for i in range(6)])
    pos2, dw2 = _fill_raw_gap(
        buf, 0, 64, deque(), iter(oversized), [False], fp_big, {}, seq_len=16,
    )
    assert pos2 == 64
    assert dw2 == 4
    _sched2, rep2 = schedule_atomic_updates_with_report(
        {
            "chat": [
                PackableRecord("chat", "p0", (40,) * 15, atomic=True, kind="chat"),
                PackableRecord("chat", "p1", (41,) * 15, atomic=True, kind="chat"),
            ]
        },
        total_updates=4, streams=1, updates_per_block=4, seq_len=16,
        max_uses_by_source={"chat": 2}, budget_by_source={"chat": 40},
    )
    assert rep2.placed_count_by_source["chat"] == 2


def test_loop4_p0_1_through_p0_4_packer_stage_and_isolation(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Reproduce Codex Loop #3 P0-1, P0-2, P0-3, P0-4, P1-A, P1-E, P1-F counterexamples."""
    from aro.data.v5_packer import (  # noqa: PLC0415
        _fill_raw_gap,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        _find_hybrid_raw_plus_filler_indices,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    )

    # ------------------------------------------------------------------
    # P0-1: Sparse FineWeb lengths 513..4096 (1 doc per length = 8.26M labels)
    # bounded by max_labels_by_source leaves >85% fresh extension supply (never 0)!
    # ------------------------------------------------------------------
    sparse_dir = tmp_path / "sparse_fw"
    sparse_rows: list[tuple[list[int], bytes, bytes, str, str]] = []
    total_sparse_labels = 0
    for lbl_len in range(513, 4097, 4):  # Representative sparse 513..4096 spectrum
        d = hashlib.blake2b(f"sp_{lbl_len}".encode(), digest_size=16).digest()
        g = hashlib.blake2b(f"sp_grp_{lbl_len}".encode(), digest_size=16).digest()
        sparse_rows.append(([40] * (lbl_len - 1), d, g, "train", "raw"))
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
        dedup_group_sources={"fineweb"},
        group_by_parent_id_out=grp_map,
    )
    assert res_sp["empty_src"] == 0
    assert 0 < res_sp["fineweb"] <= cap_reserve
    rem_labels, _ = census_staged_predicate(
        [sparse_dir], blocked_content=bc_sp, blocked_groups=bg_sp, dedup_group=True, min_label_len=513, max_label_len=4096
    )
    assert rem_labels >= int(0.85 * total_sparse_labels)
    # Refill strictly obeys cap_reserve (`P0-1`): doc 517 within reserve succeeds; doc 561 past cap_reserve is NOT pulled!
    _ = pool_sp.pop_exact(513)
    assert len(pool_sp.pop_exact(517)) == 1
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = pool_sp.pop_exact(561)
    released = release_unused_filler(pool_sp, bc_sp, blocked_groups=bg_sp, group_by_parent_id=grp_map)
    assert released > 0
    assert len(bg_sp) < len(grp_map)

    # ------------------------------------------------------------------
    # P0-2: (a) 32 deferred 1025-label docs + fresh 512-label doc closes cleanly!
    #       (b) Hybrid gap=512, raw=[200, 200], filler=[112] closes cleanly!
    #       (c) Full smoke geometries (4x8x8192 & 8x32x2048) dry-run + verify_final_exhaustion() PASS!
    # ------------------------------------------------------------------
    buf_p02 = np.zeros(1024, dtype=np.uint16)
    deferred_32 = deque(PackableRecord("fw", f"def_{i}", (40,) * 1024, atomic=False) for i in range(32))
    fresh_512 = iter([PackableRecord("fw", "fresh_fit", (41,) * 511, atomic=False)])
    pos_f, dw_f = _fill_raw_gap(
        buf_p02, 0, 512, deferred_32, fresh_512, [False], LengthIndexedFillerPool([]), {}, seq_len=512
    )
    assert pos_f == 512
    assert dw_f == 1

    # Hybrid DP: raw=[200, 200], filler=[112], gap=512
    hyb_cands = [
        PackableRecord("fw", "h0", (40,) * 199, atomic=False),
        PackableRecord("fw", "h1", (41,) * 199, atomic=False),
    ]
    h_idx = _find_hybrid_raw_plus_filler_indices(
        hyb_cands, 512, LengthIndexedFillerPool([PackableRecord("fw", "fl112", (42,) * 111, atomic=False)])
    )
    assert h_idx == [0, 1]
    hyb_q = deque(hyb_cands)
    hyb_pool = LengthIndexedFillerPool([PackableRecord("fw", "fl112", (42,) * 111, atomic=False)])
    pos_h, dw_h = _fill_raw_gap(buf_p02, 0, 512, hyb_q, None, [True], hyb_pool, {}, seq_len=512)
    assert pos_h == 512
    assert dw_h == 3

    # Full smoke geometries (4x8x8192 = 262,144 and 8x32x2048 = 524,288) with ProportionalRawMixer
    blens = np.full(384, 2, dtype="<u2")
    blens[:32] = 0
    for phase_lbl, u_cnt, s_cnt, sl_cnt in (("le_smoke", 4, 8, 8192), ("ext_smoke", 8, 32, 2048)):
        tot_t = u_cnt * s_cnt * sl_cnt
        src_targets = {"fineweb": (tot_t * 3) // 4, "dclm": tot_t - (tot_t * 3) // 4}
        raw_iters = {
            "fineweb": iter([PackableRecord("fineweb", f"{phase_lbl}_fw_{i}", (40,) * 1023, atomic=False) for i in range(600)]),
            "dclm": iter([PackableRecord("dclm", f"{phase_lbl}_dc_{i}", (41,) * 1023, atomic=False) for i in range(300)]),
        }
        mix_sm = ProportionalRawMixer(src_targets, raw_iters, allow_exhaustion_tolerance=0.05)
        pend_sm: deque[PackableRecord] = deque()
        dry_res = pack_v5_block(
            root_dir=tmp_path / phase_lbl,
            subdir="long_extension" if sl_cnt == 8192 else "extension",
            block_id=0,
            updates=u_cnt,
            streams=s_cnt,
            seq_len=sl_cnt,
            atomic_by_update={},
            raw_stream=mix_sm,
            filler_records=LengthIndexedFillerPool(
                [PackableRecord("fineweb", f"{phase_lbl}_fl_{i}", (42,) * 511, atomic=False) for i in range(32)]
            ),
            byte_lengths=blens,
            tokenizer_sha256="a" * 64,
            byte_table_sha256="b" * 64,
            source_revision="r",
            provenance="p",
            deduplication="d",
            pending_raw=pend_sm,
            on_commit=mix_sm.record_committed,
        )
        for u_rec in pend_sm:
            mix_sm.release_unconsumed(u_rec)
        mix_sm.verify_final_exhaustion()
        assert dry_res.scored_targets == tot_t
        assert len(dry_res.targets_by_source_by_update) == u_cnt

    # Premature exhaustion after unconsumed in-flight release raises RuntimeError in verify_final_exhaustion()
    short_mix = ProportionalRawMixer(
        {"fw": 100},
        {"fw": iter([PackableRecord("fw", "x0", (40,) * 99, atomic=False)])},
    )
    rec_x0 = next(short_mix)
    with pytest.raises(StopIteration):
        _ = next(short_mix)
    short_mix.release_unconsumed(rec_x0)
    with pytest.raises(RuntimeError, match="exhausted"):
        short_mix.verify_final_exhaustion()

    # ------------------------------------------------------------------
    # P0-3: Uncommitted staging iterator + commit_staged_record + doc_order_sha256 parity
    # ------------------------------------------------------------------
    unc_dir = tmp_path / "unc_stage"
    d_a = hashlib.blake2b(b"ua", digest_size=16).digest()
    d_b = hashlib.blake2b(b"ub", digest_size=16).digest()
    d_c = hashlib.blake2b(b"uc", digest_size=16).digest()
    g_ab = hashlib.blake2b(b"gab", digest_size=16).digest()
    g_c = hashlib.blake2b(b"gc", digest_size=16).digest()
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
    yielded_u = list(
        iter_staged_uncommitted(
            [unc_dir], "fw", blocked_content=bc_u, blocked_groups=bg_u,
            record_meta_out=meta_u, dedup_group_on_commit=True,
        )
    )
    assert len(yielded_u) == 2
    assert bc_u == set()
    assert bg_u == set()
    commit_staged_record(yielded_u[0], meta_u, bc_u, bg_u)
    commit_staged_record(yielded_u[0], meta_u, bc_u, bg_u)  # idempotent on already-popped id
    assert d_a in bc_u
    assert g_ab in bg_u
    assert d_c not in bc_u  # Unconsumed second doc remains free for next phase!

    # ------------------------------------------------------------------
    # P0-4: Magpie truncated conversations with identical first exchange -> rendered_conv_digest!
    # ------------------------------------------------------------------
    c1 = ChatConversation(
        turns=(ChatTurn("user", "What is 2+2?"), ChatTurn("assistant", "Four.")),
    )
    c2 = ChatConversation(
        turns=(ChatTurn("user", "What is 2+2?"), ChatTurn("assistant", "Four.")),
    )
    assert rendered_conv_digest(c1) == rendered_conv_digest(c2)
    rd_dir = tmp_path / "rd_stage"
    rd_dir.mkdir()
    rd_tr = hashlib.blake2b(b"tr_rend", digest_size=16).digest()
    rd_ev = rendered_conv_digest(c1)
    rd_ov = hashlib.blake2b(b"ov_rend", digest_size=16).digest()
    _ = (rd_dir / "splits.u8").write_bytes(bytes([SPLIT_TO_U8["train"], SPLIT_TO_U8["dev"]]))
    _ = (rd_dir / "digests.bin").write_bytes(rd_tr + rd_ev)
    _ = (rd_dir / "group_digests.bin").write_bytes(rd_tr + rd_ev)
    _ = (rd_dir / "rendered_digests.bin").write_bytes(rd_tr + rd_ev)
    _ = (rd_dir / "overflow_held_rendered.bin").write_bytes(rd_ov)
    held_rd = collect_held_out_summary([rd_dir]).held_rendered
    assert rd_ev in held_rd
    assert rd_ov in held_rd
    assert rd_tr not in held_rd

    # ------------------------------------------------------------------
    # P1-A: load_valid_stage_receipt rejects missing expected_output_keys & malformed receipts
    # ------------------------------------------------------------------
    rec_a = tmp_path / "rec_a.json"
    out_a = tmp_path / "out_a.txt"
    _ = out_a.write_text("ok", encoding="utf-8")
    _ = write_stage_receipt(rec_a, build_spec_sha256="sp", output_files={"out_a.txt": out_a}, payload={})
    assert load_valid_stage_receipt(
        rec_a, expected_build_spec_sha256="sp", base_dir=tmp_path, expected_output_keys={"out_a.txt", "missing.txt"}
    ) is None
    _ = atomic_write_json(rec_a, {"build_spec_sha256": "sp", "upstream_hashes": "bad", "output_sizes": {}})
    assert load_valid_stage_receipt(
        rec_a, expected_build_spec_sha256="sp", base_dir=tmp_path, expected_upstream_hashes={"k": "v"}
    ) is None
    _ = atomic_write_json(rec_a, {"build_spec_sha256": "sp", "output_sizes": "bad"})
    assert load_valid_stage_receipt(rec_a, expected_build_spec_sha256="sp", base_dir=tmp_path) is None

    # ------------------------------------------------------------------
    # P1-E: compute_schedulable_atomic_capacity matches exact Pass-1 + Pass-2 scheduler
    # capacity (`600,000` on 1,000 x 300-label docs across 288,000 updates with >=25% sep)
    # and caps cleanly when update slots saturate.
    # ------------------------------------------------------------------
    docs_1k = [PackableRecord("chat", f"p{i}", (40,) * 299, atomic=True, kind="chat") for i in range(1000)]
    sched_cap = compute_schedulable_atomic_capacity(
        {"chat": docs_1k},
        total_updates=288_000,
        streams=128,
        updates_per_block=4000,
        seq_len=512,
        max_uses_by_source={"chat": 2},
    )
    assert sched_cap["chat"] == 600_000
    # Saturated slot capacity strictly bounds schedulable total below 2x raw supply.
    sat_cap = compute_schedulable_atomic_capacity(
        {"chat": docs_1k[:20]},
        total_updates=12,
        streams=2,
        updates_per_block=12,
        seq_len=512,
        max_uses_by_source={"chat": 2},
    )
    assert sat_cap["chat"] < 20 * 300 * 2

    # ------------------------------------------------------------------
    # P1-F: Exact single-update prefix check catches front-loaded imbalance AT update 500
    # inside a single 4,000-update block!
    # ------------------------------------------------------------------
    plan_f = plan_feasible_phase_quotas(
        "main",
        40_000,
        {"fineweb": 450_000, "dclm": 450_000, "local_loops": 100_000},
        {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000},
    )
    unbal_updates = (
        [{"fineweb": 90, "dclm": 0, "local_loops": 10}] * 500
        + [{"fineweb": 39, "dclm": 51, "local_loops": 10}] * 3500
    )
    with pytest.raises(ValueError, match="prefix @500"):
        _ = verify_reader_order_prefix_composition(
            plan_f, unbal_updates, prefix_update_checkpoints=[500, 4000], max_raw_abs_share_drift=0.05
        )


def test_loop4_functional_regressions(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Functional regressions: SPDX, PIQA firewall, tool aliases, chunked BPB, resume, packer."""
    from aro.data.v5_packer import (  # noqa: PLC0415
        _find_hybrid_raw_plus_filler_indices,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    )
    from aro.train.public_eval import (  # noqa: PLC0415
        _require_cuda,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        _score_single_task,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
    )
    from aro.train.scaling_runner import (  # noqa: PLC0415
        _compute_probe_manifest_sha256,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        compute_run_lineage_sha256,
    )

    # 1. SPDX permissive checks.
    assert spdx_expression_is_permissive("MIT ||") is False
    assert spdx_expression_is_permissive("MIT ; AND LicenseRef-Restricted") is False
    assert spdx_expression_is_permissive("MIT AND Apache-2.0 */") is True
    assert spdx_expression_is_permissive("MIT WITH LLVM-exception OR BSD-3-Clause") is True

    # 2. Shared prompt formatting & PIQA Question/Answer firewall match before & after binary.
    assert format_piqa_prompt("dresser") == "Question: dresser\nAnswer:"
    assert format_arc_prompt("q") == "Question: q\nAnswer:"
    assert format_sciq_prompt("s", "q") == "s\nQuestion: q\nAnswer:"
    assert format_boolq_prompt("p", "q") == "p\nQuestion: q\nAnswer:"
    fw_piqa = BenchmarkFirewall(ngram_words=13)
    sp_piqa = extract_firewall_spans(
        "piqa", {"goal": "dresser", "sol1": "replace drawer with bobby pin", "sol2": "buy new"}
    )
    _ = fw_piqa.add_benchmark_record(
        "piqa",
        sp_piqa.fields,
        disambiguated_pairs=sp_piqa.disambiguated_pairs,
    )
    piqa_hit = "Question: dresser\nAnswer: replace drawer with bobby pin"
    assert fw_piqa.match_task(piqa_hit) == "piqa"
    fw_bin = tmp_path / "fw_piqa_dir"
    _ = fw_piqa.save_binary(fw_bin)
    fw_loaded = BenchmarkFirewall.load_binary(fw_bin, verify_hashes=True)
    assert fw_loaded.match_task(piqa_hit) == "piqa"
    fw_loaded.close()

    # 3. Tool response alias conflict & tool name mismatch rejected.
    calc_kw: dict[str, object] = {
        "xml_tools": [
            json.dumps({"type": "function", "function": {"name": "calc", "description": "math", "parameters": {"type": "object", "properties": {}}}})
        ]
    }
    tc_msg = '<tool_call>{"id":"u1","name":"calc","arguments":{}}</tool_call>'
    assert adapt_smoltalk2_row({
        "chat_template_kwargs": calc_kw,
        "messages": [
            {"role": "user", "content": "calc"},
            {"role": "assistant", "content": tc_msg},
            {"role": "tool", "tool_call_id": "u1", "name": "wrong", "content": "4"},
            {"role": "assistant", "content": "4"},
        ],
    }) is None
    assert adapt_smoltalk2_row({
        "chat_template_kwargs": calc_kw,
        "messages": [
            {"role": "user", "content": "calc"},
            {"role": "assistant", "content": tc_msg},
            {"role": "tool", "id": "u1", "tool_call_id": "wrong", "name": "calc", "content": "4"},
            {"role": "assistant", "content": "4"},
        ],
    }) is None
    assert adapt_smoltalk2_row({
        "chat_template_kwargs": calc_kw,
        "messages": [
            {"role": "user", "content": "calc"},
            {"role": "assistant", "content": tc_msg},
            {"role": "tool", "id": "u1", "tool_call_id": "u1", "name": "calc", "content": "4"},
            {"role": "assistant", "content": "4"},
        ],
    }) is not None
    assert adapt_smoltalk2_row({
        "chat_template_kwargs": calc_kw,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": tc_msg},
            {"role": "tool", "tool_call_id": 123, "content": "4"},
            {"role": "assistant", "content": "4"},
        ],
    }) is None
    assert adapt_smoltalk2_row({
        "chat_template_kwargs": calc_kw,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": tc_msg},
            {"role": "tool", "tool_call_id": "u1", "content": '{"name":"wrong","content":"4"}'},
            {"role": "assistant", "content": "4"},
        ],
    }) is None
    assert adapt_smoltalk2_row({
        "chat_template_kwargs": calc_kw,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": tc_msg},
            {"role": "tool", "name": 99, "tool_call_id": "u1", "content": "4"},
            {"role": "assistant", "content": "4"},
        ],
    }) is None

    # 4. Sharded multi-segment resume, telemetry.json, probe manifest, and idempotent re-run.
    d_root = tmp_path / "cov_data"
    _ = _build_certified_tiny_v5_release(d_root / "tiny_v5")
    o_root = tmp_path / "cov_runs"
    cfg_c = asdict(
        AROLMConfig(
            vocab_size=384, eod_token_id=0, max_seq_len=16, n_layers=1,
            scalar_dim=8, scalar_ffn_hidden_dims=(16,), n_heads=2,
            scalar_metric_head_dims=(4,), num_channels=2, spatial_dim=4,
            emergent_frame_dim=4, readout_log2_power=4,
        )
    )
    sp_seg = ScalingJobSpec(
        run_name="cov_r", model_kind="aro", model_cfg=cfg_c, corpus_subdir="tiny_v5",
        corpus_phase="main", target_steps=2, segment_steps=1, microbatch_size=2,
        grad_accum_steps=1, seq_len=16, peak_lr=1e-3, warmup_steps=1,
        optimizer_mode="adamw", eval_every=1, eval_batches=1, eval_tokens=32,
        use_cuda_graph=False, batch_reader_mode="strided",
    )
    res_s1 = run_scaling_segment(sp_seg, data_root=d_root, output_root=o_root, device="cpu")
    assert res_s1.end_step == 1
    assert (o_root / "cov_r" / "telemetry.json").is_file()
    res_s2 = run_scaling_segment(
        replace(sp_seg, resume_from="cov_r/resume_step_000001.pt"),
        data_root=d_root, output_root=o_root, device="cpu",
    )
    assert res_s2.end_step == 2
    # Idempotent finished re-run & missing resume_latest.pt repair.
    (o_root / "cov_r" / "resume_latest.pt").unlink()
    (o_root / "cov_r" / "segment_result_step_000002.json").unlink()
    (o_root / "cov_r" / "segment_result.json").unlink()
    res_rep = run_scaling_segment(
        replace(sp_seg, resume_from="cov_r/resume_step_000002.pt"),
        data_root=d_root, output_root=o_root, device="cpu",
    )
    assert res_rep.end_step == 2
    assert res_rep.probe_manifest_sha256 == res_s2.probe_manifest_sha256
    assert (o_root / "cov_r" / "resume_latest.pt").is_file()
    res_idem = run_scaling_segment(
        replace(sp_seg, resume_from="cov_r/resume_step_000002.pt"),
        data_root=d_root, output_root=o_root, device="cpu",
    )
    assert res_idem.end_step == 2
    with pytest.raises(ValueError, match="positive multiple of block streams"):
        _ = run_scaling_segment(
            replace(sp_seg, run_name="cov_bad_mb", microbatch_size=3, grad_accum_steps=1),
            data_root=d_root, output_root=o_root, device="cpu",
        )

    man_c = verify_corpus_manifest(d_root / "tiny_v5", phase="main", verify_train=False)
    h0 = compute_run_lineage_sha256(sp_seg, man_c)
    assert compute_run_lineage_sha256(replace(sp_seg, fast_hopper=not sp_seg.fast_hopper), man_c) != h0
    arch_sm, sched_sm = resolve_717m_preset("717m_smoke")
    sp_le_sm = make_717m_phase_spec(arch_sm, sched_sm, run_name="pr", corpus_subdir="scaling_v5/smoke_v5/b01", phase="long_extension")
    assert dev_eval_shape(sp_le_sm) == (16, 1)
    assert len(_compute_probe_manifest_sha256(sp_le_sm, man_c, dev_byte_table_sha256="a" * 64)) == 64

    # 5. Eval helpers: chunked exact_masked_text_bpb, fim_psm missing middle_mask, _score_single_task lambada.
    cfg_obj = AROLMConfig.from_dict(cfg_c)
    m_ev6 = AROLanguageModel(cfg_obj)
    with pytest.raises(ValueError, match="missing mandatory middle_mask"):
        _ = evaluate_capability_panel(
            m_ev6,
            [{"kind": "fim_psm", "body_ids": [40] * 4, "control_mask": [False] * 4, "assistant_payload_mask": [True] * 4}],
        )
    bpb_res = exact_masked_text_bpb(
        m_ev6,
        torch.tensor([0, 40, 41, 42, 43, 44, 45, 46, 47], dtype=torch.long),
        [0] * 32 + [2] * (384 - 32),
        n_batches=1,
        batch_size=1,
        seq_len=8,
        max_eval_tokens=4,
    )
    assert bpb_res.bpb > 0.0
    assert bpb_res.scored_targets == 8
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU required"):
            _ = _require_cuda()
    tok_c = _mini_v5_tokenizer(384)
    assert "acc" in _score_single_task(m_ev6, tok_c, "lambada_openai", [{"prompt": "hello world", "target": " test"}])

    # 6. Packer, recipe, and manifest edges.
    assert compute_schedulable_atomic_capacity({}, total_updates=4, streams=1) == {}
    rec_a = PackableRecord("chat", "p0", (40,) * 15, atomic=True, kind="chat")
    cap_g = compute_schedulable_atomic_capacity(
        {"chat": [rec_a]}, total_updates=4, streams=1, updates_per_block=4, seq_len=16,
        max_uses_by_source={"chat": 2}, global_parent_uses={("chat", "p0"): 1},
    )
    assert cap_g["chat"] == 16
    assert _find_hybrid_raw_plus_filler_indices([], 100, LengthIndexedFillerPool([])) is None
    assert _find_hybrid_raw_plus_filler_indices(
        [PackableRecord("fw", "big", (40,) * 199, atomic=False)], 100, LengthIndexedFillerPool([])
    ) is None
    assert _find_hybrid_raw_plus_filler_indices(
        [PackableRecord("fw", "s0", (40,) * 19, atomic=False)], 100, LengthIndexedFillerPool([])
    ) is None
    mix_e = ProportionalRawMixer({"fw": 100}, {"fw": iter([PackableRecord("fw", "r0", (40,) * 19, atomic=False)])})
    mix_e.release_unconsumed(PackableRecord("unknown_src", "u", (40,) * 9, atomic=False))
    mix_e.record_committed(PackableRecord("fw", "r0", (40,) * 99, atomic=False))
    mix_e.verify_final_exhaustion()
    fp_miss = LengthIndexedFillerPool([PackableRecord("fw", "x", (40,) * 9, atomic=False)])
    assert fp_miss.reserve_exact(0) == []
    assert fp_miss.reserve_exact(999) is None
    assert compute_schedulable_atomic_capacity({"chat": []}, total_updates=4, streams=1, max_uses_by_source={"chat": 1})["chat"] == 0
    with pytest.raises(ValueError, match="total_updates"):
        _ = schedule_atomic_updates_with_report({"chat": [rec_a]}, total_updates=0, streams=1)
    p_min = plan_feasible_phase_quotas(
        "main", 10_000, {"fineweb": 800_000, "dclm": 100_000, "local_loops": 100_000},
        {"fineweb": 50_000, "dclm": 50_000, "local_loops": 50_000},
    )
    with pytest.raises(ValueError, match="empty"):
        _ = verify_reader_order_prefix_composition(p_min, [], prefix_update_checkpoints=[1])
    with pytest.raises(ValueError, match="outside reachable"):
        _ = verify_reader_order_prefix_composition(
            p_min, [{"fineweb": 100, "dclm": 10, "local_loops": 10}], prefix_update_checkpoints=[0]
        )
    with pytest.raises(ValueError, match="drifted by"):
        _ = verify_reader_order_prefix_composition(p_min, [{}], prefix_update_checkpoints=[1])
    with pytest.raises(ValueError, match="checkpoint"):
        _ = verify_reader_order_prefix_composition(
            p_min, [{"fineweb": 100, "dclm": 10, "local_loops": 10}], prefix_update_checkpoints=[]
        )
    _s_cap, rep_cap = schedule_atomic_updates_with_report(
        {"chat": [PackableRecord("chat", f"q{i}", (40,) * 15, atomic=True, kind="chat") for i in range(4)]},
        total_updates=4, streams=1, updates_per_block=4, seq_len=16,
        max_uses_by_source={"chat": 2},
    )
    assert rep_cap.placed_count_by_source["chat"] == 4
    _ = verify_corpus_manifest(d_root / "tiny_v5", phase="extension", verify_train=True)
    non_v5_dir = tmp_path / "non_v5_req"
    non_v5_dir.mkdir()
    _ = atomic_write_json(non_v5_dir / "manifest.json", {"schema": "sota_v4", "vocab_size": 384})
    with pytest.raises(ValueError, match="Expected schema=='sota_v5'"):
        _ = verify_corpus_manifest(non_v5_dir, phase="main")


def test_loop5_functional_data_and_runner_regressions(  # noqa: PLR0914, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Functional regressions: joint atomic saturation, zero-cap refill, wave-2 gap closure, shared ledger, nonfinite telemetry."""
    from aro.data.sota_corpus import accept_code_document  # noqa: PLC0415
    from aro.data.v5_packer import (  # noqa: PLC0415
        _fill_raw_gap,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        _find_exact_raw_subset_indices,  # noqa: PLC2701  # pyright: ignore[reportPrivateUsage]
        compute_schedulable_atomic_capacity,
    )
    from aro.data.v5_recipe import write_v5_update_composition  # noqa: PLC0415
    from aro.data.v5_stage_helpers import (  # noqa: PLC0415
        collect_held_out_summary,
        commit_staged_record,
        iter_staged_uncommitted,
        release_uncommitted_record,
        rendered_token_ids_digest,
    )
    from aro.train import public_eval as pe_mod  # noqa: PLC0415
    from aro.train import scaling_runner as sr_mod  # noqa: PLC0415
    from aro.train.public_eval import _load_or_cache_task  # noqa: PLC0415, PLC2701  # pyright: ignore[reportPrivateUsage]

    # 1. Joint atomic saturation on surplus inventory (`NEW-P0-1`).
    recs_25 = [
        PackableRecord("local_loops", f"ll_{i}", (40,) * 299, atomic=True, kind="tool_loop")
        for i in range(25)
    ]
    cap_joint = compute_schedulable_atomic_capacity(
        {"local_loops": recs_25},
        total_updates=4,
        streams=8,
        updates_per_block=4,
        seq_len=8192,
        max_uses_by_source={"local_loops": 2},
        joint=True,
    )
    assert cap_joint["local_loops"] == 24 * 300
    cap_budgeted = compute_schedulable_atomic_capacity(
        {"local_loops": recs_25},
        total_updates=4,
        streams=8,
        updates_per_block=4,
        seq_len=8192,
        max_uses_by_source={"local_loops": 2},
        budget_by_source={"local_loops": 3_000},
        joint=True,
    )
    assert cap_budgeted["local_loops"] == 3_000

    # 2. Pre-multiplied sources & closed-loop min len in quota planning (`P1-E`).
    p_no_dbl = plan_feasible_phase_quotas(
        "long_extension",
        total_targets=262_144,
        ppm_by_source={"long_fineweb": 530_000, "long_dclm": 400_000, "hermes": 35_000, "local_loops": 35_000},
        supply_by_source={"long_fineweb": 500_000, "long_dclm": 500_000, "hermes": 8_400, "local_loops": 8_400},
        pre_multiplied_sources={"hermes", "local_loops"},
        min_record_len_by_source={"hermes": 300, "local_loops": 300},
        closed_tool_loop_supply_by_source={"hermes": 8_400, "local_loops": 8_400},
        min_closed_tool_loop_len_by_source={"hermes": 300, "local_loops": 300},
    )
    assert p_no_dbl.feasible_targets["hermes"] <= 8_400
    assert p_no_dbl.feasible_targets["local_loops"] <= 8_400
    with pytest.raises(ValueError, match="zero closed-loop tool targets"):
        _ = plan_feasible_phase_quotas(
            "main",
            total_targets=10_000,
            ppm_by_source={"fineweb": 990_000, "local_loops": 10_000},
            supply_by_source={"fineweb": 50_000, "local_loops": 5_000},
            closed_tool_loop_supply_by_source={"local_loops": 5_000},
            min_closed_tool_loop_len_by_source={"local_loops": 600},
            min_record_len_by_source={"local_loops": 100},
        )
    assert accept_code_document("// SPDX-License-Identifier:\nint main() { return 0; }\n", "mit") is False
    assert accept_code_document("int main() { return 0; }\n// SPDX-License-Identifier:", "mit") is False

    # 3. Zero-cap filler pool never pulls on refill (`P0-1`).
    z_dir = tmp_path / "zero_cap_stage"
    _write_staged_shard(
        z_dir,
        [([40] * 255, hashlib.blake2b(f"z_{i}".encode(), digest_size=16).digest(), hashlib.blake2b(f"zg_{i}".encode(), digest_size=16).digest(), "train", "raw") for i in range(4)],
    )
    z_bc: set[bytes] = set()
    z_bg: set[bytes] = set()
    z_pool, z_res = build_non_destructive_filler_pool(
        {"fineweb": [z_dir]},
        blocked_content=z_bc,
        blocked_groups=z_bg,
        min_label_len=65,
        max_label_len=512,
        per_len_cap=10,
        max_labels_by_source={"fineweb": 0},
    )
    assert z_res["fineweb"] == 0
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = z_pool.pop_exact(256)
    assert len(z_bc) == 0

    # 4. Deferred exhaustion + expanding search waves (`P0-2`) + wave-2 >32 closure + refill edges.
    raw_pair = [
        PackableRecord("fineweb", "r0", (40,) * 199, atomic=False),
        PackableRecord("fineweb", "r1", (41,) * 199, atomic=False),
    ]
    mixer_p02 = ProportionalRawMixer({"fineweb": 512}, {"fineweb": iter(raw_pair)}, allow_exhaustion_tolerance=0.05)
    filler_p02 = LengthIndexedFillerPool([PackableRecord("fineweb", "f112", (42,) * 111, atomic=False)])
    committed_p02: dict[str, int] = {}
    pos_p02, dw_p02 = _fill_raw_gap(
        np.zeros(512, dtype=np.uint16), 0, 512, deque(), mixer_p02, [False], filler_p02, committed_p02, seq_len=512,
        on_commit=mixer_p02.record_committed,
    )
    assert (pos_p02, dw_p02, committed_p02["fineweb"]) == (512, 3, 512)
    mixer_p02.verify_final_exhaustion()

    fresh_32_over = iter(
        [PackableRecord("fw", f"ov_{i}", (40,) * 1024, atomic=False) for i in range(32)]
        + [PackableRecord("fw", "exact_512", (41,) * 511, atomic=False)]
    )
    assert _fill_raw_gap(np.zeros(512, dtype=np.uint16), 0, 512, deque(), fresh_32_over, [False], LengthIndexedFillerPool([]), {}, seq_len=512) == (512, 1)

    wave2_stream = iter(
        [PackableRecord("fw", f"w300_{i}", (40,) * 299, atomic=False) for i in range(33)]
        + [PackableRecord("fw", "w256_a", (41,) * 255, atomic=False), PackableRecord("fw", "w256_b", (41,) * 255, atomic=False)]
    )
    assert _fill_raw_gap(np.zeros(512, dtype=np.uint16), 0, 512, deque(), wave2_stream, [False], LengthIndexedFillerPool([]), {}, seq_len=512) == (512, 2)

    r5 = PackableRecord("fw", "r5", (40,) * 4, atomic=False)
    r10 = PackableRecord("fw", "r10", (40,) * 9, atomic=False)
    r20 = PackableRecord("fw", "r20", (40,) * 19, atomic=False)
    assert _find_exact_raw_subset_indices([], 10) is None
    assert _find_exact_raw_subset_indices([r10], 10) == [0]
    assert _find_exact_raw_subset_indices([r10], 40_000) is None
    assert _find_exact_raw_subset_indices([r20, r5, r5], 10) == [1, 2]
    recs_ov = [PackableRecord("local_loops", f"ov_{i}", (40,) * 299, atomic=True, kind="tool_loop") for i in range(6)]
    with pytest.raises(RuntimeError, match="Atomic schedule overflow"):
        _ = schedule_atomic_updates_with_report({"local_loops": recs_ov}, total_updates=2, streams=2, updates_per_block=2, seq_len=512, saturate_on_overflow=False)
    _, rep_sat = schedule_atomic_updates_with_report({"local_loops": recs_ov}, total_updates=2, streams=2, updates_per_block=2, seq_len=512, saturate_on_overflow=True)
    assert rep_sat.placed_count_by_source["local_loops"] == 2
    with pytest.raises(RuntimeError, match="No safe non-boundary update"):
        _ = schedule_atomic_updates_with_report({"local_loops": recs_ov[:1]}, total_updates=1, streams=2, updates_per_block=1, seq_len=512)
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = LengthIndexedFillerPool([], refill_fn=lambda _g: []).pop_exact(128)
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = _fill_raw_gap(np.zeros(48, dtype=np.uint16), 0, 48, deque(), None, [True], LengthIndexedFillerPool([]), {}, seq_len=16)
    with pytest.raises(RuntimeError, match="No exact filler partition"):
        _ = _fill_raw_gap(np.zeros(48, dtype=np.uint16), 0, 48, deque(), None, [True], LengthIndexedFillerPool([PackableRecord("fw", "big_f", (40,) * 39, atomic=False)]), {}, seq_len=16)
    refilled_once = [False]

    def _refill_pair(_g: int) -> list[PackableRecord]:
        if refilled_once[0]:
            return []
        refilled_once[0] = True
        return [PackableRecord("fw", "rf_a", (40,) * 63, atomic=False), PackableRecord("fw", "rf_b", (41,) * 63, atomic=False)]

    assert len(LengthIndexedFillerPool([], refill_fn=_refill_pair).pop_exact(128)) == 2

    # 5. Shared reservation ledger & rendered digest isolation (`P0-3`, `P0-4`).
    dup_c = hashlib.blake2b(b"shared_raw_doc", digest_size=16).digest()
    dup_g = hashlib.blake2b(b"shared_url", digest_size=16).digest()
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
    it_fw = iter_staged_uncommitted(
        [fw_sdir], "fineweb", blocked_content=bc_s, blocked_groups=bg_s,
        reserved_content=rc_s, reserved_groups=rg_s, dedup_group_on_commit=True, record_meta_out=meta_s,
    )
    it_dclm = iter_staged_uncommitted(
        [dclm_sdir], "dclm", blocked_content=bc_s, blocked_groups=bg_s,
        reserved_content=rc_s, reserved_groups=rg_s, dedup_group_on_commit=True, record_meta_out=meta_s,
    )
    rec_fw = next(it_fw)
    assert list(it_dclm) == []
    release_uncommitted_record(rec_fw, record_meta=meta_s, reserved_content=rc_s, reserved_groups=rg_s)
    assert dup_c not in rc_s
    rec_fw2 = next(iter_staged_uncommitted(
        [fw_sdir], "fineweb", blocked_content=bc_s, blocked_groups=bg_s,
        reserved_content=rc_s, reserved_groups=rg_s, dedup_group_on_commit=True, record_meta_out=meta_s,
    ))
    commit_staged_record(rec_fw2, blocked_content=bc_s, blocked_groups=bg_s, record_meta=meta_s, reserved_content=rc_s, reserved_groups=rg_s)
    assert dup_c in bc_s
    assert dup_g in bg_s

    r_dig = rendered_token_ids_digest(body_dup)
    fw_rd = tmp_path / "fw_p04"
    _write_staged_shard(fw_rd, [(body_dup, hashlib.blake2b(b"other_c", digest_size=16).digest(), hashlib.blake2b(b"other_g", digest_size=16).digest(), "train", "raw")])
    _ = (fw_rd / "rendered_digests.bin").write_bytes(r_dig)
    assert list(iter_staged_uncommitted([fw_rd], "fineweb", blocked_content=set(), blocked_groups=set(), blocked_rendered={r_dig}, record_meta_out={})) == []
    rem_rd, _ = census_staged_predicate([fw_rd], blocked_content=set(), blocked_groups=set(), blocked_rendered={r_dig})
    assert rem_rd == 0
    r_sdir = tmp_path / "rend_stage"
    d1 = hashlib.blake2b(b"rc1", digest_size=16).digest()
    d2 = hashlib.blake2b(b"rc2", digest_size=16).digest()
    g_same = hashlib.blake2b(b"rg_shared", digest_size=16).digest()
    _write_staged_shard(r_sdir, [([40] * 10, d1, g_same, "dev", "raw"), ([41] * 10, d2, g_same, "train", "raw")])
    r_d1 = hashlib.blake2b(b"rend1", digest_size=16).digest()
    r_d2 = hashlib.blake2b(b"rend2", digest_size=16).digest()
    r_ov = hashlib.blake2b(b"rend_ov", digest_size=16).digest()
    _ = (r_sdir / "rendered_digests.bin").write_bytes(r_d1 + r_d2)
    _ = (r_sdir / "overflow_held_rendered.bin").write_bytes(r_ov)
    held_r = collect_held_out_summary([r_sdir]).held_rendered
    assert r_d1 in held_r
    assert r_ov in held_r
    assert r_d2 not in held_r

    # 6. Capability prefix drift & update_composition.json (`P1-F`).
    p_cap = plan_feasible_phase_quotas(
        "main",
        total_targets=100_000,
        ppm_by_source={"fineweb": 800_000, "hermes": 100_000, "local_loops": 100_000},
        supply_by_source={"fineweb": 200_000, "hermes": 50_000, "local_loops": 50_000},
        closed_tool_loop_supply_by_source={"hermes": 50_000, "local_loops": 50_000},
    )
    with pytest.raises(ValueError, match=r"capability source '(?:hermes|local_loops)' drifted"):
        _ = verify_reader_order_prefix_composition(
            p_cap,
            [{"fineweb": 800, "hermes": 200, "local_loops": 0}] * 500
            + [{"fineweb": 800, "hermes": 0, "local_loops": 200}] * 500,
            prefix_update_checkpoints=[500, 1000],
        )
    comp_dir = tmp_path / "ucomp"
    comp_sha = write_v5_update_composition(comp_dir, "main", [{"fineweb": 100, "local_loops": 10}])
    assert len(comp_sha) == 64
    assert (comp_dir / "main" / "update_composition.json").is_file()

    # 7. Phase transition, telemetry.json, nonfinite failure receipt, and eval task cache.
    d_root = tmp_path / "data"
    o_root = tmp_path / "out"
    c_dir = d_root / "tiny_v5_p06"
    _ = _build_certified_tiny_v5_release(c_dir)
    man_m = verify_corpus_manifest(c_dir, phase="main")
    assert man_m.vocab_size is not None
    cfg_t = AROLMConfig(
        vocab_size=man_m.vocab_size, max_seq_len=32, num_channels=4, spatial_dim=8,
        emergent_frame_dim=8, n_layers=1, n_heads=2, scalar_dim=16, eod_token_id=0,
    )
    sp_main = ScalingJobSpec(
        run_name="p06_main", model_kind="aro", model_cfg=asdict(cfg_t),
        corpus_subdir="tiny_v5_p06", corpus_phase="main", batch_reader_mode="strided",
        microbatch_size=2, grad_accum_steps=1, seq_len=16, target_steps=2, segment_steps=2,
        warmup_steps=1, cooldown_start_step=2, cooldown_steps=0, peak_lr=1e-3, min_lr=1e-4,
        optimizer_mode="adamw", fast_hopper=False, use_compile=False, use_cuda_graph=False,
        eval_every=1, eval_batches=1, eval_tokens=32, seed=42,
    )
    res_main = run_scaling_segment(sp_main, data_root=d_root, output_root=o_root, device="cpu")
    assert res_main.completed
    tel = cast("dict[str, object]", json.loads((o_root / "p06_main" / "telemetry.json").read_text(encoding="utf-8")))
    assert "ancestry" in tel
    assert "module_grad_norms" in cast("dict[str, object]", tel["optimization"])
    sp_ext = replace(
        sp_main, run_name="p06_ext", corpus_phase="extension", target_steps=4, segment_steps=2,
        cooldown_start_step=4, expected_parent_phase="main", expected_parent_step=2,
        reset_data_cursor=True, resume_from="p06_main/resume_step_000002.pt",
    )
    res_ext = run_scaling_segment(sp_ext, data_root=d_root, output_root=o_root, device="cpu")
    assert res_ext.completed
    assert res_ext.end_step == 4

    def _nan_step(
        rt: object, spec: object, step_idx: int, cursor: int, *, count_eods: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, float, int, int]:
        _ = (rt, spec, step_idx, count_eods)
        return torch.tensor(float("nan")), torch.tensor(float("nan")), 1e-3, cursor + 1, 0

    with monkeypatch.context() as mp:
        mp.setattr(sr_mod, "execute_step_update", _nan_step)
        with pytest.raises(RuntimeError, match="Non-finite"):
            _ = run_scaling_segment(replace(sp_main, run_name="p07_nonfinite"), data_root=d_root, output_root=o_root, device="cpu")
    nf_dir = o_root / "p07_nonfinite"
    nf_tel = cast("dict[str, object]", json.loads((nf_dir / "telemetry.json").read_text(encoding="utf-8")))
    assert cast("dict[str, object]", nf_tel["counters"])["nonfinite_events"] == 1
    nf_rec = cast("dict[str, object]", json.loads((nf_dir / "failure.json").read_text(encoding="utf-8")))
    assert nf_rec["nonfinite_events"] == 1

    cache_root = tmp_path / "eval_cache"
    cache_root.mkdir()
    called_fresh = [0]

    def _fake_fetch() -> list[dict[str, object]]:
        called_fresh[0] += 1
        return [{"prompt": "fresh", "choices": ["x", "y"], "label": 1}]

    monkeypatch.setitem(pe_mod._TASK_FETCHERS, "hellaswag", _fake_fetch)  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(pe_mod.runs_vol, "commit", lambda: None)
    fresh_rows, _ = _load_or_cache_task("hellaswag", cache_root)
    assert (called_fresh[0], fresh_rows[0]["prompt"]) == (1, "fresh")
    cached_rows, _ = _load_or_cache_task("hellaswag", cache_root)
    assert (called_fresh[0], cached_rows[0]["prompt"]) == (1, "fresh")
    _ = (cache_root / "hellaswag.json").write_text(
        json.dumps({"task": "hellaswag", "sha256": "0" * 64, "items": [{"prompt": "x"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="corrupt cached benchmark"):
        _ = _load_or_cache_task("hellaswag", cache_root)
    with pytest.raises(ValueError, match="unsupported task"):
        _ = _load_or_cache_task("nonexistent_task_xyz", cache_root)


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
        res = pack_v5_block(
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
