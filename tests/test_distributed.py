"""Behavioral multi-rank parity, sharded eval, and distributed-worker tests."""

from __future__ import annotations

import json
import multiprocessing
import os
import socket
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
import torch.distributed as dist

from aro.data.scaling_corpus import (
    atomic_write_json,
    sha256_file,
)
from aro.models.aro_lm import AROLMConfig
from aro.train.distributed import (
    CoalescedGradAllReducer,
    DistributedContext,
    Zero1MuonSharder,
    assign_muon_param_owners,
    parse_modal_gpu_count,
)
from aro.train.modal_train import compile_cache_key_for_spec
from aro.train.scaling_runner import ScalingJobSpec, run_scaling_segment
from aro.train.sota_717m import make_717m_phase_spec, resolve_717m_preset
from aro.train.train_lm import StridedBlock, WsdSchedule, is_wsd_constant_lr_step

if TYPE_CHECKING:
    from aro.train.posttrain_losses import LossTerms


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(cast("tuple[str, int]", s.getsockname())[1])


def _make_tiny_sharded_corpus(data_root: Path, subdir: str = "tiny_dist_v5") -> Path:
    corpus_dir = data_root / subdir
    (corpus_dir / "main").mkdir(parents=True, exist_ok=True)
    (corpus_dir / "eval").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    train_ids = rng.integers(1, 64, size=1 + 12 * 4 * 16, dtype=np.uint16)
    train_ids[0] = 0
    train_path = corpus_dir / "main" / "train-00000.bin"
    train_ids.tofile(train_path)

    dev_ids = rng.integers(1, 64, size=1 + 16 * 4 * 16, dtype=np.uint16)
    dev_ids[0] = 0
    dev_path = corpus_dir / "eval" / "dev.bin"
    dev_ids.tofile(dev_path)

    byte_lens = np.full(64, 2, dtype="<u2")
    byte_lens[0] = 0
    _ = (corpus_dir / "token_byte_lengths.bin").write_bytes(byte_lens.tobytes())

    tok_path = corpus_dir / "tokenizer.json"
    _ = tok_path.write_text("{}", encoding="utf-8")
    tok_sha = sha256_file(tok_path)
    bt_sha = sha256_file(corpus_dir / "token_byte_lengths.bin")
    long_sha = atomic_write_json(corpus_dir / "eval" / "long_docs.json", [])
    blk = StridedBlock(
        block_id=0,
        filename="main/train-00000.bin",
        binary_sha256=sha256_file(train_path),
        tokenizer_sha256=tok_sha,
        byte_table_sha256=bt_sha,
        source_revision="rev_test",
        document_provenance="synthetic_test",
        deduplication="none",
        token_count=int(train_ids.size),
        streams=4,
        seq_len=16,
    )
    blocks_sha = atomic_write_json(
        corpus_dir / "main" / "blocks.json",
        [
            {
                "block_id": blk.block_id,
                "filename": blk.filename,
                "binary_sha256": blk.binary_sha256,
                "tokenizer_sha256": blk.tokenizer_sha256,
                "byte_table_sha256": blk.byte_table_sha256,
                "source_revision": blk.source_revision,
                "document_provenance": blk.document_provenance,
                "deduplication": blk.deduplication,
                "previous_manifest_sha256": None,
                "token_count": blk.token_count,
                "scored_targets": 12 * 4 * 16,
                "streams": blk.streams,
                "seq_len": blk.seq_len,
                "reader_version": blk.reader_version,
                "manifest_sha256": blk.manifest_sha256,
            }
        ],
    )
    dev_stats = {
        "filename": "dev.bin",
        "sha256": sha256_file(dev_path),
        "num_tokens": int(dev_ids.size),
        "num_docs": 20,
        "num_utf8_bytes": int(dev_ids.size) * 2,
    }
    _ = atomic_write_json(
        corpus_dir / "manifest.json",
        {
            "schema": "sota_v5",
            "preset_name": "tiny_dist",
            "recipe_sha256": "b" * 64,
            "manifest_root_sha256": "c" * 64,
            "seed": 42,
            "vocab_size": 64,
            "eod_token_id": 0,
            "tokenizer_sha256": tok_sha,
            "byte_table_sha256": bt_sha,
            "main_blocks_sha256": blocks_sha,
            "main_tokens": 12 * 4 * 16,
            "main_utf8_bytes": 12 * 4 * 16 * 2,
            "dev_stats": dev_stats,
            "final_stats": dev_stats,
            "long_eval_docs": 0,
            "long_docs_sha256": long_sha,
        },
    )
    _ = atomic_write_json(corpus_dir / "COMPLETE.json", {"complete": True})
    return corpus_dir


def _tiny_aro_spec(
    run_name: str,
    *,
    world_size: int = 1,
    target_steps: int = 4,
    segment_steps: int = 4,
    resume_from: str | None = None,
) -> ScalingJobSpec:
    cfg = AROLMConfig(
        vocab_size=64,
        eod_token_id=0,
        max_seq_len=16,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_ffn_hidden_dims=(32, 32),
        scalar_metric_head_dims=(8, 8),
        attn_log2_power=2,
        readout_log2_power=2,
    )
    return ScalingJobSpec(
        run_name=run_name,
        model_kind="aro",
        model_cfg=asdict(cfg),
        corpus_subdir="tiny_dist_v5",
        corpus_phase="main",
        target_steps=target_steps,
        segment_steps=segment_steps,
        microbatch_size=1,
        grad_accum_steps=4,
        seq_len=16,
        peak_lr=1e-2,
        warmup_steps=1,
        optimizer_mode="muon_adamw",
        beta2=0.95,
        grad_clip=1.0,
        precision="fp32",
        seed=42,
        batch_reader_mode="strided",
        resume_from=resume_from,
        milestone_steps=(target_steps,),
        eval_every=2,
        eval_batches=4,
        eval_tokens=256,
        use_cuda_graph=False,
        use_compile=False,
        fast_hopper=False,
        gpu="cpu",
        world_size=world_size,
    )


def _gloo_worker(
    rank: int,
    spec_payload: dict[str, object],
    cfg: tuple[int, int, str, str],
) -> None:
    world_size, port, data_root_str, out_root_str = cfg
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        spec = ScalingJobSpec.from_payload(spec_payload)
        ctx = DistributedContext(rank=rank, world_size=world_size, local_rank=rank)
        _ = run_scaling_segment(
            spec,
            data_root=Path(data_root_str),
            output_root=Path(out_root_str),
            device="cpu",
            dist_ctx=ctx,
        )
    finally:
        dist.destroy_process_group()


def _run_gloo_segment(
    spec: ScalingJobSpec, world_size: int, data_root: Path, out_root: Path
) -> None:
    ctx = multiprocessing.get_context("spawn")
    cfg = (world_size, _free_port(), str(data_root), str(out_root))
    procs = [
        ctx.Process(target=_gloo_worker, args=(rank, spec.to_payload(), cfg))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)


def test_parse_gpu_count_and_717m_multi_gpu_specs() -> None:
    """Modal GPU count parsing, 717M multi-GPU specs, and compile-cache key sensitivity."""
    assert parse_modal_gpu_count("H100!") == 1
    assert parse_modal_gpu_count("H100!:4") == 4
    assert parse_modal_gpu_count("H100!:8") == 8
    with pytest.raises(ValueError, match="Invalid GPU count"):
        _ = parse_modal_gpu_count("H100!:0")
    with pytest.raises(ValueError, match="world_size"):
        _ = DistributedContext(rank=0, world_size=0)
    with pytest.raises(ValueError, match="outside"):
        _ = DistributedContext(rank=2, world_size=2)
    with pytest.raises(ValueError, match="local_rank"):
        _ = DistributedContext(rank=0, world_size=1, local_rank=-1)

    arch, sched = resolve_717m_preset("717m_7b")
    spec_1 = make_717m_phase_spec(
        arch, sched, run_name="r1", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="main", gpu="H100!"
    )
    spec_4 = make_717m_phase_spec(
        arch, sched, run_name="r4", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="main", gpu="H100!:4"
    )
    spec_4_fp8 = make_717m_phase_spec(
        arch,
        sched,
        run_name="r4f",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="main",
        gpu="H100!:4",
        fp8_mode="safe",
    )
    spec_8 = make_717m_phase_spec(
        arch,
        sched,
        run_name="r8",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="main",
        gpu="H100!:8",
        global_batch_tokens=131_072,
    )
    assert spec_1.world_size == 1
    assert spec_4.world_size == 4
    assert spec_8.world_size == 8
    assert spec_4.grad_accum_steps == 4
    assert spec_8.grad_accum_steps == 8

    # 8 GPUs at 65,536 global batch with 16,384 microbatch (GA=4) is rejected upfront.
    with pytest.raises(ValueError, match="divisible by world_size"):
        _ = make_717m_phase_spec(
            arch, sched, run_name="bad8", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="main", gpu="H100!:8"
        )

    dev = torch.device("cpu")
    k1 = compile_cache_key_for_spec(spec_1, dev)
    k4 = compile_cache_key_for_spec(spec_4, dev)
    k4_fp8 = compile_cache_key_for_spec(spec_4_fp8, dev)
    assert k1 != k4
    assert k4 != k4_fp8

    # Main/extension always keep max_seq_len=2048; only long_extension promotes to 8192.
    spec_ext = make_717m_phase_spec(
        arch, sched, run_name="r_ext", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="extension"
    )
    spec_le = make_717m_phase_spec(
        arch, sched, run_name="r_le", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="long_extension"
    )
    assert spec_1.model_cfg["max_seq_len"] == 2048
    assert spec_ext.model_cfg["max_seq_len"] == 2048
    assert spec_le.model_cfg["max_seq_len"] == 8192


def test_coalesced_grad_reducer_multi_bucket_validation() -> None:
    """CoalescedGradAllReducer buckets parameters, preserves dtype, and rejects invalid sizes."""
    p0 = torch.nn.Parameter(torch.ones(4))
    p1 = torch.nn.Parameter(torch.ones(4))
    p0.grad = torch.ones(4)
    reducer = CoalescedGradAllReducer([p0, p1], torch.device("cpu"), bucket_bytes=16)
    assert reducer.num_buckets == 2
    reducer.allreduce_sum_([p0, p1], DistributedContext())  # world_size=1 no-op
    assert torch.equal(p0.grad, torch.ones(4))
    with pytest.raises(ValueError, match="bucket_bytes"):
        _ = CoalescedGradAllReducer([p0], torch.device("cpu"), bucket_bytes=2)


def test_two_rank_gloo_matches_single_rank_muon_and_resumes_cleanly(tmp_path: Path) -> None:
    """2-rank distributed Muon+AdamW + sharded FP64 eval matches 1-rank GA=4 and resumes identically."""
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)

    # 1. Reference single-rank run (`GA=4`, 4 steps).
    spec_ref = _tiny_aro_spec("ref_1rank", world_size=1, target_steps=4, segment_steps=4)
    res_ref = run_scaling_segment(spec_ref, data_root=data_root, output_root=out_root, device="cpu")

    # 2. Two-rank distributed run (`local_ga=2`, split into 2 segments of 2 steps each to test resume!).
    _run_gloo_segment(
        _tiny_aro_spec("dist_2rank", world_size=2, target_steps=4, segment_steps=2), 2, data_root, out_root
    )
    _run_gloo_segment(
        _tiny_aro_spec(
            "dist_2rank",
            world_size=2,
            target_steps=4,
            segment_steps=2,
            resume_from="dist_2rank/resume_step_000002.pt",
        ),
        2,
        data_root,
        out_root,
    )
    res_dist = cast(
        "dict[str, object]",
        json.loads((out_root / "dist_2rank" / "segment_result.json").read_text(encoding="utf-8")),
    )
    assert res_dist["world_size"] == 2
    assert res_dist["end_step"] == res_ref.end_step == 4
    assert res_dist["tokens_seen"] == res_ref.tokens_seen
    assert res_dist["distinct_tokens_seen"] == res_ref.distinct_tokens_seen
    assert res_dist["data_cursor"] == res_ref.data_cursor
    assert res_dist["dev_scored_targets"] == res_ref.dev_scored_targets
    assert res_dist["dev_scored_utf8_bytes"] == res_ref.dev_scored_utf8_bytes
    assert float(str(res_dist["final_dev_nll"])) == pytest.approx(res_ref.final_dev_nll, rel=1e-5, abs=1e-5)
    assert float(str(res_dist["final_dev_bpb"])) == pytest.approx(res_ref.final_dev_bpb, rel=1e-5, abs=1e-5)

    # Weights after 4 Muon+AdamW steps match single-rank reference tightly.
    ref_sd = cast(
        "dict[str, torch.Tensor]",
        cast(
            "dict[str, object]",
            torch.load(out_root / "ref_1rank" / "resume_latest.pt", map_location="cpu", weights_only=True),
        )["model_state"],
    )
    dist_sd = cast(
        "dict[str, torch.Tensor]",
        cast(
            "dict[str, object]",
            torch.load(out_root / "dist_2rank" / "resume_latest.pt", map_location="cpu", weights_only=True),
        )["model_state"],
    )
    for k, ref_t in ref_sd.items():
        assert torch.allclose(dist_sd[k], ref_t, atol=5e-4, rtol=2e-3), f"Weight mismatch on {k}"

    # 3. Cross-world-size ZeRO-1 Muon portability: resume the 2-rank checkpoint at step 2 with 4 ranks -> step 4,
    #    then verify consolidated momentum + weights match single-rank reference AND resume cleanly on 1 rank!
    _run_gloo_segment(
        _tiny_aro_spec(
            "dist_2to4",
            world_size=4,
            target_steps=4,
            segment_steps=2,
            resume_from="dist_2rank/resume_step_000002.pt",
        ),
        4,
        data_root,
        out_root,
    )
    res_2to4 = cast(
        "dict[str, object]",
        json.loads((out_root / "dist_2to4" / "segment_result.json").read_text(encoding="utf-8")),
    )
    assert res_2to4["world_size"] == 4
    assert res_2to4["end_step"] == 4
    assert float(str(res_2to4["final_dev_nll"])) == pytest.approx(res_ref.final_dev_nll, rel=1e-5, abs=1e-5)
    # Consolidated 4-rank checkpoint loads cleanly back onto 1 rank!
    res_back1 = run_scaling_segment(
        _tiny_aro_spec(
            "dist_back1",
            world_size=1,
            target_steps=6,
            segment_steps=2,
            resume_from="dist_2to4/resume_step_000004.pt",
        ),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert res_back1.completed is True
    assert res_back1.end_step == 6

    # 4. Completed-segment idempotency under 2 ranks.
    _run_gloo_segment(
        _tiny_aro_spec(
            "dist_2rank",
            world_size=2,
            target_steps=4,
            segment_steps=2,
            resume_from="dist_2rank/resume_step_000004.pt",
        ),
        2,
        data_root,
        out_root,
    )


def test_distributed_worker_cli_runs_end_to_end_on_cpu(tmp_path: Path) -> None:
    """`python -m aro.train.distributed_worker` runs a 2-rank gloo segment and writes rank-0 result."""
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)
    spec = _tiny_aro_spec("cli_2rank", world_size=2, target_steps=2, segment_steps=2)
    spec_path = tmp_path / "spec.json"
    res_path = tmp_path / "result.json"
    _ = spec_path.write_text(json.dumps(spec.to_payload()), encoding="utf-8")

    port = _free_port()
    procs: list[subprocess.Popen[str]] = []
    for rank in range(2):
        env = {
            **os.environ,
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(rank),
            "WORLD_SIZE": "2",
            "LOCAL_RANK": str(rank),
        }
        cmd = [
            sys.executable,
            "-m",
            "aro.train.distributed_worker",
            "--spec",
            str(spec_path),
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--result-out",
            str(res_path),
            "--device-type",
            "cpu",
        ]
        procs.append(subprocess.Popen(cmd, env=env, text=True))  # noqa: S603
    try:
        for proc in procs:
            assert proc.wait(timeout=60) == 0
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    _ = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    _ = proc.wait(timeout=5)

    result = cast("dict[str, object]", json.loads(res_path.read_text(encoding="utf-8")))
    assert result["world_size"] == 2
    assert result["end_step"] == 2
    assert result["completed"] is True
    tel = cast(
        "dict[str, object]",
        json.loads((out_root / "cli_2rank" / "telemetry.json").read_text(encoding="utf-8")),
    )
    opt_tel = cast("dict[str, object]", tel["optimization"])
    assert "clipped_grad_step_proxy" in opt_tel
    assert "module_grad_norms" in opt_tel


def test_distributed_worker_main_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise `distributed_worker.main()` in-process with a real 1-rank gloo group."""
    from aro.train import distributed_worker  # noqa: PLC0415

    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)
    spec = _tiny_aro_spec("inproc_worker", world_size=1, target_steps=1, segment_steps=1)
    spec_path = tmp_path / "spec.json"
    res_path = tmp_path / "result.json"
    _ = spec_path.write_text(json.dumps(spec.to_payload()), encoding="utf-8")

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "distributed_worker",
            "--spec",
            str(spec_path),
            "--data-root",
            str(data_root),
            "--output-root",
            str(out_root),
            "--result-out",
            str(res_path),
            "--device-type",
            "cpu",
        ],
    )
    distributed_worker.main()
    res = cast("dict[str, object]", json.loads(res_path.read_text(encoding="utf-8")))
    assert res["end_step"] == 1
    assert res["completed"] is True


def test_distributed_collectives_and_runner_in_process(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise `distributed.py` collectives and distributed runner branches in-process."""
    from aro.train import distributed as dist_mod  # noqa: PLC0415

    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    try:
        ctx2 = DistributedContext(rank=0, world_size=2, local_rank=0)
        dist_mod.barrier(ctx2)
        dist_mod.broadcast_module_params(torch.nn.Linear(4, 2), ctx2)
        assert torch.allclose(
            dist_mod.allreduce_sum_tensor_(torch.tensor([1.0, 2.0]), ctx2), torch.tensor([1.0, 2.0])
        )
        assert bool(dist_mod.allreduce_any_bool_(torch.ones((), dtype=torch.bool), ctx2).item()) is True
        assert dist_mod.allreduce_max_float(3.5, torch.device("cpu"), ctx2) == pytest.approx(3.5)

        # Single-entry contiguous (in-place), single-entry None, single-entry non-contiguous, and multi-entry FP64.
        p0 = torch.nn.Parameter(torch.ones(4))
        p1 = torch.nn.Parameter(torch.ones(4))
        p2 = torch.nn.Parameter(torch.ones(2, 3))
        p0.grad = torch.full((4,), 6.0)
        p1.grad = None
        p2.grad = torch.arange(6, dtype=torch.float32).reshape(3, 2).t()
        assert not p2.grad.is_contiguous()
        grad_ptr = p0.grad.data_ptr()
        CoalescedGradAllReducer([p0, p1, p2], torch.device("cpu"), bucket_bytes=16).allreduce_sum_(
            [p0, p1, p2], ctx2
        )
        assert p0.grad.data_ptr() == grad_ptr
        assert torch.allclose(p0.grad, torch.full((4,), 6.0))
        assert p1.grad is None
        assert torch.allclose(p2.grad, torch.arange(6, dtype=torch.float32).reshape(3, 2).t())

        # Multi-entry FP64 + 3 multi-entry FP32 buckets (double-buffer slot reuse + non-contiguous unpack).
        d0 = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
        d1 = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
        d0.grad = torch.full((4,), 3.5, dtype=torch.float64)
        d1.grad = None
        d0_ptr = d0.grad.data_ptr()
        CoalescedGradAllReducer([d0, d1], torch.device("cpu"), bucket_bytes=128).allreduce_sum_(
            [d0, d1], ctx2
        )
        assert d0.grad.data_ptr() == d0_ptr
        assert d0.grad.dtype == torch.float64
        assert torch.allclose(d0.grad, torch.full((4,), 3.5, dtype=torch.float64))

        mb_params = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(6)]
        for i, p in enumerate(mb_params):
            g = torch.full((2, 2), float(i + 1))
            p.grad = g.t() if i == 1 else g
        mb_reducer = CoalescedGradAllReducer(
            mb_params, torch.device("cpu"), bucket_bytes=32, static_all_present=True
        )
        assert mb_reducer.num_buckets == 3
        mb_reducer.allreduce_sum_(mb_params, ctx2)
        for i, p in enumerate(mb_params):
            assert p.grad is not None
            assert torch.allclose(p.grad, torch.full((2, 2), float(i + 1)))

        res_d = run_scaling_segment(
            replace(
                _tiny_aro_spec("inproc_dist2", world_size=2, target_steps=1, segment_steps=1),
                optimizer_mode="adamw",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
            dist_ctx=ctx2,
        )
        assert res_d.world_size == 2
        assert res_d.completed is True

        ctx_r1 = DistributedContext(rank=1, world_size=2, local_rank=0)
        res_r1_train = run_scaling_segment(
            replace(
                _tiny_aro_spec("inproc_dist2_r1", world_size=2, target_steps=1, segment_steps=1),
                optimizer_mode="adamw",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
            dist_ctx=ctx_r1,
        )
        assert res_r1_train.completed is True
        assert not (out_root / "inproc_dist2_r1").exists()

        # Exercise Zero1MuonSharder in-process on the real 1-rank process group (full coverage of sharder methods).
        from aro.nn_utils import HybridMuonAdamW  # noqa: PLC0415
        from aro.train.scaling_runner import (  # noqa: PLC0415
            prepare_segment_runtime,
            step_microbatches,
        )

        m_params = [torch.nn.Parameter(torch.ones(4, 4)) for _ in range(4)]
        assert assign_muon_param_owners(m_params, 1) == [0, 0, 0, 0]
        assert sorted(assign_muon_param_owners(m_params, 2)) == [0, 0, 1, 1]
        opt_z = HybridMuonAdamW([{"params": m_params, "lr": 1e-2, "weight_decay": 0.05}], [])
        sharder = Zero1MuonSharder(opt_z, DistributedContext(rank=0, world_size=1, local_rank=0), torch.device("cpu"))
        assert sharder.consolidate_optimizer_state_dict() is not None
        for p in m_params:
            p.grad = torch.full_like(p, 0.5)
        _ = opt_z.step()
        sharder.all_gather_deltas_()
        sharder.apply_gathered_deltas_()
        cons = sharder.consolidate_optimizer_state_dict()
        assert cons is not None
        filtered = sharder.filter_optimizer_state_for_rank(cons)
        opt_z.load_state_dict(filtered)
        # After load_state_dict replaces param_groups dicts, LR updates must still take effect in apply_gathered_deltas_!
        assert opt_z.muon is not None
        opt_z.muon.param_groups[0]["lr"] = 0.0
        before_zero_lr = [p.detach().clone() for p in m_params]
        sharder.apply_gathered_deltas_()
        for p, prev_p in zip(m_params, before_zero_lr, strict=True):
            assert torch.equal(p, prev_p)
        m_params[0].grad = None
        sharder.apply_gathered_deltas_()
        with pytest.raises(ValueError, match="active Muon"):
            _ = Zero1MuonSharder(
                HybridMuonAdamW([], [{"params": m_params, "lr": 1e-2}]),
                DistributedContext(rank=0, world_size=1, local_rank=0),
                torch.device("cpu"),
            )

        # Rank-local strided batch_slice matches single-rank reads across multi-read & cross-boundary microbatches.
        sp_cross = replace(
            _tiny_aro_spec("cross_slice", world_size=1, target_steps=1, segment_steps=1),
            microbatch_size=6,
            grad_accum_steps=2,
        )
        rt_cross = prepare_segment_runtime(sp_cross, data_root=data_root, device="cpu")
        with pytest.raises(ValueError, match="outside block streams"):
            _ = rt_cross.block_reader.batch_slice(0, 3, 4)
        full_mbs, full_cur = step_microbatches(rt_cross, sp_cross, 0, rank=0, world_size=1)
        r0_mbs, r0_cur = step_microbatches(rt_cross, sp_cross, 0, rank=0, world_size=2)
        r1_mbs, r1_cur = step_microbatches(rt_cross, sp_cross, 0, rank=1, world_size=2)
        assert full_cur == r0_cur == r1_cur == 3
        assert torch.equal(full_mbs[0][0], r0_mbs[0][0])
        assert torch.equal(full_mbs[1][0], r1_mbs[0][0])

        # Non-primary rank on completed segment reads rank-0 result without rewriting; on error skips failure writes.
        res_r1 = run_scaling_segment(
            replace(
                _tiny_aro_spec(
                    "inproc_dist2",
                    world_size=2,
                    target_steps=1,
                    segment_steps=1,
                    resume_from="inproc_dist2/resume_step_000001.pt",
                ),
                optimizer_mode="adamw",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
            dist_ctx=ctx_r1,
        )
        assert res_r1.completed is True
        with pytest.raises(ValueError, match="peak_lr"):
            _ = run_scaling_segment(
                replace(
                    _tiny_aro_spec(
                        "inproc_dist2",
                        world_size=2,
                        target_steps=1,
                        segment_steps=1,
                        resume_from="inproc_dist2/resume_step_000001.pt",
                    ),
                    optimizer_mode="adamw",
                    peak_lr=5e-3,
                ),
                data_root=data_root,
                output_root=out_root,
                device="cpu",
                dist_ctx=ctx_r1,
            )
    finally:
        dist.destroy_process_group()


def test_resume_rejects_batch_or_hyperparam_drift_and_recovers_artifacts(tmp_path: Path) -> None:
    """Resume validates batch size & immutable hyperparams before shortcut and refreshes recovery files."""
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)
    base = _tiny_aro_spec("lineage_base", world_size=2, target_steps=2, segment_steps=2)
    _run_gloo_segment(base, 2, data_root, out_root)

    # Changing effective_batch_tokens on resume is rejected even at resumed_step == target_steps!
    with pytest.raises(ValueError, match="effective_batch_tokens"):
        _ = run_scaling_segment(
            replace(
                base,
                grad_accum_steps=8,
                resume_from="lineage_base/resume_step_000002.pt",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )
    # Changing immutable optimizer/precision/LR hyperparams on resume is rejected.
    with pytest.raises(ValueError, match="optimizer_mode"):
        _ = run_scaling_segment(
            replace(
                base,
                optimizer_mode="adamw",
                resume_from="lineage_base/resume_step_000002.pt",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )
    with pytest.raises(ValueError, match="peak_lr"):
        _ = run_scaling_segment(
            replace(
                base,
                peak_lr=5e-3,
                resume_from="lineage_base/resume_step_000002.pt",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )

    # Recovery from step checkpoint into a fork directory materializes resume_step_<N>, resume_latest,
    # segment_result.json, telemetry.json, and preserves saved world_size=2!
    fork_res = run_scaling_segment(
        replace(
            base,
            run_name="lineage_fork",
            resume_from="lineage_base/resume_step_000002.pt",
        ),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    fork_dir = out_root / "lineage_fork"
    assert fork_res.completed is True
    assert fork_res.world_size == 2
    assert (fork_dir / "resume_step_000002.pt").is_file()
    assert (fork_dir / "resume_latest.pt").is_file()
    assert (fork_dir / "segment_result.json").is_file()
    assert (fork_dir / "telemetry.json").is_file()


def test_modal_dispatch_and_nested_resume_selector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_modal_scaling_segment` dispatches world_size>1 via torchrun with virtual local rank."""
    from aro.train import modal_train as mt  # noqa: PLC0415

    captured_cmd: list[str] = []
    captured_env: dict[str, str] = {}

    def _fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> None:
        assert check is True
        captured_cmd.extend(cmd)
        captured_env.update(env)
        res_idx = cmd.index("--result-out") + 1
        _ = Path(cmd[res_idx]).write_text(json.dumps({"world_size": 4, "completed": True}), encoding="utf-8")

    monkeypatch.setattr("aro.train.modal_train.subprocess.run", _fake_run)
    spec = _tiny_aro_spec("modal_dispatch", world_size=4, target_steps=2, segment_steps=2)
    out = mt.run_modal_scaling_segment.local(
        spec.to_payload(),
        data_root=str(tmp_path / "data"),
        output_root=str(tmp_path / "runs"),
        device="cuda:0",
        commit_volume=False,
    )
    assert out["world_size"] == 4
    assert "--virtual-local-rank" in captured_cmd
    assert "--nproc-per-node=4" in captured_cmd
    assert captured_env["TORCHINDUCTOR_COMPILE_THREADS"] == "4"
    assert captured_env["OMP_NUM_THREADS"] == "4"


def _asymmetric_grad_worker(rank: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        ctx = DistributedContext(rank=rank, world_size=2, local_rank=rank)
        p_single = torch.nn.Parameter(torch.ones(8))
        p_zero = torch.nn.Parameter(torch.ones(8))
        p_unused = torch.nn.Parameter(torch.ones(8))
        p_packed_a = torch.nn.Parameter(torch.ones(2, 2))
        p_packed_b = torch.nn.Parameter(torch.ones(2, 2))
        if rank == 0:
            p_single.grad = torch.full((8,), 2.5)
            p_zero.grad = torch.zeros(8)
            p_packed_a.grad = torch.zeros(2, 2)
            p_packed_b.grad = torch.arange(4, dtype=torch.float32).reshape(2, 2).t()
        else:
            p_single.grad = None
            p_zero.grad = None
            p_packed_a.grad = None
            p_packed_b.grad = torch.ones(2, 2)
        p_unused.grad = None
        params = [p_single, p_zero, p_unused, p_packed_a, p_packed_b]
        # 32 bytes = 8 FP32 elems -> p_single, p_zero, p_unused are true singletons; packed_a+b share one bucket.
        reducer = CoalescedGradAllReducer(params, torch.device("cpu"), bucket_bytes=32)
        assert reducer.num_buckets == 4
        reducer.allreduce_sum_(params, ctx)
        assert p_single.grad is not None
        assert p_zero.grad is not None
        assert p_packed_a.grad is not None
        assert p_packed_b.grad is not None
        assert p_unused.grad is None
        torch.save(
            {
                "single": p_single.grad,
                "zero": p_zero.grad,
                "packed_a": p_packed_a.grad,
                "packed_b": p_packed_b.grad,
            },
            Path(out_dir) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_two_rank_asymmetric_missing_grad_and_recovery_invariants(  # noqa: PLR0914, PLR0915
    tmp_path: Path,
) -> None:
    """Real 2-rank asymmetric missing grads match across ranks; failed resume preserves telemetry."""
    # 1. Real 2-rank asymmetric missing-gradient parity (singleton + packed + globally unused).
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    procs = [
        ctx.Process(target=_asymmetric_grad_worker, args=(rank, port, str(tmp_path)))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    r0 = cast("dict[str, torch.Tensor]", torch.load(tmp_path / "rank0.pt", weights_only=True))
    r1 = cast("dict[str, torch.Tensor]", torch.load(tmp_path / "rank1.pt", weights_only=True))
    for key in ("single", "zero", "packed_a", "packed_b"):
        assert torch.allclose(r0[key], r1[key]), f"Rank mismatch on {key}"

    # 2. Post-cooldown constant-LR plateau enables optimizer CUDA Graph replay.
    sched = WsdSchedule(peak_lr=3e-3, min_lr=3e-4, warmup_steps=2, cooldown_start_step=4, cooldown_steps=2)
    assert [is_wsd_constant_lr_step(s, sched) for s in range(8)] == [
        False, False, True, True, False, False, True, True
    ]

    # 3. Missing intermediate and final inference milestones are reconstructed on resume,
    #    and rejected resume preserves completed telemetry.
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)
    base = replace(
        _tiny_aro_spec("rec_run", world_size=1, target_steps=4, segment_steps=2),
        milestone_steps=(2, 4),
    )
    _ = run_scaling_segment(base, data_root=data_root, output_root=out_root, device="cpu")
    run_dir = out_root / "rec_run"
    mid_ms = run_dir / "step_000002.pt"
    assert mid_ms.is_file()
    mid_ms.unlink()
    _ = run_scaling_segment(
        replace(base, resume_from="rec_run/resume_step_000002.pt"),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert mid_ms.is_file()
    final_ms = run_dir / "step_000004.pt"
    assert final_ms.is_file()
    final_ms.unlink()
    _ = run_scaling_segment(
        replace(base, resume_from="rec_run/resume_step_000004.pt"),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert final_ms.is_file()

    # Rejected resume against completed run writes failures/<attempt_id>.json without corrupting telemetry.json!
    with pytest.raises(ValueError, match="warmup_steps"):
        _ = run_scaling_segment(
            replace(base, warmup_steps=9, resume_from="rec_run/resume_step_000004.pt"),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )
    tel_after = cast("dict[str, object]", json.loads((run_dir / "telemetry.json").read_text(encoding="utf-8")))
    assert tel_after["status"] == "completed"
    assert list((run_dir / "failures").glob("*.json"))

    # 4. Corrupted numbered checkpoint AND malformed result JSON recover cleanly from validated resume_latest.pt.
    latest_bytes = (run_dir / "resume_latest.pt").read_bytes()
    (run_dir / "resume_step_000004.pt").unlink()
    _ = (run_dir / "resume_step_000004.pt").write_bytes(b"corrupt")
    _ = (run_dir / "segment_result_step_000004.json").write_text("{broken json", encoding="utf-8")
    _ = run_scaling_segment(
        replace(base, resume_from="rec_run/resume_latest.pt"),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert (run_dir / "resume_latest.pt").read_bytes() == latest_bytes
    assert (run_dir / "resume_step_000004.pt").read_bytes() == latest_bytes
    assert json.loads((run_dir / "segment_result_step_000004.json").read_text(encoding="utf-8"))["completed"] is True

    # Retroactive incompatible cooldown schedule on completed run is rejected.
    with pytest.raises(ValueError, match="cooldown schedule"):
        _ = run_scaling_segment(
            replace(
                base,
                cooldown_start_step=2,
                cooldown_steps=2,
                resume_from="rec_run/resume_step_000004.pt",
            ),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
        )

    # 5. Standalone adamw applies adamw_lr_scale, 8-GPU schedules (500-update sweep & smoke long_ext) succeed,
    #    and odd warmup counts are rejected.
    adamw_res = run_scaling_segment(
        replace(
            _tiny_aro_spec("adamw_scaled", world_size=1, target_steps=1, segment_steps=1),
            optimizer_mode="adamw",
            adamw_lr_scale=0.25,
        ),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
    )
    assert adamw_res.history[-1].optimizer_group_lrs is not None
    assert next(iter(adamw_res.history[-1].optimizer_group_lrs.values())) == pytest.approx(2.5e-3)
    arch, sched_7b = resolve_717m_preset("717m_7b")
    sw8 = make_717m_phase_spec(
        arch,
        sched_7b,
        run_name="sw8",
        corpus_subdir="scaling_v5/sota_v5_21b/b01",
        phase="main",
        gpu="H100!:8",
        global_batch_tokens=131_072,
        target_updates_override=500,
    )
    assert sw8.eval_every > 0
    _, sched_smoke = resolve_717m_preset("717m_smoke")
    smoke_le8 = make_717m_phase_spec(
        arch,
        sched_smoke,
        run_name="sm_le8",
        corpus_subdir="scaling_v5/smoke_v5/b01",
        phase="long_extension",
        gpu="H100!:8",
        global_batch_tokens=131_072,
    )
    assert smoke_le8.eval_every > 0
    with pytest.raises(ValueError, match="warmup_updates"):
        _ = make_717m_phase_spec(
            arch,
            sched_7b,
            run_name="odd_sweep",
            corpus_subdir="scaling_v5/sota_v5_21b/b01",
            phase="main",
            gpu="H100!:8",
            global_batch_tokens=131_072,
            target_updates_override=106,
        )


def _posttrain_gloo_worker(rank: int, port: int, out_dir: str, *, empty_rank1: bool) -> None:
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.nn_utils import seed_all  # noqa: PLC0415
    from aro.train.posttrain_losses import masked_nll  # noqa: PLC0415
    from aro.train.posttrain_runner import build_posttrain_optimizer, step_update  # noqa: PLC0415

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        ctx = DistributedContext(rank=rank, world_size=2, local_rank=rank)
        seed_all(808)
        cfg = AROLMConfig(
            vocab_size=32,
            spatial_dim=4,
            emergent_frame_dim=4,
            num_channels=4,
            scalar_dim=16,
            n_heads=2,
            n_layers=1,
            eod_token_id=0,
        )
        m = AROLanguageModel(cfg).double()
        opt = build_posttrain_optimizer(m, lr=1e-2)
        params = [p for p in m.parameters() if p.requires_grad]
        reducer = CoalescedGradAllReducer(params, torch.device("cpu"))
        x0 = torch.tensor([[0, 4, 5, 6, 7]], dtype=torch.long)
        y0 = torch.tensor([[4, 5, 6, 7, 2]], dtype=torch.long)
        m0 = torch.tensor([[False, True, True, True, False]])
        x1 = torch.tensor([[0, 8, 9, 10, 11]], dtype=torch.long)
        y1 = torch.tensor([[8, 9, 10, 11, 2]], dtype=torch.long)
        m1 = torch.zeros_like(m0) if empty_rank1 else torch.tensor([[False, False, True, False, True]])
        batch = [(x0, y0, m0)] if rank == 0 else [(x1, y1, m1)]

        def _loss(mb: object) -> LossTerms:
            xb, yb, mb_mask = cast("tuple[torch.Tensor, torch.Tensor, torch.Tensor]", mb)
            lp = m.forward_action_log_probs(xb, yb, mb_mask, chunk_size=4)
            return masked_nll(lp)

        res = step_update(m, opt, reducer, ctx, batch, _loss)
        if rank == 0:
            torch.save({"loss": res.loss, "count": res.global_count, "sd": m.state_dict()}, Path(out_dir) / "dist.pt")
    finally:
        dist.destroy_process_group()


def test_posttrain_two_rank_gloo_matches_single_rank_and_empty_rank(tmp_path: Path) -> None:
    """2-rank Gloo global-denominator posttrain update matches 1-rank exactly, including empty rank 1."""
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.nn_utils import seed_all  # noqa: PLC0415
    from aro.train.posttrain_losses import masked_nll  # noqa: PLC0415
    from aro.train.posttrain_runner import build_posttrain_optimizer, step_update  # noqa: PLC0415

    mp_ctx = multiprocessing.get_context("spawn")
    for empty_r1 in (False, True):
        run_d = tmp_path / f"pt_gloo_{empty_r1}"
        run_d.mkdir()
        port = _free_port()
        procs = [
            mp_ctx.Process(target=_posttrain_gloo_worker, args=(r, port, str(run_d)), kwargs={"empty_rank1": empty_r1})
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0

        seed_all(808)
        cfg = AROLMConfig(
            vocab_size=32, spatial_dim=4, emergent_frame_dim=4, num_channels=4, scalar_dim=16, n_heads=2, n_layers=1, eod_token_id=0
        )
        m_ref = AROLanguageModel(cfg).double()
        opt_ref = build_posttrain_optimizer(m_ref, lr=1e-2)
        params_ref = [p for p in m_ref.parameters() if p.requires_grad]
        red_ref = CoalescedGradAllReducer(params_ref, torch.device("cpu"))
        mbs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = [
            (torch.tensor([[0, 4, 5, 6, 7]]), torch.tensor([[4, 5, 6, 7, 2]]), torch.tensor([[False, True, True, True, False]])),
            (
                torch.tensor([[0, 8, 9, 10, 11]]),
                torch.tensor([[8, 9, 10, 11, 2]]),
                torch.zeros((1, 5), dtype=torch.bool) if empty_r1 else torch.tensor([[False, False, True, False, True]]),
            ),
        ]

        def _ref_loss(mb: object, *, mod: AROLanguageModel = m_ref) -> LossTerms:
            xb, yb, mb_mask = cast("tuple[torch.Tensor, torch.Tensor, torch.Tensor]", mb)
            lp = mod.forward_action_log_probs(xb, yb, mb_mask, chunk_size=4)
            return masked_nll(lp)

        res_ref = step_update(m_ref, opt_ref, red_ref, DistributedContext(), mbs, _ref_loss)
        dist_out = cast("dict[str, object]", torch.load(run_d / "dist.pt", weights_only=True))
        assert float(str(dist_out["loss"])) == pytest.approx(res_ref.loss, abs=1e-12)
        assert float(str(dist_out["count"])) == pytest.approx(res_ref.global_count, abs=1e-12)
        dist_sd = cast("dict[str, torch.Tensor]", dist_out["sd"])
        for k, v in cast("dict[str, torch.Tensor]", m_ref.state_dict()).items():
            torch.testing.assert_close(dist_sd[k], v, atol=1e-12, rtol=1e-12)


def _posttrain_rl_gloo_worker(rank: int, port: int, out_dir: str, *, mode: str) -> None:  # noqa: PLR0914
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.nn_utils import seed_all  # noqa: PLC0415
    from aro.train.posttrain_losses import (  # noqa: PLC0415
        PolicyLossConfig,
        advantages,
        selected_policy_loss,
    )
    from aro.train.posttrain_runner import (  # noqa: PLC0415
        OnlineRlConfig,
        OnlineRolloutMinibatch,
        build_posttrain_optimizer,
        step_update,
        train_online,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        ctx = DistributedContext(rank=rank, world_size=2, local_rank=rank)
        seed_all(819)
        cfg = AROLMConfig(
            vocab_size=32, spatial_dim=4, emergent_frame_dim=4, num_channels=4, scalar_dim=16, n_heads=2, n_layers=1, eod_token_id=0
        )
        m = AROLanguageModel(cfg).double()
        ids = torch.tensor([[0, 4, 5, 6, 7], [0, 8, 9, 10, 11]], dtype=torch.long)
        tgt = torch.tensor([[4, 5, 6, 7, 2], [8, 9, 10, 11, 2]], dtype=torch.long)
        msk = torch.tensor([[False, True, True, True, True], [False, True, True, True, True]])
        if mode == "constant_rank1":
            opt = build_posttrain_optimizer(m, lr=1e-2)
            red = CoalescedGradAllReducer([p for p in m.parameters() if p.requires_grad], torch.device("cpu"))
            with torch.no_grad():
                olp = m.forward_action_log_probs(ids, tgt, None)
            rews = torch.tensor([1.0, 0.0], dtype=torch.float64) if rank == 0 else torch.tensor([1.0, 1.0], dtype=torch.float64)
            gids = torch.tensor([rank, rank], dtype=torch.long)
            pcfg = PolicyLossConfig(mode="dr_grpo", action_budget_h=10)
            res = step_update(
                m,
                opt,
                red,
                ctx,
                [(ids, tgt, olp, rews, gids, msk)],
                lambda _: selected_policy_loss(
                    m.forward_action_log_probs(ids, tgt, msk),
                    olp[msk],
                    advantages(rews, gids, mode="dr_grpo"),
                    msk,
                    None,
                    pcfg,
                ),
            )
            torch.save({"count": res.global_count, "stepped": res.stepped}, Path(out_dir) / f"rl_r{rank}.pt")
        else:
            # Asymmetric divergence guard: rank 0 has signaling batch with large shift; rank 1 has constant batch.
            # Both ranks share `attempt_dir`, agree on global clip_frac, and collectively roll back to IDENTICAL
            # pre-streak weights (`0.0` inter-rank diff, step 0) without hanging (Round 2 #11)!
            init_sd = {
                k: v.detach().clone()
                for k, v in cast("dict[str, torch.Tensor]", m.state_dict()).items()
            }

            def _collect(_b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
                with torch.no_grad():
                    olp = m.forward_action_log_probs(ids, tgt, None)
                r_vec = torch.tensor([1.0, 0.0], dtype=torch.float64) if rank == 0 else torch.tensor([1.0, 1.0], dtype=torch.float64)
                mb = OnlineRolloutMinibatch(pv, ids, tgt, msk, olp, r_vec, torch.tensor([rank, rank], dtype=torch.long))
                return mb, mb

            rl_res = train_online(
                m,
                OnlineRlConfig(
                    num_rollout_batches=3,
                    peak_lr=5e-1,
                    policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=10, clip_low=0.999, clip_high=1.001),
                    max_clip_frac=0.0,
                    consecutive_guard_limit=1,
                ),
                ctx,
                _collect,
                attempt_dir=Path(out_dir) / "shared_att",
            )
            cur_sd = cast("dict[str, torch.Tensor]", m.state_dict())
            max_drift_from_init = max(
                float((v - init_sd[k]).abs().max().item()) for k, v in cur_sd.items()
            )
            torch.save(
                {
                    "stopped": rl_res.stopped_early_reason,
                    "steps": rl_res.steps_completed,
                    "sd": {k: v.detach().clone() for k, v in cur_sd.items()},
                    "max_drift": max_drift_from_init,
                },
                Path(out_dir) / f"div_r{rank}.pt",
            )
    finally:
        dist.destroy_process_group()


def test_posttrain_two_rank_rl_constant_rank_and_collective_divergence_guard(tmp_path: Path) -> None:
    """2-rank Gloo RL preserves global denominator with constant-only rank (#9) and syncs divergence stop (#10)."""
    mp_ctx = multiprocessing.get_context("spawn")
    for mode in ("constant_rank1", "asymmetric_div"):
        run_d = tmp_path / mode
        run_d.mkdir()
        port = _free_port()
        procs = [
            mp_ctx.Process(target=_posttrain_rl_gloo_worker, args=(r, port, str(run_d)), kwargs={"mode": mode})
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
        if mode == "constant_rank1":
            r0 = cast("dict[str, object]", torch.load(run_d / "rl_r0.pt", weights_only=True))
            r1 = cast("dict[str, object]", torch.load(run_d / "rl_r1.pt", weights_only=True))
            assert float(str(r0["count"])) == pytest.approx(40.0)
            assert float(str(r1["count"])) == pytest.approx(40.0)
        else:
            d0 = cast("dict[str, object]", torch.load(run_d / "div_r0.pt", weights_only=True))
            d1 = cast("dict[str, object]", torch.load(run_d / "div_r1.pt", weights_only=True))
            assert d0["stopped"] == d1["stopped"] == "rl_divergence_guard_triggered"
            assert d0["steps"] == d1["steps"] == 0
            assert float(str(d0["max_drift"])) == pytest.approx(0.0)
            assert float(str(d1["max_drift"])) == pytest.approx(0.0)
            sd0 = cast("dict[str, torch.Tensor]", d0["sd"])
            sd1 = cast("dict[str, torch.Tensor]", d1["sd"])
            for k, v0 in sd0.items():
                torch.testing.assert_close(v0, sd1[k], rtol=0.0, atol=0.0)


def test_posttrain_worker_end_to_end_cpu_chain(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real builder -> worker -> promoted checkpoint CPU chain across calibrate, sft, pref(dpo), rl, and eval."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.data.scaling_corpus import sha256_file  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.train_lm import save_model_checkpoint  # noqa: PLC0415
    from tools.modal_build_posttrain import build_posttrain_release  # noqa: PLC0415

    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        ["Compute 1+1=2 \\boxed{2} def solve(x): return x Project Aurora DOC-01 user assistant Yes No"],
        trainer=BpeTrainer(
            vocab_size=384,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    tok_path = tmp_path / "tok.json"
    tok.encode_special_tokens = True
    tok.save(str(tok_path))

    # 1. Build verified fixture release via the real builder!
    data_r = tmp_path / "runs"
    _man, _rec = build_posttrain_release(
        tier="lite",
        build_id="chain01",
        tokenizer_path=tok_path,
        out_root=data_r,
        local_count_per_domain=4,
        is_fixture=True,
    )
    build_rel = "posttrain/fixtures/chain01"

    ckpt_p = data_r / "parent.pt"
    parent_m = AROLanguageModel(
        AROLMConfig(
            vocab_size=tok.get_vocab_size(),
            max_seq_len=2048,
            num_channels=4,
            spatial_dim=8,
            emergent_frame_dim=8,
            n_layers=1,
            n_heads=2,
            scalar_dim=16,
            eod_token_id=0,
        )
    )
    save_model_checkpoint(ckpt_p, parent_m, model_kind="aro", precision="fp32", training_seq_len=2048, summary={})
    base_sha = sha256_file(ckpt_p)

    def _run_stage_cli(spec_dict: dict[str, object], name: str) -> dict[str, object]:
        spec_p = tmp_path / f"{name}_spec.json"
        res_p = tmp_path / f"{name}_res.json"
        _ = spec_p.write_text(json.dumps(spec_dict), encoding="utf-8")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setenv("LOCAL_RANK", "0")
        posttrain_worker.main(
            [
                "--spec",
                str(spec_p),
                "--data-root",
                str(data_r),
                "--output-root",
                str(data_r),
                "--result-out",
                str(res_p),
                "--device-type",
                "cpu",
            ]
        )
        return cast("dict[str, object]", json.loads(res_p.read_text(encoding="utf-8")))

    # 2. Calibrate -> SFT -> DPO (with automatic frozen reference cache & wrapped indices!) -> RL -> Eval.
    cal_res = _run_stage_cli(
        {
            "stage": "calibrate",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": base_sha,
            "build_relpath": build_rel,
            "tokenizer_path": str(tok_path),
            "batch_positions": 512,
            "calibrate_steps": 1,
            "peak_lr": 1e-3,
            "attempt_relpath": "att_cal",
            "calibration_receipt_relpath": "posttrain/chain_camp/calibration_receipt.json",
            "enforce_c8_contract": False,
            "allow_fixture": True,
        },
        "cal",
    )
    assert cal_res["promoted"] is False
    assert float(str(cal_res["short_sft_pos_per_s"])) > 0.0
    assert float(str(cal_res["eval_cases_per_s"])) > 0.0
    assert (data_r / "posttrain" / "chain_camp" / "calibration_receipt.json").is_file()

    sft_res = _run_stage_cli(
        {
            "stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": base_sha,
            "build_relpath": build_rel,
            "tokenizer_path": str(tok_path),
            "batch_positions": 512,
            "total_steps": 2,
            "peak_lr": 1e-3,
            "attempt_relpath": "att_sft",
            "enforce_c8_contract": False,
            "allow_fixture": True,
        },
        "sft",
    )
    assert sft_res["steps_completed"] == 2
    assert sft_res["promoted"] is False
    assert sft_res["checkpoint"] is not None
    assert len(str(sft_res["checkpoint_sha256"])) == 64

    pref_res = _run_stage_cli(
        {
            "stage": "pref",
            "parent_checkpoint": str(sft_res["checkpoint"]),
            "parent_sha256": str(sft_res["checkpoint_sha256"]),
            "build_relpath": build_rel,
            "tokenizer_path": str(tok_path),
            "pref_mode": "dpo",
            "batch_pairs": 2,
            "total_steps": 2,
            "peak_lr": 1e-3,
            "attempt_relpath": "att_pref",
            "enforce_c8_contract": False,
            "allow_fixture": True,
        },
        "pref",
    )
    assert pref_res["steps_completed"] == 2
    assert pref_res["promoted"] is False
    assert pref_res["checkpoint"] is not None
    # Second DPO call on the same attempt_dir reloads the cached reference scores cleanly!
    pref_res_cached = _run_stage_cli(
        {
            "stage": "pref",
            "parent_checkpoint": str(sft_res["checkpoint"]),
            "parent_sha256": str(sft_res["checkpoint_sha256"]),
            "build_relpath": build_rel,
            "tokenizer_sha256": sha256_file(tok_path),
            "pref_mode": "dpo-mean",
            "batch_pairs": 2,
            "total_steps": 1,
            "peak_lr": 1e-3,
            "attempt_relpath": "att_pref",
            "enforce_c8_contract": False,
            "allow_fixture": True,
        },
        "pref_cached",
    )
    assert pref_res_cached["steps_completed"] == 1

    # Exercise `score_task_ids` across all 4 RL domains (math, grounded, tools, code + bad stop)!
    from aro.data.chat_format import IM_END_ID  # noqa: PLC0415
    from aro.data.posttrain_tasks import (  # noqa: PLC0415
        make_code,
        make_grounded,
        make_math,
        make_tool_world,
    )
    from aro.train.posttrain_sandbox import (  # noqa: PLC0415
        SandboxInfraError,
        SandboxRawResult,
        SubprocessSandboxBackend,
    )

    bt = [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]
    sb = SubprocessSandboxBackend()
    m_t = make_math(1, level=1)
    m_ids = (*tok.encode(f"\\boxed{{{m_t.private_key['expected_answer']}}}", add_special_tokens=False).ids, IM_END_ID)
    assert posttrain_worker.score_task_ids(m_t, m_ids, None, byte_table=bt, sandbox_backend=sb)[0] == pytest.approx(1.0)
    assert posttrain_worker.score_task_ids(m_t, (0,), None, byte_table=bt, sandbox_backend=sb)[0] == pytest.approx(0.0)
    g_t = make_grounded(2, tok, 256, variant="normal")
    g_json = json.dumps({"answer": g_t.private_key["answer"], "evidence_ids": g_t.private_key["evidence_ids"]})
    g_ids = (*tok.encode(g_json, add_special_tokens=False).ids, IM_END_ID)
    assert posttrain_worker.score_task_ids(g_t, g_ids, None, byte_table=bt, sandbox_backend=sb)[0] == pytest.approx(1.0)
    c_t = make_code(3, language="python")
    c_ids = (*tok.encode(f"```python\n{c_t.private_key['golden_solution']}\n```", add_special_tokens=False).ids, IM_END_ID)
    assert posttrain_worker.score_task_ids(c_t, c_ids, None, byte_table=bt, sandbox_backend=sb)[0] == pytest.approx(1.0)
    # Multi-fence code output is rejected (`ambiguous_code_fences`), and sandbox infra errors raise `SandboxInfraError`!
    two_fence = (*tok.encode("```python\ndef f(): return 1\n```\n```python\ndef f(): return 2\n```", add_special_tokens=False).ids, IM_END_ID)
    assert posttrain_worker.score_task_ids(c_t, two_fence, None, byte_table=bt, sandbox_backend=sb)[1] == "ambiguous_code_fences"

    class _InfraFailBackend:
        def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = (payload_bytes, timeout_s)
            return SandboxRawResult(-1, b"", b"", infra_error="container_gone")

    with pytest.raises(SandboxInfraError, match="Sandbox infrastructure failure"):
        _ = posttrain_worker.score_task_ids(c_t, c_ids, None, byte_table=bt, sandbox_backend=_InfraFailBackend())
    tw = make_tool_world(4)
    tw_ids = (*tok.encode('{"total_cost":0,"within_budget":false,"warehouse":"x"}', add_special_tokens=False).ids, IM_END_ID)
    assert posttrain_worker.score_task_ids(tw.to_task(), tw_ids, tw, byte_table=bt, sandbox_backend=sb)[0] == pytest.approx(0.0)

    # Disjoint dev vs locked panels BOTH include `code` + `raw_windows` and share zero prompt/task IDs,
    # AND contamination detection + chat constraint verification work accurately (Round 3 #6, #9, #24)!
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415

    dev_panel, dev_tasks, _, dev_chat = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev_test", panel_kind="dev", cases_per_domain=2, seed=42, max_new_tokens=8, grounded_budget=256
    )
    locked_panel, locked_tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="locked_test", panel_kind="locked", cases_per_domain=2, seed=42, max_new_tokens=8, grounded_budget=256
    )
    assert "code" in {c.domain for c in dev_panel.cases}
    assert "code" in {c.domain for c in locked_panel.cases}
    assert len(dev_chat) == 2
    # Round 5 P1-1 & P1-2: locked panel generates 2*N grounding cases (N independent twin groups) and NEVER fabricates synthetic raw text!
    assert len({c.group_id for c in locked_panel.cases if c.domain == "grounding"}) == 2
    assert sum(1 for c in locked_panel.cases if c.domain == "grounding") == 4
    assert len(locked_panel.raw_windows) == 0
    assert len(dev_panel.raw_windows) >= 2
    assert set(dev_tasks).isdisjoint(set(locked_tasks))
    assert {c.prompt_ids for c in dev_panel.cases}.isdisjoint({c.prompt_ids for c in locked_panel.cases})
    planted_fp = frozenset({task_prompt_fingerprint(next(iter(dev_tasks.values())))})
    contam_panel, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="dev_contam",
        panel_kind="dev",
        cases_per_domain=2,
        seed=42,
        max_new_tokens=8,
        grounded_budget=256,
        train_prompt_fingerprints=planted_fp,
    )
    assert contam_panel.contamination_hits >= 1
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- a\n- b", "SUMMARY-1", "deprecated") == (True, None)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- a\n- b\n", "SUMMARY-1", "deprecated") == (True, None)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("x", "SUMMARY-1", "deprecated")[0] is False  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- only one", "SUMMARY-1", "deprecated")[1] == "wrong_line_count"  # pyright: ignore[reportPrivateUsage]
    # Round 4 P1-17: extra trailing prose, leading blank lines, and empty bullets MUST fail!
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- a\n- b\nextra", "SUMMARY-1", "deprecated")[0] is False  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("\nSUMMARY-1\n- a\n- b", "SUMMARY-1", "deprecated")[0] is False  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- \n- b", "SUMMARY-1", "deprecated")[0] is False  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- deprecated\n- b", "SUMMARY-1", "deprecated")[1] == "forbidden_word_present"  # pyright: ignore[reportPrivateUsage]

    rl_res = _run_stage_cli(
        {
            "stage": "rl",
            "parent_checkpoint": str(pref_res["checkpoint"]),
            "parent_sha256": str(pref_res["checkpoint_sha256"]),
            "tokenizer_path": str(tok_path),
            "num_rollout_batches": 1,
            "prompts_per_batch": 4,
            "group_size": 2,
            "max_new_tokens": 8,
            "kl_coeff": 0.01,
            "peak_lr": 1e-4,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_rl",
            "enforce_c8_contract": False,
        },
        "rl",
    )
    assert rl_res["steps_completed"] == 2
    assert rl_res["promoted"] is False
    assert rl_res["checkpoint"] is not None
    assert float(str(rl_res["sandbox_spend_usd"])) >= 0.0

    eval_res = _run_stage_cli(
        {
            "stage": "eval",
            "parent_checkpoint": str(rl_res["checkpoint"]),
            "parent_sha256": str(rl_res["checkpoint_sha256"]),
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": base_sha,
            "tokenizer_path": str(tok_path),
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "bootstrap_resamples": 200,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_eval",
            "enforce_c8_contract": False,
        },
        "eval",
    )
    assert "report" in eval_res
    assert "promotion" in eval_res

    # Interactive multi-turn tool eval in `posttrain_worker` matches the FULL frozen tool prompt prefix,
    # verifies BOTH a passing 4-call + final-JSON control (`score == 1.0`) AND invalid intermediate calls (Round 3 #27)!
    from aro.data.chat_format import TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID  # noqa: PLC0415
    from aro.inference import StaticInferenceSession  # noqa: PLC0415

    dev_p_e, _, dev_worlds_e, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev", panel_kind="dev", cases_per_domain=1, seed=42, max_new_tokens=64, grounded_budget=256
    )
    eval_w = next(iter(dev_worlds_e.values()))
    tool_case_e = next(c for c in dev_p_e.cases if c.domain == "tools")
    tool_prefix_ids = list(tool_case_e.prompt_ids)
    valid_c0 = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": eval_w.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    valid_c1 = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c1", "name": "check_warehouse", "arguments": {"warehouse": eval_w.primary_warehouse}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    valid_c2 = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c2", "name": "check_warehouse", "arguments": {"warehouse": eval_w.backup_warehouse}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    valid_c3 = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c3", "name": "quote_shipment", "arguments": {"warehouse": eval_w.backup_warehouse, "quantity": eval_w.quantity}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    valid_fin = (
        *tok.encode(
            json.dumps(
                {
                    "total_cost": eval_w.expected_final_total,
                    "within_budget": eval_w.within_budget,
                    "warehouse": eval_w.backup_warehouse,
                }
            ),
            add_special_tokens=False,
        ).ids,
        IM_END_ID,
    )
    bad_two = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c1", "name": "lookup_inventory", "arguments": {"sku": eval_w.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c2", "name": "lookup_inventory", "arguments": {"sku": eval_w.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    bad_schema = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c3", "name": "lookup_inventory", "arguments": {"sku": eval_w.sku, "extra": 1}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    for scripted_seq, exp_pass, exp_reason in (
        ([valid_c0, valid_c1, valid_c2, valid_c3, valid_fin], True, None),
        ([valid_c0, bad_two], False, "invalid_intermediate_tool_call"),
        ([bad_schema], False, "invalid_intermediate_tool_call"),
    ):
        seq_i = 0

        from aro.inference import ActionBatch  # noqa: PLC0415

        def _fake_sample_actions(
            self: StaticInferenceSession,
            prompt_ids: list[list[int]],
            _seq: list[tuple[int, ...]] = scripted_seq,
            _pfx: list[int] = tool_prefix_ids,
            **kwargs: object,
        ) -> ActionBatch:
            nonlocal seq_i
            _ = (self, kwargs)
            acts: list[tuple[int, ...]] = []
            for p_row in prompt_ids:
                got_head = [int(t) for t in p_row[: len(_pfx)]]
                if got_head == _pfx and seq_i < len(_seq):
                    acts.append(_seq[seq_i])
                    seq_i += 1
                else:
                    acts.append((IM_END_ID,))
            return ActionBatch(
                prompt_ids=tuple(tuple(int(t) for t in p) for p in prompt_ids),
                action_ids=tuple(acts),
                behavior_log_probs=tuple(tuple(0.0 for _ in a) for a in acts),
                stop_reasons=tuple("im_end" for _ in acts),
                group_indices=tuple(range(len(acts))),
            )

        with monkeypatch.context() as mp:
            mp.setattr(StaticInferenceSession, "sample_actions", _fake_sample_actions)
            ev_out = _run_stage_cli(
                {
                    "stage": "eval",
                    "parent_checkpoint": str(rl_res["checkpoint"]),
                    "parent_sha256": str(rl_res["checkpoint_sha256"]),
                    "tokenizer_path": str(tok_path),
                    "eval_panel": "dev",
                    "eval_cases_per_domain": 1,
                    "eval_max_new_tokens": 512,
                    "bootstrap_resamples": 200,
                    "sandbox_backend": "subprocess",
                    "attempt_relpath": "att_eval_tool",
                    "enforce_c8_contract": False,
                },
                "eval_tool",
            )
        assert seq_i == len(scripted_seq)
        rep_cases = cast("list[dict[str, object]]", cast("dict[str, object]", ev_out["report"])["cases"])
        t_case_out = next(c for c in rep_cases if c["domain"] == "tools")
        assert t_case_out["passed"] is exp_pass
        assert t_case_out["failure_reason"] == exp_reason
        # `"x"` / bare IM_END_ID fails chat instruction constraints (Round 3 #9)!
        chat_out = next(c for c in rep_cases if c["domain"] == "chat")
        assert chat_out["passed"] is False

    # Production contract guards: missing parent_sha256, fixture rejection, and invalid stage all fail closed!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="parent_sha256"):
        _ = posttrain_worker.run_worker_payload(
            {"stage": "sft", "parent_checkpoint": str(ckpt_p)},
            data_root=data_r,
            output_root=data_r,
            device_type="cpu",
        )
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="Refusing fixture build"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "sft",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "build_relpath": build_rel,
                "enforce_c8_contract": False,
            },
            data_root=data_r,
            output_root=data_r,
            device_type="cpu",
        )
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="Unsupported posttrain_worker stage"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "invalid",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "attempt_relpath": "att_bad",
                "enforce_c8_contract": False,
            },
            data_root=data_r,
            output_root=data_r,
            device_type="cpu",
        )
    # Cover remaining worker contract guards: c8 contract failure, wrong EOD, tok SHA mismatch, missing args.
    for bad_payload, err_pat in (
        (
            {"stage": "sft", "parent_checkpoint": str(ckpt_p), "parent_sha256": base_sha, "enforce_c8_contract": True},
            "Expected 717923913",
        ),
        (
            {
                "stage": "sft",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "build_relpath": build_rel,
                "tokenizer_sha256": "0" * 64,
                "enforce_c8_contract": False,
                "allow_fixture": True,
            },
            "tokenizer_sha256",
        ),
        (
            {
                "stage": "sft",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "attempt_relpath": "att_nb",
                "enforce_c8_contract": False,
            },
            "requires build_relpath",
        ),
        (
            {
                "stage": "rl",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "tokenizer_path": str(tok_path),
                "num_rollout_batches": 1,
                "sandbox_backend": "bogus",
                "attempt_relpath": "att_bad_sb",
                "enforce_c8_contract": False,
            },
            "Unsupported sandbox_backend",
        ),
        (
            {
                "stage": "pref",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "attempt_relpath": "att_nbp",
                "enforce_c8_contract": False,
            },
            "requires build_relpath",
        ),
        (
            {
                "stage": "calibrate",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "attempt_relpath": "att_nbc",
                "enforce_c8_contract": False,
            },
            "requires build_relpath",
        ),
        (
            {
                "stage": "rl",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "attempt_relpath": "att_nt",
                "enforce_c8_contract": False,
            },
            "requires tokenizer_path",
        ),
        (
            {
                "stage": "eval",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "attempt_relpath": "att_nte",
                "enforce_c8_contract": False,
            },
            "requires tokenizer_path",
        ),
        (
            {
                "stage": "pref",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": base_sha,
                "build_relpath": build_rel,
                "batch_pairs": 0,
                "total_steps": 1,
                "peak_lr": 1e-3,
                "attempt_relpath": "att_bp0",
                "enforce_c8_contract": False,
                "allow_fixture": True,
            },
            "batch_pairs",
        ),
    ):
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        with pytest.raises(ValueError, match=err_pat):
            _ = posttrain_worker.run_worker_payload(
                cast("dict[str, object]", bad_payload), data_root=data_r, output_root=data_r, device_type="cpu"
            )
    # Production worker rejects local subprocess sandbox AND verifies checkpoint `tokenizer_hash` lineage (Round 3 #5, #7)!
    with pytest.raises(ValueError, match="forbids local 'subprocess'"):
        _ = posttrain_worker._resolve_sandbox_backend("subprocess", allow_subprocess=False)  # pyright: ignore[reportPrivateUsage]
    bad_tok_p = data_r / "bad_tok.pt"
    save_model_checkpoint(
        bad_tok_p,
        parent_m,
        model_kind="aro",
        precision="fp32",
        training_seq_len=2048,
        summary={"tokenizer_hash": "1" * 64, "corpus_manifest_hash": "2" * 64},
    )
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "sft",
                "parent_checkpoint": str(bad_tok_p),
                "parent_sha256": sha256_file(bad_tok_p),
                "tokenizer_path": str(tok_path),
                "enforce_c8_contract": False,
            },
            data_root=data_r,
            output_root=data_r,
            device_type="cpu",
        )

    bad_eod_p = data_r / "bad_eod.pt"
    bad_eod_m = AROLanguageModel(
        AROLMConfig(vocab_size=tok.get_vocab_size(), max_seq_len=64, num_channels=4, spatial_dim=8, emergent_frame_dim=8, n_layers=1, n_heads=2, scalar_dim=16, eod_token_id=None)
    )
    save_model_checkpoint(bad_eod_p, bad_eod_m, model_kind="aro", precision="fp32", training_seq_len=64, summary={})
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="eod_token_id"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "sft",
                "parent_checkpoint": str(bad_eod_p),
                "parent_sha256": sha256_file(bad_eod_p),
                "enforce_c8_contract": False,
            },
            data_root=data_r,
            output_root=data_r,
            device_type="cpu",
        )


def test_posttrain_worker_long_rl_public_eval_and_sharded_eval(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 50/25/25 8K RL task distribution, real corpus raw/long eval loading, cached public macro, and 2-rank eval."""
    import numpy as np  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from aro.data.scaling_corpus import sha256_file  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.train_lm import save_model_checkpoint  # noqa: PLC0415

    corpus_dir = tmp_path / "v5_corpus"
    eval_dir = corpus_dir / "eval"
    eval_dir.mkdir(parents=True)
    tok_path = corpus_dir / "tokenizer.json"
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        ["system user assistant tool Compute 12 * 7 - 5 \\boxed{79} Project Aurora DOC-01 SKU-100"],
        trainer=BpeTrainer(
            vocab_size=384,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    tok.save(str(tok_path))
    tok_sha = sha256_file(tok_path)

    # 1. Real v5 raw BPB binary (`eval/dev.bin`/`eval/final.bin`), `token_byte_lengths.bin`, and disjoint `eval/long_docs.json`!
    raw_arr = np.tile(np.array([0, 40, 41, 42, 43, 44, 45, 46, 47], dtype="<u2"), 600)
    _ = (eval_dir / "dev.bin").write_bytes(raw_arr.tobytes())
    _ = (eval_dir / "final.bin").write_bytes(raw_arr.tobytes())
    blens = np.full(tok.get_vocab_size(), 3, dtype="<u2")
    blens[: len(V5_SPECIAL_TOKENS)] = 0
    _ = (corpus_dir / "token_byte_lengths.bin").write_bytes(blens.tobytes())
    long_docs_100 = [
        {"doc_id": i, "num_tokens": 2080, "num_utf8_bytes": 2080 * 3, "token_ids": [40 + i, *(((i + j) % 40) + 40 for j in range(2079))]}
        for i in range(100)
    ]
    _ = (eval_dir / "long_docs.json").write_text(json.dumps(long_docs_100), encoding="utf-8")
    rw, rb, ldocs_dev, llens_dev = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
        tok, tok_path, panel_kind="dev", max_seq_len=2048
    )
    assert len(rw) >= 1
    assert len(rb) == len(rw)
    assert rb[0] == int(np.sum(blens[np.asarray(rw[0][1:], dtype=np.int64)], dtype=np.int64))
    assert len(ldocs_dev) == 32
    assert llens_dev == (1024, 2048)
    _, _, ldocs_lk, llens_lk = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
        tok, tok_path, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
    )
    assert len(ldocs_lk) == 64
    assert llens_lk == (1024, 2048)
    assert set(ldocs_dev).isdisjoint(set(ldocs_lk))
    # 8K model on 2080-token v5 `eval/long_docs.json` cleanly falls back to 2048 context with 64 disjoint docs!
    _, _, ldocs_8k_fb, llens_8k_fb = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
        tok, tok_path, panel_kind="locked", max_seq_len=8192, require_locked_corpus=True
    )
    assert len(ldocs_8k_fb) == 64
    assert llens_8k_fb == (1024, 2048)

    # 2. Cached public benchmark macro scorer verifies digests and scores LAMBADA + PIQA + BoolQ + WikiText-103!
    from aro.train.public_eval import stable_digest as pub_stable_digest  # noqa: PLC0415

    pub_cache = tmp_path / "pub_cache"
    pub_cache.mkdir()

    def _write_pub_cache(task_name: str, items: list[dict[str, object]]) -> None:
        _ = (pub_cache / f"{task_name}.json").write_text(
            json.dumps({"task": task_name, "sha256": pub_stable_digest(items), "items": items}),
            encoding="utf-8",
        )

    _write_pub_cache("lambada_openai", [{"prompt": "user assistant", "target": " tool"}])
    _write_pub_cache("piqa", [{"prompt": "user", "choices": [" assistant", " tool"], "answer": 0}])
    _write_pub_cache("boolq", [{"prompt": "Passage: user\nQuestion: tool?\nAnswer:", "choices": [" no", " yes"], "answer": 1}])
    _write_pub_cache("wikitext103", [{"text": "system user assistant tool " * 40}])
    m_small = AROLanguageModel(
        AROLMConfig(
            vocab_size=tok.get_vocab_size(),
            max_seq_len=64,
            num_channels=4,
            spatial_dim=8,
            emergent_frame_dim=8,
            n_layers=1,
            n_heads=2,
            scalar_dim=16,
            eod_token_id=0,
        )
    )
    pub_details: dict[str, object] = {}
    pub_macro = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
        m_small, tok, cache_dir=pub_cache, max_examples=1, details_out=pub_details
    )
    assert pub_macro is not None
    assert 0.0 <= pub_macro <= 1.0
    assert "boolq" in cast("list[object]", pub_details["scored_tasks"])
    assert "wikitext103" in cast("list[object]", pub_details["scored_tasks"])
    # P1-8: Expired `stop_deadline_unix` stops `_score_cached_public_macro` immediately before running public tasks!
    dl_pub_det: dict[str, object] = {}
    assert (
        posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
            m_small, tok, cache_dir=pub_cache, max_examples=1, details_out=dl_pub_det, stop_deadline_unix=1.0
        )
        is None
    )
    assert dl_pub_det["truncated_by_deadline"] is True
    assert dl_pub_det["scored_tasks"] == []
    # Round 5 P1-2: `require_complete=True` rejects missing public tasks, AND tampered cache digest fails closed!
    with pytest.raises(ValueError, match="missing required cached public benchmark"):
        _ = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
            m_small, tok, cache_dir=pub_cache, max_examples=1, require_complete=True
        )
    tamper_dir = tmp_path / "pub_tamper"
    tamper_dir.mkdir()
    _ = (tamper_dir / "piqa.json").write_text(
        json.dumps({"task": "piqa", "sha256": "0" * 64, "items": [{"prompt": "x", "choices": [" a", " b"], "answer": 0}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Corrupt or unverified"):
        _ = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
            m_small, tok, cache_dir=tamper_dir, max_examples=1
        )

    # 3. Extended 8K RL task batching decouples grounding budget from variant (Round 5 P1-12) + verified exclusions (P1-4)!
    rl_tasks, rl_worlds = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
        tok,
        seed=42,
        batch_idx=0,
        prompts_per_batch=16,
        grounded_budget=256,
        max_new_tokens=512,
        model_max_seq_len=8192,
    )
    tool_turns = sorted(w.max_turns for w in rl_worlds.values())
    assert tool_turns == [4, 4, 6, 8]
    # Across 4 batches (16 grounded slots), budget 4096 sees ALL 4 evidence variants (zero 4K->missing shortcut)!
    variants_at_4k: set[str] = set()
    for b_i in range(4):
        bt_tasks, _ = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
            tok, seed=42, batch_idx=b_i, prompts_per_batch=16, grounded_budget=256, max_new_tokens=512, model_max_seq_len=8192
        )
        for t_g in bt_tasks:
            if t_g.domain == "grounded" and "_4096_" in t_g.task_id:
                variants_at_4k.add(str(t_g.private_key["variant"]))
    assert variants_at_4k == {"normal", "swapped", "missing", "reordered"}
    first_fp = task_prompt_fingerprint(rl_tasks[0])
    rl_tasks_excl, _ = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
        tok,
        seed=42,
        batch_idx=0,
        prompts_per_batch=4,
        grounded_budget=256,
        max_new_tokens=512,
        model_max_seq_len=2048,
        excluded_fingerprints=frozenset({first_fp}),
    )
    assert task_prompt_fingerprint(rl_tasks_excl[0]) != first_fp
    excl_dir = tmp_path / "build_excl"
    excl_dir.mkdir()
    excl_file = excl_dir / "eval_exclusions.json"
    _ = excl_file.write_text(json.dumps({"fingerprints": [first_fp]}), encoding="utf-8")
    assert first_fp in posttrain_worker._load_build_exclusions(excl_dir)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._load_build_exclusions(None) == frozenset()  # pyright: ignore[reportPrivateUsage]
    # Round 5 P1-4: mismatched `manifest.exclusion_sha256` MUST fail closed!
    from aro.data.posttrain_data import PostTrainManifest  # noqa: PLC0415

    fake_man = PostTrainManifest(
        "b", tok_sha, {}, {}, 0, 0, 0, 0, 0, 0, "", "", "", exclusion_sha256="f" * 64
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _ = posttrain_worker._load_build_exclusions(excl_dir, manifest=fake_man)  # pyright: ignore[reportPrivateUsage]

    # Round 5 P1-7: comparative eval rejects baseline with mismatched corpus_manifest_hash!
    bad_base_ckpt = tmp_path / "bad_base_corpus.pt"
    save_model_checkpoint(
        bad_base_ckpt,
        m_small,
        model_kind="aro",
        precision="fp32",
        training_seq_len=64,
        summary={"tokenizer_hash": tok_sha, "corpus_manifest_hash": "b" * 64},
    )

    # 4. 2-rank Gloo distributed evaluation shards panel cases across BOTH ranks and merges canonically!
    ckpt_p = tmp_path / "eval_base.pt"
    save_model_checkpoint(
        ckpt_p,
        m_small,
        model_kind="aro",
        precision="fp32",
        training_seq_len=64,
        summary={"tokenizer_hash": tok_sha, "corpus_manifest_hash": "a" * 64},
    )
    ckpt_sha = sha256_file(ckpt_p)
    spec_p = tmp_path / "eval_spec.json"
    out_p = tmp_path / "eval_out.json"
    _ = spec_p.write_text(
        json.dumps(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "eval_cases_per_domain": 2,
                "eval_max_new_tokens": 4,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "baseline_checkpoint": str(ckpt_p),
                "baseline_sha256": ckpt_sha,
                "tokenizer_path": str(tok_path),
                "public_eval_cache_dir": str(pub_cache),
                "public_eval_max_examples": 1,
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_eval_2r",
                "enforce_c8_contract": False,
                "bootstrap_resamples": 100,
            }
        ),
        encoding="utf-8",
    )
    _ = monkeypatch
    port = _free_port()
    env = {
        **os.environ,
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "WORLD_SIZE": "2",
        "LOCAL_WORLD_SIZE": "2",
    }
    procs: list[subprocess.Popen[str]] = []
    for r in range(2):
        r_env = {**env, "RANK": str(r), "LOCAL_RANK": str(r)}
        procs.append(
            subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "aro.train.posttrain_worker",
                    "--spec",
                    str(spec_p),
                    "--data-root",
                    str(tmp_path),
                    "--output-root",
                    str(tmp_path),
                    "--result-out",
                    str(out_p),
                    "--device-type",
                    "cpu",
                ],
                env=r_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    for p in procs:
        _, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
    merged_out = cast("dict[str, object]", json.loads(out_p.read_text(encoding="utf-8")))
    merged_rep = cast("dict[str, object]", merged_out["report"])
    assert len(cast("list[object]", merged_rep["cases"])) == 12
    assert merged_rep["public_macro"] is not None

    # Verify comparative eval fails closed on mismatched baseline corpus lineage (P1-7).
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "eval_cases_per_domain": 1,
                "eval_max_new_tokens": 4,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "baseline_checkpoint": str(bad_base_ckpt),
                "baseline_sha256": sha256_file(bad_base_ckpt),
                "tokenizer_path": str(tok_path),
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_eval_bad_base",
                "enforce_c8_contract": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    # In-process verification of `_merge_sharded_eval_reports` + `_verify_chat_constraints` bullet-2 rejection.
    from aro.train.posttrain_eval import DomainMetrics, EvalCaseResult, StageEvalReport  # noqa: PLC0415

    panel_m, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="m_test", panel_kind="dev", cases_per_domain=1, seed=42, max_new_tokens=4, grounded_budget=256
    )
    c0, c1 = panel_m.cases[0], panel_m.cases[1]
    r0 = StageEvalReport(
        stage="sft",
        checkpoint_sha256="a" * 64,
        panel_id=panel_m.panel_id,
        panel_sha256=panel_m.sha256(),
        panel_kind="dev",
        domains={"chat": DomainMetrics("chat", 0, 1, 0, 0.0, 0.0, 0.0, 0.0)},
        cases=(
            EvalCaseResult(
                case_id=c0.case_id,
                group_id=c0.group_id,
                domain=c0.domain,
                passed=True,
                score=1.0,
                valid_stop=True,
                output_tokens=4,
            ),
        ),
    )
    r1 = StageEvalReport(
        stage="sft",
        checkpoint_sha256="a" * 64,
        panel_id=panel_m.panel_id,
        panel_sha256=panel_m.sha256(),
        panel_kind="dev",
        domains={},
        cases=(
            EvalCaseResult(
                case_id=c1.case_id,
                group_id=c1.group_id,
                domain=c1.domain,
                passed=False,
                score=0.0,
                valid_stop=True,
                output_tokens=4,
            ),
        ),
    )
    merged_in = posttrain_worker._merge_sharded_eval_reports(panel_m, "sft", "a" * 64, [r1, r0], 0.55)  # pyright: ignore[reportPrivateUsage]
    assert [c.case_id for c in merged_in.cases] == [c0.case_id, c1.case_id]
    assert merged_in.domains["chat"].excluded == 1
    assert merged_in.public_macro == pytest.approx(0.55)
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- ok\n-   ", "SUMMARY-1", "deprecated")[1] == "invalid_bullet_2"  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("BAD-HDR\n- a\n- b", "SUMMARY-1", "deprecated")[1] == "missing_required_header"  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._hourly_rate_from_payload({"gpu": "H100!"}, 2, "cuda") > 0.0  # pyright: ignore[reportPrivateUsage]

    # Round 5 P1-3: 8K grounding eval panel preserves matched short (256) AND long (4096, 7168) context budgets!
    p_8k, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="ext_8k", panel_kind="dev", cases_per_domain=8, seed=42, max_new_tokens=8, grounded_budget=256, model_max_seq_len=8192
    )
    g_budgets = {c.context_budget for c in p_8k.cases if c.domain == "grounding"}
    assert g_budgets == {256, 4096, 7168}

    # In-process verification of metered sandbox wrapper, deadline parsing, and corpus hash resolution.
    from aro.train.posttrain_sandbox import SandboxRawResult  # noqa: PLC0415

    class _InstantBackend:
        def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = (payload_bytes, timeout_s)
            return SandboxRawResult(0, b"ok", b"")

    met = posttrain_worker._MeteredSandboxBackend(_InstantBackend())  # pyright: ignore[reportPrivateUsage]
    _ = met.run(b"{}", timeout_s=1.0)
    assert met.calls == 1
    assert met.total_wall_s >= 0.0
    assert posttrain_worker._deadline_unix_from_payload({"stop_deadline_unix": 1234.5}, 100.0) == pytest.approx(1234.5)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._deadline_unix_from_payload({"stop_deadline_s": 50.0}, 100.0) == pytest.approx(150.0)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._deadline_unix_from_payload({}, 100.0) is None  # pyright: ignore[reportPrivateUsage]
    man_file = tmp_path / "manifest.json"
    _ = man_file.write_text('{"manifest_root_sha256":"' + ("9" * 64) + '","schema":"sota_v5"}', encoding="utf-8")
    tok_fake = tmp_path / "tok.json"
    _ = tok_fake.write_text("{}", encoding="utf-8")
    assert posttrain_worker._expected_corpus_hash({"expected_corpus_manifest_hash": "abc"}, tok_fake, enforce_c8=True) == "abc"  # pyright: ignore[reportPrivateUsage]
    # P0-3: `_expected_corpus_hash` reads canonical `manifest_root_sha256` from v5 `manifest.json` (not file SHA)!
    assert posttrain_worker._expected_corpus_hash({}, tok_fake, enforce_c8=True) == "9" * 64  # pyright: ignore[reportPrivateUsage]
    _ = man_file.write_text('{"v":1}', encoding="utf-8")
    assert posttrain_worker._expected_corpus_hash({}, tok_fake, enforce_c8=True) == sha256_file(man_file)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._expected_corpus_hash({}, tok_fake, enforce_c8=False) is None  # pyright: ignore[reportPrivateUsage]

    # Locked eval corpus/public-cache fail-closed checks + deadline-truncated eval + base_report_path reload.
    with pytest.raises(ValueError, match="tokenizer_path"):
        _ = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
            tok, None, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
        )
    with pytest.raises(ValueError, match=r"final\.bin"):
        _ = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
            tok, tok_fake, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
        )
    eval_sub = tmp_path / "eval"
    eval_sub.mkdir(exist_ok=True)
    _ = (eval_sub / "final.bin").write_bytes(np.arange(64, dtype="<u2").tobytes())
    with pytest.raises(ValueError, match=r"token_byte_lengths\.bin"):
        _ = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
            tok, tok_fake, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
        )
    _ = (tmp_path / "token_byte_lengths.bin").write_bytes(blens.tobytes())
    with pytest.raises(ValueError, match=r"long_docs\.json"):
        _ = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
            tok, tok_fake, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
        )
    _ = (eval_sub / "long_docs.json").write_text(
        json.dumps([{"token_ids": [1] * 2050} for _ in range(40)]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">=64 disjoint"):
        _ = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
            tok, tok_fake, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
        )
    _ = (eval_sub / "long_docs.json").write_text(
        json.dumps([{"token_ids": [1] * 8200} for _ in range(96)]),
        encoding="utf-8",
    )
    _, _, ld2, ll2 = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
        tok, tok_fake, panel_kind="locked", max_seq_len=2048, require_locked_corpus=True
    )
    assert len(ld2) == 64
    assert ll2 == (1024, 2048)
    _, _, ld8, ll8 = posttrain_worker._load_corpus_raw_and_long_eval(  # pyright: ignore[reportPrivateUsage]
        tok, tok_fake, panel_kind="locked", max_seq_len=8192, require_locked_corpus=True
    )
    assert len(ld8) == 64
    assert ll8 == (2048, 4096, 8192)
    with pytest.raises(ValueError, match="public eval cache directory"):
        _ = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
            m_small, tok, cache_dir=tmp_path / "no_cache", require_complete=True
        )
    _, exp_eval_out = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "baseline_checkpoint": str(ckpt_p),
            "tokenizer_path": str(tok_path),
            "public_eval_cache_dir": str(pub_cache),
            "public_eval_max_examples": 1,
            "attempt_relpath": "exp_eval",
            "enforce_c8_contract": False,
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "stop_deadline_unix": 1.0,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert exp_eval_out.get("stopped_early_reason") == "wall_clock_deadline_reached"
    assert cast("dict[str, object]", exp_eval_out["public_eval_details"]).get("scored_tasks") == []

    # P1-7: Truncated calibration propagates `truncated_by_deadline` + `wall_clock_deadline_reached` WITHOUT publishing receipt!
    from aro.data.chat_format import ChatConversation, ChatTurn  # noqa: PLC0415
    from aro.data.posttrain_data import PostTrainBuildRecipe, PostTrainRow, build_shards  # noqa: PLC0415

    cal_bdir = tmp_path / "cal_trunc_build"
    _ = build_shards(
        [
            PostTrainRow(
                "rc0",
                "gc0",
                "chat",
                "s",
                ChatConversation((ChatTurn("user", "hi"), ChatTurn("assistant", "ok"))),
            )
        ],
        PostTrainBuildRecipe("cal_b0", buckets=(64,)),
        tok,
        cal_bdir,
        tokenizer_sha256=tok_sha,
        is_fixture=True,
    )
    cal_rec_rel = "posttrain/cal_trunc/calibration_receipt.json"
    _, cal_trunc_out = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(cal_bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_trunc",
            "calibration_receipt_relpath": cal_rec_rel,
            "peak_lr": 1e-4,
            "total_steps": 2,
            "batch_positions": 64,
            "enforce_c8_contract": False,
            "allow_fixture": True,
            "stop_deadline_unix": 1.0,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert cal_trunc_out.get("truncated_by_deadline") is True
    assert cal_trunc_out.get("stopped_early_reason") == "wall_clock_deadline_reached"
    assert not (tmp_path / cal_rec_rel).exists()
    _, base_rep_out = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "baseline_checkpoint": str(ckpt_p),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "base_rep_eval",
            "enforce_c8_contract": False,
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "bootstrap_resamples": 100,
            "is_initial_base_comparison": True,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert "baseline_report_path" in base_rep_out
    _, base_rep_out2 = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "baseline_checkpoint": str(ckpt_p),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "base_rep_eval2",
            "enforce_c8_contract": False,
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "bootstrap_resamples": 100,
            "base_report_path": str(base_rep_out["baseline_report_path"]),
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert base_rep_out2["stage"] == "eval"


def test_posttrain_worker_public_cache_and_lineage_edges(tmp_path: Path) -> None:  # noqa: PLR0915
    """Verified public cache scores BoolQ/WikiText/LAMBADA, rejects corrupt/incomplete caches, and checks lineage."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import (  # noqa: PLC0415
        IM_END_ID,
        V5_SPECIAL_TOKENS,
        ChatConversation,
        ChatTurn,
    )
    from aro.data.posttrain_data import PostTrainBuildRecipe, PostTrainRow, build_shards  # noqa: PLC0415
    from aro.data.scaling_corpus import token_id_byte_table  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_eval import EvalCase  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415
    from aro.train.public_eval import stable_digest  # noqa: PLC0415

    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok.train_from_iterator(
        ["hello world question answer yes no sky blue"],
        trainer=BpeTrainer(
            vocab_size=320,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    cfg = AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        max_seq_len=64,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        scalar_ffn_hidden_dims=(32,),
        scalar_metric_head_dims=(8,),
        eod_token_id=0,
    )
    m = AROLanguageModel(cfg).eval()
    cdir = tmp_path / "pub_cache"
    cdir.mkdir()

    def _write_task(name: str, items: list[dict[str, object]]) -> None:
        _ = (cdir / f"{name}.json").write_text(
            json.dumps({"task": name, "sha256": stable_digest(items), "items": items}),
            encoding="utf-8",
        )

    _write_task("boolq", [{"prompt": "Question: ok?\nAnswer:", "choices": [" yes", " no"], "answer": 0}])
    _write_task("lambada_openai", [{"prompt": "The sky is", "target": " blue"}])
    _write_task("wikitext103", [{"text": "hello world question answer yes no sky blue " * 30}])
    det: dict[str, object] = {}
    macro = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
        m, tok, cache_dir=cdir, max_examples=1, require_complete=False, details_out=det
    )
    assert macro is not None
    assert set(cast("list[str]", det["scored_tasks"])) == {"boolq", "lambada_openai", "wikitext103"}
    assert det["wikitext103_bpb"] is not None
    with pytest.raises(ValueError, match="missing required cached public benchmark files"):
        _ = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
            m, tok, cache_dir=cdir, require_complete=True
        )
    _ = (cdir / "boolq.json").write_text(json.dumps({"task": "boolq", "sha256": "bad", "items": [{"a": 1}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt or unverified public eval cache"):
        _ = posttrain_worker._score_cached_public_macro(  # pyright: ignore[reportPrivateUsage]
            m, tok, cache_dir=cdir, require_complete=False
        )
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        _ = posttrain_worker._validate_parent_and_build(  # pyright: ignore[reportPrivateUsage]
            {"enforce_c8_contract": False, "expected_corpus_manifest_hash": "a" * 64},
            m,
            {"parameters": 1, "checkpoint_tokenizer_sha256": "c" * 64, "checkpoint_corpus_manifest_hash": "b" * 64},
            tmp_path,
        )
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        _ = posttrain_worker._validate_parent_and_build(  # pyright: ignore[reportPrivateUsage]
            {"enforce_c8_contract": False, "tokenizer_sha256": "d" * 64},
            m,
            {"parameters": 1, "checkpoint_tokenizer_sha256": "c" * 64, "checkpoint_corpus_manifest_hash": "b" * 64},
            tmp_path,
        )
    bdir = tmp_path / "b_tier"
    _ = build_shards(
        [
            PostTrainRow(
                "r0",
                "g0",
                "chat",
                "s",
                ChatConversation((ChatTurn("user", "hi"), ChatTurn("assistant", "ok"))),
            )
        ],
        PostTrainBuildRecipe("b0", buckets=(64,)),
        tok,
        bdir,
        tokenizer_sha256="c" * 64,
        tier="lite",
        is_fixture=False,
    )
    with pytest.raises(ValueError, match="tier="):
        _ = posttrain_worker._validate_parent_and_build(  # pyright: ignore[reportPrivateUsage]
            {"enforce_c8_contract": False, "build_relpath": str(bdir), "tier": "max"},
            m,
            {"parameters": 1, "checkpoint_tokenizer_sha256": "c" * 64, "checkpoint_corpus_manifest_hash": "b" * 64},
            tmp_path,
        )
    with pytest.raises(ValueError, match="checkpoint"):
        _ = posttrain_worker._validate_parent_and_build(  # pyright: ignore[reportPrivateUsage]
            {"enforce_c8_contract": False, "build_relpath": str(bdir), "tier": "lite"},
            m,
            {"parameters": 1, "checkpoint_tokenizer_sha256": "e" * 64, "checkpoint_corpus_manifest_hash": "b" * 64},
            tmp_path,
        )
    bt = token_id_byte_table(tok, special_ids=set(range(len(V5_SPECIAL_TOKENS))))
    chat_ids = (*tok.encode("TAG-1\n- one\n- two", add_special_tokens=False).ids, IM_END_ID)
    v_chat = posttrain_worker._verify_eval_case(  # pyright: ignore[reportPrivateUsage]
        EvalCase("c0", "g0", "chat", (0, 4), max_new_tokens=16),
        chat_ids,
        task_map={},
        chat_constraints={"c0": ("TAG-1", "banned")},
        bt=bt,
        sandbox_backend=SubprocessSandboxBackend(),
    )
    assert v_chat.passed
    v_failed_tool = posttrain_worker._verify_eval_case(  # pyright: ignore[reportPrivateUsage]
        EvalCase("t0", "g1", "tools", (0, 4), max_new_tokens=16),
        chat_ids,
        task_map={},
        chat_constraints={},
        bt=bt,
        sandbox_backend=SubprocessSandboxBackend(),
        failed_tool_cases={"t0"},
    )
    assert v_failed_tool.failure_reason == "invalid_intermediate_tool_call"
    from aro.train.posttrain_runner import ReferenceCacheHeader  # noqa: PLC0415

    hdr = ReferenceCacheHeader("p" * 64, "t" * 64, "b" * 64)
    merged_dpo = posttrain_worker._merge_dpo_ref_shards(  # pyright: ignore[reportPrivateUsage]
        hdr,
        4,
        [
            ([0, 2], (-1.0, -3.0), (2, 4), (-2.0, -4.0), (2, 4)),
            ([1, 3], (-5.0, -7.0), (3, 5), (-6.0, -8.0), (3, 5)),
            None,
        ],
    )
    assert merged_dpo.chosen_sums == (-1.0, -5.0, -3.0, -7.0)
    assert merged_dpo.rejected_counts == (2, 3, 4, 5)
