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
from aro.nn_utils import seed_all
from aro.train.distributed import (
    CoalescedGradAllReducer,
    DistributedContext,
    Zero1MuonSharder,
    allreduce_any_bool_,
    allreduce_max_float,
    allreduce_sum_tensor_,
    assign_muon_param_owners,
    barrier,
    broadcast_module_params,
    parse_modal_gpu_count,
)
from aro.train.modal_train import spec_compile_workload_tag
from aro.train.scaling_runner import ScalingJobSpec, run_scaling_segment
from aro.train.sota_717m import make_717m_phase_spec, resolve_717m_preset
from aro.train.train_lm import StridedBlock, WsdSchedule, is_wsd_constant_lr_step

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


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
                "replay_by_update": cast("dict[str, int]", {}),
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


def test_parse_modal_gpu_count() -> None:
    assert parse_modal_gpu_count("H100!") == 1
    assert parse_modal_gpu_count("H100!:4") == 4
    assert parse_modal_gpu_count("H100!:8") == 8
    with pytest.raises(ValueError, match="Invalid GPU count"):
        _ = parse_modal_gpu_count("H100!:0")


def test_distributed_context_rejects_invalid_rank_geometry() -> None:
    with pytest.raises(ValueError, match="world_size"):
        _ = DistributedContext(rank=0, world_size=0)
    with pytest.raises(ValueError, match="outside"):
        _ = DistributedContext(rank=2, world_size=2)
    with pytest.raises(ValueError, match="local_rank"):
        _ = DistributedContext(rank=0, world_size=1, local_rank=-1)


def test_717m_multi_gpu_specs_split_grad_accum_and_compile_cache_keys() -> None:
    """Multi-GPU 717M specs divide grad accumulation across ranks and key compile caches per rank shape."""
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

    k1 = spec_compile_workload_tag(spec_1)
    k4 = spec_compile_workload_tag(spec_4)
    k4_fp8 = spec_compile_workload_tag(spec_4_fp8)
    assert k1 != k4
    assert k4 != k4_fp8


def test_717m_only_long_extension_promotes_max_seq_len() -> None:
    arch, sched = resolve_717m_preset("717m_7b")
    spec_main = make_717m_phase_spec(
        arch, sched, run_name="r_main", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="main"
    )
    spec_ext = make_717m_phase_spec(
        arch, sched, run_name="r_ext", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="extension"
    )
    spec_le = make_717m_phase_spec(
        arch, sched, run_name="r_le", corpus_subdir="scaling_v5/sota_v5_21b/b01", phase="long_extension"
    )
    assert spec_main.model_cfg["max_seq_len"] == 2048
    assert spec_ext.model_cfg["max_seq_len"] == 2048
    assert spec_le.model_cfg["max_seq_len"] == 8192


def test_coalesced_grad_reducer_multi_bucket_validation() -> None:
    """CoalescedGradAllReducer splits parameters by bucket size, skips single-rank reduction, and rejects tiny buckets."""
    p0 = torch.nn.Parameter(torch.ones(4))
    p1 = torch.nn.Parameter(torch.ones(4))
    p0.grad = torch.ones(4)
    reducer = CoalescedGradAllReducer([p0, p1], torch.device("cpu"), bucket_bytes=16)
    assert reducer.num_buckets == 2
    reducer.allreduce_sum_(DistributedContext())  # world_size=1 no-op
    assert torch.equal(p0.grad, torch.ones(4))
    with pytest.raises(ValueError, match="bucket_bytes"):
        _ = CoalescedGradAllReducer([p0], torch.device("cpu"), bucket_bytes=2)


def _load_resume_latest(run_dir: Path) -> dict[str, object]:
    return cast(
        "dict[str, object]", torch.load(run_dir / "resume_latest.pt", map_location="cpu", weights_only=True)
    )


def _muon_momenta(ckpt: dict[str, object]) -> dict[int, torch.Tensor]:
    opt_state = cast("dict[str, dict[str, object]]", ckpt["optimizer_state"])
    muon_state = cast("dict[int, dict[str, torch.Tensor]]", opt_state["muon"]["state"])
    return {idx: st["momentum_buffer"] for idx, st in muon_state.items()}


def _assert_matches_reference_training(ckpt: dict[str, object], ref_ckpt: dict[str, object]) -> None:
    """FP32 multi-rank reduction order perturbs weights (|w| <= 16) by ~5e-4 and momenta by ~5e-7."""
    ref_sd = cast("dict[str, torch.Tensor]", ref_ckpt["model_state"])
    got_sd = cast("dict[str, torch.Tensor]", ckpt["model_state"])
    assert got_sd.keys() == ref_sd.keys()
    for k, ref_t in ref_sd.items():
        assert torch.allclose(got_sd[k], ref_t, atol=5e-4, rtol=2e-3), f"Weight mismatch on {k}"
    ref_mom = _muon_momenta(ref_ckpt)
    got_mom = _muon_momenta(ckpt)
    assert got_mom.keys() == ref_mom.keys()
    for idx, ref_buf in ref_mom.items():
        assert bool(ref_buf.abs().max() > 1e-4), idx
        torch.testing.assert_close(got_mom[idx], ref_buf, rtol=0.0, atol=5e-6, msg=f"Muon momentum {idx}")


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

    # Weights and consolidated Muon momentum after 4 Muon+AdamW steps match the single-rank reference.
    ref_ckpt = _load_resume_latest(out_root / "ref_1rank")
    _assert_matches_reference_training(_load_resume_latest(out_root / "dist_2rank"), ref_ckpt)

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
    _assert_matches_reference_training(_load_resume_latest(out_root / "dist_2to4"), ref_ckpt)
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

    # 4. Completed-segment idempotency under 2 ranks: rerunning rewrites nothing.
    dist_dir = out_root / "dist_2rank"
    before = {p.relative_to(dist_dir): p.read_bytes() for p in dist_dir.rglob("*") if p.is_file()}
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
    assert {p.relative_to(dist_dir): p.read_bytes() for p in dist_dir.rglob("*") if p.is_file()} == before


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
    assert tel["status"] == "completed"
    opt_tel = cast("dict[str, object]", tel["optimization"])
    grad_norms = cast("dict[str, float]", opt_tel["module_grad_norms"])
    assert sorted(grad_norms) == ["body_grad_norm", "embedding_grad_norm", "readout_grad_norm"]
    assert all(v > 0.0 for v in grad_norms.values())
    assert float(str(opt_tel["clipped_grad_step_proxy"])) > 0.0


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


def _run_two_rank_worker(target: Callable[[int, int, str], None], out_dir: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    procs = [ctx.Process(target=target, args=(rank, port, str(out_dir))) for rank in range(2)]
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


def _collectives_worker(rank: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        ctx = DistributedContext(rank=rank, world_size=2, local_rank=rank)
        barrier(ctx)
        seed_all(rank)
        lin = torch.nn.Linear(4, 2)
        broadcast_module_params(lin, ctx)
        torch.save(
            {
                "weight": lin.weight.detach(),
                "bias": lin.bias.detach(),
                "sum": allreduce_sum_tensor_(torch.tensor([rank + 1.0, 10.0 * (rank + 1)]), ctx),
                "any_one": allreduce_any_bool_(torch.tensor(rank == 1), ctx),
                "any_none": allreduce_any_bool_(torch.tensor(False), ctx),  # noqa: FBT003
                "max": torch.tensor(allreduce_max_float(2.5 * rank - 1.0, torch.device("cpu"), ctx)),
            },
            Path(out_dir) / f"collectives{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_collectives_combine_values_across_two_real_ranks(tmp_path: Path) -> None:
    _run_two_rank_worker(_collectives_worker, tmp_path)
    seed_all(0)
    rank0_lin = torch.nn.Linear(4, 2)
    for rank in range(2):
        got = cast("dict[str, torch.Tensor]", torch.load(tmp_path / f"collectives{rank}.pt", weights_only=True))
        assert torch.equal(got["weight"], rank0_lin.weight.detach())
        assert torch.equal(got["bias"], rank0_lin.bias.detach())
        assert torch.equal(got["sum"], torch.tensor([3.0, 30.0]))
        assert bool(got["any_one"].item()) is True
        assert bool(got["any_none"].item()) is False
        assert float(got["max"].item()) == pytest.approx(1.5)


@pytest.fixture
def single_rank_gloo(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run a real 1-rank gloo group, so code built for `world_size=2` runs its collectives as identity sums."""
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


@pytest.mark.usefixtures("single_rank_gloo")
def test_coalesced_reducer_round_trips_grads_through_buckets_in_place() -> None:
    """With an identity sum, packing and unpacking every bucket layout must give back each `.grad` exactly."""
    ctx2 = DistributedContext(rank=0, world_size=2, local_rank=0)

    # Single-entry contiguous (in-place), single-entry None, single-entry non-contiguous.
    p0 = torch.nn.Parameter(torch.ones(4))
    p1 = torch.nn.Parameter(torch.ones(4))
    p2 = torch.nn.Parameter(torch.ones(2, 3))
    p0.grad = torch.full((4,), 6.0)
    p1.grad = None
    p2.grad = torch.arange(6, dtype=torch.float32).reshape(3, 2).t()
    assert not p2.grad.is_contiguous()
    grad_ptr = p0.grad.data_ptr()
    CoalescedGradAllReducer([p0, p1, p2], torch.device("cpu"), bucket_bytes=16).allreduce_sum_(ctx2)
    assert p0.grad.data_ptr() == grad_ptr
    assert torch.equal(p0.grad, torch.full((4,), 6.0))
    assert p1.grad is None
    assert torch.equal(p2.grad, torch.arange(6, dtype=torch.float32).reshape(3, 2).t())

    # Multi-entry FP64 bucket with a locally and globally missing gradient.
    d0 = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
    d1 = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
    d0.grad = torch.full((4,), 3.5, dtype=torch.float64)
    d1.grad = None
    d0_ptr = d0.grad.data_ptr()
    CoalescedGradAllReducer([d0, d1], torch.device("cpu"), bucket_bytes=128).allreduce_sum_(ctx2)
    assert d0.grad.data_ptr() == d0_ptr
    assert d0.grad.dtype == torch.float64
    assert torch.equal(d0.grad, torch.full((4,), 3.5, dtype=torch.float64))
    assert d1.grad is None

    # Three multi-entry FP32 buckets (double-buffer slot reuse + non-contiguous unpack).
    mb_params = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(6)]
    for i, p in enumerate(mb_params):
        g = torch.full((2, 2), float(i + 1))
        p.grad = g.t() if i == 1 else g
    mb_reducer = CoalescedGradAllReducer(
        mb_params, torch.device("cpu"), bucket_bytes=32, static_all_present=True
    )
    assert mb_reducer.num_buckets == 3
    mb_reducer.allreduce_sum_(ctx2)
    for i, p in enumerate(mb_params):
        assert p.grad is not None
        assert torch.equal(p.grad, torch.full((2, 2), float(i + 1)))


@pytest.mark.usefixtures("single_rank_gloo")
def test_non_primary_rank_writes_no_artifacts_and_reads_the_primary_result(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)
    ctx_r0 = DistributedContext(rank=0, world_size=2, local_rank=0)
    ctx_r1 = DistributedContext(rank=1, world_size=2, local_rank=0)

    def _spec(run_name: str, *, resume: bool = False) -> ScalingJobSpec:
        return replace(
            _tiny_aro_spec(
                run_name,
                world_size=2,
                target_steps=1,
                segment_steps=1,
                resume_from=f"{run_name}/resume_step_000001.pt" if resume else None,
            ),
            optimizer_mode="adamw",
        )

    res_r0 = run_scaling_segment(
        _spec("inproc_dist2"), data_root=data_root, output_root=out_root, device="cpu", dist_ctx=ctx_r0
    )
    assert res_r0.world_size == 2
    assert res_r0.completed is True

    res_r1_train = run_scaling_segment(
        _spec("inproc_dist2_r1"), data_root=data_root, output_root=out_root, device="cpu", dist_ctx=ctx_r1
    )
    assert res_r1_train.completed is True
    assert not (out_root / "inproc_dist2_r1").exists()

    # On a completed segment the non-primary rank returns the primary's stored result.
    res_r1 = run_scaling_segment(
        _spec("inproc_dist2", resume=True),
        data_root=data_root,
        output_root=out_root,
        device="cpu",
        dist_ctx=ctx_r1,
    )
    assert res_r1 == res_r0

    # A rejected resume on the non-primary rank leaves no failure receipts.
    with pytest.raises(ValueError, match="peak_lr"):
        _ = run_scaling_segment(
            replace(_spec("inproc_dist2", resume=True), peak_lr=5e-3),
            data_root=data_root,
            output_root=out_root,
            device="cpu",
            dist_ctx=ctx_r1,
        )
    run_dir = out_root / "inproc_dist2"
    assert not (run_dir / "failures").exists()
    assert not (run_dir / "failure.json").exists()


@pytest.mark.usefixtures("single_rank_gloo")
def test_zero1_muon_sharder_matches_unsharded_muon_and_round_trips_state() -> None:
    from aro.nn_utils import HybridMuonAdamW  # noqa: PLC0415

    m_params = [torch.nn.Parameter(torch.ones(4, 4)) for _ in range(4)]
    assert assign_muon_param_owners(m_params, 1) == [0, 0, 0, 0]
    assert sorted(assign_muon_param_owners(m_params, 2)) == [0, 0, 1, 1]
    ref_params = [torch.nn.Parameter(torch.ones(4, 4)) for _ in range(4)]
    gen = torch.Generator().manual_seed(3)
    for p, ref_p in zip(m_params, ref_params, strict=True):
        p.grad = torch.randn(4, 4, generator=gen)
        ref_p.grad = p.grad.clone()

    opt_z = HybridMuonAdamW([{"params": m_params, "lr": 1e-2, "weight_decay": 0.05}], [])
    ref_opt = HybridMuonAdamW([{"params": ref_params, "lr": 1e-2, "weight_decay": 0.05}], [], batched_muon=True)
    sharder = Zero1MuonSharder(opt_z, DistributedContext(rank=0, world_size=1, local_rank=0), torch.device("cpu"))
    empty = sharder.consolidate_optimizer_state_dict()
    assert empty is not None
    assert cast("dict[str, dict[str, object]]", empty)["muon"]["state"] == {}
    _ = opt_z.step()
    sharder.all_gather_deltas_()
    sharder.apply_gathered_deltas_()
    _ = ref_opt.step()
    for p, ref_p in zip(m_params, ref_params, strict=True):
        assert not torch.equal(p, torch.ones(4, 4))
        torch.testing.assert_close(p, ref_p, rtol=0.0, atol=1e-7)

    assert ref_opt.muon is not None
    cons = sharder.consolidate_optimizer_state_dict()
    assert cons is not None
    cons_state = cast("dict[int, dict[str, torch.Tensor]]", cast("dict[str, object]", cons["muon"])["state"])
    for idx, ref_p in enumerate(ref_params):
        ref_buf = cast("dict[str, torch.Tensor]", ref_opt.muon.state[ref_p])["momentum_buffer"]
        torch.testing.assert_close(cons_state[idx]["momentum_buffer"], ref_buf, rtol=0.0, atol=0.0)
    opt_z.load_state_dict(sharder.filter_optimizer_state_for_rank(cons))

    # After load_state_dict replaces param_groups dicts, LR updates must still take effect in apply_gathered_deltas_!
    assert opt_z.muon is not None
    opt_z.muon.param_groups[0]["lr"] = 0.0
    before_zero_lr = [p.detach().clone() for p in m_params]
    sharder.apply_gathered_deltas_()
    for p, prev_p in zip(m_params, before_zero_lr, strict=True):
        assert torch.equal(p, prev_p)

    # Parameters without a gradient are neither decayed nor updated.
    opt_z.muon.param_groups[0]["lr"] = 1e-2
    m_params[0].grad = None
    sharder.apply_gathered_deltas_()
    assert torch.equal(m_params[0], before_zero_lr[0])
    for p, prev_p in zip(m_params[1:], before_zero_lr[1:], strict=True):
        assert not torch.equal(p, prev_p)

    with pytest.raises(ValueError, match="active Muon"):
        _ = Zero1MuonSharder(
            HybridMuonAdamW([], [{"params": m_params, "lr": 1e-2}]),
            DistributedContext(rank=0, world_size=1, local_rank=0),
            torch.device("cpu"),
        )


def test_rank_local_microbatches_partition_the_single_rank_batch(tmp_path: Path) -> None:
    """Rank-local strided reads match single-rank reads across multi-read and cross-boundary microbatches."""
    from aro.train.scaling_runner import (  # noqa: PLC0415
        prepare_segment_runtime,
        step_microbatches,
    )

    data_root = tmp_path / "data"
    _ = _make_tiny_sharded_corpus(data_root)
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
    assert torch.equal(full_mbs[1][1], r1_mbs[0][1])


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
    base_dir = out_root / "lineage_base"
    assert fork_res.completed is True
    assert fork_res.world_size == 2
    src_ckpt = cast(
        "dict[str, object]",
        torch.load(base_dir / "resume_step_000002.pt", map_location="cpu", weights_only=True),
    )
    src_state = cast("dict[str, torch.Tensor]", src_ckpt["model_state"])
    for name in ("resume_step_000002.pt", "resume_latest.pt"):
        fork_ckpt = cast(
            "dict[str, object]", torch.load(fork_dir / name, map_location="cpu", weights_only=True)
        )
        assert fork_ckpt["global_step"] == 2
        fork_state = cast("dict[str, torch.Tensor]", fork_ckpt["model_state"])
        assert fork_state.keys() == src_state.keys()
        for k, src_t in src_state.items():
            assert torch.equal(fork_state[k], src_t), f"{name}: {k}"
    base_result = cast(
        "dict[str, object]", json.loads((base_dir / "segment_result.json").read_text(encoding="utf-8"))
    )
    fork_result = cast(
        "dict[str, object]", json.loads((fork_dir / "segment_result.json").read_text(encoding="utf-8"))
    )
    assert fork_result["run_name"] == "lineage_fork"
    assert (fork_result["end_step"], fork_result["completed"], fork_result["world_size"]) == (2, True, 2)
    assert fork_result["final_dev_nll"] == base_result["final_dev_nll"]
    assert fork_res.final_dev_nll == base_result["final_dev_nll"]
    fork_tel = cast("dict[str, object]", json.loads((fork_dir / "telemetry.json").read_text(encoding="utf-8")))
    assert fork_tel["status"] == "completed"


def test_multi_rank_payload_dispatches_through_torchrun_with_virtual_local_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_scaling_segment_payload` dispatches world_size>1 via torchrun with virtual local rank."""
    from aro.train import modal_train as mt  # noqa: PLC0415

    captured_cmd: list[str] = []
    captured_env: dict[str, str] = {}
    captured_spec: dict[str, object] = {}

    def _fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> None:
        assert check is True
        captured_cmd.extend(cmd)
        captured_env.update(env)
        spec_path = Path(cmd[cmd.index("--spec") + 1])
        captured_spec.update(cast("dict[str, object]", json.loads(spec_path.read_text(encoding="utf-8"))))
        res_idx = cmd.index("--result-out") + 1
        _ = Path(cmd[res_idx]).write_text(json.dumps({"world_size": 4, "completed": True}), encoding="utf-8")

    monkeypatch.setattr("aro.train.modal_train.subprocess.run", _fake_run)
    spec = _tiny_aro_spec("modal_dispatch", world_size=4, target_steps=2, segment_steps=2)
    out = mt.run_scaling_segment_payload(
        spec.to_payload(),
        data_root=str(tmp_path / "data"),
        output_root=str(tmp_path / "runs"),
        device="cuda:0",
    )
    assert out == {"world_size": 4, "completed": True}
    assert captured_cmd[0] == "torchrun"
    assert "--virtual-local-rank" in captured_cmd
    assert "--nproc-per-node=4" in captured_cmd
    module_idx = captured_cmd.index("-m") + 1
    assert captured_cmd[module_idx] == "aro.train.distributed_worker"
    assert captured_cmd[captured_cmd.index("--device-type") + 1] == "cuda"
    assert captured_cmd[captured_cmd.index("--data-root") + 1] == str(tmp_path / "data")
    assert captured_cmd[captured_cmd.index("--output-root") + 1] == str(tmp_path / "runs")
    assert captured_spec == json.loads(json.dumps(spec.to_payload()))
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
        reducer.allreduce_sum_(ctx)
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


def test_two_rank_asymmetric_missing_grads_sum_to_the_present_grads(tmp_path: Path) -> None:
    """Real 2-rank sums treat a gradient missing on one rank as zero (singleton, packed, globally unused)."""
    _run_two_rank_worker(_asymmetric_grad_worker, tmp_path)
    expected = {
        "single": torch.full((8,), 2.5),
        "zero": torch.zeros(8),
        "packed_a": torch.zeros(2, 2),
        "packed_b": torch.arange(4, dtype=torch.float32).reshape(2, 2).t() + 1.0,
    }
    for rank in range(2):
        got = cast("dict[str, torch.Tensor]", torch.load(tmp_path / f"rank{rank}.pt", weights_only=True))
        for key, want in expected.items():
            assert torch.equal(got[key], want), f"rank {rank} {key}"


def test_constant_lr_plateaus_include_the_post_cooldown_floor() -> None:
    """Post-cooldown constant-LR plateau enables optimizer CUDA Graph replay."""
    sched = WsdSchedule(peak_lr=3e-3, min_lr=3e-4, warmup_steps=2, cooldown_start_step=4, cooldown_steps=2)
    assert [is_wsd_constant_lr_step(s, sched) for s in range(8)] == [
        False, False, True, True, False, False, True, True
    ]


def test_resume_rebuilds_missing_or_corrupt_artifacts_and_rejects_incompatible_schedules(tmp_path: Path) -> None:
    """Missing milestones and corrupt checkpoints recover on resume; rejected resumes keep completed telemetry."""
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


def test_standalone_adamw_applies_adamw_lr_scale(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out_root = tmp_path / "runs"
    _ = _make_tiny_sharded_corpus(data_root)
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


def test_717m_eight_gpu_schedules_divide_exposure_into_whole_steps() -> None:
    """8-GPU schedules (500-update sweep & smoke long_ext) keep exposure in whole steps; odd warmups are rejected.

    At 131,072 global tokens each step reads 2 reader updates. Warmup is the schedule's warmup capped at
    20% of the run's updates, and evaluation runs every largest even update count <= a quarter of the run.
    """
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
    assert (sw8.world_size, sw8.grad_accum_steps, sw8.microbatch_size, sw8.seq_len) == (8, 8, 32, 512)
    # 500 updates = 250 steps; warmup min(1000, 500 // 5 = 100) updates = 50 steps;
    # eval every min(1000, 500 // 4 rounded down to even = 124) updates = 62 steps.
    assert (sw8.target_steps, sw8.warmup_steps, sw8.eval_every) == (250, 50, 62)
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
    # Smoke: 40 main + 16 ext + 4 long_ext updates = 20 + 8 + 2 steps; the parent is the extension end (28).
    # Over 60 updates: warmup min(4, 60 // 5 = 12) = 4 updates = 2 steps; eval min(20, 60 // 4 -> 14) = 7 steps.
    assert smoke_le8.world_size == 8
    assert (smoke_le8.target_steps, smoke_le8.expected_parent_step) == (30, 28)
    assert (smoke_le8.warmup_steps, smoke_le8.eval_every) == (2, 7)
    assert smoke_le8.expected_parent_phase == "extension"
    assert smoke_le8.seq_len == 8192
    # 106 updates: warmup min(1000, 106 // 5 = 21) is odd, so it cannot split into 2-update steps.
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
