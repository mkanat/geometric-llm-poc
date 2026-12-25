"""Multi-rank post-training worker parity, CPU chain, sharded eval, and lineage tests."""

from __future__ import annotations

import json
import multiprocessing
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import pytest
import torch
import torch.distributed as dist

from aro.data.scaling_corpus import sha256_file
from aro.models.aro_lm import AROLMConfig
from aro.train.distributed import CoalescedGradAllReducer, DistributedContext

if TYPE_CHECKING:
    from collections.abc import Callable

    from aro.train.posttrain_losses import LossTerms


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(cast("tuple[str, int]", s.getsockname())[1])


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

    from aro.data.chat_format import EOD_ID, V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_config import load_data_config  # noqa: PLC0415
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
    data_cfg = load_data_config(Path(__file__).resolve().parent.parent / "configs" / "posttrain" / "data.json")
    _man, _rec = build_posttrain_release(
        data_cfg=data_cfg,
        build_id="chain01",
        pref_pairs=16,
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
            "batch_positions": 2048,
            "calibrate_steps": 1,
            "peak_lr": 1e-3,
            "sft_fp8": "off",
            "attempt_relpath": "att_cal",
            "calibration_receipt_relpath": "posttrain/chain_camp/calibration_receipt.json",
            "enforce_c8_contract": False,
            "allow_fixture": True,
        },
        "cal",
    )
    assert cal_res["promoted"] is False
    assert float(str(cal_res["short_sft_pos_per_s"])) > 0.0
    assert float(str(cal_res["eval_tok_per_s"])) > 0.0
    assert (data_r / "posttrain" / "chain_camp" / "calibration_receipt.json").is_file()

    cal_sft_only = _run_stage_cli(
        {
            "stage": "calibrate",
            "calibrate_for": "sft",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": base_sha,
            "build_relpath": build_rel,
            "tokenizer_path": str(tok_path),
            "batch_positions": 2048,
            "calibrate_steps": 1,
            "peak_lr": 1e-3,
            "sft_fp8": "off",
            "attempt_relpath": "att_cal_sft",
            "enforce_c8_contract": False,
            "allow_fixture": True,
        },
        "cal_sft",
    )
    assert "rl_action_tok_per_s" not in cal_sft_only
    assert float(str(cal_sft_only["short_sft_pos_per_s"])) > 0.0

    sft_res = _run_stage_cli(
        {
            "stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": base_sha,
            "build_relpath": build_rel,
            "tokenizer_path": str(tok_path),
            "batch_positions": 2048,
            "total_steps": 2,
            "peak_lr": 1e-3,
            "sft_fp8": "off",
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
    assert "scheduled_prefix_stats" in sft_res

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
    from aro.data.scaling_corpus import token_id_byte_table  # noqa: PLC0415
    from aro.train.posttrain_sandbox import (  # noqa: PLC0415
        SandboxInfraError,
        SandboxRawResult,
        SubprocessSandboxBackend,
    )

    bt = token_id_byte_table(tok)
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
    assert {"chat_broad", "code_broad"} <= {c.domain for c in dev_panel.cases}
    # Verify `_verify_eval_case` grades passing `chat_broad` and `code_broad` tasks cleanly.
    cb_case = next(c for c in dev_panel.cases if c.domain == "chat_broad")
    cb_task = dev_tasks[cb_case.case_id]
    assert cb_task.reference_conversation is not None
    cb_gold = cb_task.reference_conversation.turns[-1].content
    cb_ids = (*tok.encode(cb_gold, add_special_tokens=False).ids, IM_END_ID)
    cb_verdict = posttrain_worker._verify_eval_case(  # pyright: ignore[reportPrivateUsage]
        cb_case, cb_ids, task_map=dev_tasks, chat_constraints=dev_chat, bt=bt, sandbox_backend=sb
    )
    assert cb_verdict.passed is True
    assert cb_verdict.valid_stop is True
    assert len(dev_chat) == 2
    # Round 5 P1-1 & P1-2: locked panel generates 2*N grounding cases (N independent twin groups) and NEVER fabricates synthetic raw text!
    assert len({c.group_id for c in locked_panel.cases if c.domain == "grounding"}) == 2
    assert sum(1 for c in locked_panel.cases if c.domain == "grounding") == 4
    assert len(locked_panel.raw_windows) == 0
    assert len(dev_panel.raw_windows) >= 2
    assert set(dev_tasks).isdisjoint(set(locked_tasks))
    assert all(c.prompt_ids[0] == EOD_ID for c in dev_panel.cases)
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
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n\n- a\n- b", "SUMMARY-1", "deprecated") == (True, None)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._verify_chat_constraints("SUMMARY-1\n- a\n\n- b", "SUMMARY-1", "deprecated")[0] is False  # pyright: ignore[reportPrivateUsage]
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
    assert "domain_diagnostics" in eval_res
    assert "promotion" in eval_res
    diag = cast("dict[str, object]", eval_res["domain_diagnostics"])
    assert {"math", "grounding", "tools", "chat_broad", "code_broad"} <= set(diag)
    assert eval_res["baseline_cache_hit"] is False
    rep_domains = cast("dict[str, object]", cast("dict[str, object]", eval_res["report"])["domains"])
    assert {"chat", "code", "chat_broad", "code_broad", "python_tool"} <= set(rep_domains)
    # Second eval against the same baseline + frozen panel reuses the cached baseline report!
    eval_res_cached = _run_stage_cli(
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
            "attempt_relpath": "att_eval_cached",
            "enforce_c8_contract": False,
        },
        "eval_cached",
    )
    assert eval_res_cached["baseline_cache_hit"] is True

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

    # 3. Extended 8K RL v4 pilot-calibrated task batching (4 py_tool, 4 math_word, 3 grd, 2 math, 1 code, 1 chat, 1 wh)!
    from aro.train.posttrain_rollouts import shard_global_minibatches  # noqa: PLC0415

    assert posttrain_worker.RL_RECIPE_VERSION == "v4"
    rl_strata: dict[str, str] = {}
    rl_tasks, _rl_worlds = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
        tok,
        seed=42,
        batch_idx=0,
        prompts_per_batch=16,
        grounded_budget=256,
        max_new_tokens=512,
        model_max_seq_len=8192,
        strata_out=rl_strata,
    )
    strata_counts: dict[str, int] = {}
    for t in rl_tasks:
        st = rl_strata[t.task_id]
        strata_counts[st] = strata_counts.get(st, 0) + 1
    assert strata_counts == {
        "python_tool": 4,
        "math_word": 4,
        "grounded_answerable": 3,
        "math_arithmetic": 2,
        "code_basic": 1,
        "chat_broad": 1,
        "warehouse": 1,
    }
    py_tool_tasks = [t for t in rl_tasks if t.private_key.get("tool_kind") == "python_repl"]
    assert len(py_tool_tasks) == 4
    rl_wh = [t for t in rl_tasks if t.domain == "tools" and t.private_key.get("tool_kind") != "python_repl"]
    assert len(rl_wh) == 1
    assert all(t.max_new_tokens >= 256 for t in rl_wh)
    # 4 consecutive 4-prompt batches reproduce the exact same 16-slot stratum cycle!
    chunked_strata: list[str] = []
    for sub_b in range(4):
        sub_strata: dict[str, str] = {}
        sub_tasks, _ = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
            tok,
            seed=42,
            batch_idx=sub_b,
            prompts_per_batch=4,
            grounded_budget=256,
            max_new_tokens=512,
            model_max_seq_len=8192,
            strata_out=sub_strata,
        )
        chunked_strata.extend(sub_strata[t.task_id] for t in sub_tasks)
    assert chunked_strata == [rl_strata[t.task_id] for t in rl_tasks]
    # Sharding balances 16 prompts cleanly across 4 ranks (2 per minibatch per rank).
    for r_i in range(4):
        mb1_r, mb2_r = shard_global_minibatches(rl_tasks, world_size=4, rank=r_i)
        assert len(mb1_r) == 2
        assert len(mb2_r) == 2
    # Score `chat_broad` and `python_repl` tasks cleanly via shared `score_task_ids` (proving RL/eval parity!).
    from aro.data.chat_format import (  # noqa: PLC0415
        IM_END_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        ToolCall,
        canonical_json,
        encode_literal,
    )
    from aro.data.scaling_corpus import token_id_byte_table  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    bt_local = token_id_byte_table(tok)
    sb_local = SubprocessSandboxBackend()
    chat_t0 = next(t for t in rl_tasks if t.domain == "chat")
    assert chat_t0.reference_conversation is not None
    chat_gold_ids = (*encode_literal(tok, chat_t0.reference_conversation.turns[-1].content), IM_END_ID)
    assert posttrain_worker.score_task_ids(
        chat_t0, chat_gold_ids, None, byte_table=bt_local, sandbox_backend=sb_local
    ) == (1.0, None)
    bad_chat_ids = (*encode_literal(tok, "wrong"), IM_END_ID)
    bad_rew, bad_err = posttrain_worker.score_task_ids(
        chat_t0, bad_chat_ids, None, byte_table=bt_local, sandbox_backend=sb_local
    )
    assert bad_rew == pytest.approx(0.0)
    assert bad_err is not None
    py_t0 = py_tool_tasks[0]
    py_ans = str(py_t0.private_key["expected_answer"])
    good_py_ids = (*encode_literal(tok, f"\\boxed{{{py_ans}}}"), IM_END_ID)
    assert posttrain_worker.score_task_ids(py_t0, good_py_ids, None, byte_table=bt_local, sandbox_backend=sb_local) == (
        1.0,
        None,
    )
    call_wire = canonical_json(ToolCall(id="c1", name="run_python", arguments={"code": "print(1)"}).to_wire_dict())
    unfinished_py_ids = (TOOL_CALL_OPEN_ID, *encode_literal(tok, call_wire), TOOL_CALL_CLOSE_ID, IM_END_ID)
    assert posttrain_worker.score_task_ids(
        py_t0, unfinished_py_ids, None, byte_table=bt_local, sandbox_backend=sb_local
    ) == (0.0, "unfinished_python_tool_call")
    # Across 12 batches (12 warehouse + 12 answerable grounded slots), 8K cycles all warehouse turns and all answerable variants/budgets!
    wh_turns_seen: list[int] = []
    variants_by_budget: dict[str, dict[str, int]] = {"256": {}, "4096": {}, "7168": {}}
    for b_i in range(12):
        bt_tasks, bt_worlds = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
            tok, seed=42, batch_idx=b_i, prompts_per_batch=16, grounded_budget=256, max_new_tokens=512, model_max_seq_len=8192
        )
        wh_turns_seen.extend(w.max_turns for w in bt_worlds.values())
        for t_g in bt_tasks:
            if t_g.domain == "grounded":
                assert bool(t_g.private_key["insufficient"]) is False
                var_s = str(t_g.private_key["variant"])
                for b_tag, bucket_counts in variants_by_budget.items():
                    if f"_{b_tag}_" in t_g.task_id:
                        bucket_counts[var_s] = bucket_counts.get(var_s, 0) + 1
    assert sorted(wh_turns_seen[:4]) == [4, 4, 6, 8]
    for b_tag, counts in variants_by_budget.items():
        assert set(counts) == {"normal", "swapped", "reordered"}, b_tag
        assert counts["normal"] == counts["swapped"] == counts["reordered"], (b_tag, counts)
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
    assert len(cast("list[object]", merged_rep["cases"])) == 18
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
    assert posttrain_worker._deadline_unix_from_payload({"stop_deadline_unix": 1234.5}) == pytest.approx(1234.5)  # pyright: ignore[reportPrivateUsage]
    assert posttrain_worker._deadline_unix_from_payload({}) is None  # pyright: ignore[reportPrivateUsage]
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
    bdir = tmp_path / "b_build"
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
        is_fixture=False,
    )
    with pytest.raises(ValueError, match="checkpoint"):
        _ = posttrain_worker._validate_parent_and_build(  # pyright: ignore[reportPrivateUsage]
            {"enforce_c8_contract": False, "build_relpath": str(bdir)},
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
        tool_failed=True,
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


def test_codex_sft_v2_worker_p1_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914, PLR0915
    """Codex SFT v2 P1 #3, #6, #8, #9: worker scored-token guard, sidecar, unique broad code panel, and exact calibration probes."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import V5_SPECIAL_TOKENS, ChatConversation, ChatTurn  # noqa: PLC0415
    from aro.data.posttrain_data import (  # noqa: PLC0415
        PostTrainBuildRecipe,
        PostTrainRow,
        build_shards,
    )
    from aro.data.posttrain_sources import PreferencePair  # noqa: PLC0415
    from aro.data.posttrain_tasks import task_prompt_fingerprint  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.train_lm import save_model_checkpoint  # noqa: PLC0415

    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        ["system user assistant def solve(x): return x + 1 Compute value explain step by step carefully ok"],
        trainer=BpeTrainer(
            vocab_size=384,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    tok_sha = sha256_file(tok_path)

    # 1. P1 #8: Dev (32) and Locked (128) `code_broad` eval panels have 100% unique prompts and groups!
    panel_specs: tuple[tuple[Literal["dev", "locked"], int], ...] = (("dev", 32), ("locked", 128))
    for p_kind, n_cases in panel_specs:
        panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
            tok,
            panel_id=f"bc_{p_kind}",
            panel_kind=p_kind,
            cases_per_domain=n_cases,
            seed=42,
            max_new_tokens=16,
            grounded_budget=256,
            model_max_seq_len=2048,
        )
        bc_cases = [c for c in panel.cases if c.domain == "code_broad"]
        assert len(bc_cases) == n_cases
        assert len({c.group_id for c in bc_cases}) == n_cases
        assert len({task_prompt_fingerprint(tasks[c.case_id]) for c in bc_cases}) == n_cases

    # 2. Build a small non-fixture release with SFT + preference pairs to verify P1 #3, #6, and #9 in worker.
    bdir = tmp_path / "pt_nonfix"
    rows = [
        PostTrainRow(
            f"r{i}",
            f"g{i}",
            "chat",
            "upstream",
            ChatConversation((ChatTurn("user", f"Question {i}"), ChatTurn("assistant", f"Answer {i} ok ok"))),
        )
        for i in range(16)
    ]
    pairs: list[PreferencePair] = []
    for i in range(8):
        pt = (ChatTurn("user", f"Pref prompt {i}"),)
        ct = ChatTurn("assistant", f"Good answer {i} step by step")
        rt = ChatTurn("assistant", f"Bad {i}")
        pairs.append(
            PreferencePair(
                f"p{i}",
                "upstream",
                pt,
                ct,
                rt,
                ChatConversation((*pt, ct)),
                ChatConversation((*pt, rt)),
            )
        )
    man_nonfix = build_shards(
        rows,
        PostTrainBuildRecipe("pt_nonfix", buckets=(64,), batch_positions=64, min_utilization=0.3),
        tok,
        bdir,
        pairs=pairs,
        pref_slot_len=64,
        tokenizer_sha256=tok_sha,
        is_fixture=False,
    )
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
    m = AROLanguageModel(cfg)
    ckpt_p = tmp_path / "base.pt"
    save_model_checkpoint(
        ckpt_p,
        m,
        model_kind="aro",
        precision="fp32",
        training_seq_len=64,
        summary={"tokenizer_hash": tok_sha, "corpus_manifest_hash": "a" * 64},
    )
    ckpt_sha = sha256_file(ckpt_p)

    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")

    # P1 #3: Undertrained SFT target on non-fixture build raises `ValueError`!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="SFT undertrained scored-token target"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "sft",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "build_relpath": str(bdir),
                "tokenizer_path": str(tok_path),
                "attempt_relpath": "att_sft_under",
                "total_steps": 1,
                "batch_positions": 64,
                "sft_scored_tokens": 999_999,
                "peak_lr": 1e-4,
                "enforce_c8_contract": False,
                "allow_fixture": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    # P1 #3 + #6: Met SFT target succeeds and writes low-RAM `<resume_stem>.meta.json` sidecar!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, sft_ok = posttrain_worker.run_worker_payload(
        {
            "stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_sft_ok",
            "total_steps": 1,
            "batch_positions": 64,
            "sft_scored_tokens": 1,
            "peak_lr": 1e-4,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    bound_p = Path(str(sft_ok["last_boundary_path"]))
    sidecar_p = bound_p.with_suffix(".meta.json")
    assert sidecar_p.is_file()
    sc_data = cast("dict[str, object]", json.loads(sidecar_p.read_text(encoding="utf-8")))
    assert sc_data["resume_sha256"] == sha256_file(bound_p)
    assert sc_data["infer_checkpoint"] == Path(str(sft_ok["checkpoint"])).name
    assert sc_data["infer_sha256"] == str(sft_ok["checkpoint_sha256"])
    assert "infer_filename" not in sc_data
    assert "scored_tokens" not in sc_data
    assert "steps_completed" not in sc_data
    sc_snap = cast("dict[str, object]", sc_data["snapshot"])
    assert int(str(sc_snap["scored_tokens"])) == int(str(sft_ok["scored_tokens"]))
    assert int(str(sc_snap["step"])) == 1

    # P1 #9: `calibrate_for="sft"` runs ONLY SFT probe (NO eval, NO rl, NO pref) and records full workload + parent identity!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, cal_sft = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "calibrate_for": "sft",
            "sft_fp8": "off",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_sft",
            "calibration_receipt_relpath": "posttrain/cal_sft/calibration_receipt.json",
            "lineage_sha256": "c" * 64,
            "peak_lr": 1e-4,
            "total_steps": 2,
            "sft_scored_tokens": 999_999,
            "calibrate_steps": 1,
            "calibrate_timed_iters": 1,
            "batch_positions": 64,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert cal_sft["probes_executed"] == ["sft"]
    assert cal_sft["parent_sha256"] == ckpt_sha
    assert cal_sft["build_id"] == "pt_nonfix"
    assert cal_sft["world_size"] == 1
    assert cal_sft["batch_positions"] == 64
    assert cal_sft["sft_fp8"] == "off"
    assert cal_sft["max_seq_len"] == 64
    assert cal_sft["lineage_sha256"] == "c" * 64
    assert "short_sft_pos_per_s" in cal_sft
    assert "eval_tok_per_s" not in cal_sft
    assert "rl_action_tok_per_s" not in cal_sft
    assert "pref_pos_per_s" not in cal_sft

    # P1 #9: `calibrate_for="pref"` runs real preference microbatch timing, and `pref_pairs=0` skips pref probe!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, cal_pref = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "calibrate_for": "pref",
            "pref_mode": "simpo",
            "sft_fp8": "off",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_pref",
            "calibration_receipt_relpath": "posttrain/cal_pref/calibration_receipt.json",
            "peak_lr": 1e-4,
            "total_steps": 2,
            "calibrate_timed_iters": 1,
            "batch_positions": 64,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert cal_pref["probes_executed"] == ["pref"]
    assert cal_pref["build_id"] == "pt_nonfix"
    assert cal_pref["world_size"] == 1
    assert cal_pref["batch_positions"] == 64
    assert float(str(cal_pref["pref_pos_per_s"])) > 0.0
    assert "short_sft_pos_per_s" not in cal_pref
    assert "eval_tok_per_s" not in cal_pref

    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="No executable calibration probes"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "calibrate",
                "calibrate_for": "pref",
                "pref_mode": "simpo",
                "pref_pairs": 0,
                "sft_fp8": "off",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "build_relpath": str(bdir),
                "tokenizer_path": str(tok_path),
                "attempt_relpath": "att_cal_pref_zero",
                "calibration_receipt_relpath": "posttrain/cal_pref_zero/calibration_receipt.json",
                "peak_lr": 1e-4,
                "total_steps": 2,
                "calibrate_timed_iters": 1,
                "batch_positions": 64,
                "enforce_c8_contract": False,
                "allow_fixture": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    # Round-3: Intermediate `save_every=1` boundaries ALL get `.meta.json` and `latest_boundary.json` SHAs
    # and are read by `LocalVolumeProbe` WITHOUT invoking `torch.load`!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, sft_mid = posttrain_worker.run_worker_payload(
        {
            "stage": "sft",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_sft_save_every",
            "total_steps": 2,
            "save_every": 1,
            "batch_positions": 64,
            "peak_lr": 1e-4,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert sft_mid["steps_completed"] == 2
    att_se = tmp_path / "att_sft_save_every"
    step1_res = att_se / "resume_step_000001.pt"
    step2_res = att_se / "resume_step_000002.pt"
    step1_inf = att_se / "checkpoint_step_000001.pt"
    step2_inf = att_se / "checkpoint_step_000002.pt"
    assert step1_res.with_suffix(".meta.json").is_file()
    assert step2_res.with_suffix(".meta.json").is_file()
    lb_raw = cast("dict[str, object]", json.loads((att_se / "latest_boundary.json").read_text(encoding="utf-8")))
    assert lb_raw["resume_sha256"] == sha256_file(step2_res)
    assert lb_raw["infer_sha256"] == sha256_file(step2_inf)

    from tools.modal_posttrain import LocalVolumeProbe  # noqa: PLC0415

    probe_se = LocalVolumeProbe(tmp_path)
    orig_torch_load = torch.load

    def _forbid_load(*_a: object, **_kw: object) -> object:
        raise AssertionError("torch.load must NOT be called for intermediate boundary meta")

    monkeypatch.setattr(torch, "load", _forbid_load)
    m1 = probe_se.read_checkpoint_meta(str(step1_res))
    m2 = probe_se.read_checkpoint_meta(str(step2_res))
    assert m1 is not None
    assert m1["resume_sha256"] == sha256_file(step1_res)
    assert m1["infer_sha256"] == sha256_file(step1_inf)
    assert m2 is not None
    assert m2["resume_sha256"] == sha256_file(step2_res)
    assert m2["infer_sha256"] == sha256_file(step2_inf)
    monkeypatch.setattr(torch, "load", orig_torch_load)

    # Round-3: Calibration receipt records `"gpu"` and executes real AdamW step during SFT timing!
    assert cal_sft["gpu"] == "H100!"
    step_calls = 0
    orig_step = cast("Callable[[torch.optim.AdamW, object], object]", torch.optim.AdamW.step)

    def _spy_step(self: torch.optim.AdamW, closure: object = None) -> object:
        nonlocal step_calls
        step_calls += 1
        return orig_step(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", _spy_step)
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, cal_gpu_spy = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "gpu": "H200",
            "calibrate_for": "sft",
            "sft_fp8": "off",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_gpu_spy",
            "calibration_receipt_relpath": "posttrain/cal_gpu_spy/calibration_receipt.json",
            "peak_lr": 1e-4,
            "total_steps": 1,
            "calibrate_steps": 1,
            "calibrate_timed_iters": 2,
            "batch_positions": 64,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    monkeypatch.setattr(torch.optim.AdamW, "step", orig_step)
    assert cal_gpu_spy["gpu"] == "H200"
    # Warmup (1) + timed_iters (2) + 3 LR probes (1 step each) = >= 3 optimizer steps in timing alone!
    assert step_calls >= 3

    # Round-3: Seed-42 release rejects seed-43 eval when `not allow_fixture`!
    import hashlib  # noqa: PLC0415

    excl_fps = ["fp_a", "fp_b"]
    excl_sha = hashlib.sha256("\n".join(sorted(excl_fps)).encode("utf-8")).hexdigest()
    _ = (bdir / "eval_exclusions.json").write_text(
        json.dumps({"seed": 42, "fingerprints": excl_fps}), encoding="utf-8"
    )
    man_json = cast("dict[str, object]", json.loads((bdir / "manifest.json").read_text(encoding="utf-8")))
    man_json["exclusion_sha256"] = excl_sha
    _ = (bdir / "manifest.json").write_text(json.dumps(man_json), encoding="utf-8")
    comp_json = cast("dict[str, object]", json.loads((bdir / "COMPLETE.json").read_text(encoding="utf-8")))
    comp_json["manifest_sha256"] = sha256_file(bdir / "manifest.json")
    _ = (bdir / "COMPLETE.json").write_text(json.dumps(comp_json), encoding="utf-8")

    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match=r"eval_exclusions\.json seed 42 != requested eval seed 43"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "seed": 43,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "build_relpath": str(bdir),
                "tokenizer_path": str(tok_path),
                "attempt_relpath": "att_eval_seed43",
                "eval_cases_per_domain": 1,
                "eval_max_new_tokens": 4,
                "enforce_c8_contract": False,
                "allow_fixture": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    # Round-4: Frozen `eval_exclusions.json` with `cases_per_domain=128` rejects non-fixture eval requesting 160!
    _ = (bdir / "eval_exclusions.json").write_text(
        json.dumps({"seed": 42, "cases_per_domain": 128, "fingerprints": excl_fps}), encoding="utf-8"
    )
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(
        ValueError, match=r"eval_exclusions\.json froze 128 cases_per_domain < requested eval cases_per_domain=160"
    ):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "seed": 42,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "build_relpath": str(bdir),
                "tokenizer_path": str(tok_path),
                "attempt_relpath": "att_eval_cases160",
                "eval_cases_per_domain": 160,
                "eval_max_new_tokens": 4,
                "enforce_c8_contract": False,
                "allow_fixture": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    # Round-4: SFT timing matches gradient accumulation (accum_steps=2, timed_iters=4 -> 2 timed opt steps, NOT 4!)
    accum_step_calls = 0

    def _spy_accum_step(self: torch.optim.AdamW, closure: object = None) -> object:
        nonlocal accum_step_calls
        accum_step_calls += 1
        return orig_step(self, closure)

    monkeypatch.setattr(torch.optim.AdamW, "step", _spy_accum_step)
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _ = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "calibrate_for": "sft",
            "sft_fp8": "off",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_accum",
            "calibration_receipt_relpath": "posttrain/cal_accum/calibration_receipt.json",
            "peak_lr": 1e-4,
            "total_steps": 1,
            "calibrate_steps": 1,
            "calibrate_timed_iters": 4,
            "batch_positions": 128,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    monkeypatch.setattr(torch.optim.AdamW, "step", orig_step)
    # 1 warmup + 2 accumulated timing steps (4 microbatches / 2) = 3!
    assert accum_step_calls == 3

    # Round-4: Calibration with injected nonfinite param MUST NOT write `calibration_receipt.json` and marks failed!
    m_nan = AROLanguageModel(cfg)
    with torch.no_grad():
        _ = next(iter(m_nan.parameters())).fill_(float("nan"))
    nan_receipt_rel = "posttrain/cal_nan_fail/calibration_receipt.json"
    cal_nan = posttrain_worker._run_calibrate_stage(  # pyright: ignore[reportPrivateUsage]
        m_nan,
        {
            "stage": "calibrate",
            "calibrate_for": "sft",
            "sft_fp8": "off",
            "calibration_receipt_relpath": nan_receipt_rel,
            "peak_lr": 1e-4,
            "total_steps": 1,
            "calibrate_timed_iters": 1,
            "batch_positions": 64,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        DistributedContext(),
        build_dir=bdir,
        manifest=man_nonfix,
        parent_sha256=ckpt_sha,
        tok_path=tok_path,
        attempt_dir=tmp_path / "att_cal_nan",
        output_root=tmp_path,
        dev=torch.device("cpu"),
    )
    assert cal_nan["stopped_early_reason"] == "calibration_sft_probe_failed"
    assert cal_nan["calibration_failed"] is True
    assert float(str(cal_nan["final_loss"])) == pytest.approx(0.0)
    assert not (tmp_path / nan_receipt_rel).exists()


def test_rl_pilot_stage_and_payload(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-update `rl_pilot` stage collects frozen-policy rollouts, writes per-stratum report, and respects deadlines."""
    import json  # noqa: PLC0415

    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    import tools.modal_posttrain as mpt  # noqa: PLC0415
    from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.data.scaling_corpus import sha256_file  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.train_lm import save_model_checkpoint  # noqa: PLC0415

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
    tok.save(str(tok_path))
    tok_sha = sha256_file(tok_path)

    cfg = AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        spatial_dim=4,
        emergent_frame_dim=4,
        num_channels=4,
        scalar_dim=16,
        n_heads=2,
        n_layers=1,
        max_seq_len=2048,
        eod_token_id=0,
    )
    m = AROLanguageModel(cfg)
    ckpt_p = tmp_path / "base.pt"
    save_model_checkpoint(
        ckpt_p,
        m,
        model_kind="aro",
        precision="fp32",
        training_seq_len=2048,
        summary={"tokenizer_hash": tok_sha, "corpus_manifest_hash": "a" * 64},
    )
    ckpt_sha = sha256_file(ckpt_p)

    # Payload builder smoke check.
    p_payload = mpt.build_rl_pilot_payload(
        parent_checkpoint="ckpt.pt",
        parent_sha256="b" * 64,
        build_id="pt_test",
        run_name="run_test",
        num_rollout_batches=2,
    )
    assert p_payload["stage"] == "rl_pilot"
    assert p_payload["num_rollout_batches"] == 2
    assert p_payload["min_mixed_frac"] == pytest.approx(0.25)

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    ok, res = posttrain_worker.run_worker_payload(
        {
            "stage": "rl_pilot",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_rl_pilot",
            "num_rollout_batches": 1,
            "prompts_per_batch": 2,
            "group_size": 2,
            "max_new_tokens": 8,
            "min_mixed_frac": 0.25,
            "sandbox_backend": "subprocess",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert ok is True
    assert res["stage"] == "rl_pilot"
    assert res["recipe_version"] == "v4"
    assert res["batches_completed"] == 1
    assert res["total_groups"] == 2
    assert isinstance(res["strata"], dict)
    assert set(cast("dict[str, object]", res["strata"]).keys()) == {"code_basic", "chat_broad"}
    rep_file = tmp_path / "att_rl_pilot" / "rl_pilot_report.json"
    assert rep_file.is_file()
    disk_rep = cast("dict[str, object]", json.loads(rep_file.read_text(encoding="utf-8")))
    assert disk_rep["total_groups"] == 2

    # Exercise mixed-group, all-one, success_rate, and gate_passed branches deterministically across threads.
    calls_by_task: dict[str, int] = {}

    def _stub_score(task: object, *_a: object, **_kw: object) -> tuple[float, str | None]:
        tid = str(getattr(task, "task_id", ""))
        n = calls_by_task.get(tid, 0)
        calls_by_task[tid] = n + 1
        if str(getattr(task, "domain", "")) == "chat":
            return (1.0, None)
        return (1.0, None) if n == 0 else (0.0, "wrong_answer")

    monkeypatch.setattr(posttrain_worker, "score_task_ids", _stub_score)
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    ok_m, res_m = posttrain_worker.run_worker_payload(
        {
            "stage": "rl_pilot",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_rl_pilot_mixed",
            "num_rollout_batches": 1,
            "prompts_per_batch": 2,
            "group_size": 2,
            "max_new_tokens": 8,
            "min_mixed_frac": 0.25,
            "sandbox_backend": "subprocess",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert ok_m is True
    assert int(str(res_m["total_mixed"])) >= 1
    assert res_m["gate_passed"] is True
    assert float(str(res_m["mixed_groups_per_usd"])) >= 0.0

    # Exercise immediate deadline truncation cleanly.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    ok_d, res_d = posttrain_worker.run_worker_payload(
        {
            "stage": "rl_pilot",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_rl_pilot_deadline",
            "num_rollout_batches": 1,
            "prompts_per_batch": 2,
            "group_size": 2,
            "max_new_tokens": 8,
            "stop_deadline_unix": 1.0,
            "sandbox_backend": "subprocess",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert ok_d is True
    assert res_d["stopped_early_reason"] == "wall_clock_deadline_reached"
    assert res_d["gate_passed"] is False

    # Missing tokenizer fails fast.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="RL pilot stage requires tokenizer_path"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "rl_pilot",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "attempt_relpath": "att_rl_pilot_notok",
                "enforce_c8_contract": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )


def test_eval_domain_diagnostics_summary() -> None:
    """`_summarize_eval_domain_diagnostics` reports math levels, grounding variants, warehouse chain, and KV/failure counts."""
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_eval import EvalCaseResult, StageEvalReport  # noqa: PLC0415

    cases = (
        EvalCaseResult("math_l1_dev_1", "g_m1", "math", passed=True, score=1.0, valid_stop=True, output_tokens=20),
        EvalCaseResult("math_l2_dev_2", "g_m2", "math", passed=False, score=0.0, valid_stop=True, output_tokens=20, failure_reason="wrong_answer"),
        EvalCaseResult("math_l3_dev_3", "g_m3", "math", passed=False, score=0.0, valid_stop=True, output_tokens=20, failure_reason="wrong_answer"),
        EvalCaseResult("grounded_dev_1_256_normal", "g_g1", "grounding", passed=False, score=0.0, valid_stop=True, output_tokens=30, failure_reason="wrong_grounded_answer"),
        EvalCaseResult("grounded_dev_1_256_swapped", "g_g1", "grounding", passed=False, score=0.0, valid_stop=True, output_tokens=30, failure_reason="wrong_evidence_set"),
        EvalCaseResult("grounded_dev_2_256_missing", "g_g2", "grounding", passed=True, score=1.0, valid_stop=True, output_tokens=12),
        EvalCaseResult("grounded_dev_2_256_reordered", "g_g2", "grounding", passed=True, score=1.0, valid_stop=True, output_tokens=30),
        EvalCaseResult("tool_world_1", "g_t1", "tools", passed=True, score=1.0, valid_stop=True, output_tokens=50),
        EvalCaseResult("tool_world_2", "g_t2", "tools", passed=False, score=0.0, valid_stop=True, output_tokens=50, failure_reason="final_json_mismatch"),
        EvalCaseResult("tool_world_3", "g_t3", "tools", passed=False, score=0.0, valid_stop=True, output_tokens=50, failure_reason="invalid_intermediate_tool_call"),
        EvalCaseResult("tool_world_4", "g_t4", "tools", passed=False, score=0.0, valid_stop=True, output_tokens=50, failure_reason="transition_sequence_mismatch:[]"),
        EvalCaseResult("comp_chat_dev_1", "g_cb1", "chat_broad", passed=False, score=0.0, valid_stop=True, output_tokens=25, failure_reason="blank_line_present"),
        EvalCaseResult("comp_chat_dev_2", "g_cb2", "chat_broad", passed=False, score=0.0, valid_stop=True, output_tokens=25, failure_reason="invalid_kv_Status"),
        EvalCaseResult("comp_chat_dev_3", "g_cb3", "chat_broad", passed=False, score=0.0, valid_stop=True, output_tokens=25, failure_reason="kv_fact_mismatch:Owner:Ada"),
        EvalCaseResult("broad_code_dev_1", "g_codeb1", "code_broad", passed=False, score=0.0, valid_stop=True, output_tokens=40, failure_reason="case_mismatch:2"),
    )
    rep = StageEvalReport(
        stage="sft",
        checkpoint_sha256="a" * 64,
        panel_id="dev",
        panel_sha256="b" * 64,
        panel_kind="dev",
        domains={},
        cases=cases,
    )
    diag = posttrain_worker._summarize_eval_domain_diagnostics(rep)  # pyright: ignore[reportPrivateUsage]

    math_d = cast("dict[str, object]", diag["math"])
    assert math_d["passed"] == 1
    assert math_d["total"] == 3
    assert math_d["all_levels_nonzero"] is False
    by_lvl = cast("dict[str, dict[str, object]]", math_d["by_level"])
    assert by_lvl["math_l1"] == {"passed": 1, "total": 1, "pass_rate": 1.0}
    assert by_lvl["math_l2"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert by_lvl["math_l3"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert math_d["failure_reasons"] == {"wrong_answer": 2}

    all_lvl_rep = StageEvalReport(
        stage="sft",
        checkpoint_sha256="a" * 64,
        panel_id="dev",
        panel_sha256="b" * 64,
        panel_kind="dev",
        domains={},
        cases=(
            EvalCaseResult("math_l1_dev_1", "g_m1", "math", passed=True, score=1.0, valid_stop=True, output_tokens=20),
            EvalCaseResult("math_l2_dev_2", "g_m2", "math", passed=True, score=1.0, valid_stop=True, output_tokens=20),
            EvalCaseResult("math_l3_dev_3", "g_m3", "math", passed=True, score=1.0, valid_stop=True, output_tokens=20),
        ),
    )
    all_lvl_diag = posttrain_worker._summarize_eval_domain_diagnostics(all_lvl_rep)  # pyright: ignore[reportPrivateUsage]
    assert cast("dict[str, object]", all_lvl_diag["math"])["all_levels_nonzero"] is True

    gr_d = cast("dict[str, object]", diag["grounding"])
    assert gr_d["passed"] == 2
    assert gr_d["total"] == 4
    assert gr_d["missing"] == {"passed": 1, "total": 1, "pass_rate": 1.0}
    assert gr_d["answerable"] == {"passed": 1, "total": 3, "pass_rate": pytest.approx(1.0 / 3.0)}
    assert gr_d["answerable_failure_reasons"] == {"wrong_evidence_set": 1, "wrong_grounded_answer": 1}
    by_var = cast("dict[str, dict[str, object]]", gr_d["by_variant"])
    assert by_var["normal"]["pass_rate"] == pytest.approx(0.0)
    assert by_var["swapped"]["pass_rate"] == pytest.approx(0.0)
    assert by_var["missing"]["pass_rate"] == pytest.approx(1.0)
    assert by_var["reordered"]["pass_rate"] == pytest.approx(1.0)

    tools_d = cast("dict[str, object]", diag["tools"])
    assert tools_d["chain_passed"] == 2
    assert tools_d["chain_pass_rate"] == pytest.approx(0.5)
    assert tools_d["json_mismatch_count"] == 1
    assert tools_d["failure_reasons"] == {
        "final_json_mismatch": 1,
        "invalid_intermediate_tool_call": 1,
        "transition_sequence_mismatch:[]": 1,
    }

    cb_d = cast("dict[str, object]", diag["chat_broad"])
    assert cb_d["kv_violation_count"] == 2
    assert cb_d["failure_reasons"] == {
        "blank_line_present": 1,
        "invalid_kv_Status": 1,
        "kv_fact_mismatch:Owner:Ada": 1,
    }
    assert cast("dict[str, object]", diag["code_broad"])["failure_reasons"] == {"case_mismatch:2": 1}


def test_eval_stage_reference_report_path_and_generous_default_budget(  # noqa: PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_run_eval_stage` wires `reference_report_path` cleanly and defaults `eval_max_new_tokens` to 1024 (not 32)."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import IM_END_ID, V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.inference import ActionBatch, StaticInferenceSession  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.train_lm import save_model_checkpoint  # noqa: PLC0415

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
    tok.save(str(tok_path))

    ckpt_p = tmp_path / "parent.pt"
    m = AROLanguageModel(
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
    save_model_checkpoint(ckpt_p, m, model_kind="aro", precision="fp32", training_seq_len=2048, summary={})
    ckpt_sha = sha256_file(ckpt_p)

    seen_budgets: list[int] = []

    def _instant_sample(
        self: StaticInferenceSession,
        prompt_ids: list[list[int]],
        max_new_tokens: int = 1,
        **_kwargs: object,
    ) -> ActionBatch:
        _ = self
        seen_budgets.append(max_new_tokens)
        acts = tuple((IM_END_ID,) for _ in prompt_ids)
        return ActionBatch(
            prompt_ids=tuple(tuple(int(t) for t in p) for p in prompt_ids),
            action_ids=acts,
            behavior_log_probs=tuple((0.0,) for _ in acts),
            stop_reasons=tuple("im_end" for _ in acts),
            group_indices=tuple(range(len(acts))),
        )

    monkeypatch.setattr(StaticInferenceSession, "sample_actions", _instant_sample)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))

    # 1. Omitting `eval_max_new_tokens` uses generous 1024-token default (never truncating to 32!).
    _, out1 = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_default_budget",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert max(seen_budgets) == 1024
    # Omitting reference on SFT eval rejects promotion cleanly (`sft promotion requires reference_report`).
    promo1 = cast("dict[str, object]", out1["promotion"])
    assert out1["promoted"] is False
    assert any("requires reference_report" in str(r) for r in cast("list[object]", promo1["reasons"]))

    # 1b. Passing `reference_checkpoint` evaluates & caches the frozen reference checkpoint and persists `reference_report.json`.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, out_ref_ckpt = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": ckpt_sha,
            "reference_checkpoint": str(ckpt_p),
            "reference_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_ref_ckpt",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    assert out_ref_ckpt["reference_cache_hit"] is True  # shares verified cache with identical baseline ckpt
    assert Path(str(out_ref_ckpt["reference_report_path"])).is_file()
    promo_rc = cast("dict[str, object]", out_ref_ckpt["promotion"])
    assert promo_rc["reference_primary_delta"] is not None
    assert any("did not improve vs reference" in str(r) for r in cast("list[object]", promo_rc["reasons"]))

    # 2. Passing `reference_report_path` compares against that frozen reference report and populates `reference_primary_delta`.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, out2 = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": ckpt_sha,
            "reference_report_path": str(out1["baseline_report_path"]),
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_ref_compare",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    promo2 = cast("dict[str, object]", out2["promotion"])
    assert promo2["reference_primary_delta"] is not None
    assert any("did not improve vs reference" in str(r) for r in cast("list[object]", promo2["reasons"]))

    # 3. Missing `reference_report_path` fails closed with ValueError.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="Missing required reference_report_path"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "eval_cases_per_domain": 1,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "baseline_checkpoint": str(ckpt_p),
                "baseline_sha256": ckpt_sha,
                "reference_report_path": "does_not_exist.json",
                "tokenizer_path": str(tok_path),
                "bootstrap_resamples": 100,
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_ref_missing",
                "enforce_c8_contract": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )


def test_python_tool_failure_diagnostics_surface_exact_step_error(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`python_tool` eval surfaces exact `step_python_tool_turn` errors in `failure_reason` and `domain_diagnostics`."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import (  # noqa: PLC0415
        IM_END_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        V5_SPECIAL_TOKENS,
    )
    from aro.inference import ActionBatch, StaticInferenceSession  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415
    from aro.train.posttrain_eval import EvalCase  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415
    from aro.train.train_lm import save_model_checkpoint  # noqa: PLC0415

    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        ['{"id":"c0","name":"run_python","arguments":{"code":"print(1)"}}', r"\boxed{1}"],
        trainer=BpeTrainer(
            vocab_size=320,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    bt = [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]

    # Direct `_verify_eval_case` unit checks for detailed vs bare tool failure reasons.
    ans_ids = (*tok.encode(r"\boxed{1}", add_special_tokens=False).ids, IM_END_ID)
    v_detail = posttrain_worker._verify_eval_case(  # pyright: ignore[reportPrivateUsage]
        EvalCase("py0", "g0", "python_tool", (0, 4), max_new_tokens=16),
        ans_ids,
        task_map={},
        chat_constraints={},
        bt=bt,
        sandbox_backend=SubprocessSandboxBackend(),
        tool_failed=True,
        tool_failure_reason="reused_call_id",
    )
    assert v_detail.passed is False
    assert v_detail.failure_reason == "invalid_intermediate_tool_call:reused_call_id"

    ckpt_p = tmp_path / "base.pt"
    m = AROLanguageModel(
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
    save_model_checkpoint(ckpt_p, m, model_kind="aro", precision="fp32", training_seq_len=2048, summary={})
    ckpt_sha = sha256_file(ckpt_p)

    # Identify exact `python_tool` prompt prefix for the 1-case dev panel so scripted turns hit only `python_tool`.
    panel, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=128,
        grounded_budget=256,
        model_max_seq_len=2048,
    )
    py_prefix = list(next(c.prompt_ids for c in panel.cases if c.domain == "python_tool"))

    def _py_call(call_id: str, args: dict[str, object]) -> tuple[int, ...]:
        js = json.dumps({"id": call_id, "name": "run_python", "arguments": args})
        return (TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID)

    scenarios: tuple[tuple[str, list[tuple[int, ...]], str], ...] = (
        (
            "reused_id",
            [_py_call("c0", {"code": "print(1)"}), _py_call("c0", {"code": "print(2)"})],
            "invalid_intermediate_tool_call:reused_call_id",
        ),
        (
            "bad_args",
            [_py_call("c0", {"wrong": 1})],
            "invalid_intermediate_tool_call:invalid_python_tool_args",
        ),
        (
            "max_turns",
            [
                _py_call("c0", {"code": "print(1)"}),
                _py_call("c1", {"code": "print(2)"}),
                _py_call("c2", {"code": "print(3)"}),
                _py_call("c3", {"code": "print(4)"}),
            ],
            "invalid_intermediate_tool_call:max_python_tool_turns_exceeded",
        ),
        (
            "missing_call",
            [ans_ids],
            "invalid_intermediate_tool_call:missing_python_tool_call",
        ),
    )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")

    for tag, scripted_turns, expected_reason in scenarios:
        turn_cursor = 0

        def _scripted_sample(
            self: StaticInferenceSession,
            prompt_ids: list[list[int]],
            _seq: list[tuple[int, ...]] = scripted_turns,
            _pfx: list[int] = py_prefix,
            **_kwargs: object,
        ) -> ActionBatch:
            nonlocal turn_cursor
            _ = self
            acts: list[tuple[int, ...]] = []
            for p_row in prompt_ids:
                if [int(t) for t in p_row[: len(_pfx)]] == _pfx and turn_cursor < len(_seq):
                    acts.append(_seq[turn_cursor])
                    turn_cursor += 1
                else:
                    acts.append((IM_END_ID,))
            return ActionBatch(
                prompt_ids=tuple(tuple(int(t) for t in p) for p in prompt_ids),
                action_ids=tuple(acts),
                behavior_log_probs=tuple(tuple(0.0 for _ in a) for a in acts),
                stop_reasons=tuple("im_end" for _ in acts),
                group_indices=tuple(range(len(acts))),
            )

        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        with monkeypatch.context() as mp:
            mp.setattr(StaticInferenceSession, "sample_actions", _scripted_sample)
            _, ev_out = posttrain_worker.run_worker_payload(
                {
                    "stage": "eval",
                    "eval_stage": "sft",
                    "eval_panel": "dev",
                    "eval_cases_per_domain": 1,
                    "eval_max_new_tokens": 128,
                    "parent_checkpoint": str(ckpt_p),
                    "parent_sha256": ckpt_sha,
                    "tokenizer_path": str(tok_path),
                    "bootstrap_resamples": 100,
                    "sandbox_backend": "subprocess",
                    "attempt_relpath": f"att_py_diag_{tag}",
                    "enforce_c8_contract": False,
                },
                data_root=tmp_path,
                output_root=tmp_path,
                device_type="cpu",
            )
        assert turn_cursor == len(scripted_turns)
        rep_cases = cast("list[dict[str, object]]", cast("dict[str, object]", ev_out["report"])["cases"])
        py_case = next(c for c in rep_cases if c["domain"] == "python_tool")
        assert py_case["passed"] is False
        assert py_case["failure_reason"] == expected_reason
        py_diag = cast("dict[str, object]", cast("dict[str, object]", ev_out["domain_diagnostics"])["python_tool"])
        assert py_diag["failure_reasons"] == {expected_reason: 1}


def test_rl_task_batch_python_tool_covers_all_eight_families() -> None:
    """`_make_rl_task_batch` stratifies `python_tool` via `occ` so all 8 families appear uniformly."""
    from collections import Counter  # noqa: PLC0415

    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.train import posttrain_worker  # noqa: PLC0415

    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        ["system user assistant tool run_python Project Aurora DOC-01 SKU-100"],
        trainer=BpeTrainer(
            vocab_size=256,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    fams: Counter[str] = Counter()
    for batch_idx in range(8):
        tasks, _ = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
            tok,
            batch_idx=batch_idx,
            prompts_per_batch=16,
            seed=42,
            grounded_budget=256,
            max_new_tokens=256,
            compute_max_new_tokens=False,
        )
        for t in tasks:
            if t.private_key.get("tool_kind") == "python_repl":
                fams[str(t.private_key["family"])] += 1
    assert len(fams) == 8
    assert all(cnt == 4 for cnt in fams.values())
