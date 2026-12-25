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


def _c8_lineage_only_validator() -> Callable[..., None]:
    """Delegate to real `validate_v5_c8_parent_contract` using canonical 717M geometry so CPU tests exercise lineage."""
    from dataclasses import asdict  # noqa: PLC0415

    from aro.train.posttrain_config import (  # noqa: PLC0415
        EXPECTED_717M_C8_PARAMS,
        validate_v5_c8_parent_contract,
    )
    from aro.train.sota_717m import build_717m_aro_cfg  # noqa: PLC0415

    canon_cfg = asdict(build_717m_aro_cfg("c8"))

    def _validate(  # noqa: PLR0913
        _model_cfg: object,
        *,
        num_params: int,
        expected_max_seq_len: int | None = None,
        parent_summary: object = None,
        expected_corpus_manifest_hash: str | None = None,
        expected_tokenizer_sha256: str | None = None,
        required_milestone: Literal["21b", "long_extension"] | None = None,
    ) -> None:
        _ = num_params
        validate_v5_c8_parent_contract(
            canon_cfg,
            num_params=EXPECTED_717M_C8_PARAMS,
            expected_max_seq_len=expected_max_seq_len,
            parent_summary=cast("dict[str, object] | None", parent_summary),
            expected_corpus_manifest_hash=expected_corpus_manifest_hash,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
            required_milestone=required_milestone,
        )

    return _validate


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


def test_posttrain_worker_end_to_end_cpu_chain(  # noqa: PLR0912, PLR0914, PLR0915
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
    chain_manifest, _rec = build_posttrain_release(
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
    for path in (None, build_rel):
        with pytest.raises(ValueError, match="imported Python test coverage"):
            _ = posttrain_worker._validate_parent_and_build(  # pyright: ignore[reportPrivateUsage]
                {
                    "enforce_c8_contract": False,
                    "allow_fixture": True,
                    "build_relpath": path,
                    "tested_code_config_sha256": data_cfg.canonical_sha256(),
                },
                parent_m,
                {},
                data_r,
            )
    frozen = posttrain_worker._load_build_exclusions(  # pyright: ignore[reportPrivateUsage]
        data_r / build_rel, manifest=chain_manifest, expected_seed=42, min_cases_per_domain=8,
    )
    with pytest.raises(ValueError, match="not frozen"):
        _ = posttrain_worker.targeted_preference_cases(tok, "dev", 42, 8, exclusions=frozenset())
    panel, pref_tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="pref", panel_kind="dev", cases_per_domain=8, seed=42, max_new_tokens=8,
        grounded_budget=256, targeted_preferences=True, preference_exclusions=frozen,
    )
    expected = [c.case_id for c in panel.cases if c.domain == "preference"]
    assert len(expected) == 8
    with monkeypatch.context() as patch:
        from aro.train import posttrain_eval  # noqa: PLC0415

        def _perfect(_model: AROLanguageModel, case: posttrain_eval.EvalCase, _dev: torch.device) -> posttrain_eval.EvalCaseResult:
            return posttrain_eval.EvalCaseResult(case.case_id, case.group_id, case.domain, passed=True, score=1.0, valid_stop=True, output_tokens=1)

        patch.setattr(posttrain_worker, "score_preference_case", _perfect)
        with pytest.raises(ValueError, match="saturated"):
            posttrain_worker._screen_preference_parent(  # pyright: ignore[reportPrivateUsage]
                parent_m, tok, seed=42, count=8, exclusions=frozen, parent_sha=base_sha,
                attempt_dir=tmp_path, ctx=DistributedContext(), dev=torch.device("cpu"),
            )
        receipt = cast("dict[str, object]", json.loads((tmp_path / "preference_parent.json").read_text()))
        assert receipt["passed"] == receipt["eligible"] == 8
        assert receipt["parent_sha256"] == base_sha
        assert [r["case_id"] for r in cast("list[dict[str, str]]", receipt["cases"])] == sorted(expected)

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
    # Second DPO call on the same attempt_dir reuses the cached reference scores without recomputing or rewriting them!
    dpo_caches = list((data_r / "att_pref").glob("dpo_ref_cache_*.json"))
    assert len(dpo_caches) == 1
    dpo_cache_file = dpo_caches[0]
    dpo_cache_bytes = dpo_cache_file.read_bytes()
    dpo_cache_mtime = dpo_cache_file.stat().st_mtime_ns
    from aro.train.posttrain_runner import ReferenceCacheHeader  # noqa: PLC0415

    raw_cache = cast("dict[str, object]", json.loads(dpo_cache_bytes))
    hdr = cast("dict[str, str]", raw_cache["header"])
    header = ReferenceCacheHeader(hdr["sft_sha256"], hdr["tokenizer_sha256"], hdr["pairs_sha256"])
    corrupt_path = tmp_path / "bad_cache.json"
    reversed_scores = {
        key: list(reversed(cast("list[object]", raw_cache[key])))
        for key in ("chosen_sums", "rejected_sums", "chosen_counts", "rejected_counts")
    }
    for change, error in (
        (reversed_scores, "digest"),
        ({"chosen_counts": list[int]()}, "cardinality"),
        ({"header": {**hdr, "reduction": "mean"}}, "reduction"),
        ({"chosen_sums": [float("nan")] * chain_manifest.pref_pairs}, "Nonfinite"),
    ):
        _ = corrupt_path.write_text(json.dumps({**raw_cache, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=error):
            _ = posttrain_worker._load_dpo_cache(  # pyright: ignore[reportPrivateUsage]
                corrupt_path, header, chain_manifest, data_r / build_rel
            )

    def _forbid_ref_recompute(*_a: object, **_kw: object) -> object:
        raise AssertionError("DPO reference score cache should be reused, not recomputed")

    with monkeypatch.context() as mp:
        mp.setattr(posttrain_worker, "build_reference_score_cache", _forbid_ref_recompute)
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
    assert dpo_cache_file.stat().st_mtime_ns == dpo_cache_mtime
    assert dpo_cache_file.read_bytes() == dpo_cache_bytes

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
    generations = {c.group_id: c for c in panel.cases if c.domain == "preference_generation"}
    assert set(generations) == set(expected)
    for rank in (c for c in panel.cases if c.domain == "preference"):
        gen = generations[rank.case_id]
        assert gen.prompt_ids == rank.prompt_ids
        assert gen.max_new_tokens == 8
        assert gen.chosen_ids is None
        assert gen.rejected_ids is None
        for branch, correct in ((rank.chosen_ids, True), (rank.rejected_ids, False)):
            assert branch is not None
            answer = branch[len(rank.prompt_ids):]
            for stopped in (True, False):
                verdict = posttrain_worker._verify_eval_case(  # pyright: ignore[reportPrivateUsage]
                    gen, answer if stopped else answer[:-1],
                    task_map=pref_tasks, chat_constraints={}, bt=bt, sandbox_backend=sb,
                )
                assert verdict.content_passed == correct
                assert verdict.valid_stop == stopped
                assert verdict.passed == (correct and stopped)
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

    # Check both a fresh comparison and a cache hit, including the dev data for independent review.
    for cached in (False, True):
        label = f"eval_pref_{cached}"
        pref_eval = _run_stage_cli({
            "stage": "eval", "eval_stage": "pref",
            "parent_checkpoint": str(pref_res["checkpoint"]),
            "parent_sha256": str(pref_res["checkpoint_sha256"]),
            "baseline_checkpoint": str(ckpt_p), "baseline_sha256": base_sha,
            "tokenizer_path": str(tok_path), "eval_panel": "dev",
            "eval_cases_per_domain": 2, "eval_max_new_tokens": 4, "bootstrap_resamples": 200,
            "sandbox_backend": "subprocess", "attempt_relpath": label,
            "enforce_c8_contract": False,
        }, label)
        assert pref_eval["baseline_cache_hit"] == cached
        folder = Path(str(pref_eval["dev_preference_path"]))
        for role in ("parent", "candidate", "roster"):
            file = folder / f"{role}.jsonl"
            if cached:
                assert file.read_bytes() == (data_r / "eval_pref_False/dev_preference" / file.name).read_bytes()
            evidence = [cast("dict[str, object]", json.loads(line)) for line in file.read_text().splitlines()]
            assert [row["id"] for row in evidence] == expected[:2]
            if role == "roster":
                assert [row["family"] for row in evidence] == ["inline", "lines"]
                assert all("Copy the following notice" in str(row["prompt"]) for row in evidence)
                assert all("private_key" not in row for row in evidence)
            else:
                assert all({"passed", "valid_stop", "chosen_sum", "rejected_sum", "generated"} <= set(row) for row in evidence)
                assert all((row["stop_reason"] == "im_end") == row["valid_stop"] for row in evidence)
                assert all(isinstance(row["tool_calls"], int) for row in evidence)
                assert all(row["checkpoint"] == (base_sha if role == "parent" else pref_res["checkpoint_sha256"]) for row in evidence)
                assert all("raw_output" not in row for row in evidence)
        for key in ("baseline_domain_diagnostics", "domain_diagnostics"):
            stats = cast("dict[str, dict[str, object]]", pref_eval[key])["preference_generation"]
            assert stats["total"] == stats["matched_rankings"] == 2
            assert "ranking_wins_without_generation_pass" in stats

    # A matching panel and checkpoint cannot authenticate changed answer text.
    pref_cache, = (
        p for p in (data_r / "posttrain/eval_cache").glob("*.json")
        if "dev_preference_answers_sha256" in p.read_text()
    )
    original_cache = pref_cache.read_bytes()
    damaged = cast("dict[str, object]", json.loads(original_cache))
    cast("list[dict[str, object]]", damaged["dev_preference_answers"])[0]["content"] = "changed"
    _ = pref_cache.write_text(json.dumps(damaged))
    replay = cast("dict[str, object]", json.loads((tmp_path / "eval_pref_True_spec.json").read_text()))
    replay["attempt_relpath"] = "eval_pref_corrupt"
    try:
        with pytest.raises(ValueError, match="Cached preference answers failed"):
            _ = _run_stage_cli(replay, "eval_pref_corrupt")
        assert not (data_r / "eval_pref_corrupt/dev_preference/parent.jsonl").exists()
    finally:
        _ = pref_cache.write_bytes(original_cache)

    # Focused 1-run pass/fail integration check for multi-turn warehouse tools AND `chat` domain constraints!
    from aro.data.chat_format import TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID  # noqa: PLC0415
    from aro.inference import ActionBatch, StaticInferenceSession  # noqa: PLC0415

    dev_p_e, _, dev_worlds_e, dev_chat_e = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev", panel_kind="dev", cases_per_domain=4, seed=42, max_new_tokens=512, grounded_budget=256
    )
    tool_cases_e = [c for c in dev_p_e.cases if c.domain == "tools"]
    pass_tool_case, fail_tool_case = tool_cases_e[0], tool_cases_e[1]
    pass_w = dev_worlds_e[pass_tool_case.case_id]
    fail_w = dev_worlds_e[fail_tool_case.case_id]

    def _tool_call_turn(call_id: str, name: str, arguments: dict[str, object]) -> tuple[int, ...]:
        js = json.dumps({"id": call_id, "name": name, "arguments": arguments})
        return (TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID)

    tool_script_by_prefix: list[tuple[tuple[int, ...], list[tuple[int, ...]]]] = [
        (
            pass_tool_case.prompt_ids,
            [
                _tool_call_turn("c0", "lookup_inventory", {"sku": pass_w.sku}),
                _tool_call_turn("c1", "check_warehouse", {"warehouse": pass_w.primary_warehouse}),
                _tool_call_turn("c2", "check_warehouse", {"warehouse": pass_w.backup_warehouse}),
                _tool_call_turn("c3", "quote_shipment", {"warehouse": pass_w.backup_warehouse, "quantity": pass_w.quantity}),
                (
                    *tok.encode(
                        json.dumps(
                            {
                                "total_cost": pass_w.expected_final_total,
                                "within_budget": pass_w.within_budget,
                                "warehouse": pass_w.backup_warehouse,
                            }
                        ),
                        add_special_tokens=False,
                    ).ids,
                    IM_END_ID,
                ),
            ],
        ),
        (
            fail_tool_case.prompt_ids,
            [_tool_call_turn("c0", "lookup_inventory", {"sku": fail_w.sku, "extra": 1})],
        ),
    ]
    tool_cursors = [0, 0]

    chat_cases_e = [c for c in dev_p_e.cases if c.domain == "chat"]
    chat_outputs_by_prompt: dict[tuple[int, ...], tuple[int, ...]] = {}
    chat_expected_pass: dict[str, bool] = {}
    for c_idx, c_case in enumerate(chat_cases_e):
        req_tag, forb_word = dev_chat_e[c_case.case_id]
        if c_idx == 0:
            # Valid: required header, optional blank line, two non-empty `- ` bullets, trailing newline.
            txt, exp_ok = f"{req_tag}\n\n- first item\n- second item\n", True
        elif c_idx == 1:
            txt, exp_ok = f"{req_tag}\n- {forb_word}\n- second item", False
        elif c_idx == 2:
            txt, exp_ok = f"{req_tag}\n- a\n- b\nextra trailing prose", False
        else:
            txt, exp_ok = f"{req_tag}\n- \n- second item", False
        chat_outputs_by_prompt[c_case.prompt_ids] = (*tok.encode(txt, add_special_tokens=False).ids, IM_END_ID)
        chat_expected_pass[c_case.case_id] = exp_ok

    def _fake_sample_actions(
        self: StaticInferenceSession,
        prompt_ids: list[list[int]],
        **kwargs: object,
    ) -> ActionBatch:
        _ = (self, kwargs)
        acts: list[tuple[int, ...]] = []
        for p_row in prompt_ids:
            p_tup = tuple(int(t) for t in p_row)
            if p_tup in chat_outputs_by_prompt:
                acts.append(chat_outputs_by_prompt[p_tup])
                continue
            matched_tool = False
            for s_idx, (pfx, seq) in enumerate(tool_script_by_prefix):
                if p_tup[: len(pfx)] == pfx and tool_cursors[s_idx] < len(seq):
                    acts.append(seq[tool_cursors[s_idx]])
                    tool_cursors[s_idx] += 1
                    matched_tool = True
                    break
            if not matched_tool:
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
                "eval_cases_per_domain": 4,
                "eval_max_new_tokens": 512,
                "bootstrap_resamples": 200,
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_eval_tool",
                "enforce_c8_contract": False,
            },
            "eval_tool",
        )
    assert tool_cursors == [len(tool_script_by_prefix[0][1]), len(tool_script_by_prefix[1][1])]
    rep_cases_by_id = {
        str(c["case_id"]): c
        for c in cast("list[dict[str, object]]", cast("dict[str, object]", ev_out["report"])["cases"])
    }
    assert rep_cases_by_id[pass_tool_case.case_id]["passed"] is True
    assert rep_cases_by_id[pass_tool_case.case_id]["failure_reason"] is None
    assert rep_cases_by_id[fail_tool_case.case_id]["passed"] is False
    assert rep_cases_by_id[fail_tool_case.case_id]["failure_reason"] == "invalid_intermediate_tool_call"
    for c_id, exp_ok in chat_expected_pass.items():
        assert rep_cases_by_id[c_id]["passed"] is exp_ok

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
            "717M c8 parent",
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
    prod_lineage_p = data_r / "prod_lineage.pt"
    save_model_checkpoint(
        prod_lineage_p,
        parent_m,
        model_kind="aro",
        precision="fp32",
        training_seq_len=2048,
        summary={"tokenizer_hash": sha256_file(tok_path), "corpus_manifest_hash": "a" * 64},
    )
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with monkeypatch.context() as mp:
        mp.setattr(posttrain_worker, "validate_v5_c8_parent_contract", _c8_lineage_only_validator())
        with pytest.raises(ValueError, match="forbids local 'subprocess'"):
            _ = posttrain_worker.run_worker_payload(
                {
                    "stage": "eval",
                    "parent_checkpoint": str(prod_lineage_p),
                    "parent_sha256": sha256_file(prod_lineage_p),
                    "tokenizer_path": str(tok_path),
                    "sandbox_backend": "subprocess",
                    "attempt_relpath": "att_prod_subproc",
                    "enforce_c8_contract": True,
                },
                data_root=data_r,
                output_root=data_r,
                device_type="cpu",
            )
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
    # Build manifest tokenizer_sha256 mismatch against checkpoint tokenizer_hash fails closed even without tokenizer_path.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="checkpoint"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "sft",
                "parent_checkpoint": str(bad_tok_p),
                "parent_sha256": sha256_file(bad_tok_p),
                "build_relpath": build_rel,
                "allow_fixture": True,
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
    p_dev, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="raw_dev",
        panel_kind="dev",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=8,
        grounded_budget=256,
        model_max_seq_len=2048,
        tokenizer_path=tok_path,
        include_expanded=False,
    )
    assert len(p_dev.raw_windows) >= 1
    assert len(p_dev.raw_window_utf8_bytes) == len(p_dev.raw_windows)
    assert p_dev.raw_window_utf8_bytes[0] == int(
        np.sum(blens[np.asarray(p_dev.raw_windows[0][1:], dtype=np.int64)], dtype=np.int64)
    )
    assert len(p_dev.long_docs) == 32
    assert p_dev.long_context_lens == (1024, 2048)
    p_lk, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="raw_lk",
        panel_kind="locked",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=8,
        grounded_budget=256,
        model_max_seq_len=2048,
        tokenizer_path=tok_path,
        require_locked_corpus=True,
        include_expanded=False,
    )
    assert len(p_lk.long_docs) == 64
    assert p_lk.long_context_lens == (1024, 2048)
    assert set(p_dev.long_docs).isdisjoint(set(p_lk.long_docs))
    # 8K model on 2080-token v5 `eval/long_docs.json` cleanly falls back to 2048 context with 64 disjoint docs!
    p_8k_fb, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="raw_lk_8k_fb",
        panel_kind="locked",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=8,
        grounded_budget=256,
        model_max_seq_len=8192,
        tokenizer_path=tok_path,
        require_locked_corpus=True,
        include_expanded=False,
    )
    assert len(p_8k_fb.long_docs) == 64
    assert p_8k_fb.long_context_lens == (1024, 2048)

    # 2. Cached public benchmark fixture (LAMBADA + PIQA + BoolQ + WikiText-103) scored end-to-end below.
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

    # 3. Extended 8K RL task batching behavioral invariants: domain/tool coverage, fit within max_seq_len,
    #    batch-size consistency, RL/eval scoring parity, long-context budget expansion, and exclusions.
    from aro.data.chat_format import (  # noqa: PLC0415
        IM_END_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        ToolCall,
        canonical_json,
        encode_literal,
        render_generation_prefix,
    )
    from aro.data.scaling_corpus import token_id_byte_table  # noqa: PLC0415
    from aro.train.posttrain_sandbox import SubprocessSandboxBackend  # noqa: PLC0415

    rl_strata: dict[str, str] = {}
    rl_prompts: dict[str, tuple[int, ...]] = {}
    rl_tasks, _rl_worlds = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
        tok,
        seed=42,
        batch_idx=0,
        prompts_per_batch=16,
        grounded_budget=256,
        max_new_tokens=512,
        model_max_seq_len=8192,
        prompt_ids_out=rl_prompts,
        strata_out=rl_strata,
    )
    assert len(rl_tasks) == 16
    assert {"math", "code", "grounded", "tools", "chat"} <= {t.domain for t in rl_tasks}
    py_tool_tasks = [t for t in rl_tasks if t.private_key.get("tool_kind") == "python_repl"]
    rl_wh = [t for t in rl_tasks if t.domain == "tools" and t.private_key.get("tool_kind") != "python_repl"]
    assert len(py_tool_tasks) >= 1
    assert len(rl_wh) >= 1
    for t in rl_tasks:
        p_len = (
            len(rl_prompts[t.task_id])
            if t.task_id in rl_prompts
            else (1 + len(render_generation_prefix(tok, t.prompt_turns)))
        )
        assert t.max_new_tokens > 0
        assert p_len + t.max_new_tokens <= 8192
    # 4 consecutive 4-prompt batches reproduce the same global stratum sequence as one 16-prompt batch.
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

    # Score `chat_broad` and `python_repl` tasks cleanly via shared `score_task_ids` (proving RL/eval parity!).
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

    # Across batches at 8K, grounded tasks exercise all answerable variants and both short & long context budgets,
    # warehouse horizons expand beyond 4 turns, and all prompts + budgets fit within `model_max_seq_len`.
    wh_turns_seen: list[int] = []
    grounded_variants: set[str] = set()
    grounded_prompt_lens_8k: list[int] = []
    for b_i in range(6):
        bt_prompts: dict[str, tuple[int, ...]] = {}
        bt_tasks, bt_worlds = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
            tok,
            seed=42,
            batch_idx=b_i,
            prompts_per_batch=16,
            grounded_budget=256,
            max_new_tokens=512,
            model_max_seq_len=8192,
            prompt_ids_out=bt_prompts,
        )
        wh_turns_seen.extend(w.max_turns for w in bt_worlds.values())
        for t_g in bt_tasks:
            if t_g.domain == "grounded":
                assert bool(t_g.private_key["insufficient"]) is False
                grounded_variants.add(str(t_g.private_key["variant"]))
                p_len = len(bt_prompts[t_g.task_id])
                grounded_prompt_lens_8k.append(p_len)
                assert p_len + t_g.max_new_tokens <= 8192
    assert min(wh_turns_seen) >= 4
    assert max(wh_turns_seen) > 4
    assert grounded_variants == {"normal", "swapped", "reordered"}
    assert min(grounded_prompt_lens_8k) < 1024
    assert max(grounded_prompt_lens_8k) > 4096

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
    expected_panel, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=2,
        seed=42,
        max_new_tokens=4,
        grounded_budget=256,
        model_max_seq_len=64,
        tokenizer_path=tok_path,
    )
    merged_cases = cast("list[dict[str, object]]", merged_rep["cases"])
    assert len(merged_cases) == len(expected_panel.cases)
    assert [str(c["case_id"]) for c in merged_cases] == [c.case_id for c in expected_panel.cases]
    assert merged_rep["public_macro"] is not None
    assert 0.0 <= float(str(merged_rep["public_macro"])) <= 1.0
    pub_det = cast("dict[str, object]", merged_out["public_eval_details"])
    assert {"lambada_openai", "piqa", "boolq", "wikitext103"} <= set(cast("list[object]", pub_det["scored_tasks"]))
    assert pub_det["wikitext103_bpb"] is not None

    # Verify comparative eval fails closed on mismatched baseline corpus lineage AND explicit/manifest corpus hashes.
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
    # Explicit `expected_corpus_manifest_hash` mismatch fails closed on parent checkpoint!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with pytest.raises(ValueError, match="corpus_manifest_hash"):
        _ = posttrain_worker.run_worker_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "tokenizer_path": str(tok_path),
                "expected_corpus_manifest_hash": "c" * 64,
                "attempt_relpath": "att_bad_corpus_exp",
                "enforce_c8_contract": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    # Round 5 P1-3: 8K grounding eval panel preserves matched short (256) AND long (4096, 7168) context budgets!
    p_8k, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="ext_8k", panel_kind="dev", cases_per_domain=8, seed=42, max_new_tokens=8, grounded_budget=256, model_max_seq_len=8192
    )
    g_budgets = {c.context_budget for c in p_8k.cases if c.domain == "grounding"}
    assert g_budgets == {256, 4096, 7168}

    # P0-3: Production corpus hash enforcement via `run_worker_payload` reads canonical `manifest_root_sha256`
    # from v5 `manifest.json` (and falls back to `sha256_file(manifest.json)` on legacy manifests).
    corpus_man = corpus_dir / "manifest.json"
    _ = corpus_man.write_text('{"manifest_root_sha256":"' + ("9" * 64) + '","schema":"sota_v5"}', encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(posttrain_worker, "validate_v5_c8_parent_contract", _c8_lineage_only_validator())
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        with pytest.raises(ValueError, match="999999999999"):
            _ = posttrain_worker.run_worker_payload(
                {
                    "stage": "eval",
                    "parent_checkpoint": str(ckpt_p),
                    "parent_sha256": ckpt_sha,
                    "tokenizer_path": str(tok_path),
                    "attempt_relpath": "att_c8_man_root",
                    "enforce_c8_contract": True,
                },
                data_root=tmp_path,
                output_root=tmp_path,
                device_type="cpu",
            )
        _ = corpus_man.write_text('{"v":1}', encoding="utf-8")
        legacy_man_sha = sha256_file(corpus_man)
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        with pytest.raises(ValueError, match=legacy_man_sha[:12]):
            _ = posttrain_worker.run_worker_payload(
                {
                    "stage": "eval",
                    "parent_checkpoint": str(ckpt_p),
                    "parent_sha256": ckpt_sha,
                    "tokenizer_path": str(tok_path),
                    "attempt_relpath": "att_c8_man_legacy",
                    "enforce_c8_contract": True,
                },
                data_root=tmp_path,
                output_root=tmp_path,
                device_type="cpu",
            )
    corpus_man.unlink()

    # Locked eval corpus & public-cache fail-closed checks through public APIs!
    tok_fake = tmp_path / "tok.json"
    _ = tok_fake.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer_path"):
        _ = posttrain_worker.build_eval_panel_and_tasks(
            tok,
            panel_id="lk_notok",
            panel_kind="locked",
            cases_per_domain=1,
            seed=42,
            max_new_tokens=8,
            grounded_budget=256,
            model_max_seq_len=2048,
            tokenizer_path=None,
            require_locked_corpus=True,
            include_expanded=False,
        )
    with pytest.raises(ValueError, match=r"final\.bin"):
        _ = posttrain_worker.build_eval_panel_and_tasks(
            tok,
            panel_id="lk_nobin",
            panel_kind="locked",
            cases_per_domain=1,
            seed=42,
            max_new_tokens=8,
            grounded_budget=256,
            model_max_seq_len=2048,
            tokenizer_path=tok_fake,
            require_locked_corpus=True,
            include_expanded=False,
        )
    eval_sub = tmp_path / "eval"
    eval_sub.mkdir(exist_ok=True)
    _ = (eval_sub / "final.bin").write_bytes(np.arange(64, dtype="<u2").tobytes())
    with pytest.raises(ValueError, match=r"token_byte_lengths\.bin"):
        _ = posttrain_worker.build_eval_panel_and_tasks(
            tok,
            panel_id="lk_noblen",
            panel_kind="locked",
            cases_per_domain=1,
            seed=42,
            max_new_tokens=8,
            grounded_budget=256,
            model_max_seq_len=2048,
            tokenizer_path=tok_fake,
            require_locked_corpus=True,
            include_expanded=False,
        )
    _ = (tmp_path / "token_byte_lengths.bin").write_bytes(blens.tobytes())
    with pytest.raises(ValueError, match=r"long_docs\.json"):
        _ = posttrain_worker.build_eval_panel_and_tasks(
            tok,
            panel_id="lk_nold",
            panel_kind="locked",
            cases_per_domain=1,
            seed=42,
            max_new_tokens=8,
            grounded_budget=256,
            model_max_seq_len=2048,
            tokenizer_path=tok_fake,
            require_locked_corpus=True,
            include_expanded=False,
        )
    _ = (eval_sub / "long_docs.json").write_text(
        json.dumps([{"token_ids": [1] * 2050} for _ in range(40)]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=">=64 disjoint"):
        _ = posttrain_worker.build_eval_panel_and_tasks(
            tok,
            panel_id="lk_shortld",
            panel_kind="locked",
            cases_per_domain=1,
            seed=42,
            max_new_tokens=8,
            grounded_budget=256,
            model_max_seq_len=2048,
            tokenizer_path=tok_fake,
            require_locked_corpus=True,
            include_expanded=False,
        )
    _ = (eval_sub / "long_docs.json").write_text(
        json.dumps([{"token_ids": [32 + i] * (2049 if i < 32 else 8200)} for i in range(96)]),
        encoding="utf-8",
    )
    p_lk8, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="lk_8k",
        panel_kind="locked",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=8,
        grounded_budget=256,
        model_max_seq_len=8192,
        tokenizer_path=tok_fake,
        require_locked_corpus=True,
        include_expanded=False,
    )
    assert len(p_lk8.long_docs) == 64
    assert p_lk8.long_context_lens == (2048, 4096, 8192)
    dev8, _, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok, panel_id="dev_8k", panel_kind="dev", cases_per_domain=1, seed=42,
        max_new_tokens=8, grounded_budget=256, model_max_seq_len=8192,
        tokenizer_path=tok_fake, include_expanded=False,
    )
    assert len(dev8.long_docs) == 32
    assert {doc[0] for doc in dev8.long_docs}.isdisjoint(doc[0] for doc in p_lk8.long_docs)

    # End-to-end locked eval fail-closed checks for missing, incomplete, and tampered public eval caches.
    m_2k = AROLanguageModel(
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
    ckpt_2k = tmp_path / "eval_2k.pt"
    save_model_checkpoint(
        ckpt_2k,
        m_2k,
        model_kind="aro",
        precision="fp32",
        training_seq_len=2048,
        summary={"tokenizer_hash": tok_sha, "corpus_manifest_hash": "a" * 64},
    )
    ckpt_2k_sha = sha256_file(ckpt_2k)
    tamper_dir = tmp_path / "pub_tamper"
    tamper_dir.mkdir()
    for t_name in posttrain_worker.POSTTRAIN_PUBLIC_EVAL_TASKS:
        _ = (tamper_dir / f"{t_name}.json").write_text(
            json.dumps({"task": t_name, "sha256": "0" * 64, "items": [{"prompt": "x", "target": " y"}]}),
            encoding="utf-8",
        )
    for bad_cache_dir, err_pat in (
        (tmp_path / "no_cache", "public eval cache directory"),
        (pub_cache, "missing required cached public benchmark"),
        (tamper_dir, "Corrupt or unverified"),
    ):
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        with pytest.raises(ValueError, match=err_pat):
            _ = posttrain_worker.run_worker_payload(
                {
                    "stage": "eval",
                    "eval_stage": "sft",
                    "eval_panel": "locked",
                    "eval_cases_per_domain": 1,
                    "eval_max_new_tokens": 4,
                    "parent_checkpoint": str(ckpt_2k),
                    "parent_sha256": ckpt_2k_sha,
                    "tokenizer_path": str(tok_path),
                    "public_eval_cache_dir": str(bad_cache_dir),
                    "public_eval_max_examples": 1,
                    "sandbox_backend": "subprocess",
                    "attempt_relpath": "att_locked_cache_fail",
                    "enforce_c8_contract": False,
                },
                data_root=tmp_path,
                output_root=tmp_path,
                device_type="cpu",
            )

    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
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
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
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

    # Verify `base_report_path` reload observably drives `promotion["cumulative_vs_base"]`!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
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
    base_rep_path = Path(str(base_rep_out["baseline_report_path"]))
    assert base_rep_path.is_file()
    cum1 = cast("dict[str, float]", cast("dict[str, object]", base_rep_out["promotion"])["cumulative_vs_base"])
    assert "math" in cum1
    assert cum1["math"] == pytest.approx(0.0)
    shifted_base = cast("dict[str, object]", json.loads(base_rep_path.read_text(encoding="utf-8")))
    shifted_doms = cast("dict[str, dict[str, object]]", shifted_base["domains"])
    shifted_doms["math"]["mean_score"] = float(str(shifted_doms["math"]["mean_score"])) + 0.25
    shifted_base_path = tmp_path / "shifted_base_report.json"
    _ = shifted_base_path.write_text(json.dumps(shifted_base), encoding="utf-8")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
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
            "base_report_path": str(shifted_base_path),
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    cum2 = cast("dict[str, float]", cast("dict[str, object]", base_rep_out2["promotion"])["cumulative_vs_base"])
    assert {"math", "code", "grounding", "tools"} <= set(cum2)
    assert cum2["math"] == pytest.approx(-0.25)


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
    _ = build_shards(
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

    # Round-3: Calibration receipt records explicit `"gpu"`, `steps_completed`, and `consumed_tokens` cleanly!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, cal_h200 = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "gpu": "H200",
            "calibrate_for": "sft",
            "sft_fp8": "off",
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_h200",
            "calibration_receipt_relpath": "posttrain/cal_h200/calibration_receipt.json",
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
    assert cal_h200["gpu"] == "H200"
    assert cal_h200["steps_completed"] == 2
    cal_h200_tokens = int(str(cal_h200["consumed_tokens"]))
    assert cal_h200_tokens > 0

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

    # Round-4: SFT timing honors gradient accumulation (`batch_positions=128`, `timed_iters=4` -> 2 opt steps & 2x tokens)!
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, cal_accum = posttrain_worker.run_worker_payload(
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
    assert cal_accum["steps_completed"] == 2
    assert int(str(cal_accum["consumed_tokens"])) == 2 * cal_h200_tokens

    # Round-4: Calibration that overflows to nonfinite from finite weights MUST NOT write receipt and marks failed!
    m_ovf = AROLanguageModel(cfg)
    with torch.no_grad():
        _ = m_ovf.token_emb.mul_(1e20)
    ckpt_ovf = tmp_path / "ovf_base.pt"
    save_model_checkpoint(
        ckpt_ovf,
        m_ovf,
        model_kind="aro",
        precision="fp32",
        training_seq_len=64,
        summary={"tokenizer_hash": tok_sha, "corpus_manifest_hash": "a" * 64},
    )
    nan_receipt_rel = "posttrain/cal_nan_fail/calibration_receipt.json"
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, cal_nan = posttrain_worker.run_worker_payload(
        {
            "stage": "calibrate",
            "calibrate_for": "sft",
            "sft_fp8": "off",
            "parent_checkpoint": str(ckpt_ovf),
            "parent_sha256": sha256_file(ckpt_ovf),
            "build_relpath": str(bdir),
            "tokenizer_path": str(tok_path),
            "attempt_relpath": "att_cal_nan",
            "calibration_receipt_relpath": nan_receipt_rel,
            "peak_lr": 1e-4,
            "total_steps": 1,
            "calibrate_timed_iters": 1,
            "batch_positions": 64,
            "enforce_c8_contract": False,
            "allow_fixture": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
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
    import threading  # noqa: PLC0415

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
    assert res["batches_completed"] == 1
    assert res["total_groups"] == 2
    assert isinstance(res["strata"], dict)
    strata_d = cast("dict[str, dict[str, object]]", res["strata"])
    assert sum(int(str(entry["groups"])) for entry in strata_d.values()) == 2
    assert all(int(str(entry["rollouts"])) == int(str(entry["groups"])) * 2 for entry in strata_d.values())
    rep_file = tmp_path / "att_rl_pilot" / "rl_pilot_report.json"
    assert rep_file.is_file()
    disk_rep = cast("dict[str, object]", json.loads(rep_file.read_text(encoding="utf-8")))
    assert disk_rep["total_groups"] == 2

    # Exercise mixed-group, all-one, success_rate, and gate_passed branches deterministically across threads.
    calls_by_task: dict[str, int] = {}
    task_slots: dict[str, int] = {}
    score_lock = threading.Lock()

    def _stub_score(task: object, *_a: object, **_kw: object) -> tuple[float, str | None]:
        tid = str(getattr(task, "task_id", ""))
        with score_lock:
            slot = task_slots.setdefault(tid, len(task_slots))
            n = calls_by_task.get(tid, 0)
            calls_by_task[tid] = n + 1
        if slot == 0:
            return (1.0, None)
        return (1.0, None) if n == 0 else (0.0, "wrong_answer")

    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with monkeypatch.context() as mp:
        mp.setattr(posttrain_worker, "score_task_ids", _stub_score)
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
    assert int(str(res_m["total_mixed"])) == 1
    assert res_m["gate_passed"] is True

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


def test_eval_domain_diagnostics_summary(  # noqa: PLR0912, PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public `stage='eval'` populates accurate math-level, grounding-variant, tool-chain, and KV diagnostics."""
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

    # Build the exact dev panel (3 cases/domain + 10 grounding cases covering all 4 variants) to script deterministic outputs.
    panel, task_map, world_map, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=3,
        seed=42,
        max_new_tokens=512,
        grounded_budget=256,
        grounded_cases=10,
        model_max_seq_len=2048,
    )

    def _enc(text: str) -> tuple[int, ...]:
        return (*tok.encode(text, add_special_tokens=False).ids, IM_END_ID)

    def _tool_turn(call_id: str, name: str, arguments: dict[str, object]) -> tuple[int, ...]:
        js = json.dumps({"id": call_id, "name": name, "arguments": arguments})
        return (TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID)

    single_by_prompt: dict[tuple[int, ...], tuple[int, ...]] = {}
    tool_seqs: list[tuple[tuple[int, ...], list[tuple[int, ...]]]] = []
    tools_seen = 0
    code_broad_seen = 0
    chat_broad_passed_set = False

    for c in panel.cases:
        task = task_map.get(c.case_id)
        if c.domain == "math" and task is not None:
            if c.case_id.startswith("math_l1_"):
                single_by_prompt[c.prompt_ids] = _enc(f"\\boxed{{{task.private_key['expected_answer']}}}")
            else:
                single_by_prompt[c.prompt_ids] = _enc("\\boxed{-999999}")
        elif c.domain == "grounding" and task is not None:
            var = str(task.private_key["variant"])
            if var == "missing":
                single_by_prompt[c.prompt_ids] = _enc(json.dumps({"answer": "INSUFFICIENT_EVIDENCE", "evidence_ids": []}))
            elif var == "reordered":
                single_by_prompt[c.prompt_ids] = _enc(
                    json.dumps({"answer": task.private_key["answer"], "evidence_ids": task.private_key["evidence_ids"]})
                )
            elif var == "normal":
                single_by_prompt[c.prompt_ids] = _enc(
                    json.dumps({"answer": "WRONG_ANS", "evidence_ids": task.private_key["evidence_ids"]})
                )
            else:
                single_by_prompt[c.prompt_ids] = _enc(
                    json.dumps({"answer": task.private_key["answer"], "evidence_ids": ["DOC-999"]})
                )
        elif c.domain == "tools":
            w = world_map[c.case_id]
            chain = [
                _tool_turn("c0", "lookup_inventory", {"sku": w.sku}),
                _tool_turn("c1", "check_warehouse", {"warehouse": w.primary_warehouse}),
                _tool_turn("c2", "check_warehouse", {"warehouse": w.backup_warehouse}),
                _tool_turn("c3", "quote_shipment", {"warehouse": w.backup_warehouse, "quantity": w.quantity}),
            ]
            if tools_seen == 0:
                fin = _enc(
                    json.dumps(
                        {
                            "total_cost": w.expected_final_total,
                            "within_budget": w.within_budget,
                            "warehouse": w.backup_warehouse,
                        }
                    )
                )
                tool_seqs.append((c.prompt_ids, [*chain, fin]))
            elif tools_seen == 1:
                bad_fin = _enc(json.dumps({"total_cost": -1, "within_budget": False, "warehouse": "WRONG"}))
                tool_seqs.append((c.prompt_ids, [*chain, bad_fin]))
            else:
                tool_seqs.append(
                    (c.prompt_ids, [_enc('{"total_cost":0,"within_budget":false,"warehouse":"x"}')])
                )
            tools_seen += 1
        elif c.domain == "chat_broad" and task is not None:
            assert task.reference_conversation is not None
            gold = task.reference_conversation.turns[-1].content
            cons = cast("dict[str, object]", task.private_key.get("constraints", {}))
            if cons.get("list_kind") == "kv":
                kv_keys = [str(k) for k in cast("list[object]", cons["kv_keys"])]
                single_by_prompt[c.prompt_ids] = _enc(gold.replace(f"{kv_keys[0]}: ", "WRONGKEY: ", 1))
            elif not chat_broad_passed_set:
                single_by_prompt[c.prompt_ids] = _enc(gold)
                chat_broad_passed_set = True
            else:
                single_by_prompt[c.prompt_ids] = _enc("broken")
        elif c.domain == "code_broad" and task is not None:
            if code_broad_seen == 0:
                single_by_prompt[c.prompt_ids] = _enc(f"```python\n{task.private_key['golden_solution']}\n```")
            elif code_broad_seen == 1:
                single_by_prompt[c.prompt_ids] = _enc(f"```python\n{task.private_key['wrong_mutation']}\n```")
            code_broad_seen += 1

    tool_cursors = [0] * len(tool_seqs)

    def _diag_sample(
        self: StaticInferenceSession,
        prompt_ids: list[list[int]],
        **_kwargs: object,
    ) -> ActionBatch:
        _ = self
        acts: list[tuple[int, ...]] = []
        for p_row in prompt_ids:
            p_tup = tuple(int(t) for t in p_row)
            if p_tup in single_by_prompt:
                acts.append(single_by_prompt[p_tup])
                continue
            matched = False
            for idx, (pfx, seq) in enumerate(tool_seqs):
                if p_tup[: len(pfx)] == pfx and tool_cursors[idx] < len(seq):
                    acts.append(seq[tool_cursors[idx]])
                    tool_cursors[idx] += 1
                    matched = True
                    break
            if not matched:
                acts.append((IM_END_ID,))
        return ActionBatch(
            prompt_ids=tuple(tuple(int(t) for t in p) for p in prompt_ids),
            action_ids=tuple(acts),
            behavior_log_probs=tuple(tuple(0.0 for _ in a) for a in acts),
            stop_reasons=tuple("im_end" for _ in acts),
            group_indices=tuple(range(len(acts))),
        )

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    with monkeypatch.context() as mp:
        mp.setattr(StaticInferenceSession, "sample_actions", _diag_sample)
        _, ev_out = posttrain_worker.run_worker_payload(
            {
                "stage": "eval",
                "eval_stage": "sft",
                "eval_panel": "dev",
                "eval_cases_per_domain": 3,
                "eval_grounded_cases": 10,
                "eval_max_new_tokens": 512,
                "parent_checkpoint": str(ckpt_p),
                "parent_sha256": ckpt_sha,
                "tokenizer_path": str(tok_path),
                "bootstrap_resamples": 100,
                "sandbox_backend": "subprocess",
                "attempt_relpath": "att_diag_summary",
                "enforce_c8_contract": False,
            },
            data_root=tmp_path,
            output_root=tmp_path,
            device_type="cpu",
        )

    diag = cast("dict[str, object]", ev_out["domain_diagnostics"])
    rep_cases = cast("list[dict[str, object]]", cast("dict[str, object]", ev_out["report"])["cases"])
    for dom in ("math", "grounding", "tools", "chat_broad", "code_broad", "python_tool"):
        dom_cases = [c for c in rep_cases if c["domain"] == dom]
        dom_d = cast("dict[str, object]", diag[dom])
        assert dom_d["total"] == len(dom_cases)
        assert dom_d["passed"] == sum(1 for c in dom_cases if bool(c["passed"]))

    math_d = cast("dict[str, object]", diag["math"])
    assert math_d["passed"] == 1
    assert math_d["total"] == 3
    assert math_d["all_levels_nonzero"] is False
    by_lvl = cast("dict[str, dict[str, object]]", math_d["by_level"])
    assert by_lvl["math_l1"] == {"passed": 1, "total": 1, "pass_rate": 1.0}
    assert by_lvl["math_l2"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert by_lvl["math_l3"] == {"passed": 0, "total": 1, "pass_rate": 0.0}
    assert math_d["failure_reasons"] == {"wrong_answer": 2}

    gr_d = cast("dict[str, object]", diag["grounding"])
    assert gr_d["passed"] == 2
    assert gr_d["total"] == 10
    assert gr_d["missing"] == {"passed": 1, "total": 1, "pass_rate": 1.0}
    assert gr_d["answerable"] == {"passed": 1, "total": 9, "pass_rate": pytest.approx(1.0 / 9.0)}
    assert gr_d["answerable_failure_reasons"] == {"wrong_evidence_set": 4, "wrong_grounded_answer": 4}
    by_var = cast("dict[str, dict[str, object]]", gr_d["by_variant"])
    assert by_var["normal"]["pass_rate"] == pytest.approx(0.0)
    assert by_var["swapped"]["pass_rate"] == pytest.approx(0.0)
    assert by_var["missing"]["pass_rate"] == pytest.approx(1.0)
    assert by_var["reordered"]["pass_rate"] == pytest.approx(1.0)

    tools_d = cast("dict[str, object]", diag["tools"])
    assert tools_d["passed"] == 1
    assert tools_d["chain_passed"] == 2
    assert tools_d["chain_pass_rate"] == pytest.approx(2.0 / 3.0)
    assert tools_d["json_mismatch_count"] == 1
    assert tools_d["failure_reasons"] == {
        "final_json_mismatch": 1,
        "transition_sequence_mismatch:[]": 1,
    }

    cb_d = cast("dict[str, object]", diag["chat_broad"])
    assert cb_d["passed"] == 1
    assert int(str(cb_d["kv_violation_count"])) == 1
    assert sum(cast("dict[str, int]", cb_d["failure_reasons"]).values()) == 2

    code_b_d = cast("dict[str, object]", diag["code_broad"])
    assert code_b_d["passed"] == 1
    assert sum(cast("dict[str, int]", code_b_d["failure_reasons"]).values()) == 2

    chat_tx_path = Path(str(ev_out["chat_transcripts_path"]))
    assert chat_tx_path.is_file()
    chat_tx = [
        cast("dict[str, object]", json.loads(ln))
        for ln in chat_tx_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    expected_chat_cases = [c for c in rep_cases if c["domain"] in {"chat", "chat_broad"}]
    assert [r["case_id"] for r in chat_tx] == [c["case_id"] for c in expected_chat_cases]
    assert [r["passed"] for r in chat_tx] == [c["passed"] for c in expected_chat_cases]
    assert [r["failure_reason"] for r in chat_tx] == [c["failure_reason"] for c in expected_chat_cases]
    assert all(isinstance(r["prompt"], str) and bool(r["prompt"]) for r in chat_tx)
    assert all(isinstance(r["content"], str) and isinstance(r["raw_output"], str) for r in chat_tx)
    assert any(r["domain"] == "chat_broad" and r["passed"] is True and bool(r["content"]) for r in chat_tx)


def test_eval_stage_reference_report_path_and_generous_default_budget(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public `stage='eval'` wires `reference_report_path`/`reference_checkpoint` and uses a generous default budget."""
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # noqa: PLC0415
    from tokenizers.models import BPE  # noqa: PLC0415
    from tokenizers.pre_tokenizers import ByteLevel  # noqa: PLC0415
    from tokenizers.trainers import BpeTrainer  # noqa: PLC0415

    from aro.data.chat_format import V5_SPECIAL_TOKENS  # noqa: PLC0415
    from aro.models.aro_lm import AROLanguageModel  # noqa: PLC0415
    from aro.nn_utils import seed_all  # noqa: PLC0415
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

    seed_all(42)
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

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")

    # 1. Real unmocked inference omitting `eval_max_new_tokens` uses a generous default budget (> 32 tokens).
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, out_default = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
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
    default_cases = cast("list[dict[str, object]]", cast("dict[str, object]", out_default["report"])["cases"])
    assert max(int(str(c["output_tokens"])) for c in default_cases) > 32

    # 1b. Omitting reference on SFT comparative eval rejects promotion with `reference_primary_delta=None`.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, out1 = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
            "parent_checkpoint": str(ckpt_p),
            "parent_sha256": ckpt_sha,
            "baseline_checkpoint": str(ckpt_p),
            "baseline_sha256": ckpt_sha,
            "tokenizer_path": str(tok_path),
            "bootstrap_resamples": 100,
            "sandbox_backend": "subprocess",
            "attempt_relpath": "att_no_ref",
            "enforce_c8_contract": False,
        },
        data_root=tmp_path,
        output_root=tmp_path,
        device_type="cpu",
    )
    promo1 = cast("dict[str, object]", out1["promotion"])
    assert out1["promoted"] is False
    assert promo1["promote"] is False
    assert promo1["reference_primary_delta"] is None
    assert len(cast("list[object]", promo1["reasons"])) > 0

    # 2. Passing `reference_checkpoint` reuses verified cache, persists `reference_report.json`, and populates delta.
    monkeypatch.setenv("MASTER_PORT", str(_free_port()))
    _, out_ref_ckpt = posttrain_worker.run_worker_payload(
        {
            "stage": "eval",
            "eval_stage": "sft",
            "eval_panel": "dev",
            "eval_cases_per_domain": 1,
            "eval_max_new_tokens": 4,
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
    assert out_ref_ckpt["baseline_cache_hit"] is True
    assert out_ref_ckpt["reference_cache_hit"] is True
    assert Path(str(out_ref_ckpt["reference_report_path"])).is_file()
    promo_rc = cast("dict[str, object]", out_ref_ckpt["promotion"])
    assert out_ref_ckpt["promoted"] is False
    ref_delta_rc = cast("dict[str, object]", promo_rc["reference_primary_delta"])
    assert float(str(ref_delta_rc["delta"])) == pytest.approx(0.0)

    # 3. Passing `reference_report_path` compares against that frozen reference report and populates `reference_primary_delta`.
    ref_payload: dict[str, object] = {
        "stage": "eval",
        "eval_stage": "sft",
        "eval_panel": "dev",
        "eval_cases_per_domain": 1,
        "eval_max_new_tokens": 4,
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
        "reference_sha256": ckpt_sha,
    }

    def run_with_report(**overrides: object) -> dict[str, object]:
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        _, result = posttrain_worker.run_worker_payload(
            {**ref_payload, **overrides}, data_root=tmp_path, output_root=tmp_path, device_type="cpu"
        )
        return result

    out2 = run_with_report()
    promo2 = cast("dict[str, object]", out2["promotion"])
    assert out2["promoted"] is False
    ref_delta2 = cast("dict[str, object]", promo2["reference_primary_delta"])
    assert float(str(ref_delta2["delta"])) == pytest.approx(0.0)

    # A matching wrapper cannot vouch for a different checkpoint in the scored report.
    wrapped = tmp_path / "wrapped.json"
    _ = wrapped.write_text(json.dumps(out1), encoding="utf-8")
    _ = run_with_report(reference_report_path=str(wrapped), attempt_relpath="att_wrapped")
    with pytest.raises(ValueError, match="reference_sha256"):
        _ = run_with_report(reference_sha256=None, attempt_relpath="att_unpinned")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _ = run_with_report(reference_sha256="b" * 64, attempt_relpath="att_wrong_sha")
    with pytest.raises(ValueError, match="same frozen panel"):
        _ = run_with_report(eval_max_new_tokens=5, attempt_relpath="att_wrong_budget")
    inner = cast("dict[str, object]", out1["report"])
    partial = {**inner, "cases": cast("list[object]", inner["cases"])[:-1]}
    _ = wrapped.write_text(json.dumps({**out1, "report": partial}), encoding="utf-8")
    with pytest.raises(ValueError, match="roster mismatch"):
        _ = run_with_report(reference_report_path=str(wrapped), attempt_relpath="att_missing_case")
    _ = wrapped.write_text(
        json.dumps({**out1, "report": {**inner, "checkpoint_sha256": "b" * 64}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _ = run_with_report(reference_report_path=str(wrapped), attempt_relpath="att_wrong_nested_sha")
    with pytest.raises(ValueError, match="Missing required reference_report_path"):
        _ = run_with_report(reference_report_path="does_not_exist.json", attempt_relpath="att_ref_missing")


@pytest.mark.parametrize("failure", ["reused_call_id", "unverified_python_result"])
def test_python_tool_failure_diagnostics_surface_exact_step_error(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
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
    panel, tasks, _, _ = posttrain_worker.build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=1,
        seed=42,
        max_new_tokens=128,
        grounded_budget=256,
        model_max_seq_len=2048,
    )
    python_case = next(c for c in panel.cases if c.domain == "python_tool")
    py_prefix = list(python_case.prompt_ids)

    def _py_call(call_id: str, args: dict[str, object]) -> tuple[int, ...]:
        js = json.dumps({"id": call_id, "name": "run_python", "arguments": args})
        return (TOOL_CALL_OPEN_ID, *tok.encode(js, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID)

    if failure == "reused_call_id":
        scripted_turns = [_py_call("c0", {"code": "print(1)"}), _py_call("c0", {"code": "print(2)"})]
    else:
        answer = tasks[python_case.case_id].private_key["expected_answer"]
        final = (*tok.encode(rf"\boxed{{{answer}}}", add_special_tokens=False).ids, IM_END_ID)
        scripted_turns = [_py_call("c0", {"code": "raise ValueError()"}), final]
    expected_reason = f"invalid_intermediate_tool_call:{failure}"
    turn_cursor = 0

    def _scripted_sample(
        self: StaticInferenceSession,
        prompt_ids: list[list[int]],
        **_kwargs: object,
    ) -> ActionBatch:
        nonlocal turn_cursor
        _ = self
        acts: list[tuple[int, ...]] = []
        for p_row in prompt_ids:
            if [int(t) for t in p_row[: len(py_prefix)]] == py_prefix and turn_cursor < len(scripted_turns):
                acts.append(scripted_turns[turn_cursor])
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

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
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
                "attempt_relpath": "att_py_diag_reused_id",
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
    """`_make_rl_task_batch` stratifies `python_tool` so all 8 families appear uniformly."""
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
    capped, _ = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
        tok, batch_idx=0, prompts_per_batch=16, seed=42, grounded_budget=256, max_new_tokens=8,
    )
    assert all(0 < t.max_new_tokens <= 8 for t in capped)
    fams: Counter[str] = Counter()
    for batch_idx in range(8):
        tasks, _ = posttrain_worker._make_rl_task_batch(  # pyright: ignore[reportPrivateUsage]
            tok,
            batch_idx=batch_idx,
            prompts_per_batch=16,
            seed=42,
            grounded_budget=256,
            max_new_tokens=256,
        )
        for t in tasks:
            if t.private_key.get("tool_kind") == "python_repl":
                fams[str(t.private_key["family"])] += 1
    assert len(fams) == 8
    assert min(fams.values()) >= 1
    assert max(fams.values()) - min(fams.values()) <= 1
