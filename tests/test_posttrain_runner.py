"""Tests for post-training optimizer groups, tiny SFT/Pref overfit, resume identity, probes, and RL guards."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.train import posttrain_runner as posttrain_runner_mod
from aro.train.distributed import CoalescedGradAllReducer, DistributedContext
from aro.train.posttrain_losses import (
    LossTerms,
    PairLossConfig,
    PairScores,
    PolicyLossConfig,
    advantages,
    pair_loss,
    selected_policy_loss,
)
from aro.train.posttrain_runner import (
    OnlineRlConfig,
    OnlineRolloutMinibatch,
    ReferenceCacheHeader,
    StageRunConfig,
    build_posttrain_optimizer,
    build_reference_score_cache,
    preference_log_probs,
    run_stage,
    step_update,
    train_online,
    verify_reference_cache,
)
from aro.train.posttrain_state import resume_boundary

if TYPE_CHECKING:
    from aro.train.posttrain_losses import PrefLossMode


def _tiny_model(seed: int = 19) -> AROLanguageModel:
    seed_all(seed)
    cfg = AROLMConfig(
        vocab_size=48,
        max_seq_len=32,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_ffn_hidden_dims=(32, 32),
        scalar_metric_head_dims=(8, 8),
        eod_token_id=0,
    )
    return AROLanguageModel(cfg)


def test_optimizer_groups(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """Separate decay/embedding/res_alpha/role_pairs/radial/no-decay groups isolate `token_emb` from `log_gamma`."""
    from aro.train.posttrain_runner import set_optimizer_lr  # noqa: PLC0415

    m = _tiny_model()
    opt = build_posttrain_optimizer(
        m,
        lr=1e-4,
        weight_decay=0.01,
        emb_lr_scale=0.25,
        radial_lr_scale=0.5,
        res_alpha_lr_scale=0.2,
        role_pairs_lr_scale=0.4,
    )
    by_name = {str(cast("dict[str, object]", g)["name"]): cast("dict[str, object]", g) for g in opt.param_groups}
    assert set(by_name) == {"decay", "embedding", "res_alpha", "role_pairs", "radial_metric", "no_decay"}
    assert float(str(by_name["decay"]["weight_decay"])) == pytest.approx(0.01)
    assert float(str(by_name["embedding"]["weight_decay"])) == pytest.approx(0.0)
    assert float(str(by_name["res_alpha"]["weight_decay"])) == pytest.approx(0.0)
    assert float(str(by_name["role_pairs"]["weight_decay"])) == pytest.approx(0.0)
    assert float(str(by_name["radial_metric"]["weight_decay"])) == pytest.approx(0.0)
    assert float(str(by_name["no_decay"]["weight_decay"])) == pytest.approx(0.0)
    assert float(str(by_name["embedding"]["lr"])) == pytest.approx(2.5e-5)
    assert float(str(by_name["res_alpha"]["lr"])) == pytest.approx(2.0e-5)
    assert float(str(by_name["role_pairs"]["lr"])) == pytest.approx(4.0e-5)
    assert float(str(by_name["radial_metric"]["lr"])) == pytest.approx(5.0e-5)
    assert float(str(by_name["no_decay"]["lr"])) == pytest.approx(1.0e-4)

    # `token_emb` is separated from `log_gamma` (which lives in `no_decay` at 1.0x LR).
    emb_ids = {id(p) for p in cast("list[torch.nn.Parameter]", by_name["embedding"]["params"])}
    no_decay_ids = {id(p) for p in cast("list[torch.nn.Parameter]", by_name["no_decay"]["params"])}
    res_alpha_ids = {id(p) for p in cast("list[torch.nn.Parameter]", by_name["res_alpha"]["params"])}
    role_pairs_ids = {id(p) for p in cast("list[torch.nn.Parameter]", by_name["role_pairs"]["params"])}
    assert emb_ids == {id(m.token_emb)}
    assert id(m.log_gamma) in no_decay_ids
    expected_res_alpha = {id(p) for n, p in m.named_parameters() if n.endswith(".res_alpha_s")}
    expected_role_pairs = {id(p) for n, p in m.named_parameters() if n.endswith(".w_role_pairs")}
    assert len(expected_res_alpha) == 4
    assert len(expected_role_pairs) == 2
    assert res_alpha_ids == expected_res_alpha
    assert role_pairs_ids == expected_role_pairs

    set_optimizer_lr(opt, 2e-4)
    assert float(str(by_name["embedding"]["lr"])) == pytest.approx(5.0e-5)
    assert float(str(by_name["res_alpha"]["lr"])) == pytest.approx(4.0e-5)
    assert float(str(by_name["role_pairs"]["lr"])) == pytest.approx(8.0e-5)
    assert float(str(by_name["radial_metric"]["lr"])) == pytest.approx(1.0e-4)
    assert float(str(by_name["no_decay"]["lr"])) == pytest.approx(2.0e-4)

    # Frozen parameter is excluded from all optimizer param groups and its empty `"embedding"` group is omitted.
    m.token_emb.requires_grad = False
    opt_frozen = build_posttrain_optimizer(m, lr=1e-3)
    m.token_emb.requires_grad = True
    frozen_group_names = {str(cast("dict[str, object]", g)["name"]) for g in opt_frozen.param_groups}
    assert "embedding" not in frozen_group_names
    frozen_param_ids = {
        id(p)
        for g in opt_frozen.param_groups
        for p in cast("list[torch.nn.Parameter]", cast("dict[str, object]", g)["params"])
    }
    assert id(m.token_emb) not in frozen_param_ids

    # `StageRunConfig` forwards `res_alpha_lr_scale` and `role_pairs_lr_scale` into the saved optimizer param groups.
    x = torch.tensor([[0, 4, 5, 6]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 2]], dtype=torch.long)
    mask = torch.tensor([[False, True, True, True]])
    cfg = StageRunConfig(
        stage="sft",
        total_steps=2,
        peak_lr=1e-4,
        res_alpha_lr_scale=0.25,
        role_pairs_lr_scale=0.5,
    )
    res_scales = run_stage(
        _tiny_model(23),
        cfg,
        DistributedContext(),
        lambda _s, _r: [(x, y, mask)],
        attempt_dir=tmp_path / "opt_scales",
    )
    assert res_scales.last_boundary_path is not None
    saved_ckpt = cast(
        "dict[str, object]", torch.load(res_scales.last_boundary_path, map_location="cpu", weights_only=True)
    )
    saved_opt = cast("dict[str, object]", saved_ckpt["optimizer_state"])
    saved_groups = {
        str(g["name"]): g for g in cast("list[dict[str, object]]", saved_opt["param_groups"])
    }
    decay_lr = float(str(saved_groups["decay"]["lr"]))
    assert decay_lr > 0.0
    assert float(str(saved_groups["res_alpha"]["lr"])) == pytest.approx(0.25 * decay_lr)
    assert float(str(saved_groups["role_pairs"]["lr"])) == pytest.approx(0.5 * decay_lr)


def test_sft_tiny_overfit_and_exact_resume_identity(tmp_path: Path) -> None:  # noqa: PLR0914
    """SFT decreases loss cleanly and split-resume matches uninterrupted run bit-for-bit."""
    x = torch.tensor([[0, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 2]], dtype=torch.long)
    mask = torch.tensor([[False, False, True, True, True, True, True, True]])

    m_full = _tiny_model(31)
    res_full = run_stage(
        m_full,
        StageRunConfig(stage="sft", total_steps=6, peak_lr=1e-2, lineage_sha256="lin1"),
        DistributedContext(),
        lambda _s, _r: [(x, y, mask)],
        attempt_dir=tmp_path / "full",
    )
    assert res_full.losses[-1] < res_full.losses[0]

    # Real interrupted nonzero-step resume with populated AdamW state & changing batches (#17)!
    batches = [
        (
            torch.tensor([[0, 4 + s, 5 + s, 6 + s, 7 + s, 8 + s, 9 + s, 10 + s]], dtype=torch.long),
            torch.tensor([[4 + s, 5 + s, 6 + s, 7 + s, 8 + s, 9 + s, 10 + s, 2]], dtype=torch.long),
            mask,
        )
        for s in range(4)
    ]
    m_a = _tiny_model(41)
    m_b = _tiny_model(41)
    res_a = run_stage(
        m_a,
        StageRunConfig(
            stage="sft",
            total_steps=4,
            peak_lr=5e-3,
            save_every=2,
            parent_sha256="p_sha",
            input_sha256="in_sha",
            lineage_sha256="lin2",
        ),
        DistributedContext(),
        lambda s, _r: [batches[s]],
        attempt_dir=tmp_path / "a",
    )
    assert res_a.final_infer_checkpoint_path is not None
    assert len(res_a.final_infer_sha256) == 64
    assert res_a.consumed_tokens == 4 * 8
    assert res_a.scored_tokens == 4 * 6
    ckpt_step2 = tmp_path / "a" / "resume_step_000002.pt"
    assert ckpt_step2.is_file()

    # Segmented WSD identity (Codex Round 2 #10): 2+2 bounded segments with frozen `total_steps=4` match uninterrupted 4-step run bit-for-bit!
    m_seg = _tiny_model(41)
    seg1 = run_stage(
        m_seg,
        StageRunConfig(
            stage="sft",
            total_steps=4,
            segment_end_step=2,
            peak_lr=5e-3,
            parent_sha256="p_sha",
            input_sha256="in_sha",
            lineage_sha256="lin2",
        ),
        DistributedContext(),
        lambda s, _r: [batches[s]],
        attempt_dir=tmp_path / "seg_wsd",
    )
    assert seg1.steps_completed == 2
    assert seg1.last_boundary_path is not None
    m_seg2 = _tiny_model(41)
    seg2 = run_stage(
        m_seg2,
        StageRunConfig(
            stage="sft",
            total_steps=4,
            segment_end_step=4,
            peak_lr=5e-3,
            parent_sha256="p_sha",
            input_sha256="in_sha",
            lineage_sha256="lin2",
        ),
        DistributedContext(),
        lambda s, _r: [batches[s]],
        attempt_dir=tmp_path / "seg_wsd",
        resume_from=Path(seg1.last_boundary_path),
    )
    assert seg2.steps_completed == 4
    for pa, ps in zip(m_a.parameters(), m_seg2.parameters(), strict=True):
        torch.testing.assert_close(pa, ps, rtol=0.0, atol=0.0)

    # Resume fresh model `m_b` from step 2 (with populated AdamW exp_avg/exp_avg_sq!) to step 4.
    res_b = run_stage(
        m_b,
        StageRunConfig(
            stage="sft",
            total_steps=4,
            peak_lr=5e-3,
            parent_sha256="p_sha",
            input_sha256="in_sha",
            lineage_sha256="lin2",
        ),
        DistributedContext(),
        lambda s, _r: [batches[s]],
        attempt_dir=tmp_path / "b2",
        resume_from=ckpt_step2,
    )
    assert res_b.consumed_tokens == res_a.consumed_tokens
    assert res_b.scored_tokens == res_a.scored_tokens
    for pa, pb in zip(m_a.parameters(), m_b.parameters(), strict=True):
        torch.testing.assert_close(pa, pb, rtol=0.0, atol=0.0)

    # Mismatched stage, lineage, parent, or input on resume is rejected (#17).
    opt_b = build_posttrain_optimizer(m_b, lr=5e-3)
    with pytest.raises(ValueError, match="stage"):
        _ = resume_boundary(ckpt_step2, m_b, opt_b, dev=torch.device("cpu"), expected_stage="pref")
    with pytest.raises(ValueError, match="lineage"):
        _ = resume_boundary(
            ckpt_step2, m_b, opt_b, dev=torch.device("cpu"), expected_stage="sft", expected_lineage_sha256="wrong"
        )
    with pytest.raises(ValueError, match="parent"):
        _ = resume_boundary(
            ckpt_step2, m_b, opt_b, dev=torch.device("cpu"), expected_stage="sft", expected_parent_sha256="wrong"
        )
    with pytest.raises(ValueError, match="input"):
        _ = resume_boundary(
            ckpt_step2, m_b, opt_b, dev=torch.device("cpu"), expected_stage="sft", expected_input_sha256="wrong"
        )


def test_simpo_readout_matches_dense_values_loss_and_gradients() -> None:
    """Different arm lengths, padding, EOD and partial readout chunks preserve the objective."""
    m = _tiny_model()
    ids = torch.tensor([[0, 4, 5, 6, 0, 4, 7, 0, 0, 0], [0, 8, 9, 0, 8, 3, 2, 7, 0, 0]])
    x, y = ids[:, :-1], ids[:, 1:]
    cm = torch.tensor([[0, 1, 1, 1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    rm = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 0]], dtype=torch.bool)
    dense = m.forward_action_log_probs(x, y, None, chunk_size=4)
    sparse = preference_log_probs(m, x, y, cm, rm, mode="simpo", chunk_size=4)
    torch.testing.assert_close(sparse, dense.masked_fill(~(cm | rm), 0))

    def objective(lp: torch.Tensor) -> torch.Tensor:
        scores = PairScores((lp * cm).sum(1), cm.sum(1), (lp * rm).sum(1), rm.sum(1))
        return pair_loss(scores, None, PairLossConfig(mode="simpo")).numerator

    expected, actual = objective(dense), objective(sparse)
    torch.testing.assert_close(actual, expected)
    backward_loss(expected)
    gradients = [p.grad.detach().clone() if p.grad is not None else None for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    backward_loss(actual)
    for parameter, gradient in zip(m.parameters(), gradients, strict=True):
        torch.testing.assert_close(parameter.grad, gradient, atol=1e-5, rtol=1e-5)


def test_simpo_resume_restores_optimizer_and_pair_cursor(tmp_path: Path) -> None:
    """Changing prompt IDs and response lengths expose skipped or replayed rows after restart."""
    cfg = StageRunConfig(
        stage="pref", total_steps=4, peak_lr=3e-3, save_every=2, chunk_size=3,
        pair_cfg=PairLossConfig(mode="simpo"), input_sha256="pairs", parent_sha256="sft",
    )

    def batch(step: int, _rank: int) -> list[object]:
        ids = torch.tensor([[0, 4 + step, 9, 2, 0, 4 + step, 10, 11, 2, 0]])
        short = torch.tensor([[False, True, True, False, False, False, False, False, False]])
        long = torch.tensor([[False, False, False, False, False, True, True, True, False]])
        chosen, rejected = (short, long) if step % 2 else (long, short)
        return [(ids[:, :-1], ids[:, 1:], chosen, rejected, [step])]

    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    run = run_stage(_tiny_model(39), cfg, DistributedContext(), batch, attempt_dir=full)
    tail = run_stage(
        _tiny_model(40), cfg, DistributedContext(), batch, attempt_dir=resumed,
        resume_from=full / "resume_step_000002.pt",
    )
    assert tail.losses == run.losses[2:]
    assert tail.consumed_tokens == run.consumed_tokens == 36
    assert tail.scored_tokens == run.scored_tokens == 20

    def state(directory: Path) -> tuple[object, object]:
        saved = cast("dict[str, object]", torch.load(directory / "resume_step_000004.pt", weights_only=True))
        optimizer = cast("dict[str, object]", saved["optimizer_state"])
        assert optimizer["state"]
        return saved["model_state"], optimizer["state"]

    torch.testing.assert_close(state(resumed), state(full), rtol=0.0, atol=0.0)


def test_preference_dpo_cache_and_stale_rejection(tmp_path: Path) -> None:
    """DPO runs with cached frozen reference scalars and rejects stale cache headers."""
    ref_model = _tiny_model(51)
    policy = _tiny_model(51)
    x = torch.tensor([[0, 4, 5, 6, 0, 4, 7, 8]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 2, 4, 7, 8, 2]], dtype=torch.long)
    cm = torch.tensor([[False, True, True, True, False, False, False, False]])
    rm = torch.tensor([[False, False, False, False, False, True, True, True]])

    header = ReferenceCacheHeader("sft_sha", "tok_sha", "pairs_sha")
    cache = build_reference_score_cache(ref_model, [(x, y, cm, rm)], header, chunk_size=4)
    verify_reference_cache(cache, header)
    with pytest.raises(ValueError, match="Stale reference score cache"):
        verify_reference_cache(cache, ReferenceCacheHeader("other_sft", "tok_sha", "pairs_sha"))

    res = run_stage(
        policy,
        StageRunConfig(
            stage="pref",
            total_steps=3,
            peak_lr=3e-3,
            pair_cfg=PairLossConfig(mode="dpo"),
        ),
        DistributedContext(),
        lambda _s, _r: [(x, y, cm, rm, [0])],
        attempt_dir=tmp_path / "dpo",
        ref_cache=cache,
        expected_ref_header=header,
    )
    assert res.steps_completed == 3
    assert len(res.losses) == 3


def test_step_update_skips_zero_signal_and_nonfinite(tmp_path: Path) -> None:  # noqa: PLR0914, PLR0915
    """`step_update` skips cleanly without mutating weights on empty signal or nonfinite loss/grad."""
    m = _tiny_model(61)
    opt = build_posttrain_optimizer(m, lr=1e-2)
    params = [p for p in m.parameters() if p.requires_grad]
    reducer = CoalescedGradAllReducer(params, torch.device("cpu"))
    before = [p.detach().clone() for p in params]

    r_zero = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [0],
        lambda _: LossTerms(torch.tensor(0.0), torch.tensor(0.0), has_signal=False, metrics={}),
    )
    assert not r_zero.stepped
    assert r_zero.skipped_reason == "no_signal"

    r_nan = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [0],
        lambda _: LossTerms(torch.tensor(float("nan")), torch.tensor(1.0), has_signal=True, metrics={}),
    )
    assert not r_nan.stepped
    assert r_nan.skipped_reason == "nonfinite"

    # All-nonfinite microbatches (`has_signal=False` + `nonfinite=True`) MUST report `"nonfinite"`, NOT `"no_signal"` (Round 2 #17)!
    r_nan_nosig = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [0],
        lambda _: LossTerms(torch.tensor(float("nan")), torch.tensor(0.0), has_signal=False, metrics={}),
    )
    assert not r_nan_nosig.stepped
    assert r_nan_nosig.skipped_reason == "nonfinite"

    # Finite forward value (`sqrt(0) == 0`) with nonfinite backward gradient (`1 / (2 * sqrt(0)) = inf`).
    r_ng = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [0],
        lambda _: LossTerms(
            torch.sqrt(m.log_gamma - m.log_gamma.detach()),
            torch.tensor(1.0),
            has_signal=True,
            metrics={},
        ),
    )
    assert not r_ng.stepped
    assert r_ng.skipped_reason == "nonfinite"
    for p, prev in zip(params, before, strict=True):
        torch.testing.assert_close(p, prev, rtol=0.0, atol=0.0)

    # Round 4 P1-10: finite 1e38 gradients whose L2 norm overflows FP32 MUST skip opt.step() with unchanged params & AdamW state!
    params_snap = [p.detach().clone() for p in params]
    opt_state_keys_before = len(opt.state)

    def _huge_fp32_overflow(_: object) -> LossTerms:
        for p in params:
            p.grad = torch.full_like(p, 1.0e38)
        return LossTerms(torch.tensor(0.0, requires_grad=True), torch.tensor(1.0), has_signal=True, metrics={})

    r_of = step_update(m, opt, reducer, DistributedContext(), [0], _huge_fp32_overflow)
    assert r_of.stepped is False
    assert r_of.skipped_reason == "nonfinite"
    assert len(opt.state) == opt_state_keys_before
    for p, p0 in zip(params, params_snap, strict=True):
        torch.testing.assert_close(p, p0, rtol=0.0, atol=0.0)

    # Finite 1e20 gradients: overflow-safe FP64 norm succeeds cleanly without overflowing to inf!
    def _large_safe_grad(_: object) -> LossTerms:
        return LossTerms(m.log_gamma * 1.0e20, torch.tensor(1.0), has_signal=True, metrics={})

    r_safe = step_update(m, opt, reducer, DistributedContext(), [0], _large_safe_grad)
    assert r_safe.stepped is True
    assert math.isfinite(r_safe.grad_norm)
    assert r_safe.grad_norm > 0.0

    # Uneven SFT microbatches (1 token vs 9 tokens) report exact global weighted `masked_nll` and sum `scored_tokens` (Round 3 #25)!
    from aro.train.posttrain_losses import masked_nll  # noqa: PLC0415

    r_uneven = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [
            (torch.tensor([-1.0]), torch.tensor([True])),
            (torch.full((9,), -3.0), torch.ones((9,), dtype=torch.bool)),
        ],
        lambda item: masked_nll(
            (cast("tuple[torch.Tensor, torch.Tensor]", item)[0] + (m.log_gamma.sum() * 0.0))[
                cast("tuple[torch.Tensor, torch.Tensor]", item)[1]
            ]
        ),
    )
    assert r_uneven.stepped
    assert r_uneven.metrics["scored_tokens"] == pytest.approx(10.0)
    assert r_uneven.metrics["masked_nll"] == pytest.approx(2.8)

    # Nonfinite SFT update halts immediately without advancing `steps_completed` or writing a promotable checkpoint (Round 3 #23)!
    m_nf = _tiny_model(67)
    res_nf = run_stage(
        m_nf,
        StageRunConfig(stage="sft", total_steps=2, peak_lr=1e-3),
        DistributedContext(),
        lambda _s, _r: [(torch.tensor([[0, 5, 6]]), torch.tensor([[5, 6, 2]]), torch.tensor([[False, True, True]]))],
        attempt_dir=tmp_path / "sft_nf",
    )
    assert res_nf.steps_completed == 2
    # Inject NaN weight into `log_gamma` to trigger true nonfinite loss in `run_stage`.
    with torch.no_grad():
        _ = m_nf.log_gamma.fill_(float("nan"))
    res_nf_bad = run_stage(
        m_nf,
        StageRunConfig(stage="sft", total_steps=2, peak_lr=1e-3),
        DistributedContext(),
        lambda _s, _r: [(torch.tensor([[0, 5, 6]]), torch.tensor([[5, 6, 2]]), torch.tensor([[False, True, True]]))],
        attempt_dir=tmp_path / "sft_nf_bad",
    )
    assert res_nf_bad.stopped_early_reason == "nonfinite_update_detected"
    assert res_nf_bad.steps_completed == 0
    assert res_nf_bad.final_infer_checkpoint_path is None

    # All-zero gradients and disconnected zero-grad updates step cleanly with finite grad_norm == 0.0.
    r_zero_grad = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [0],
        lambda _: LossTerms(m.log_gamma.sum() * 0.0, torch.tensor(1.0), has_signal=True, metrics={}),
    )
    assert r_zero_grad.stepped is True
    assert r_zero_grad.grad_norm == pytest.approx(0.0)

    r_no_grad = step_update(
        m,
        opt,
        reducer,
        DistributedContext(),
        [0],
        lambda _: LossTerms(torch.tensor(0.0, requires_grad=True), torch.tensor(1.0), has_signal=True, metrics={}),
    )
    assert r_no_grad.stepped is True
    assert r_no_grad.grad_norm == pytest.approx(0.0)


def test_train_online_rl_kl_policy_version_and_divergence_guard(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`train_online` runs two-minibatch Dr. GRPO with optional exact KL, rejects stale versions, and stops on divergence."""
    model = _tiny_model(71)
    ref = _tiny_model(71)
    ids = torch.tensor([[0, 5, 6, 7, 8], [0, 5, 9, 10, 11]], dtype=torch.long)
    targets = torch.tensor([[5, 6, 7, 8, 2], [5, 9, 10, 11, 2]], dtype=torch.long)
    mask = torch.tensor([[False, True, True, True, True], [False, True, True, True, True]])

    def _collect(_b: int, pver: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        with torch.no_grad():
            old_lp = model.forward_action_log_probs(ids, targets, None)
        mb = OnlineRolloutMinibatch(
            policy_version=pver,
            ids=ids,
            targets=targets,
            action_mask=mask,
            old_lp=old_lp,
            rewards=torch.tensor([1.0, 0.0]),
            group_ids=torch.tensor([0, 0]),
        )
        return mb, mb

    res = train_online(
        model,
        OnlineRlConfig(
            num_rollout_batches=2,
            peak_lr=1e-4,
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, kl_coeff=0.01),
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        _collect,
        attempt_dir=tmp_path / "rl_kl",
        ref_model=ref,
    )
    assert res.steps_completed == 4
    assert res.last_boundary_path is not None

    # Online RL resume from saved rollout boundary restores step/cursor/counters cleanly (#17)!
    res_rl_resume = train_online(
        model,
        OnlineRlConfig(
            num_rollout_batches=3,
            peak_lr=1e-4,
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, kl_coeff=0.01),
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        _collect,
        attempt_dir=tmp_path / "rl_kl_resumed",
        ref_model=ref,
        resume_from=tmp_path / "rl_kl" / "resume_step_000004.pt",
    )
    assert res_rl_resume.steps_completed == 6
    assert res_rl_resume.consumed_tokens > res.consumed_tokens

    # Non-finite behavior log-prob is rejected pre-step (#11).
    with pytest.raises(ValueError, match="Non-finite behavior"):
        _ = train_online(
            model,
            OnlineRlConfig(num_rollout_batches=1, peak_lr=1e-3),
            DistributedContext(),
            lambda _b, pv: (
                OnlineRolloutMinibatch(pv, ids, targets, mask, torch.full((2, 5), float("nan")), torch.tensor([1.0, 0.0]), torch.tensor([0, 0])),
                OnlineRolloutMinibatch(pv, ids, targets, mask, torch.zeros((2, 5)), torch.tensor([1.0, 0.0]), torch.tensor([0, 0])),
            ),
            attempt_dir=tmp_path / "rl_nan_lp",
        )

    # Stale 2nd minibatch MUST be rejected BEFORE any optimizer mutation on minibatch 1 (#11)!
    before_stale = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        fresh_lp = model.forward_action_log_probs(ids, targets, None)
    with pytest.raises(ValueError, match="Stale policy version"):
        _ = train_online(
            model,
            OnlineRlConfig(num_rollout_batches=1, peak_lr=1e-2),
            DistributedContext(),
            lambda _b, pv: (
                OnlineRolloutMinibatch(pv, ids, targets, mask, fresh_lp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0])),
                OnlineRolloutMinibatch(pv + 99, ids, targets, mask, fresh_lp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0])),
            ),
            attempt_dir=tmp_path / "rl_stale",
        )
    for p, prev in zip(model.parameters(), before_stale, strict=True):
        torch.testing.assert_close(p, prev, rtol=0.0, atol=0.0)

    # Fabricated off-policy behavior log-probs (`-20.0`) are rejected before stepping (#11),
    # and positive `kl_coeff` with missing `ref_model` is rejected (#14).
    with pytest.raises(ValueError, match="replay ratio error"):
        _ = train_online(
            model,
            OnlineRlConfig(num_rollout_batches=1, peak_lr=1e-3),
            DistributedContext(),
            lambda _b, pv: (
                OnlineRolloutMinibatch(pv, ids, targets, mask, torch.full((2, 5), -20.0), torch.tensor([1.0, 0.0]), torch.tensor([0, 0])),
                OnlineRolloutMinibatch(pv, ids, targets, mask, torch.full((2, 5), -20.0), torch.tensor([1.0, 0.0]), torch.tensor([0, 0])),
            ),
            attempt_dir=tmp_path / "rl_bad_ratio",
        )
    with pytest.raises(ValueError, match="ref_model"):
        _ = train_online(
            model,
            OnlineRlConfig(num_rollout_batches=1, policy_cfg=PolicyLossConfig(kl_coeff=0.01)),
            DistributedContext(),
            _collect,
            attempt_dir=tmp_path / "rl_no_ref",
            ref_model=None,
        )

    # Divergence guard triggers early stop on real on-policy rollouts when large LR shifts mb2 beyond clip cap,
    # AND rolls weights back to pre-streak step 0 (not step 4 with 2 violations!) (Codex Round 2 #11)!
    m_div = _tiny_model(79)
    div_before = [p.detach().clone() for p in m_div.parameters()]

    def _collect_div(_b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        with torch.no_grad():
            olp = m_div.forward_action_log_probs(ids, targets, None)
        mb = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]))
        return mb, mb

    res_div = train_online(
        m_div,
        OnlineRlConfig(
            num_rollout_batches=4,
            peak_lr=5e-1,
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
            max_clip_frac=0.0,
            consecutive_guard_limit=2,
        ),
        DistributedContext(),
        _collect_div,
        attempt_dir=tmp_path / "rl_div",
    )
    assert res_div.stopped_early_reason == "rl_divergence_guard_triggered"
    assert res_div.steps_completed == 0
    for p, p0 in zip(m_div.parameters(), div_before, strict=True):
        torch.testing.assert_close(p, p0, rtol=0.0, atol=0.0)

    # Cross-segment 3-violation divergence streak rolls back to TRUE pre-streak step 0, NOT step 4 with streak 2 (Round 3 #16)!
    m_xseg = _tiny_model(81)
    xseg_init = [p.detach().clone() for p in m_xseg.parameters()]

    def _collect_xseg(_b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        with torch.no_grad():
            olp = m_xseg.forward_action_log_probs(ids, targets, None)
        mb = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]))
        return mb, mb

    xseg_dir = tmp_path / "rl_xseg"
    xseg_cfg = OnlineRlConfig(
        num_rollout_batches=4,
        segment_end_batch=2,
        peak_lr=5e-1,
        policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
        max_clip_frac=0.0,
        consecutive_guard_limit=3,
    )
    r_xs1 = train_online(m_xseg, xseg_cfg, DistributedContext(), _collect_xseg, attempt_dir=xseg_dir)
    assert r_xs1.stopped_early_reason is None
    assert r_xs1.steps_completed == 4
    assert r_xs1.last_boundary_path is not None
    # Segment 2 resumes from step 4 (streak=2); batch 2 triggers 3rd violation -> MUST roll back to clean step 0!
    r_xs2 = train_online(
        m_xseg,
        OnlineRlConfig(
            num_rollout_batches=4,
            segment_end_batch=4,
            peak_lr=5e-1,
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
            max_clip_frac=0.0,
            consecutive_guard_limit=3,
        ),
        DistributedContext(),
        _collect_xseg,
        attempt_dir=xseg_dir,
        resume_from=Path(r_xs1.last_boundary_path),
    )
    assert r_xs2.stopped_early_reason == "rl_divergence_guard_triggered"
    assert r_xs2.steps_completed == 0
    for p, p0 in zip(m_xseg.parameters(), xseg_init, strict=True):
        torch.testing.assert_close(p, p0, rtol=0.0, atol=0.0)
    # Consecutive 2nd RL divergence recovery across attempt dirs (att_2 -> att_3) succeeds cleanly with self-contained infer ckpt + sidecar!
    assert r_xs2.last_boundary_path is not None
    r_xs3 = train_online(
        m_xseg,
        OnlineRlConfig(
            num_rollout_batches=4,
            segment_end_batch=4,
            peak_lr=5e-1,
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
            max_clip_frac=0.0,
            consecutive_guard_limit=2,
        ),
        DistributedContext(),
        _collect_xseg,
        attempt_dir=tmp_path / "rl_xseg_att3",
        resume_from=Path(r_xs2.last_boundary_path),
    )
    assert r_xs3.stopped_early_reason == "rl_divergence_guard_triggered"
    assert r_xs3.last_boundary_path is not None
    rec3_path = Path(r_xs3.last_boundary_path)
    assert rec3_path.with_suffix(".meta.json").is_file()
    assert (rec3_path.parent / "checkpoint_step_000000.pt").is_file()
    # Round 4 P1-8 + P1-6: durable `latest_boundary.json` points to persisted half-LR recovery checkpoint!
    latest_meta = cast("dict[str, object]", json.loads((xseg_dir / "latest_boundary.json").read_text(encoding="utf-8")))
    assert str(latest_meta["resume_path"]).startswith("recovery_step_000000_from_")
    assert cast("dict[str, object]", latest_meta["snapshot"])["bad_second_mb_streak"] == 0
    assert float(str(cast("dict[str, object]", latest_meta["snapshot"])["lr_scale"])) == pytest.approx(0.5)
    rec_fork = cast("dict[str, object]", json.loads((xseg_dir / "recovery_fork.json").read_text(encoding="utf-8")))
    assert float(str(rec_fork["recommended_lr"])) == pytest.approx(2.5e-1)
    assert any((xseg_dir / "failed_attempts").glob("divergent_step_*.json"))

    # Corrupt or missing persisted `last_good_boundary_path` on mid-streak resume fails closed!
    clean_p = xseg_dir / "resume_step_000000.pt"
    saved_bytes = clean_p.read_bytes()
    _ = clean_p.write_bytes(saved_bytes + b"corrupt")
    with pytest.raises(ValueError, match="Corrupt pre-streak"):
        _ = train_online(
            m_xseg,
            OnlineRlConfig(num_rollout_batches=4, peak_lr=5e-1),
            DistributedContext(),
            _collect_xseg,
            attempt_dir=xseg_dir,
            resume_from=Path(r_xs1.last_boundary_path),
        )
    clean_p.unlink()
    with pytest.raises(ValueError, match="Missing persisted pre-streak"):
        _ = train_online(
            m_xseg,
            OnlineRlConfig(num_rollout_batches=4, peak_lr=5e-1),
            DistributedContext(),
            _collect_xseg,
            attempt_dir=xseg_dir,
            resume_from=Path(r_xs1.last_boundary_path),
        )

    # Zero-signal rolling window guard halts cleanly instead of wasting budget on constant-reward groups (Round 3 #15)!
    res_zsig = train_online(
        model,
        OnlineRlConfig(
            num_rollout_batches=8,
            peak_lr=1e-3,
            signal_window_groups=4,
            min_mixed_group_frac=0.10,
        ),
        DistributedContext(),
        lambda _b, pv: (
            OnlineRolloutMinibatch(pv, ids, targets, mask, model.forward_action_log_probs(ids, targets, None).detach(), torch.tensor([1.0, 1.0]), torch.tensor([0, 0])),
            OnlineRolloutMinibatch(pv, ids, targets, mask, model.forward_action_log_probs(ids, targets, None).detach(), torch.tensor([1.0, 1.0]), torch.tensor([0, 0])),
        ),
        attempt_dir=tmp_path / "rl_zsig",
    )
    assert res_zsig.stopped_early_reason == "rl_zero_signal_guard_triggered"
    assert res_zsig.steps_completed < 16
    # Round 4 P1-8: zero-signal guard commits durable boundary matching `steps_completed`!
    zsig_latest = cast("dict[str, object]", json.loads((tmp_path / "rl_zsig" / "latest_boundary.json").read_text(encoding="utf-8")))
    assert cast("dict[str, object]", zsig_latest["snapshot"])["step"] == res_zsig.steps_completed
    assert (tmp_path / "rl_zsig" / "telemetry.jsonl").is_file()

    # Round 4 P1-9: post-step stop_deadline_unix halts cleanly and persists spend_usd + per_rank_rng_states!
    sft_now = [-1.0]
    monkeypatch.setattr(
        posttrain_runner_mod,
        "time",
        SimpleNamespace(monotonic=time.monotonic, time=lambda: sft_now[0]),
    )

    def _sft_dl_batch(_s: int, _r: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        sft_now[0] = 1.0
        return [(ids, targets, mask)]

    m_dl = _tiny_model(82)
    res_dl = run_stage(
        m_dl,
        StageRunConfig(
            stage="sft",
            total_steps=4,
            peak_lr=1e-3,
            stop_deadline_unix=0.0,
            hourly_usd_rate=18.43,
        ),
        DistributedContext(),
        _sft_dl_batch,
        attempt_dir=tmp_path / "sft_dl",
    )
    assert res_dl.stopped_early_reason == "wall_clock_deadline_reached"
    assert res_dl.steps_completed == 1
    assert res_dl.last_boundary_path is not None
    dl_ckpt = cast("dict[str, object]", torch.load(res_dl.last_boundary_path, map_location="cpu", weights_only=True))
    assert "0" in cast("dict[str, object]", dl_ckpt["per_rank_rng_states"])
    # RL wall-clock deadline triggers clean collective checkpoint + early stop!
    rl_now = [-1.0]
    monkeypatch.setattr(
        posttrain_runner_mod,
        "time",
        SimpleNamespace(monotonic=time.monotonic, time=lambda: rl_now[0]),
    )
    m_rl_dl = _tiny_model(83)

    def _rl_dl_collect(_b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        rl_now[0] = 1.0
        olp = m_rl_dl.forward_action_log_probs(ids, targets, None).detach()
        mb = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]))
        return mb, mb

    res_rl_dl = train_online(
        m_rl_dl,
        OnlineRlConfig(num_rollout_batches=4, peak_lr=1e-3, stop_deadline_unix=0.0, hourly_usd_rate=18.43),
        DistributedContext(),
        _rl_dl_collect,
        attempt_dir=tmp_path / "rl_dl",
    )
    monkeypatch.undo()
    assert res_rl_dl.stopped_early_reason == "wall_clock_deadline_reached"
    assert res_rl_dl.steps_completed == 2

    # Constant-reward RL batch skips step cleanly while tracking `sampled_tokens` separately (Round 2 #18)!
    res_skip = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=1, peak_lr=1e-3),
        DistributedContext(),
        lambda _b, pv: (
            OnlineRolloutMinibatch(pv, ids, targets, mask, model.forward_action_log_probs(ids, targets, None).detach(), torch.tensor([1.0, 1.0]), torch.tensor([0, 0])),
            OnlineRolloutMinibatch(pv, ids, targets, mask, model.forward_action_log_probs(ids, targets, None).detach(), torch.tensor([1.0, 1.0]), torch.tensor([0, 0])),
        ),
        attempt_dir=tmp_path / "rl_skip",
    )
    assert res_skip.skipped_steps == 2
    assert res_skip.consumed_tokens == 0
    assert res_skip.sampled_tokens > 0

    # Constant-reward microbatch partition invariance (#9): combined vs split microbatches yield identical denominator & weights!
    ids4 = torch.cat([ids, ids], dim=0)
    tgt4 = torch.cat([targets, targets], dim=0)
    msk4 = torch.cat([mask, mask], dim=0)
    rew4 = torch.tensor([1.0, 0.0, 1.0, 1.0])
    gid4 = torch.tensor([0, 0, 1, 1])
    m_comb = _tiny_model(83).double()
    m_part = _tiny_model(83).double()
    with torch.no_grad():
        olp4 = m_comb.forward_action_log_probs(ids4, tgt4, None)
    cfg_p = PolicyLossConfig(mode="dr_grpo", action_budget_h=10)

    def _run_part(mod: AROLanguageModel, mbs: list[tuple[torch.Tensor, ...]]) -> tuple[float, list[torch.Tensor]]:
        opt = build_posttrain_optimizer(mod, lr=1e-2)
        ps = [p for p in mod.parameters() if p.requires_grad]
        red = CoalescedGradAllReducer(ps, torch.device("cpu"))
        r = step_update(
            mod,
            opt,
            red,
            DistributedContext(),
            mbs,
            lambda item: selected_policy_loss(
                mod.forward_action_log_probs(
                    cast("tuple[torch.Tensor, ...]", item)[0],
                    cast("tuple[torch.Tensor, ...]", item)[1],
                    cast("tuple[torch.Tensor, ...]", item)[5],
                ),
                cast("tuple[torch.Tensor, ...]", item)[2][cast("tuple[torch.Tensor, ...]", item)[5]],
                advantages(cast("tuple[torch.Tensor, ...]", item)[3], cast("tuple[torch.Tensor, ...]", item)[4], mode="dr_grpo"),
                cast("tuple[torch.Tensor, ...]", item)[5],
                None,
                cfg_p,
            ),
        )
        return r.global_count, [p.detach().clone() for p in mod.parameters()]

    cnt_c, ps_c = _run_part(m_comb, [(ids4, tgt4, olp4, rew4, gid4, msk4)])
    cnt_p, ps_p = _run_part(
        m_part,
        [
            (ids4[:2], tgt4[:2], olp4[:2], rew4[:2], gid4[:2], msk4[:2]),
            (ids4[2:], tgt4[2:], olp4[2:], rew4[2:], gid4[2:], msk4[2:]),
        ],
    )
    assert cnt_c == pytest.approx(40.0)
    assert cnt_p == pytest.approx(40.0)
    for pc, pp in zip(ps_c, ps_p, strict=True):
        torch.testing.assert_close(pc, pp, atol=1e-12, rtol=1e-12)

    # Empty-mask SFT batch skips cleanly inside run_stage.
    res_empty_sft = run_stage(
        model,
        StageRunConfig(stage="sft", total_steps=1, peak_lr=1e-3),
        DistributedContext(),
        lambda _s, _r: [(ids, targets, torch.zeros_like(mask))],
        attempt_dir=tmp_path / "sft_skip",
    )
    assert res_empty_sft.skipped_steps == 1


def test_round5_cross_attempt_rl_rollback_half_lr_fork_and_unix_deadline(  # noqa: PLR0914, PLR0915
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5 P1-9 & P1-11: distinct attempt dirs resolve clean pointer, half-LR fork preserves lineage, unix deadline halts cleanly."""
    ids = torch.tensor([[0, 5, 6, 7, 8], [0, 5, 9, 10, 11]], dtype=torch.long)
    targets = torch.tensor([[5, 6, 7, 8, 2], [5, 9, 10, 11, 2]], dtype=torch.long)
    mask = torch.tensor([[False, True, True, True, True], [False, True, True, True, True]])

    m_cross = _tiny_model(81)
    att1 = tmp_path / "att_1"
    att2 = tmp_path / "att_2"
    att3 = tmp_path / "att_3"

    def _collect_cross(_b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        with torch.no_grad():
            olp = m_cross.forward_action_log_probs(ids, targets, None)
        mb = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]))
        return mb, mb

    r1 = train_online(
        m_cross,
        OnlineRlConfig(
            num_rollout_batches=4,
            segment_end_batch=2,
            peak_lr=5e-1,
            lineage_sha256="lin_cross_rl",
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
            max_clip_frac=0.0,
            consecutive_guard_limit=3,
        ),
        DistributedContext(),
        _collect_cross,
        attempt_dir=att1,
        runs_root=tmp_path,
    )
    assert r1.last_boundary_path is not None
    # Rollback happens in DISTINCT attempt directory `att2`!
    r2 = train_online(
        m_cross,
        OnlineRlConfig(
            num_rollout_batches=4,
            segment_end_batch=4,
            peak_lr=5e-1,
            lineage_sha256="lin_cross_rl",
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
            max_clip_frac=0.0,
            consecutive_guard_limit=3,
        ),
        DistributedContext(),
        _collect_cross,
        attempt_dir=att2,
        resume_from=Path(r1.last_boundary_path),
        runs_root=tmp_path,
    )
    assert r2.stopped_early_reason == "rl_divergence_guard_triggered"
    assert r2.recommended_lr_scale == pytest.approx(0.5)
    latest = cast("dict[str, object]", json.loads((att2 / "latest_boundary.json").read_text(encoding="utf-8")))
    assert latest["path_base"] == "runs_root"
    resolved_resume = tmp_path / str(latest["resume_path"])
    assert resolved_resume.is_file()
    assert resolved_resume.parent.resolve() == att2.resolve()
    assert resolved_resume.name.startswith("recovery_step_000000_from_")
    assert r2.last_boundary_path == str(resolved_resume)
    # Round-4: Recovery fork writes `.meta.json` sidecar + `latest_boundary.json` SHAs and avoids `torch.load`!
    from aro.data.scaling_corpus import sha256_file  # noqa: PLC0415
    from tools.modal_posttrain import LocalVolumeProbe  # noqa: PLC0415

    assert resolved_resume.with_suffix(".meta.json").is_file()
    expected_rec_sha = sha256_file(resolved_resume)
    expected_inf_sha = sha256_file(att1 / "checkpoint_step_000000.pt")
    assert latest["resume_sha256"] == expected_rec_sha
    assert latest["infer_sha256"] == expected_inf_sha
    orig_torch_load = torch.load

    def _forbid_torch_load(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("torch.load must NOT be called when recovery fork .meta.json exists")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)
    rec_meta = LocalVolumeProbe(tmp_path).read_checkpoint_meta(str(resolved_resume))
    monkeypatch.setattr(torch, "load", orig_torch_load)
    assert rec_meta is not None
    assert rec_meta["resume_sha256"] == expected_rec_sha
    assert rec_meta["infer_sha256"] == expected_inf_sha
    assert float(str(cast("dict[str, object]", rec_meta["snapshot"])["lr_scale"])) == pytest.approx(0.5)

    rec_raw = cast("dict[str, object]", torch.load(resolved_resume, map_location="cpu", weights_only=True))
    assert rec_raw["rl_recovery_fork"] is True
    assert float(str(cast("dict[str, object]", rec_raw["snapshot"])["lr_scale"])) == pytest.approx(0.5)
    assert float(str(cast("dict[str, object]", latest["snapshot"])["lr_scale"])) == pytest.approx(0.5)

    # Consume half-LR recovery fork in `att3` with UNCHANGED `lineage_sha256`, `peak_lr`, AND default `lr_scale=1.0`
    # (just like Modal resume!) — half LR MUST apply automatically from the persisted recovery checkpoint!
    r3 = train_online(
        m_cross,
        OnlineRlConfig(
            num_rollout_batches=4,
            segment_end_batch=1,
            peak_lr=5e-1,
            lineage_sha256="lin_cross_rl",
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        _collect_cross,
        attempt_dir=att3,
        resume_from=resolved_resume,
        runs_root=tmp_path,
    )
    assert r3.stopped_early_reason is None
    assert r3.steps_completed == 2
    t_lines = [cast("dict[str, object]", json.loads(ln)) for ln in (att3 / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert float(str(t_lines[0]["lr_scale"])) == pytest.approx(0.5)
    assert float(str(t_lines[0]["lr"])) <= 2.5e-1 + 1e-12

    # P1-5: RL early deadline exits (both rollout-None and pre-batch deadline) MUST commit completed unsaved updates!
    m_rl_commit = _tiny_model(84)

    def _collect_one_then_none(b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None:
        if b >= 1:
            return None
        with torch.no_grad():
            olp = m_rl_commit.forward_action_log_probs(ids, targets, None)
        mb = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]))
        return mb, mb

    r_rl_flush = train_online(
        m_rl_commit,
        OnlineRlConfig(
            num_rollout_batches=4,
            peak_lr=1e-3,
            save_every_batches=8,
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        _collect_one_then_none,
        attempt_dir=tmp_path / "rl_dl_flush",
    )
    assert r_rl_flush.stopped_early_reason == "wall_clock_deadline_reached"
    assert r_rl_flush.steps_completed == 2
    assert r_rl_flush.last_boundary_path is not None
    assert Path(r_rl_flush.last_boundary_path).name == "resume_step_000002.pt"
    flush_raw = cast("dict[str, object]", torch.load(r_rl_flush.last_boundary_path, map_location="cpu", weights_only=True))
    flush_snap = cast("dict[str, object]", flush_raw["snapshot"])
    assert int(str(flush_snap["step"])) == 2
    assert int(str(flush_snap["data_cursor"])) == 1

    # Also verify mid-run deadline with `save_every_batches=8` commits unsaved completed updates and halts before remaining batches!
    m_rl_pre = _tiny_model(85)
    pre_now = [-1.0]
    monkeypatch.setattr(
        posttrain_runner_mod,
        "time",
        SimpleNamespace(monotonic=time.monotonic, time=lambda: pre_now[0]),
    )

    def _collect_pre_dl(b: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        if b >= 1:
            pre_now[0] = 1.0
        olp = m_rl_pre.forward_action_log_probs(ids, targets, None).detach()
        mb = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]))
        return mb, mb

    r_rl_pre_flush = train_online(
        m_rl_pre,
        OnlineRlConfig(
            num_rollout_batches=4,
            peak_lr=1e-3,
            save_every_batches=8,
            stop_deadline_unix=0.0,
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        _collect_pre_dl,
        attempt_dir=tmp_path / "rl_pre_dl_flush",
    )
    monkeypatch.undo()
    assert r_rl_pre_flush.stopped_early_reason == "wall_clock_deadline_reached"
    assert r_rl_pre_flush.steps_completed == 4
    assert r_rl_pre_flush.last_boundary_path is not None
    assert Path(r_rl_pre_flush.last_boundary_path).name == "resume_step_000004.pt"

    # P1-11: Absolute `stop_deadline_unix` in the past halts before running a step (or when collect returns None).
    r_pre = run_stage(
        m_cross,
        StageRunConfig(stage="sft", total_steps=2, peak_lr=1e-3, stop_deadline_unix=0.0),
        DistributedContext(),
        lambda _s, _r: [(ids, targets, mask)],
        attempt_dir=tmp_path / "sft_pre_dl",
    )
    assert r_pre.stopped_early_reason == "wall_clock_deadline_reached"
    assert r_pre.steps_completed == 0
    r_rl_pre0 = train_online(
        m_cross,
        OnlineRlConfig(num_rollout_batches=2, peak_lr=1e-3, stop_deadline_unix=0.0),
        DistributedContext(),
        _collect_cross,
        attempt_dir=tmp_path / "rl_pre0_dl",
    )
    assert r_rl_pre0.stopped_early_reason == "wall_clock_deadline_reached"
    assert r_rl_pre0.steps_completed == 0
    r_rl_none = train_online(
        m_cross,
        OnlineRlConfig(num_rollout_batches=2, peak_lr=1e-3),
        DistributedContext(),
        lambda _b, _pv: None,
        attempt_dir=tmp_path / "rl_collect_dl",
    )
    assert r_rl_none.stopped_early_reason == "wall_clock_deadline_reached"
    assert r_rl_none.steps_completed == 0


def test_rl_telemetry_honest_loss_domain_stats_and_cumulative_skips(tmp_path: Path) -> None:
    """Verify skipped batches log loss=None (never stale), record grad_norm/nz_tokens/domain_stats, and keep cumulative skips on resume."""
    import json  # noqa: PLC0415
    from typing import cast  # noqa: PLC0415

    model = _tiny_model(93)
    ids = torch.tensor([[0, 3, 4, 5, 6], [0, 3, 4, 7, 8]], dtype=torch.long)
    targets = torch.tensor([[3, 4, 5, 6, 2], [3, 4, 7, 8, 2]], dtype=torch.long)
    mask = torch.tensor([[False, False, True, True, True], [False, False, True, True, True]], dtype=torch.bool)

    def _collect(b_idx: int, pv: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        with torch.no_grad():
            olp = model.forward_action_log_probs(ids, targets, None)
        # Batch 0: mb1 mixed (math), mb2 constant 0 (tools). Batch 1: both constant 1 (code) -> fully skipped!
        if b_idx == 0:
            mb1 = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 0.0]), torch.tensor([0, 0]), domains=("math", "math"))
            mb2 = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([0.0, 0.0]), torch.tensor([1, 1]), domains=("tools", "tools"))
            return mb1, mb2
        mb_c = OnlineRolloutMinibatch(pv, ids, targets, mask, olp, torch.tensor([1.0, 1.0]), torch.tensor([2, 2]), domains=("code", "code"))
        return mb_c, mb_c

    rl_dir = tmp_path / "rl_tel"
    r1 = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=2, segment_end_batch=1, peak_lr=1e-4, signal_window_groups=0),
        DistributedContext(),
        _collect,
        attempt_dir=rl_dir,
    )
    assert r1.steps_completed == 2
    assert r1.skipped_steps == 1
    assert r1.last_boundary_path is not None

    r2 = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=2, segment_end_batch=2, peak_lr=1e-4, signal_window_groups=0),
        DistributedContext(),
        _collect,
        attempt_dir=rl_dir,
        resume_from=Path(r1.last_boundary_path),
    )
    # Cumulative skipped steps across both segments = 1 (batch 0 mb2) + 2 (batch 1 mb1+mb2) = 3!
    assert r2.steps_completed == 4
    assert r2.skipped_steps == 3

    rows = [
        cast("dict[str, object]", json.loads(line))
        for line in (rl_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2
    assert rows[0]["loss"] is not None
    assert rows[0]["mb_losses"] is not None
    assert rows[0]["nonzero_adv_tokens"] == 6
    assert float(str(rows[0]["grad_norm"])) > 0.0
    ds0 = cast("dict[str, dict[str, object]]", rows[0]["domain_stats"])
    assert ds0["math"]["mixed"] == 1
    assert ds0["tools"]["all_zero"] == 1
    # Fully skipped batch 1 MUST log `loss: None` (never batch 0's stale loss!) and `nonzero_adv_tokens: 0`!
    assert rows[1]["loss"] is None
    assert rows[1]["mb_losses"] == [None, None]
    assert rows[1]["nonzero_adv_tokens"] == 0
    ds1 = cast("dict[str, dict[str, object]]", rows[1]["domain_stats"])
    assert ds1["code"]["all_one"] == 2


@pytest.mark.parametrize("mode", ["dpo", "dpo-mean"])
def test_unchanged_dpo_reference_is_an_exact_tie(tmp_path: Path, mode: PrefLossMode) -> None:
    """Match cached reductions on uneven FP32 responses, including shuffled rows."""
    model = _tiny_model()
    x = torch.randint(3, 48, (8, 32))
    x[:, (0, 16)] = 0
    y = x.roll(-1, 1)
    cm = torch.zeros_like(x, dtype=torch.bool)
    rm = torch.zeros_like(cm)
    cm[:, 2:15] = True
    rm[:, 18:28] = True
    header = ReferenceCacheHeader("model", "tok", "pairs")
    cache = build_reference_score_cache(model, [(x, y, cm, rm)], header)
    order = [4, 0, 5, 3, 2, 7, 6, 1]
    res = run_stage(
        model, StageRunConfig(stage="pref", total_steps=1, peak_lr=1e-5, pair_cfg=PairLossConfig(mode=mode, anchor_lambda=0)),
        DistributedContext(), lambda _s, _r: [(x[order], y[order], cm[order], rm[order], order)],
        attempt_dir=tmp_path, ref_cache=cache, expected_ref_header=header,
    )
    assert res.final_loss == pytest.approx(math.log(2), abs=1e-13)
    row = cast("dict[str, dict[str, float]]", json.loads((tmp_path / "telemetry.jsonl").read_text(encoding="utf-8")))
    assert row["metrics"]["win_rate"] == pytest.approx(0.0, abs=0)
    assert row["metrics"]["margin"] == pytest.approx(0.0, abs=0)


def test_rl_resume_rejects_changed_recipe_before_collecting(tmp_path: Path) -> None:
    model = _tiny_model()
    first = train_online(
        model, OnlineRlConfig(num_rollout_batches=2, input_sha256="original"),
        DistributedContext(), lambda _batch, _version: None, attempt_dir=tmp_path / "original",
    )
    assert first.last_boundary_path

    def collect(_batch: int, _version: int) -> None:
        pytest.fail("collected rollouts with an incompatible recipe")

    with pytest.raises(ValueError, match="input_sha256"):
        _ = train_online(
            model, OnlineRlConfig(num_rollout_batches=2, input_sha256="changed"),
            DistributedContext(), collect, attempt_dir=tmp_path / "changed",
            resume_from=Path(first.last_boundary_path),
        )
