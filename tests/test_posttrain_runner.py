"""Tests for post-training optimizer groups, tiny SFT/Pref overfit, resume identity, probes, and RL guards."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.data.scaling_corpus import sha256_file
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.train import posttrain_runner as posttrain_runner_mod
from aro.train.distributed import CoalescedGradAllReducer, DistributedContext
from aro.train.posttrain_config import sft_execution_policy
from aro.train.posttrain_losses import (
    LossTerms,
    PairLossConfig,
    PairScores,
    PolicyLossConfig,
    advantages,
    masked_nll,
    pair_loss,
    selected_policy_loss,
)
from aro.train.posttrain_runner import (
    OnlineRlConfig,
    OnlineRolloutMinibatch,
    ReferenceCacheHeader,
    ReferenceScoreCache,
    SftContinuation,
    StageRunConfig,
    build_posttrain_optimizer,
    build_reference_score_cache,
    preference_log_probs,
    run_stage,
    set_optimizer_lr,
    step_update,
    train_online,
    verify_reference_cache,
)
from aro.train.posttrain_state import BoundarySnapshot, resume_boundary

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from aro.train.posttrain_losses import PrefLossMode
    from aro.train.posttrain_runner import StageRunResult, StepResult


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


_RL_IDS = torch.tensor([[0, 5, 6, 7, 8], [0, 5, 9, 10, 11]], dtype=torch.long)
_RL_TARGETS = torch.tensor([[5, 6, 7, 8, 2], [5, 9, 10, 11, 2]], dtype=torch.long)
_RL_MASK = torch.tensor([[False, True, True, True, True], [False, True, True, True, True]])


def _param_group(opt: torch.optim.Optimizer, name: str) -> dict[str, object]:
    return next(cast("dict[str, object]", g) for g in opt.param_groups if g["name"] == name)


def _group_param_names(model: AROLanguageModel, opt: torch.optim.Optimizer) -> dict[str, set[str]]:
    names = {id(p): n for n, p in model.named_parameters()}
    return {
        str(cast("dict[str, object]", g)["name"]): {
            names[id(p)] for p in cast("list[torch.nn.Parameter]", cast("dict[str, object]", g)["params"])
        }
        for g in opt.param_groups
    }


def test_optimizer_groups_assign_every_parameter_with_its_own_decay_and_lr() -> None:
    """Only scalar-branch matrices decay, and `token_emb` keeps its slower LR separate from `log_gamma`."""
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
    members = _group_param_names(m, opt)
    assert set(members) == {"decay", "embedding", "res_alpha", "role_pairs", "radial_metric", "no_decay"}
    assert sum(len(names) for names in members.values()) == len(list(m.parameters()))
    assert set().union(*members.values()) == {n for n, _ in m.named_parameters()}
    assert members["embedding"] == {"token_emb"}
    assert members["res_alpha"] == {
        f"layers.{i}.{block}.scalar_branch.res_alpha_s" for i in range(2) for block in ("attn", "geom_ffn")
    }
    assert members["role_pairs"] == {f"layers.{i}.attn.w_role_pairs" for i in range(2)}
    assert members["radial_metric"] == {
        f"layers.{i}.attn.{name}"
        for i in range(2)
        for name in ("log_gamma_time", "time_ruler_tau_raw", "radial_kernel.beta_raw")
    }
    # Weight decay may only shrink the dense scalar matrices, never the geometric maps, gains or norms.
    assert members["decay"] == {
        n for n, p in m.named_parameters() if n.endswith(".weight") and p.ndim == 2
    }
    assert "log_gamma" in members["no_decay"]

    lr_scales = {"decay": 1.0, "embedding": 0.25, "res_alpha": 0.2, "role_pairs": 0.4, "radial_metric": 0.5, "no_decay": 1.0}
    for name, scale in lr_scales.items():
        group = _param_group(opt, name)
        assert group["weight_decay"] == pytest.approx(0.01 if name == "decay" else 0.0)
        assert group["lr"] == pytest.approx(scale * 1e-4)
    set_optimizer_lr(opt, 2e-4)
    for name, scale in lr_scales.items():
        assert _param_group(opt, name)["lr"] == pytest.approx(scale * 2e-4)


def test_optimizer_omits_frozen_parameters_and_empty_groups() -> None:
    m = _tiny_model()
    m.token_emb.requires_grad = False
    members = _group_param_names(m, build_posttrain_optimizer(m, lr=1e-3))
    assert "embedding" not in members
    assert set().union(*members.values()) == {n for n, _ in m.named_parameters()} - {"token_emb"}


def test_run_stage_forwards_every_lr_scale_and_weight_decay_to_the_optimizer(tmp_path: Path) -> None:
    x = torch.tensor([[0, 4, 5, 6]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 2]], dtype=torch.long)
    mask = torch.tensor([[False, True, True, True]])
    res = run_stage(
        _tiny_model(23),
        StageRunConfig(
            stage="sft",
            total_steps=2,
            peak_lr=1e-4,
            weight_decay=0.03,
            emb_lr_scale=0.125,
            radial_lr_scale=0.75,
            res_alpha_lr_scale=0.25,
            role_pairs_lr_scale=0.5,
        ),
        DistributedContext(),
        lambda _s, _r: [(x, y, mask)],
        attempt_dir=tmp_path,
    )
    assert res.last_boundary_path is not None
    saved = cast("dict[str, object]", torch.load(res.last_boundary_path, map_location="cpu", weights_only=True))
    saved_opt = cast("dict[str, object]", saved["optimizer_state"])
    groups = {str(g["name"]): g for g in cast("list[dict[str, object]]", saved_opt["param_groups"])}
    assert groups["decay"]["weight_decay"] == pytest.approx(0.03)
    lrs = {name: float(str(g["lr"])) for name, g in groups.items()}
    assert lrs == pytest.approx({
        "decay": 1e-4,
        "embedding": 0.125e-4,
        "radial_metric": 0.75e-4,
        "res_alpha": 0.25e-4,
        "role_pairs": 0.5e-4,
        "no_decay": 1e-4,
    })


def test_sft_overfits_one_tiny_batch(tmp_path: Path) -> None:
    x = torch.tensor([[0, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 2]], dtype=torch.long)
    mask = torch.tensor([[False, False, True, True, True, True, True, True]])
    res = run_stage(
        _tiny_model(31),
        StageRunConfig(stage="sft", total_steps=6, peak_lr=1e-2),
        DistributedContext(),
        lambda _s, _r: [(x, y, mask)],
        attempt_dir=tmp_path,
    )
    assert res.losses[-1] < 0.75 * res.losses[0]


def test_sft_resume_and_segments_match_the_uninterrupted_run_exactly(tmp_path: Path) -> None:
    """Changing batches and populated AdamW state expose any state that a restart loses."""
    mask = torch.tensor([[False, False, True, True, True, True, True, True]])
    batches = [
        (
            torch.tensor([[0, 4 + s, 5 + s, 6 + s, 7 + s, 8 + s, 9 + s, 10 + s]], dtype=torch.long),
            torch.tensor([[4 + s, 5 + s, 6 + s, 7 + s, 8 + s, 9 + s, 10 + s, 2]], dtype=torch.long),
            mask,
        )
        for s in range(4)
    ]

    def run(
        attempt: str, *, save_every: int = 0, segment_end: int | None = None, resume_from: Path | None = None
    ) -> tuple[StageRunResult, list[torch.Tensor]]:
        # A restarted process begins from other weights, so only the checkpoint can supply the right ones.
        model = _tiny_model(41 if resume_from is None else 42)
        res = run_stage(
            model,
            StageRunConfig(
                stage="sft",
                total_steps=4,
                segment_end_step=segment_end,
                peak_lr=5e-3,
                save_every=save_every,
                parent_sha256="p_sha",
                input_sha256="in_sha",
                lineage_sha256="lin2",
            ),
            DistributedContext(),
            lambda s, _r: [batches[s]],
            attempt_dir=tmp_path / attempt,
            resume_from=resume_from,
        )
        return res, [p.detach() for p in model.parameters()]

    full, full_params = run("full", save_every=2)
    assert full.steps_completed == 4
    assert full.consumed_tokens == 4 * 8
    assert full.scored_tokens == 4 * 6
    assert full.final_infer_checkpoint_path is not None
    assert full.final_infer_sha256 == sha256_file(Path(full.final_infer_checkpoint_path))
    ckpt_step2 = tmp_path / "full" / "resume_step_000002.pt"
    assert ckpt_step2.is_file()

    seg1, _ = run("segmented", segment_end=2)
    assert seg1.steps_completed == 2
    assert seg1.last_boundary_path is not None

    for attempt, resume_from in (("segmented", Path(seg1.last_boundary_path)), ("restarted", ckpt_step2)):
        tail, tail_params = run(attempt, resume_from=resume_from)
        assert tail.steps_completed == 4
        assert tail.losses == full.losses[2:]
        assert (tail.consumed_tokens, tail.scored_tokens) == (full.consumed_tokens, full.scored_tokens)
        torch.testing.assert_close(tail_params, full_params, rtol=0.0, atol=0.0)


def test_resume_boundary_rejects_another_run_without_loading_it(tmp_path: Path) -> None:
    """Every identity field of a saved boundary is checked before the caller's weights change."""
    batch = (
        torch.tensor([[0, 4, 5, 6]], dtype=torch.long),
        torch.tensor([[4, 5, 6, 2]], dtype=torch.long),
        torch.tensor([[False, True, True, True]]),
    )
    saved = run_stage(
        _tiny_model(41),
        StageRunConfig(
            stage="sft", total_steps=1, peak_lr=5e-3, parent_sha256="p_sha", input_sha256="in_sha", lineage_sha256="lin2"
        ),
        DistributedContext(),
        lambda _s, _r: [batch],
        attempt_dir=tmp_path,
    )
    assert saved.last_boundary_path is not None
    model = _tiny_model(42)
    opt = build_posttrain_optimizer(model, lr=5e-3)
    before = [p.detach().clone() for p in model.parameters()]

    def resume(stage: str = "sft", *, lineage: str = "lin2", parent: str = "p_sha", input_sha: str = "in_sha") -> None:
        _ = resume_boundary(
            Path(str(saved.last_boundary_path)),
            model,
            opt,
            dev=torch.device("cpu"),
            expected_stage=stage,
            expected_lineage_sha256=lineage,
            expected_parent_sha256=parent,
            expected_input_sha256=input_sha,
        )

    with pytest.raises(ValueError, match="checkpoint stage 'sft' != expected 'pref'"):
        resume("pref")
    with pytest.raises(ValueError, match="checkpoint lineage lin2 != expected wrong"):
        resume(lineage="wrong")
    with pytest.raises(ValueError, match="checkpoint parent_sha256 p_sha != expected wrong"):
        resume(parent="wrong")
    with pytest.raises(ValueError, match="checkpoint input_sha256 in_sha != expected wrong"):
        resume(input_sha="wrong")
    torch.testing.assert_close([p.detach() for p in model.parameters()], before, rtol=0.0, atol=0.0)
    resume()


def test_paid_resume_verifies_bytes_and_cursor_before_restoring_weights(tmp_path: Path) -> None:
    directory = tmp_path / "first"
    result = run_stage(
        _tiny_model(41), StageRunConfig(stage="sft", total_steps=2, segment_end_step=1, peak_lr=0.002),
        DistributedContext(), lambda _s, _r: [(_RL_IDS, _RL_TARGETS, _RL_MASK)],
        attempt_dir=directory, runs_root=tmp_path,
    )
    assert result.last_boundary_path
    path = Path(result.last_boundary_path)
    pointer = directory / "latest_boundary.json"
    sidecar = path.with_suffix(".meta.json")
    key = sha256_file(pointer)
    initial = _tiny_model(42)
    before = [p.detach().clone() for p in initial.parameters()]
    opt = build_posttrain_optimizer(initial, lr=0.002)

    def restore(identity: str) -> None:
        _ = resume_boundary(
            path, initial, opt, dev=torch.device("cpu"), expected_stage="sft", expected_pointer_sha256=identity,
        )

    with pytest.raises(ValueError, match="pointer changed"):
        restore("0" * 64)
    raw = path.read_bytes()
    _ = path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="resume bytes"):
        restore(key)
    _ = path.write_bytes(raw)
    record = _read_json(sidecar)
    cast("dict[str, object]", record["snapshot"])["step"] = 2
    _ = sidecar.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checkpoint pair"):
        restore(key)
    original = pointer.read_bytes()
    altered = {**_read_json(pointer), "snapshot": record["snapshot"]}
    _ = pointer.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="resume snapshot"):
        restore(sha256_file(pointer))
    torch.testing.assert_close([p.detach() for p in initial.parameters()], before, rtol=0.0, atol=0.0)
    assert not opt.state
    _ = pointer.write_bytes(original)
    record["snapshot"] = _read_json(pointer)["snapshot"]
    _ = sidecar.write_text(json.dumps(record))
    restore(key)
    assert opt.state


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


def test_dpo_reference_cache_scores_match_the_model_and_drive_training(tmp_path: Path) -> None:
    """Cached branch sums equal the model's own log-probabilities, and DPO then widens the preference margin."""
    model = _tiny_model(51)
    x = torch.tensor([[0, 4, 5, 6, 0, 4, 7, 8]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 2, 4, 7, 8, 2]], dtype=torch.long)
    cm = torch.tensor([[False, True, True, True, False, False, False, False]])
    rm = torch.tensor([[False, False, False, False, False, True, True, False]])
    with torch.no_grad():
        token_lp = model.forward_pure_probs(x).double().log().gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]

    header = ReferenceCacheHeader("sft_sha", "tok_sha", "pairs_sha")
    cache = build_reference_score_cache(model, [(x, y, cm, rm)], header, chunk_size=4)
    assert cache.chosen_sums == pytest.approx([float(token_lp[1:4].sum())], rel=1e-5)
    assert cache.rejected_sums == pytest.approx([float(token_lp[5:7].sum())], rel=1e-5)
    assert (cache.chosen_counts, cache.rejected_counts) == ((3,), (2,))

    res = run_stage(
        model,
        StageRunConfig(
            stage="pref", total_steps=3, peak_lr=3e-3, pair_cfg=PairLossConfig(mode="dpo", anchor_lambda=0.0)
        ),
        DistributedContext(),
        lambda _s, _r: [(x, y, cm, rm, [0])],
        attempt_dir=tmp_path / "dpo",
        ref_cache=cache,
    )
    assert res.losses[0] == pytest.approx(math.log(2))
    assert res.losses[2] < res.losses[1] < res.losses[0]


@pytest.mark.parametrize("field", ["sft_sha256", "tokenizer_sha256", "pairs_sha256"])
def test_reference_cache_rejects_each_changed_identity_field(field: str) -> None:
    header = ReferenceCacheHeader("sft_sha", "tok_sha", "pairs_sha")
    cache = ReferenceScoreCache(header, (-1.0,), (3,), (-2.0,), (2,))
    verify_reference_cache(cache, header)
    with pytest.raises(ValueError, match="Stale reference score cache"):
        verify_reference_cache(cache, replace(header, **{field: "other"}))


def _update(
    model: AROLanguageModel,
    opt: torch.optim.Optimizer,
    microbatches: Sequence[object],
    compute_terms: Callable[[object], LossTerms],
) -> StepResult:
    reducer = CoalescedGradAllReducer([p for p in model.parameters() if p.requires_grad], torch.device("cpu"))
    return step_update(model, opt, reducer, DistributedContext(), microbatches, compute_terms)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("no_signal", "no_signal"),
        ("nan_loss", "nonfinite"),
        ("nan_loss_without_signal", "nonfinite"),
        ("nan_beside_finite", "nonfinite"),
        ("inf_gradient", "nonfinite"),
        ("gradient_norm_overflows_fp32", "nonfinite"),
    ],
)
def test_step_update_skip_leaves_weights_and_optimizer_untouched(case: str, reason: str) -> None:
    """Each loss reaches the weights, so applying the rejected update would move them."""
    m = _tiny_model(61)
    opt = build_posttrain_optimizer(m, lr=1e-2)
    before = [p.detach().clone() for p in m.parameters()]
    one = torch.tensor(1.0)
    finite = LossTerms(m.log_gamma * 1.0, one, has_signal=True, metrics={})
    batches: dict[str, list[LossTerms]] = {
        "no_signal": [LossTerms(m.log_gamma * 1.0, one, has_signal=False, metrics={})],
        "nan_loss": [LossTerms(m.log_gamma * float("nan"), one, has_signal=True, metrics={})],
        "nan_loss_without_signal": [
            LossTerms(m.log_gamma * float("nan"), torch.tensor(0.0), has_signal=False, metrics={})
        ],
        "nan_beside_finite": [finite, LossTerms(m.log_gamma * float("nan"), one, has_signal=True, metrics={})],
        # The value is `sqrt(0) == 0`, but its derivative is infinite.
        "inf_gradient": [
            LossTerms(torch.sqrt(m.log_gamma - m.log_gamma.detach()), one, has_signal=True, metrics={})
        ],
        # Every gradient entry is a finite 1e38, but their L2 norm does not fit in FP32.
        "gradient_norm_overflows_fp32": [
            LossTerms(
                torch.stack([((p - p.detach()) * 1.0e38).sum() for p in m.parameters()]).sum(),
                one,
                has_signal=True,
                metrics={},
            )
        ],
    }
    res = _update(m, opt, batches[case], lambda terms: cast("LossTerms", terms))
    assert res.stepped is False
    assert res.skipped_reason == reason
    assert not opt.state
    torch.testing.assert_close([p.detach() for p in m.parameters()], before, rtol=0.0, atol=0.0)


def test_step_update_clips_a_gradient_whose_square_overflows_fp32() -> None:
    m = _tiny_model(61)
    opt = build_posttrain_optimizer(m, lr=1e-2)
    res = _update(m, opt, [0], lambda _: LossTerms(m.log_gamma * 4.0e20, torch.tensor(4.0), has_signal=True, metrics={}))
    assert res.stepped is True
    assert res.grad_norm == pytest.approx(1.0e20)
    assert m.log_gamma.grad is not None
    assert float(m.log_gamma.grad) == pytest.approx(1.0)


def test_step_update_weights_uneven_sft_microbatches_by_token() -> None:
    """One token at NLL 1 and nine at NLL 3 average to 2.8, not to the mean of microbatch means (2.0)."""
    m = _tiny_model(61)
    opt = build_posttrain_optimizer(m, lr=1e-2)
    res = _update(
        m,
        opt,
        [torch.tensor([-1.0]), torch.full((9,), -3.0)],
        lambda lp: masked_nll(cast("torch.Tensor", lp) + m.log_gamma * 0.0),
    )
    assert res.stepped
    assert res.metrics["scored_tokens"] == pytest.approx(10.0)
    assert res.metrics["masked_nll"] == pytest.approx(2.8)
    assert res.loss == pytest.approx(2.8)


@pytest.mark.parametrize("connected", [True, False])
def test_step_update_steps_on_zero_or_missing_gradients(*, connected: bool) -> None:
    m = _tiny_model(61)
    opt = build_posttrain_optimizer(m, lr=1e-2)
    numerator = m.log_gamma * 0.0 if connected else torch.tensor(0.0, requires_grad=True)
    res = _update(m, opt, [0], lambda _: LossTerms(numerator, torch.tensor(1.0), has_signal=True, metrics={}))
    assert res.stepped is True
    assert res.grad_norm == pytest.approx(0.0)


def test_nonfinite_sft_update_halts_without_a_promotable_checkpoint(tmp_path: Path) -> None:
    """Weights that break after a good saved step stop the run at that step and withdraw its checkpoint."""
    model = _tiny_model(67)
    batch = (torch.tensor([[0, 5, 6]]), torch.tensor([[5, 6, 2]]), torch.tensor([[False, True, True]]))

    def batch_fn(step: int, _rank: int) -> list[object]:
        if step == 1:
            with torch.no_grad():
                _ = model.log_gamma.fill_(float("nan"))
        return [batch]

    res = run_stage(
        model,
        StageRunConfig(stage="sft", total_steps=3, peak_lr=1e-3, save_every=1),
        DistributedContext(),
        batch_fn,
        attempt_dir=tmp_path,
    )
    assert res.stopped_early_reason == "nonfinite_update_detected"
    assert res.steps_completed == 1
    assert res.final_infer_checkpoint_path is None
    assert res.final_infer_sha256 == ""
    assert sorted(p.name for p in tmp_path.glob("resume_step_*.pt")) == ["resume_step_000001.pt"]


def test_sft_batch_without_scored_tokens_is_skipped(tmp_path: Path) -> None:
    res = run_stage(
        _tiny_model(71),
        StageRunConfig(stage="sft", total_steps=1, peak_lr=1e-3),
        DistributedContext(),
        lambda _s, _r: [(_RL_IDS, _RL_TARGETS, torch.zeros_like(_RL_MASK))],
        attempt_dir=tmp_path,
    )
    assert (res.steps_completed, res.skipped_steps, res.losses) == (1, 1, ())


def _on_policy_minibatch(
    model: AROLanguageModel, policy_version: int, rewards: tuple[float, float] = (1.0, 0.0)
) -> OnlineRolloutMinibatch:
    """Return one two-sample group with 8 action tokens, scored by the current policy."""
    with torch.no_grad():
        old_lp = model.forward_action_log_probs(_RL_IDS, _RL_TARGETS, None)
    return OnlineRolloutMinibatch(
        policy_version, _RL_IDS, _RL_TARGETS, _RL_MASK, old_lp, torch.tensor(rewards), torch.tensor([0, 0])
    )


def _collector(
    model: AROLanguageModel, rewards: tuple[float, float] = (1.0, 0.0)
) -> Callable[[int, int], tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]]:
    def collect(_batch: int, policy_version: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        mb = _on_policy_minibatch(model, policy_version, rewards)
        return mb, mb

    return collect


def _diverging_config(
    *, guard_limit: int, segment_end_batch: int | None = None, lineage_sha256: str = ""
) -> OnlineRlConfig:
    """Pair a huge LR with a tight clip range, so every second minibatch violates the guard."""
    return OnlineRlConfig(
        num_rollout_batches=4,
        segment_end_batch=segment_end_batch,
        peak_lr=5e-1,
        lineage_sha256=lineage_sha256,
        policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, clip_low=0.999, clip_high=1.001),
        max_clip_frac=0.0,
        consecutive_guard_limit=guard_limit,
    )


def _read_json(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))


def _saved_snapshot(boundary_path: str | None) -> dict[str, object]:
    assert boundary_path is not None
    raw = cast("dict[str, object]", torch.load(boundary_path, map_location="cpu", weights_only=True))
    return cast("dict[str, object]", raw["snapshot"])


def test_rl_kl_penalty_is_the_exact_divergence_from_the_reference(tmp_path: Path) -> None:
    """Constant rewards leave only the KL term, so the first loss is `kl_coeff * sum(KL) / (rows * H)`."""
    model, ref = _tiny_model(71), _tiny_model(72)
    with torch.no_grad():
        p = model.forward_pure_probs(_RL_IDS)[_RL_MASK].double()
        q = ref.forward_pure_probs(_RL_IDS)[_RL_MASK].double()
    kl_sum = float((p * (p.log() - q.log())).sum())
    assert kl_sum > 0.1
    res = train_online(
        model,
        OnlineRlConfig(
            num_rollout_batches=1,
            peak_lr=1e-4,
            policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, kl_coeff=0.25),
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        _collector(model, rewards=(1.0, 1.0)),
        attempt_dir=tmp_path,
        ref_model=ref,
    )
    assert res.skipped_steps == 0
    assert res.losses[0] == pytest.approx(0.25 * kl_sum / (2 * 16), rel=1e-4)


def test_rl_resume_matches_the_uninterrupted_run_exactly(tmp_path: Path) -> None:
    ref = _tiny_model(72)

    def run(
        model: AROLanguageModel, attempt: str, *, segment_end: int | None = None, resume_from: str | None = None
    ) -> StageRunResult:
        return train_online(
            model,
            OnlineRlConfig(
                num_rollout_batches=3,
                segment_end_batch=segment_end,
                peak_lr=1e-3,
                policy_cfg=PolicyLossConfig(mode="dr_grpo", action_budget_h=16, kl_coeff=0.01),
                max_clip_frac=1.0,
                max_sampled_kl=10.0,
            ),
            DistributedContext(),
            _collector(model),
            attempt_dir=tmp_path / attempt,
            ref_model=ref,
            resume_from=None if resume_from is None else Path(resume_from),
        )

    full_model, restarted_model = _tiny_model(71), _tiny_model(73)
    full = run(full_model, "full")
    first = run(_tiny_model(71), "first", segment_end=2)
    assert (first.steps_completed, first.consumed_tokens) == (4, 4 * 8)
    rest = run(restarted_model, "rest", resume_from=first.last_boundary_path)
    assert (rest.steps_completed, rest.consumed_tokens, rest.sampled_tokens) == (6, 6 * 8, 6 * 8)
    assert first.losses + rest.losses == full.losses
    torch.testing.assert_close(restarted_model.state_dict(), full_model.state_dict(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("bad_position", [0, 1])
@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("nan_behavior", "Non-finite behavior"),
        ("stale_version", "Stale policy version"),
        ("off_policy_behavior", "replay ratio error"),
    ],
)
def test_rl_validates_both_minibatches_before_the_first_update(
    tmp_path: Path, fault: str, error: str, bad_position: int
) -> None:
    model = _tiny_model(71)
    before = [p.detach().clone() for p in model.parameters()]

    def collect(_batch: int, policy_version: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        good = _on_policy_minibatch(model, policy_version)
        bad = {
            "nan_behavior": replace(good, old_lp=torch.full_like(good.old_lp, float("nan"))),
            "stale_version": replace(good, policy_version=policy_version + 99),
            "off_policy_behavior": replace(good, old_lp=torch.full_like(good.old_lp, -20.0)),
        }[fault]
        return (bad, good) if bad_position == 0 else (good, bad)

    with pytest.raises(ValueError, match=error):
        _ = train_online(
            model, OnlineRlConfig(num_rollout_batches=1, peak_lr=1e-2), DistributedContext(), collect, attempt_dir=tmp_path
        )
    torch.testing.assert_close([p.detach() for p in model.parameters()], before, rtol=0.0, atol=0.0)


def test_rl_kl_penalty_requires_a_reference_model(tmp_path: Path) -> None:
    model = _tiny_model(71)
    with pytest.raises(ValueError, match="requires a frozen stage-entry ref_model"):
        _ = train_online(
            model,
            OnlineRlConfig(num_rollout_batches=1, policy_cfg=PolicyLossConfig(kl_coeff=0.01)),
            DistributedContext(),
            _collector(model),
            attempt_dir=tmp_path,
        )


def test_rl_divergence_guard_rolls_back_to_the_weights_before_the_streak(tmp_path: Path) -> None:
    model = _tiny_model(79)
    before = [p.detach().clone() for p in model.parameters()]
    res = train_online(
        model, _diverging_config(guard_limit=2), DistributedContext(), _collector(model), attempt_dir=tmp_path
    )
    assert res.stopped_early_reason == "rl_divergence_guard_triggered"
    assert res.steps_completed == 0
    torch.testing.assert_close([p.detach() for p in model.parameters()], before, rtol=0.0, atol=0.0)


def test_rl_divergence_streak_spans_segments_and_repeated_recoveries(tmp_path: Path) -> None:
    """Two violations in one segment and one in the next return to step 0, and each recovery halves the LR."""
    model = _tiny_model(81)
    before = [p.detach().clone() for p in model.parameters()]
    ctx = DistributedContext()
    seg_dir = tmp_path / "segments"
    seg1 = train_online(
        model, _diverging_config(guard_limit=3, segment_end_batch=2), ctx, _collector(model), attempt_dir=seg_dir
    )
    assert seg1.stopped_early_reason is None
    assert seg1.steps_completed == 4
    assert seg1.last_boundary_path is not None
    seg2 = train_online(
        model,
        _diverging_config(guard_limit=3),
        ctx,
        _collector(model),
        attempt_dir=seg_dir,
        resume_from=Path(seg1.last_boundary_path),
    )
    assert seg2.stopped_early_reason == "rl_divergence_guard_triggered"
    assert seg2.steps_completed == 0
    torch.testing.assert_close([p.detach() for p in model.parameters()], before, rtol=0.0, atol=0.0)
    latest = _read_json(seg_dir / "latest_boundary.json")
    assert latest["resume_path"] == "recovery_step_000000_from_000006.pt"
    snapshot = cast("dict[str, object]", latest["snapshot"])
    assert snapshot["bad_second_mb_streak"] == 0
    assert snapshot["lr_scale"] == pytest.approx(0.5)
    failure = _read_json(seg_dir / "failed_attempts" / "divergent_step_000006.json")
    assert (failure["failed_step"], failure["restored_step"], failure["bad_second_mb_streak"]) == (6, 0, 3)

    assert seg2.last_boundary_path is not None
    retry_dir = tmp_path / "retry"
    retry = train_online(
        model,
        _diverging_config(guard_limit=2),
        ctx,
        _collector(model),
        attempt_dir=retry_dir,
        resume_from=Path(seg2.last_boundary_path),
    )
    assert retry.stopped_early_reason == "rl_divergence_guard_triggered"
    assert retry.recommended_lr_scale == pytest.approx(0.25)
    assert retry.last_boundary_path is not None
    recovery = Path(retry.last_boundary_path)
    assert recovery.parent == retry_dir
    sidecar = _read_json(recovery.with_suffix(".meta.json"))
    assert sidecar["resume_sha256"] == sha256_file(recovery)
    assert sidecar["infer_sha256"] == sha256_file(retry_dir / "checkpoint_step_000000.pt")


@pytest.mark.parametrize(("damage", "error"), [("corrupt", "Corrupt pre-streak"), ("missing", "Missing persisted pre-streak")])
def test_rl_mid_streak_resume_requires_the_intact_clean_boundary(tmp_path: Path, damage: str, error: str) -> None:
    model = _tiny_model(81)
    seg1 = train_online(
        model,
        _diverging_config(guard_limit=3, segment_end_batch=2),
        DistributedContext(),
        _collector(model),
        attempt_dir=tmp_path,
    )
    assert seg1.last_boundary_path is not None
    clean = tmp_path / "resume_step_000000.pt"
    if damage == "corrupt":
        _ = clean.write_bytes(clean.read_bytes() + b"corrupt")
    else:
        clean.unlink()
    with pytest.raises(ValueError, match=error):
        _ = train_online(
            model,
            _diverging_config(guard_limit=3),
            DistributedContext(),
            _collector(model),
            attempt_dir=tmp_path,
            resume_from=Path(seg1.last_boundary_path),
        )


def test_rl_zero_signal_guard_halts_once_the_window_fills_and_commits_that_step(tmp_path: Path) -> None:
    """Each batch adds two constant-reward groups, so a four-group window stops the run after two batches."""
    model = _tiny_model(71)
    res = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=8, peak_lr=1e-3, signal_window_groups=4, min_mixed_group_frac=0.10),
        DistributedContext(),
        _collector(model, rewards=(1.0, 1.0)),
        attempt_dir=tmp_path,
    )
    assert res.stopped_early_reason == "rl_zero_signal_guard_triggered"
    assert res.steps_completed == 4
    latest = _read_json(tmp_path / "latest_boundary.json")
    assert cast("dict[str, object]", latest["snapshot"])["step"] == 4
    assert len((tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_rl_constant_reward_batch_counts_sampled_but_not_consumed_tokens(tmp_path: Path) -> None:
    model = _tiny_model(71)
    before = [p.detach().clone() for p in model.parameters()]
    res = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=1, peak_lr=1e-3),
        DistributedContext(),
        _collector(model, rewards=(1.0, 1.0)),
        attempt_dir=tmp_path,
    )
    assert (res.steps_completed, res.skipped_steps) == (2, 2)
    assert (res.consumed_tokens, res.sampled_tokens) == (0, 2 * 8)
    torch.testing.assert_close([p.detach() for p in model.parameters()], before, rtol=0.0, atol=0.0)


class _FakeClock:
    """Stand in for the `time` module in the runner; only a test advances it."""

    def __init__(self) -> None:
        self.now: float = 0.0

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _FakeClock:
    fake = _FakeClock()
    monkeypatch.setattr(posttrain_runner_mod, "time", fake)
    return fake


def test_sft_deadline_during_a_step_commits_that_step_with_spend_and_rng(tmp_path: Path, clock: _FakeClock) -> None:
    def batch_fn(_step: int, _rank: int) -> list[object]:
        clock.now += 1800.0
        return [(_RL_IDS, _RL_TARGETS, _RL_MASK)]

    res = run_stage(
        _tiny_model(82),
        StageRunConfig(
            stage="sft", total_steps=4, peak_lr=1e-3, stop_deadline_unix=1000.0, checkpoint_interval_s=0.0, hourly_usd_rate=18.0
        ),
        DistributedContext(),
        batch_fn,
        attempt_dir=tmp_path,
    )
    assert res.stopped_early_reason == "wall_clock_deadline_reached"
    assert res.steps_completed == 1
    snapshot = _saved_snapshot(res.last_boundary_path)
    assert snapshot["step"] == 1
    assert snapshot["spend_usd"] == pytest.approx(9.0)
    saved = cast("dict[str, object]", torch.load(str(res.last_boundary_path), map_location="cpu", weights_only=True))
    rng = cast("dict[str, dict[str, object]]", saved["per_rank_rng_states"])
    assert set(rng) == {"0"}
    assert torch.equal(cast("torch.Tensor", rng["0"]["torch_cpu_rng_state"]), torch.get_rng_state())


@pytest.mark.parametrize("expiring_batch", [0, 1])
def test_rl_deadline_during_a_batch_commits_every_completed_update(
    tmp_path: Path, clock: _FakeClock, expiring_batch: int
) -> None:
    model = _tiny_model(85)

    def collect(batch: int, policy_version: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch]:
        if batch == expiring_batch:
            clock.now += 1800.0
        mb = _on_policy_minibatch(model, policy_version)
        return mb, mb

    res = train_online(
        model,
        OnlineRlConfig(
            num_rollout_batches=4,
            peak_lr=1e-3,
            save_every_batches=8,
            stop_deadline_unix=1000.0,
            checkpoint_interval_s=0.0,
            hourly_usd_rate=18.0,
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        DistributedContext(),
        collect,
        attempt_dir=tmp_path,
    )
    batches = expiring_batch + 1
    assert res.stopped_early_reason == "wall_clock_deadline_reached"
    assert res.steps_completed == 2 * batches
    snapshot = _saved_snapshot(res.last_boundary_path)
    assert (snapshot["step"], snapshot["data_cursor"]) == (2 * batches, batches)
    assert snapshot["spend_usd"] == pytest.approx(9.0)


def test_rl_truncated_rollout_commits_the_updates_before_it(tmp_path: Path) -> None:
    """A collector returns `None` when the deadline cuts sampling short."""
    model = _tiny_model(84)

    def collect(batch: int, policy_version: int) -> tuple[OnlineRolloutMinibatch, OnlineRolloutMinibatch] | None:
        if batch >= 1:
            return None
        mb = _on_policy_minibatch(model, policy_version)
        return mb, mb

    res = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=4, peak_lr=1e-3, save_every_batches=8, max_clip_frac=1.0, max_sampled_kl=10.0),
        DistributedContext(),
        collect,
        attempt_dir=tmp_path,
    )
    assert res.stopped_early_reason == "wall_clock_deadline_reached"
    assert res.steps_completed == 2
    snapshot = _saved_snapshot(res.last_boundary_path)
    assert (snapshot["step"], snapshot["data_cursor"]) == (2, 1)


def test_rl_first_rollout_truncated_reports_the_deadline_with_no_steps(tmp_path: Path) -> None:
    res = train_online(
        _tiny_model(84),
        OnlineRlConfig(num_rollout_batches=2, peak_lr=1e-3),
        DistributedContext(),
        lambda _batch, _version: None,
        attempt_dir=tmp_path,
    )
    assert res.stopped_early_reason == "wall_clock_deadline_reached"
    assert res.steps_completed == 0


def test_expired_deadline_stops_both_runners_before_they_request_data(tmp_path: Path) -> None:
    model = _tiny_model(81)

    def no_batch(_step: int, _rank: int) -> list[object]:
        pytest.fail("requested an SFT batch after the deadline")

    def no_rollout(_batch: int, _version: int) -> None:
        pytest.fail("collected rollouts after the deadline")

    sft = run_stage(
        model,
        StageRunConfig(stage="sft", total_steps=2, peak_lr=1e-3, stop_deadline_unix=0.0),
        DistributedContext(),
        no_batch,
        attempt_dir=tmp_path / "sft",
    )
    rl = train_online(
        model,
        OnlineRlConfig(num_rollout_batches=2, peak_lr=1e-3, stop_deadline_unix=0.0),
        DistributedContext(),
        no_rollout,
        attempt_dir=tmp_path / "rl",
    )
    for res in (sft, rl):
        assert res.stopped_early_reason == "wall_clock_deadline_reached"
        assert res.steps_completed == 0


def test_rl_update_is_invariant_to_microbatch_partition() -> None:
    """A constant-reward group keeps its share of the denominator whether or not it is a separate microbatch."""
    m_comb = _tiny_model(83).double()
    m_part = _tiny_model(83).double()
    ids, targets, mask = (torch.cat([t, t]) for t in (_RL_IDS, _RL_TARGETS, _RL_MASK))
    rewards = torch.tensor([1.0, 0.0, 1.0, 1.0])
    group_ids = torch.tensor([0, 0, 1, 1])
    with torch.no_grad():
        old_lp = m_comb.forward_action_log_probs(ids, targets, None)

    def run(model: AROLanguageModel, rows: list[object]) -> StepResult:
        def terms(item: object) -> LossTerms:
            sel = cast("slice", item)
            return selected_policy_loss(
                model.forward_action_log_probs(ids[sel], targets[sel], mask[sel]),
                old_lp[sel][mask[sel]],
                advantages(rewards[sel], group_ids[sel], mode="dr_grpo"),
                mask[sel],
                None,
                PolicyLossConfig(mode="dr_grpo", action_budget_h=10),
            )

        return _update(model, build_posttrain_optimizer(model, lr=1e-2), rows, terms)

    combined = run(m_comb, [slice(0, 4)])
    split = run(m_part, [slice(0, 2), slice(2, 4)])
    assert combined.stepped
    assert combined.global_count == pytest.approx(4 * 10)
    assert split.global_count == pytest.approx(4 * 10)
    assert split.loss == pytest.approx(combined.loss, abs=1e-12)
    assert split.grad_norm == pytest.approx(combined.grad_norm, rel=1e-12)
    torch.testing.assert_close(m_part.state_dict(), m_comb.state_dict(), atol=1e-12, rtol=1e-12)


def test_rl_recovery_in_a_new_attempt_dir_resumes_at_half_lr(tmp_path: Path) -> None:
    """The recovery checkpoint alone carries the halved LR, since the resuming config still asks for the full one."""
    from tools.modal_posttrain import LocalVolumeProbe  # noqa: PLC0415

    model = _tiny_model(81)
    ctx = DistributedContext()
    att1, att2, att3 = (tmp_path / name for name in ("att_1", "att_2", "att_3"))
    r1 = train_online(
        model,
        _diverging_config(guard_limit=3, segment_end_batch=2, lineage_sha256="lin_cross_rl"),
        ctx,
        _collector(model),
        attempt_dir=att1,
        runs_root=tmp_path,
    )
    assert r1.last_boundary_path is not None
    r2 = train_online(
        model,
        _diverging_config(guard_limit=3, lineage_sha256="lin_cross_rl"),
        ctx,
        _collector(model),
        attempt_dir=att2,
        resume_from=Path(r1.last_boundary_path),
        runs_root=tmp_path,
    )
    assert r2.stopped_early_reason == "rl_divergence_guard_triggered"
    assert r2.recommended_lr_scale == pytest.approx(0.5)
    latest = _read_json(att2 / "latest_boundary.json")
    assert latest["path_base"] == "runs_root"
    assert latest["resume_path"] == "att_2/recovery_step_000000_from_000006.pt"
    recovery = tmp_path / str(latest["resume_path"])
    assert r2.last_boundary_path == str(recovery)
    recovery_sha = sha256_file(recovery)
    # The restored weights are the ones that attempt 1 started from.
    infer_sha = sha256_file(att1 / "checkpoint_step_000000.pt")
    assert (latest["resume_sha256"], latest["infer_sha256"]) == (recovery_sha, infer_sha)
    # Only the sidecar holds the inference digest, so this also shows that the probe can read the fork's sidecar.
    meta = LocalVolumeProbe(tmp_path).read_checkpoint_meta(str(recovery))
    assert meta is not None
    assert (meta["resume_sha256"], meta["infer_sha256"]) == (recovery_sha, infer_sha)
    for snapshot in (meta["snapshot"], latest["snapshot"], _saved_snapshot(str(recovery))):
        assert cast("dict[str, object]", snapshot)["lr_scale"] == pytest.approx(0.5)

    r3 = train_online(
        model,
        OnlineRlConfig(
            num_rollout_batches=4,
            segment_end_batch=1,
            peak_lr=5e-1,
            lineage_sha256="lin_cross_rl",
            max_clip_frac=1.0,
            max_sampled_kl=10.0,
        ),
        ctx,
        _collector(model),
        attempt_dir=att3,
        resume_from=recovery,
        runs_root=tmp_path,
    )
    assert r3.stopped_early_reason is None
    assert r3.steps_completed == 2
    (row,) = [
        cast("dict[str, object]", json.loads(line))
        for line in (att3 / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert row["lr_scale"] == pytest.approx(0.5)
    assert row["lr"] == pytest.approx(0.5 * 5e-1)


def test_rl_telemetry_honest_loss_domain_stats_and_cumulative_skips(tmp_path: Path) -> None:
    """Verify skipped batches log loss=None (never stale), record grad_norm/nz_tokens/domain_stats, and keep cumulative skips on resume."""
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
    assert rows[0]["loss"] == r1.final_loss
    assert rows[0]["mb_losses"] == [r1.final_loss, None]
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
        attempt_dir=tmp_path, ref_cache=cache,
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


def test_sft_deadline_between_checks_saves_unsaved_progress(tmp_path: Path, clock: _FakeClock, monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline can expire after the step check but before the next batch."""
    times = iter([0.0] * 6 + [1001.0])
    monkeypatch.setattr(clock, "time", lambda: next(times))
    res = run_stage(
        _tiny_model(82),
        StageRunConfig(
            stage="sft", total_steps=4, peak_lr=1e-3, stop_deadline_unix=1000.0, checkpoint_interval_s=0.0, save_every=2
        ),
        DistributedContext(),
        lambda _step, _rank: [(_RL_IDS, _RL_TARGETS, _RL_MASK)],
        attempt_dir=tmp_path,
    )
    assert res.stopped_early_reason == "wall_clock_deadline_reached"
    assert res.steps_completed == 3
    snapshot = _saved_snapshot(res.last_boundary_path)
    assert snapshot["data_cursor"] == snapshot["step"] == res.steps_completed
    assert snapshot["scored_tokens"] == res.scored_tokens
    assert snapshot["consumed_tokens"] == res.consumed_tokens


@pytest.mark.parametrize("corrupt", ["weight", "exp_avg", "exp_avg_sq", "step"])
def test_step_update_rejects_nonfinite_adamw_state(corrupt: str) -> None:
    model = _tiny_model(61)
    opt = build_posttrain_optimizer(model, lr=1e-2)

    def inject(_opt: torch.optim.Optimizer, _args: object, _kwargs: object) -> None:
        with torch.no_grad():
            state = cast("dict[str, torch.Tensor]", opt.state[model.log_gamma])
            target = model.log_gamma if corrupt == "weight" else state[corrupt]
            _ = target.fill_(float("nan"))

    _ = opt.register_step_post_hook(inject)
    res = _update(model, opt, [0], lambda _: LossTerms(model.log_gamma * 2, torch.tensor(1.0), has_signal=True, metrics={}))
    assert not res.stepped
    assert res.skipped_reason == "nonfinite"
    assert res.metrics["invalid_post_step"] == pytest.approx(1.0)


def test_domain_counts_respect_shift_and_each_record_end() -> None:
    from aro.train.posttrain_observability import DomainLoss, action_domains  # noqa: PLC0415

    y = torch.tensor([[8, 11, 2, 0, 9, 2, 0, 7], [8, 12, 2, 0, 7, 7, 7, 7]])
    mask = torch.tensor([[0, 1, 1, 0, 0, 1, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    metadata: list[dict[str, object]] = [
        {"domains": ["math", "code"], "record_scored_tokens": [2, 1], "scored_tokens": 3},
        {"domains": ["chat"], "record_scored_tokens": [2], "scored_tokens": 2},
    ]
    labels = action_domains(y, mask, metadata)
    assert torch.equal(labels, torch.tensor([2, 2, 1, 0, 0]))
    meter = DomainLoss()
    lp = -torch.arange(1, 6, dtype=torch.float32)
    meter.add(lp[:3], labels[:3])
    meter.add(lp[3:], labels[3:])
    stats = meter.reduce(DistributedContext(), count=5, loss=3)
    assert stats["math_tokens"] == 2
    assert stats["math_nll_sum"] == 3
    assert stats["code_tokens"] == 1
    assert stats["code_nll_sum"] == 3
    assert stats["chat_tokens"] == 2
    assert stats["chat_nll_sum"] == 9
    with pytest.raises(ValueError, match="labels"):
        meter.add(lp, labels[1:])
    meter.add(lp, labels)
    with pytest.raises(ValueError, match="reconcile"):
        _ = meter.reduce(DistributedContext(), count=5, loss=4)
    with pytest.raises(ValueError, match="shape"):
        _ = action_domains(y, mask, metadata[:1])
    with pytest.raises(ValueError, match="record target"):
        _ = action_domains(y, mask, [{**metadata[0], "record_scored_tokens": [1, 2]}, metadata[1]])
    with pytest.raises(ValueError, match="window target"):
        _ = action_domains(y, mask, [{**metadata[0], "scored_tokens": 4}, metadata[1]])
    mask[(0, 3)] = True
    with pytest.raises(ValueError, match="delimiter"):
        _ = action_domains(y, mask, metadata)


def test_sft_instrumented_resume_preserves_every_update(tmp_path: Path) -> None:  # noqa: PLR0914
    from aro.train.posttrain_observability import quarter_steps  # noqa: PLC0415

    assert quarter_steps(9) == (3, 5, 7, 9)
    assert quarter_steps(2) == (1, 2)
    cfg = StageRunConfig(stage="sft", total_steps=5, peak_lr=0.002, grad_clip=0.1)
    domains = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2])
    plain = _tiny_model()
    batch = (_RL_IDS, _RL_TARGETS, _RL_MASK)
    ref = run_stage(plain, cfg, DistributedContext(), lambda _s, _r: [batch], attempt_dir=tmp_path / "plain")
    tracked = replace(cfg, track_sft=True)
    model = _tiny_model()
    setup = run_stage(
        model, replace(tracked, segment_end_step=3), DistributedContext(), lambda _s, _r: [(*batch, domains)],
        attempt_dir=tmp_path / "first",
    )
    assert setup.last_boundary_path
    resume = Path(setup.last_boundary_path)
    restored = _tiny_model(17)
    end = run_stage(
        restored, tracked, DistributedContext(), lambda _s, _r: [(*batch, domains)],
        attempt_dir=tmp_path / "last", resume_from=resume,
    )
    assert setup.losses + end.losses == ref.losses
    assert end.scored_tokens == ref.scored_tokens
    for x, y in zip(restored.parameters(), plain.parameters(), strict=True):
        assert torch.equal(x, y)
    log = _read_json(tmp_path / "last" / "telemetry.json")
    assert log["status"] == "complete"
    assert log["predecessor"] == sha256_file(resume)
    assert log["inference_sha256"] == end.final_infer_sha256
    assert log["quarter_steps"] == [2, 3, 4, 5]
    assert log["sampled_updates"] == [4, 5]
    sums = cast("dict[str, float]", log["cumulative"])
    assert sums["steps"] == 5
    assert sums["positions"] == 50
    assert sums["tokens"] == 40
    assert sums["code_tokens"] == 15
    assert sums["math_tokens"] == 15
    assert sums["chat_tokens"] == 10
    assert sums["survival_embedding"] == pytest.approx(1.0)
    assert 0.99 < sums["survival_decay"] < 1.0
    assert sum(sums[f"{d}_nll_sum"] for d in ("chat", "code", "math")) == pytest.approx(sum(ref.losses) * 8)
    entries = [cast("dict[str, object]", json.loads(line)) for line in (tmp_path / "last" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    metrics = cast("dict[str, float]", entries[-1]["metrics"])
    for name in ("embedding", "backbone_attn", "backbone_ffn", "readout"):
        assert metrics[f"{name}_grad_post"] == pytest.approx(metrics[f"{name}_grad_pre"] * metrics["clip_coefficient"])
        assert metrics[f"{name}_delta_norm"] > 0.0
    assert metrics["backbone_ffn_decay_norm"] > 0.0
    with pytest.raises(ValueError, match="assets differ"):
        _ = run_stage(
            model, replace(tracked, tokenizer_sha256="other"), DistributedContext(), lambda _s, _r: [],
            attempt_dir=tmp_path / "different", resume_from=resume,
        )


def test_empty_production_update_keeps_committed_cursor(tmp_path: Path) -> None:
    cfg = StageRunConfig(stage="sft", total_steps=1, peak_lr=0.002, track_sft=True)
    empty = (_RL_IDS, _RL_TARGETS, torch.zeros_like(_RL_MASK), torch.empty(0, dtype=torch.long))
    res = run_stage(_tiny_model(), cfg, DistributedContext(), lambda _s, _r: [empty], attempt_dir=tmp_path)
    assert res.steps_completed == 0
    assert res.stopped_early_reason == "empty_sft_update"
    assert _read_json(tmp_path / "telemetry.json")["status"] == "empty_sft_update"
    assert not (tmp_path / "latest_boundary.json").exists()


def test_sft_probe_series_follows_boundary_chain(tmp_path: Path) -> None:  # noqa: PLR0914
    from aro.train.posttrain_observability import validate_sft_boundary  # noqa: PLC0415
    from aro.train.posttrain_probes import ProbePanel  # noqa: PLC0415

    panel = ProbePanel("tok", "dev", "bytes", 2, (7, 8, 9, 5, 7, 8, 9, 12), (1, 1, 1, 2, 3, 2, 1, 3), (1, 4, 7))
    base = StageRunConfig(stage="sft", total_steps=5, peak_lr=0.002, tokenizer_sha256="tok")
    batch = (_RL_IDS, _RL_TARGETS, _RL_MASK)
    domains = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2])
    expected = _tiny_model()
    expected.cfg = replace(expected.cfg, readout_gap_version=2)
    ref = run_stage(expected, base, DistributedContext(), lambda _s, _r: [batch], attempt_dir=tmp_path / "plain")
    cfg = replace(base, track_sft=True, execution_policy="test")
    directory = tmp_path / "instrumented"

    def segment(model: AROLanguageModel, plan: StageRunConfig, source: Path | None = None) -> StageRunResult:
        model.cfg = replace(model.cfg, readout_gap_version=2)
        return run_stage(
            model, plan, DistributedContext(), lambda _s, _r: [(*batch, domains)],
            attempt_dir=directory, resume_from=source, probe_panel=panel,
        )

    first = segment(_tiny_model(), replace(cfg, segment_end_step=3))
    assert first.last_boundary_path
    resume = Path(first.last_boundary_path)
    log1 = validate_sft_boundary(resume)
    with pytest.raises(ValueError, match="completed schedule"):
        _ = validate_sft_boundary(resume, final=True)
    with pytest.raises(ValueError, match="resume execution"):
        _ = segment(_tiny_model(), replace(cfg, execution_policy="changed"), resume)
    assert _read_json(directory / "telemetry.json")["status"] == "failed"
    restored = _tiny_model()
    end = segment(restored, cfg, resume)
    assert first.losses + end.losses == ref.losses
    for x, y in zip(restored.parameters(), expected.parameters(), strict=True):
        assert torch.equal(x, y)
    assert end.last_boundary_path
    boundary = Path(end.last_boundary_path)
    log2 = validate_sft_boundary(boundary, final=True)
    assert len(list(directory.glob("segment_*.json"))) == 3
    assert log2["predecessor"] == log1["resume_sha256"]
    assert log2["segment_id"] != log1["segment_id"]
    assert [r["step"] for r in cast("list[dict[str, object]]", log1["probe_reports"])] == [0, 1, 2, 3]
    assert [r["step"] for r in cast("list[dict[str, object]]", log2["probe_reports"])] == [3, 4, 5]
    path = directory / "probes" / str(log2["segment_id"]) / "probe_000005.json"
    _ = path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="report hash"):
        _ = validate_sft_boundary(boundary, final=True)
    with resume.open("ab") as fh:
        _ = fh.write(b"modified")
    with pytest.raises(ValueError, match="digest mismatch"):
        _ = validate_sft_boundary(resume)


def test_sft_continuation_only_accepts_pinned_source(tmp_path: Path) -> None:
    from aro.train.posttrain_probes import ProbePanel  # noqa: PLC0415

    panel = ProbePanel("tok", "dev", "bytes", 2, (7, 8, 9), (1, 1, 1), (1, 4, 7))
    change = SftContinuation("a" * 64, "b" * 64, 3120, 80_384_029)
    cfg = StageRunConfig(
        stage="sft", total_steps=4260, peak_lr=3e-5, track_sft=True, execution_policy=sft_execution_policy("off"),
        lineage_sha256="c" * 64, resume_pointer_sha256=change.pointer_sha256, continuation=change,
    )
    path = tmp_path / "resume_step_003120.pt"
    change.check_source(cfg, path, panel)
    with pytest.raises(ValueError, match="verified optimizer"):
        change.check_source(cfg, None, panel)
    with pytest.raises(ValueError, match="pointer mismatch"):
        change.check_source(replace(cfg, resume_pointer_sha256="d" * 64), path, panel)
    with pytest.raises(ValueError, match="distinct source"):
        change.check_source(replace(cfg, lineage_sha256=change.lineage_sha256), path, panel)
    source = BoundarySnapshot(
        stage="sft", step=3120, policy_version=3120, data_cursor=3120, consumed_tokens=204_472_320,
        scored_tokens=80_384_029, spend_usd=0.0, parent_sha256="parent", input_sha256="input",
        lineage_sha256=change.lineage_sha256, sft_execution="reference-ieee-fp32-strict-no-fusion-mb2048-gap2-adamw-graph-ckpt-v2",
    )
    change.check_cursor(source)
    for wrong in (
        replace(source, step=3121), replace(source, consumed_tokens=0),
        replace(source, scored_tokens=80_384_030), replace(source, sft_execution=cfg.execution_policy),
    ):
        with pytest.raises(ValueError, match="Mismatched source"):
            change.check_cursor(wrong)
