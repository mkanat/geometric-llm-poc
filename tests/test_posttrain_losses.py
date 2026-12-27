"""FP64 loss & gradient parity tests for `forward_action_log_probs`, masked SFT, preferences, and RL."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig, lm_log_probs
from aro.nn_utils import backward_loss, seed_all
from aro.train.posttrain_losses import (
    PairLossConfig,
    PairScores,
    PolicyLossConfig,
    advantages,
    masked_nll,
    pair_loss,
    selected_policy_loss,
)

if TYPE_CHECKING:
    from aro.train.posttrain_losses import PrefLossMode, RlLossMode


def _tiny_fp64_model() -> AROLanguageModel:
    seed_all(101)
    cfg = AROLMConfig(
        vocab_size=53,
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
    return AROLanguageModel(cfg).double()


def test_forward_action_log_probs_fp64_parity_and_chunking() -> None:  # noqa: PLR0914
    """Chunked selected action log-probs match oracle `lm_log_probs` and full-forward gradients to <= 1e-12."""
    model = _tiny_fp64_model()
    ids = torch.tensor(
        [
            [0, 5, 6, 7, 8, 9, 0, 10, 11, 12],
            [0, 13, 14, 0, 15, 16, 17, 18, 19, 20],
        ],
        dtype=torch.long,
    )
    x, y = ids[:, :-1], ids[:, 1:]
    mask = torch.tensor(
        [
            [False, False, True, True, False, False, False, True, True],
            [False, True, False, False, True, False, True, False, True],
        ],
        dtype=torch.bool,
    )
    # Oracle values from frozen `lm_log_probs` and differentiable full forward.
    oracle_full = lm_log_probs(model, x).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    lp_all = model.forward_action_log_probs(x, y, None, chunk_size=5)
    torch.testing.assert_close(lp_all, oracle_full, atol=1e-12, rtol=1e-12)

    # Boolean mask selection with tiny chunk_size=2 (including ties and remainder chunk).
    lp_sel = model.forward_action_log_probs(x, y, mask, chunk_size=2)
    torch.testing.assert_close(lp_sel, oracle_full[mask], atol=1e-12, rtol=1e-12)

    # Explicit `(M, 2)` index selection matches boolean mask selection.
    pos_idx = mask.nonzero(as_tuple=False)
    lp_idx = model.forward_action_log_probs(x, y, pos_idx, chunk_size=3)
    torch.testing.assert_close(lp_idx, lp_sel, atol=1e-12, rtol=1e-12)

    # Exact FP64 gradient parity vs gathered full `model.forward(x)`.
    params = tuple(model.parameters())
    full_diff = model.forward(x).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    loss_ref = masked_nll(full_diff[mask]).numerator
    grads_ref = torch.autograd.grad(loss_ref, params)

    lp_sel_grad = model.forward_action_log_probs(x, y, mask, chunk_size=2)
    loss_chunk = -lp_sel_grad.sum()
    grads_chunk = torch.autograd.grad(loss_chunk, params)
    for g_c, g_r in zip(grads_chunk, grads_ref, strict=True):
        torch.testing.assert_close(g_c, g_r, atol=1e-12, rtol=1e-12)

    # Empty mask returns zero-length tensor cleanly; invalid args raise.
    empty_mask = torch.zeros_like(mask)
    assert model.forward_action_log_probs(x, y, empty_mask).shape == (0,)
    with pytest.raises(ValueError, match="chunk_size"):
        _ = model.forward_action_log_probs(x, y, mask, chunk_size=0)
    with pytest.raises(ValueError, match="Integer positions"):
        _ = model.forward_action_log_probs(x, y, torch.zeros((3,), dtype=torch.long))


def test_exact_reverse_kl_fp64_parity() -> None:  # noqa: PLR0914
    """`forward_action_log_probs_and_kl` matches exact `sum_v pi_theta (log pi_theta - log pi_ref)`."""
    model = _tiny_fp64_model()
    ref = _tiny_fp64_model()
    with torch.no_grad():
        _ = ref.log_gamma.add_(0.25)
    x = torch.tensor([[0, 4, 5, 6, 7], [0, 8, 9, 10, 11]], dtype=torch.long)
    y = torch.tensor([[4, 5, 6, 7, 2], [8, 9, 10, 11, 2]], dtype=torch.long)
    mask = torch.tensor([[False, True, True, False, True], [True, False, True, False, False]])

    lp_sel, kl_sel = model.forward_action_log_probs_and_kl(x, y, mask, ref_model=ref, chunk_size=2)
    full_lp = model.forward(x)[mask]
    ref_lp = ref.forward(x)[mask]
    expected_kl = (torch.exp(full_lp) * (full_lp - ref_lp)).sum(dim=-1)
    torch.testing.assert_close(kl_sel, expected_kl, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(lp_sel, full_lp.gather(-1, y[mask].unsqueeze(-1)).squeeze(-1), atol=1e-12, rtol=1e-12)

    # Self-KL is identically 0.
    _, kl_self = model.forward_action_log_probs_and_kl(x, y, mask, ref_model=model, chunk_size=2)
    torch.testing.assert_close(kl_self, torch.zeros_like(kl_self), atol=1e-13, rtol=0.0)

    # Checkpointed per-chunk KL retains ZERO vocab-sized activation tensors in autograd graph (#14)!
    param_ptrs = {t.data_ptr() for t in (*model.parameters(), *model.buffers(), *ref.parameters(), *ref.buffers())}
    saved_vocab_activations: list[tuple[int, ...]] = []

    def _pack_hook(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 2 and t.shape[-1] == model.cfg.vocab_size and t.data_ptr() not in param_ptrs:
            saved_vocab_activations.append(tuple(t.shape))
        return t

    def _unpack_hook(t: torch.Tensor) -> torch.Tensor:
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
        _ = model.forward(x)[mask].square().sum()
    assert saved_vocab_activations  # an unchunked forward does retain them
    saved_vocab_activations.clear()
    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
        lp_c, kl_c = model.forward_action_log_probs_and_kl(x, y, mask, ref_model=ref, chunk_size=2)
    assert not saved_vocab_activations
    # Verify gradients of chunked KL match exact full-forward KL gradients to <= 1e-12!
    params = tuple(model.parameters())
    g_chunk = torch.autograd.grad((kl_c - lp_c).sum(), params)
    full_lp2 = model.forward(x)[mask]
    ref_lp2 = ref.forward(x)[mask].detach()
    kl_ref = (torch.exp(full_lp2) * (full_lp2 - ref_lp2)).sum(dim=-1)
    lp_ref = full_lp2.gather(-1, y[mask].unsqueeze(-1)).squeeze(-1)
    g_ref = torch.autograd.grad((kl_ref - lp_ref).sum(), params)
    for gc, gr in zip(g_chunk, g_ref, strict=True):
        torch.testing.assert_close(gc, gr, atol=1e-12, rtol=1e-12)

    empty_lp, empty_kl = model.forward_action_log_probs_and_kl(x, y, torch.zeros_like(mask), ref_model=ref)
    assert empty_lp.shape == (0,)
    assert empty_kl.shape == (0,)
    with pytest.raises(ValueError, match="chunk_size"):
        _ = model.forward_action_log_probs_and_kl(x, y, mask, ref_model=ref, chunk_size=0)


def test_masked_nll_sums_selected_tokens() -> None:
    lp = torch.tensor([[-1.0, -2.0, -3.0], [-4.0, -0.5, -1.5]], dtype=torch.float64)
    m = torch.tensor([[1, 0, 1], [0, 0, 0]], dtype=torch.bool)
    res = masked_nll(lp[m])
    assert res.has_signal is True
    assert float(res.numerator.item()) == pytest.approx(4.0)
    assert float(res.count.item()) == pytest.approx(2.0)

    empty = masked_nll(lp[torch.zeros_like(m)])
    assert empty.has_signal is False
    assert float(empty.numerator.item()) == pytest.approx(0.0)
    assert float(empty.count.item()) == pytest.approx(0.0)


def _softplus(z: float) -> float:
    return math.log1p(math.exp(z))


def _pair_scores() -> tuple[PairScores, PairScores]:
    """Two pairs with per-token means of -1 (chosen) and -2 (rejected), and their reference scores."""
    c_cnt = torch.tensor([4.0, 6.0], dtype=torch.float64)
    r_cnt = torch.tensor([4.0, 5.0], dtype=torch.float64)
    live = PairScores(
        torch.tensor([-4.0, -6.0], dtype=torch.float64), c_cnt, torch.tensor([-8.0, -10.0], dtype=torch.float64), r_cnt
    )
    ref = PairScores(
        torch.tensor([-5.0, -7.0], dtype=torch.float64), c_cnt, torch.tensor([-7.0, -9.0], dtype=torch.float64), r_cnt
    )
    return live, ref


def test_simpo_loss_sums_pairs_and_depends_on_order() -> None:
    scores, _ = _pair_scores()
    no_anchor = PairLossConfig(mode="simpo", anchor_lambda=0.0)

    plain = pair_loss(scores, None, no_anchor)
    assert float(plain.numerator.item()) == pytest.approx(2 * _softplus(-1.5))
    assert float(plain.count.item()) == pytest.approx(2.0)
    assert plain.metrics == pytest.approx({
        "chosen_nll_sum": 2.0,
        "rejected_nll_sum": 4.0,
        "margin_sum": 3.0,
        "win_sum": 2.0,
        "length_bias_sum": 1.0,
        "pair_count": 2.0,
        "scored_tokens": 19.0,
    })
    anchored = pair_loss(scores, None, PairLossConfig(mode="simpo", anchor_lambda=0.1))
    assert float(anchored.numerator.item()) == pytest.approx(2 * _softplus(-1.5) + 0.1 * 2)

    swapped = pair_loss(
        PairScores(scores.rejected_sum, scores.rejected_count, scores.chosen_sum, scores.chosen_count), None, no_anchor
    )
    assert float(swapped.numerator.item()) == pytest.approx(2 * _softplus(2.5))
    assert swapped.metrics["win_sum"] == pytest.approx(0.0)

    ident = pair_loss(
        PairScores(scores.chosen_sum, scores.chosen_count, scores.chosen_sum, scores.chosen_count), None, no_anchor
    )
    assert ident.metrics["margin_sum"] == pytest.approx(-1.0)
    assert ident.metrics["win_sum"] == pytest.approx(0.0)


def test_simpo_win_ignores_margin_offset() -> None:
    """A win means a higher mean chosen log-prob, as in evaluation, even when gamma makes the margin negative."""
    small_edge = pair_loss(
        PairScores(
            torch.tensor([-4.0], dtype=torch.float64),
            torch.tensor([4.0], dtype=torch.float64),
            torch.tensor([-4.4], dtype=torch.float64),
            torch.tensor([4.0], dtype=torch.float64),
        ),
        None,
        PairLossConfig(mode="simpo", beta=2.0, simpo_gamma=0.5, anchor_lambda=0.0),
    )
    assert small_edge.metrics["margin_sum"] == pytest.approx(-0.3)
    assert small_edge.metrics["win_sum"] == pytest.approx(1.0)


def test_dpo_margins_subtract_reference_sums_or_means() -> None:
    scores, ref = _pair_scores()
    by_sum = pair_loss(scores, ref, PairLossConfig(mode="dpo", anchor_lambda=0.0))
    # Each pair: 0.1 * ((chosen - rejected) - (ref chosen - ref rejected)) = 0.1 * (4 - 2).
    assert float(by_sum.numerator.item()) == pytest.approx(2 * _softplus(-0.2))
    by_mean = pair_loss(scores, ref, PairLossConfig(mode="dpo-mean", anchor_lambda=0.0))
    ref_edges = (-5 / 4 + 7 / 4, -7 / 6 + 9 / 5)
    assert float(by_mean.numerator.item()) == pytest.approx(sum(_softplus(-2.0 * (1.0 - e)) for e in ref_edges))


def test_pair_loss_handles_empty_batch_and_rejects_invalid_input() -> None:
    scores, _ = _pair_scores()
    z = torch.zeros(0, dtype=torch.float64)
    assert pair_loss(PairScores(z, z, z, z), None, PairLossConfig()).has_signal is False
    for mode in ("dpo", "dpo-mean"):
        with pytest.raises(ValueError, match="reference scores"):
            _ = pair_loss(scores, None, PairLossConfig(mode=mode))
    no_tokens = torch.zeros(2, dtype=torch.float64)
    for bad in (replace(scores, chosen_count=no_tokens), replace(scores, rejected_count=no_tokens)):
        with pytest.raises(ValueError, match="strictly positive"):
            _ = pair_loss(bad, None, PairLossConfig())


def _dense_policy_loss_ref(  # noqa: PLR0913
    lp_dense: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    *,
    kl_dense: torch.Tensor | None,
    cfg: PolicyLossConfig,
) -> tuple[torch.Tensor, float]:
    m_f = mask.to(lp_dense.dtype)
    adv_col = adv.to(lp_dense.dtype).unsqueeze(-1)
    ratio = torch.exp(lp_dense - old_lp.detach().to(lp_dense.dtype))
    surr = torch.minimum(ratio * adv_col, torch.clamp(ratio, cfg.clip_low, cfg.clip_high) * adv_col)
    obj = surr - cfg.kl_coeff * kl_dense.to(lp_dense.dtype) if (kl_dense is not None and cfg.kl_coeff > 0.0) else surr
    if cfg.mode == "dr_grpo":
        return -(m_f * obj).sum(), float(lp_dense.shape[0] * cfg.action_budget_h)
    row_means = (m_f * obj).sum(dim=-1) / m_f.sum(dim=-1).clamp_min(1.0)
    return -row_means.sum(), float(lp_dense.shape[0])


def test_advantages_center_rewards_within_groups() -> None:
    rewards = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    gids = torch.tensor([0, 0, 1, 1, 0, 0], dtype=torch.long)
    centered = torch.tensor([0.75, -0.25, 0.0, 0.0, -0.25, -0.25], dtype=torch.float64)
    torch.testing.assert_close(advantages(rewards, gids, mode="dr_grpo"), centered)
    # GRPO also divides by the group's standard deviation, sqrt(3) / 4 in group 0.
    torch.testing.assert_close(
        advantages(rewards, gids, mode="grpo"), centered * 4 / math.sqrt(3), atol=1e-5, rtol=0.0
    )


def _policy_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Log-probs, old log-probs, and mask: one ratio above 1.2 in row 0 and one below 0.8 in row 1."""
    lp = torch.tensor([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    return lp, torch.zeros_like(lp), mask


def test_policy_loss_clips_both_signs_and_normalizes_per_mode() -> None:
    lp, old_lp, mask = _policy_batch()
    adv = torch.tensor([1.0, -1.0], dtype=torch.float64)
    cfg_dr = PolicyLossConfig(mode="dr_grpo", action_budget_h=10, clip_low=0.8, clip_high=1.2)
    out = selected_policy_loss(lp[mask], old_lp[mask], adv, mask, None, cfg_dr)
    assert out.has_signal is True
    assert float(out.count.item()) == pytest.approx(20.0)  # B * H = 2 * 10
    assert out.metrics["clipped_actions"] == pytest.approx(2.0)
    assert out.metrics["action_tokens"] == pytest.approx(3.0)
    # Clipped positive (1.2*1.0) + unclipped (1.0*1.0) + clipped negative (0.8*-1.0) = 1.4 -> num = -1.4
    assert float(out.numerator.item()) == pytest.approx(-1.4)

    # GRPO averages within each trajectory: (1.2 + 1.0) / 2 - 0.8 = 0.3.
    out_grpo = selected_policy_loss(
        lp[mask], old_lp[mask], adv, mask, None, PolicyLossConfig(mode="grpo", action_budget_h=10)
    )
    assert float(out_grpo.count.item()) == pytest.approx(2.0)
    assert float(out_grpo.numerator.item()) == pytest.approx(-0.3)


def test_policy_loss_does_not_clip_ratios_that_hurt_the_objective() -> None:
    """A worsened action (likelier with a bad reward, or rarer with a good one) keeps its full loss and gradient."""
    lp = torch.log(torch.tensor([[1.5], [0.5]], dtype=torch.float64)).requires_grad_()
    mask = torch.ones_like(lp, dtype=torch.bool)
    adv = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    sel_lp = lp[mask]
    out = selected_policy_loss(sel_lp, torch.zeros_like(sel_lp), adv, mask, None, PolicyLossConfig(action_budget_h=10))
    # Objective = 1.5 * -1.0 + 0.5 * 1.0 = -1.0, not the clipped 1.2 * -1.0 + 0.8 * 1.0 = -0.4.
    assert float(out.numerator.item()) == pytest.approx(1.0)
    (grad,) = torch.autograd.grad(out.numerator, lp)
    torch.testing.assert_close(grad, torch.tensor([[1.5], [-0.5]], dtype=torch.float64))


def test_policy_loss_signal_requires_actions_and_advantage_or_kl() -> None:
    lp, old_lp, mask = _policy_batch()
    cfg = PolicyLossConfig(action_budget_h=10)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float64)
    zero_adv = torch.zeros(2, dtype=torch.float64)
    assert selected_policy_loss(lp[mask], old_lp[mask], zero_adv, mask, None, cfg).has_signal is False
    with_kl = selected_policy_loss(
        lp[mask],
        old_lp[mask],
        zero_adv,
        mask,
        torch.full_like(lp, 0.2)[mask],
        PolicyLossConfig(kl_coeff=0.05, action_budget_h=10),
    )
    assert with_kl.has_signal is True
    assert float(with_kl.numerator.item()) == pytest.approx(0.05 * 0.2 * 3.0)
    empty = torch.zeros_like(mask)
    assert selected_policy_loss(lp[empty], old_lp[empty], adv, empty, None, cfg).has_signal is False


@pytest.mark.parametrize("mode", ["dr_grpo", "grpo"])
@pytest.mark.parametrize("kl_coeff", [0.0, 0.05])
def test_policy_loss_matches_dense_reference(mode: RlLossMode, kl_coeff: float) -> None:
    lp, old_lp, mask = _policy_batch()
    adv = torch.tensor([1.0, -1.0], dtype=torch.float64)
    cfg = PolicyLossConfig(mode=mode, action_budget_h=10, kl_coeff=kl_coeff)
    lp_d = lp.clone().requires_grad_()
    lp_s = lp[mask].clone().requires_grad_()
    # KL proportional to the log-prob, so its gradient takes part in the comparison.
    kl_d, kl_s = (-0.3 * lp_d, -0.3 * lp_s) if kl_coeff > 0.0 else (None, None)
    ref_num, ref_cnt = _dense_policy_loss_ref(lp_d, old_lp, adv, mask, kl_dense=kl_d, cfg=cfg)
    out = selected_policy_loss(lp_s, old_lp[mask], adv, mask, kl_s, cfg)
    torch.testing.assert_close(out.numerator, ref_num, atol=1e-12, rtol=1e-12)
    assert float(out.count.item()) == pytest.approx(ref_cnt)
    assert out.has_signal is True
    g_dense = torch.autograd.grad(ref_num, lp_d)[0][mask]
    g_sel = torch.autograd.grad(out.numerator, lp_s)[0]
    torch.testing.assert_close(g_sel, g_dense, atol=1e-12, rtol=1e-12)


def test_policy_loss_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="action_budget_h"):
        _ = PolicyLossConfig(action_budget_h=0)
    with pytest.raises(ValueError, match="Clipping range"):
        _ = PolicyLossConfig(clip_low=1.1, clip_high=1.2)
    with pytest.raises(ValueError, match="kl_coeff"):
        _ = PolicyLossConfig(kl_coeff=-0.01)


@pytest.mark.parametrize(("mode", "z", "scale"), [("simpo", 1.5, 2.0), ("dpo", 0.25, 0.1), ("dpo-mean", 3.0, 2.0)])
@pytest.mark.parametrize("anchor", [0.0, 0.1])
def test_unequal_length_preference_oracle(mode: PrefLossMode, z: float, scale: float, anchor: float) -> None:
    """Chosen has higher mean but lower sum. Compare independent derivatives w.r.t. the two sums."""
    chosen = torch.tensor([-3.0], dtype=torch.float64, requires_grad=True)
    rejected = torch.tensor([-2.0], dtype=torch.float64, requires_grad=True)
    nc, nr = torch.tensor([3]), torch.tensor([1])
    scores = PairScores(chosen, nc, rejected, nr)
    ref = PairScores(torch.tensor([-4.5]), nc, torch.tensor([-1.0]), nr)
    result = pair_loss(scores, None if mode == "simpo" else ref, PairLossConfig(mode=mode, anchor_lambda=anchor))
    assert result.metrics["margin_sum"] == pytest.approx(z, abs=1e-12)
    assert result.numerator.item() == pytest.approx(math.log1p(math.exp(-z)) + anchor, abs=1e-12)
    backward_loss(result.numerator)
    q = scale / (1.0 + math.exp(z))
    assert chosen.grad is not None
    assert rejected.grad is not None
    assert chosen.grad.item() == pytest.approx(-q / (1 if mode == "dpo" else 3) - anchor / 3, abs=1e-12)
    assert rejected.grad.item() == pytest.approx(q, abs=1e-12)
