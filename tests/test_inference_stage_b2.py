"""Stage B / B.2 StaticInferenceSession parity, rolling window, and compile tests."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import TYPE_CHECKING

import pytest
import torch

from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.kernels import fast_hopper_mode
from aro.models.aro_lm import AROLanguageModel, AROLMConfig, lm_log_probs
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import seed_all
from aro.train.train_lm import measure_sim_invariance_breakdown
from tests.invariant_checks import audit_pure_forward_ops, measure_causal_leakage

if TYPE_CHECKING:
    from pathlib import Path


def _make_stage_b2_static_configs() -> dict[str, AROLMConfig]:
    """Return compact Arm C architectures covering alternating dims, subspace frames, and EOD."""
    common: dict[str, object] = {
        "vocab_size": 32,
        "max_seq_len": 16,
        "num_channels": 4,
        "spatial_dim": 4,
        "n_layers": 2,
        "n_heads": 2,
        "scalar_dim": 16,
        "scalar_mult": 2,
        "eod_token_id": None,
    }
    return {
        "default": AROLMConfig.from_dict(common),
        "sep_qk_alt": AROLMConfig.from_dict(
            {
                **common,
                "scalar_ffn_hidden_dims": (24, 40),
                "scalar_metric_head_dims": (3, 5),
            }
        ),
        "subspace_eod": AROLMConfig.from_dict(
            {
                **common,
                "emergent_frame_dim": 2,
                "scalar_metric_head_dims": (3, 5),
                "eod_token_id": 0,
            }
        ),
    }


def _eager_probs_and_lps(
    model: AROLanguageModel,
    ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        probs = model.forward_pure_probs(ids)
        lps = lm_log_probs(model, ids)
    return probs, lps


def _assert_session_parity(
    model: AROLanguageModel,
    ids: torch.Tensor,
    *,
    tols: tuple[float, float, float],
) -> StaticInferenceSession:
    prob_tol, lp_tol, inc_tol = tols
    ref_probs, ref_lps = _eager_probs_and_lps(model, ids)
    session = StaticInferenceSession(model)
    seq_len = int(ids.shape[1])
    for n_tail in (1, 4, seq_len):
        t_probs = session.forward_tail_probs(ids, n_tail=n_tail)
        t_lps = session.forward_tail_log_probs(ids, n_tail=n_tail)
        assert float((t_probs - ref_probs[:, -n_tail:]).abs().max().item()) <= prob_tol
        assert float((t_lps - ref_lps[:, -n_tail:]).abs().max().item()) <= lp_tol
        assert float((t_probs.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-5
    for p_len in (1, 5, seq_len):
        p_probs, st = session.prefill(ids[:, :p_len], max_capacity=seq_len)
        assert float((p_probs - ref_probs[:, p_len - 1]).abs().max().item()) <= inc_tol
        for t in range(p_len, seq_len):
            s_probs = session.decode_step_probs(ids[:, t : t + 1], st)
            assert float((s_probs - ref_probs[:, t]).abs().max().item()) <= inc_tol
    return session


@pytest.mark.parametrize("name", list(_make_stage_b2_static_configs()))
def test_stage_b2_static_session_matrix_parity_fp64_and_fp32(name: str) -> None:
    """Verify full/tail/prefill/incremental parity, causality, Sim(N), and zero-transcendental ops."""
    seed_all(808)
    cfg = _make_stage_b2_static_configs()[name]
    ids = torch.tensor(
        [[3, 3, 7, 1, 7, 12, 12, 5, 9, 2], [4, 6, 6, 8, 2, 15, 0, 3, 3, 11]]
    )

    # 1. Machine-precision FP64 parity
    m64 = AROLanguageModel(cfg).double().eval()
    _ = _assert_session_parity(m64, ids, tols=(1e-12, 1e-12, 1e-12))

    # 2. Strict FP32 parity on identical weights, causality, Sim(N), & op audit
    m32 = deepcopy(m64).float().eval()
    sess32 = _assert_session_parity(m32, ids, tols=(1e-6, 2e-5, 5e-6))

    _, op_tail = audit_pure_forward_ops(
        lambda: sess32.forward_tail_probs(ids, n_tail=4), expected_dtype=torch.float32
    )
    assert op_tail.transcendental_ops == ()
    assert op_tail.unexpected_dtypes == ()
    _, st_op = sess32.prefill(ids[:, :4], max_capacity=10)
    _, op_step = audit_pure_forward_ops(
        lambda: sess32.decode_step_probs(ids[:, 4:5], st_op),
        expected_dtype=torch.float32,
    )
    assert op_step.transcendental_ops == ()
    assert op_step.unexpected_dtypes == ()
    assert measure_causal_leakage(m32, ids) <= 1e-6
    assert measure_sim_invariance_breakdown(m32, ids, seed=31).max_error <= 1e-4


def test_stage_b2_full_prefill_parity_and_retired_rejections() -> None:
    """Verify full-length separate-QK prefill parity and explicit retired-architecture rejections."""
    seed_all(909)
    cfgs = _make_stage_b2_static_configs()
    ids = torch.tensor([[2, 5, 5, 9, 1, 7, 3, 8, 4, 6, 2, 11]])

    m_qk = AROLanguageModel(cfgs["sep_qk_alt"]).double().eval()
    sess_qk = StaticInferenceSession(m_qk)
    ref_qk, _ = _eager_probs_and_lps(m_qk, ids)
    p_ok, _ = sess_qk.prefill(ids, max_capacity=ids.shape[1])
    assert float((p_ok - ref_qk[:, -1]).abs().max().item()) <= 1e-12

    base_d = asdict(cfgs["default"])
    for override in (
        {"use_gram_ffn": True},
        {"use_recursive_mediator": True},
        {"use_witness": True},
    ):
        with pytest.raises(ValueError, match="Retired AROLMConfig key"):
            _ = AROLMConfig.from_dict({**base_d, **override})


def test_stage_b2_static_session_log_prob_and_roundtrip(tmp_path: Path) -> None:
    """Verify log-prob NLL consistency and checkpoint round-trip parity."""
    seed_all(910)
    cfgs = _make_stage_b2_static_configs()
    ids = torch.tensor([[2, 5, 5, 9, 1, 7, 3, 8, 4, 6, 2, 11]])
    model = AROLanguageModel(cfgs["sep_qk_alt"]).double().eval()
    with torch.no_grad():
        true_lps = model.forward(ids[:, :-1])
        direct_nll = float(model.forward_loss(ids[:, :-1], ids[:, 1:]).item())
    stat_lps = StaticInferenceSession(model).forward_tail_log_probs(
        ids[:, :-1], n_tail=ids.shape[1] - 1
    )
    assert float((stat_lps - true_lps).abs().max().item()) <= 1e-12
    targets = ids[:, 1:]
    true_nll = float(
        -true_lps.gather(dim=-1, index=targets.unsqueeze(-1)).mean().item()
    )
    assert abs(direct_nll - true_nll) <= 1e-12

    ckpt = tmp_path / "sep_qk_arm_c.pt"
    torch.save(
        {
            "model_kind": "aro",
            "model_cfg": asdict(model.cfg),
            "state_dict": model.state_dict(),
        },
        ckpt,
    )
    loaded = load_checkpoint(ckpt).model
    assert isinstance(loaded, AROLanguageModel)
    loaded_lps = StaticInferenceSession(loaded).forward_tail_log_probs(
        ids[:, :-1], n_tail=4
    )
    assert float((loaded_lps - true_lps[:, -4:]).abs().max().item()) <= 1e-12


def test_stage_b2_compiled_static_session_parity() -> None:
    """Verify compiled backbone and decode step parity for separate-QK Arm C."""
    seed_all(912)
    cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    model = AROLanguageModel(cfg).eval()
    ids = torch.tensor([[2, 5, 5, 9, 1, 7, 3, 8]])
    ref_probs, ref_lps = _eager_probs_and_lps(model, ids)
    sess = StaticInferenceSession(model)
    sess.compile_backbone_for_eval()
    assert (
        float(
            (sess.forward_tail_log_probs(ids, n_tail=3) - ref_lps[:, -3:])
            .abs()
            .max()
            .item()
        )
        <= 1e-5
    )
    p_pre, st = sess.prefill(ids[:, :4], max_capacity=8)
    assert float((p_pre - ref_probs[:, 3]).abs().max().item()) <= 1e-6
    for t in range(4, 8):
        assert (
            float(
                (sess.decode_step_probs(ids[:, t : t + 1], st) - ref_probs[:, t])
                .abs()
                .max()
                .item()
            )
            <= 5e-6
        )


def test_static_session_small_batch_and_short_seq_strict_parity() -> None:
    """Verify strict FP32 parity across singleton/incomplete batches (B=1,2,3) and short seq_len<4."""
    seed_all(915)
    cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    model = AROLanguageModel(cfg).eval()
    sess = StaticInferenceSession(model)
    for bsz in (1, 2, 3, 4):
        for seq_len in (3, 8):
            ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len), dtype=torch.long)
            ref_probs, ref_lps = _eager_probs_and_lps(model, ids)
            got_p = sess.forward_tail_probs(ids, n_tail=1)
            got_lp = sess.forward_tail_log_probs(ids, n_tail=1)
            assert float((got_p - ref_probs[:, -1:]).abs().max().item()) <= 5e-6
            assert float((got_lp - ref_lps[:, -1:]).abs().max().item()) <= 1e-5
            assert float((got_p.sum(dim=-1) - 1.0).abs().max().item()) <= 1e-5


def test_anchored_centering_preserves_large_translation_invariance_in_eager_and_decode() -> None:
    """Verify +1e6 spatial translation leaves eager, prefill, and incremental decode unchanged."""
    seed_all(921)
    cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    base = AROLanguageModel(cfg).double().eval()
    shifted = AROLanguageModel(cfg).double().eval()
    _ = shifted.load_state_dict(base.state_dict())
    with torch.no_grad():
        _ = shifted.token_emb.add_(1.0e6)
    ids = torch.tensor([[2, 5, 0, 9, 1, 7, 3, 8]])
    ref_probs, _ = _eager_probs_and_lps(base, ids)
    shift_probs, _ = _eager_probs_and_lps(shifted, ids)
    assert float((shift_probs - ref_probs).abs().max().item()) <= 1e-9
    sess = StaticInferenceSession(shifted)
    p_pre, st = sess.prefill(ids[:, :4], max_capacity=8)
    assert float((p_pre - ref_probs[:, 3]).abs().max().item()) <= 1e-9
    for t in range(4, 8):
        p_t = sess.decode_step_probs(ids[:, t : t + 1], st)
        assert float((p_t - ref_probs[:, t]).abs().max().item()) <= 1e-9


def test_batched_eod_prefill_mixed_batch_and_stale_session_rejection() -> None:
    """Verify batched document-aware prefill matches eager across mixed EODs and rejects stale sessions."""
    seed_all(927)
    cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    model = AROLanguageModel(cfg).double().eval()
    # Row 0: EOD mid-prompt; Row 1: EOD at last prompt position; Row 2: no EOD.
    ids = torch.tensor(
        [
            [2, 5, 0, 9, 1, 7, 3, 8],
            [4, 1, 6, 0, 3, 2, 0, 5],
            [7, 8, 9, 2, 4, 6, 1, 3],
        ]
    )
    ref_probs, _ = _eager_probs_and_lps(model, ids)
    sess = StaticInferenceSession(model)
    p_pre, st = sess.prefill(ids[:, :4], max_capacity=8)
    assert float((p_pre - ref_probs[:, 3]).abs().max().item()) <= 1e-12
    for t in range(4, 8):
        p_t = sess.decode_step_probs(ids[:, t : t + 1], st)
        assert float((p_t - ref_probs[:, t]).abs().max().item()) <= 1e-12

    # Mutating any model parameter invalidates the frozen session loudly.
    with torch.no_grad():
        _ = model.token_emb.add_(0.01)
    with pytest.raises(RuntimeError, match="Model parameters changed"):
        _ = sess.forward_tail_probs(ids, n_tail=1)
    with pytest.raises(RuntimeError, match="Model parameters changed"):
        _ = sess.prefill(ids[:, :4], max_capacity=8)

    # StaticInferenceSession rejects execution inside fast_hopper_mode().
    fresh = StaticInferenceSession(model)
    with fast_hopper_mode():
        with pytest.raises(RuntimeError, match="reference mode"):
            _ = StaticInferenceSession(model)
        with pytest.raises(RuntimeError, match="reference mode"):
            _ = fresh.forward_tail_probs(ids, n_tail=1)


def test_tiled_prefill_fork_state_and_sample_actions() -> None:  # noqa: PLR0914, PLR0915
    """Verify tiled prefill FP64 parity, EOD left-fill, fork independence, staleness, and sample_actions."""
    from dataclasses import replace  # noqa: PLC0415

    from aro.inference import fork_state  # noqa: PLC0415

    seed_all(941)
    base_cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    cfg = replace(base_cfg, eod_token_id=0, max_seq_len=32)
    model = AROLanguageModel(cfg).double().eval()
    sess = StaticInferenceSession(model)
    ids = torch.tensor(
        [
            [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            [0, 3, 4, 0, 7, 8, 9, 10, 11, 12, 13, 14],
        ],
        dtype=torch.long,
    )
    # 1. Tiled prefill (tile_size=4) matches untiled prefill & eager forward to <= 1e-12 in FP64!
    pts_dense, st_dense = sess.prefill_points(ids[:, :10], max_capacity=14, tile_size=256)
    pts_tiled, st_tiled = sess.prefill_points(ids[:, :10], max_capacity=14, tile_size=4)
    torch.testing.assert_close(pts_tiled, pts_dense, atol=1e-12, rtol=1e-12)
    for t in range(10, 12):
        p_d = sess.decode_step_probs(ids[:, t : t + 1], st_dense)
        p_t = sess.decode_step_probs(ids[:, t : t + 1], st_tiled)
        torch.testing.assert_close(p_t, p_d, atol=1e-12, rtol=1e-12)

    # 2. `fork_state` produces independent mutable rows (diverging tokens never corrupt sibling row).
    _, base_st = sess.prefill_points(ids[:1, :4], max_capacity=10)
    forked = fork_state(base_st, 2)
    _ = sess.decode_step_probs(torch.tensor([[3], [7]], dtype=torch.long), forked)
    p_after = sess.decode_step_probs(torch.tensor([[5], [5]], dtype=torch.long), forked)
    ref0 = sess.forward_tail_probs(torch.cat([ids[:1, :4], torch.tensor([[3, 5]])], dim=1), n_tail=1).squeeze(1)
    ref1 = sess.forward_tail_probs(torch.cat([ids[:1, :4], torch.tensor([[7, 5]])], dim=1), n_tail=1).squeeze(1)
    torch.testing.assert_close(p_after[0:1], ref0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(p_after[1:2], ref1, atol=1e-12, rtol=1e-12)

    # 3. `sample_actions` with variable-length EOD left-fill + stale rejection.
    ab = sess.sample_actions(
        [[5, 6, 7], [4, 5, 6, 7, 8, 9]],
        max_new_tokens=4,
        group_size=2,
        temperature=1.0,
        top_k=0,
        seeds=[11, 22, 33, 44],
        tile_size=3,
        check_every=2,
    )
    assert len(ab.action_ids) == 4
    assert ab.group_indices == (0, 0, 1, 1)
    # First-token behavior log-prob matches exact teacher-forced `forward_action_log_probs`!
    for row_i in range(4):
        seq = (0, *ab.prompt_ids[row_i], *ab.action_ids[row_i])
        seq_t = torch.tensor([seq], dtype=torch.long)
        lp_tf = model.forward_action_log_probs(seq_t[:, :-1], seq_t[:, 1:], None)[0]
        got_lp = lp_tf[len(ab.prompt_ids[row_i]) :]
        torch.testing.assert_close(
            got_lp, torch.tensor(ab.behavior_log_probs[row_i], dtype=torch.float64), atol=1e-11, rtol=1e-11
        )

    # Mutating weights invalidates stale session AND stale IncrementalDecodeState (#13)!
    with torch.no_grad():
        _ = model.log_gamma.add_(0.05)
    with pytest.raises(RuntimeError, match="stale"):
        _ = sess.forward_tail_points(ids[:, :4], n_tail=1)
    with pytest.raises(RuntimeError, match="Model parameters changed"):
        _ = sess.decode_step_points(torch.zeros((1, 1), dtype=torch.long), base_st)
    fresh_sess = StaticInferenceSession(model)
    with pytest.raises(RuntimeError, match="IncrementalDecodeState"):
        _ = fresh_sess.decode_step_points(torch.zeros((1, 1), dtype=torch.long), base_st)

    # `sample_actions` logs exact draw-distribution log-probs at T != 1, top_k > 0, and greedy T == 0 (#12)!
    import copy  # noqa: PLC0415

    p_toks = [[0, 5, 6, 7]]
    ab_greedy = fresh_sess.sample_actions(p_toks, max_new_tokens=1, group_size=1, temperature=0.0, top_k=0)
    assert ab_greedy.behavior_log_probs[0][0] == pytest.approx(0.0, abs=1e-12)
    ab_t05 = fresh_sess.sample_actions(p_toks, max_new_tokens=1, group_size=1, temperature=0.5, top_k=0, seeds=[7])
    m_t05 = copy.deepcopy(model)
    with torch.no_grad():
        target_gamma = 2.0 * fresh_sess.readout_gamma
        _ = m_t05.log_gamma.copy_(target_gamma - 0.25 / target_gamma)
    lp_t05 = StaticInferenceSession(m_t05).forward_tail_log_probs(
        torch.tensor(p_toks, dtype=torch.long), n_tail=1
    )[(0, 0)]
    assert ab_t05.behavior_log_probs[0][0] == pytest.approx(float(lp_t05[ab_t05.action_ids[0][0]].item()), abs=1e-11)
    ab_topk = fresh_sess.sample_actions(p_toks, max_new_tokens=1, group_size=1, temperature=1.0, top_k=4, seeds=[7])
    raw_lp = fresh_sess.forward_tail_log_probs(torch.tensor(p_toks, dtype=torch.long), n_tail=1)[(0, 0)]
    top_vals, top_idx = torch.topk(raw_lp, k=4, dim=-1)
    top_lps = torch.log_softmax(top_vals, dim=-1)
    chosen_tok = ab_topk.action_ids[0][0]
    chosen_pos = int((top_idx == chosen_tok).nonzero(as_tuple=False)[(0, 0)].item())
    assert ab_topk.behavior_log_probs[0][0] == pytest.approx(float(top_lps[chosen_pos].item()), abs=1e-11)

    with pytest.raises(ValueError, match="repeats"):
        _ = fork_state(base_st, 0)
    # Test sample_actions guards + early stop path (`im_end` and `eod_error`).
    with pytest.raises(ValueError, match="tile_size"):
        _ = fresh_sess.prefill_points(ids[:, :4], max_capacity=8, tile_size=0)
    with pytest.raises(ValueError, match="at least one prompt"):
        _ = fresh_sess.sample_actions([], max_new_tokens=2)
    with pytest.raises(ValueError, match="non-empty"):
        _ = fresh_sess.sample_actions([[]], max_new_tokens=2)
    with pytest.raises(ValueError, match="positive"):
        _ = fresh_sess.sample_actions([[5, 6]], max_new_tokens=0)
    with pytest.raises(ValueError, match="per-trajectory seeds"):
        _ = fresh_sess.sample_actions([[5, 6]], max_new_tokens=2, group_size=2, seeds=[1])
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        _ = fresh_sess.sample_actions([[5] * 30], max_new_tokens=5)
    no_eod_sess = StaticInferenceSession(AROLanguageModel(replace(cfg, eod_token_id=None)).eval())
    with pytest.raises(ValueError, match="eod_token_id"):
        _ = no_eod_sess.sample_actions([[5, 6], [5, 6, 7]], max_new_tokens=2)
    _ = no_eod_sess.sample_actions([[5, 6], [7, 8]], max_new_tokens=2, group_size=1)


def test_compile_decode_layers_and_per_prompt_token_limits() -> None:  # noqa: PLR0914
    """Verify compiled per-layer decode parity across shapes/EOD/weight-updates and per-prompt token caps."""
    seed_all(17)
    cfg = AROLMConfig(
        vocab_size=32,
        num_channels=4,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=8,
        max_seq_len=32,
        eod_token_id=0,
    )
    model = AROLanguageModel(cfg).eval()
    compiled_layers = compile_decode_layers(model)
    with pytest.raises(ValueError, match="compiled decode layers"):
        _ = StaticInferenceSession(model, compiled_decode_layers=compiled_layers[:1])

    eager_sess = StaticInferenceSession(model)
    comp_sess = StaticInferenceSession(model, compiled_decode_layers=compiled_layers)

    # Compare multi-step decode across singleton (bsz=1) and batched (bsz=3) with EOD reset & changing capacities.
    for bsz, cap in ((1, 16), (3, 24)):
        prompt = torch.randint(1, 30, (bsz, 5))
        prompt[:, 0] = 0
        _, st_e = eager_sess.prefill_points(prompt, max_capacity=cap)
        _, st_c = comp_sess.prefill_points(prompt, max_capacity=cap)
        step_toks = [
            torch.full((bsz, 1), 7, dtype=torch.long),
            torch.zeros((bsz, 1), dtype=torch.long),  # EOD document reset
            torch.full((bsz, 1), 9, dtype=torch.long),
        ]
        for tok_in in step_toks:
            pts_e = eager_sess.decode_step_points(tok_in, st_e)
            pts_c = comp_sess.decode_step_points(tok_in, st_c)
            torch.testing.assert_close(pts_c, pts_e, atol=1e-5, rtol=1e-5)

    # Reusing compiled_layers on a fresh session after weight mutation reflects the NEW weights accurately!
    with torch.no_grad():
        _ = model.token_emb.add_(0.05)
    eager_after = StaticInferenceSession(model)
    comp_after = StaticInferenceSession(model, compiled_decode_layers=compiled_layers)
    p2 = torch.tensor([[0, 3, 4, 5], [0, 6, 7, 8]], dtype=torch.long)
    _, st_e2 = eager_after.prefill_points(p2, max_capacity=16)
    _, st_c2 = comp_after.prefill_points(p2, max_capacity=16)
    tok_next = torch.tensor([[11], [12]], dtype=torch.long)
    torch.testing.assert_close(
        comp_after.decode_step_points(tok_next, st_c2),
        eager_after.decode_step_points(tok_next, st_e2),
        atol=1e-5,
        rtol=1e-5,
    )

    # Per-prompt `max_new_tokens_per_prompt` enforces independent row caps and stop reasons cleanly.
    ab = comp_after.sample_actions(
        [[0, 3, 4], [0, 5, 6, 7, 8]],
        max_new_tokens=6,
        max_new_tokens_per_prompt=[2, 5],
        group_size=2,
        temperature=1.0,
        top_k=0,
        im_end_token_id=2,
        seeds=[10, 11, 12, 13],
        check_every=2,
    )
    assert len(ab.action_ids) == 4
    for row in (0, 1):
        assert 1 <= len(ab.action_ids[row]) <= 2
        assert len(ab.behavior_log_probs[row]) == len(ab.action_ids[row])
    for row in (2, 3):
        assert 1 <= len(ab.action_ids[row]) <= 5
        assert len(ab.behavior_log_probs[row]) == len(ab.action_ids[row])
    with pytest.raises(ValueError, match="per-prompt token limits"):
        _ = comp_after.sample_actions([[0, 3]], max_new_tokens=4, max_new_tokens_per_prompt=[2, 3])
    with pytest.raises(ValueError, match="positive"):
        _ = comp_after.sample_actions([[0, 3]], max_new_tokens=4, max_new_tokens_per_prompt=[0])
