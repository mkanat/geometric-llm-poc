"""Stage B / B.2 StaticInferenceSession parity, rolling window, and compile tests."""

from __future__ import annotations

import copy
from copy import deepcopy
from dataclasses import asdict, replace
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
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from aro.inference import ActionBatch, IncrementalDecodeState


def test_graph_stepper_batch_lifetime_and_eod(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise capture scheduling and variable token/position inputs with a CPU stand-in."""
    seed_all(71)
    model = AROLanguageModel(_make_stage_b2_static_configs()["subspace_eod"]).eval()
    with pytest.raises(ValueError, match="compiled CUDA FP32"):
        _ = StaticInferenceSession(model, graph_decode=True)
    direct = StaticInferenceSession(model)
    session = StaticInferenceSession(model)
    captures: list[int] = []

    def record(ids: torch.Tensor, position: torch.Tensor, state: IncrementalDecodeState) -> Callable[[], torch.Tensor]:
        captures.append(state.cur_len)

        def replay() -> torch.Tensor:
            assert position.item() == state.cur_len
            return session._decode_step_core(ids, position, state)  # pyright: ignore[reportPrivateUsage]

        return replay

    monkeypatch.setattr(session, "_capture_action_step", record)
    monkeypatch.setattr(session, "graph_decode", True)
    prefix = torch.tensor([[0, 5], [6, 4]])
    _, state = session.prefill(prefix, max_capacity=10)
    _, reference = direct.prefill(prefix, max_capacity=10)
    with pytest.raises(RuntimeError, match="different or stale"):
        _ = session.action_stepper(reference)
    step = session.action_stepper(state)
    with pytest.raises(ValueError, match="token input"):
        _ = step(torch.tensor([3, 4]))
    for i in range(8):
        tokens = torch.tensor([[0 if i == 5 else 3], [i + 1]])
        assert torch.equal(step(tokens), direct.decode_step_points(tokens, reference))
    assert captures == [6]
    assert state.graph_replays == 4
    assert state.cur_len == 10
    assert torch.equal(state.doc_start, torch.tensor([8, 0]))
    with pytest.raises(ValueError, match="capacity"):
        _ = step(torch.tensor([[4], [5]]))

    def sample(active: StaticInferenceSession, temp: float) -> ActionBatch:
        return active.sample_actions(
            [[0, 7, 3], [1]], group_size=2, max_new_tokens=10, temperature=temp,
            seeds=[2, 3, 4, 5], check_every=8, max_new_tokens_per_prompt=[3, 10],
        )

    for temp in (0.0, 1.0):
        assert sample(session, temp) == sample(direct, temp)
    assert captures == [6, 7, 7]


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
        t_probs = session.probs_from_points(session.forward_tail_points(ids, n_tail=n_tail))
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
        lambda: sess32.probs_from_points(sess32.forward_tail_points(ids, n_tail=4)), expected_dtype=torch.float32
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
            got_p = sess.probs_from_points(sess.forward_tail_points(ids, n_tail=1))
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
    cfg = replace(_make_stage_b2_static_configs()["sep_qk_alt"], eod_token_id=0)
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
        _ = sess.probs_from_points(sess.forward_tail_points(ids, n_tail=1))
    with pytest.raises(RuntimeError, match="Model parameters changed"):
        _ = sess.prefill(ids[:, :4], max_capacity=8)

    # StaticInferenceSession rejects execution inside fast_hopper_mode().
    fresh = StaticInferenceSession(model)
    with fast_hopper_mode():
        with pytest.raises(RuntimeError, match="reference mode"):
            _ = StaticInferenceSession(model)
        with pytest.raises(RuntimeError, match="reference mode"):
            _ = fresh.probs_from_points(fresh.forward_tail_points(ids, n_tail=1))


def _eod_session(seed: int) -> tuple[AROLanguageModel, StaticInferenceSession]:
    seed_all(seed)
    base_cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    model = AROLanguageModel(replace(base_cfg, eod_token_id=0, max_seq_len=32)).double().eval()
    return model, StaticInferenceSession(model)


def _assert_stop_reasons_match_actions(ab: ActionBatch, limits: Sequence[int], *, im_end: int = 2, eod: int = 0) -> None:
    """Each trajectory ends at its first stop token, or runs to its token limit without one."""
    assert len(ab.stop_reasons) == len(ab.action_ids) == len(limits)
    for ids, lps, reason, limit in zip(ab.action_ids, ab.behavior_log_probs, ab.stop_reasons, limits, strict=True):
        assert 1 <= len(ids) <= limit
        assert len(lps) == len(ids)
        assert im_end not in ids[:-1]
        assert eod not in ids[:-1]
        if reason == "im_end":
            assert ids[-1] == im_end
        elif reason == "eod_error":
            assert ids[-1] == eod
        else:
            assert reason == "max_tokens"
            assert len(ids) == limit
            assert ids[-1] not in {im_end, eod}


_EOD_IDS_B2 = torch.tensor(
    [
        [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [0, 3, 4, 0, 7, 8, 9, 10, 11, 12, 13, 14],
    ],
    dtype=torch.long,
)


def test_tiled_prefill_matches_dense_prefill_fp64() -> None:
    _, sess = _eod_session(941)
    ids = _EOD_IDS_B2
    pts_dense, st_dense = sess.prefill_points(ids[:, :10], max_capacity=14, tile_size=256)
    pts_tiled, st_tiled = sess.prefill_points(ids[:, :10], max_capacity=14, tile_size=4)
    torch.testing.assert_close(pts_tiled, pts_dense, atol=1e-12, rtol=1e-12)
    for t in range(10, 12):
        p_d = sess.decode_step_probs(ids[:, t : t + 1], st_dense)
        p_t = sess.decode_step_probs(ids[:, t : t + 1], st_tiled)
        torch.testing.assert_close(p_t, p_d, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="tile_size"):
        _ = sess.prefill_points(ids[:, :4], max_capacity=8, tile_size=0)


def test_forked_state_rows_decode_independently() -> None:
    from aro.inference import fork_state  # noqa: PLC0415

    _, sess = _eod_session(941)
    ids = _EOD_IDS_B2
    _, base_st = sess.prefill_points(ids[:1, :4], max_capacity=10)
    forked = fork_state(base_st, 2)
    _ = sess.decode_step_probs(torch.tensor([[3], [7]], dtype=torch.long), forked)
    p_after = sess.decode_step_probs(torch.tensor([[5], [5]], dtype=torch.long), forked)
    ref0 = sess.probs_from_points(sess.forward_tail_points(torch.cat([ids[:1, :4], torch.tensor([[3, 5]])], dim=1), n_tail=1)).squeeze(1)
    ref1 = sess.probs_from_points(sess.forward_tail_points(torch.cat([ids[:1, :4], torch.tensor([[7, 5]])], dim=1), n_tail=1)).squeeze(1)
    torch.testing.assert_close(p_after[0:1], ref0, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(p_after[1:2], ref1, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="repeats"):
        _ = fork_state(base_st, 0)


def test_sample_actions_left_fills_prompts_and_records_teacher_forced_log_probs() -> None:
    model, sess = _eod_session(941)
    ab = sess.sample_actions(
        [[5, 6, 7], [4, 5, 6, 7, 8, 9]],
        max_new_tokens=4,
        group_size=2,
        temperature=1.0,
        top_k=0,
        seeds=[11, 22, 33, 44],
        check_every=2,
    )
    assert ab.group_indices == (0, 0, 1, 1)
    assert ab.prompt_ids == ((5, 6, 7), (5, 6, 7), (4, 5, 6, 7, 8, 9), (4, 5, 6, 7, 8, 9))
    _assert_stop_reasons_match_actions(ab, [4, 4, 4, 4])
    # Behavior log-probs match exact teacher-forced `forward_action_log_probs` after an EOD prefix.
    for row_i in range(4):
        seq = (0, *ab.prompt_ids[row_i], *ab.action_ids[row_i])
        seq_t = torch.tensor([seq], dtype=torch.long)
        lp_tf = model.forward_action_log_probs(seq_t[:, :-1], seq_t[:, 1:], None)[0]
        got_lp = lp_tf[len(ab.prompt_ids[row_i]) :]
        torch.testing.assert_close(
            got_lp, torch.tensor(ab.behavior_log_probs[row_i], dtype=torch.float64), atol=1e-11, rtol=1e-11
        )


def test_sample_actions_stops_at_im_end_or_eod_tokens() -> None:
    _, sess = _eod_session(941)
    prompt = [[5, 6, 7]]
    raw_lp = sess.forward_tail_log_probs(torch.tensor(prompt, dtype=torch.long), n_tail=1)[(0, 0)]
    greedy_tok = int(raw_lp.argmax().item())
    other_tok = (greedy_tok + 1) % int(raw_lp.numel())

    ab_im_end = sess.sample_actions(
        prompt, max_new_tokens=4, temperature=0.0, im_end_token_id=greedy_tok
    )
    assert ab_im_end.action_ids == ((greedy_tok,),)
    assert ab_im_end.stop_reasons == ("im_end",)

    seed_all(941)
    base_cfg = _make_stage_b2_static_configs()["sep_qk_alt"]
    eod_model = AROLanguageModel(replace(base_cfg, eod_token_id=greedy_tok, max_seq_len=32)).double().eval()
    ab_eod = StaticInferenceSession(eod_model).sample_actions(
        prompt, max_new_tokens=4, temperature=0.0, im_end_token_id=other_tok
    )
    assert ab_eod.action_ids == ((greedy_tok,),)
    assert ab_eod.stop_reasons == ("eod_error",)


def test_weight_updates_invalidate_stale_sessions_and_decode_states() -> None:
    model, sess = _eod_session(941)
    ids = _EOD_IDS_B2
    _, base_st = sess.prefill_points(ids[:1, :4], max_capacity=10)
    with torch.no_grad():
        _ = model.log_gamma.add_(0.05)
    with pytest.raises(RuntimeError, match="stale"):
        _ = sess.forward_tail_points(ids[:, :4], n_tail=1)
    with pytest.raises(RuntimeError, match="Model parameters changed"):
        _ = sess.decode_step_points(torch.zeros((1, 1), dtype=torch.long), base_st)
    fresh_sess = StaticInferenceSession(model)
    with pytest.raises(RuntimeError, match="IncrementalDecodeState"):
        _ = fresh_sess.decode_step_points(torch.zeros((1, 1), dtype=torch.long), base_st)


def test_sample_actions_log_probs_follow_the_draw_distribution() -> None:  # noqa: PLR0914
    """Behavior log-probs are those of the distribution drawn from at T != 1, top_k > 0, and greedy T == 0."""
    model, sess = _eod_session(941)
    p_toks = [[0, 5, 6, 7]]
    ab_greedy = sess.sample_actions(p_toks, max_new_tokens=1, group_size=1, temperature=0.0, top_k=0)
    assert ab_greedy.behavior_log_probs[0][0] == pytest.approx(0.0, abs=1e-12)
    raw_lp = sess.forward_tail_log_probs(torch.tensor(p_toks, dtype=torch.long), n_tail=1)[(0, 0)]
    assert ab_greedy.action_ids[0][0] == int(raw_lp.argmax().item())

    ab_t05 = sess.sample_actions(p_toks, max_new_tokens=1, group_size=1, temperature=0.5, top_k=0, seeds=[7])
    m_t05 = copy.deepcopy(model)
    with torch.no_grad():
        target_gamma = 2.0 * sess.readout_gamma
        _ = m_t05.log_gamma.copy_(target_gamma - 0.25 / target_gamma)
    lp_t05 = StaticInferenceSession(m_t05).forward_tail_log_probs(
        torch.tensor(p_toks, dtype=torch.long), n_tail=1
    )[(0, 0)]
    assert ab_t05.behavior_log_probs[0][0] == pytest.approx(float(lp_t05[ab_t05.action_ids[0][0]].item()), abs=1e-11)

    ab_topk = sess.sample_actions(p_toks, max_new_tokens=1, group_size=1, temperature=1.0, top_k=4, seeds=[7])
    top_vals, top_idx = torch.topk(raw_lp, k=4, dim=-1)
    top_lps = torch.log_softmax(top_vals, dim=-1)
    chosen_tok = ab_topk.action_ids[0][0]
    assert bool((top_idx == chosen_tok).any())
    chosen_pos = int((top_idx == chosen_tok).nonzero(as_tuple=False)[(0, 0)].item())
    assert ab_topk.behavior_log_probs[0][0] == pytest.approx(float(top_lps[chosen_pos].item()), abs=1e-11)


def test_sample_actions_rejects_invalid_requests() -> None:
    _, sess = _eod_session(941)
    with pytest.raises(ValueError, match="at least one prompt"):
        _ = sess.sample_actions([], max_new_tokens=2)
    with pytest.raises(ValueError, match="non-empty"):
        _ = sess.sample_actions([[]], max_new_tokens=2)
    with pytest.raises(ValueError, match="positive"):
        _ = sess.sample_actions([[5, 6]], max_new_tokens=0)
    with pytest.raises(ValueError, match="per-trajectory seeds"):
        _ = sess.sample_actions([[5, 6]], max_new_tokens=2, group_size=2, seeds=[1])
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        _ = sess.sample_actions([[5] * 30], max_new_tokens=5)


def test_variable_length_prompts_need_an_eod_for_left_fill() -> None:
    seed_all(941)
    cfg = replace(_make_stage_b2_static_configs()["sep_qk_alt"], max_seq_len=32)
    no_eod_sess = StaticInferenceSession(AROLanguageModel(cfg).eval())
    with pytest.raises(ValueError, match="eod_token_id"):
        _ = no_eod_sess.sample_actions([[5, 6], [5, 6, 7]], max_new_tokens=2)
    ab = no_eod_sess.sample_actions([[5, 6], [7, 8]], max_new_tokens=2, group_size=1)
    assert ab.prompt_ids == ((5, 6), (7, 8))
    assert all(1 <= len(ids) <= 2 for ids in ab.action_ids)


def test_compiled_decode_layers_match_eager_decode() -> None:  # noqa: PLR0914
    """Verify compiled per-layer decode parity across shapes, EOD resets, and weight updates."""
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


def test_sample_actions_enforces_per_prompt_token_limits() -> None:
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
    sess = StaticInferenceSession(AROLanguageModel(cfg).eval())
    ab = sess.sample_actions(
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
    _assert_stop_reasons_match_actions(ab, [2, 2, 5, 5])
    with pytest.raises(ValueError, match="per-prompt token limits"):
        _ = sess.sample_actions([[0, 3]], max_new_tokens=4, max_new_tokens_per_prompt=[2, 3])
    with pytest.raises(ValueError, match="positive"):
        _ = sess.sample_actions([[0, 3]], max_new_tokens=4, max_new_tokens_per_prompt=[0])
