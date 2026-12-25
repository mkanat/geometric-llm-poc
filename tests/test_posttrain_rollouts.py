"""Tests for online RL rollout collection, multi-turn raw tool append parity, stop slicing, and replay ratios."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    V5_SPECIAL_TOKENS,
    render_tool_continuation,
)
from aro.data.posttrain_tasks import Task, make_math, make_tool_world
from aro.inference import ActionBatch, StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.train.posttrain_rollouts import (
    RolloutBatch,
    RolloutTrajectory,
    chunk_by_capacity,
    collect,
    shard_global_minibatches,
    step_tool_world_turn,
)
from aro.train.posttrain_runner import max_replay_ratio_error

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import ToolWorldState


def _tiny_tok_and_model() -> tuple[Tokenizer, list[bytes], AROLanguageModel]:
    tok = Tokenizer(BPE(unk_token=None))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)  # type: ignore[assignment]
    tok.decoder = ByteLevelDecoder()  # type: ignore[assignment]
    tok.train_from_iterator(
        [
            "system\nuser\nassistant\ntool\nCompute 12 * 7 - 5. Write the final answer inside \\boxed{79}.",
            '{"id":"c0","name":"lookup_inventory","arguments":{"sku":"SKU-101"}}',
            "Order units of SKU backup warehouse shipment quote total_cost within_budget",
        ],
        trainer=BpeTrainer(
            vocab_size=320,
            min_frequency=1,
            special_tokens=list(V5_SPECIAL_TOKENS),
            initial_alphabet=ByteLevel.alphabet(),
        ),
    )
    tok.encode_special_tokens = True
    bt = [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]
    seed_all(404)
    cfg = AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        max_seq_len=2048,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=2,
        n_heads=2,
        scalar_dim=16,
        scalar_ffn_hidden_dims=(32, 32),
        scalar_metric_head_dims=(8, 8),
        eod_token_id=EOD_ID,
    )
    return tok, bt, AROLanguageModel(cfg)


def test_collect_replay_ratio_and_stable_work_sharding() -> None:
    """Frozen rollout behavior log-probs match teacher-forced `forward_action_log_probs` with near-unit ratio."""
    tok, bt, model = _tiny_tok_and_model()
    _ = model.eval()
    session = StaticInferenceSession(model)
    tasks = [
        Task(t.task_id, t.group_id, t.domain, t.prompt_turns, t.private_key, max_new_tokens=6)
        for t in (make_math(1, level=1), make_math(2, level=1))
    ]

    batch = collect(
        session,
        tasks,
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, act, _w: (1.0 if len(act) > 0 else 0.0, None),
        seed=13,
        cumulative_action_budget=3,
    )
    assert len(batch.trajectories) == 4
    assert all(sum(t.action_mask) <= 3 for t in batch.trajectories)
    mb = batch.to_single_minibatch()
    assert mb.policy_version == 0
    assert max_replay_ratio_error(model, mb) < 1e-4

    # Empty collect raises; past deadline truncates cleanly (Round 5 P1-11).
    trunc_b = collect(
        session,
        tasks,
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (0.0, None),
        stop_deadline_unix=0.0,
    )
    assert trunc_b.truncated_by_deadline is True
    assert trunc_b.trajectories == ()
    with pytest.raises(ValueError, match="non-empty"):
        _ = collect(session, [], group_size=2, policy_version=0, tok=tok, byte_table=bt, verifier=lambda _t, _a, _w: (0.0, None))


def test_multiturn_raw_tool_append_and_host_token_masking(monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: PLR0914, PLR0915
    """Multi-turn tool rollout appends exact raw `render_tool_continuation` tokens with mask=False and tracks premature EOD."""
    tok, bt, model = _tiny_tok_and_model()
    _ = model.eval()
    session = StaticInferenceSession(model)
    world = make_tool_world(seed=5, turns=4)
    task = world.to_task()
    call_json = f'{{"id":"c0","name":"lookup_inventory","arguments":{{"sku":"{world.sku}"}}}}'
    turn0_ids = (TOOL_CALL_OPEN_ID, *tok.encode(call_json, add_special_tokens=False).ids, TOOL_CALL_CLOSE_ID, IM_END_ID)
    turn1_ids = (*tok.encode("done", add_special_tokens=False).ids, IM_END_ID)
    eod_turn = (EOD_ID,)

    # Round 5 P1-14: Turn 0 shares ONE prompt prefill across `group_size=2`, then sample 0 continues to Turn 1!
    scripted: list[tuple[tuple[int, ...], Literal["im_end", "eod_error", "max_tokens"]]] = [
        (turn0_ids, "im_end"),
        (eod_turn, "eod_error"),
        (turn1_ids, "im_end"),
    ]
    call_idx = 0

    def _fake_sample_actions(
        prompt_ids: list[list[int]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        **kwargs: object,
    ) -> ActionBatch:
        nonlocal call_idx
        _ = (max_new_tokens, kwargs)
        acts: list[tuple[int, ...]] = []
        lps: list[tuple[float, ...]] = []
        rsns: list[Literal["im_end", "eod_error", "max_tokens"]] = []
        for _ in range(group_size):
            act, reason = scripted[call_idx]
            call_idx += 1
            acts.append(act)
            lps.append(tuple(-1.0 for _ in act))
            rsns.append(reason)
        return ActionBatch(
            prompt_ids=tuple(tuple(prompt_ids[0]) for _ in range(group_size)),
            action_ids=tuple(acts),
            behavior_log_probs=tuple(lps),
            stop_reasons=tuple(rsns),
            group_indices=tuple(0 for _ in range(group_size)),
        )

    monkeypatch.setattr(session, "sample_actions", _fake_sample_actions)
    batch = collect(
        session,
        [task],
        group_size=2,
        policy_version=1,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, w: (1.0 if (w is not None and "lookup_inventory" in w.transitions_done) else 0.0, None),
        tool_worlds={task.task_id: world},
    )
    t_ok, t_eod = batch.trajectories
    assert t_ok.num_turns == 2
    assert t_ok.reward == pytest.approx(1.0)
    # Forced host tool response tokens between turn0 and turn1 must have action_mask=False!
    # Reconstruct exact host continuation from advancing the world by the exact tool call.
    from aro.data.chat_format import ToolCall  # noqa: PLC0415
    from aro.data.posttrain_tasks import advance  # noqa: PLC0415

    _, tool_turn = advance(world, [ToolCall("c0", "lookup_inventory", {"sku": world.sku})])
    expected_host = render_tool_continuation(tok, tool_turn)
    from aro.data.chat_format import render_generation_prefix  # noqa: PLC0415

    base_len = 1 + len(render_generation_prefix(tok, task.prompt_turns))
    host_start = base_len + len(turn0_ids)
    assert t_ok.full_ids[host_start : host_start + len(expected_host)] == expected_host
    assert not any(t_ok.action_mask[host_start : host_start + len(expected_host)])

    # Premature EOD terminates immediately with zero reward and `premature_eod` reason.
    assert t_eod.stop_reason == "eod_error"
    assert t_eod.reward == pytest.approx(0.0)
    assert t_eod.failure_reason == "premature_eod"

    # Cover single-turn premature EOD and `max_replay_ratio_error` on train mode / empty mask.
    math_t = make_math(9, level=1)
    scripted_single: list[tuple[tuple[int, ...], Literal["im_end", "eod_error", "max_tokens"]]] = [
        ((EOD_ID,), "eod_error")
    ]

    def _single_eod(
        prompt_ids: list[list[int]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        **kwargs: object,
    ) -> ActionBatch:
        _ = (max_new_tokens, group_size, kwargs)
        act, rsn = scripted_single[0]
        return ActionBatch(
            prompt_ids=(tuple(prompt_ids[0]),),
            action_ids=(act,),
            behavior_log_probs=((-1.0,),),
            stop_reasons=(rsn,),
            group_indices=(0,),
        )

    monkeypatch.setattr(session, "sample_actions", _single_eod)
    b_eod = collect(
        session,
        [math_t],
        group_size=1,
        policy_version=2,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
    )
    assert b_eod.trajectories[0].failure_reason == "premature_eod"

    # Reused call ID in multi-turn tool loop breaks cleanly without corrupting host state.
    w_after_t0, host_t0, err_t0, done_t0 = step_tool_world_turn(world, turn0_ids, bt, tok)
    assert err_t0 is None
    assert done_t0 is False
    assert host_t0 == expected_host
    w_after_dup, host_dup, err_dup, done_dup = step_tool_world_turn(w_after_t0, turn0_ids, bt, tok)
    assert w_after_dup == w_after_t0
    assert host_dup is None
    assert err_dup == "reused_call_id"
    assert done_dup is True

    scripted_dup: list[tuple[tuple[int, ...], Literal["im_end", "eod_error", "max_tokens"]]] = [
        (turn0_ids, "im_end"),
        (turn0_ids, "im_end"),
    ]
    dup_i = 0

    def _dup_call(
        prompt_ids: list[list[int]], *, max_new_tokens: int, group_size: int = 1, **kwargs: object
    ) -> ActionBatch:
        nonlocal dup_i
        _ = (max_new_tokens, group_size, kwargs)
        act, rsn = scripted_dup[dup_i]
        dup_i += 1
        return ActionBatch(
            prompt_ids=(tuple(prompt_ids[0]),),
            action_ids=(act,),
            behavior_log_probs=(tuple(-1.0 for _ in act),),
            stop_reasons=(rsn,),
            group_indices=(0,),
        )

    monkeypatch.setattr(session, "sample_actions", _dup_call)
    b_dup = collect(
        session,
        [task],
        group_size=1,
        policy_version=3,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
        tool_worlds={task.task_id: world},
    )
    dup_traj = b_dup.trajectories[0]
    assert dup_traj.num_turns == 2
    assert dup_traj.reward == pytest.approx(0.0)
    assert dup_traj.failure_reason is not None
    assert dup_traj.failure_reason == "reused_call_id"
    # No second host continuation was appended and the caller's initial world state was not mutated.
    assert len(dup_traj.full_ids) == base_len + len(turn0_ids) + len(expected_host) + len(turn0_ids)
    assert world.transitions_done == ()
    assert world.used_call_ids == frozenset()

    import torch  # noqa: PLC0415

    from aro.train.posttrain_runner import OnlineRolloutMinibatch  # noqa: PLC0415

    _ = model.train()
    empty_mb = OnlineRolloutMinibatch(
        policy_version=0,
        ids=torch.tensor([[0, 5, 6]]),
        targets=torch.tensor([[5, 6, 2]]),
        action_mask=torch.zeros((1, 3), dtype=torch.bool),
        old_lp=torch.zeros((1, 3)),
        rewards=torch.tensor([0.0]),
        group_ids=torch.tensor([0]),
    )
    assert max_replay_ratio_error(model, empty_mb) == pytest.approx(0.0)
    assert model.training

    # Cover budget exhaustion (`step_budget <= 0`) and oversized host append inside multi-turn collect.
    tight_cfg = AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        max_seq_len=base_len,
        num_channels=4,
        spatial_dim=8,
        emergent_frame_dim=8,
        n_layers=1,
        n_heads=2,
        scalar_dim=16,
        eod_token_id=EOD_ID,
    )
    tight_sess = StaticInferenceSession(AROLanguageModel(tight_cfg).eval())
    b_tight = collect(
        tight_sess,
        [task],
        group_size=1,
        policy_version=4,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (0.0, "no_budget"),
        tool_worlds={task.task_id: world},
    )
    assert b_tight.trajectories[0].num_turns == 0

    # Complete 4-call + 5th terminal answer recovery loop succeeds end-to-end (#25)!
    import json  # noqa: PLC0415

    from aro.train.posttrain_rewards import verify_tool_turn  # noqa: PLC0415

    w_full = make_tool_world(seed=17, turns=4)
    t_full = w_full.to_task()
    full_turns = [
        (
            TOOL_CALL_OPEN_ID,
            *tok.encode(json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": w_full.sku}}), add_special_tokens=False).ids,
            TOOL_CALL_CLOSE_ID,
            IM_END_ID,
        ),
        (
            TOOL_CALL_OPEN_ID,
            *tok.encode(json.dumps({"id": "c1", "name": "check_warehouse", "arguments": {"warehouse": w_full.primary_warehouse}}), add_special_tokens=False).ids,
            TOOL_CALL_CLOSE_ID,
            IM_END_ID,
        ),
        (
            TOOL_CALL_OPEN_ID,
            *tok.encode(json.dumps({"id": "c2", "name": "check_warehouse", "arguments": {"warehouse": w_full.backup_warehouse}}), add_special_tokens=False).ids,
            TOOL_CALL_CLOSE_ID,
            IM_END_ID,
        ),
        (
            TOOL_CALL_OPEN_ID,
            *tok.encode(
                json.dumps({"id": "c3", "name": "quote_shipment", "arguments": {"warehouse": w_full.backup_warehouse, "quantity": w_full.quantity}}),
                add_special_tokens=False,
            ).ids,
            TOOL_CALL_CLOSE_ID,
            IM_END_ID,
        ),
        (
            *tok.encode(
                json.dumps(
                    {
                        "total_cost": w_full.expected_final_total,
                        "within_budget": w_full.within_budget,
                        "warehouse": w_full.backup_warehouse,
                    }
                ),
                add_special_tokens=False,
            ).ids,
            IM_END_ID,
        ),
    ]
    full_idx = 0

    def _full_recovery(
        prompt_ids: list[list[int]], *, max_new_tokens: int, group_size: int = 1, **kwargs: object
    ) -> ActionBatch:
        nonlocal full_idx
        _ = (max_new_tokens, group_size, kwargs)
        act = full_turns[full_idx]
        full_idx += 1
        return ActionBatch(
            prompt_ids=(tuple(prompt_ids[0]),),
            action_ids=(act,),
            behavior_log_probs=(tuple(-0.5 for _ in act),),
            stop_reasons=("im_end",),
            group_indices=(0,),
        )

    monkeypatch.setattr(session, "sample_actions", _full_recovery)
    b_full = collect(
        session,
        [t_full],
        group_size=1,
        policy_version=5,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, a_ids, w: (
            (
                v := verify_tool_turn(
                    a_ids,
                    bt,
                    w.tools if w is not None else (),
                    expected_final_json={
                        "total_cost": w_full.expected_final_total,
                        "within_budget": w_full.within_budget,
                        "warehouse": w_full.backup_warehouse,
                    },
                    required_transitions=["lookup_inventory", "check_warehouse_primary", "check_warehouse_backup", "quote_shipment"],
                    completed_transitions=w.transitions_done if w is not None else (),
                )
            ).reward,
            v.failure_reason,
        ),
        tool_worlds={t_full.task_id: w_full},
    )
    assert b_full.trajectories[0].num_turns == 5
    assert b_full.trajectories[0].reward == pytest.approx(1.0)

    # Verify global two-minibatch sharding (Round 2 #8).
    mixed_tasks: list[Task] = [
        Task(f"t_{i}", f"g_{i}", ("math", "code", "tools", "grounded")[i % 4], math_t.prompt_turns, {}, max_new_tokens=16 + (i % 4) * 8)  # type: ignore[arg-type]
        for i in range(16)
    ]
    for w_sz in (1, 2, 4, 8):
        mb_shards = [shard_global_minibatches(mixed_tasks, world_size=w_sz, rank=r) for r in range(w_sz)]
        mb0_all = [t for s0, _ in mb_shards for _, t in s0]
        mb1_all = [t for _, s1 in mb_shards for _, t in s1]
        assert sorted(idx for s0, s1 in mb_shards for idx, _ in (*s0, *s1)) == list(range(16))
        # Both global minibatches have exact equal per-rank counts and balanced 4-domain histograms!
        assert [len(s0) for s0, _ in mb_shards] == [8 // w_sz] * w_sz
        assert [len(s1) for _, s1 in mb_shards] == [8 // w_sz] * w_sz
        assert {d: sum(1 for t in mb0_all if t.domain == d) for d in ("math", "code", "tools", "grounded")} == {
            "math": 2,
            "code": 2,
            "tools": 2,
            "grounded": 2,
        }
        assert {d: sum(1 for t in mb1_all if t.domain == d) for d in ("math", "code", "tools", "grounded")} == {
            "math": 2,
            "code": 2,
            "tools": 2,
            "grounded": 2,
        }
    with pytest.raises(ValueError, match="multiple"):
        _ = shard_global_minibatches(mixed_tasks[:6], world_size=4, rank=0)
    with pytest.raises(ValueError, match="rank="):
        _ = shard_global_minibatches(mixed_tasks, world_size=4, rank=4)

    # Direct zero-mock `step_tool_world_turn` checks for all 4 intermediate tool-call error branches.
    bad_extra_turn = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(
            json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": w_full.sku, "extra": 1}}),
            add_special_tokens=False,
        ).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    two_calls_turn = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": w_full.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c1", "name": "lookup_inventory", "arguments": {"sku": w_full.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    wrong_sku_turn = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": "WRONG-SKU"}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    for bad_turn, exp_err in (
        (bad_extra_turn, "extra_arg:extra"),
        (two_calls_turn, "multiple_dependent_calls_in_one_turn"),
        ((TOOL_CALL_OPEN_ID, IM_END_ID), "bad_stop:invalid_control"),
        (wrong_sku_turn, "call_mismatch"),
    ):
        next_w, host_ids, err, done = step_tool_world_turn(w_full, bad_turn, bt, tok)
        assert next_w == w_full
        assert host_ids is None
        assert err == exp_err
        assert done is True

    # Scripted `collect()` verifies a tool error short-circuits immediately with reward 0.0 without calling the verifier.
    def _bad_tool_sample(
        prompt_ids: list[list[int]], **kwargs: object
    ) -> ActionBatch:
        _ = kwargs
        return ActionBatch(
            prompt_ids=(tuple(prompt_ids[0]),),
            action_ids=(bad_extra_turn,),
            behavior_log_probs=(tuple(-0.5 for _ in bad_extra_turn),),
            stop_reasons=("im_end",),
            group_indices=(0,),
        )

    verifier_called = False

    def _should_not_verify(_t: Task, _a: tuple[int, ...], _w: ToolWorldState | None) -> tuple[float, str | None]:
        nonlocal verifier_called
        verifier_called = True
        return 1.0, None

    monkeypatch.setattr(session, "sample_actions", _bad_tool_sample)
    b_bad_tool = collect(
        session,
        [t_full],
        group_size=1,
        policy_version=6,
        tok=tok,
        byte_table=bt,
        verifier=_should_not_verify,
        tool_worlds={t_full.task_id: w_full},
    )
    assert verifier_called is False
    assert b_bad_tool.trajectories[0].reward == pytest.approx(0.0)
    assert b_bad_tool.trajectories[0].failure_reason == "extra_arg:extra"
    one_mb = b_bad_tool.to_single_minibatch()
    assert one_mb.ids.shape[0] == 1

    # Mismatched trajectory policy_version and global_group_ids length fail closed (#11, #26).
    t_good = RolloutTrajectory(
        task_id="t0", group_id=0, domain="math", policy_version=0,
        full_ids=(0, 5, 2), action_mask=(False, True, True), behavior_log_probs=(0.0, -1.0, -1.0),
        reward=1.0, stop_reason="im_end", failure_reason=None, num_turns=1,
    )
    t_bad_pv = RolloutTrajectory(
        task_id="t1", group_id=1, domain="math", policy_version=9,
        full_ids=(0, 5, 2), action_mask=(False, True, True), behavior_log_probs=(0.0, -1.0, -1.0),
        reward=0.0, stop_reason="im_end", failure_reason=None, num_turns=1,
    )
    with pytest.raises(ValueError, match="policy_version"):
        _ = RolloutBatch(0, (t_good, t_bad_pv)).to_single_minibatch()
    t_short = RolloutTrajectory(
        task_id="t1", group_id=1, domain="math", policy_version=0,
        full_ids=(0,), action_mask=(False,), behavior_log_probs=(0.0,),
        reward=0.0, stop_reason="im_end", failure_reason=None, num_turns=1,
    )
    with pytest.raises(ValueError, match="at least 2 tokens"):
        _ = RolloutBatch(0, (t_good, t_short)).to_single_minibatch()
    with pytest.raises(ValueError, match="global_group_ids"):
        _ = collect(
            session,
            [math_t],
            group_size=1,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (0.0, None),
            global_group_ids=[0, 1],
        )


def test_collect_batches_multiple_single_turn_tasks_preserving_order_and_seeds() -> None:
    """Multi-prompt single-turn `collect()` preserves task ordering, group IDs, strata, and deterministic sampling."""
    from dataclasses import replace  # noqa: PLC0415

    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    t0 = make_math(101, level=1, split="train")
    t1 = make_math(102, level=1, split="train")
    tasks = [replace(t0, max_new_tokens=6), replace(t1, max_new_tokens=6)]
    batch = collect(
        session,
        tasks,
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
        seed=42,
        strata_by_task={t0.task_id: "math_arithmetic", t1.task_id: "math_word"},
    )
    batch_repeat = collect(
        session,
        tasks,
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
        seed=42,
        strata_by_task={t0.task_id: "math_arithmetic", t1.task_id: "math_word"},
    )
    assert [tr.task_id for tr in batch.trajectories] == [t0.task_id, t0.task_id, t1.task_id, t1.task_id]
    assert [tr.group_id for tr in batch.trajectories] == [0, 0, 1, 1]
    assert [tr.stratum for tr in batch.trajectories] == [
        "math_arithmetic",
        "math_arithmetic",
        "math_word",
        "math_word",
    ]
    assert [tr.full_ids for tr in batch.trajectories] == [tr.full_ids for tr in batch_repeat.trajectories]


def test_python_tool_rollout_execution_recovery_and_guards(  # noqa: PLR0914, PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-turn `run_python` rollouts execute scripts in sandbox, support error recovery, enforce tool usage, and propagate infra errors."""
    from dataclasses import replace  # noqa: PLC0415

    from aro.data.chat_format import ToolCall, canonical_json, encode_literal  # noqa: PLC0415
    from aro.data.posttrain_tasks import make_python_tool_task  # noqa: PLC0415
    from aro.train.posttrain_rewards import verify_math  # noqa: PLC0415
    from aro.train.posttrain_rollouts import PythonToolState, step_python_tool_turn  # noqa: PLC0415
    from aro.train.posttrain_sandbox import (  # noqa: PLC0415
        SandboxInfraError,
        SandboxRawResult,
        SubprocessSandboxBackend,
    )

    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    backend = SubprocessSandboxBackend()
    py_task = replace(make_python_tool_task(19, split="train", include_debug_turn=True), max_new_tokens=128)
    assert py_task.reference_conversation is not None
    expected_ans = str(py_task.private_key["expected_answer"])
    buggy_call = py_task.reference_conversation.turns[2].tool_calls[0]
    golden_call = py_task.reference_conversation.turns[4].tool_calls[0]

    def _turn_ids(content: str = "", calls: tuple[ToolCall, ...] = ()) -> tuple[int, ...]:
        ids: list[int] = []
        if content:
            ids.extend(encode_literal(tok, content))
        for c in calls:
            ids.extend((TOOL_CALL_OPEN_ID, *encode_literal(tok, canonical_json(c.to_wire_dict())), TOOL_CALL_CLOSE_ID))
        ids.append(IM_END_ID)
        return tuple(ids)

    # 1. Direct `step_python_tool_turn` error paths + infra error propagation.
    bad_stop_out = step_python_tool_turn(
        _turn_ids("no end")[:-1], bt, tok, backend=backend, state=PythonToolState(expected_ans)
    )
    assert bad_stop_out[1] is not None
    assert bad_stop_out[1].startswith("bad_stop:")

    two_calls = (
        ToolCall(id="c1", name="run_python", arguments={"code": "print(1)"}),
        ToolCall(id="c2", name="run_python", arguments={"code": "print(2)"}),
    )
    assert step_python_tool_turn(_turn_ids(calls=two_calls), bt, tok, backend=backend, state=PythonToolState(expected_ans))[1] == (
        "multiple_python_calls_in_one_turn"
    )
    assert step_python_tool_turn(
        _turn_ids(calls=(golden_call,)), bt, tok, backend=backend, state=PythonToolState(expected_ans), allow_tool_calls=False
    )[1] == "max_python_tool_turns_exceeded"
    bad_schema = ToolCall(id="c3", name="wrong_tool", arguments={"code": "print(1)"})
    assert step_python_tool_turn(
        _turn_ids(calls=(bad_schema,)), bt, tok, backend=backend, state=PythonToolState(expected_ans)
    )[1] == "undeclared_tool:wrong_tool"
    assert step_python_tool_turn(
        _turn_ids(calls=(golden_call,)), bt, tok, backend=backend, state=PythonToolState(expected_ans, {golden_call.id})
    )[1] == "reused_call_id"
    bad_args = ToolCall(id="c4", name="run_python", arguments={"src": "print(1)"})
    assert step_python_tool_turn(
        _turn_ids(calls=(bad_args,)), bt, tok, backend=backend, state=PythonToolState(expected_ans)
    )[1] == "invalid_python_tool_args"

    class _InfraFailBackend:
        @staticmethod
        def run(payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = (payload_bytes, timeout_s)
            return SandboxRawResult(exit_code=127, stdout=b"", stderr=b"missing python")

    with pytest.raises(SandboxInfraError, match="run_python sandbox failure"):
        _ = step_python_tool_turn(
            _turn_ids(calls=(golden_call,)), bt, tok, backend=_InfraFailBackend(), state=PythonToolState(expected_ans)
        )

    # 2. Missing `sandbox_backend` for python_repl task raises ValueError.
    with pytest.raises(ValueError, match="requires sandbox_backend"):
        _ = collect(
            session,
            [py_task],
            group_size=1,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
        )

    # 3. Full multi-turn collect: sample 0 recovers from buggy -> golden -> final answer (reward 1.0);
    #    sample 1 skips run_python completely -> reward 0.0 ("missing_python_tool_call").
    scripted_turn0 = [
        _turn_ids(calls=(buggy_call,)),
        _turn_ids(content=f"\\boxed{{{expected_ans}}}"),
    ]
    scripted_followups = [
        _turn_ids(calls=(golden_call,)),
        _turn_ids(content=f"The result is \\boxed{{{expected_ans}}}."),
    ]
    call_idx = 0

    def _fake_sample(  # noqa: PLR0913
        prompt_ids: list[tuple[int, ...]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        im_end_token_id: int = IM_END_ID,
        seeds: list[int] | None = None,
        max_new_tokens_per_prompt: list[int] | None = None,
    ) -> ActionBatch:
        nonlocal call_idx
        _ = (max_new_tokens, temperature, top_k, im_end_token_id, seeds, max_new_tokens_per_prompt)
        if call_idx == 0:
            call_idx += 1
            acts = tuple(scripted_turn0[:group_size])
            stops: tuple[Literal["im_end", "eod_error", "max_tokens"], ...] = tuple(
                "im_end" for _ in acts
            )
            return ActionBatch(
                prompt_ids=tuple(prompt_ids[0] for _ in acts),
                action_ids=acts,
                behavior_log_probs=tuple(tuple(-0.1 for _ in a) for a in acts),
                stop_reasons=stops,
                group_indices=tuple(0 for _ in acts),
            )
        act = scripted_followups[call_idx - 1]
        call_idx += 1
        return ActionBatch(
            prompt_ids=(prompt_ids[0],),
            action_ids=(act,),
            behavior_log_probs=(tuple(-0.1 for _ in act),),
            stop_reasons=("im_end",),
            group_indices=(0,),
        )

    monkeypatch.setattr(session, "sample_actions", _fake_sample)

    def _verify_py(t: Task, act_ids: tuple[int, ...], _w: ToolWorldState | None) -> tuple[float, str | None]:
        from aro.data.chat_format import parse_assistant_turn_ids  # noqa: PLC0415

        parsed = parse_assistant_turn_ids(act_ids, bt)
        out = verify_math(parsed.content, str(t.private_key["expected_answer"]), answer_format="integer")
        return out.reward, out.failure_reason

    rb = collect(
        session,
        [py_task],
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=_verify_py,
        sandbox_backend=backend,
        seed=42,
    )
    assert len(rb.trajectories) == 2
    assert rb.trajectories[0].num_turns == 3
    assert rb.trajectories[0].reward == pytest.approx(1.0)
    assert rb.trajectories[0].failure_reason is None
    # Host tool responses must NOT be masked as assistant actions!
    assert sum(rb.trajectories[0].action_mask) == len(scripted_turn0[0]) + len(scripted_followups[0]) + len(
        scripted_followups[1]
    )
    assert rb.trajectories[1].num_turns == 1
    assert rb.trajectories[1].reward == pytest.approx(0.0)
    assert rb.trajectories[1].failure_reason == "missing_python_tool_call"

    # The correct final answer alone cannot rescue failed or unrelated computations.
    scripted_followups = scripted_followups[-1:]
    for call in (
        buggy_call,
        replace(golden_call, arguments={"code": "print(0)"}),
        replace(golden_call, arguments={"code": f"print({expected_ans})\nraise ValueError()"}),
    ):
        call_idx = 0
        scripted_turn0 = [_turn_ids(calls=(call,))]
        rejected = collect(
            session, [py_task], group_size=1, policy_version=0, tok=tok, byte_table=bt,
            verifier=_verify_py, sandbox_backend=backend,
        )
        assert rejected.trajectories[0].reward == pytest.approx(0.0)

    # 4. Unpaired UTF-16 surrogates, `__main__`, and `sys.exit(0)` flow cleanly through `step_python_tool_turn`!
    surr_call = ToolCall(id="c_surr", name="run_python", arguments={"code": 'raise ValueError("\\ud800")\n'})
    surr_used: set[str] = set()
    surr_host, surr_err, surr_done = step_python_tool_turn(
        _turn_ids(calls=(surr_call,)), bt, tok, backend=backend, state=PythonToolState(expected_ans, surr_used)
    )
    assert surr_host is not None
    assert surr_err is None
    assert surr_done is False
    assert surr_call.id in surr_used
    assert "ValueError" in tok.decode(list(surr_host), skip_special_tokens=False)

    exit0_call = ToolCall(
        id="c_exit0",
        name="run_python",
        arguments={"code": 'import sys\nif __name__ == "__main__":\n    print(42)\n    sys.exit(0)\n'},
    )
    exit0_used: set[str] = set()
    exit0_host, exit0_err, exit0_done = step_python_tool_turn(
        _turn_ids(calls=(exit0_call,)), bt, tok, backend=backend, state=PythonToolState("42", exit0_used)
    )
    assert exit0_host is not None
    assert exit0_err is None
    assert exit0_done is False
    assert exit0_call.id in exit0_used
    decoded_exit0 = tok.decode(list(exit0_host), skip_special_tokens=False)
    assert '"ok":true' in decoded_exit0
    assert "42" in decoded_exit0


def test_balanced_sharding_capacity_chunking_batched_multiturn_and_seed_offsets(  # noqa: PLR0914, PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify balanced 4-rank tool/code sharding, capacity-safe chunking, batched continuations, parallel sandboxes, & seeds."""
    import json  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from dataclasses import replace  # noqa: PLC0415
    from typing import cast  # noqa: PLC0415

    from aro.data.chat_format import ToolCall, canonical_json, encode_literal  # noqa: PLC0415
    from aro.data.posttrain_tasks import make_python_tool_task  # noqa: PLC0415
    from aro.train.posttrain_sandbox import (  # noqa: PLC0415
        SandboxInfraError,
        SandboxRawResult,
    )

    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)

    # 1. Realistic 16-task Batch 0 pattern (4 math, 4 code, 4 grounded, 3 warehouse + 1 python_repl) at world_size=4:
    #    EVERY rank must get exactly 1 multi-turn `tools` task and 1 `code` task across (mb1, mb2)!
    base_math = make_math(1, level=1, split="train")
    batch0_tasks: list[Task] = []
    for i in range(16):
        kind = i % 4
        if kind == 0:
            batch0_tasks.append(Task(f"m_{i}", f"g_{i}", "math", base_math.prompt_turns, {}, max_new_tokens=1024))
        elif kind == 1:
            batch0_tasks.append(Task(f"c_{i}", f"g_{i}", "code", base_math.prompt_turns, {}, max_new_tokens=1024))
        elif kind == 2:
            batch0_tasks.append(Task(f"gr_{i}", f"g_{i}", "grounded", base_math.prompt_turns, {}, max_new_tokens=512))
        else:
            batch0_tasks.append(
                Task(
                    f"tl_{i}",
                    f"g_{i}",
                    "tools",
                    base_math.prompt_turns,
                    {"tool_kind": "python_repl"} if i == 7 else {},
                    max_new_tokens=256,
                )
            )

    shards = [shard_global_minibatches(batch0_tasks, world_size=4, rank=r) for r in range(4)]
    for r in range(4):
        rank_tasks = [t for _, t in (*shards[r][0], *shards[r][1])]
        assert sum(1 for t in rank_tasks if t.domain == "tools") == 1
        assert sum(1 for t in rank_tasks if t.domain == "code") == 1
        assert len(rank_tasks) == 4
    # Deterministic on repeat call
    assert shards == [shard_global_minibatches(batch0_tasks, world_size=4, rank=r) for r in range(4)]

    # 2. Direct zero-mock capacity-safe chunking + behavioral seed invariants on unpatched `collect()`!
    max_sl = model.cfg.max_seq_len
    short_big = Task("t_sb", "g_sb", "math", base_math.prompt_turns, {}, max_new_tokens=max_sl - 40)
    long_small = Task("t_ls", "g_ls", "grounded", base_math.prompt_turns, {}, max_new_tokens=20)
    prompt_lens = {"t_sb": 21, "t_ls": max_sl - 29}
    split_chunks = chunk_by_capacity(
        [short_big, long_small],
        prompt_len_fn=lambda t: prompt_lens[t.task_id],
        budget_fn=lambda t: t.max_new_tokens,
        rows_per_item=2,
        max_seq_len=max_sl,
    )
    assert split_chunks == [[short_big], [long_small]]
    for ch in split_chunks:
        assert max(prompt_lens[t.task_id] for t in ch) + max(t.max_new_tokens for t in ch) <= max_sl

    # Compatible items pack together up to `max_rows`, then spill cleanly into a new chunk.
    seed_t0 = Task("t_s0", "g_s0", "math", base_math.prompt_turns, {}, max_new_tokens=8)
    seed_t1 = Task("t_s1", "g_s1", "math", base_math.prompt_turns, {}, max_new_tokens=8)
    seed_t2 = Task("t_s2", "g_s2", "math", base_math.prompt_turns, {}, max_new_tokens=8)
    packed = chunk_by_capacity(
        [seed_t0, seed_t1, seed_t2],
        prompt_len_fn=lambda _t: 16,
        budget_fn=lambda t: t.max_new_tokens,
        rows_per_item=2,
        max_seq_len=max_sl,
        max_rows=4,
    )
    assert packed == [[seed_t0, seed_t1], [seed_t2]]

    # Behavioral seed invariants on real unpatched `collect()`: determinism & distinctness across tasks,
    # `task_seed_offsets`, `global_group_ids`, and `policy_version`.
    shared_prompt = (EOD_ID, 5, 6, 7, 8)
    seed_prompts = {"t_s0": shared_prompt, "t_s1": shared_prompt}

    def _run_seed_collect(
        *,
        policy_version: int = 3,
        global_group_ids: list[int] | None = None,
        task_seed_offsets: list[int] | None = None,
    ) -> list[tuple[int, ...]]:
        rb = collect(
            session,
            [seed_t0, seed_t1],
            group_size=2,
            policy_version=policy_version,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            global_group_ids=[10, 20] if global_group_ids is None else global_group_ids,
            seed=500,
            task_seed_offsets=[0, 0] if task_seed_offsets is None else task_seed_offsets,
            prompt_ids_by_task=seed_prompts,
        )
        return [tr.full_ids for tr in rb.trajectories]

    base_ids = _run_seed_collect()
    assert _run_seed_collect() == base_ids  # Determinism
    assert len(set(base_ids)) == 4  # Distinct across group samples and across tasks with identical prompt
    offset_ids = _run_seed_collect(task_seed_offsets=[0, 31])
    assert offset_ids[:2] == base_ids[:2]
    assert offset_ids[2:] != base_ids[2:]
    gid_ids = _run_seed_collect(global_group_ids=[11, 20])
    assert gid_ids[:2] != base_ids[:2]
    assert gid_ids[2:] == base_ids[2:]
    pv_ids = _run_seed_collect(policy_version=4)
    assert pv_ids != base_ids
    with pytest.raises(ValueError, match="task_seed_offsets"):
        _ = collect(
            session,
            [seed_t0],
            group_size=1,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            task_seed_offsets=[0, 31],
        )

    # 3. Batched multi-turn continuations across BOTH surviving samples + concurrent out-of-order `run_python` sandbox!
    py_task = replace(make_python_tool_task(77, split="train"), max_new_tokens=32)

    def _turn_ids(content: str = "", calls: tuple[ToolCall, ...] = ()) -> tuple[int, ...]:
        out: list[int] = []
        if content:
            out.extend(encode_literal(tok, content))
        for c in calls:
            out.append(TOOL_CALL_OPEN_ID)
            out.extend(encode_literal(tok, canonical_json({"id": c.id, "name": c.name, "arguments": c.arguments})))
            out.append(TOOL_CALL_CLOSE_ID)
        out.append(IM_END_ID)
        return tuple(out)

    py_call0 = _turn_ids(calls=(ToolCall("p0", "run_python", {"code": "print(1)"}),))
    py_call1 = _turn_ids(calls=(ToolCall("p1", "run_python", {"code": "print(2)"}),))
    py_final = _turn_ids(content=f"Answer: {py_task.private_key['expected_answer']}")

    barrier_ev = threading.Barrier(2, timeout=5.0)
    concurrent_hits = 0
    hit_lock = threading.Lock()

    class _ConcurrentFakeBackend:
        def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            nonlocal concurrent_hits
            _ = timeout_s
            req = cast("dict[str, object]", json.loads(payload_bytes.decode("utf-8")))
            nonce = str(req["nonce"])
            # Prove BOTH trajectories hit the sandbox concurrently!
            _ = barrier_ev.wait()
            with hit_lock:
                concurrent_hits += 1
            body = json.dumps({"nonce": nonce, "status": "ok", "stdout": str(py_task.private_key["expected_answer"]), "stderr": "", "truncated": False})
            return SandboxRawResult(exit_code=0, stdout=f"ARO_HANDSHAKE:{nonce}\n{body}".encode(), stderr=b"")

    mt_t0_seeds: list[int] = []
    mt_cont_seeds: list[int] = []
    mt_calls = 0

    def _batched_mt_sample(
        prompt_ids: list[tuple[int, ...]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        seeds: list[int] | None = None,
        **kwargs: object,
    ) -> ActionBatch:
        nonlocal mt_calls
        _ = (max_new_tokens, kwargs)
        mt_calls += 1
        n_rows = len(prompt_ids) * group_size
        if mt_calls == 1:
            mt_t0_seeds.extend(seeds or [])
            acts = (py_call0, py_call1)[:n_rows]
        else:
            mt_cont_seeds.extend(seeds or [])
            acts = tuple(py_final for _ in range(n_rows))
        return ActionBatch(
            prompt_ids=tuple(tuple(p) for p in prompt_ids for _ in range(group_size)),
            action_ids=acts,
            behavior_log_probs=tuple(tuple(-0.2 for _ in a) for a in acts),
            stop_reasons=tuple("im_end" for _ in acts),
            group_indices=tuple(i for i in range(len(prompt_ids)) for _ in range(group_size)),
        )

    with monkeypatch.context() as mp:
        mp.setattr(session, "sample_actions", _batched_mt_sample)
        rb_mt = collect(
            session,
            [py_task],
            group_size=2,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            sandbox_backend=_ConcurrentFakeBackend(),
            seed=42,
        )
    # Continuation seeds are distinct from Turn-0 seeds and unique across trajectories.
    assert len(mt_t0_seeds) == 2
    assert len(set(mt_t0_seeds)) == 2
    assert len(mt_cont_seeds) == 2
    assert len(set(mt_cont_seeds)) == 2
    assert set(mt_cont_seeds).isdisjoint(set(mt_t0_seeds))
    assert concurrent_hits == 2
    assert [tr.num_turns for tr in rb_mt.trajectories] == [2, 2]
    assert all(tr.reward == pytest.approx(1.0) for tr in rb_mt.trajectories)

    # 4. SandboxInfraError from concurrent run_python propagates unchanged!
    class _BrokenBackend:
        def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
            _ = (payload_bytes, timeout_s)
            return SandboxRawResult(exit_code=-1, stdout=b"", stderr=b"", infra_error="boom")

    mt_calls = 0
    with monkeypatch.context() as mp:
        mp.setattr(session, "sample_actions", _batched_mt_sample)
        with pytest.raises(SandboxInfraError, match="boom"):
            _ = collect(
                session,
                [py_task],
                group_size=2,
                policy_version=0,
                tok=tok,
                byte_table=bt,
                verifier=lambda _t, _a, _w: (1.0, None),
                sandbox_backend=_BrokenBackend(),
                seed=42,
            )

    # 5. Deadline expiring AFTER Turn 0 (before continuation Turn 1) returns truncated_by_deadline=True with no Turn 1 call!
    import time  # noqa: PLC0415

    fake_now = 1000.0
    turn0_then_expire_calls = 0

    def _turn0_then_expire(
        prompt_ids: list[tuple[int, ...]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        **kwargs: object,
    ) -> ActionBatch:
        nonlocal fake_now, turn0_then_expire_calls
        _ = (max_new_tokens, kwargs)
        turn0_then_expire_calls += 1
        fake_now = 2000.0  # Advance fake clock past deadline only after Turn 0 runs!
        n_rows = len(prompt_ids) * group_size
        acts = (py_call0, py_call1)[:n_rows]
        return ActionBatch(
            prompt_ids=tuple(tuple(p) for p in prompt_ids for _ in range(group_size)),
            action_ids=acts,
            behavior_log_probs=tuple(tuple(-0.2 for _ in a) for a in acts),
            stop_reasons=tuple("im_end" for _ in acts),
            group_indices=tuple(i for i in range(len(prompt_ids)) for _ in range(group_size)),
        )

    hits_before = concurrent_hits
    with monkeypatch.context() as mp:
        mp.setattr(time, "time", lambda: fake_now)
        mp.setattr(session, "sample_actions", _turn0_then_expire)
        rb_trunc = collect(
            session,
            [py_task],
            group_size=2,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            sandbox_backend=_ConcurrentFakeBackend(),
            seed=42,
            stop_deadline_unix=1500.0,
        )
    assert turn0_then_expire_calls == 1
    assert concurrent_hits == hits_before + 2
    assert rb_trunc.truncated_by_deadline is True
    assert rb_trunc.trajectories == ()


@pytest.mark.parametrize("short_mask", [True, False])
def test_misaligned_action_metadata_cannot_broadcast_over_prompt(*, short_mask: bool) -> None:
    trajectory = RolloutTrajectory(
        task_id="math", group_id=0, domain="math", policy_version=0,
        full_ids=(EOD_ID, 40, 41, IM_END_ID),
        action_mask=(False, True) if short_mask else (False, False, True, True),
        behavior_log_probs=(0.0, 0.0, -1.0, -2.0) if short_mask else (0.0, -1.0),
        reward=1.0, stop_reason="im_end", failure_reason=None, num_turns=1,
    )
    with pytest.raises(ValueError, match="align"):
        _ = RolloutBatch(0, (trajectory,)).to_single_minibatch()
