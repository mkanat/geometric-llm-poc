"""Tests for online RL rollout collection, multi-turn raw tool append parity, stop slicing, and replay ratios."""

from __future__ import annotations

from typing import Literal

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
from aro.data.posttrain_tasks import Task, ToolWorldState, make_math, make_tool_world
from aro.inference import ActionBatch, StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.train.posttrain_rollouts import (
    RolloutBatch,
    RolloutTrajectory,
    collect,
    shard_global_minibatches,
)
from aro.train.posttrain_runner import max_replay_ratio_error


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
        for t in (make_math(1, level=1), make_math(2, level=1), make_math(3, level=1), make_math(4, level=1))
    ]
    # Global two-minibatch sharding assigns every task cleanly across ranks deterministically.
    s0_r0, s1_r0 = shard_global_minibatches(tasks, world_size=2, rank=0)
    s0_r1, s1_r1 = shard_global_minibatches(tasks, world_size=2, rank=1)
    assert sorted(i for i, _ in (*s0_r0, *s1_r0, *s0_r1, *s1_r1)) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="rank="):
        _ = shard_global_minibatches(tasks, world_size=2, rank=2)

    batch = collect(
        session,
        tasks[:2],
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, act, _w: (1.0 if len(act) > 0 else 0.0, None),
        seed=13,
    )
    assert len(batch.trajectories) == 4
    mb = batch.to_single_minibatch()
    assert mb.policy_version == 0
    assert max_replay_ratio_error(model, mb) < 1e-4

    # Empty collect raises; past deadline truncates cleanly (Round 5 P1-11).
    trunc_b = collect(
        session,
        tasks[:2],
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
    seen_group_sizes: list[int] = []

    def _fake_sample_actions(
        prompt_ids: list[list[int]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        **kwargs: object,
    ) -> ActionBatch:
        nonlocal call_idx
        _ = (max_new_tokens, kwargs)
        seen_group_sizes.append(group_size)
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
    # Turn 0 invoked sample_actions ONCE with `group_size=2` (shared prompt prefill!), Turn 1 ran for sample 0 only!
    assert seen_group_sizes == [2, 1]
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
        verifier=lambda _t, _a, _w: (0.0, "reused_id"),
        tool_worlds={task.task_id: world},
    )
    assert b_dup.trajectories[0].num_turns == 2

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

    # Invalid intermediate tool call (extra arg / multi-call in one turn) fails immediately with reward 0!
    bad_extra_turn = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(
            json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": w_full.sku, "extra": 1}}),
            add_special_tokens=False,
        ).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )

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

    monkeypatch.setattr(session, "sample_actions", _bad_tool_sample)
    b_bad_tool = collect(
        session,
        [t_full],
        group_size=1,
        policy_version=6,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
        tool_worlds={t_full.task_id: w_full},
    )
    assert b_bad_tool.trajectories[0].reward == pytest.approx(0.0)
    assert b_bad_tool.trajectories[0].failure_reason == "extra_arg:extra"
    one_mb = b_bad_tool.to_single_minibatch()
    assert one_mb.ids.shape[0] == 1

    # Multi-call in a single turn and malformed control turn both fail immediately in `collect()`.
    two_calls_turn = (
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": w_full.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        *tok.encode(json.dumps({"id": "c1", "name": "lookup_inventory", "arguments": {"sku": w_full.sku}}), add_special_tokens=False).ids,
        TOOL_CALL_CLOSE_ID,
        IM_END_ID,
    )
    for bad_turn, exp_err in (
        (two_calls_turn, "multiple_dependent_calls_in_one_turn"),
        ((TOOL_CALL_OPEN_ID, IM_END_ID), "bad_stop:invalid_control"),
        # Extra wrong SKU call on turn 0 MUST be rejected immediately against expected next call (Round 3 #17)!
        (
            (
                TOOL_CALL_OPEN_ID,
                *tok.encode(json.dumps({"id": "c0", "name": "lookup_inventory", "arguments": {"sku": "WRONG-SKU"}}), add_special_tokens=False).ids,
                TOOL_CALL_CLOSE_ID,
                IM_END_ID,
            ),
            "call_mismatch",
        ),
    ):
        def _script_bad(prompt_ids: list[list[int]], _bt: tuple[int, ...] = bad_turn, **kwargs: object) -> ActionBatch:
            _ = kwargs
            return ActionBatch(
                prompt_ids=(tuple(prompt_ids[0]),),
                action_ids=(_bt,),
                behavior_log_probs=(tuple(-0.5 for _ in _bt),),
                stop_reasons=("im_end",),
                group_indices=(0,),
            )

        monkeypatch.setattr(session, "sample_actions", _script_bad)
        b_err = collect(
            session,
            [t_full],
            group_size=1,
            policy_version=7,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            tool_worlds={t_full.task_id: w_full},
        )
        assert b_err.trajectories[0].reward == pytest.approx(0.0)
        assert b_err.trajectories[0].failure_reason == exp_err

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
    # Expired deadline inside collect returns cleanly with `truncated_by_deadline=True`.
    dl_batch = collect(
        session,
        [math_t],
        group_size=1,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (0.0, None),
        stop_deadline_unix=1.0,
    )
    assert dl_batch.truncated_by_deadline
    _ = ToolWorldState


def test_collect_batches_multiple_single_turn_tasks_preserving_order_and_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-prompt single-turn tasks with equal max_new_tokens batch into one `sample_actions` call."""
    from dataclasses import replace  # noqa: PLC0415

    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    t0 = make_math(101, level=1, split="train")
    t1 = make_math(102, level=1, split="train")
    tasks = [replace(t0, max_new_tokens=6), replace(t1, max_new_tokens=6)]
    call_prompt_counts: list[int] = []
    real_sample = session.sample_actions

    def _spy_sample(  # noqa: PLR0913
        prompt_ids: list[tuple[int, ...]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        im_end_token_id: int = IM_END_ID,
        seeds: list[int] | None = None,
    ) -> ActionBatch:
        call_prompt_counts.append(len(prompt_ids))
        return real_sample(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            group_size=group_size,
            temperature=temperature,
            top_k=top_k,
            im_end_token_id=im_end_token_id,
            seeds=seeds,
        )

    monkeypatch.setattr(session, "sample_actions", _spy_sample)
    batch = collect(
        session,
        tasks,
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
        seed=42,
    )
    assert call_prompt_counts == [2]
    assert [tr.task_id for tr in batch.trajectories] == [t0.task_id, t0.task_id, t1.task_id, t1.task_id]
    assert [tr.group_id for tr in batch.trajectories] == [0, 0, 1, 1]
