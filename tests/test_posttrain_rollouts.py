"""Tests for online RL rollout collection, multi-turn raw tool append parity, stop slicing, and replay ratios."""

from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass, replace
from operator import itemgetter
from typing import TYPE_CHECKING, Literal, cast

import pytest
import torch

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_OPEN_ID,
    ToolCall,
    canonical_json,
    encode_literal,
    parse_assistant_turn_ids,
    render_generation_prefix,
    render_tool_continuation,
)
from aro.data.posttrain_tasks import (
    Task,
    advance,
    make_math,
    make_python_tool_task,
    make_tool_world,
)
from aro.inference import ActionBatch, StaticInferenceSession
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import seed_all
from aro.train import posttrain_rollouts as posttrain_rollouts_mod
from aro.train.posttrain_rewards import verify_math, verify_tool_turn
from aro.train.posttrain_rollouts import (
    PythonToolState,
    RolloutBatch,
    RolloutTrajectory,
    chunk_by_capacity,
    collect,
    shard_global_minibatches,
    step_python_tool_turn,
    step_tool_world_turn,
)
from aro.train.posttrain_runner import OnlineRolloutMinibatch, max_replay_ratio_error
from aro.train.posttrain_sandbox import (
    SandboxInfraError,
    SandboxRawResult,
    SubprocessSandboxBackend,
)
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tokenizers import Tokenizer

    from aro.data.chat_format import JsonValue
    from aro.data.posttrain_tasks import ToolWorldState


def _tiny_tok_and_model(max_seq_len: int = 2048) -> tuple[Tokenizer, list[bytes], AROLanguageModel]:
    tok = train_tiny_tokenizer(
        [
            "system\nuser\nassistant\ntool\nCompute 12 * 7 - 5. Write the final answer inside \\boxed{79}.",
            '{"id":"c0","name":"lookup_inventory","arguments":{"sku":"SKU-101"}}',
            "Order units of SKU backup warehouse shipment quote total_cost within_budget",
        ],
        vocab_size=320,
    )
    bt = [tok.decode([i], skip_special_tokens=False).encode("utf-8") for i in range(tok.get_vocab_size())]
    seed_all(404)
    cfg = AROLMConfig(
        vocab_size=tok.get_vocab_size(),
        max_seq_len=max_seq_len,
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


@dataclass(frozen=True)
class _SampleCall:
    prompts: list[tuple[int, ...]]
    seeds: list[int]
    group_size: int


class _ScriptedSampler:
    """Replay scripted turns in place of `sample_actions`, and refuse calls or replies the real session cannot serve."""

    def __init__(
        self, max_seq_len: int, turns: Sequence[tuple[int, ...]], *, on_call: Callable[[], None] = lambda: None
    ) -> None:
        self._max_seq_len: int = max_seq_len
        self._on_call: Callable[[], None] = on_call
        self.turns: list[tuple[int, ...]] = list(turns)
        self.calls: list[_SampleCall] = []

    def __call__(  # noqa: PLR0913
        self,
        prompt_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        group_size: int = 1,
        temperature: float = 1.0,
        top_k: int = 0,
        im_end_token_id: int = 2,
        seeds: Sequence[int] | None = None,
        max_new_tokens_per_prompt: Sequence[int] | None = None,
    ) -> ActionBatch:
        self._on_call()
        prompts = [tuple(p) for p in prompt_ids]
        budgets = [max_new_tokens] * len(prompts) if max_new_tokens_per_prompt is None else list(max_new_tokens_per_prompt)
        assert seeds is not None
        assert len(seeds) == len(prompts) * group_size
        assert len(budgets) == len(prompts)
        assert max(len(p) for p in prompts) + max(budgets) <= self._max_seq_len
        # Any other setting would make the recorded log-probabilities differ from the training policy's.
        assert (temperature, top_k, im_end_token_id) == (1.0, 0, IM_END_ID)
        self.calls.append(_SampleCall(prompts, list(seeds), group_size))
        actions = [self.turns.pop(0) for _ in range(len(prompts) * group_size)]
        reasons: list[Literal["im_end", "eod_error", "max_tokens"]] = []
        stops: dict[int, Literal["im_end", "eod_error"]] = {IM_END_ID: "im_end", EOD_ID: "eod_error"}
        for row, action in enumerate(actions):
            budget = budgets[row // group_size]
            assert len(action) <= budget, "a real session would have cut this scripted turn"
            assert action[-1] in stops or len(action) == budget
            reasons.append(stops.get(action[-1], "max_tokens"))
        return ActionBatch(
            prompt_ids=tuple(p for p in prompts for _ in range(group_size)),
            action_ids=tuple(actions),
            behavior_log_probs=tuple(_scripted_log_probs(a) for a in actions),
            stop_reasons=tuple(reasons),
            group_indices=tuple(i for i in range(len(prompts)) for _ in range(group_size)),
        )


def _scripted_log_probs(action: tuple[int, ...]) -> tuple[float, ...]:
    return tuple(-1.0 - 0.01 * i for i in range(len(action)))


def _script(
    monkeypatch: pytest.MonkeyPatch,
    session: StaticInferenceSession,
    turns: Sequence[tuple[int, ...]],
    *,
    on_call: Callable[[], None] = lambda: None,
) -> _ScriptedSampler:
    sampler = _ScriptedSampler(session.model.cfg.max_seq_len, turns, on_call=on_call)
    monkeypatch.setattr(session, "sample_actions", sampler)
    return sampler


def _turn_ids(tok: Tokenizer, content: str = "", calls: tuple[ToolCall, ...] = ()) -> tuple[int, ...]:
    ids: list[int] = list(encode_literal(tok, content)) if content else []
    for c in calls:
        ids.extend((TOOL_CALL_OPEN_ID, *encode_literal(tok, canonical_json(c.to_wire_dict())), TOOL_CALL_CLOSE_ID))
    return (*ids, IM_END_ID)


def _base_prompt(tok: Tokenizer, task: Task) -> tuple[int, ...]:
    return (EOD_ID, *render_generation_prefix(tok, task.prompt_turns))


def _unexpected_verdict(_t: Task, _a: tuple[int, ...], _w: ToolWorldState | None) -> tuple[float, str | None]:
    """Reward a trajectory that must be scored without the verifier, so that consulting it fails the test."""
    return 1.0, "unexpected verifier call"


def test_collected_log_probs_replay_under_the_same_policy() -> None:
    """Frozen rollout behavior log-probs match teacher-forced `forward_action_log_probs` with near-unit ratio."""
    tok, bt, model = _tiny_tok_and_model()
    _ = model.eval()
    tasks = [replace(make_math(seed, level=1), max_new_tokens=6) for seed in (1, 2)]
    batch = collect(
        StaticInferenceSession(model),
        tasks,
        group_size=2,
        policy_version=3,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, act, _w: (float(len(act)), None),
        seed=13,
        cumulative_action_budget=3,
    )
    assert len(batch.trajectories) == 4
    for traj in batch.trajectories:
        n_act = sum(traj.action_mask)
        assert 1 <= n_act <= 3
        assert traj.action_mask[-n_act:] == (True,) * n_act
        assert traj.reward == pytest.approx(0.0 if traj.stop_reason == "eod_error" else n_act)
    mb = batch.to_single_minibatch()
    assert mb.policy_version == 3
    assert max_replay_ratio_error(model, mb) < 1e-4
    # The check itself must notice a behavior policy that was 10% less likely to act.
    shifted = replace(mb, old_lp=mb.old_lp + torch.log(torch.tensor(0.9)))
    assert max_replay_ratio_error(model, shifted) == pytest.approx(1 / 0.9 - 1, abs=1e-3)


def test_collect_after_the_deadline_returns_a_truncated_empty_batch() -> None:
    tok, bt, model = _tiny_tok_and_model()
    batch = collect(
        StaticInferenceSession(model),
        [make_math(1, level=1)],
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=_unexpected_verdict,
        stop_deadline_unix=0.0,
    )
    assert batch.truncated_by_deadline is True
    assert batch.trajectories == ()


@pytest.mark.parametrize(
    ("n_tasks", "global_group_ids", "task_seed_offsets", "error"),
    [
        (0, None, None, "non-empty"),
        (1, [0, 1], None, "global_group_ids length"),
        (1, None, [0, 31], "task_seed_offsets length"),
    ],
)
def test_collect_rejects_empty_or_misaligned_task_lists(
    n_tasks: int, global_group_ids: list[int] | None, task_seed_offsets: list[int] | None, error: str
) -> None:
    tok, bt, model = _tiny_tok_and_model()
    with pytest.raises(ValueError, match=error):
        _ = collect(
            StaticInferenceSession(model),
            [make_math(9, level=1)] * n_tasks,
            group_size=1,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=_unexpected_verdict,
            global_group_ids=global_group_ids,
            task_seed_offsets=task_seed_offsets,
        )


def test_replay_ratio_of_an_empty_mask_is_zero_and_restores_training_mode() -> None:
    _, _, model = _tiny_tok_and_model()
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


def _lookup_call(world: ToolWorldState, call_id: str = "c0") -> ToolCall:
    return ToolCall(call_id, "lookup_inventory", {"sku": world.sku})


def _final_answer(world: ToolWorldState) -> dict[str, JsonValue]:
    return {
        "total_cost": world.expected_final_total,
        "within_budget": world.within_budget,
        "warehouse": world.backup_warehouse,
    }


def test_multiturn_rollout_appends_raw_host_tokens_outside_the_action_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """One prefill serves the group, then only the sample that called a tool continues from its raw history."""
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    world = make_tool_world(seed=5, turns=4)
    task = world.to_task()
    turn0 = _turn_ids(tok, calls=(_lookup_call(world),))
    turn1 = _turn_ids(tok, "done")
    sampler = _script(monkeypatch, session, [turn0, (EOD_ID,), turn1])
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
    base = _base_prompt(tok, task)
    host = render_tool_continuation(tok, advance(world, [_lookup_call(world)])[1])
    assert [(c.prompts, c.group_size) for c in sampler.calls] == [([base], 2), ([(*base, *turn0, *host)], 1)]

    t_ok, t_eod = batch.trajectories
    assert t_ok.num_turns == 2
    assert t_ok.reward == pytest.approx(1.0)
    assert t_ok.full_ids == (*base, *turn0, *host, *turn1)
    assert t_ok.action_mask == (
        *(False,) * len(base), *(True,) * len(turn0), *(False,) * len(host), *(True,) * len(turn1)
    )
    assert t_ok.behavior_log_probs == (
        *(0.0,) * len(base), *_scripted_log_probs(turn0), *(0.0,) * len(host), *_scripted_log_probs(turn1)
    )
    assert (t_eod.stop_reason, t_eod.reward, t_eod.failure_reason, t_eod.num_turns) == ("eod_error", 0.0, "premature_eod", 1)
    # The caller's initial world state must stay reusable by the other samples.
    assert world.transitions_done == ()
    assert world.used_call_ids == frozenset()


def test_single_turn_premature_eod_scores_zero_without_the_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    _ = _script(monkeypatch, session, [(EOD_ID,)])
    (traj,) = collect(
        session, [make_math(9, level=1)], group_size=1, policy_version=2, tok=tok, byte_table=bt, verifier=_unexpected_verdict
    ).trajectories
    assert (traj.reward, traj.failure_reason) == (0.0, "premature_eod")


def test_reused_call_id_ends_the_rollout_without_a_second_host_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    world = make_tool_world(seed=5, turns=4)
    task = world.to_task()
    turn = _turn_ids(tok, calls=(_lookup_call(world),))
    after_first, host, err = step_tool_world_turn(world, turn, bt, tok)
    assert err is None
    assert host is not None
    assert step_tool_world_turn(after_first, turn, bt, tok) == (after_first, None, "reused_call_id")

    _ = _script(monkeypatch, session, [turn, turn])
    (traj,) = collect(
        session,
        [task],
        group_size=1,
        policy_version=3,
        tok=tok,
        byte_table=bt,
        verifier=_unexpected_verdict,
        tool_worlds={task.task_id: world},
    ).trajectories
    assert traj.num_turns == 2
    assert (traj.reward, traj.failure_reason) == (0.0, "reused_call_id")
    assert traj.full_ids == (*_base_prompt(tok, task), *turn, *host, *turn)


@pytest.mark.parametrize(
    "limit",
    ["prompt_fills_context", "host_reply_overflows_context", "action_budget_spent", "action_budget_spent_over_two_turns"],
)
def test_multiturn_rollout_stops_at_context_and_action_limits(  # noqa: PLR0914
    monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    """A rollout that cannot continue is still verified on what it did, and never exceeds its limit."""
    tok, bt, _ = _tiny_tok_and_model()
    world = make_tool_world(seed=5, turns=4)
    task = world.to_task()
    base = _base_prompt(tok, task)
    turn = _turn_ids(tok, calls=(_lookup_call(world),))
    check = _turn_ids(tok, calls=(ToolCall("c1", "check_warehouse", {"warehouse": world.primary_warehouse}),))
    next_world, host, _ = step_tool_world_turn(world, turn, bt, tok)
    _, check_host, _ = step_tool_world_turn(next_world, check, bt, tok)
    assert host is not None
    assert check_host is not None
    after_lookup = (*base, *turn, *host)
    cases: dict[str, tuple[int, int | None, list[tuple[int, ...]], tuple[int, ...], str]] = {
        "prompt_fills_context": (len(base), None, [], base, "max_tokens"),
        "host_reply_overflows_context": (len(after_lookup), None, [turn], (*base, *turn), "im_end"),
        "action_budget_spent": (2048, len(turn), [turn], after_lookup, "max_tokens"),
        "action_budget_spent_over_two_turns": (
            2048, len(turn) + len(check), [turn, check], (*after_lookup, *check, *check_host), "max_tokens"
        ),
    }
    max_seq_len, budget, turns, full_ids, stop_reason = cases[limit]
    session = StaticInferenceSession(_tiny_tok_and_model(max_seq_len)[2])
    _ = _script(monkeypatch, session, turns)
    (traj,) = collect(
        session,
        [task],
        group_size=1,
        policy_version=4,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, act, w: (0.0, f"{len(act)}:{0 if w is None else len(w.transitions_done)}"),
        tool_worlds={task.task_id: world},
        cumulative_action_budget=budget,
    ).trajectories
    assert traj.num_turns == len(turns)
    assert traj.full_ids == full_ids
    assert traj.stop_reason == stop_reason
    # The verifier sees the last action and the world after every completed call.
    assert traj.failure_reason == f"{len(turns[-1]) if turns else 0}:{len(turns)}"


def test_complete_warehouse_recovery_chain_earns_the_reward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four dependent calls and a fifth terminal answer, each sampled from the exact history before it."""
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    world = make_tool_world(seed=17, turns=4)
    task = world.to_task()
    turns = [
        _turn_ids(tok, calls=(call,))
        for call in (
            _lookup_call(world),
            ToolCall("c1", "check_warehouse", {"warehouse": world.primary_warehouse}),
            ToolCall("c2", "check_warehouse", {"warehouse": world.backup_warehouse}),
            ToolCall("c3", "quote_shipment", {"warehouse": world.backup_warehouse, "quantity": world.quantity}),
        )
    ]
    turns.append(_turn_ids(tok, json.dumps(_final_answer(world))))

    def verify(_t: Task, act: tuple[int, ...], w: ToolWorldState | None) -> tuple[float, str | None]:
        assert w is not None
        out = verify_tool_turn(
            parse_assistant_turn_ids(act, bt),
            w.tools,
            expected_final_json=_final_answer(world),
            required_transitions=["lookup_inventory", "check_warehouse_primary", "check_warehouse_backup", "quote_shipment"],
            completed_transitions=w.transitions_done,
        )
        return out.reward, out.failure_reason

    sampler = _script(monkeypatch, session, turns)
    (traj,) = collect(
        session,
        [task],
        group_size=1,
        policy_version=5,
        tok=tok,
        byte_table=bt,
        verifier=verify,
        tool_worlds={task.task_id: world},
    ).trajectories
    assert (traj.num_turns, traj.reward, traj.failure_reason) == (5, 1.0, None)
    for call, turn in zip(sampler.calls, turns, strict=True):
        (prompt,) = call.prompts
        assert traj.full_ids[: len(prompt) + len(turn)] == (*prompt, *turn)


def test_step_tool_world_turn_rejects_bad_calls_without_advancing() -> None:
    tok, bt, _ = _tiny_tok_and_model()
    world = make_tool_world(seed=17, turns=4)
    good = _lookup_call(world)
    for bad_turn, reason in (
        (_turn_ids(tok, calls=(ToolCall("c0", "lookup_inventory", {"sku": world.sku, "extra": 1}),)), "extra_arg:extra"),
        (_turn_ids(tok, calls=(good, _lookup_call(world, "c1"))), "multiple_dependent_calls_in_one_turn"),
        ((TOOL_CALL_OPEN_ID, IM_END_ID), "bad_stop:invalid_control"),
        (_turn_ids(tok, calls=(ToolCall("c0", "lookup_inventory", {"sku": "WRONG-SKU"}),)), "call_mismatch"),
    ):
        assert step_tool_world_turn(world, bad_turn, bt, tok) == (world, None, reason)


def test_tool_error_scores_zero_without_the_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    world = make_tool_world(seed=17, turns=4)
    task = world.to_task()
    bad_turn = _turn_ids(tok, calls=(ToolCall("c0", "lookup_inventory", {"sku": world.sku, "extra": 1}),))
    _ = _script(monkeypatch, session, [bad_turn])
    verified: list[str] = []

    def verifier(t: Task, _a: tuple[int, ...], _w: ToolWorldState | None) -> tuple[float, str | None]:
        verified.append(t.task_id)
        return 1.0, None

    (traj,) = collect(
        session,
        [task],
        group_size=1,
        policy_version=6,
        tok=tok,
        byte_table=bt,
        verifier=verifier,
        tool_worlds={task.task_id: world},
    ).trajectories
    assert verified == []
    assert (traj.reward, traj.failure_reason) == (0.0, "extra_arg:extra")


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_sharding_covers_every_task_once_with_balanced_domains(world_size: int) -> None:
    domains = ("math", "code", "tools", "grounded")
    turns = make_math(9, level=1).prompt_turns
    tasks = [Task(f"t_{i}", f"g_{i}", domains[i % 4], turns, {}, max_new_tokens=16 + (i % 4) * 8) for i in range(16)]
    shards = [shard_global_minibatches(tasks, world_size=world_size, rank=r) for r in range(world_size)]
    assert sorted(idx for s0, s1 in shards for idx, _ in (*s0, *s1)) == list(range(16))
    assert all(tasks[idx] is task for s0, s1 in shards for idx, task in (*s0, *s1))
    for half in range(2):
        assert [len(shard[half]) for shard in shards] == [8 // world_size] * world_size
        assert Counter(t.domain for shard in shards for _, t in shard[half]) == dict.fromkeys(domains, 2)


def test_sharding_rejects_uneven_task_counts_and_foreign_ranks() -> None:
    tasks = [make_math(i, level=1) for i in range(16)]
    with pytest.raises(ValueError, match="positive multiple"):
        _ = shard_global_minibatches(tasks[:6], world_size=4, rank=0)
    with pytest.raises(ValueError, match="rank=4 outside"):
        _ = shard_global_minibatches(tasks, world_size=4, rank=4)


def test_collect_keeps_task_order_and_gives_each_task_its_own_seeds() -> None:
    """Batching two single-turn tasks samples exactly what each task samples alone under its group ID."""
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    tasks = [replace(make_math(seed, level=1, split="train"), max_new_tokens=6) for seed in (101, 102)]
    strata = {tasks[0].task_id: "math_arithmetic", tasks[1].task_id: "math_word"}

    def run(selected: list[Task], group_ids: list[int] | None) -> tuple[RolloutTrajectory, ...]:
        return collect(
            session,
            selected,
            group_size=2,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            global_group_ids=group_ids,
            seed=42,
            strata_by_task=strata,
        ).trajectories

    batched = run(tasks, None)
    assert [(tr.task_id, tr.group_id, tr.stratum) for tr in batched] == [
        (tasks[0].task_id, 0, "math_arithmetic"),
        (tasks[0].task_id, 0, "math_arithmetic"),
        (tasks[1].task_id, 1, "math_word"),
        (tasks[1].task_id, 1, "math_word"),
    ]
    alone = (*run(tasks[:1], [0]), *run(tasks[1:], [1]))
    assert [tr.full_ids for tr in batched] == [tr.full_ids for tr in alone]


class _FixedBackend:
    """Return one raw sandbox result for every job."""

    def __init__(self, result: SandboxRawResult) -> None:
        self._result: SandboxRawResult = result

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        _ = (payload_bytes, timeout_s)
        return self._result


def test_step_python_tool_turn_rejects_bad_calls_before_execution() -> None:
    tok, bt, _ = _tiny_tok_and_model()
    call = ToolCall("c1", "run_python", {"code": "print(1)"})
    # A job that reached this backend would raise `SandboxInfraError`.
    backend = _FixedBackend(SandboxRawResult(-1, b"", b"", infra_error="executed"))
    for turn, used, allow, reason in (
        (_turn_ids(tok, "no end")[:-1], set[str](), True, "bad_stop:max_tokens"),
        (_turn_ids(tok, calls=(call, replace(call, id="c2"))), set[str](), True, "multiple_python_calls_in_one_turn"),
        (_turn_ids(tok, calls=(call,)), set[str](), False, "max_python_tool_turns_exceeded"),
        (_turn_ids(tok, calls=(replace(call, name="wrong_tool"),)), set[str](), True, "undeclared_tool:wrong_tool"),
        (_turn_ids(tok, calls=(call,)), {"c1"}, True, "reused_call_id"),
        (_turn_ids(tok, calls=(replace(call, arguments={"src": "print(1)"}),)), set[str](), True, "invalid_python_tool_args"),
    ):
        state = PythonToolState("1", set(used))
        assert step_python_tool_turn(turn, bt, tok, backend=backend, state=state, allow_tool_calls=allow) == (None, reason)
        assert state == PythonToolState("1", used)


def test_step_python_tool_turn_raises_when_the_sandbox_itself_fails() -> None:
    tok, bt, _ = _tiny_tok_and_model()
    turn = _turn_ids(tok, calls=(ToolCall("c1", "run_python", {"code": "print(1)"}),))
    backend = _FixedBackend(SandboxRawResult(exit_code=127, stdout=b"", stderr=b"missing python"))
    with pytest.raises(SandboxInfraError, match="run_python sandbox failure"):
        _ = step_python_tool_turn(turn, bt, tok, backend=backend, state=PythonToolState("1"))


@pytest.mark.parametrize(
    ("code", "verified", "host_text"),
    [
        ('raise ValueError("\\ud800")\n', False, "ValueError"),
        ('import sys\nif __name__ == "__main__":\n    print(42)\n    sys.exit(0)\n', True, '"ok":true'),
    ],
    ids=["unpaired_surrogate", "main_guard_and_exit_zero"],
)
def test_run_python_reports_script_results_to_the_model(*, code: str, verified: bool, host_text: str) -> None:
    """Unpaired surrogates, `__main__` and `sys.exit(0)` all produce a normal host reply."""
    tok, bt, _ = _tiny_tok_and_model()
    state = PythonToolState("42")
    host, err = step_python_tool_turn(
        _turn_ids(tok, calls=(ToolCall("c1", "run_python", {"code": code}),)),
        bt,
        tok,
        backend=SubprocessSandboxBackend(),
        state=state,
    )
    assert err is None
    assert host is not None
    decoded = tok.decode(list(host), skip_special_tokens=False)
    assert host_text in decoded
    assert ('"stdout":"42' in decoded) == verified
    assert state == PythonToolState("42", {"c1"}, verified)


def _verify_python_answer(
    bt: Sequence[bytes],
) -> Callable[[Task, tuple[int, ...], ToolWorldState | None], tuple[float, str | None]]:
    def verify(t: Task, act: tuple[int, ...], _w: ToolWorldState | None) -> tuple[float, str | None]:
        parsed = parse_assistant_turn_ids(act, bt)
        out = verify_math(parsed.content, str(t.private_key["expected_answer"]), answer_format="integer")
        return out.reward, out.failure_reason

    return verify


def _debugging_python_task() -> tuple[Task, ToolCall, ToolCall]:
    """Return a task with its reference buggy call and corrected call."""
    task = replace(make_python_tool_task(19, split="train", include_debug_turn=True), max_new_tokens=512)
    assert task.reference_conversation is not None
    turns = task.reference_conversation.turns
    return task, turns[2].tool_calls[0], turns[4].tool_calls[0]


def test_python_rollout_recovers_from_a_bug_but_requires_the_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sample 0 debugs its script and is rewarded; sample 1 gives the same right answer without running anything."""
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    task, buggy, golden = _debugging_python_task()
    answer = _turn_ids(tok, f"\\boxed{{{task.private_key['expected_answer']}}}")
    turns = [_turn_ids(tok, calls=(buggy,)), _turn_ids(tok, calls=(golden,)), answer]
    sampler = _script(monkeypatch, session, [turns[0], answer, *turns[1:]])
    recovered, skipped = collect(
        session,
        [task],
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=_verify_python_answer(bt),
        sandbox_backend=SubprocessSandboxBackend(),
    ).trajectories
    assert (recovered.num_turns, recovered.reward, recovered.failure_reason) == (3, 1.0, None)
    actions = tuple(t for t, m in zip(recovered.full_ids, recovered.action_mask, strict=True) if m)
    assert actions == tuple(t for turn in turns for t in turn)
    assert '"ok":false' in tok.decode(list(sampler.calls[1].prompts[0]), skip_special_tokens=False)
    assert (skipped.num_turns, skipped.reward, skipped.failure_reason) == (1, 0.0, "missing_python_tool_call")


@pytest.mark.parametrize("computation", ["crashes", "wrong_result", "crashes_after_printing_the_answer"])
def test_python_rollout_rejects_a_right_answer_that_no_run_produced(
    monkeypatch: pytest.MonkeyPatch, computation: str
) -> None:
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    task, buggy, golden = _debugging_python_task()
    expected = task.private_key["expected_answer"]
    call = {
        "crashes": buggy,
        "wrong_result": replace(golden, arguments={"code": f"print({expected} + 1)"}),
        "crashes_after_printing_the_answer": replace(golden, arguments={"code": f"print({expected})\nraise ValueError()"}),
    }[computation]
    _ = _script(monkeypatch, session, [_turn_ids(tok, calls=(call,)), _turn_ids(tok, f"\\boxed{{{expected}}}")])
    (traj,) = collect(
        session,
        [task],
        group_size=1,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=_verify_python_answer(bt),
        sandbox_backend=SubprocessSandboxBackend(),
    ).trajectories
    assert (traj.num_turns, traj.reward, traj.failure_reason) == (2, 0.0, "unverified_python_result")


def test_python_task_requires_a_sandbox() -> None:
    tok, bt, model = _tiny_tok_and_model()
    with pytest.raises(ValueError, match="requires sandbox_backend"):
        _ = collect(
            StaticInferenceSession(model),
            [make_python_tool_task(19, split="train")],
            group_size=1,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=_unexpected_verdict,
        )


@pytest.mark.parametrize(
    "budgets",
    [(1024, 1024, 512, 256) * 4, (64, 16, 64, 1024) * 2 + (64, 16, 64, 256) * 2],
    ids=["equal_tool_budgets", "two_long_tool_tasks"],
)
def test_sharding_gives_each_of_four_ranks_one_tool_and_one_code_task(budgets: tuple[int, ...]) -> None:
    """Both `tools` kinds are slow, so no rank gets two of either kind, however uneven the token budgets are."""
    domains = ("math", "code", "grounded", "tools")
    turns = make_math(1, level=1, split="train").prompt_turns
    tasks = [
        Task(f"t_{i}", f"g_{i}", domains[i % 4], turns, {"tool_kind": "python_repl"} if i == 7 else {}, max_new_tokens=budget)
        for i, budget in enumerate(budgets)
    ]
    for rank in range(4):
        mb1, mb2 = shard_global_minibatches(tasks, world_size=4, rank=rank)
        counts = Counter(t.domain for _, t in (*mb1, *mb2))
        assert (counts["tools"], counts["code"], counts.total()) == (1, 1, 4)


def test_chunk_by_capacity_splits_on_context_and_row_limits() -> None:
    """Items are `(prompt_len, budget)`; a chunk pads every row to its longest prompt and largest budget."""

    def chunk(items: list[tuple[int, int]], *, max_rows: int = 32) -> list[list[tuple[int, int]]]:
        return chunk_by_capacity(
            items, prompt_len_fn=itemgetter(0), budget_fn=itemgetter(1), rows_per_item=2, max_seq_len=100, max_rows=max_rows
        )

    # Each fits alone, but 70 prompt tokens with a budget of 80 would not.
    assert chunk([(20, 80), (70, 20)]) == [[(20, 80)], [(70, 20)]]
    assert chunk([(70, 20), (20, 80)]) == [[(70, 20)], [(20, 80)]]
    assert chunk([(20, 30), (70, 20)]) == [[(20, 30), (70, 20)]]
    assert chunk([(16, 8), (17, 8), (18, 8)], max_rows=4) == [[(16, 8), (17, 8)], [(18, 8)]]


def test_collect_seeds_depend_on_group_offset_and_policy_version() -> None:
    """Identical prompts sample distinct rows, and each seed input changes only the rows that it names."""
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    turns = make_math(1, level=1, split="train").prompt_turns
    tasks = [Task(f"t_s{i}", f"g_s{i}", "math", turns, {}, max_new_tokens=8) for i in range(2)]
    prompts = {t.task_id: (EOD_ID, 5, 6, 7, 8) for t in tasks}

    def run(
        *, policy_version: int = 3, group_ids: tuple[int, int] = (10, 20), offsets: tuple[int, int] = (0, 0)
    ) -> list[tuple[int, ...]]:
        batch = collect(
            session,
            tasks,
            group_size=2,
            policy_version=policy_version,
            tok=tok,
            byte_table=bt,
            verifier=lambda _t, _a, _w: (1.0, None),
            global_group_ids=group_ids,
            seed=500,
            task_seed_offsets=offsets,
            prompt_ids_by_task=prompts,
        )
        return [tr.full_ids for tr in batch.trajectories]

    base = run()
    assert run() == base
    assert len(set(base)) == 4
    offset = run(offsets=(0, 31))
    assert offset[:2] == base[:2]
    assert set(offset[2:]).isdisjoint(base[2:])
    regrouped = run(group_ids=(11, 20))
    assert set(regrouped[:2]).isdisjoint(base[:2])
    assert regrouped[2:] == base[2:]
    assert set(run(policy_version=4)).isdisjoint(base)


class _RendezvousBackend:
    """Answer only once two jobs are running at the same time."""

    def __init__(self, stdout: str) -> None:
        self._stdout: str = stdout
        self._barrier: threading.Barrier = threading.Barrier(2, timeout=5.0)

    def run(self, payload_bytes: bytes, *, timeout_s: float) -> SandboxRawResult:
        _ = timeout_s
        nonce = cast("dict[str, str]", json.loads(payload_bytes))["nonce"]
        _ = self._barrier.wait()
        body = json.dumps({"nonce": nonce, "status": "ok", "stdout": self._stdout, "stderr": "", "truncated": False})
        return SandboxRawResult(exit_code=0, stdout=f"ARO_HANDSHAKE:{nonce}\n{body}".encode(), stderr=b"")


def _python_group(tok: Tokenizer) -> tuple[Task, str, list[tuple[int, ...]]]:
    """Return a python task, its answer, and one distinct first tool call for each of two samples."""
    task = replace(make_python_tool_task(77, split="train"), max_new_tokens=128)
    calls = [_turn_ids(tok, calls=(ToolCall(f"p{i}", "run_python", {"code": f"print({i})"}),)) for i in range(2)]
    return task, str(task.private_key["expected_answer"]), calls


def test_multiturn_group_runs_tools_concurrently_and_continues_in_one_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    task, answer, calls = _python_group(tok)
    final = _turn_ids(tok, f"Answer: {answer}")
    sampler = _script(monkeypatch, session, [*calls, final, final])
    batch = collect(
        session,
        [task],
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=lambda _t, _a, _w: (1.0, None),
        sandbox_backend=_RendezvousBackend(answer),
        seed=42,
    )
    assert [(tr.num_turns, tr.reward) for tr in batch.trajectories] == [(2, 1.0), (2, 1.0)]
    first, second = sampler.calls
    assert len(second.prompts) == 2
    base = _base_prompt(tok, task)
    for prompt, call in zip(second.prompts, calls, strict=True):
        assert prompt[: len(base) + len(call)] == (*base, *call)
    assert len({*first.seeds, *second.seeds}) == 4


def test_sandbox_failure_during_a_rollout_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    task, _, calls = _python_group(tok)
    _ = _script(monkeypatch, session, calls)
    with pytest.raises(SandboxInfraError, match="boom"):
        _ = collect(
            session,
            [task],
            group_size=2,
            policy_version=0,
            tok=tok,
            byte_table=bt,
            verifier=_unexpected_verdict,
            sandbox_backend=_FixedBackend(SandboxRawResult(-1, b"", b"", infra_error="boom")),
        )


class _FakeClock:
    """Stand in for the `time` module in the collector."""

    def __init__(self, now: float) -> None:
        self.now: float = now

    def time(self) -> float:
        return self.now


def test_deadline_between_turns_truncates_before_the_next_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(1000.0)
    monkeypatch.setattr(posttrain_rollouts_mod, "time", clock)

    def expire() -> None:
        clock.now = 2000.0

    tok, bt, model = _tiny_tok_and_model()
    session = StaticInferenceSession(model)
    task, answer, calls = _python_group(tok)
    sampler = _script(monkeypatch, session, calls, on_call=expire)
    batch = collect(
        session,
        [task],
        group_size=2,
        policy_version=0,
        tok=tok,
        byte_table=bt,
        verifier=_unexpected_verdict,
        sandbox_backend=_RendezvousBackend(answer),
        stop_deadline_unix=1500.0,
    )
    assert len(sampler.calls) == 1
    assert batch.truncated_by_deadline is True
    assert batch.trajectories == ()


@pytest.mark.parametrize("short_mask", [True, False])
def test_misaligned_action_metadata_cannot_broadcast_over_prompt(*, short_mask: bool) -> None:
    trajectory = RolloutTrajectory(
        task_id="math", group_id=0, domain="math", stratum="math",
        full_ids=(EOD_ID, 40, 41, IM_END_ID),
        action_mask=(False, True) if short_mask else (False, False, True, True),
        behavior_log_probs=(0.0, 0.0, -1.0, -2.0) if short_mask else (0.0, -1.0),
        reward=1.0, stop_reason="im_end", failure_reason=None, num_turns=1,
    )
    with pytest.raises(ValueError, match="align"):
        _ = RolloutBatch(0, (trajectory,)).to_single_minibatch()
