"""Online RL rollout collection, multi-turn tool barriers, raw transcript packing, and replay checks (`POST_TRAINING.md` §4-§5)."""

from __future__ import annotations

import operator
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    PAD_ID,
    ChatTurn,
    ToolResponse,
    parse_assistant_turn_ids,
    render_generation_prefix,
    render_tool_continuation,
)
from aro.data.posttrain_tasks import (
    PYTHON_TOOL_DECLARATION,
    advance,
    expected_next_call,
)
from aro.train.posttrain_rewards import verify_tool_turn
from aro.train.posttrain_runner import OnlineRolloutMinibatch
from aro.train.posttrain_sandbox import SandboxInfraError, execute_python_script

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from tokenizers import Tokenizer

    from aro.data.posttrain_tasks import Task, ToolWorldState
    from aro.inference import StaticInferenceSession
    from aro.train.posttrain_sandbox import SandboxBackend

__all__ = [
    "PYTHON_TOOL_MAX_TURNS",
    "RolloutBatch",
    "RolloutTrajectory",
    "collect",
    "shard_global_minibatches",
    "step_python_tool_turn",
    "step_tool_world_turn",
]

_MAX_VERIFY_WORKERS = 8
PYTHON_TOOL_MAX_TURNS = 3


@dataclass(frozen=True, slots=True)
class RolloutTrajectory:
    """One complete raw sampled RL trajectory with exact behavior log-probs and action mask."""

    task_id: str
    group_id: int
    domain: str
    policy_version: int
    full_ids: tuple[int, ...]
    action_mask: tuple[bool, ...]
    behavior_log_probs: tuple[float, ...]
    reward: float
    stop_reason: str
    failure_reason: str | None
    num_turns: int


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    """Immutable collected rollout batch ready to materialize into an RL minibatch."""

    policy_version: int
    trajectories: tuple[RolloutTrajectory, ...]
    truncated_by_deadline: bool = False

    def to_single_minibatch(self) -> OnlineRolloutMinibatch:
        """Pack all trajectories in this batch into one right-padded `OnlineRolloutMinibatch`."""
        return _pack_trajectories(self.trajectories, self.policy_version)


def _pack_trajectories(
    trajs: Sequence[RolloutTrajectory], policy_version: int
) -> OnlineRolloutMinibatch:
    for traj in trajs:
        if traj.policy_version != policy_version:
            raise ValueError(
                f"Trajectory policy_version {traj.policy_version} != expected {policy_version}"
            )
        if len(traj.full_ids) < 2:
            raise ValueError("Each trajectory must have at least 2 tokens")
    max_seq = max(len(t.full_ids) for t in trajs)
    seq_len = max_seq - 1
    bsz = len(trajs)
    ids_t = torch.full((bsz, seq_len), PAD_ID, dtype=torch.long)
    tgt_t = torch.full((bsz, seq_len), PAD_ID, dtype=torch.long)
    mask_t = torch.zeros((bsz, seq_len), dtype=torch.bool)
    old_lp_t = torch.zeros((bsz, seq_len), dtype=torch.float32)
    rewards_t = torch.zeros((bsz,), dtype=torch.float32)
    gids_t = torch.zeros((bsz,), dtype=torch.long)

    for row, traj in enumerate(trajs):
        n = len(traj.full_ids) - 1
        full_t = torch.tensor(traj.full_ids, dtype=torch.long)
        ids_t[row, :n] = full_t[:-1]
        tgt_t[row, :n] = full_t[1:]
        mask_t[row, :n] = torch.tensor(traj.action_mask[1:], dtype=torch.bool)
        old_lp_t[row, :n] = torch.tensor(traj.behavior_log_probs[1:], dtype=torch.float32)
        rewards_t[row] = traj.reward
        gids_t[row] = traj.group_id

    return OnlineRolloutMinibatch(
        policy_version=policy_version,
        ids=ids_t,
        targets=tgt_t,
        action_mask=mask_t,
        old_lp=old_lp_t,
        rewards=rewards_t,
        group_ids=gids_t,
    )


def shard_global_minibatches(
    tasks: Sequence[Task],
    *,
    world_size: int,
    rank: int,
) -> tuple[list[tuple[int, Task]], list[tuple[int, Task]]]:
    """Globally partition `tasks` into 2 domain-stratified minibatches, then assign equal counts per rank.

    Guarantees balanced domains across BOTH global minibatches and exact equal per-rank group counts
    for 1, 2, 4, and 8 ranks whenever `len(tasks) % (2 * world_size) == 0`.
    """
    if not 0 <= rank < world_size:
        raise ValueError(f"rank={rank} outside [0, {world_size})")
    if len(tasks) < 2 * world_size or len(tasks) % (2 * world_size) != 0:
        raise ValueError(
            f"Global two-minibatch sharding requires len(tasks)={len(tasks)} to be a positive multiple of 2*world_size={2 * world_size}"
        )
    by_dom: dict[str, list[tuple[int, Task]]] = {}
    for orig_idx, task in enumerate(tasks):
        by_dom.setdefault(task.domain, []).append((orig_idx, task))
    mb_global: tuple[list[tuple[int, Task]], list[tuple[int, Task]]] = ([], [])
    toggle = 0
    for dom in sorted(by_dom):
        for item in sorted(by_dom[dom], key=lambda it: (-it[1].max_new_tokens, it[0])):
            mb_global[toggle % 2].append(item)
            toggle += 1

    def _assign_half(half: list[tuple[int, Task]]) -> list[tuple[int, Task]]:
        per_rank = len(half) // world_size
        loads = [0] * world_size
        counts = [0] * world_size
        assigned: list[list[tuple[int, Task]]] = [[] for _ in range(world_size)]
        for orig_idx, task in sorted(half, key=lambda it: (-it[1].max_new_tokens, it[0])):
            eligible = [r for r in range(world_size) if counts[r] < per_rank]
            target_r = min(eligible, key=lambda r: (loads[r], counts[r], r))
            assigned[target_r].append((orig_idx, task))
            loads[target_r] += task.max_new_tokens
            counts[target_r] += 1
        return sorted(assigned[rank], key=operator.itemgetter(0))

    return _assign_half(mb_global[0]), _assign_half(mb_global[1])


def step_tool_world_turn(
    world_state: ToolWorldState,
    turn_ids: tuple[int, ...],
    byte_table: Sequence[bytes],
    tok: Tokenizer,
    *,
    allow_tool_calls: bool = True,
) -> tuple[ToolWorldState, tuple[int, ...] | None, str | None, bool]:
    """Validate one assistant tool turn against `world_state` and advance it cleanly.

    Returns `(next_world_state, host_continuation_ids, error_reason, is_done)`.
    """
    p = parse_assistant_turn_ids(turn_ids, byte_table)
    if p.stop_reason != "im_end":
        return world_state, None, f"bad_stop:{p.stop_reason}", True
    if not p.tool_calls or not allow_tool_calls:
        return world_state, None, None, True
    if len(p.tool_calls) > 1:
        return world_state, None, "multiple_dependent_calls_in_one_turn", True
    exp_next = expected_next_call(world_state)
    if exp_next is None:
        return world_state, None, "unexpected_extra_tool_call", True
    schema_v = verify_tool_turn(
        turn_ids,
        byte_table,
        world_state.tools,
        prior_call_ids=world_state.used_call_ids,
        expected_calls=[exp_next],
        parsed=p,
    )
    if not schema_v.passed:
        return world_state, None, schema_v.failure_reason or "invalid_tool_call", True
    next_world, tool_turn = advance(world_state, p.tool_calls)
    return next_world, render_tool_continuation(tok, tool_turn), None, False


def step_python_tool_turn(  # noqa: PLR0911, PLR0913
    turn_ids: tuple[int, ...],
    byte_table: Sequence[bytes],
    tok: Tokenizer,
    *,
    backend: SandboxBackend,
    used_call_ids: set[str],
    allow_tool_calls: bool = True,
) -> tuple[tuple[int, ...] | None, str | None, bool]:
    """Validate and execute one `run_python` tool call turn in `backend`.

    Returns `(host_continuation_ids, error_reason, is_done)`.
    Raises `SandboxInfraError` if sandbox infrastructure fails.
    """
    p = parse_assistant_turn_ids(turn_ids, byte_table)
    if p.stop_reason != "im_end":
        return None, f"bad_stop:{p.stop_reason}", True
    if not p.tool_calls:
        return None, None, True
    if not allow_tool_calls:
        return None, "max_python_tool_turns_exceeded", True
    if len(p.tool_calls) != 1:
        return None, "multiple_python_calls_in_one_turn", True
    (call,) = p.tool_calls
    if call.id in used_call_ids:
        return None, "reused_call_id", True
    if call.name != PYTHON_TOOL_DECLARATION.name:
        return None, f"undeclared_tool:{call.name}", True
    if set(call.arguments.keys()) != {"code"} or not isinstance(call.arguments["code"], str):
        return None, "invalid_python_tool_args", True
    res = execute_python_script(call.arguments["code"], backend=backend)
    if res.infra_error:
        raise SandboxInfraError(f"run_python sandbox failure: {res.error}")
    used_call_ids.add(call.id)
    tool_turn = ChatTurn(
        role="tool",
        content="",
        tool_responses=(
            ToolResponse(
                id=call.id,
                name=PYTHON_TOOL_DECLARATION.name,
                content={
                    "ok": res.ok,
                    "stdout": res.stdout,
                    "error": res.error,
                    "truncated": res.truncated,
                },
            ),
        ),
    )
    return render_tool_continuation(tok, tool_turn), None, False


@dataclass(slots=True)
class _PendingTrajectory:
    task: Task
    group_id: int
    full_ids: tuple[int, ...]
    action_mask: tuple[bool, ...]
    behavior_log_probs: tuple[float, ...]
    stop_reason: str
    num_turns: int
    last_act: tuple[int, ...]
    world_state: ToolWorldState | None
    preset_result: tuple[float, str | None] | None = None


def _finish_multiturn_sample_turns(  # noqa: PLR0913, PLR0914, PLR0915
    session: StaticInferenceSession,
    task: Task,
    *,
    group_id: int,
    base_prompt: tuple[int, ...],
    world_init: ToolWorldState | None,
    sandbox_backend: SandboxBackend | None,
    act0: tuple[int, ...],
    lps0: tuple[float, ...],
    stop_r: str,
    eff_max_turns: int,
    cum_budget: int,
    sample_seed: int,
    byte_table: Sequence[bytes],
    tok: Tokenizer,
    stop_deadline_unix: float | None,
) -> _PendingTrajectory | None:
    is_python_tool = world_init is None
    world_state = world_init
    hist_ids: list[int] = [*base_prompt, *act0]
    hist_mask: list[bool] = [*([False] * len(base_prompt)), *([True] * len(act0))]
    hist_lps: list[float] = [*([0.0] * len(base_prompt)), *lps0]
    last_act: tuple[int, ...] = act0
    turns_taken = 1
    actions_used = len(act0)
    tool_err: str | None = None
    used_py_call_ids: set[str] = set()

    def _step_turn(
        act_ids: tuple[int, ...], *, allow_more_calls: bool
    ) -> tuple[tuple[int, ...] | None, str | None, bool]:
        nonlocal world_state
        if is_python_tool:
            assert sandbox_backend is not None  # noqa: S101
            return step_python_tool_turn(
                act_ids,
                byte_table,
                tok,
                backend=sandbox_backend,
                used_call_ids=used_py_call_ids,
                allow_tool_calls=allow_more_calls,
            )
        assert world_state is not None  # noqa: S101
        world_state, h_ids, err, done_flag = step_tool_world_turn(
            world_state,
            act_ids,
            byte_table,
            tok,
            allow_tool_calls=allow_more_calls,
        )
        return h_ids, err, done_flag

    if stop_r == "im_end":
        host_ids, tool_err, done = _step_turn(act0, allow_more_calls=eff_max_turns > 1)
        if not done and host_ids is not None and len(hist_ids) + len(host_ids) < session.model.cfg.max_seq_len:
            hist_ids.extend(host_ids)
            hist_mask.extend([False] * len(host_ids))
            hist_lps.extend([0.0] * len(host_ids))
            for turn_idx in range(1, eff_max_turns):
                if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                    return None
                rem_ctx = session.model.cfg.max_seq_len - len(hist_ids)
                rem_act = cum_budget - actions_used
                step_budget = min(task.max_new_tokens, rem_ctx, rem_act)
                if step_budget <= 0:
                    stop_r = "max_tokens"
                    break
                act_batch = session.sample_actions(
                    [hist_ids],
                    max_new_tokens=step_budget,
                    group_size=1,
                    temperature=1.0,
                    top_k=0,
                    im_end_token_id=IM_END_ID,
                    seeds=[sample_seed + turn_idx * 17],
                )
                act = act_batch.action_ids[0]
                lps = act_batch.behavior_log_probs[0]
                stop_r = act_batch.stop_reasons[0]
                last_act = act
                turns_taken += 1
                actions_used += len(act)
                hist_ids.extend(act)
                hist_mask.extend([True] * len(act))
                hist_lps.extend(lps)
                if stop_r != "im_end":
                    break
                host_ids, tool_err, done = _step_turn(act, allow_more_calls=(turn_idx + 1) < eff_max_turns)
                if done or host_ids is None or len(hist_ids) + len(host_ids) >= session.model.cfg.max_seq_len:
                    break
                hist_ids.extend(host_ids)
                hist_mask.extend([False] * len(host_ids))
                hist_lps.extend([0.0] * len(host_ids))

    preset: tuple[float, str | None] | None = None
    if stop_r == "eod_error":
        preset = (0.0, "premature_eod")
    elif tool_err is not None:
        preset = (0.0, tool_err)
    elif is_python_tool and not used_py_call_ids:
        preset = (0.0, "missing_python_tool_call")
    return _PendingTrajectory(
        task=task,
        group_id=group_id,
        full_ids=tuple(hist_ids),
        action_mask=tuple(hist_mask),
        behavior_log_probs=tuple(hist_lps),
        stop_reason=stop_r,
        num_turns=turns_taken,
        last_act=last_act,
        world_state=world_state,
        preset_result=preset,
    )


def collect(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    session: StaticInferenceSession,
    tasks: Sequence[Task],
    *,
    group_size: int,
    policy_version: int,
    tok: Tokenizer,
    byte_table: Sequence[bytes],
    verifier: Callable[[Task, tuple[int, ...], ToolWorldState | None], tuple[float, str | None]],
    tool_worlds: dict[str, ToolWorldState] | None = None,
    sandbox_backend: SandboxBackend | None = None,
    global_group_ids: Sequence[int] | None = None,
    seed: int = 42,
    cumulative_action_budget: int | None = None,
    stop_deadline_unix: float | None = None,
    prompt_ids_by_task: Mapping[str, tuple[int, ...]] | None = None,
) -> RolloutBatch:
    """Collect `group_size` raw trajectories per task at T=1 full-support with shared Turn-0 prefill & parallel verification."""
    if not tasks or group_size < 1:
        raise ValueError("collect requires non-empty tasks and positive group_size")
    if global_group_ids is not None and len(global_group_ids) != len(tasks):
        raise ValueError("global_group_ids length must match tasks")
    worlds = {} if tool_worlds is None else tool_worlds
    pending_slots: list[list[_PendingTrajectory]] = [[] for _ in range(len(tasks))]
    truncated = False

    # Prepare per-task prompts and exact per-trajectory seeds upfront.
    prepared: list[tuple[int, Task, int, tuple[int, ...], list[int]]] = []
    for local_i, task in enumerate(tasks):
        g_idx = local_i if global_group_ids is None else global_group_ids[local_i]
        if prompt_ids_by_task is not None and task.task_id in prompt_ids_by_task:
            base_prompt = prompt_ids_by_task[task.task_id]
        else:
            base_prompt = (EOD_ID, *render_generation_prefix(tok, task.prompt_turns))
        seeds = [seed + g_idx * 1009 + policy_version * 100_003 + s for s in range(group_size)]
        prepared.append((local_i, task, g_idx, base_prompt, seeds))

    # Batch single-turn tasks grouped by `max_new_tokens` (up to 32 parallel trajectories per call).
    single_groups: dict[int, list[tuple[int, Task, int, tuple[int, ...], list[int]]]] = {}
    tool_items: list[tuple[int, Task, int, tuple[int, ...], list[int]]] = []
    for item in prepared:
        if item[1].task_id in worlds or item[1].private_key.get("tool_kind") == "python_repl":
            tool_items.append(item)
        else:
            single_groups.setdefault(item[1].max_new_tokens, []).append(item)

    max_prompts_per_call = max(1, 32 // group_size)
    for m_tok, grp in single_groups.items():
        for off in range(0, len(grp), max_prompts_per_call):
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                truncated = True
                break
            chunk = grp[off : off + max_prompts_per_call]
            batch = session.sample_actions(
                [it[3] for it in chunk],
                max_new_tokens=m_tok,
                group_size=group_size,
                temperature=1.0,
                top_k=0,
                im_end_token_id=IM_END_ID,
                seeds=[s for it in chunk for s in it[4]],
            )
            for c_idx, (local_i, task, g_idx, base_prompt, _seeds) in enumerate(chunk):
                row_base = c_idx * group_size
                for s_idx in range(group_size):
                    row = row_base + s_idx
                    act = batch.action_ids[row]
                    lps = batch.behavior_log_probs[row]
                    stop_r = batch.stop_reasons[row]
                    preset = (0.0, "premature_eod") if stop_r == "eod_error" else None
                    pending_slots[local_i].append(
                        _PendingTrajectory(
                            task=task,
                            group_id=g_idx,
                            full_ids=(*base_prompt, *act),
                            action_mask=(*([False] * len(base_prompt)), *([True] * len(act))),
                            behavior_log_probs=(*([0.0] * len(base_prompt)), *lps),
                            stop_reason=stop_r,
                            num_turns=1,
                            last_act=act,
                            world_state=None,
                            preset_result=preset,
                        )
                    )
        if truncated:
            break

    for local_i, task, g_idx, base_prompt, seeds in tool_items:
        if truncated or (stop_deadline_unix is not None and time.time() >= stop_deadline_unix):
            truncated = True
            break

        # Multi-turn stateful tool world or `run_python`: share Turn-0 prompt prefill across ALL `group_size` samples!
        is_python_tool = task.private_key.get("tool_kind") == "python_repl"
        world_init = None if is_python_tool else worlds[task.task_id]
        if is_python_tool and sandbox_backend is None:
            raise ValueError(f"python_repl task {task.task_id!r} requires sandbox_backend")
        eff_max_turns = (PYTHON_TOOL_MAX_TURNS + 1) if is_python_tool else (world_init.max_turns + 1)  # pyright: ignore[reportOptionalMemberAccess]
        cum_budget = (
            cumulative_action_budget
            if cumulative_action_budget is not None
            else task.max_new_tokens * eff_max_turns
        )
        turn0_budget = min(task.max_new_tokens, session.model.cfg.max_seq_len - len(base_prompt), cum_budget)
        if turn0_budget <= 0:
            for _ in range(group_size):
                pending_slots[local_i].append(
                    _PendingTrajectory(
                        task=task,
                        group_id=g_idx,
                        full_ids=base_prompt,
                        action_mask=tuple([False] * len(base_prompt)),
                        behavior_log_probs=tuple([0.0] * len(base_prompt)),
                        stop_reason="max_tokens",
                        num_turns=0,
                        last_act=(),
                        world_state=world_init,
                    )
                )
            continue

        turn0_batch = session.sample_actions(
            [base_prompt],
            max_new_tokens=turn0_budget,
            group_size=group_size,
            temperature=1.0,
            top_k=0,
            im_end_token_id=IM_END_ID,
            seeds=seeds,
        )
        for s_idx in range(group_size):
            pend_traj = _finish_multiturn_sample_turns(
                session,
                task,
                group_id=g_idx,
                base_prompt=base_prompt,
                world_init=world_init,
                sandbox_backend=sandbox_backend,
                act0=turn0_batch.action_ids[s_idx],
                lps0=turn0_batch.behavior_log_probs[s_idx],
                stop_r=turn0_batch.stop_reasons[s_idx],
                eff_max_turns=eff_max_turns,
                cum_budget=cum_budget,
                sample_seed=seeds[s_idx],
                byte_table=byte_table,
                tok=tok,
                stop_deadline_unix=stop_deadline_unix,
            )
            if pend_traj is None:
                truncated = True
                break
            pending_slots[local_i].append(pend_traj)
        if truncated:
            break

    pending = [traj for slot in pending_slots for traj in slot]

    if truncated:
        return RolloutBatch(policy_version=policy_version, trajectories=(), truncated_by_deadline=True)

    # Parallelize verification (especially code sandboxes) across trajectories preserving exact order!
    verify_indices = [i for i, p in enumerate(pending) if p.preset_result is None]
    results: list[tuple[float, str | None]] = [
        p.preset_result if p.preset_result is not None else (0.0, None) for p in pending
    ]
    if len(verify_indices) > 1:
        with ThreadPoolExecutor(max_workers=min(_MAX_VERIFY_WORKERS, len(verify_indices))) as pool:
            futs = [
                (i, pool.submit(verifier, pending[i].task, pending[i].last_act, pending[i].world_state))
                for i in verify_indices
            ]
            for i, fut in futs:
                results[i] = fut.result()
    else:
        for i in verify_indices:
            p = pending[i]
            results[i] = verifier(p.task, p.last_act, p.world_state)

    trajectories = tuple(
        RolloutTrajectory(
            task_id=p.task.task_id,
            group_id=p.group_id,
            domain=p.task.domain,
            policy_version=policy_version,
            full_ids=p.full_ids,
            action_mask=p.action_mask,
            behavior_log_probs=p.behavior_log_probs,
            reward=results[i][0],
            stop_reason=p.stop_reason,
            failure_reason=results[i][1],
            num_turns=p.num_turns,
        )
        for i, p in enumerate(pending)
    )
    return RolloutBatch(policy_version=policy_version, trajectories=trajectories)
