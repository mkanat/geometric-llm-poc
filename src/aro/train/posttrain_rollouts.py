"""Online RL rollout collection, multi-turn tool barriers, raw transcript packing, and replay checks (`POST_TRAINING.md` §4-§5)."""

from __future__ import annotations

import operator
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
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
    from concurrent.futures import Future

    from tokenizers import Tokenizer

    from aro.data.posttrain_tasks import Task, ToolWorldState
    from aro.inference import ActionBatch, StaticInferenceSession
    from aro.train.posttrain_sandbox import SandboxBackend

__all__ = [
    "PYTHON_TOOL_MAX_TURNS",
    "PythonToolState",
    "RolloutBatch",
    "RolloutTrajectory",
    "chunk_by_capacity",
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
    stratum: str = ""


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
        if not len(traj.full_ids) == len(traj.action_mask) == len(traj.behavior_log_probs):
            raise ValueError("Trajectory tokens, action mask and behavior log probabilities must align")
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
        domains=tuple(t.domain for t in trajs),
        strata=tuple(t.stratum or t.domain for t in trajs),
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

    def _is_warehouse_tool(task: Task) -> bool:
        return task.domain == "tools" and task.private_key.get("tool_kind") != "python_repl"

    by_dom: dict[str, list[tuple[int, Task]]] = {}
    for orig_idx, task in enumerate(tasks):
        strat_key = "tools_warehouse" if _is_warehouse_tool(task) else task.domain
        by_dom.setdefault(strat_key, []).append((orig_idx, task))
    mb_global: tuple[list[tuple[int, Task]], list[tuple[int, Task]]] = ([], [])
    toggle = 0
    for dom in sorted(by_dom):
        for item in sorted(by_dom[dom], key=lambda it: (-it[1].max_new_tokens, it[0])):
            mb_global[toggle % 2].append(item)
            toggle += 1

    warehouse_counts = [0] * world_size
    tool_counts = [0] * world_size
    code_counts = [0] * world_size
    loads = [0] * world_size

    def _assign_half(half: list[tuple[int, Task]]) -> list[tuple[int, Task]]:
        per_rank = len(half) // world_size
        counts = [0] * world_size
        assigned: list[list[tuple[int, Task]]] = [[] for _ in range(world_size)]
        ranked = sorted(
            half,
            key=lambda it: (
                -int(_is_warehouse_tool(it[1])),
                -int(it[1].domain == "tools"),
                -int(it[1].domain == "code"),
                -(it[1].max_new_tokens * (5 if _is_warehouse_tool(it[1]) else (4 if it[1].domain == "tools" else 1))),
                it[0],
            ),
        )
        for orig_idx, task in ranked:
            is_wh = _is_warehouse_tool(task)
            is_tool = task.domain == "tools"
            is_code = task.domain == "code"
            est_work = task.max_new_tokens * (5 if is_wh else (4 if is_tool else 1))
            eligible = [r for r in range(world_size) if counts[r] < per_rank]
            target_r = min(
                eligible,
                key=lambda r: (
                    warehouse_counts[r] if is_wh else 0,
                    tool_counts[r] if is_tool else 0,
                    code_counts[r] if is_code else 0,
                    loads[r],
                    counts[r],
                    r,
                ),
            )
            assigned[target_r].append((orig_idx, task))
            if is_wh:
                warehouse_counts[target_r] += 1
            if is_tool:
                tool_counts[target_r] += 1
            if is_code:
                code_counts[target_r] += 1
            loads[target_r] += est_work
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


@dataclass(slots=True)
class PythonToolState:
    """Track calls and evidence of a successful calculation for one trajectory."""

    expected_answer: str
    used_call_ids: set[str] = field(default_factory=set)
    verified: bool = False


def step_python_tool_turn(  # noqa: PLR0911, PLR0913
    turn_ids: tuple[int, ...],
    byte_table: Sequence[bytes],
    tok: Tokenizer,
    *,
    backend: SandboxBackend,
    state: PythonToolState,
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
        if not state.used_call_ids:
            return None, "missing_python_tool_call", True
        if not state.verified:
            return None, "unverified_python_result", True
        return None, None, True
    if not allow_tool_calls:
        return None, "max_python_tool_turns_exceeded", True
    if len(p.tool_calls) != 1:
        return None, "multiple_python_calls_in_one_turn", True
    (call,) = p.tool_calls
    if call.id in state.used_call_ids:
        return None, "reused_call_id", True
    if call.name != PYTHON_TOOL_DECLARATION.name:
        return None, f"undeclared_tool:{call.name}", True
    if set(call.arguments.keys()) != {"code"} or not isinstance(call.arguments["code"], str):
        return None, "invalid_python_tool_args", True
    res = execute_python_script(call.arguments["code"], backend=backend)
    if res.infra_error:
        raise SandboxInfraError(f"run_python sandbox failure: {res.error}")
    state.used_call_ids.add(call.id)
    if res.ok and not res.truncated and res.stdout.rstrip().rpartition("\n")[2].strip() == state.expected_answer:
        state.verified = True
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


_MAX_BATCH_TRAJECTORIES = 32


@dataclass(slots=True)
class _LiveMultiTurn:
    local_i: int
    sample_idx: int
    task: Task
    group_id: int
    python_state: PythonToolState | None
    world_state: ToolWorldState | None
    hist_ids: list[int]
    hist_mask: list[bool]
    hist_lps: list[float]
    last_act: tuple[int, ...]
    stop_reason: str
    turns_taken: int
    actions_used: int
    eff_max_turns: int
    cum_budget: int
    sample_seed: int
    tool_err: str | None = None

    def to_pending(self) -> _PendingTrajectory:
        preset: tuple[float, str | None] | None = None
        if self.stop_reason == "eod_error":
            preset = (0.0, "premature_eod")
        elif self.tool_err is not None:
            preset = (0.0, self.tool_err)
        return _PendingTrajectory(
            task=self.task,
            group_id=self.group_id,
            full_ids=tuple(self.hist_ids),
            action_mask=tuple(self.hist_mask),
            behavior_log_probs=tuple(self.hist_lps),
            stop_reason=self.stop_reason,
            num_turns=self.turns_taken,
            last_act=self.last_act,
            world_state=self.world_state,
            preset_result=preset,
        )


def chunk_by_capacity[T](  # noqa: PLR0913
    items: Sequence[T],
    *,
    prompt_len_fn: Callable[[T], int],
    budget_fn: Callable[[T], int],
    rows_per_item: int,
    max_seq_len: int,
    max_rows: int = _MAX_BATCH_TRAJECTORIES,
) -> list[list[T]]:
    """Pack items into rectangular capacity-safe chunks (`max_prompt + max_budget <= max_seq_len`, rows <= max_rows)."""
    chunks: list[list[T]] = []
    chunk_meta: list[tuple[int, int, int]] = []  # (rows, max_prompt, max_budget)
    for item in items:
        p_len = prompt_len_fn(item)
        bud = budget_fn(item)
        placed = False
        for idx, (cur_rows, cur_p, cur_b) in enumerate(chunk_meta):
            new_rows = cur_rows + rows_per_item
            new_p = max(cur_p, p_len)
            new_b = max(cur_b, bud)
            if new_rows <= max_rows and new_p + new_b <= max_seq_len:
                chunks[idx].append(item)
                chunk_meta[idx] = (new_rows, new_p, new_b)
                placed = True
                break
        if not placed:
            chunks.append([item])
            chunk_meta.append((rows_per_item, p_len, bud))
    return chunks


def _call_sample_actions(
    session: StaticInferenceSession,
    prompts: Sequence[Sequence[int]],
    budgets: Sequence[int],
    *,
    group_size: int,
    seeds: Sequence[int],
) -> ActionBatch:
    per_prompt = None if len(set(budgets)) == 1 else budgets
    return session.sample_actions(
        prompts,
        max_new_tokens=max(budgets),
        group_size=group_size,
        temperature=1.0,
        top_k=0,
        im_end_token_id=IM_END_ID,
        seeds=seeds,
        max_new_tokens_per_prompt=per_prompt,
    )


def _step_multiturn_round(  # noqa: PLR0913
    active: list[_LiveMultiTurn],
    *,
    pool: ThreadPoolExecutor,
    byte_table: Sequence[bytes],
    tok: Tokenizer,
    sandbox_backend: SandboxBackend | None,
    max_seq_len: int,
    finalize_fn: Callable[[_LiveMultiTurn], None],
) -> list[tuple[_LiveMultiTurn, int]]:
    """Step all active multi-turn environments (parallel `run_python` sandboxes) and return surviving `(live, budget)`."""
    py_futs: dict[int, Future[tuple[tuple[int, ...] | None, str | None, bool]]] = {}
    world_steps: dict[int, tuple[tuple[int, ...] | None, str | None, bool]] = {}
    for idx, live in enumerate(active):
        allow_more = live.turns_taken < live.eff_max_turns
        if live.python_state is not None:
            assert sandbox_backend is not None  # noqa: S101
            py_futs[idx] = pool.submit(
                step_python_tool_turn,
                live.last_act,
                byte_table,
                tok,
                backend=sandbox_backend,
                state=live.python_state,
                allow_tool_calls=allow_more,
            )
        else:
            assert live.world_state is not None  # noqa: S101
            next_world, h_ids, err, done_flag = step_tool_world_turn(
                live.world_state,
                live.last_act,
                byte_table,
                tok,
                allow_tool_calls=allow_more,
            )
            live.world_state = next_world
            world_steps[idx] = (h_ids, err, done_flag)

    next_round: list[tuple[_LiveMultiTurn, int]] = []
    for idx, live in enumerate(active):
        host_ids, tool_err, done = py_futs[idx].result() if idx in py_futs else world_steps[idx]
        live.tool_err = tool_err
        if done or host_ids is None or len(live.hist_ids) + len(host_ids) >= max_seq_len:
            finalize_fn(live)
            continue
        live.hist_ids.extend(host_ids)
        live.hist_mask.extend([False] * len(host_ids))
        live.hist_lps.extend([0.0] * len(host_ids))
        rem_ctx = max_seq_len - len(live.hist_ids)
        rem_act = live.cum_budget - live.actions_used
        step_budget = min(live.task.max_new_tokens, rem_ctx, rem_act)
        if step_budget <= 0:
            live.stop_reason = "max_tokens"
            finalize_fn(live)
            continue
        next_round.append((live, step_budget))
    return next_round


def _run_multiturn_continuations(  # noqa: PLR0913
    session: StaticInferenceSession,
    active: list[_LiveMultiTurn],
    *,
    pool: ThreadPoolExecutor,
    byte_table: Sequence[bytes],
    tok: Tokenizer,
    sandbox_backend: SandboxBackend | None,
    max_seq_len: int,
    stop_deadline_unix: float | None,
    finalize_fn: Callable[[_LiveMultiTurn], None],
) -> bool:
    """Run lockstep batched multi-turn environment steps & continuations; returns True if deadline truncated."""
    while active:
        next_round = _step_multiturn_round(
            active,
            pool=pool,
            byte_table=byte_table,
            tok=tok,
            sandbox_backend=sandbox_backend,
            max_seq_len=max_seq_len,
            finalize_fn=finalize_fn,
        )
        if not next_round:
            return False
        cont_chunks = chunk_by_capacity(
            next_round,
            prompt_len_fn=lambda it: len(it[0].hist_ids),
            budget_fn=operator.itemgetter(1),
            rows_per_item=1,
            max_seq_len=max_seq_len,
        )
        next_active: list[_LiveMultiTurn] = []
        for chunk in cont_chunks:
            if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
                return True
            act_batch = _call_sample_actions(
                session,
                [live.hist_ids for live, _ in chunk],
                [bud for _, bud in chunk],
                group_size=1,
                seeds=[live.sample_seed + live.turns_taken * 17 for live, _ in chunk],
            )
            for c_idx, (live, _bud) in enumerate(chunk):
                act = act_batch.action_ids[c_idx]
                lps = act_batch.behavior_log_probs[c_idx]
                stop_r = act_batch.stop_reasons[c_idx]
                live.last_act = act
                live.stop_reason = stop_r
                live.turns_taken += 1
                live.actions_used += len(act)
                live.hist_ids.extend(act)
                live.hist_mask.extend([True] * len(act))
                live.hist_lps.extend(lps)
                if stop_r == "im_end":
                    next_active.append(live)
                else:
                    finalize_fn(live)
        active = next_active
    return False


def _collect_in_pool(  # noqa: PLR0912, PLR0913, PLR0914, PLR0915
    session: StaticInferenceSession,
    tasks: Sequence[Task],
    *,
    pool: ThreadPoolExecutor,
    group_size: int,
    policy_version: int,
    tok: Tokenizer,
    byte_table: Sequence[bytes],
    verifier: Callable[[Task, tuple[int, ...], ToolWorldState | None], tuple[float, str | None]],
    worlds: dict[str, ToolWorldState],
    sandbox_backend: SandboxBackend | None,
    global_group_ids: Sequence[int] | None,
    seed: int,
    task_seed_offsets: Sequence[int] | None,
    cumulative_action_budget: int | None,
    stop_deadline_unix: float | None,
    prompt_ids_by_task: Mapping[str, tuple[int, ...]] | None,
    strata_by_task: Mapping[str, str] | None,
) -> RolloutBatch:
    max_seq_len = session.model.cfg.max_seq_len
    pending_slots: list[list[_PendingTrajectory | None]] = [
        [None] * group_size for _ in range(len(tasks))
    ]
    verify_futs: dict[tuple[int, int], Future[tuple[float, str | None]]] = {}

    def _record_pending(local_i: int, s_idx: int, pend: _PendingTrajectory) -> None:
        pending_slots[local_i][s_idx] = pend
        if pend.preset_result is None:
            verify_futs[(local_i, s_idx)] = pool.submit(
                verifier, pend.task, pend.last_act, pend.world_state
            )

    def _finalize_live(live: _LiveMultiTurn) -> None:
        _record_pending(live.local_i, live.sample_idx, live.to_pending())

    # Prepare per-task prompts and exact per-trajectory seeds upfront.
    prepared: list[tuple[int, Task, int, tuple[int, ...], list[int]]] = []
    for local_i, task in enumerate(tasks):
        g_idx = local_i if global_group_ids is None else global_group_ids[local_i]
        seed_off = 0 if task_seed_offsets is None else task_seed_offsets[local_i]
        if prompt_ids_by_task is not None and task.task_id in prompt_ids_by_task:
            base_prompt = prompt_ids_by_task[task.task_id]
        else:
            base_prompt = (EOD_ID, *render_generation_prefix(tok, task.prompt_turns))
        seeds = [seed + seed_off + g_idx * 1009 + policy_version * 100_003 + s for s in range(group_size)]
        prepared.append((local_i, task, g_idx, base_prompt, seeds))

    single_items: list[tuple[int, Task, int, tuple[int, ...], list[int]]] = []
    tool_items: list[tuple[int, Task, int, tuple[int, ...], list[int]]] = []
    for item in prepared:
        if item[1].task_id in worlds or item[1].private_key.get("tool_kind") == "python_repl":
            tool_items.append(item)
        else:
            single_items.append(item)

    # 1. Batch capacity-compatible single-turn tasks and submit verification immediately so
    #    single-turn code sandboxes overlap with multi-turn GPU rollouts!
    def single_budget(task: Task) -> int:
        return task.max_new_tokens if cumulative_action_budget is None else min(task.max_new_tokens, cumulative_action_budget)

    single_chunks = chunk_by_capacity(
        single_items,
        prompt_len_fn=lambda it: len(it[3]),
        budget_fn=lambda it: single_budget(it[1]),
        rows_per_item=group_size,
        max_seq_len=max_seq_len,
    )
    for chunk in single_chunks:
        if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
            return RolloutBatch(policy_version=policy_version, trajectories=(), truncated_by_deadline=True)
        batch = _call_sample_actions(
            session,
            [it[3] for it in chunk],
            [single_budget(it[1]) for it in chunk],
            group_size=group_size,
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
                _record_pending(
                    local_i,
                    s_idx,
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
                    ),
                )

    # 2. Multi-turn stateful tool worlds & `run_python`: batch Turn-0 + lockstep continuations!
    turn0_ready: list[tuple[int, Task, int, tuple[int, ...], list[int], bool, ToolWorldState | None, int, int, int]] = []
    for local_i, task, g_idx, base_prompt, seeds in tool_items:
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
        turn0_budget = min(task.max_new_tokens, max_seq_len - len(base_prompt), cum_budget)
        if turn0_budget <= 0:
            for s_idx in range(group_size):
                _record_pending(
                    local_i,
                    s_idx,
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
                    ),
                )
            continue
        turn0_ready.append(
            (
                local_i,
                task,
                g_idx,
                base_prompt,
                seeds,
                is_python_tool,
                world_init,
                eff_max_turns,
                cum_budget,
                turn0_budget,
            )
        )

    active: list[_LiveMultiTurn] = []
    turn0_chunks = chunk_by_capacity(
        turn0_ready,
        prompt_len_fn=lambda it: len(it[3]),
        budget_fn=operator.itemgetter(9),
        rows_per_item=group_size,
        max_seq_len=max_seq_len,
    )
    for chunk in turn0_chunks:
        if stop_deadline_unix is not None and time.time() >= stop_deadline_unix:
            return RolloutBatch(policy_version=policy_version, trajectories=(), truncated_by_deadline=True)
        turn0_batch = _call_sample_actions(
            session,
            [it[3] for it in chunk],
            [it[9] for it in chunk],
            group_size=group_size,
            seeds=[s for it in chunk for s in it[4]],
        )
        for c_idx, (
            local_i,
            task,
            g_idx,
            base_prompt,
            seeds,
            is_python_tool,
            world_init,
            eff_max_turns,
            cum_budget,
            _turn0_budget,
        ) in enumerate(chunk):
            row_base = c_idx * group_size
            for s_idx in range(group_size):
                row = row_base + s_idx
                act0 = turn0_batch.action_ids[row]
                lps0 = turn0_batch.behavior_log_probs[row]
                stop_r = turn0_batch.stop_reasons[row]
                live = _LiveMultiTurn(
                    local_i=local_i,
                    sample_idx=s_idx,
                    task=task,
                    group_id=g_idx,
                    python_state=PythonToolState(str(task.private_key["expected_answer"])) if is_python_tool else None,
                    world_state=world_init,
                    hist_ids=[*base_prompt, *act0],
                    hist_mask=[*([False] * len(base_prompt)), *([True] * len(act0))],
                    hist_lps=[*([0.0] * len(base_prompt)), *lps0],
                    last_act=act0,
                    stop_reason=stop_r,
                    turns_taken=1,
                    actions_used=len(act0),
                    eff_max_turns=eff_max_turns,
                    cum_budget=cum_budget,
                    sample_seed=seeds[s_idx],
                )
                if stop_r == "im_end":
                    active.append(live)
                else:
                    _finalize_live(live)

    if _run_multiturn_continuations(
        session,
        active,
        pool=pool,
        byte_table=byte_table,
        tok=tok,
        sandbox_backend=sandbox_backend,
        max_seq_len=max_seq_len,
        stop_deadline_unix=stop_deadline_unix,
        finalize_fn=_finalize_live,
    ):
        return RolloutBatch(policy_version=policy_version, trajectories=(), truncated_by_deadline=True)

    trajectories_list: list[RolloutTrajectory] = []
    for local_i, slot in enumerate(pending_slots):
        for s_idx, pend in enumerate(slot):
            assert pend is not None  # noqa: S101
            if pend.preset_result is not None:
                reward, fail_r = pend.preset_result
            else:
                reward, fail_r = verify_futs[(local_i, s_idx)].result()
            trajectories_list.append(
                RolloutTrajectory(
                    task_id=pend.task.task_id,
                    group_id=pend.group_id,
                    domain=pend.task.domain,
                    policy_version=policy_version,
                    full_ids=pend.full_ids,
                    action_mask=pend.action_mask,
                    behavior_log_probs=pend.behavior_log_probs,
                    reward=reward,
                    stop_reason=pend.stop_reason,
                    failure_reason=fail_r,
                    num_turns=pend.num_turns,
                    stratum=(
                        strata_by_task[pend.task.task_id]
                        if (strata_by_task is not None and pend.task.task_id in strata_by_task)
                        else pend.task.domain
                    ),
                )
            )
    return RolloutBatch(policy_version=policy_version, trajectories=tuple(trajectories_list))


def collect(  # noqa: PLR0913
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
    task_seed_offsets: Sequence[int] | None = None,
    cumulative_action_budget: int | None = None,
    stop_deadline_unix: float | None = None,
    prompt_ids_by_task: Mapping[str, tuple[int, ...]] | None = None,
    strata_by_task: Mapping[str, str] | None = None,
) -> RolloutBatch:
    """Collect `group_size` raw trajectories per task at T=1 full-support with batched multi-turn & parallel sandboxes."""
    if not tasks or group_size < 1:
        raise ValueError("collect requires non-empty tasks and positive group_size")
    if global_group_ids is not None and len(global_group_ids) != len(tasks):
        raise ValueError("global_group_ids length must match tasks")
    if task_seed_offsets is not None and len(task_seed_offsets) != len(tasks):
        raise ValueError("task_seed_offsets length must match tasks")
    worlds = {} if tool_worlds is None else tool_worlds
    pool = ThreadPoolExecutor(max_workers=_MAX_VERIFY_WORKERS)
    truncated = False
    try:
        res = _collect_in_pool(
            session,
            tasks,
            pool=pool,
            group_size=group_size,
            policy_version=policy_version,
            tok=tok,
            byte_table=byte_table,
            verifier=verifier,
            worlds=worlds,
            sandbox_backend=sandbox_backend,
            global_group_ids=global_group_ids,
            seed=seed,
            task_seed_offsets=task_seed_offsets,
            cumulative_action_budget=cumulative_action_budget,
            stop_deadline_unix=stop_deadline_unix,
            prompt_ids_by_task=prompt_ids_by_task,
            strata_by_task=strata_by_task,
        )
        truncated = res.truncated_by_deadline
        return res
    finally:
        pool.shutdown(wait=not truncated, cancel_futures=truncated)
