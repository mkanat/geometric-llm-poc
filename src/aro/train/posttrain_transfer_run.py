"""Run and independently replay blinded transfer, intervention and readiness trials."""

from __future__ import annotations

import hashlib
import json
import math
import operator
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.chat_format import (
    EOD_ID,
    IM_END_ID,
    ChatTurn,
    ToolDeclaration,
    encode_literal,
    parse_assistant_turn_ids,
    render_generation_prefix,
)
from aro.data.scaling_corpus import atomic_write_json, sha256_file, token_id_byte_table
from aro.inference import StaticInferenceSession, compile_decode_layers
from aro.train import posttrain_transfer as protocol
from aro.train.posttrain_eval import CD2_DECODE_ROWS, EvalCase, score_preference_case
from aro.train.posttrain_rollouts import chunk_by_capacity
from aro.train.posttrain_sandbox import (
    SandboxInfraError,
    execute_python_script,
    qualify_sandbox_backend,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Literal, NotRequired, TypedDict

    from tokenizers import Tokenizer

    from aro.data.chat_format import ChatRole, JsonValue
    from aro.models.aro_lm import AROLanguageModel
    from aro.train.posttrain_sandbox import SandboxBackend

    class _Function(TypedDict):
        name: str
        description: str
        parameters: dict[str, JsonValue]

    class _Message(TypedDict):
        role: ChatRole
        content: str
        tools: NotRequired[list[dict[str, _Function]]]

    class _Step(TypedDict):
        name: str
        arguments: dict[str, JsonValue]
        observation: JsonValue

    class _Task(TypedDict):
        case_id: str
        skill: str
        split: str
        grade: Literal["blind", "python", "exact", "json", "calculation"]
        target: str
        foil: str
        messages: list[_Message]
        family: str
        variant: int
        difficulty: str
        limit: int
        steps: NotRequired[list[_Step]]
        signature: NotRequired[str]
        checks: NotRequired[list[str]]
        number: NotRequired[int]

_MAX_CONTEXT = 2048
_MIN_CHECKS = 5
_FILES = ("inventory.json", "tasks.jsonl", "wire.jsonl", "held.jsonl", "scorer.json")
type Record = dict[str, object]


def transfer_protocol(panel_dir: Path) -> Record:
    """Bind input and wire bytes, scorer, sampler, ranking and independent review evidence."""
    return {
        "schema": 1,
        "files": {name: sha256_file(panel_dir / name) for name in _FILES},
        "implementation": {name: sha256_file(Path(__file__).with_name(name)) for name in (
            "posttrain_transfer.py", "posttrain_transfer_run.py", "posttrain_judgments.py",
            "posttrain_sandbox.py", "posttrain_child.py",
        )},
        "decoder_sha256": sha256_file(Path(__file__).parent.parent / "inference.py"),
        "graph_decode": True, "context": _MAX_CONTEXT, "rows": CD2_DECODE_ROWS,
        "greedy": True, "readiness_temperature": 1.0,
        "samples": protocol.READINESS_SAMPLES, "top_k": 0, "seed": 42,
        "single_cap": protocol.SINGLE_LIMIT, "tool_cap": protocol.CHAIN_LIMIT,
        "judge": "independent-blind", "decision": "two-concordant-votes", "rank": "mean_complete_final_including_stop",
        "bootstrap": protocol.PAIRED_DRAWS, "bootstrap_seed": protocol.BOOTSTRAP_SEED,
    }


def protocol_digest(directory: Path) -> str:
    """Require the independent review receipt in the admission directory."""
    record = cast("Record", json.loads((directory / "transfer.json").read_bytes()))
    expected = stable_json_sha256(transfer_protocol(directory / "panel"))
    if (
        record.get("protocol_sha256") != expected or record.get("independent_review") is not True
        or record.get("unresolved") != 0 or record.get("references_replayed") != 1952
    ):
        raise ValueError("Unreviewed or mismatched transfer protocol")
    return expected


@dataclass(frozen=True, slots=True)
class Item:
    """A hidden contract, initial model input and optional separate teacher-forced ranking probe."""

    case: protocol.TransferCase
    prefix: tuple[int, ...]
    split: str
    difficulty: str
    ranking: EvalCase | None


def _checked_branch(  # noqa: PLR0913
    tok: Tokenizer, table: Sequence[bytes], case: protocol.TransferCase, prefix: tuple[int, ...],
    trace: Record, *, text: str, foil: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    actions = cast("list[list[int]]", trace["generated"])
    if len(actions) != len(case.steps) + 1 or tuple(actions[-1]) != (*encode_literal(tok, text), IM_END_ID):
        raise ValueError("Missing tool actions or mismatched final branch")
    live = prefix
    lengths: list[int] = []
    for n, action in enumerate(actions[:-1], 1):
        verdict = protocol.review_trace(tok, table, case, actions[:n])
        if verdict.state != "continue":
            raise ValueError("Invalid teacher-forced reference call")
        live += (*action, *verdict.host_ids)
        lengths.append(len(verdict.host_ids))
    last = protocol.review_trace(tok, table, case, actions)
    if (
        list(live) != trace["final_prefix"] or lengths != trace["host_lengths"]
        or len(prefix) + case.limit + sum(lengths) > _MAX_CONTEXT
        or last.state == "continue" or (last.state == "pass" if foil else last.state == "fail")
    ):
        raise ValueError("Reference and replay disagree")
    return live, (*live, *actions[-1])


def _item(tok: Tokenizer, table: Sequence[bytes], row: _Task, wire: Record) -> Item:
    case = protocol.TransferCase(
        str(row["case_id"]), str(row["skill"]), row["grade"],
        str(row["target"]), steps=tuple(protocol.ExpectedCall(**s) for s in row.get("steps", [])),
        signature=str(row.get("signature", "")), checks=tuple(row.get("checks", [])), number=row.get("number"),
    )
    turns = tuple(ChatTurn(
        m["role"], content=m["content"], tools=tuple(ToolDeclaration(**v["function"]) for v in m.get("tools", [])),
    ) for m in row["messages"])
    prefix = (EOD_ID, *render_generation_prefix(tok, turns))
    ready = row["split"] == "ready"
    traces = cast("list[Record]", wire["traces"])
    if (
        case.case_id != wire["case_id"] or case.limit != row["limit"] or list(prefix) != wire["prefix"]
        or case.case_id[:-1] != row["family"] or case.case_id[-1] != "abc"[row["variant"]]
    ):
        raise ValueError("Transfer metadata or prompt mismatch")
    if (
        row["difficulty"] not in {"easy", "hard"} or len(traces) != 1 + int(ready)
        or ready != bool(row["foil"]) or (case.grade == "python" and len(case.checks) < _MIN_CHECKS)
    ):
        raise ValueError("Transfer grading contract mismatch")
    prompt, chosen = _checked_branch(tok, table, case, prefix, traces[0], text=case.target, foil=False)
    ranking = None
    if ready:
        common, rejected = _checked_branch(tok, table, case, prefix, traces[1], text=row["foil"], foil=True)
        if prompt != common or chosen == rejected:
            raise ValueError("Ranking branches require a common prompt and different answers")
        ranking = EvalCase(case.case_id, str(row["family"]), "preference", prompt, case.limit,
                           chosen_ids=chosen, rejected_ids=rejected)
    return Item(case, prefix, str(row["split"]), str(row["difficulty"]), ranking)


def load_panel(directory: Path, tok: Tokenizer) -> dict[str, Item]:
    """Replay all B01 prompts, references, hidden observations and foils before evaluation."""
    _ = protocol_digest(directory)
    panel = directory / "panel"
    table = token_id_byte_table(tok)
    expected = dict.fromkeys(protocol.transfer_ids(), "transfer")
    for skill in protocol.SKILLS:
        expected.update({f"ready-{skill}-{i:03}a": "ready" for i in range(128, 144)})
    for skill, count in (("tools", 96), ("grounding", 128)):
        expected.update({f"transfer-{skill}-{i:03}c": "intervention" for i in range(count)})
    items: dict[str, Item] = {}
    with (panel / "tasks.jsonl").open("rb") as rows, (panel / "wire.jsonl").open("rb") as records:
        for row, trace in zip(rows, records, strict=True):
            item = _item(tok, table, cast("_Task", json.loads(row)), cast("Record", json.loads(trace)))
            key = item.case.case_id
            if item.split != expected.pop(key, None) or key.split("-")[1] != item.case.skill:
                raise ValueError("Duplicate, unknown or misassigned transfer case")
            items[key] = item
    if expected:
        raise ValueError("Incomplete transfer panel")
    for key, item in items.items():
        if item.split == "intervention":
            original = items[key[:-1] + "a"]
            if (
                (item.prefix == original.prefix) != (item.case.skill == "tools")
                or item.case.target == original.case.target
            ):
                raise ValueError("Unmatched causal intervention")
    return items


@dataclass(slots=True)
class Trajectory:
    """Only the live prompt and remaining budget can be passed to the decoder."""

    item: Item
    sample: int
    actions: list[tuple[int, ...]] = field(default_factory=list)
    hosts: list[tuple[int, ...]] = field(default_factory=list)
    verdict: protocol.Review = field(default_factory=lambda: protocol.Review("continue", "initial"))

    def prompt(self) -> tuple[int, ...]:
        """Reconstruct live model input without consulting the reference path."""
        return self.item.prefix + tuple(t for a, h in zip(self.actions, self.hosts, strict=True) for t in (*a, *h))

    def budget(self) -> int:
        """Host continuations consume context, never the model's action budget."""
        return self.item.case.limit - sum(map(len, self.actions))

    def seed(self) -> int | None:
        """Use identical case, rollout and turn streams across model arms."""
        if self.sample == 0:
            return None
        key = f"42/{self.item.case.case_id}/{self.sample}/{len(self.actions)}"
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") >> 1

    def advance(self, tok: Tokenizer, table: Sequence[bytes], ids: tuple[int, ...]) -> None:
        """Replay the whole transcript and expose just the next earned observation."""
        if not ids or len(ids) > self.budget() or self.verdict.state != "continue":
            raise ValueError("Incomplete, over-budget or post-stop trajectory")
        if (
            any(t in {EOD_ID, IM_END_ID} for t in ids[:-1])
            or (len(ids) < self.budget() and ids[-1] not in {EOD_ID, IM_END_ID})
        ):
            raise ValueError("Incomplete, over-budget or post-stop trajectory")
        self.actions.append(ids)
        self.verdict = protocol.review_trace(tok, table, self.item.case, self.actions)
        self.hosts.append(self.verdict.host_ids)
        if self.verdict.state == "continue" and len(self.prompt()) + self.budget() > _MAX_CONTEXT:
            self.verdict = protocol.Review("fail", "context_exhausted")

    def export(self, table: Sequence[bytes]) -> Record:
        """Keep exact IDs even if a turn could not be parsed as UTF-8 or a valid wire action."""
        return {
            "case_id": self.item.case.case_id, "sample": self.sample, "actions": self.actions, "hosts": self.hosts,
            "turns": [asdict(parse_assistant_turn_ids(a, table)) for a in self.actions],
            "state": self.verdict.state, "reason": self.verdict.reason,
        }


def _before(stop: float) -> None:
    if not time.time() < stop:
        raise TimeoutError("Transfer work exceeded the admitted deadline")


def generate(  # noqa: PLR0913
    session: StaticInferenceSession, tok: Tokenizer, items: Sequence[Item], *, sampled: bool,
    stop: float, on_batch: Callable[[list[Record]], None],
) -> list[Trajectory]:
    """Fork identical greedy inputs at the first changed observation, never before."""
    table = token_id_byte_table(tok)
    trials = range(1, protocol.READINESS_SAMPLES + 1) if sampled else (0,)
    trajectories = [Trajectory(item, i) for item in items for i in trials]
    active: list[Trajectory] = trajectories
    while active:
        groups: dict[tuple[tuple[int, ...], int, int | None], list[Trajectory]] = {}
        for tr in active:
            groups.setdefault((tr.prompt(), tr.budget(), tr.seed()), []).append(tr)
        chunks = chunk_by_capacity(
            sorted(groups, key=lambda k: (k[1], len(k[0]))), prompt_len_fn=lambda k: len(k[0]),
            budget_fn=operator.itemgetter(1), rows_per_item=1, max_seq_len=_MAX_CONTEXT, max_rows=CD2_DECODE_ROWS,
        )
        active = list[Trajectory]()
        for block in chunks:
            _before(stop)
            budgets = [b for _, b, _ in block]
            batch = session.sample_actions(
                [p for p, _, _ in block], max_new_tokens=max(budgets), max_new_tokens_per_prompt=budgets,
                temperature=float(sampled), top_k=0, im_end_token_id=IM_END_ID,
                seeds=[int(s) for _, _, s in block if s is not None] if sampled else None,
            )
            updated: list[Record] = []
            for key, prompt, ids in zip(block, batch.prompt_ids, batch.action_ids, strict=True):
                if prompt != key[0]:
                    raise ValueError("Decoder changed the input order")
                for tr in groups[key]:
                    tr.advance(tok, table, ids)
                    updated.append(tr.export(table))
                    if tr.verdict.state == "continue":
                        active.append(tr)
            on_batch(updated)
    return trajectories


def _script(tr: Trajectory) -> str:
    if tr.verdict.state != "python":
        raise ValueError("Unvalidated program")
    case = tr.item.case
    name = case.signature.partition("(")[0]
    # The trusted broker sends this as inert text. Only the disposable container can interpret it.
    return (
        "_candidate = {'__name__': '__candidate__'}\n"
        + f"exec(compile({tr.verdict.program!r}, '<candidate>', 'exec'), _candidate)\n"
        + f"_test = {{{name!r}: _candidate[{name!r}]}}\n"
        + "".join(f"exec(compile({test!r}, '<check>', 'exec'), _test)\n" for test in case.checks)
    )


def verify_program(tr: Trajectory, backend: SandboxBackend, stop: float) -> Record:
    """Require two uncached completion receipts from independent disposable sandboxes."""
    script = _script(tr)
    runs: list[str] = []
    for _ in range(2):
        _before(stop)
        result = execute_python_script(script, backend=backend, require_completion=True)
        if result.infra_error:
            raise SandboxInfraError("Incomplete transfer sandbox receipt")
        if result.ok:
            runs.append("passed")
        elif "timeout" in (result.error or "").lower() or "timed_out" in (result.error or "").lower():
            runs.append("timeout")
        else:
            runs.append("runtime_or_assertion_error")
    if runs[0] != runs[1]:
        raise SandboxInfraError("Disagreement on a repeated transfer program")
    return {"script_sha256": hashlib.sha256(script.encode()).hexdigest(), "runs": runs}


def _rank(model: AROLanguageModel, items: Sequence[Item], stop: float) -> dict[str, Record]:
    scores: dict[str, Record] = {}
    for item in items:
        _before(stop)
        case = item.ranking
        if case is None or case.chosen_ids is None or case.rejected_ids is None:
            raise ValueError("Incomplete ranking probe")
        result = score_preference_case(model, case, model.token_emb.device)
        if result.chosen_sum is None or result.rejected_sum is None:
            raise ValueError("Missing branch score")
        scores[case.case_id] = {
            "chosen_sum": result.chosen_sum, "rejected_sum": result.rejected_sum,
            "chosen_n": len(case.chosen_ids) - len(case.prompt_ids),
            "rejected_n": len(case.rejected_ids) - len(case.prompt_ids),
        }
    return scores


def _mean(score: Record, side: str, case: EvalCase) -> float:
    ids = case.chosen_ids if side == "chosen" else case.rejected_ids
    n = score[side + "_n"]
    lp = score[side + "_sum"]
    if ids is None or type(n) is not int or n != len(ids) - len(case.prompt_ids) or n <= 0:
        raise ValueError("Invalid ranking count or likelihood")
    if type(lp) is not float or not math.isfinite(lp) or lp > 0:
        raise ValueError("Invalid ranking count or likelihood")
    return lp / n


def _key(tr: Trajectory) -> str:
    return f"{tr.item.case.case_id}/{tr.sample}"


def _subset(panel: Mapping[str, Item], which: str) -> list[Item]:
    if which not in {"transfer", "readiness"}:
        raise ValueError("Unknown transfer split")
    return [item for item in panel.values() if (item.split == "ready") == (which == "readiness")]


@torch.inference_mode()
def run_panel(  # noqa: PLR0913
    model: AROLanguageModel, tok: Tokenizer, directory: Path, output: Path, *, which: str,
    stop: float, checkpoint: str, progress: Callable[[Record], None], backend: SandboxBackend,
) -> Record:
    """Persist generation before independent blind judgments. The worker supplies its metered Modal broker."""
    if model.training or model.cfg.readout_gap_version != 2:
        raise ValueError("Transfer requires matched evaluation mode")
    digest = protocol_digest(directory)
    table = token_id_byte_table(tok)
    items = _subset(load_panel(directory, tok), which)
    _before(stop)
    qualify_sandbox_backend(backend)
    session = StaticInferenceSession(model, compiled_decode_layers=compile_decode_layers(model), graph_decode=True)
    batches: list[str] = []

    def _save(records: list[Record]) -> None:
        index = len(batches)
        batches.append(atomic_write_json(output / "batches" / f"{index:04}.json", records))
        progress({"batch_count": index + 1, "batch_sha256": batches[-1]})

    trajectories = generate(session, tok, items, sampled=False, stop=stop, on_batch=_save)
    ranks: dict[str, Record] = {}
    if which == "readiness":
        trajectories.extend(generate(session, tok, items, sampled=True, stop=stop, on_batch=_save))
        ranks = _rank(model, items, stop)
    programs = [tr for tr in trajectories if tr.verdict.state == "python"]

    def _test(tr: Trajectory) -> Record:
        return verify_program(tr, backend, stop)

    with ThreadPoolExecutor(max_workers=8) as executor:
        tests = dict(zip(
            map(_key, programs), executor.map(_test, programs), strict=True,
        ))
    _before(stop)
    results = {_key(tr): tr.export(table) for tr in trajectories}
    body: Record = {
        "results": results, "tests": tests, "ranks": ranks, "batches": batches,
        "panel": which, "protocol_sha256": digest, "checkpoint_sha256": checkpoint,
    }
    _ = stable_json_sha256(body)
    receipt = atomic_write_json(output / "generations.json", body)
    return {
        "panel": which, "protocol_sha256": digest, "checkpoint_sha256": checkpoint,
        "generations_sha256": receipt, "trajectories": len(results), "batches": len(batches),
        "rankings": len(ranks), "programs": len(tests), "pending_blind": sum(
            tr.verdict.state == "blind" for tr in trajectories
        ),
        "generated_tokens": sum(len(a) for tr in trajectories for a in tr.actions),
    }


def _tested(tr: Trajectory, record: Record) -> bool:
    if (
        record.get("script_sha256") != hashlib.sha256(_script(tr).encode()).hexdigest()
        or record.get("runs") not in [[k, k] for k in ("passed", "timeout", "runtime_or_assertion_error")]
    ):
        raise ValueError("Unmatched transfer sandbox results")
    return record["runs"] == ["passed", "passed"]


def replay_results(  # noqa: PLR0913
    tok: Tokenizer, panel: Mapping[str, Item], body: Record, *, digest: str, checkpoint: str, which: str,
) -> dict[str, bool | None]:
    """Independently regenerate hosts and decisions on CPU, preserving every pending review."""
    if (
        body["protocol_sha256"] != digest or body["checkpoint_sha256"] != checkpoint or body["panel"] != which
    ):
        raise ValueError("Changed transfer protocol, checkpoint or split")
    table = token_id_byte_table(tok)
    records = cast("dict[str, Record]", body["results"])
    tests = dict(cast("dict[str, Record]", body["tests"]))
    ranks = cast("dict[str, Record]", body["ranks"])
    items = _subset(panel, which)
    decisions: dict[str, bool | None] = {}
    greedy: dict[tuple[tuple[int, ...], int], tuple[int, ...]] = {}
    for item in items:
        count = 1 + (protocol.READINESS_SAMPLES if which == "readiness" else 0)
        for sample in range(count):
            tr = Trajectory(item, sample)
            key = _key(tr)
            record = records[key]
            for action in cast("list[list[int]]", record["actions"]):
                ids = tuple(action)
                if sample == 0 and greedy.setdefault((tr.prompt(), tr.budget()), ids) != ids:
                    raise ValueError("Unmatched greedy intervention")
                tr.advance(tok, table, ids)
            status = tr.verdict.state
            if status == "continue" or stable_json_sha256(tr.export(table)) != stable_json_sha256(record):
                raise ValueError("Incomplete or changed transcript")
            if status == "python":
                decisions[key] = _tested(tr, tests.pop(key))
            else:
                decisions[key] = None if status == "blind" else status == "pass"
    if tests or records.keys() != decisions.keys() or ranks.keys() != {i.case.case_id for i in items if i.ranking}:
        raise ValueError("Unexpected trajectory, test or ranking coverage")
    for item in items:
        if item.ranking:
            for side in ("chosen", "rejected"):
                _ = _mean(ranks[item.case.case_id], side, item.ranking)
    return decisions


def finalize(
    panel: Mapping[str, Item], body: Record, decisions: Mapping[str, bool | None], blind: Mapping[str, bool],
) -> Record:
    """Resolve only deferred outcomes, keeping readiness and interventions out of model selection."""
    if set(blind) != {k for k, v in decisions.items() if v is None} or any(type(v) is not bool for v in blind.values()):
        raise ValueError("Incomplete or extraneous blind judgments")
    solved = {k: blind[k] if value is None else value for k, value in decisions.items()}
    if body["panel"] == "readiness":
        ranks = cast("dict[str, Record]", body["ranks"])
        records: list[protocol.Readiness] = []
        for item in _subset(panel, "readiness"):
            case = item.ranking
            if case is None:
                raise ValueError("Missing readiness pair")
            key = case.case_id
            records.append(protocol.Readiness(
                key, item.case.skill, item.difficulty, _mean(ranks[key], "chosen", case),
                _mean(ranks[key], "rejected", case), solved[key + "/0"],
                tuple(solved[f"{key}/{i}"] for i in range(1, protocol.READINESS_SAMPLES + 1)),
            ))
        return {"records": [asdict(r) for r in records], "summary": protocol.summarize_readiness(records)}
    paired = {k: solved[k + "/0"] for k in protocol.transfer_ids()}
    interventions: dict[str, Record] = {}
    for skill in ("grounding", "tools"):
        keys = [k for k, item in panel.items() if item.split == "intervention" and item.case.skill == skill]
        interventions[skill] = {
            "pairs": len(keys), "original_pass": sum(paired[k[:-1] + "a"] for k in keys),
            "changed_pass": sum(solved[k + "/0"] for k in keys),
            "both_pass": sum(paired[k[:-1] + "a"] and solved[k + "/0"] for k in keys),
        }
    return {"passed": paired, "interventions": interventions}
