"""Independent, anonymous grading of complete open answers from matched CD2 generation archives."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import load_verified_tokenizer, sha256_file
from aro.train import posttrain_transfer as grading
from aro.train import posttrain_transfer_run as runner

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

type Record = dict[str, object]
type Ballot = Mapping[str, Record]
type Votes = Mapping[str, Ballot]
_ARMS = ("v5", "candidate")
_READERS = ("first", "second", "third")


def _read(path: Path) -> Record:
    return cast("Record", json.loads(path.read_bytes()))


def _vote(record: Record) -> str:
    value = record.get("verdict")
    evidence = record.get("evidence")
    if (
        not isinstance(value, str) or value not in {"pass", "fail", "uncertain"}
        or not isinstance(evidence, str) or not evidence.strip()
    ):
        raise ValueError("Expected an individual verdict with specific evidence")
    return value


def conflicts(keys: set[str], first: Ballot, second: Ballot) -> set[str]:
    """Require a second independent judgment on every deferred response."""
    if set(first) != keys or set(second) != keys:
        raise ValueError("Incomplete or extraneous independent judgments")
    result: set[str] = set()
    for key in keys:
        left, right = _vote(first[key]), _vote(second[key])
        if left == "uncertain" or left != right:
            result.add(key)
    return result


def adjudicate(keys: set[str], votes: Votes) -> dict[str, bool]:
    """Hold any uncertainty without two concordant definitive judgments."""
    if set(votes) != set(_READERS):
        raise ValueError("Missing independent ballots")
    first, second, third = (votes[name] for name in _READERS)
    if set(third) != conflicts(keys, first, second):
        raise ValueError("Missing or extraneous adjudication")
    result: dict[str, bool] = {}
    for key in sorted(keys):
        labels = [_vote(first[key]), _vote(second[key])]
        if key in third:
            labels.append(_vote(third[key]))
        if max(labels.count("pass"), labels.count("fail")) < 2:
            raise ValueError(f"Unresolved content judgment {key}")
        result[key] = labels.count("pass") >= 2
    return result


def blind_item(task: Record, transcript: Record) -> Record:
    """Reveal the actual prompt, earned observations, visible reply and grading criteria only."""
    turns = cast("list[Record]", transcript["turns"])
    if (
        transcript.get("state") != "blind" or transcript.get("case_id") != task.get("case_id")
        or not turns or turns[-1]["stop_reason"] != "im_end" or turns[-1]["tool_calls"]
    ):
        raise ValueError("Unverified request for a content judgment")
    steps = cast("list[Record]", task.get("steps", []))
    if len(steps) != len(turns) - 1:
        raise ValueError("Missing earned observation")
    history = [dict(visible=turn["content"], **step) for turn, step in zip(turns[:-1], steps, strict=True)]
    return {
        "prompt": task["messages"], "history": history, "response": turns[-1]["content"],
        "rubric": task["rubric"],
    }


@dataclass(frozen=True, slots=True)
class Archive:
    """One attempt and its exact, settled transcript file."""

    attempt: str
    checkpoint: str
    path: Path
    digest: str

    def read(self) -> Record:
        """Verify the file against the worker's paid result before grading."""
        if sha256_file(self.path) != self.digest:
            raise ValueError("Changed generation archive")
        return _read(self.path)


@dataclass(slots=True)
class Matched:
    """Replayed trajectories for the two checkpoints under one frozen protocol."""

    digest: str
    panel: dict[str, runner.Item]
    bodies: dict[str, Record]
    decisions: dict[str, dict[str, bool | None]]
    assignments: dict[str, dict[str, str]]
    items: dict[str, Record]

    @classmethod
    def load(cls, directory: Path, tok_sha: str, archives: Mapping[str, Archive], which: str) -> Matched:
        """Re-parse and rescore the original action IDs independently of the remote verdicts."""
        if (
            set(archives) != set(_ARMS) or len({a.checkpoint for a in archives.values()}) != 2
            or len({a.attempt for a in archives.values()}) != 2 or which not in {"transfer", "readiness"}
        ):
            raise ValueError("Expected a distinct pair on the same panel")
        tok = load_verified_tokenizer(directory / "tokenizer.json", expected_sha256=tok_sha)
        digest = runner.protocol_digest(directory)
        panel = runner.load_panel(directory, tok)
        tasks: dict[str, Record] = {}
        with (directory / "panel/tasks.jsonl").open("rb") as rows:
            for row in rows:
                task = cast("Record", json.loads(row))
                tasks[str(task["case_id"])] = task
        pair = cls(digest, panel, {}, {}, {}, {})
        for arm in _ARMS:
            archive = archives[arm]
            body = pair.bodies[arm] = archive.read()
            pair.decisions[arm] = runner.replay_results(
                tok, panel, body, digest=digest, checkpoint=archive.checkpoint, which=which,
            )
            pair.assignments[arm] = {}
            records = cast("dict[str, Record]", body["results"])
            for key, decision in pair.decisions[arm].items():
                if decision is None:
                    problem = blind_item(tasks[key.split("/")[0]], records[key])
                    ref = stable_json_sha256(problem)
                    pair.assignments[arm][key] = ref
                    # Identical visible responses to the exact same task get identical treatment.
                    if pair.items.setdefault(ref, problem) != problem:
                        raise ValueError("Content judgment collision")
        return pair

    def order(self, reader: str, conflict: set[str] | None = None) -> list[str]:
        """Randomize each reader's presentation independently, keeping the private join key out of view."""
        if reader not in _READERS or (reader == "third") != (conflict is not None):
            raise ValueError("Invalid judgment queue")
        keys = set(self.items) if conflict is None else conflict
        if not keys <= self.items.keys():
            raise ValueError("Unknown response in adjudication")
        return sorted(keys, key=lambda ref: stable_json_sha256(["cd2-blind-42", reader, self.digest, ref]))

    def finalize(self, votes: Votes) -> dict[str, Record]:
        """Resolve blind decisions exactly once and enforce coverage on both arms."""
        judgments = adjudicate(set(self.items), votes)
        return {
            arm: runner.finalize(
                self.panel, self.bodies[arm], self.decisions[arm],
                {key: judgments[ref] for key, ref in self.assignments[arm].items()},
            ) for arm in _ARMS
        }

    def comparison(self, results: Mapping[str, Record]) -> grading.TransferComparison:
        """Compare the two matched sets of paired transfer outcomes."""
        def scores(arm: str) -> grading.TransferScores:
            body = self.bodies[arm]
            if body["panel"] != "transfer":
                raise ValueError("Readiness cannot qualify a candidate")
            return grading.TransferScores(
                str(body["checkpoint_sha256"]), self.digest, cast("dict[str, bool]", results[arm]["passed"]),
            )
        return grading.compare_transfer(scores("candidate"), scores("v5"))

    def selection(self, votes: Votes, *, approval: str, dev: str, archives: Mapping[str, Archive]) -> Record:
        """Bind the actual paired estimate, uncertainty and individual evidence to one confirmation."""
        results = self.finalize(votes)
        comparison = self.comparison(results)
        if not comparison.eligible_on_transfer or comparison.needs_confirmation:
            raise ValueError("Transfer has not qualified a selection for locked confirmation")
        return {
            "schema": 1, "approval_sha256": approval, "dev_attempt": dev, "dev": True,
            "checkpoint_sha256": archives["candidate"].checkpoint, "incumbent_sha256": archives["v5"].checkpoint,
            "transfer": True, "uncertain": False, "protocol_sha256": self.digest,
            "attempts": {k: v.attempt for k, v in archives.items()},
            "generations_sha256": {k: v.digest for k, v in archives.items()},
            "outcome_sha256": stable_json_sha256(results), "comparison": asdict(comparison), "votes": votes,
        }
