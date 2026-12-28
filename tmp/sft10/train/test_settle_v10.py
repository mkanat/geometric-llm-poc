"""Settlement tests for bounded repeated SFT dispatches using inert local bytes."""
from __future__ import annotations

import errno
from dataclasses import asdict
from pathlib import Path

import pytest

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from tmp.sft10.train import contract, control, receipts, worker
from tmp.sft10.train.test_v10_controls import (
    _FixtureVolume,
    _interrupted_fixture,
    _request,
)


def fixture_return(tmp_path, monkeypatch):
    mount, state, remote, local, plan, request = _interrupted_fixture(
        tmp_path, monkeypatch, terminal=True
    )
    files = (remote / "resume_step_000012.pt", remote / "checkpoint_step_000012.pt")
    boundary = receipts.validate_boundary(
        remote,
        plan,
        request,
        12,
        resume_sha256=sha256_file(files[0]),
        infer_sha256=sha256_file(files[1]),
        final=True,
        require_latest=True,
    )
    status = dict(
        steps_completed=12,
        attempt=request["attempt"],
        request_sha256=stable_json_sha256(request),
        lineage_sha256=plan["lineage_sha256"],
        final_infer_sha256=sha256_file(files[1]),
        checkpoint_sizes={p.name: p.stat().st_size for p in files},
        boundary=asdict(boundary),
    )
    evidence = _FixtureVolume(mount)
    evidence.sizes = dict(status["checkpoint_sizes"])

    def reject_stream(name):
        raise AssertionError(f"Unexpected host read of {name}")

    evidence.hash = reject_stream
    return state, remote, local, plan, request, status, evidence


@pytest.mark.parametrize("corruption", ["none", "size", "milestone", "receipt"])
def test_verified_return_and_durable_listing(tmp_path: Path, monkeypatch, corruption):
    state, remote, local, plan, request, status, evidence = fixture_return(
        tmp_path, monkeypatch
    )
    if corruption == "size":
        evidence.sizes["resume_step_000012.pt"] += 1
    if corruption == "milestone":
        status["boundary"]["milestone_sha256"] = "a" * 64
    atomic_write_json(remote / "worker_result.json", status)
    if corruption == "receipt":
        status["steps_completed"] = 11
    atomic_write_json(local / "returned.json", status)
    if corruption == "none":
        outcome = control._settle_artifacts(state, local, plan, request, evidence)
        assert outcome["status"] == "complete"
        assert not outcome["recovered_final"]
    else:
        with pytest.raises(ValueError, match="differs|disagrees"):
            control._settle_artifacts(state, local, plan, request, evidence)


@pytest.mark.parametrize(
    "name,code,retryable",
    [
        ("OSError", errno.ESTALE, True),
        ("ConnectionResetError", errno.ECONNRESET, True),
        ("ValueError", None, False),
        ("FloatingPointError", errno.EINTR, False),
        ("OSError", errno.EACCES, False),
    ],
)
def test_retry_only_proven_transient_errors(
    tmp_path: Path, monkeypatch, name, code, retryable
):
    mount, state, remote, local, plan, request = _interrupted_fixture(
        tmp_path, monkeypatch, terminal=False
    )
    marker = dict(
        schema=contract.SCHEMA,
        rank=0,
        request_sha256=stable_json_sha256(request),
        attempt=request["attempt"],
        type=name,
        errno=code,
    )
    atomic_write_json(remote / "failure_rank_0.json", marker)
    outcome = control._settle_artifacts(
        state, local, plan, request, _FixtureVolume(mount)
    )
    assert (outcome["status"] == "interrupted") == retryable
    if retryable:
        assert outcome["recovery"]["step"] == 6
    else:
        assert outcome["status"] == "failed_validation"


def test_resumed_short_segment_preserves_older_replay(tmp_path: Path, monkeypatch):
    mount, state, remote, local, plan, request = _interrupted_fixture(
        tmp_path, monkeypatch, terminal=False
    )
    evidence = _FixtureVolume(mount)
    prior = receipts.step_rows(remote / "telemetry.jsonl")
    ref = receipts.replay_rows(prior, 4, 8)
    ref.append(dict(step=9, sha256="c" * 64))
    boundary = receipts.validate_boundary(
        remote,
        plan,
        request,
        6,
        resume_sha256=sha256_file(remote / "resume_step_000006.pt"),
        infer_sha256=sha256_file(remote / "checkpoint_step_000006.pt"),
        final=False,
    )
    prefix = contract.attempt_relpath(request["attempt"])
    conflict = [*ref[:-2], dict(step=8, sha256="a" * 64)]
    with pytest.raises(ValueError, match="differs"):
        control._publish_recovery(
            evidence, local, prefix, request, plan, boundary, prior, conflict
        )
    result = control._publish_recovery(
        evidence, local, prefix, request, plan, boundary, prior, ref
    )
    assert result["observed_discarded_steps"] == 2
    assert result["observed_discarded_scored_tokens"] == 16
    assert result["pending_replay_steps"] == 3
    restart = _request(plan, "v10-second", start=6)
    restart["resume"] = result
    with worker.recovery(mount, plan, restart, primary=True) as (_, _, tail):
        assert tail == ref[2:]
