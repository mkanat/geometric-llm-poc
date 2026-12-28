"""Independently total a chain of settled V10 segments from per-step evidence."""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from pathlib import Path

from aro.data.benchmark_registry import stable_json_sha256
from aro.data.scaling_corpus import sha256_file
from tmp.sft10.train import contract, control, receipts

os.umask(0o077)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = ROOT / "fast02"
PLAN_SHA = "b14f5aa7ff53ce4566d4f46974537fbf03a3056302c62f2e5507f6ddae87ab12"


def audit(state=STATE):
    plan = contract.read_json(state / "plan.json", expected_sha256=PLAN_SHA)
    contract.verify_plan(plan)
    exp = plan["exposure"]
    gates = contract.read_json(ROOT / "boundary/final04/packed_gate.json")
    assert (
        gates["packed_gate_status"] == "clean" and gates["packed_schedule_matches_sql"]
    )
    assert gates["manifest_sha256"] == exp["manifest_sha256"]
    assert (
        gates["scored_tokens"] == exp["scored_tokens"] == 109730015
        and exp["total_steps"] == 4260
    )
    prior = contract.read_json(
        HERE / "audit-003120.json",
        expected_sha256="0e2f664e51ddf2f7772774627312917c9d6c82f78865e50c90a02ee7eb9e91f0",
    )
    cursor = plan["continuation"]
    progress = cursor["step"]
    assert progress == prior["steps"] and not prior["pending"]
    source_path = ROOT / "prod04" / "attempts" / cursor["attempt"]
    source = contract.read_json(
        source_path / "recovery.json", expected_sha256=cursor["sha256"]
    )
    source_ptr = contract.read_json(
        source_path / "latest_boundary.json", expected_sha256=cursor["pointer_sha256"]
    )
    assert (
        source_ptr == source["pointer"]
        and source_ptr["resume_sha256"] == cursor["resume_sha256"]
    )
    assert source_ptr["snapshot"]["input_sha256"] == exp["manifest_sha256"]
    counts = source_ptr["snapshot"]["sft_counters"]
    cumulative = Counter({d: counts[d + "_tokens"] for d in exp["domain_order"]})
    losses = Counter({d: counts[d + "_nll_sum"] for d in exp["domain_order"]})
    assert cumulative.total() == prior["scored"] == cursor["scored_tokens"]
    assert math.isclose(
        losses.total() / cumulative.total(), prior["nll"], rel_tol=1e-10
    )
    maxgrad, maxsim, clipped = prior["maxgrad"], prior["maxsim"], prior["clipped"]
    intervals, samples, probes = prior["intervals"], prior["samples"], prior["probes"]
    lost, lost_tokens = prior["discarded_steps"], prior["discarded_tokens"]
    stages = list(prior["segments"])
    warnings = Counter(prior["warnings"])
    qual = receipts.verified_pilot(plan)
    published = None
    spent = remaining = reported = 0
    replay = []
    trace = hashlib.sha256()
    for stage in stages:
        folder = ROOT / "prod04" / "attempts" / stage["attempt"]
        rows = receipts.step_rows(folder / "telemetry.jsonl", tolerate_torn_tail=True)
        for row in rows:
            if row["step"] <= stage["end"]:
                trace.update(bytes.fromhex(receipts.step_sha256(row)))
    assert trace.hexdigest() == prior["trace_sha"]
    history = sorted(control.history(state), key=lambda row: row[0]["created_unix"])
    for q, settled in history:
        receipts.verify_request(q, plan, PLAN_SHA)
        name = q["attempt"]
        loc = state / "attempts" / name
        if settled is None:
            remaining += q["authorized_microusd"]
            continue
        status = settled["status"]
        assert (
            q["authorized_microusd"]
            >= settled["charged_microusd"]
            >= settled["observed_provider_microusd"]
        )
        spent += settled["charged_microusd"]
        reported += settled["observed_provider_microusd"]
        pr = settled["provider_evidence_sha256"]
        evidence = contract.read_json(loc / f"provider-{pr}.json")
        assert pr == stable_json_sha256(evidence) and evidence["teardown"] == []
        assert evidence["stats"]["app_id"] == settled["app_id"]
        if status == "published":
            published = sha256_file(loc / "publication.json")
            assert published == settled["publication_sha256"]
            continue
        if status == "qualified":
            assert q["publication_sha256"] == published
            qual = contract.read_json(
                loc / "qualification.json",
                expected_sha256=settled["qualification_sha256"],
            )
            assert qual["qualified"] and qual["plan_file_sha256"] == PLAN_SHA
            replay = qual["first_four_updates"]
            continue
        if status not in ("partial", "interrupted", "complete"):
            continue
        assert (
            q["mode"] == "train"
            and q["timeout_seconds"] <= 1800
            and q["start_step"] == progress
        )
        assert (
            q["publication_sha256"] == published
            and q["qualification"]["attempt"] == qual["attempt"]
        )
        assert q["resume"] == cursor
        final = status == "complete"
        if final:
            done = contract.read_json(
                loc / "completion.json", expected_sha256=settled["completion_sha256"]
            )
            ptr = contract.read_json(loc / "latest_boundary.json")
        else:
            cursor = settled["recovery"]
            info = contract.read_json(
                loc / "recovery.json", expected_sha256=cursor["sha256"]
            )
            ptr = info["pointer"]
            lost += cursor["observed_discarded_steps"]
            lost_tokens += cursor["observed_discarded_scored_tokens"]
        end = ptr["snapshot"]["step"]
        b = receipts.validate_boundary(
            loc,
            plan,
            q,
            end,
            resume_sha256=ptr["resume_sha256"],
            infer_sha256=ptr["infer_sha256"],
            final=final,
            require_latest=final,
        )
        assert ptr == b.pointer
        if final:
            assert done == receipts.completion(plan, q, b)
        rows = receipts.step_rows(loc / "telemetry.jsonl", tolerate_torn_tail=not final)
        committed = [r for r in rows if r["step"] <= end]
        assert [r["step"] for r in committed] == list(range(progress + 1, end + 1))
        if q["resume"] == contract.SOURCE:
            throughput = contract.read_json(loc / "throughput.json")
            assert throughput == receipts.throughput_record(
                qual, committed[:4], throughput["rank_seconds"]
            )
        receipts.assert_replay(committed, [r for r in replay if r["step"] <= end])
        replay = receipts.replay_reference(
            qual["first_four_updates"], [] if final else info["discarded_updates"], end
        )
        seg = ptr["snapshot"]["sft_segment_id"]
        log = contract.read_json(
            loc / "milestones" / f"{end:06d}_{seg}.json",
            expected_sha256=b.milestone_sha256,
        )
        for row in committed:
            trace.update(bytes.fromhex(receipts.step_sha256(row)))
            m = row["metrics"]
            for d in exp["domain_order"]:
                cumulative[d] += m[d + "_tokens"]
                losses[d] += m[d + "_nll_sum"]
            assert cumulative.total() == row["scored_tokens"]
            assert row["consumed_tokens"] == row["step"] * 65536
            clipped += int(m["clip_coefficient"] < 1.0)
            maxgrad = max(maxgrad, row["grad_norm"])
        for d in exp["domain_order"]:
            assert cumulative[d] == log["cumulative"][d + "_tokens"]
            assert math.isclose(
                losses[d], log["cumulative"][d + "_nll_sum"], rel_tol=2e-6, abs_tol=1e-5
            )
        assert clipped == log["cumulative"]["clips"]
        intervals += len(log["intervals"])
        samples += len(log["sampled_updates"])
        for r in log["probe_reports"]:
            report = contract.read_json(
                loc / "probes" / seg / r["path"], expected_sha256=r["sha256"]
            )
            assert report["sim"]["max_error"] <= 1e-4
            maxsim = max(maxsim, report["sim"]["max_error"])
            warnings.update(r["warnings"])
            probes += 1
        stages.append(
            dict(
                attempt=name,
                start=progress,
                end=end,
                app=settled["app_id"],
                scored_total=int(cumulative.total()),
                nll_total=losses.total() / cumulative.total(),
                final_lr=committed[-1]["lr"],
                last_trajectory_sha256=b.audit_sha256,
                checkpoint=ptr["infer_sha256"],
                resume=ptr["resume_sha256"],
                charge=settled["charged_microusd"] / 1e6,
                elapsed=settled["app_elapsed_seconds"],
            )
        )
        progress = end
    if progress == exp["total_steps"]:
        assert not replay and not remaining and final
        assert cumulative == Counter(exp["domain_scored_tokens"])
        assert cumulative.total() == exp["scored_tokens"]
    return dict(
        steps=progress,
        total=exp["total_steps"],
        positions=progress * 65536,
        scored=int(cumulative.total()),
        nll=losses.total() / cumulative.total() if progress else None,
        clipped=clipped,
        maxgrad=maxgrad,
        probes=probes,
        maxsim=maxsim,
        intervals=intervals,
        samples=samples,
        warnings=warnings,
        discarded_steps=lost,
        discarded_tokens=lost_tokens,
        trace_sha=trace.hexdigest(),
        pending_replay=len(replay),
        domains={
            d: dict(
                scored=int(cumulative[d]),
                nll=losses[d] / cumulative[d] if cumulative[d] else None,
            )
            for d in exp["domain_order"]
        },
        original_bound=prior["charged"],
        charged=spent / 1e6,
        reported=reported / 1e6,
        pending=remaining / 1e6,
        segments=stages,
    )


if __name__ == "__main__":
    result = audit()
    print({k: v for k, v in result.items() if k not in ("segments", "domains")})
    if result["segments"]:
        print(result["segments"][-1])
        path = HERE / f"audit-{result['steps']:06d}.json"
        if result["steps"] > contract.SOURCE["step"] and not result["pending"]:
            contract.write_once(path, result)
