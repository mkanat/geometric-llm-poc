"""Budget the single final development call and read itemized evidence across UTC days."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal

from aro.data.scaling_corpus import sha256_file
from aro.train.posttrain_campaign import h100_cost, to_micros
from aro.train.posttrain_sandbox import SANDBOX_OUTER_TTL_SECONDS
from aro.train.posttrain_worker import SANDBOX_USD_PER_HOUR
from tmp.sft10.finish.audit import HERE, ROOT, STATE, audit
from tmp.sft10.train import contract, control

EVAL_SHA = "b957dcf0ff75a50c7b3ccbda1d15d1edcfefed247dbc5bf1efb066e2c6cb8cfe"
EVAL = ROOT / "eval"
RESERVE = 2_550_000


def budget():
    assert sha256_file(EVAL / "v10_dev.py") == EVAL_SHA
    # One remote function and at most two 30 s verifier containers per logical call.
    from tmp.sft10.eval.v10_dev import MAX_PROVIDER_SECONDS

    assert MAX_PROVIDER_SECONDS == 900
    gpu = h100_cost(MAX_PROVIDER_SECONDS + 90, 1)
    cpu = to_micros(642 * 2 * SANDBOX_OUTER_TTL_SECONDS * SANDBOX_USD_PER_HOUR / 3600)
    return dict(
        evaluator=EVAL_SHA,
        worker_limit_seconds=MAX_PROVIDER_SECONDS,
        gpu_microusd=gpu,
        verifiers_microusd=cpu,
        reserved_microusd=math.ceil(1.2 * (gpu + cpu)),
    )


def prior_evals():
    return [p for p in sorted((HERE / "assessment").glob("*/budget.json"))]


def authorize(attempt):
    assert attempt.startswith("v10-dev") and attempt[7:].isdigit()
    current = audit()
    assert current["steps"] == 4260 and current["pending"] == 0
    assert current["charged"] <= 8.1
    training_charge = sum(
        s["charged_microusd"] for q, s in control.history(STATE) if q["mode"] == "train"
    )
    assert training_charge <= 8_000_000
    charge = 0
    for path in prior_evals():
        settled = contract.read_json(path.parent / "bill.json")
        charge += settled["charged_microusd"]
    amount = budget()
    assert charge + amount["reserved_microusd"] <= RESERVE
    assert time.time() + amount["worker_limit_seconds"] + 90 < contract.DEADLINE
    assert not (EVAL / "dispatches" / attempt).exists()
    final = current["segments"][-1]["attempt"]
    done = contract.read_json(STATE / "attempts" / final / "settlement.json")
    assert (
        done["status"] == "complete"
        and done["checkpoint_sha256"] == current["segments"][-1]["checkpoint"]
    )
    record = dict(
        amount,
        training_attempt=final,
        eval_attempt=attempt,
        prior_assessment_charged=charge,
        checkpoint_sha256=done["checkpoint_sha256"],
        training_receipt_sha256=done["completion_sha256"],
        created_unix=time.time(),
    )
    folder = HERE / "assessment" / attempt
    folder.mkdir(parents=True, exist_ok=False)
    contract.write_once(folder / "budget.json", record)
    return record


def obs(app, start, until):
    # The provider can attribute trailing charges after app teardown.
    rows = control._bill(app, start - 120, until)
    total = sum((Decimal(str(x["cost"])) for x in rows), Decimal("0"))
    return rows, int((total * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


def settle_eval(attempt):
    from tmp.sft10.eval.v10_dev import validate_request

    r = contract.read_json(EVAL / "dispatches" / attempt / "request.json")
    validate_request(r)
    home = HERE / "assessment" / attempt
    expected = contract.read_json(home / "budget.json")
    assert r["evaluator_sha256"] == EVAL_SHA and all(
        r[k] == expected[k]
        for k in (
            "training_attempt",
            "eval_attempt",
            "checkpoint_sha256",
            "training_receipt_sha256",
        )
    )
    assert r["dispatch_unix"] >= expected["created_unix"]
    now = time.time() + 2
    app = r["app_id"]
    teardown = json.loads(control._cli("container", "list", "--json"))
    assert not teardown
    stats = json.loads(
        control._cli(
            "app",
            "stats",
            app,
            "--since",
            control._utc_arg(expected["created_unix"] - 120),
            "--until",
            control._utc_arg(now),
            "--json",
        )
    )
    assert stats["app_id"] == app and stats["deployment_count"] in (None, 0)
    life = stats["lifecycle"]
    assert (
        life["state"] == "stopped"
        and life["stopped_at"]
        and life["deployed_at"] is None
    )
    assert stats["sandboxes"]["live"] == 0
    t0 = datetime.fromisoformat(life["created_at"]).timestamp()
    t1 = datetime.fromisoformat(life["stopped_at"]).timestamp()
    assert t0 >= expected["created_unix"] - 2 and t1 >= t0
    qty = stats["functions"]["total"]["containers"]["total"]
    assert 0 <= stats["functions"]["total"]["calls"]["total"] <= 1
    elapsed = t1 - t0
    rows, metered = obs(app, t0, now)
    result = EVAL / "dispatches" / attempt / "result.json"
    rr = contract.read_json(result) if result.is_file() else {}
    workers = max(stats["sandboxes"]["total"], rr.get("sandbox_calls", 0))
    cpu = to_micros(
        max(
            workers * SANDBOX_OUTER_TTL_SECONDS * SANDBOX_USD_PER_HOUR / 3600,
            rr.get("sandbox_estimated_usd", 0),
        )
    )
    bound = h100_cost(elapsed + 32, 1) * max(1, qty) + cpu
    charge = max(bound, metered)
    evidence = dict(stats=stats, billing=rows, teardown=teardown)
    from aro.data.benchmark_registry import stable_json_sha256

    sha = stable_json_sha256(evidence)
    contract.write_once(home / f"provider-{sha}.json", evidence)
    summary = dict(
        app_id=app,
        attempt=attempt,
        sandbox_count=workers,
        app_elapsed_seconds=elapsed,
        allocations=qty,
        observed_provider_microusd=metered,
        charged_microusd=charge,
        provider_sha256=sha,
    )
    contract.write_once(home / "bill.json", summary)
    assert charge <= expected["reserved_microusd"]
    return summary


def bill_all():
    entries = {}
    for q, s in control.history(STATE):
        if s is not None:
            entries[s["app_id"]] = (
                q["attempt"],
                q["created_unix"],
                s["charged_microusd"],
            )
    for f in prior_evals():
        if (f.parent / "bill.json").exists():
            r = contract.read_json(f.parent / "bill.json")
            entries[r["app_id"]] = (
                r["attempt"],
                contract.read_json(f)["created_unix"],
                r["charged_microusd"],
            )
    since = min(x[1] for x in entries.values()) - 120
    end = time.time() + 2
    day0 = datetime.fromtimestamp(since, UTC).date()
    day1 = datetime.fromtimestamp(end, UTC).date() + control.timedelta(days=1)
    raw = json.loads(
        control._cli(
            "billing",
            "report",
            "--start",
            day0.isoformat(),
            "--end",
            day1.isoformat(),
            "--resolution",
            "h",
            "--show-resources",
            "--json",
        )
    )
    actual = {}
    for app, (attempt, start, bound) in entries.items():
        rows = [r for r in raw if r["object_id"] == app]
        total = sum((Decimal(str(r["cost"])) for r in rows), Decimal("0"))
        actual[attempt] = dict(
            app=app, reported=str(total), controller=bound / 1e6, rows=rows
        )
    complete = all(
        any(x["resource"] == "H100" for x in r["rows"])
        for at, r in actual.items()
        if "publish" not in at
    )
    report = dict(
        utc=time.time(),
        attempts=actual,
        reported=str(sum(Decimal(x["reported"]) for x in actual.values())),
        controller=sum(v[2] for v in entries.values()) / 1e6,
        all_gpu_apps_listed=complete,
        above_bound=[
            k
            for k, v in actual.items()
            if Decimal(v["reported"]) > Decimal(str(v["controller"]))
        ],
    )
    contract.write_once(HERE / f"metered-{int(report['utc'])}.json", report)
    return {k: v for k, v in report.items() if k != "attempts"}


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["budget", "reserve", "settle", "all"])
    p.add_argument("--attempt", default="v10-dev01")
    arg = p.parse_args()
    result = {
        "budget": budget,
        "reserve": lambda: authorize(arg.attempt),
        "settle": lambda: settle_eval(arg.attempt),
        "all": bill_all,
    }[arg.mode]()
    print(json.dumps(result, indent=2, sort_keys=True))
