"""Itemize only the settled V10 apps. Compare metered and conservative costs."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from aro.train.posttrain_campaign import h100_cost, to_micros
from tmp.sft10.train import contract, control

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIX = ROOT / "fastfix"


def apps():
    """Return app id, accounting phase and elapsed-time cost in millionths."""
    items = {}
    for folder in ("prod04", "fast01", "fast02"):
        for path in sorted((ROOT / folder / "attempts").glob("*/settlement.json")):
            r = contract.read_json(path)
            phase = (
                "before_stop"
                if folder == "prod04"
                else ("training" if r["mode"] == "train" else "pilot")
            )
            items[r["attempt"]] = (r["app_id"], phase, r["charged_microusd"])
    empty = contract.read_json(FIX / "preprobe.json")
    assert empty["functions"]["total"]["containers"]["total"] == 0
    items["image_setup"] = (empty["app_id"], "pilot", 0)
    for path in sorted(FIX.glob("replay*-settled.json")):
        data = contract.read_json(path)
        s = data["stats"]
        assert (
            data["teardown"] == []
            and s["functions"]["total"]["containers"]["total"] == 1
        )
        life = s["lifecycle"]
        assert life["state"] == "stopped"
        elapsed = (
            datetime.fromisoformat(life["stopped_at"])
            - datetime.fromisoformat(life["created_at"])
        ).total_seconds()
        # Price the entire app plus 32 seconds, and allow the additional 16 GiB of host memory.
        seconds = elapsed + 32
        cost = h100_cost(seconds, 1) + to_micros(16 * 0.00000222 * seconds) + 10000
        items[path.stem.split("-")[0]] = (s["app_id"], "pilot", cost)
    for p in sorted((HERE / "assessment").glob("*/bill.json")):
        r = contract.read_json(p)
        items[r["attempt"]] = (r["app_id"], "evaluation", r["charged_microusd"])
    assert len({v[0] for v in items.values()}) == len(items)
    return items


def summarize(items, raw):
    entries = {}
    phases = {}
    for attempt, (app, phase, cap) in items.items():
        rows = [x for x in raw if x["object_id"] == app]
        if phase == "evaluation":
            bill = contract.read_json(HERE / "assessment" / attempt / "bill.json")
            rows += [
                x
                for x in raw
                if x["object_id"] == bill["verifier_app"]
                and x["interval_start"].startswith(bill["verifier_hour"])
            ]
        usd = sum((Decimal(str(r["cost"])) for r in rows), Decimal(0))
        charged = max(usd, Decimal(cap) / 1_000_000)
        entries[attempt] = dict(
            app=app, phase=phase, metered=str(usd), conservative=str(charged), rows=rows
        )
        amounts = phases.setdefault(phase, [Decimal(0), Decimal(0)])
        amounts[0] += usd
        amounts[1] += charged
    for label, keys in (
        ("after_stop", ["pilot", "training", "evaluation"]),
        ("total", ["before_stop", "after_stop"]),
    ):
        phases[label] = [
            sum((phases[k][i] for k in keys if k in phases), Decimal(0))
            for i in range(2)
        ]
    return dict(
        attempts=entries,
        missing=[k for k, v in entries.items() if k != "image_setup" and not v["rows"]],
        phases={
            k: dict(metered=str(m), conservative=str(c)) for k, (m, c) in phases.items()
        },
    )


def bill_all():
    """Query Modal once, retaining itemized amounts only for this run."""
    now = datetime.now(UTC)
    raw = json.loads(
        control._cli(
            "billing",
            "report",
            "--start",
            "2026-12-28",
            "--end",
            (now.date() + timedelta(days=1)).isoformat(),
            "--resolution",
            "h",
            "--show-resources",
            "--json",
        )
    )
    result = summarize(apps(), raw)
    result["utc"] = now.isoformat()
    contract.write_once(HERE / f"v10-costs-{int(now.timestamp())}.json", result)
    return {k: v for k, v in result.items() if k != "attempts"}


if __name__ == "__main__":
    os.umask(0o077)
    print(json.dumps(bill_all(), indent=2))
