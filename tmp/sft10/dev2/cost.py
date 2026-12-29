"""Read the dev app and isolated verifier charges, including trailing usage."""

import os, sys, time, subprocess, json
from datetime import datetime, UTC, timedelta
from decimal import Decimal
from pathlib import Path
from aro.train.posttrain_campaign import h100_cost
from aro.train.posttrain_worker import SANDBOX_USD_PER_HOUR
from aro.train.posttrain_sandbox import SANDBOX_OUTER_TTL_SECONDS

os.umask(0o077)
D = Path(__file__).resolve().parent


def get(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", *args, "--json"], timeout=90
        )
    )


def read(key):
    return json.loads((D / key).read_bytes())


def report(app, begin):
    return get(
        "app",
        "stats",
        app,
        "--since",
        begin.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "--until",
        (now + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


names = sys.argv[1:] or ["cap2-v5-d01", "cap2-v10-d01"]
req = [read(k + "/dispatch.json") for k in names]
apps = set(x["app_id"] for x in req)
now = datetime.now(UTC)
begin = datetime.fromtimestamp(min(x["dispatch_unix"] for x in req) - 120, UTC)
verifier = "ap-XYF5XOULxsCZA97bXfvZ80"
active = get("container", "list")
stats = {app: report(app, begin) for app in apps}
earliest = min(
    datetime.fromisoformat(s["lifecycle"]["created_at"]) for s in stats.values()
)
earliest = earliest.astimezone(UTC)
hour = earliest.replace(minute=0, second=0, microsecond=0)
ver = report(verifier, earliest - timedelta(seconds=2))["sandboxes"]
whole = report(verifier, hour)["sandboxes"]
print(
    "active count",
    len(active),
    "states",
    [s["lifecycle"]["state"] for s in stats.values()],
    "verifiers",
    ver,
    whole,
    flush=True,
)
if active or any(s["lifecycle"]["state"] != "stopped" for s in stats.values()):
    sys.exit()
assert not ver["live"] and ver == whole
calls = sum(
    read(k + "/completion.json")["sandbox_calls"]
    for k in names
    if (D / k / "completion.json").exists()
)
assert ver["total"] >= calls
elapsed = sum(
    (
        datetime.fromisoformat(s["lifecycle"]["stopped_at"])
        - datetime.fromisoformat(s["lifecycle"]["created_at"])
    ).total_seconds()
    for s in stats.values()
)
rows = get(
    "billing",
    "report",
    "--start",
    hour.date().isoformat(),
    "--end",
    (now.date() + timedelta(days=1)).isoformat(),
    "--resolution",
    "h",
    "--show-resources",
)
rows = [
    r
    for r in rows
    if r["object_id"] in apps
    or (
        r["object_id"] == verifier
        and datetime.fromisoformat(r["interval_start"]).replace(tzinfo=UTC) >= hour
    )
]
metered = {
    app: float(sum(Decimal(str(r["cost"])) for r in rows if r["object_id"] == app))
    for app in apps | {verifier}
}
result = dict(
    as_of=now.isoformat(),
    metered=metered,
    total=sum(metered.values()),
    verifiers=ver,
    calls=calls,
    elapsed=elapsed,
    conservative=max(sum(metered[a] for a in apps), h100_cost(elapsed, 1) / 1e6)
    + max(
        metered[verifier],
        ver["total"] * SANDBOX_OUTER_TTL_SECONDS * SANDBOX_USD_PER_HOUR / 3600,
    ),
)
print(result)
(D / ("cost-" + str(int(time.time())) + ".json")).write_text(
    json.dumps(dict(result, rows=rows, stats=stats), indent=2) + "\n"
)
