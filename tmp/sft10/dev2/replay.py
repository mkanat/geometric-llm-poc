"""Replay saved development evidence. No inference or network access."""

from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import asdict
import json, os, sys
from tmp.sft10.dev2 import paired as job
from aro.data.posttrain_chat_eval import verify_chat_eval
from aro.train.posttrain_eval import promotion_report, is_tools_chain_ok
from aro.train.posttrain_worker import _capability_diagnostics
from aro.data.scaling_corpus import sha256_file
from aro.data.benchmark_registry import stable_json_sha256

os.umask(0o077)
D = Path(__file__).resolve().parent
tok_path = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
tok, panel, ret = job.build_panel(tok_path, Path("tmp/sft_v8_data/public_base_eval"))
_, tasks, _, families = job.build_eval_panel_and_tasks(
    tok,
    panel_id="aro_eval_dev_42",
    panel_kind="dev",
    cases_per_domain=128,
    seed=42,
    max_new_tokens=1024,
    model_max_seq_len=2048,
    tokenizer_path=tok_path,
    grounded_cases=128,
)
cases = {c.case_id: c for c in panel.cases}


def load(name):
    base = D / name

    def read(stem):
        return json.loads((base / (stem + ".json")).read_bytes())

    dispatch = read("dispatch")
    assert dispatch == read("request")
    label = dispatch["label"]
    path, sha = job.MODELS[label]
    done = read("completion")
    assert done["checkpoint"] == dispatch["checkpoint_sha256"] == sha
    assert done["panel"] == panel.sha256() == job.PANEL_SHA
    assert (
        dispatch["protocol_sha256"]
        == job.PROTOCOL_SHA
        == stable_json_sha256(read("protocol"))
    )
    assert done["report"] == sha256_file(base / "assessment.json")
    assert done["completed_unix"] < dispatch["stop_deadline_unix"]
    telemetry = read("telemetry")
    assert telemetry["status"] == "complete" and telemetry["precision"] == "strict_fp32"
    assert telemetry["history"][-1]["details"]["assessment_sha256"] == done["report"]
    assert telemetry["history"][-2]["details"]["report_sha256"] == sha256_file(
        base / "reports" / f"{sha}.json"
    )
    assert done["request_file_sha256"] == sha256_file(base / "request.json")
    assert telemetry["probes"][sha] == done["probe"]
    req = read("assessment_request")
    assert stable_json_sha256(req) == telemetry["request_sha256"]
    assert req["request_sha256"] == stable_json_sha256(dispatch)
    assert req["approval_sha256"] == job.PROTOCOL_SHA
    assert req["parent_sha256"] == telemetry["checkpoint_sha256"] == sha
    assert req["eval_panel"] == "dev" and req["eval_max_new_tokens"] == 1024
    assert (
        req["eval_cases_per_domain"]
        == req["eval_grounded_cases"]
        == req["public_eval_max_examples"]
        == 128
    )
    assert req["sandbox_backend"] == "modal" and req["seed"] == 42
    assert done["probe"] == sha256_file(base / "probes" / (sha + ".json"))
    job.validate_probe(read("probes/" + sha), sha)
    result = read("assessment")
    assert result["checkpoint"] == path and result["report"] == read("reports/" + sha)
    rep = job.validate_report(
        result["report"], sha, panel, ret, base / "evidence" / job.RETENTION_DIR
    )
    assert rep.retention_sha256 == done["retention"]
    caps = result["capabilities"]
    assert caps == _capability_diagnostics(rep, families)
    chat = {r.case_id: r for r in rep.cases if r.domain.startswith("chat")}
    logs = [
        json.loads(row)
        for row in (base / "dev_chat_transcripts.jsonl").read_bytes().splitlines()
    ]
    assert {r["case_id"] for r in logs} == set(chat) and len(logs) == 256
    extras = Counter()
    for row in logs:
        cid = row["case_id"]
        score = chat[cid]
        assert all(
            row[k] == getattr(score, k)
            for k in ("passed", "failure_reason", "group_id", "output_tokens", "domain")
        )
        assert row["prompt"] == tok.decode(
            list(cases[cid].prompt_ids), skip_special_tokens=False
        )
        assert (row["stop_reason"] == "im_end") == score.valid_stop
        ok, err = verify_chat_eval(tasks[cid], row["content"])
        if score.valid_stop and score.failure_reason != "unexpected_tool_call":
            assert (ok, err) == (score.passed, score.failure_reason)
        k = tasks[cid].private_key
        if k["family"] == "status" and k["count"] == 2 and k["marker"] == "-":
            lines = row["content"].strip().splitlines()
            dash = [s for s in lines if s.startswith("- ")]
            extras["two_dash"] += 1
            extras["one_bullet"] += int(len(dash) == 1)
            extras["two_bullets"] += int(len(dash) == 2)
            extras["format"] += int(
                len(lines) == 3
                and lines[0].strip() == k["title"]
                and len(dash) == 2
                and row["stop_reason"] == "im_end"
            )
            extras["full"] += int(score.passed)
    data = dict(
        checkpoint=sha,
        completed=done,
        app=dispatch["app_id"],
        status_dashes=extras,
        duration=done["completed_unix"] - dispatch["dispatch_unix"],
        caps=caps,
        raw_bpb=rep.raw_bpb,
        public_macro=rep.public_macro,
        chat_digest=sha256_file(base / "dev_chat_transcripts.jsonl"),
        domain_metrics={k: asdict(v) for k, v in rep.domains.items()},
        chain=sum(is_tools_chain_ok(c) for c in rep.cases if c.domain == "tools"),
    )
    print(label, {d: v.passed for d, v in rep.domains.items()}, extras, flush=True)
    return rep, data


dirs = sys.argv[1:] or ["cap2-v5-d01", "cap2-v10-d01"]
rows = [load(name) for name in dirs]
if len(rows) == 1:
    sys.exit()
(a, va), (b, vb) = rows
assert a.checkpoint_sha256 == job.V5_SHA and b.checkpoint_sha256 == job.MODELS["v10"][1]
result = promotion_report(
    "sft", a, b, require_reference=False, n_resamples=10000, seed=42
)
assert (result.primary_delta.n_groups, result.primary_delta.n_cases) == (320, 352)


def cells(report):
    out = defaultdict(dict)
    for x in report.cases:
        extra = []
        if x.domain == "grounding":
            extra.append(
                "grounding_missing"
                if x.case_id.endswith("_missing")
                else "grounding_answerable"
            )
        for key in (x.domain, *extra, x.domain + "/" + families[x.case_id]):
            out[key][x.case_id] = x
    return out


left, right = cells(a), cells(b)
stats = {}
for key, l in left.items():
    r = right[key]
    assert l.keys() == r.keys()
    stats[key] = dict(
        n=len(l),
        v5=sum(x.passed for x in l.values()),
        v10=sum(x.passed for x in r.values()),
        wins=sum(not l[k].passed and r[k].passed for k in l),
        losses=sum(l[k].passed and not r[k].passed for k in l),
    )
    if "/" not in key:
        print(key, stats[key])
for label, score in (
    ("v5", result.primary_delta.parent_mean),
    ("v10", result.primary_delta.child_mean),
):
    expected = (
        sum(
            stats[k][label] / stats[k]["n"]
            for k in ("math", "tools", "grounding_answerable")
        )
        / 3
    )
    assert abs(score - expected) < 1e-12
for row in stats.values():
    assert row["v10"] - row["v5"] == row["wins"] - row["losses"]
print(result.primary_delta, result.reasons)
summary = dict(
    protocol=job.PROTOCOL_SHA,
    dev_only=True,
    v5=va,
    v10=vb,
    comparison=asdict(result),
    cells=stats,
)
(D / "comparison.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
