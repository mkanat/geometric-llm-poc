"""Check identical prompts and stable retention against the historical panel offline."""

import sys, json, os
from pathlib import Path
from collections import Counter
from aro.train.posttrain_worker import (
    build_eval_panel_and_tasks,
    load_verified_tokenizer,
)
from aro.data.benchmark_registry import stable_json_sha256

D = Path(__file__).resolve().parent
os.umask(0o077)
q = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
tok = load_verified_tokenizer(q)
p, t, _, families = build_eval_panel_and_tasks(
    tok,
    panel_id="aro_eval_dev_42",
    panel_kind="dev",
    cases_per_domain=128,
    seed=42,
    max_new_tokens=1024,
    model_max_seq_len=2048,
    tokenizer_path=q,
    grounded_cases=128,
)


def ids(case):
    return stable_json_sha256(
        [
            case.domain,
            case.prompt_ids,
            case.max_new_tokens,
            case.stop_token_ids,
            case.chosen_ids,
            case.rejected_ids,
            case.max_turns,
        ]
    )


if p.verifier_version == "v1":
    assert p.sha256().startswith("15ded07969ab")
    old = {ids(c): c.case_id for c in p.cases}
    (D / "old-prompt-hashes.json").write_text(json.dumps(old, sort_keys=True))
    sys.exit()
assert p.sha256().startswith("cd4375992a62")
old = json.loads((D / "old-prompt-hashes.json").read_bytes())
out = {}
for name in sys.argv[1:]:
    label = name.split("-")[1]
    before = (
        Path("tmp/sft9/remote/posttrain/aro717-cd2-v9/attempts/trial-dev01")
        if label == "v5"
        else D.parent / "finish/v10-dev01"
    )
    new = json.loads((D / name / "assessment.json").read_bytes())["report"]
    prior = json.loads(
        (before / "reports" / (new["checkpoint_sha256"] + ".json")).read_bytes()
    )
    assert prior["panel_sha256"].startswith("5bd79cb2faf2")
    equal = {
        field: new[field] == prior[field]
        for field in [
            "public_macro",
            "raw_bpb",
            "raw_window_nll_sums",
            "long_window_nll_sums",
        ]
    }
    old_results = {r["case_id"]: r for r in prior["cases"]}
    now = {r["case_id"]: r for r in new["cases"]}
    shared = {}
    for c in p.cases:
        if ids(c) in old:
            a, b = old_results[old[ids(c)]], now[c.case_id]
            counts = shared.setdefault(c.domain, Counter())
            counts["same_prompt"] += 1
            counts["same_output_length"] += int(
                a["output_tokens"] == b["output_tokens"]
            )
            counts["same_verdict"] += int(a["passed"] == b["passed"])
    buckets = {}
    for c in p.cases:
        if c.domain == "math":
            k = (
                "historical"
                if families[c.case_id]
                in ("multiply_subtract", "linear", "fraction_sum")
                else "new"
            )
        elif c.domain == "tools":
            k = str(c.max_turns - 1) + " calls"
        elif c.domain in ("python_tool", "grounding"):
            k = str(t[c.case_id].private_key["variant"])
        else:
            continue
        row = now[c.case_id]
        counts = buckets.setdefault(c.domain + "/" + k, Counter())
        counts["cases"] += 1
        counts["passed"] += int(row["passed"])
        counts["stops"] += int(row["valid_stop"])
    out[label] = dict(shared=shared, retention_equal=equal, buckets=buckets)
    print(label, shared, equal, buckets)
if len(out) == 2:
    (D / "bridge.json").write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
