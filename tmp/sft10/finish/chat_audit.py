"""Independently rescore and characterize recorded development text for the V10 decision."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from aro.data.posttrain_tasks import verify_compositional_chat
from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.train.posttrain_worker import (
    _verify_chat_constraints,
    build_eval_panel_and_tasks,
    load_verified_tokenizer,
)
from tmp.sft10.eval import v10_dev as dev


def check():
    home = Path(__file__).resolve().parent
    run = home / "v10-dev01"
    tokenfile = Path("tmp/sft9/work/verified-corpus/tokenizer.json")
    assert sha256_file(tokenfile) == dev.TOK_SHA
    tok = load_verified_tokenizer(tokenfile)
    panel, tasks, _, rules = build_eval_panel_and_tasks(
        tok,
        panel_id="aro_eval_dev_42",
        panel_kind="dev",
        cases_per_domain=128,
        seed=42,
        max_new_tokens=1024,
        model_max_seq_len=2048,
        tokenizer_path=tokenfile,
        grounded_cases=128,
        require_locked_corpus=True,
    )
    assert panel.sha256() == dev.BASE_PANEL_SHA
    cases = {c.case_id: c for c in panel.cases if c.domain in ("chat", "chat_broad")}
    transcripts = run / "dev_chat_transcripts.jsonl"
    completed = dev.read_object(run / "completion.json")
    assert sha256_file(transcripts) == completed["chat_transcripts_sha256"]
    lines = [json.loads(x) for x in transcripts.read_bytes().splitlines()]
    reference = dev.read_object(
        Path("tmp/sft9/remote") / dev.V9_DIR / "reports" / f"{dev.V5_SHA}.json"
    )
    v5 = {r["case_id"]: r for r in reference["cases"]}
    assert len(lines) == len(cases) == 256 and {x["case_id"] for x in lines} == set(
        cases
    )
    headers = 0
    templates = set()
    bodies = Counter()
    shapes = Counter()
    broad = {}
    errors = Counter()
    for row in lines:
        i = row["case_id"]
        text = row["content"]
        assert row["prompt"] == tok.decode(
            list(cases[i].prompt_ids), skip_special_tokens=False
        )
        assert (
            row["stop_reason"] == "im_end" and row["raw_output"] == text + "<|im_end|>"
        )
        if row["domain"] == "chat":
            verdict = _verify_chat_constraints(text, *rules[i])
            tag = rules[i][0]
            templates.add(row["prompt"].replace(tag, "#TAG#"))
            head, *body = text.splitlines()
            headers += head == tag
            nonempty = tuple(x for x in body if x.strip())
            bodies[nonempty] += 1
            shapes[str(sum(x.startswith("- ") for x in body))] += 1
        else:
            task = tasks[i]
            verdict = verify_compositional_chat(task, text)
            c = task.private_key["constraints"]
            n = c.get("exact_lines")
            kind = str(c.get("list_kind", "other"))
            key = f"{kind}-{n}"
            counter = broad.setdefault(key, Counter())
            counter["cases"] += 1
            counter["v5"] += v5[i]["passed"]
            counter["v10"] += row["passed"]
            if not row["passed"]:
                errors[
                    f"{kind}-{n}-{len(text.splitlines())}-{row['failure_reason']}"
                ] += 1
        assert verdict == (row["passed"], row["failure_reason"])
    return dict(
        transcript_sha256=sha256_file(transcripts),
        verified=len(cases),
        correct_headers=headers,
        template_count=len(templates),
        bullet_counts=dict(shapes),
        distinct_bodies=len(bodies),
        most_frequent_count=bodies.most_common(1)[0][1],
        broad=broad,
        errors=errors,
    )


if __name__ == "__main__":
    os.umask(0o077)
    out = check()
    print(json.dumps(out, indent=2))
    atomic_write_json(Path(__file__).resolve().parent / "verified-chat.json", out)
