"""Supplementary development-only diagnostics. Never changes scores."""

import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from aro.data.posttrain_chat_eval import make_chat_eval

D = Path(__file__).resolve().parent


def examine(path):
    rows = [
        json.loads(x)
        for x in (path / "dev_chat_transcripts.jsonl").read_bytes().splitlines()
    ]
    cells = defaultdict(Counter)
    twins = defaultdict(list)
    for row in rows:
        d = row["domain"]
        idx = int(row["case_id"].split("_")[-1])
        t = make_chat_eval(42, idx, split="dev", broad=d == "chat_broad")
        assert t.task_id == row["case_id"] and t.group_id == row["group_id"]
        k = t.private_key
        family = k["family"]
        answer = row["content"]
        lines = answer.splitlines()
        title = k["title"]
        headed = bool(title and lines and lines[0].strip() == title)
        if headed:
            lines = lines[1:]
        count = len(lines) == k["count"]

        def marker(i):
            if k["marker"] == "numbered":
                return f"{i}."
            if family == "status" and k["marker"] == "-":
                return "- "
            return k["marker"]

        layout = (
            (not title or headed)
            and count
            and all(
                line.strip().startswith(marker(i))
                and line.strip().removeprefix(marker(i)).strip()
                and (k["marker"] or not re.match(r"^([-*+•]|\d+\.)\s", line.strip()))
                for i, line in enumerate(lines, 1)
            )
            and row["stop_reason"] == "im_end"
        )
        for name in (d, d + "/" + family, d + "/" + k["variant"]):
            stat = cells[name]
            stat["total"] += 1
            stat["stopped"] += int(row["stop_reason"] == "im_end")
            stat["layout"] += int(layout)
            stat["passed"] += int(row["passed"])
            if title:
                stat["heading_required"] += 1
                stat["heading_exact"] += int(headed)
            if family == "status":
                stat["named_all_topics"] += int(
                    all(re.search(r"\b" + w + r"\b", answer, re.I) for w in k["items"])
                )
            if d == "chat_broad":
                stat["all_bindings_present"] += int(
                    all(
                        re.search(
                            r"\b"
                            + re.escape(w.lower()).replace(r":\ ", r"\s*:\s*")
                            + r"\b",
                            answer.lower(),
                        )
                        for w in k["items"]
                    )
                )
        twins[(d, t.group_id)].append(row)
    assert len(twins) == 128
    for (d, _), pair in twins.items():
        a, b = pair
        if d == "chat_broad":
            cells[d]["unchanged_answer"] += int(
                a["content"].strip().lower() == b["content"].strip().lower()
            )
        cells[d]["either_passed"] += int(a["passed"] or b["passed"])
        cells[d]["both_passed"] += int(a["passed"] and b["passed"])
    return cells


result = {
    name: examine(D / name)
    for name in (sys.argv[1:] or ["cap2-v5-d01", "cap2-v10-d01"])
}
print(json.dumps(result, indent=1))
if len(result) == 2:
    (D / "chat.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
