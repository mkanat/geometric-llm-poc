"""Loose diagnostic only. Check co-occurrence of each required owner and item."""

from pathlib import Path
import json, re
from collections import Counter
from aro.data.posttrain_chat_eval import make_chat_eval, _TOPICS, _NAMES

terms = set(_NAMES["dev"].lower().split()).union(
    *(s.split() for _, s in _TOPICS["dev"])
)

root = Path(__file__).resolve().parent
results = {}
for label in ["v5", "v10"]:
    counter = Counter()
    for row in map(
        json.loads,
        (root / f"cap2-{label}-d01/dev_chat_transcripts.jsonl")
        .read_bytes()
        .splitlines(),
    ):
        if row["domain"] != "chat_broad":
            continue
        key = make_chat_eval(
            42, int(row["case_id"].split("_")[-1]), split="dev", broad=True
        ).private_key
        pairs = [set(item.lower().split(": ")) for item in key["items"]]
        lines = [
            set(re.findall(r"[a-z]+", line.lower()))
            for line in row["content"].splitlines()
        ]
        covered = [any(pair <= line for line in lines) for pair in pairs]
        unheaded = row["content"].splitlines()
        if unheaded and key["title"] and unheaded[0].strip() == key["title"]:
            unheaded = unheaded[1:]
        observed = [
            set(re.findall(r"[a-z]+", line.lower())) & terms
            for line in unheaded
            if line.strip()
        ]
        counter["one_pair_each_in_order"] += int(observed == pairs)
        counter["cases"] += 1
        counter["all_together"] += int(all(covered))
        counter["some_together"] += int(any(covered))
        counter["all_words_anywhere"] += int(set.union(*pairs) <= set().union(*lines))
        if all(covered):
            counter[key["family"]] += 1
    results[label] = counter
print(results)
(root / "bindings.json").write_text(
    json.dumps(results, sort_keys=True, indent=2) + "\n"
)
