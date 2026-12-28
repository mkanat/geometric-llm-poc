"""Reconcile the stored identities and measure ordered candidate overlap."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from typing import TYPE_CHECKING

from tmp.sft10.source.import_records import DATABASE
from tmp.sft10.source.packed import RELEASES

if TYPE_CHECKING:
    from pathlib import Path

EXPECTED = {
    "v9": (1, 176_870, 16_777_414),
    "v8": (176_871, 1_018_875, 100_701_828),
    "v5": (1_018_876, 1_792_503, 100_701_602),
}


def summarize(database: Path) -> dict:  # noqa: PLR0914
    """Read back and validate all stored records, then summarize duplicate exposure."""
    seen_wires: set[bytes] = set()
    seen_prompts: set[bytes] = set()
    all_versions = {}

    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        if db.execute("SELECT count(*) FROM records").fetchone() != (EXPECTED["v5"][1],):
            raise ValueError("Unexpected candidate count")
        for version, (first, last, expected_scored) in EXPECTED.items():
            by_source = defaultdict(Counter)
            by_domain = defaultdict(Counter)
            totals: Counter = Counter()
            wires = hashlib.sha256()
            for offset, stored in enumerate(db.execute(
                """SELECT idx, version, domain, source, score, wire, prompt, tokens, mask
                   FROM records WHERE idx BETWEEN ? AND ? ORDER BY idx""",
                (first, last),
            )):
                idx, build, domain, source, score, wire, prompt, tokens, mask = stored
                first_scored = mask.index(1)
                if idx != first + offset or build != version or len(tokens) != 2 * len(mask):
                    raise ValueError(f"SQLite record provenance mismatch at idx {idx}")
                if score != mask.count(1) or len(mask) != mask.count(0) + score:
                    raise ValueError(f"SQLite record mask mismatch at idx {idx}")
                if wire != hashlib.sha256(tokens + mask).digest() or prompt != hashlib.sha256(
                    tokens[:2 * first_scored],
                ).digest():
                    raise ValueError(f"SQLite record identity mismatch at idx {idx}")
                new_wire = wire not in seen_wires
                new_prompt = prompt not in seen_prompts
                seen_wires.add(wire)
                seen_prompts.add(prompt)
                wires.update(wire)
                for counter in (totals, by_source[source], by_domain[domain]):
                    counter["rows"] += 1
                    counter["scored"] += score
                    if new_wire:
                        counter["new_wire_rows"] += 1
                        counter["new_wire_scored"] += score
                    if new_prompt:
                        counter["new_prompt_rows"] += 1
                        counter["new_prompt_scored"] += score
            if (totals["rows"], totals["scored"]) != (last - first + 1, expected_scored):
                raise ValueError(f"SQLite inventory mismatch for {version}")
            all_versions[version] = {
                "manifest_sha256": RELEASES[version].manifest_sha256,
                "first_idx": first,
                "last_idx": last,
                "ordered_wire_sha256": wires.hexdigest(),
                "total": totals,
                "by_domain": dict(by_domain),
                "by_source": dict(by_source),
            }

    return {
        "versions_in_insertion_order": list(EXPECTED),
        "unique_wires": len(seen_wires),
        "unique_first_action_prefixes": len(seen_prompts),
        "versions": all_versions,
    }


if __name__ == "__main__":
    result = summarize(DATABASE)
    with DATABASE.with_name("inventory.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    for version, stats in result["versions"].items():
        print(version, dict(stats["total"]), stats["ordered_wire_sha256"], flush=True)
