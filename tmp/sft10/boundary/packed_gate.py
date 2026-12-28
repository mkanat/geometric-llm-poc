"""Bind a packed SFT release to the independently screened SQLite selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import closing
from pathlib import Path

import boundary

IDENTITY_ENCODING = "sha256_jsonl_idx_version_row_id_domain_source_score_wire_hex_prompt_hex"


def frozen_db_digest(path: Path) -> str:
    for suffix in ("-wal", "-journal"):
        companion = path.with_name(path.name + suffix)
        if companion.exists() and companion.stat().st_size:
            raise ValueError("Final SQLite selection has uncheckpointed changes")
    return boundary.path_sha(path)


def sql_index(path: Path, table: str) -> tuple[dict, str, int]:
    records = {}
    digest = hashlib.sha256()
    total = 0
    with closing(boundary.read_db(path)) as db:
        for idx, version, row_id, domain, source, score, wire, prompt in db.execute(
            f'SELECT idx, version, row_id, domain, source, score, wire, prompt FROM "{table}" ORDER BY idx',
        ):
            if row_id in records:
                raise ValueError(f"Duplicate SQL row identity at idx {idx}")
            records[row_id] = (idx, domain, source, score, wire)
            meta = [idx, version, row_id, domain, source, score, wire.hex(), prompt.hex()]
            line = json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            digest.update(line.encode("utf-8") + b"\n")
            total += score
    if not records or not total:
        raise ValueError("Final SQLite selection is empty")
    return records, digest.hexdigest(), total


def compare_packed(args: argparse.Namespace, db_sha: str) -> dict:
    from tmp.sft10.source.packed import PackedRelease, iter_packed_records

    manifest_path = args.packed / "manifest.json"
    receipt_path = args.packed / "build_receipt.json"
    manifest = boundary.json_read(manifest_path, args.manifest_sha256)
    complete = boundary.json_read(args.packed / "COMPLETE.json")
    receipt_sha = complete["build_receipt_sha256"]
    receipt = boundary.json_read(receipt_path, receipt_sha)
    exclusion = args.packed / "eval_exclusions.json"
    windows = manifest["buckets"]["2048"]["num_windows"]
    scheduled = receipt["scheduled_prefix"]
    expected, selection_sha, expected_score = sql_index(args.db, args.table)
    rows = len(expected)
    if (
        receipt["selection_sqlite_sha256"] != db_sha
        or receipt["selection_identity_encoding"] != IDENTITY_ENCODING
        or receipt["selection_sha256"] != selection_sha
        or receipt["selected_records"] != rows
        or scheduled["total_scored_tokens"] != expected_score
        or scheduled["total_steps"] * receipt["packing_recipe"]["windows_per_update"] != windows
        or complete["manifest_sha256"] != args.manifest_sha256
        or complete["build_id"] != manifest["build_id"]
        or receipt["build_id"] != manifest["build_id"]
        or receipt["selection_report_sha256"] != boundary.path_sha(args.packed / "selection_receipt.json")
        or receipt["eval_exclusions_sha256"] != boundary.path_sha(exclusion)
    ):
        raise ValueError("Packed receipt, manifest, availability marker, or selection digest mismatch")

    identity = PackedRelease(args.packed, args.manifest_sha256, windows, expected_score, rows)
    ordered = hashlib.sha256()
    for record in iter_packed_records(identity):
        selected = expected.pop(record.row_id, None)
        if selected is None:
            raise ValueError(f"Unexpected packed record at {record.window_index}:{record.record_index}")
        _, domain, source, score, wire = selected
        stored = record.domain, record.source, record.scored_tokens, record.wire_digest()
        if stored != (domain, source, score, wire):
            raise ValueError(f"Packed record differs from the screened selection at idx {selected[0]}")
        ordered.update(wire)
    if expected:
        raise ValueError(f"{len(expected)} selected records missing from packed schedule")
    return {
        "manifest_sha256": args.manifest_sha256,
        "build_receipt_sha256": receipt_sha,
        "eval_exclusions_sha256": receipt["eval_exclusions_sha256"],
        "selection_sqlite_sha256": db_sha,
        "selection_identity_sha256": selection_sha,
        "ordered_packed_wire_sha256": ordered.hexdigest(),
        "packed_rows": rows,
        "packed_windows": windows,
        "scored_tokens": expected_score,
        "packed_schedule_matches_sql": True,
    }


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--table", default="selected")
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.table) is None:
        parser.error("--table must be an unqualified ASCII identifier")
    if re.fullmatch(r"[0-9a-f]{64}", args.manifest_sha256) is None:
        parser.error("--manifest-sha256 must be a lowercase SHA-256 digest")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(boundary.WORK) or args.out == boundary.WORK:
        parser.error("--out must be a new directory below tmp/sft10/boundary")
    if args.out.exists():
        parser.error("--out already exists")
    if not args.db.is_file() or not args.packed.is_dir():
        parser.error("--db and --packed must exist")

    initial = frozen_db_digest(args.db)
    proof = compare_packed(args, initial)
    if frozen_db_digest(args.db) != initial:
        raise ValueError("Final SQLite selection changed while reading packed records")
    sys.argv = [
        "boundary.py", "--db", str(args.db), "--table", args.table, "--out", str(args.out),
        "--jobs", str(args.jobs), "--expect-clean",
    ]
    result = boundary.main()
    if frozen_db_digest(args.db) != initial:
        raise ValueError("Final SQLite selection changed during holdout analysis")
    proof["boundary_summary_sha256"] = boundary.path_sha(args.out / "summary.json")
    proof["packed_gate_status"] = "clean" if result == 0 else "hits"
    proof["packed_gate_code_sha256"] = boundary.path_sha(Path(__file__))
    with (args.out / "packed_gate.json").open("x") as report:
        json.dump(proof, report, indent=2, sort_keys=True)
        report.write("\n")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
