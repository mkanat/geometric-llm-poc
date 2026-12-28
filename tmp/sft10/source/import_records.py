"""Import the pinned packed releases into a local SQLite candidate inventory."""

from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter

from tmp.sft10.source.packed import iter_packed_records

DATABASE = Path(__file__).with_name("records.sqlite")
BATCH_SIZE = 100_000


def import_records(path: Path) -> None:
    """Create an inventory at an unused path and commit validated release batches."""
    path.touch(exist_ok=False, mode=0o600)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA cache_size=-65536")
        db.execute("PRAGMA journal_size_limit=67108864")
        db.execute("""
            CREATE TABLE records(
                idx INTEGER PRIMARY KEY,
                version TEXT NOT NULL,
                row_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                score INTEGER NOT NULL,
                wire BLOB NOT NULL,
                prompt BLOB NOT NULL,
                tokens BLOB NOT NULL,
                mask BLOB NOT NULL
            )
        """)
        idx = 0
        for version in ("v9", "v8", "v5"):
            start_idx = idx
            started = perf_counter()
            scored = 0
            controls: Counter[int] = Counter()
            batch = []
            for record in iter_packed_records(version, scheduled_only=(version == "v9")):
                idx += 1
                scored += record.scored_tokens
                first_action = record.action_mask.index(1)
                prompt = hashlib.sha256(record.token_bytes[:first_action * 2]).digest()
                controls[int.from_bytes(record.token_bytes[:2], "little")] += 1
                batch.append((
                    idx, version, record.row_id, record.domain, record.source,
                    record.scored_tokens, record.wire_digest(), prompt, record.token_bytes,
                    record.action_mask,
                ))
                if len(batch) == BATCH_SIZE:
                    with db:
                        db.executemany("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)", batch)
                    print(f"Committed through {version} row {idx - start_idx:,}, idx {idx:,}", flush=True)
                    batch.clear()
            with db:
                db.executemany("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)", batch)
            print(
                f"Verified {version}, idx {start_idx + 1:,} through {idx:,}, {idx - start_idx:,} rows, "
                f"{scored:,} scored, first tokens {dict(controls)}, {perf_counter() - started:.2f} s",
                flush=True,
            )
        with db:
            db.execute("CREATE INDEX records_version_source ON records(version, source)")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        print(f"Index complete, {idx:,} rows", flush=True)


if __name__ == "__main__":
    import_records(DATABASE)
