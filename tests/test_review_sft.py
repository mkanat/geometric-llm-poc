"""Exercise the blind ARO review workflow on sealed and synthetic receipts."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import cast

import pytest

from aro.train.posttrain_review import REVIEW_HISTORY_SHA256
from tools.review_sft import (
    diagnose,
    export_audit,
    freeze_confirmation,
    recheck,
    second_look,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ledger(tmp: Path, name: str, lines: list[str]) -> str:
    data = gzip.compress("\n".join(lines).encode() + b"\n", mtime=0)
    _ = (tmp / f"{name}.tsv.gz").write_bytes(data)
    return _sha(data)


def _fixture(tmp: Path) -> Path:
    count = 104
    preview = tmp / "train.jsonl"
    rows = [
        {
            "id": f"row{i}",
            "source": "no_robots",
            "domain": "chat",
            "scored_tokens": 3,
            "messages": [
                {"role": "user", "content": str(i)},
                {"role": "assistant", "content": "answer", "reasoning": str(i)},
            ],
        }
        for i in range(count)
    ]
    _ = preview.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
    train = _sha(preview.read_bytes())
    votes = ["pp--" if i == 1 else "p---" for i in range(count)]
    past = b'["old","id",3,"wire1"]\n'
    _ = (tmp / "prior.jsonl").write_bytes(past)
    current = tmp / "ordered.jsonl"
    _ = current.write_bytes(
        b"".join(
            json.dumps([r["source"], r["id"], 3, f"wire{i}"]).encode() + b"\n" for i, r in enumerate(rows, 1)
        )
    )
    decision = {
        "case": "r02",
        "stage": "pre",
        "audit_id": "example",
        "train_sha256": train,
        "ordered_sha256": _sha(current.read_bytes()),
        "review_sha256": ["a" * 64, "b" * 64],
        "rows": 3,
        "assessed": 3,
        "held": 2,
        "results": {
            "estimate_for_readable_train_rows": {"population_rows": count},
            "sample": {"selected": 2, "pass": 1, "fail": 1, "uncertain": 0},
            "targeted_only": {"selected": 1, "pass": 0, "fail": 0, "uncertain": 1},
        },
    }
    meta = {
        "stage": "preview",
        "case": "r02",
        "preview_rows": count,
        "preview_scored": 3 * count,
        "screened": count,
        "preview_sha256": train,
        "screen_sha256": _ledger(
            tmp, "screen", [f"no_robots\t1\t{i}\t{votes[i]}\taccepted\t{i}\t0" for i in range(count)]
        ),
        "order_sha256": _ledger(
            tmp, "order", [f"no_robots\t{i}\tchat\trow{i}\t3\traw\t0" for i in range(count)]
        ),
        "audit_sha256": _ledger(
            tmp,
            "audit",
            [
                "r02\tpre\t1\tsample\tno_robots\tff--\tf\tmistake\tblind\twire1\th",
                "r02\tpre\t2\tsample\tno_robots\tpp--\tp\t-\t-\twire2\th2",
                "r02\tpre\t3\ttargeted\tno_robots\tuu--\tu\tgap\tblind\twire3\th3",
            ],
        ),
        "audits": [
            {"case": "r01", "audit_id": "prior", "stage": "pre", "ordered_sha256": _sha(past)},
            decision,
        ],
    }
    summary = {
        "audit_id": "example",
        "review_sha256": decision["review_sha256"],
        "excluded_invalid_train_lines": 0,
        **cast("dict[str, object]", decision["results"]),
    }
    _ = (tmp / "summary.json").write_bytes(json.dumps(summary).encode())
    _ = (tmp / "manifest.json").write_bytes(json.dumps(meta).encode())
    return preview


def _read(path: Path) -> list[dict[str, object]]:
    return [cast("dict[str,object]", json.loads(line)) for line in path.read_bytes().splitlines()]


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    _ = path.write_bytes(b"".join(json.dumps(item).encode() + b"\n" for item in rows))


def test_real_recovery_metadata_needs_no_training_files() -> None:
    data = diagnose(Path("configs/posttrain/sft_v9"))
    for field in ("rows", "scored", "sample", "sample_fail", "held", "recheck"):
        assert sum(data[key][field] for key in ("generated", "single", "paired")) == data["all"][field]
    assert data["all"]["recheck"] == data["dialogue"]["recheck"] + data["edits"]["recheck"]
    assert not data["generated"]["recheck"]


def test_fixed_confirmation_uses_positions_and_keeps_the_frozen_order(tmp_path: Path) -> None:
    order = tmp_path / "order.jsonl"
    sources = ("no_robots", "no_robots", "local_if", "smoltalk2_summarize", "opencodeinstruct")
    _ = order.write_bytes(b"".join(
        json.dumps([src, f"private{i}", 1000 if i == 0 else 1, _sha(str(i).encode())]).encode() + b"\n"
        for i, src in enumerate(sources)
    ))
    out = tmp_path / "frozen"
    freeze_confirmation(order, "preview", out)
    with pytest.raises(FileExistsError):
        freeze_confirmation(order, "preview", out)
    raw = (out / "confirmation.json").read_bytes()
    assert b"private" not in raw
    plan = cast("dict[str, object]", json.loads(raw))
    assert plan["phase"] == "preview"
    assert plan["order_sha256"] == _sha(order.read_bytes())
    draws = cast("dict[str, list[int]]", json.loads((out / "draws.json").read_bytes()))
    assert plan["draws_sha256"] == _sha(json.dumps(draws, sort_keys=True, separators=(",", ":")).encode())
    assert 150 < draws["dialogue/rows"].count(1) < 250
    assert draws["dialogue/tokens"].count(1) >= 395
    assert draws["generated/rows"] == draws["generated/tokens"] == [3] * 800
    assert draws["edits/rows"] == [4] * 400
    assert draws["python/tokens"] == [5] * 400


def test_diagnostic_is_replayable_without_private_text_and_stops_expansion(tmp_path: Path) -> None:
    bundle = Path("configs/posttrain/sft_v9")
    data = second_look(bundle, out=tmp_path / "history")
    history = cast("dict[str, dict[str, list[str]]]", json.loads(
        (tmp_path / "history/review_history.json").read_bytes(),
    ))["review_history"]
    assert _sha(json.dumps(history, sort_keys=True, separators=(",", ":")).encode()) == REVIEW_HISTORY_SHA256
    assert len(history["known_wires"]) == 2304
    assert len(history["prior_controls"]) == 209
    assert len(history["unused_defects"]) == 220
    assert len(data) == 10
    assert all(src["sampled"] == 100 for src in data.values())
    assert sum(src["screened_out"] for src in data.values()) == 264
    assert sum(src["agreement_checks"] for src in data.values()) == 79
    assert sum(src["disputes"] for src in data.values()) == 110
    assert sum(src["held_in_sample"] for src in data.values()) == 348
    assert data["helpsteer2"]["observed_loss"] == 10647
    assert data["helpsteer2"]["projected_loss"] == pytest.approx(10647 * 1022 / 100)
    assert data["no_robots"]["net_joint_fail_only"] < 0
    with pytest.raises(ValueError, match="Diagnostic stop"):
        recheck(bundle, tmp_path / "missing", tmp_path / "out", phase="remainder")
    assert not (tmp_path / "out").exists()
    order = tmp_path / "ineligible.jsonl"
    _ = order.write_text(json.dumps(["no_robots", "new-name", 1, history["known_wires"][0]]) + "\n")
    with pytest.raises(ValueError, match="Historical hold"):
        freeze_confirmation(order, "preview", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_changed_diagnostic_assignment_cannot_be_hidden_in_a_summary(tmp_path: Path) -> None:
    bundle = Path("configs/posttrain/sft_v9")
    for name in ("manifest.json", "data.json", "order.tsv.gz", "screen.tsv.gz", "audit.tsv.gz"):
        _ = (tmp_path / name).write_bytes((bundle / name).read_bytes())
    meta = cast("dict[str, object]", json.loads((bundle / "second_look.json").read_bytes()))
    with gzip.open(bundle / "second_look.tsv.gz", "rt") as stream:
        rows = stream.read().splitlines()
    first = rows[0].split("\t")
    workers = first[-1].split(",")
    workers[1] = workers[0]
    rows[0] = "\t".join([*first[:-1], ",".join(workers)])
    meta["ledger_sha256"] = _ledger(tmp_path, "second_look", rows)
    _ = (tmp_path / "second_look.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="repeated diagnostic reader"):
        _ = second_look(tmp_path)


def test_trace_sample_failures_separately_from_targeted_holds(tmp_path: Path) -> None:
    _ = _fixture(tmp_path)
    prior = tmp_path / "prior.jsonl"
    results = diagnose(tmp_path, prior)
    assert results["single"]["sample_fail"] == 1
    assert results["paired"]["sample_pass"] == 1
    all_rows = results["all"]
    assert all_rows["sample"] == 2
    assert all_rows["targeted_uncertain"] == 1
    assert all_rows["retained_failures"] == 1
    assert all_rows["recheck"] == 102
    _ = prior.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest"):
        _ = diagnose(tmp_path, prior)
    _ = (tmp_path / "screen.tsv.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Digest"):
        _ = diagnose(tmp_path)


def test_export_preserves_all_ballots_and_binds_them_to_the_order(tmp_path: Path) -> None:
    _ = _fixture(tmp_path)
    summary, order = tmp_path / "summary.json", tmp_path / "ordered.jsonl"
    exported = export_audit(tmp_path, summary, order)
    assert exported["phase"] == "preview"
    assert exported["held_wires"] == ["wire1", "wire3"]
    assert exported["ballots"] == [
        ["wire1", "sample", "no_robots", 3, "ff--"],
        ["wire2", "sample", "no_robots", 3, "pp--"],
        ["wire3", "targeted", "no_robots", 3, "uu--"],
    ]
    with pytest.raises(ValueError, match="Digest"):
        _ = export_audit(tmp_path, summary, tmp_path / "prior.jsonl")
    _ = summary.write_bytes(summary.read_bytes().replace(b'"selected": 2', b'"selected": 1'))
    with pytest.raises(ValueError, match="summary"):
        _ = export_audit(tmp_path, summary, order)


def test_disjoint_rechecks_preserve_channels_and_never_accept_a_dispute(tmp_path: Path) -> None:
    preview = _fixture(tmp_path)
    seen: set[int] = set()
    for phase, n in (("pilot", 100), ("remainder", 2)):
        out = tmp_path / phase
        recheck(tmp_path, preview, out, phase=phase)
        votes: list[Path] = []
        for name in ("match", "challenge"):
            rows = _read(out / f"{name}.jsonl")
            assert len(rows) == n
            for row in rows:
                assert set(row) == {"row", "ref", "audit_id", "verdict", "category", "evidence"}
                assert row["verdict"] is None
                assert "no_robots" not in str(row)
                assert "reasoning" in str(row["row"])
                row.update(verdict="pass", evidence="Checked the complete demonstration")
            if name == "match":
                rows[0].update(verdict="uncertain", category="no_evidence")
            path = out / f"{name}-votes.jsonl"
            _write(path, list(reversed(rows)))
            votes.append(path)
        joined = out / "joined"
        recheck(tmp_path, preview, joined, phase=phase, votes=votes, wire_order=tmp_path / "ordered.jsonl")
        with pytest.raises(ValueError, match="Digest"):
            recheck(
                tmp_path,
                preview,
                out / "stale",
                phase=phase,
                votes=votes,
                wire_order=tmp_path / "prior.jsonl",
            )
        ledger = _read(joined / "screen.jsonl")
        assert sum(bool(item["held"]) for item in ledger) == 1
        assert any(item["votes"] == "up" for item in ledger)
        for item in ledger:
            position = int(str(item["position"]))
            assert item["wire"] == f"wire{position}"
            assert item["scored_tokens"] == 3
            assert position not in seen
            seen.add(position)
        with pytest.raises(ValueError, match="foreign"):
            recheck(tmp_path, preview, out / "bad", phase=phase, votes=votes[::-1])
        a = _read(votes[0])
        _write(votes[0], a[1:])
        with pytest.raises(ValueError, match="Missing decisions"):
            recheck(tmp_path, preview, out / "short", phase=phase, votes=votes)
        _write(votes[0], a)
        _ = votes[0].write_bytes(b'{"verdict":"fail",' + votes[0].read_bytes()[1:])
        with pytest.raises(ValueError, match="Duplicate ballot"):
            recheck(tmp_path, preview, out / "duplicate", phase=phase, votes=votes)
        a[0]["category"] = "unresolved"
        _write(votes[0], a)
        with pytest.raises(ValueError, match="Issue category"):
            recheck(tmp_path, preview, out / "ambiguous", phase=phase, votes=votes)
    assert seen == set(range(1, 105)) - {1, 3}
    _ = preview.write_bytes(preview.read_bytes().replace(b"answer", b"changed"))
    with pytest.raises(ValueError, match="preview"):
        recheck(tmp_path, preview, tmp_path / "changed", phase="pilot")
