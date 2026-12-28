"""Exercise lossless SFT input recovery with isolated local shards and a tiny tokenizer."""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from pathlib import Path
from typing import cast

import pytest

from aro.data.chat_format import ChatConversation, ChatTurn, render_training_record
from aro.data.posttrain_tasks import make_compositional_chat
from tests.tiny_tokenizer import train_tiny_tokenizer
from tools.recover_sft import (
    Manifest,
    Preview,
    checked,
    recover,
    recover_generated,
    recover_trial,
    selections,
)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _line(obj: object) -> bytes:
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _put(path: Path, data: bytes) -> str:
    _ = path.write_bytes(data)
    return _sha(data)


def _sample(root: Path) -> Manifest:
    """One shuffled stream with a withheld input, one added test and a reserved coordinate."""
    bundle = root / "bundle"
    bundle.mkdir()
    scan = (
        b"helpsteer2\t0\t0\tpp--\taccepted\t1\t0\n"
        b"helpsteer2\t0\t1\tfpu-\tfail\t-1\t0\n"
        b"helpsteer2\t0\t2\tp---\taccepted\t0\t0\n"
        b"opencodeinstruct\t0\t3\tp---\taccepted\t0\t1\n"
    )
    source = {
        "prompt": "Hello",
        "response": "Hi!",
        "helpfulness": 4,
        "correctness": 4,
        "coherence": 4,
    }
    first = _line(source)
    second = _line(source | {"prompt": "Salut", "response": "Enchanté"})
    code = _line({"unit_tests": ["assert f(0) == 0"]})
    extra = "assert f(1) == 1"
    tested = _line({"unit_tests": ["assert f(0) == 0", extra]})
    shard = root / "mirror" / "org" / "exam" / ("a" * 40) / "train.jsonl.gz"
    shard.parent.mkdir(parents=True)
    _ = _put(
        shard,
        gzip.compress(first + b'{"drop":1}\n' + second + code + b'{"reserve":1}\n'),
    )
    names = {"helpsteer2": _sha(second + first), "opencodeinstruct": _sha(tested)}
    return Manifest(
        schema=2,
        screened=4,
        shards=[
            {
                "repo": "org/exam",
                "revision": "a" * 40,
                "path": shard.name,
                "sha256": _sha(shard.read_bytes()),
                "size": shard.stat().st_size,
            }
        ],
        sources={
            "helpsteer2": {"rows": 2, "sha256": names["helpsteer2"]},
            "opencodeinstruct": {"rows": 1, "sha256": names["opencodeinstruct"]},
        },
        test_additions=[[extra]],
        batch_seed=42,
        config_sha256=_put(bundle / "data.json", _line({"curated_sft_sha256": names})),
        screen_sha256=_put(bundle / "screen.tsv.gz", gzip.compress(scan)),
        reserve_only_shards=[],
        reserved=1,
        outside_screen_future_partition=[],
        reserve_sha256=_put(
            bundle / "reserve.tsv.gz", gzip.compress(b"helpsteer2\t0\t4\tp\tf\t1\n")
        ),
        audit_sha256=_put(
            bundle / "audit.tsv.gz",
            gzip.compress(
                (
                    f"r01\tpre\t1\tsample\thelpsteer2\tfppp\tp\t-\tblind\t{'a' * 64}\t{'b' * 64}\n"
                ).encode()
            ),
        ),
        holds_sha256=_put(
            bundle / "holds.tsv.gz",
            gzip.compress(
                (
                    f"r01\tpre\twire\t{'a' * 64}\nr01\tpre\tprompts\t{'b' * 64}\n"
                ).encode()
            ),
        ),
        hold_keys=2,
        **_preview(bundle),
    )


def _preview(bundle: Path) -> Preview:
    tok = train_tiny_tokenizer(["Salut", "Enchanté"])
    conv = ChatConversation(
        (ChatTurn("user", "Salut"), ChatTurn("assistant", "Enchanté"))
    )
    rec = render_training_record(tok, conv)
    ids = rec.record.body_ids
    n = sum(rec.assistant_action_mask)
    expected = _line(
        {
            "id": "helpsteer2:0",
            "source": "helpsteer2",
            "domain": "chat",
            "scored_tokens": n,
            "messages": [
                {"role": "user", "content": "Salut"},
                {"role": "assistant", "content": "Enchanté"},
            ],
        }
    )
    wire = struct.pack(f"<{len(ids)}H", *ids) + bytes(rec.assistant_action_mask)
    token_data = tok.to_str().encode()
    _ = _put(bundle / "tokenizer.json.gz", gzip.compress(token_data))
    order = f"helpsteer2\t0\tchat\thelpsteer2:0\t{n}\traw\t0\n".encode()
    audited = _line(["helpsteer2", "helpsteer2:0", n, _sha(wire), _sha(b"salut"), "helpsteer2:0"])
    return Preview(
        order_sha256=_put(bundle / "order.tsv.gz", gzip.compress(order)),
        tokenizer_sha256=_sha(token_data),
        preview_rows=1,
        preview_sha256=_sha(expected),
        preview_scored=n,
        wire_sha256=_sha(hashlib.sha256(wire).digest()),
        audits=[{"stage": "pre", "train_sha256": _sha(expected), "ordered_sha256": _sha(audited)}],
    )


def _restore(root: Path, meta: Manifest, *, inputs_only: bool = False) -> None:
    _ = _put(root / "bundle/manifest.json", _line(meta))
    recover(root / "bundle", root / "mirror", root / "out", inputs_only=inputs_only)


def test_recover_in_original_order(tmp_path: Path) -> None:
    meta = _sample(tmp_path)
    _restore(tmp_path, meta)
    out = tmp_path / "out"
    assert (out / "helpsteer2.jsonl").read_bytes().startswith(b'{"prompt":"Salut"')
    assert (
        out / "opencodeinstruct.jsonl"
    ).read_bytes() == b'{"unit_tests":["assert f(0) == 0","assert f(1) == 1"]}\n'
    assert _sha((out / "train.jsonl").read_bytes()) == meta["preview_sha256"]
    assert not (out / "ordered.jsonl").exists()
    with pytest.raises(FileExistsError):
        _restore(tmp_path, meta)


def test_recover_private_audit_order(tmp_path: Path) -> None:
    meta = _sample(tmp_path)
    bundle, mirror, out = tmp_path / "bundle", tmp_path / "mirror", tmp_path / "out"
    audits = meta.get("audits")
    assert audits
    _ = _put(bundle / "manifest.json", _line(meta))
    with pytest.raises(ValueError, match="full preview"):
        recover(bundle, mirror, out, with_order=True, inputs_only=True)
    recover(bundle, mirror, out, with_order=True)
    assert _sha((out / "ordered.jsonl").read_bytes()) == audits[0]["ordered_sha256"]
    audits[0]["ordered_sha256"] = "f" * 64
    _ = _put(bundle / "manifest.json", _line(meta))
    with pytest.raises(ValueError, match=r"ordered\.jsonl"):
        recover(bundle, mirror, tmp_path / "bad", with_order=True)
    assert not (tmp_path / "bad").exists()
    audits.append(audits[0])
    _ = _put(bundle / "manifest.json", _line(meta))
    with pytest.raises(ValueError, match="ambiguous"):
        recover(bundle, mirror, tmp_path / "bad", with_order=True)


def test_recover_inputs_only(tmp_path: Path) -> None:
    meta = _sample(tmp_path)
    (tmp_path / "bundle/tokenizer.json.gz").unlink()
    _restore(tmp_path, meta, inputs_only=True)
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "helpsteer2.jsonl",
        "opencodeinstruct.jsonl",
        "data.json",
    }


def test_private_subset_recovery(tmp_path: Path) -> None:
    meta = _sample(tmp_path)
    bundle, mirror = tmp_path / "bundle", tmp_path / "mirror"
    trial = bundle / "trial"
    trial.mkdir()
    audits = meta.get("audits")
    assert audits
    _ = _put(trial / "order.tsv.gz", (bundle / "order.tsv.gz").read_bytes())
    record = _line({
        "prompt": "Salut", "response": "Enchanté", "helpfulness": 4, "correctness": 4, "coherence": 4,
    })
    config = _line({"curated_sft_sha256": {"helpsteer2": _sha(record)}})
    spec: dict[str, object] = {
        **meta,
        "parent_sha256": _put(bundle / "manifest.json", _line(meta)),
        "config_sha256": _put(trial / "data.json", config),
        "slots_sha256": _put(trial / "slots.tsv.gz", gzip.compress(b"helpsteer2\t0\n")),
        "sources": {"helpsteer2": {"rows": 1, "sha256": _sha(record)}},
        "ordered_sha256": audits[0]["ordered_sha256"],
    }
    _ = _put(trial / "manifest.json", _line(spec))
    out = tmp_path / "trial"
    recover_trial(bundle, mirror, out)
    assert (out / "helpsteer2.jsonl").read_bytes() == record
    assert not (out / "opencodeinstruct.jsonl").exists()
    assert _sha((out / "ordered.jsonl").read_bytes()) == spec["ordered_sha256"]
    for slot, error in ((b"-1", "Invalid trial slot"), (b"2", "outside"), (b"1", "SHA-256")):
        spec["slots_sha256"] = _put(trial / "slots.tsv.gz", gzip.compress(b"helpsteer2\t" + slot + b"\n"))
        _ = _put(trial / "manifest.json", _line(spec))
        with pytest.raises(ValueError, match=error):
            recover_trial(bundle, mirror, tmp_path / "bad")
        assert not (tmp_path / "bad").exists()


def test_replay_generated_without_a_mirror(tmp_path: Path) -> None:
    tok = train_tiny_tokenizer(["supply", "request"])
    token_data = tok.to_str().encode()
    _ = _put(tmp_path / "tokenizer.json.gz", gzip.compress(token_data))
    task = make_compositional_chat(16)
    conversation = task.reference_conversation
    assert conversation is not None
    rendered = render_training_record(tok, conversation)
    ids = rendered.record.body_ids
    mask = bytes(rendered.assistant_action_mask)
    wire = _sha(struct.pack(f"<{len(ids)}H", *ids) + mask)
    n = sum(mask)
    prompt = " ".join(" ".join(t.content for t in conversation.turns if t.role == "user").lower().split())
    ordered = _line(["local_chat", task.task_id, n, wire, _sha(prompt.encode()), task.group_id])
    row = _line({
        "id": task.task_id, "source": "local_chat", "domain": "chat", "scored_tokens": n,
        "messages": [{"role": t.role, "content": t.content} for t in conversation.turns],
    })
    order = gzip.compress(f"local_chat\t16\tchat\t{task.task_id}\t{n}\tcomp_chat\t0\n".encode())
    proof: dict[str, object] = {
        "records": 1, "scored": n,
        "generated_order_sha256": _put(tmp_path / "generated_order.tsv.gz", order),
        "rendered": {
            "tokenizer_sha256": _sha(token_data), "wire_sha256": _sha(bytes.fromhex(wire)),
            "input_sha256": _sha(row), "order_sha256": _sha(ordered),
        },
    }
    _ = _put(tmp_path / "template_checks.json", _line(proof))
    recover_generated(tmp_path, tmp_path / "rebuilt")
    assert (tmp_path / "rebuilt/train.jsonl").read_bytes() == row
    assert (tmp_path / "rebuilt/ordered.jsonl").read_bytes() == ordered
    _ = _put(tmp_path / "template_checks.json", _line({**proof, "scored": n + 1}))
    with pytest.raises(ValueError, match="Generated count"):
        recover_generated(tmp_path, tmp_path / "wrong")
    assert not (tmp_path / "wrong").exists()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"pp--", b"pfp-"),
        (b"pp--", b"-p--"),
        (b"0\t1\tfpu-", b"0\t4\tfpu-"),
        (b"0\t1\tfpu-", b"0\t2\tfpu-"),
        (b"0\t2\tp---", b"0\t8\tp---"),
        (b"fail\t-1", b"fail\t1"),
        (b"accepted\t1", b"accepted\t0"),
        (b"accepted\t0\t1", b"accepted\t0\t2"),
    ],
)
def test_refuse_invalid_selection(tmp_path: Path, old: bytes, new: bytes) -> None:
    meta = _sample(tmp_path)
    path = tmp_path / "bundle/screen.tsv.gz"
    edited = gzip.decompress(path.read_bytes()).replace(old, new)
    meta["screen_sha256"] = _put(path, gzip.compress(edited))
    with pytest.raises(ValueError, match=r"Invalid|withheld|beyond end"):
        _restore(tmp_path, meta)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "field",
    [
        "screen",
        "order",
        "config",
        "audit",
        "holds",
        "reserve",
        "tokenizer",
        "source",
        "mask",
        "preview",
        "path",
        "missing",
    ],
)
def test_incomplete_replay_never_publishes(tmp_path: Path, field: str) -> None:
    meta = _sample(tmp_path)
    shard = meta["shards"][0]
    if field == "path":
        shard["path"] = "../train.jsonl.gz"
    elif field == "missing":
        shard["path"] = "lost.jsonl.gz"
    elif field == "source":
        shard["sha256"] = "0" * 64
    elif field == "tokenizer":
        meta["tokenizer_sha256"] = "0" * 64
    elif field == "mask":
        meta["wire_sha256"] = "0" * 64
    elif field == "preview":
        meta["preview_sha256"] = "0" * 64
    else:
        name = "data.json" if field == "config" else f"{field}.tsv.gz"
        _ = _put(tmp_path / "bundle" / name, b"replaced")
    with pytest.raises((ValueError, FileNotFoundError)):
        _restore(tmp_path, meta)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change", ["lost", "repeated", "release", "wire", "vote"])
def test_all_adverse_votes_bind_exclusions(tmp_path: Path, change: str) -> None:
    meta = _sample(tmp_path)
    path = tmp_path / "bundle/holds.tsv.gz"
    entries = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
    if change in {"release", "vote"}:
        audit = tmp_path / "bundle/audit.tsv.gz"
        data = gzip.decompress(audit.read_bytes())
        edited = (
            data.replace(b"blind", b"-")
            if change == "release"
            else data.replace(b"fppp", b"????")
        )
        meta["audit_sha256"] = _put(audit, gzip.compress(edited))
    elif change == "lost":
        _ = entries.pop()
    elif change == "repeated":
        entries[1] = entries[0]
    else:
        entries[0] = entries[0].replace(b"a" * 64, b"b" * 64)
    meta["holds_sha256"] = _put(path, gzip.compress(b"".join(entries)))
    with pytest.raises(ValueError, match=r"exclusion|repeated hold|audit ballots"):
        _restore(tmp_path, meta)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("offset", [0, 4, -1])
def test_future_partition_disjoint(tmp_path: Path, offset: int) -> None:
    meta = _sample(tmp_path)
    meta["outside_screen_future_partition"] = [{"shard": 0, "offset": offset}]
    with pytest.raises(ValueError, match=r"future coordinate|reserved"):
        _restore(tmp_path, meta)
    assert not (tmp_path / "out").exists()


def test_real_bundle_integrity() -> None:
    bundle = Path("configs/posttrain/sft_v9")
    meta = cast("Manifest", json.loads((bundle / "manifest.json").read_bytes()))
    assert meta["schema"] == 2
    _ = checked(bundle / "data.json", meta["config_sha256"])
    assert (
        _sha(gzip.decompress((bundle / "tokenizer.json.gz").read_bytes()))
        == meta["tokenizer_sha256"]
    )
    selected = selections(bundle, meta)
    assert len(selected) == len(meta["shards"])
    assert sum(map(len, selected.values())) == sum(
        s["rows"] for s in meta["sources"].values()
    )
    with gzip.open(bundle / "order.tsv.gz", "rt", encoding="ascii") as stream:
        scores = [int(row.split("\t")[4]) for row in stream]
    assert (len(scores), sum(scores)) == (meta["preview_rows"], meta["preview_scored"])
    proof = cast("dict[str, object]", json.loads((bundle / "template_checks.json").read_bytes()))
    order = checked(bundle / "generated_order.tsv.gz", str(proof["generated_order_sha256"]))
    with gzip.open(order, "rt", encoding="ascii") as stream:
        local = [row.split("\t") for row in stream]
    assert all(row[0].startswith("local_") for row in local)
    assert len(local) == proof["records"]
    assert sum(int(row[4]) for row in local) == proof["scored"]
