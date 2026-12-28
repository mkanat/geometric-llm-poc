"""Match generated content to selected rows and verify the archived family coverage."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import pytest

from aro.data.chat_format import render_training_record
from aro.data.posttrain_tasks import (
    make_broad_code,
    make_code,
    make_compositional_chat,
    make_contract_code,
)
from tests.sft_template_census import census
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from aro.data.posttrain_tasks import Task


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    rows, order = tmp_path / "train.jsonl", tmp_path / "order.jsonl"
    tokenizer = tmp_path / "tokenizer.json"
    tok = train_tiny_tokenizer(["One", "two"])
    _ = tokenizer.write_text(tok.to_str())
    examples: list[tuple[str, Task]] = [
        ("local_code", make_code(1_300_042)),
        ("local_code_broad", make_broad_code(1_400_042, family=0)),
        ("local_code_contract", make_contract_code(3_200_042, style="prose")),
        ("local_chat", make_compositional_chat(16)),
        ("no_robots", make_compositional_chat(17)),
    ]
    with rows.open("w") as stream, order.open("w") as metadata:
        for source, task in examples:
            conv = task.reference_conversation
            assert conv is not None
            rendered = render_training_record(tok, conv)
            ids = rendered.record.body_ids
            mask = bytes(rendered.assistant_action_mask)
            wire = hashlib.sha256(struct.pack(f"<{len(ids)}H", *ids) + mask).hexdigest()
            messages = [{"role": t.role, "content": t.content} for t in conv.turns]
            row = {"id": task.task_id, "domain": task.domain, "source": source, "scored_tokens": sum(mask), "messages": messages}
            _ = stream.write(json.dumps(row) + "\n")
            _ = metadata.write(json.dumps([source, task.task_id, sum(mask), wire]) + "\n")
    return rows, order, tokenizer


def test_inert_census_covers_each_rendered_record_and_verifies_order(tmp_path: Path) -> None:
    rows, order, tok = _fixture(tmp_path)
    report = census(rows, order, tok)
    assert report["imports_skipped"] == 1
    assert report["executed"] is False
    assert cast("int", report["python_probes"]) >= 3
    original = order.read_text()
    data = [cast("tuple[str, str, int, str]", json.loads(line)) for line in original.splitlines()]
    assert report["scores"] == {src: n for src, _, n, _ in data[:-1]}
    expected = "".join(w for _, _, _, w in data[:-1])
    assert report["ordered_generated_wires_sha256"] == hashlib.sha256(expected.encode()).hexdigest()
    assert report["wire_sha256"] == hashlib.sha256(bytes.fromhex(expected + data[-1][-1])).hexdigest()
    for i in (0, -1):
        _ = order.write_text(original.replace(data[i][-1], "0" * 64))
        with pytest.raises(ValueError, match="Different rendered tokens or mask"):
            _ = census(rows, order, tok)
    _ = order.write_text(original.replace("local_chat", "no_robots"))
    with pytest.raises(ValueError, match="Different record"):
        _ = census(rows, order, tok)
    raw = rows.read_text()
    _ = order.write_text(original + original.splitlines(keepends=True)[0])
    _ = rows.write_text(raw + raw.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Repeated generated wire"):
        _ = census(rows, order, tok)
    _ = order.write_text(original)
    # A different unscored prompt leaves the assistant loss count unchanged.
    _ = rows.write_text(raw.replace('"content": "', '"content": "Revised ', 1))
    with pytest.raises(ValueError, match="Different rendered tokens or mask at position 1"):
        _ = census(rows, order, tok)
    _ = rows.write_text(raw.replace('"role": "assistant"', '"role": "user"'))
    with pytest.raises(ValueError, match="Malformed reader record at position 1"):
        _ = census(rows, order, tok)


class _Report(TypedDict):
    ordered_generated_wires_sha256: str
    tokenizer_sha256: str
    wire_sha256: str
    sources: dict[str, int]
    scores: dict[str, int]
    families: dict[str, dict[str, int]]
    python_probes: int
    python_examples: int


def test_archived_generated_coverage_and_isolated_controls() -> None:
    bundle = Path("configs/posttrain/sft_v9")
    proof = cast("dict[str, object]", json.loads((bundle / "template_checks.json").read_bytes()))
    coverage = cast("_Report", proof["rendered"])
    meta = cast("dict[str, object]", json.loads((bundle / "manifest.json").read_bytes()))
    old = cast("dict[str, object]", proof["preview_3"])
    assert old["input_sha256"] == meta["preview_sha256"]
    assert old["wire_sha256"] == meta["wire_sha256"]
    assert old["rendered_rows"] == meta["preview_rows"]
    assert old["tokenizer_sha256"] == meta["tokenizer_sha256"] == coverage["tokenizer_sha256"]
    assert old["wire_sha256"] != coverage["wire_sha256"]
    assert coverage["ordered_generated_wires_sha256"] == proof["ordered_wires_sha256"]
    assert coverage["sources"] == proof["by_source"]
    assert sum(coverage["sources"].values()) == proof["records"] == 63_738
    assert sum(coverage["scores"].values()) == proof["scored"] == 6_355_802
    assert {k: sum(v.values()) for k, v in coverage["families"].items()} == coverage["sources"]
    assert len(coverage["families"]["local_code_contract"]) == 15
    assert len(coverage["families"]["local_code_broad"]) == 18
    cpu = cast("dict[str, dict[str, object]]", proof["isolated_cpu"])
    probes = cast("dict[str, int]", cpu["code"]["coverage"])
    assert probes["hidden"] == coverage["python_probes"] == 48_432
    assert probes["agreement_examples"] == coverage["python_examples"] == 5262
    for name, count in (("code", 8121), ("tools", 1572)):
        result = cpu[name]
        assert result["positive"] == result["negative"] == count
        assert result["trials"] == 2
        assert result["seeds"] == [42, 43]
        assert result["cached"] is False
        settled = cast("dict[str, object]", result["settled"])
        assert settled["exceptions"] == settled["disagreement"] == 0
