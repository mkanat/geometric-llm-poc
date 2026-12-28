"""Frozen retention rosters and exact NLL accounting, including cache replay."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest

from aro.data.benchmark_registry import stable_json_sha256
from aro.train.posttrain_eval import EvalPanel, StageEvalReport
from aro.train.posttrain_retention import (
    RetentionInputs,
    freeze_retention_inputs,
    persist_retention,
    pinned_public_items,
    retention_receipt,
    validate_retention,
)
from tests.tiny_tokenizer import train_tiny_tokenizer

if TYPE_CHECKING:
    from pathlib import Path


def _fixture() -> tuple[RetentionInputs, StageEvalReport, dict[str, object]]:
    manifest: dict[str, object] = {"long_input_lengths": (2, 4), "panel": "dev"}
    sizes = {
        "raw": ((5, 20), (4, 10)), "long": ((1, 2), (1, 5)),
        "wikitext103": ((32, 120),), "lambada_openai": ((2, 5),),
    }
    frozen = RetentionInputs(
        manifest, stable_json_sha256(manifest), sizes, {"piqa": 2, "wikitext103": 1, "lambada_openai": 1},
    )
    report = StageEvalReport(
        "sft", "a" * 64, "dev", "b" * 64, "dev", {}, (),
        public_macro=0.75, raw_bpb=18 / (30 * math.log(2)), raw_nll_sum=18.0,
        raw_scored_targets=9, raw_scored_utf8_bytes=30, raw_window_nll_sums=(10.0, 8.0),
        long_context_doc_count=2, long_context_intact_nll={2: 1.5, 4: 1.0},
        long_context_corrupted_nll={2: 1.75, 4: 2.0},
        long_window_nll_sums={
            "intact_2": (1.0, 2.0), "intact_4": (0.5, 1.5), "corrupted_2": (1.5, 2.0), "corrupted_4": (1.5, 2.5),
        },
    )
    wiki = {str(n): [32.0] for n in (128, 256, 512, 1024)}
    bpb = 32 / (120 * math.log(2))
    details: dict[str, object] = {
        "scored_tasks": ["piqa", "wikitext103", "lambada_openai"], "truncated_by_deadline": False,
        "lambada_nll_sums": [4.0], "wiki_nll_sums": wiki, "wikitext103_bpb": bpb,
        "metrics": {
            "piqa": {"acc_norm": 0.5, "acc": 1.0, "n_examples": 2},
            "lambada_openai": {
                "acc": 1.0, "n_examples": 1, "nll_sum": 4.0, "bpb": 4 / (5 * math.log(2)),
                "target_tokens": 2, "target_utf8_bytes": 5,
            },
            "wikitext103": {
                "n_docs": 1, "tail_tokens_per_doc": 32, "total_targets": 32, "total_utf8_bytes": 120,
                "lengths": {k: {"nll_on_sum": 32, "bpb_on": bpb} for k in wiki},
            },
        },
    }
    return frozen, report, details


def test_frozen_inputs_refuse_missing_assets_and_self_certified_caches(tmp_path: Path) -> None:
    tok = train_tiny_tokenizer(["user assistant"])
    panel = EvalPanel("dev", "dev", ())
    tok_path = tmp_path / "tokenizer.json"
    for path in (None, tok_path):
        with pytest.raises(ValueError, match="B01"):
            _ = freeze_retention_inputs(panel, tok, path, tmp_path, max_examples=128, sandbox="modal", runtime="cpu")
    with pytest.raises(ValueError, match="public retention limit"):
        _ = freeze_retention_inputs(
            replace(panel, panel_kind="locked"), tok, tok_path, tmp_path, max_examples=1, sandbox="modal", runtime="cpu"
        )
    path = tmp_path / "piqa.json"
    with pytest.raises(ValueError, match="Missing pinned"):
        _ = pinned_public_items(path, "piqa")
    items = [{"prompt": "truncated"}]
    _ = path.write_text(json.dumps({"items": items, "task": "piqa", "sha256": stable_json_sha256(items)}))
    with pytest.raises(ValueError, match="Wrong public benchmark"):
        _ = pinned_public_items(path, "piqa")


def test_recompute_bpb_and_reject_spliced_or_changed_evidence(tmp_path: Path) -> None:
    inputs, report, details = _fixture()
    saved = persist_retention(tmp_path, inputs, report, details)
    validate_retention(tmp_path, inputs, saved)
    assert persist_retention(tmp_path, inputs, report, details) == saved
    obj = retention_receipt(inputs, report, details)
    cells = cast("dict[str, dict[str, object]]", obj["cells"])
    assert cells["intact_2"]["bytes"] == 7
    assert cells["corrupted_4"]["bpb"] == pytest.approx(4 / (7 * math.log(2)))
    assert cells["raw"]["nll"] == 2
    with pytest.raises(ValueError, match="another panel or checkpoint"):
        validate_retention(tmp_path, inputs, replace(saved, checkpoint_sha256="c" * 64))
    with pytest.raises(ValueError, match="another panel or checkpoint"):
        validate_retention(tmp_path, inputs, replace(saved, raw_window_nll_sums=(8.0, 10.0)))
    _ = (tmp_path / f"{saved.retention_sha256}.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        validate_retention(tmp_path, inputs, saved)
    with pytest.raises(ValueError, match="changed"):
        _ = persist_retention(tmp_path, inputs, report, details)


def test_refuse_incomplete_cells_bad_totals_and_nonfinite_losses() -> None:
    inputs, report, details = _fixture()
    for other, reason in (
        (replace(report, truncated_by_deadline=True), "Truncated"),
        (replace(report, raw_scored_utf8_bytes=31), "denominators"),
        (replace(report, raw_bpb=0.0), "raw BPB"),
        (replace(report, raw_window_nll_sums=(math.inf, 0.0)), "per-document"),
        (replace(report, raw_window_nll_sums=(-1.0, 19.0)), "per-document"),
        (replace(report, long_context_doc_count=1), "document count"),
        (replace(report, long_context_corrupted_nll={2: 1.75}), "long-context cells"),
        (replace(report, long_window_nll_sums={}), "long-context evidence"),
        (replace(report, public_macro=0.5), "public_macro"),
        (replace(report, long_context_intact_nll={2: 1.0, 4: 1.0}), "intact_2"),
    ):
        with pytest.raises(ValueError, match=reason):
            _ = retention_receipt(inputs, other, details)
    empty_wiki: dict[str, list[float]] = {}
    for changes, reason in (
        ({"scored_tasks": ["piqa"]}, "Incomplete retention suite"),
        ({"wiki_nll_sums": empty_wiki}, "Incomplete WikiText"),
        ({"truncated_by_deadline": True}, "Incomplete retention suite"),
        ({"lambada_nll_sums": [5.0]}, "nll_sum"),
        ({"wikitext103_bpb": 0.1}, "wiki longest BPB"),
    ):
        with pytest.raises(ValueError, match=reason):
            _ = retention_receipt(inputs, report, {**details, **changes})
