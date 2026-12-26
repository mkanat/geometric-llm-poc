"""Small published post-training releases, shared by the post-training tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aro.data.posttrain_data import build_shards, publish_complete_marker, verify_build

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from tokenizers import Tokenizer

    from aro.data.posttrain_data import (
        PostTrainBuildRecipe,
        PostTrainManifest,
        PostTrainRow,
    )
    from aro.data.posttrain_sources import PreferencePair


def build_release(  # noqa: PLR0913
    rows: Sequence[PostTrainRow],
    recipe: PostTrainBuildRecipe,
    tok: Tokenizer,
    out_dir: Path,
    *,
    pairs: Sequence[PreferencePair] = (),
    pref_slot_len: int = 2048,
    tokenizer_sha256: str = "0" * 64,
    is_fixture: bool = False,
) -> PostTrainManifest:
    """Build, verify the staged shards, write a receipt, then publish, in the order the production builder uses."""
    manifest = build_shards(
        rows,
        recipe,
        tok,
        out_dir,
        pairs=pairs,
        pref_slot_len=pref_slot_len,
        tokenizer_sha256=tokenizer_sha256,
        is_fixture=is_fixture,
    )
    assert verify_build(out_dir, require_complete=False) == manifest
    _ = (out_dir / "build_receipt.json").write_text('{"cost_usd": 0.0}', encoding="utf-8")
    _ = publish_complete_marker(out_dir)
    return manifest
