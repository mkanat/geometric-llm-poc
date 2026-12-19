"""Behavior of the strict payload parsing helpers."""

from __future__ import annotations

import pytest

from aro.spec_parsing import parse_bool, parse_choice, reject_unknown_keys


def test_reject_unknown_keys_names_every_typo() -> None:
    reject_unknown_keys("Spec", {"steps": 1}, ("steps", "seed"))
    with pytest.raises(ValueError, match=r"\['seeed', 'stpes'\]"):
        reject_unknown_keys("Spec", {"stpes": 1, "seeed": 2}, ("steps", "seed"))


@pytest.mark.parametrize(
    ("val", "expected"),
    [(True, True), (False, False), ("true", True), ("False", False)],
)
def test_parse_bool_accepts_booleans_and_their_names(
    val: object, *, expected: bool
) -> None:
    assert parse_bool("flag", val) is expected


@pytest.mark.parametrize("val", ["yes", "0", 1, 0, None, ""])
def test_parse_bool_rejects_everything_else(val: object) -> None:
    with pytest.raises(TypeError, match="flag must be a boolean"):
        _ = parse_bool("flag", val)


def test_parse_choice() -> None:
    assert parse_choice("split", "dev", ("dev", "final")) == "dev"
    with pytest.raises(ValueError, match="Unsupported split 'fnial'"):
        _ = parse_choice("split", "fnial", ("dev", "final"))
