"""Strict helpers for parsing JSON job payloads into typed spec fields."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

type ModelKind = Literal["aro"]
MODEL_KINDS: tuple[ModelKind, ...] = ("aro",)


def reject_unknown_keys(
    name: str, raw: Mapping[str, object], known: Iterable[str]
) -> None:
    """Raise `ValueError` naming every key of `raw` not in `known`."""
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(f"Unknown {name} keys: {unknown}")


def parse_bool(name: str, val: object) -> bool:
    """Return `val` as a bool, accepting only booleans and the strings "true"/"false"."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lower = val.lower()
        if lower in {"true", "false"}:
            return lower == "true"
    raise TypeError(f"{name} must be a boolean, got {val!r}")


def parse_choice[T: str](name: str, val: object, allowed: tuple[T, ...]) -> T:
    """Return `val` if it is one of `allowed`, else raise `ValueError`."""
    for choice in allowed:
        if val == choice:
            return choice
    raise ValueError(f"Unsupported {name} {val!r}; expected one of {allowed}")
