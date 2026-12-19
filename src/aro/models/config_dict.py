"""Strict construction of frozen config dataclasses from serialized dictionaries."""

from __future__ import annotations

import types
from dataclasses import MISSING, fields
from typing import (
    TYPE_CHECKING,
    Literal,
    TypeAliasType,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _coerce(name: str, hint: object, val: object) -> object:
    if isinstance(hint, TypeAliasType):
        return _coerce(name, cast("object", hint.__value__), val)
    origin = get_origin(hint)
    args = cast("tuple[object, ...]", get_args(hint))
    if origin is Literal:
        allowed = args
        if not isinstance(val, str) or val not in allowed:
            raise ValueError(f"Unsupported {name} {val!r}; expected one of {allowed}")
        return val
    if origin is types.UnionType:
        if val is None and type(None) in args:
            return None
        (inner,) = (a for a in args if a is not type(None))
        return _coerce(name, inner, val)
    if origin is tuple:
        if not isinstance(val, (list, tuple)):
            raise TypeError(f"{name} must be a sequence, got {val!r}")
        return tuple(_coerce(name, args[0], v) for v in cast("Sequence[object]", val))
    return _coerce_scalar(name, hint, val)


def _coerce_scalar(name: str, hint: object, val: object) -> object:
    if hint is bool:
        if not isinstance(val, bool):
            raise TypeError(f"{name} must be a boolean, got {val!r}")
        return val
    if hint is int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an integer, got {val!r}")
        return val
    if hint is float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{name} must be a number, got {val!r}")
        return float(val)
    raise TypeError(f"Unsupported annotation for {name}: {hint!r}")


def config_from_dict[C](
    cls: type[C],
    raw: Mapping[str, object],
    *,
    type_names: Mapping[str, object] | None = None,
    retired: Mapping[str, object] | None = None,
) -> C:
    """Build dataclass `cls` from `raw`, validating every value against its annotation.

    Missing keys take the dataclass default. Unknown keys and unknown `Literal` values raise
    `ValueError`; values of the wrong type raise `TypeError`. `type_names` resolves
    annotation names imported only for type checking. `retired` maps removed keys to the only
    value they may still hold (`None` accepts any value), so archived configs that left a
    retired feature off still load.
    """
    retired = retired or {}
    hints = cast(
        "dict[str, object]", get_type_hints(cls, localns=dict(type_names or {}))
    )
    cls_fields = {f.name: f for f in fields(cls)}  # pyright: ignore[reportArgumentType]
    unknown = sorted(set(raw) - set(cls_fields) - set(retired))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {unknown}")
    for key, inert in retired.items():
        if key in raw and inert is not None and raw[key] != inert:
            raise ValueError(
                f"Retired {cls.__name__} key {key}={raw[key]!r} is no longer supported"
            )
    kwargs: dict[str, object] = {}
    for name, fld in cls_fields.items():
        if name in raw:
            kwargs[name] = _coerce(name, hints[name], raw[name])
        elif fld.default is MISSING and fld.default_factory is MISSING:
            raise ValueError(f"Missing required {cls.__name__} key {name!r}")
    return cls(**kwargs)
