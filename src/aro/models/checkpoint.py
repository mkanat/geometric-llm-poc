"""Canonical construction and checkpoint loading for ARO and GPT language models.

Every checkpoint written by the training, scaling and adaptation runners is a plain
`torch.save` dictionary holding `model_kind` (`"aro"` or `"gpt"`), `model_cfg`
(`dataclasses.asdict` of the config) and `state_dict`, plus JSON-like metadata. It loads with
`torch.load(weights_only=True)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, BinaryIO, Literal, cast

import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from torch import Tensor

type ModelKind = Literal["aro", "gpt"]
type LanguageModel = AROLanguageModel | StandardGPTBaseline


def build_model(kind: str, cfg: Mapping[str, object]) -> LanguageModel:
    """Instantiate an untrained model of `kind` from a serialized config, validated strictly."""
    if kind == "aro":
        return AROLanguageModel(AROLMConfig.from_dict(cfg))
    if kind == "gpt":
        return StandardGPTBaseline(GPTConfig.from_dict(cfg))
    raise ValueError(f"Unsupported model_kind {kind!r}; expected 'aro' or 'gpt'")


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """A model restored in eval mode, its kind, and the full checkpoint payload."""

    model: LanguageModel
    kind: ModelKind
    payload: dict[str, object]


def _stored_float_dtype(state: Mapping[str, Tensor]) -> torch.dtype:
    dtypes = {t.dtype for t in state.values() if t.is_floating_point()}
    if len(dtypes) > 1:
        names = sorted(str(d) for d in dtypes)
        raise ValueError(
            f"Checkpoint mixes floating dtypes {names}; pass an explicit dtype"
        )
    return dtypes.pop() if dtypes else torch.float32


def load_checkpoint(
    source: Path | BinaryIO,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    kind: ModelKind | None = None,
) -> LoadedCheckpoint:
    """Load a model checkpoint, keeping its stored floating dtype unless `dtype` is given.

    `kind` names the expected model kind; it is required only for payloads without
    `model_kind`, and a payload whose kind differs raises `ValueError`.
    """
    payload = cast(
        "dict[str, object]", torch.load(source, map_location="cpu", weights_only=True)
    )
    stored_kind = payload.get("model_kind", kind)
    if stored_kind is None:
        raise ValueError("Checkpoint has no model_kind; pass kind explicitly")
    if kind is not None and stored_kind != kind:
        raise ValueError(f"Expected a {kind!r} checkpoint, got {stored_kind!r}")
    state = cast("dict[str, Tensor]", payload["state_dict"])
    model = build_model(
        str(stored_kind), cast("dict[str, object]", payload["model_cfg"])
    )
    target_dtype = _stored_float_dtype(state) if dtype is None else dtype
    model = model.to(device=torch.device(device), dtype=target_dtype)
    _ = model.load_state_dict(state, strict=True)
    _ = model.eval()
    return LoadedCheckpoint(
        model=model, kind="aro" if stored_kind == "aro" else "gpt", payload=payload
    )
