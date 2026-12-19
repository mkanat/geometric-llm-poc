"""Tests for strict config parsing and the canonical model checkpoint loader."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.models.checkpoint import build_model, load_checkpoint
from aro.models.config_dict import config_from_dict
from aro.nn_utils import seed_all

if TYPE_CHECKING:
    from aro.models.checkpoint import LanguageModel

_ARO_CFG = AROLMConfig(
    vocab_size=32,
    max_seq_len=16,
    num_channels=6,
    spatial_dim=4,
    n_layers=1,
    n_heads=2,
    scalar_dim=8,
)
_GPT_CFG = GPTConfig(
    vocab_size=32, max_seq_len=16, d_model=16, n_layers=1, n_heads=2, ffn_mult=2
)


def _model(kind: str) -> LanguageModel:
    seed_all(5)
    if kind == "aro":
        return AROLanguageModel(_ARO_CFG)
    return StandardGPTBaseline(_GPT_CFG)


def _save(path: Path, kind: str | None, model: LanguageModel, **extra: object) -> Path:
    payload: dict[str, object] = {
        "model_cfg": asdict(model.cfg),
        "state_dict": model.state_dict(),
        **extra,
    }
    if kind is not None:
        payload["model_kind"] = kind
    torch.save(payload, path)
    return path


@pytest.mark.parametrize("kind", ["aro", "gpt"])
def test_fp64_checkpoint_loads_in_fp64_with_identical_outputs(
    tmp_path: Path, kind: str
) -> None:
    model = _model(kind).double().eval()
    loaded = load_checkpoint(_save(tmp_path / "m.pt", kind, model, step=3))
    assert loaded.kind == kind
    assert type(loaded.model) is type(model)
    assert not loaded.model.training
    assert loaded.payload["step"] == 3
    for name, tensor in cast(
        "dict[str, torch.Tensor]", loaded.model.state_dict()
    ).items():
        assert tensor.dtype == torch.float64 or not tensor.is_floating_point(), name
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.model.forward(ids), model.forward(ids), rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("kind", ["aro", "gpt"])
def test_explicit_dtype_is_honored(tmp_path: Path, kind: str) -> None:
    model = _model(kind).double().eval()
    path = _save(tmp_path / "m.pt", kind, model)
    model32 = load_checkpoint(path, dtype=torch.float32).model
    assert model32.token_emb.dtype == torch.float32
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        out32, out64 = model32.forward(ids), model.forward(ids)
    assert out32.dtype == torch.float32
    torch.testing.assert_close(out32.double(), out64, rtol=0.0, atol=1e-4)


def test_open_stream_loads(tmp_path: Path) -> None:
    path = _save(tmp_path / "m.pt", "aro", _model("aro"))
    with path.open("rb") as stream:
        assert isinstance(load_checkpoint(stream).model, AROLanguageModel)


def test_unknown_config_value_or_key_is_rejected(tmp_path: Path) -> None:
    model = _model("aro")
    for override, match in (
        ({"attn_kernel": "exp_rbff"}, "attn_kernel"),
        ({"gate_mode": "sigmoid"}, "gate_mode"),
        ({"projection_precision": "bf16_b"}, "projection_precision"),
        ({"time_ruler_mode": "cubic"}, "time_ruler_mode"),
        ({"readout_mod": "alg_gap"}, "Unknown AROLMConfig keys"),
    ):
        path = tmp_path / "bad.pt"
        torch.save(
            {
                "model_kind": "aro",
                "model_cfg": {**asdict(model.cfg), **override},
                "state_dict": model.state_dict(),
            },
            path,
        )
        with pytest.raises(ValueError, match=match):
            _ = load_checkpoint(path)


def test_kind_is_checked_and_required(tmp_path: Path) -> None:
    gpt_path = _save(tmp_path / "gpt.pt", "gpt", _model("gpt"))
    with pytest.raises(ValueError, match="Expected a 'aro' checkpoint"):
        _ = load_checkpoint(gpt_path, kind="aro")
    bare = _save(tmp_path / "bare.pt", None, _model("aro"))
    with pytest.raises(ValueError, match="no model_kind"):
        _ = load_checkpoint(bare)
    assert isinstance(load_checkpoint(bare, kind="aro").model, AROLanguageModel)


def test_mixed_float_dtypes_need_an_explicit_dtype(tmp_path: Path) -> None:
    model = _model("gpt")
    state = dict(cast("dict[str, torch.Tensor]", model.state_dict()))
    state["token_emb"] = state["token_emb"].double()
    path = tmp_path / "mixed.pt"
    torch.save(
        {"model_kind": "gpt", "model_cfg": asdict(model.cfg), "state_dict": state}, path
    )
    with pytest.raises(ValueError, match="mixes floating dtypes"):
        _ = load_checkpoint(path)
    loaded = load_checkpoint(path, dtype=torch.float32).model
    assert loaded.token_emb.dtype == torch.float32


def test_checkpoints_with_pickled_objects_are_refused(tmp_path: Path) -> None:
    path = _save(tmp_path / "obj.pt", "aro", _model("aro"), where=Path("/x"))
    with pytest.raises(Exception, match="weights_only"):
        _ = load_checkpoint(path)


def test_build_model_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="Unsupported model_kind"):
        _ = build_model("rnn", {})


def test_aro_config_missing_keys_take_dataclass_defaults() -> None:
    cfg = AROLMConfig.from_dict({"vocab_size": 32})
    assert cfg == AROLMConfig(vocab_size=32)
    raw = asdict(_ARO_CFG)
    assert AROLMConfig.from_dict(raw) == _ARO_CFG
    with pytest.raises(
        ValueError, match="Missing required AROLMConfig key 'vocab_size'"
    ):
        _ = AROLMConfig.from_dict({})


def test_aro_config_type_checks_values() -> None:
    with pytest.raises(TypeError, match="use_witness must be a boolean"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "use_witness": 1})
    with pytest.raises(TypeError, match="n_layers must be an integer"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "n_layers": "2"})
    with pytest.raises(TypeError, match="scalar_metric_head_dims must be a sequence"):
        _ = AROLMConfig.from_dict({"vocab_size": 32, "scalar_metric_head_dims": 4})
    cfg = AROLMConfig.from_dict(
        {
            "vocab_size": 32,
            "n_layers": 2,
            "dropout": 0,
            "scalar_ffn_hidden_dims": [8, 4],
            "eod_token_id": None,
        }
    )
    assert isinstance(cfg.dropout, float)
    assert math.isclose(cfg.dropout, 0.0, abs_tol=0.0)
    assert cfg.scalar_ffn_hidden_dims == (8, 4)


def test_aro_config_accepts_retired_features_only_when_off() -> None:
    archived = {
        "vocab_size": 32,
        "local_ctx_compat_mode": "none",
        "local_ctx_compat_dim": 16,
        "local_ctx_compat_ramp_scale": 32.0,
    }
    assert AROLMConfig.from_dict(archived) == AROLMConfig(vocab_size=32)
    with pytest.raises(
        ValueError, match="Retired AROLMConfig key local_ctx_compat_mode"
    ):
        _ = AROLMConfig.from_dict({**archived, "local_ctx_compat_mode": "additive"})


def test_config_from_dict_rejects_non_numeric_floats_and_unsupported_annotations() -> (
    None
):
    with pytest.raises(TypeError, match="dropout must be a number"):
        _ = GPTConfig.from_dict({"vocab_size": 8, "dropout": "0.1"})

    @dataclass(frozen=True)
    class _Named:
        name: str

    with pytest.raises(TypeError, match="Unsupported annotation for name"):
        _ = config_from_dict(_Named, {"name": "x"})


def test_gpt_config_from_dict_is_strict() -> None:
    assert GPTConfig.from_dict(asdict(_GPT_CFG)) == _GPT_CFG
    assert GPTConfig.from_dict({"vocab_size": 8}) == GPTConfig(vocab_size=8)
    with pytest.raises(ValueError, match="Unknown GPTConfig keys"):
        _ = GPTConfig.from_dict({"vocab_size": 8, "d_modle": 16})
    with pytest.raises(TypeError, match="d_model must be an integer"):
        _ = GPTConfig.from_dict({"vocab_size": 8, "d_model": 16.0})


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"n_heads": 3}, "even n_heads"),
        ({"midpoint_refinement": True}, "midpoint_refinement requires"),
        ({"attn_weight_norm": "softmax"}, "attn_weight_norm='softmax' requires"),
        ({"emergent_frame_dim": 9}, "emergent_frame_dim"),
        ({"scalar_ffn_hidden_dims": [8]}, "scalar_ffn_hidden_dims length"),
        ({"scalar_metric_head_dims": [4, 0]}, "scalar_metric_head_dims must be positive"),
        ({"vocab_size": 8}, "must exceed the emergent frame dimension"),
        (
            {
                "use_recursive_mediator": True,
                "recursive_channels": 6,
                "recursive_struct_heads": 4,
            },
            "divisible",
        ),
    ],
)
def test_unbuildable_aro_configs_fail_at_parse_time(
    overrides: dict[str, object], match: str
) -> None:
    base: dict[str, object] = {
        "vocab_size": 64,
        "num_channels": 8,
        "spatial_dim": 8,
        "n_layers": 2,
        "n_heads": 2,
        "scalar_dim": 16,
    }
    _ = AROLMConfig.from_dict(base)
    with pytest.raises(ValueError, match=match):
        _ = AROLMConfig.from_dict({**base, **overrides})
