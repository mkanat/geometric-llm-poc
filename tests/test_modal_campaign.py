"""Tests for Modal campaign budget admission, atomic JSON, hashing, pinned image, and container checks."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
import torch

from aro.train.modal_campaign import (
    DEFAULT_MAX_CONTAINERS,
    BudgetAdmissionRequest,
    atomic_write_json,
    build_pinned_modal_image,
    canonical_json_sha256,
    hash_model_tensors_sha256,
    sha256_file,
    verify_budget_admission,
    verify_zero_modal_containers,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_hashing_atomic_json_and_pinned_image(tmp_path: Path) -> None:
    assert DEFAULT_MAX_CONTAINERS == 50
    h1 = canonical_json_sha256({"b": 1, "a": 2})
    h2 = canonical_json_sha256({"a": 2, "b": 1})
    assert h1 == h2

    target = tmp_path / "nested" / "state.json"
    sha_written = atomic_write_json(target, {"k": [1, 2]})
    assert sha_written == sha256_file(target)
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": [1, 2]}

    # Cleanup on atomic write failure (unserializable payload or write error)
    bad_dir = tmp_path / "dir_as_file"
    bad_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        _ = atomic_write_json(bad_dir, {"x": 1})

    sd_a = {"w": torch.tensor([1.0, 2.0]), "scalar": torch.tensor(3.5), "non_tensor": "ignored"}
    sd_b = {"w": torch.tensor([1.0, 3.0]), "scalar": torch.tensor(3.5)}
    assert hash_model_tensors_sha256(sd_a) != hash_model_tensors_sha256(sd_b)
    assert hash_model_tensors_sha256(sd_a) == hash_model_tensors_sha256(
        {"w": torch.tensor([1.0, 2.0]), "scalar": torch.tensor(3.5)}
    )

    img = build_pinned_modal_image(extra_packages=("pyarrow",), smoke_imports=("torch", "numpy"))
    assert img is not None


def test_budget_admission_and_overflows() -> None:
    dec = verify_budget_admission(
        BudgetAdmissionRequest(
            paid_track_usd=1.0,
            outstanding_track_usd=0.5,
            proposed_raw_usd=1.0,
            track_cap_usd=3.0,
            combined_paid_usd=1.0,
            combined_outstanding_usd=0.5,
            combined_cap_usd=25.0,
            wave_cap_usd=10.0,
        )
    )
    assert math.isclose(dec.wave_reserved_usd, 1.2)
    assert dec.to_dict()["track_projected_usd"] == dec.track_projected_usd

    with pytest.raises(ValueError, match="non-negative"):
        _ = verify_budget_admission(
            BudgetAdmissionRequest(0.0, 0.0, -1.0, 3.0, 0.0, 0.0, 25.0)
        )
    with pytest.raises(RuntimeError, match="wave cap"):
        _ = verify_budget_admission(
            BudgetAdmissionRequest(0.0, 0.0, 9.0, 22.0, 0.0, 0.0, 25.0, wave_cap_usd=10.0)
        )
    with pytest.raises(RuntimeError, match="Track projected"):
        _ = verify_budget_admission(
            BudgetAdmissionRequest(2.0, 0.0, 1.0, 3.0, 2.0, 0.0, 25.0)
        )
    with pytest.raises(RuntimeError, match="Combined projected"):
        _ = verify_budget_admission(
            BudgetAdmissionRequest(10.0, 0.0, 5.0, 22.0, 20.0, 0.0, 25.0)
        )


def test_verify_zero_modal_containers_all_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    py = sys.executable
    ling, err = verify_zero_modal_containers(cmd=(py, "-c", "print('[]')"))
    assert ling == []
    assert err is None

    ling2, err2 = verify_zero_modal_containers(cmd=(py, "-c", 'print(\'[{"id":"c1"}]\')'))
    assert len(ling2) == 1
    assert err2 is not None
    assert "Lingering" in err2

    ling3, err3 = verify_zero_modal_containers(cmd=(py, "-c", "print('{}')"))
    assert ling3 == []
    assert err3 is not None
    assert "expected list" in err3

    ling4, err4 = verify_zero_modal_containers(cmd=(py, "-c", "print('not-json')"))
    assert ling4 == []
    assert err4 is not None
    assert "invalid JSON" in err4

    ling5, err5 = verify_zero_modal_containers(cmd=(py, "-c", "import sys; sys.stderr.write('boom'); sys.exit(2)"))
    assert ling5 == []
    assert err5 is not None
    assert "boom" in err5

    def _raise_oserror(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("missing binary")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    ling6, err6 = verify_zero_modal_containers(cmd=("nonexistent",))
    assert ling6 == []
    assert err6 is not None
    assert "missing binary" in err6
