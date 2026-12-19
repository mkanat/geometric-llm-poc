"""Tests for Modal campaign budget admission, atomic JSON, hashing, pinned image, and container checks."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import modal
import pytest
import torch

from aro.train.modal_campaign import (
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


def test_canonical_json_hash_ignores_key_order_but_not_values() -> None:
    assert canonical_json_sha256(
        {"b": 1, "a": {"y": 2, "x": 3}}
    ) == canonical_json_sha256({"a": {"x": 3, "y": 2}, "b": 1})
    assert canonical_json_sha256({"a": 1}) != canonical_json_sha256({"a": 2})


def test_atomic_write_json_round_trips_and_returns_file_hash(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state.json"
    sha_written = atomic_write_json(target, {"k": [1, 2]})
    assert sha_written == sha256_file(target)
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": [1, 2]}

    # Overwriting replaces the content in place.
    _ = atomic_write_json(target, {"k": [3]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"k": [3]}
    assert sorted(p.name for p in target.parent.iterdir()) == ["state.json"]


def test_atomic_write_json_failure_leaves_no_temp_files(tmp_path: Path) -> None:
    occupied = tmp_path / "dir_as_file"
    occupied.mkdir()
    with pytest.raises(IsADirectoryError):
        _ = atomic_write_json(occupied, {"x": 1})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dir_as_file"]

    with pytest.raises(TypeError):
        _ = atomic_write_json(tmp_path / "bad.json", {"x": object()})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dir_as_file"]


def test_model_tensor_hash_covers_values_shape_and_dtype_only() -> None:
    base = {"w": torch.tensor([1.0, 2.0]), "scalar": torch.tensor(3.5)}
    h_base = hash_model_tensors_sha256(base)
    # Non-tensor entries and insertion order do not affect the hash.
    assert (
        hash_model_tensors_sha256(
            {"scalar": torch.tensor(3.5), "w": torch.tensor([1.0, 2.0]), "note": "x"}
        )
        == h_base
    )
    assert hash_model_tensors_sha256({**base, "w": torch.tensor([1.0, 3.0])}) != h_base
    assert (
        hash_model_tensors_sha256({**base, "w": torch.tensor([[1.0, 2.0]])}) != h_base
    )
    assert (
        hash_model_tensors_sha256(
            {**base, "w": torch.tensor([1.0, 2.0], dtype=torch.float64)}
        )
        != h_base
    )


def test_pinned_modal_image_definition_builds() -> None:
    img = build_pinned_modal_image(
        extra_packages=("pyarrow",), smoke_imports=("torch", "numpy")
    )
    assert isinstance(img, modal.Image)


def test_budget_admission_reserves_multiplier_against_every_cap() -> None:
    dec = verify_budget_admission(
        BudgetAdmissionRequest(
            paid_track_usd=1.0,
            outstanding_track_usd=0.5,
            proposed_raw_usd=1.0,
            track_cap_usd=3.0,
            combined_paid_usd=4.0,
            combined_outstanding_usd=0.5,
            combined_cap_usd=25.0,
            wave_cap_usd=10.0,
        )
    )
    assert dec.wave_reserved_usd == pytest.approx(1.2)
    assert dec.track_projected_usd == pytest.approx(2.7)
    assert dec.combined_projected_usd == pytest.approx(5.7)
    assert dec.to_dict()["track_projected_usd"] == pytest.approx(2.7)

    # A projection exactly at the cap is admitted.
    at_cap = verify_budget_admission(
        BudgetAdmissionRequest(0.0, 0.0, 2.5, 3.0, 0.0, 0.0, 3.0, wave_cap_usd=3.0)
    )
    assert at_cap.track_projected_usd == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("req", "err", "match"),
    [
        (
            BudgetAdmissionRequest(0.0, 0.0, -1.0, 3.0, 0.0, 0.0, 25.0),
            ValueError,
            "non-negative",
        ),
        (
            BudgetAdmissionRequest(
                0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 25.0, reserve_mult=0.5
            ),
            ValueError,
            "reserve_mult",
        ),
        (
            BudgetAdmissionRequest(
                0.0, 0.0, 9.0, 22.0, 0.0, 0.0, 25.0, wave_cap_usd=10.0
            ),
            RuntimeError,
            "wave cap",
        ),
        (
            BudgetAdmissionRequest(2.0, 0.0, 1.0, 3.0, 2.0, 0.0, 25.0),
            RuntimeError,
            "Track projected",
        ),
        (
            BudgetAdmissionRequest(10.0, 0.0, 5.0, 22.0, 20.0, 0.0, 25.0),
            RuntimeError,
            "Combined projected",
        ),
    ],
)
def test_budget_admission_rejects_overflow(
    req: BudgetAdmissionRequest, err: type[Exception], match: str
) -> None:
    with pytest.raises(err, match=match):
        _ = verify_budget_admission(req)


def _py(code: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code)


def test_zero_modal_containers_reports_clean_shutdown() -> None:
    assert verify_zero_modal_containers(cmd=_py("print('[]')")) == ([], None)


def test_zero_modal_containers_reports_lingering_containers() -> None:
    lingering, err = verify_zero_modal_containers(cmd=_py('print(\'[{"id": "c1"}]\')'))
    assert lingering == [{"id": "c1"}]
    assert err is not None
    assert "Lingering" in err


@pytest.mark.parametrize(
    ("cmd", "match"),
    [
        (_py("print('{}')"), "expected list"),
        (_py("print('not-json')"), "invalid JSON"),
        (_py("import sys; sys.stderr.write('boom'); sys.exit(2)"), "boom"),
        (("/nonexistent/modal-binary",), "failed"),
    ],
)
def test_zero_modal_containers_fails_closed_on_errors(
    cmd: tuple[str, ...], match: str
) -> None:
    lingering, err = verify_zero_modal_containers(cmd=cmd)
    assert lingering == []
    assert err is not None
    assert match in err
