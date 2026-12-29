"""Ensure calibration uses a disposable, measured and reloadable optimizer trajectory."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.nn_utils import backward_loss, seed_all
from aro.train import posttrain_calibration as calibration
from aro.train.posttrain_runner import build_posttrain_optimizer
from aro.train.posttrain_state import (
    BoundarySnapshot,
    capture_local_rng_state,
    save_boundary,
)

if TYPE_CHECKING:
    from pathlib import Path


def _model() -> AROLanguageModel:
    seed_all(962)
    return AROLanguageModel(AROLMConfig(
        vocab_size=48, max_seq_len=32, num_channels=4, spatial_dim=8,
        emergent_frame_dim=8, n_layers=2, n_heads=2, scalar_dim=16, scalar_ffn_hidden_dims=(32, 32),
        scalar_metric_head_dims=(8, 8), eod_token_id=0, readout_gap_version=2,
    ))


def _update(model: AROLanguageModel, opt: torch.optim.Optimizer) -> torch.Tensor:
    opt.zero_grad(set_to_none=False)
    sequence = torch.tensor([[0, 5, 6, 7, 8, 2]])
    scores = model.forward_action_log_probs(sequence[:, :-1], sequence[:, 1:])
    backward_loss(-scores.mean())
    _ = opt.step()
    return scores.detach()


def test_fresh_comparison_resets_and_exact_reload(tmp_path: Path) -> None:
    model = _model()
    params = list(model.parameters())
    opt = build_posttrain_optimizer(model, lr=3e-5)
    trial = calibration.SftCalibration(10.0)
    parity = calibration.UpdateParity(params, opt)
    parity.eager_logp.append(_update(model, opt))
    parity.finish_eager(clip=1.0)
    assert not opt.state
    trial.errors, trial.expected = parity.compare([_update(model, opt)], clip=1.0)
    assert all(error == 0 for error in trial.errors.values())
    assert not opt.state
    _ = _update(model, opt)
    trial.check_trajectory(params, opt)
    with pytest.raises(ValueError, match="fresh AdamW"):
        _ = calibration.UpdateParity(params, opt)
    for _ in range(3):
        _ = _update(model, opt)
    snapshot = BoundarySnapshot(
        stage="sft", step=4, policy_version=4, data_cursor=4, consumed_tokens=262144,
        scored_tokens=20, spend_usd=0.0, parent_sha256="parent", input_sha256="input", lineage_sha256="test",
    )
    saved = save_boundary(
        tmp_path, model, opt, snapshot, runs_root=None,
        per_rank_rng_states={"0": capture_local_rng_state(torch.device("cpu"))},
    )
    trial.reload(saved.resume_path, model, opt, rank=0, lineage="test", parent="parent", inputs="input")
    with pytest.raises(ValueError, match="timings"):
        _ = trial.evidence()
    trial.startup_s, trial.boundary_s, trial.step_s = 11.5, 0.2, [3.0, 2.0, 2.1, 2.2]
    assert trial.evidence()["diagnostics_exact"] is True
    expected = calibration.ExactUpdate.capture(params, opt)
    _ = cast("torch.Tensor", opt.state[params[0]]["exp_avg"]).add_(1.0)
    with pytest.raises(ValueError, match="AdamW state diverged"):
        expected.verify(params, opt)


def test_resumed_controls_preserve_every_adam_moment_and_cursor(tmp_path: Path) -> None:
    model = _model()
    params = list(model.parameters())
    opt = build_posttrain_optimizer(model, lr=3e-5)
    _ = _update(model, opt)
    before = calibration.ExactUpdate.capture(params, opt)
    with pytest.raises(ValueError, match="optimizer cursor"):
        _ = calibration.UpdateParity(params, opt, resume_step=2)
    parity = calibration.UpdateParity(params, opt, resume_step=1)
    trial = calibration.SftCalibration(10.0, start_step=1)
    parity.eager_logp.append(_update(model, opt))
    parity.finish_eager(clip=1.0)
    before.verify(params, opt)
    trial.errors, trial.expected = parity.compare([_update(model, opt)], clip=1.0)
    before.verify(params, opt)
    assert all(error == 0 for error in trial.errors.values())
    _ = _update(model, opt)
    trial.check_trajectory(params, opt)
    for _ in range(3):
        _ = _update(model, opt)
    snap = BoundarySnapshot(
        stage="sft", step=5, policy_version=5, data_cursor=5, consumed_tokens=5 * 65536,
        scored_tokens=25, spend_usd=0.0, parent_sha256="parent", input_sha256="input", lineage_sha256="next",
    )
    saved = save_boundary(
        tmp_path, model, opt, snap, runs_root=None, per_rank_rng_states={"0": capture_local_rng_state(torch.device("cpu"))},
    )
    trial.reload(saved.resume_path, model, opt, rank=0, lineage="next", parent="parent", inputs="input")


@pytest.mark.parametrize("defect", ["gradient", "score", "delta", "shape"])
def test_eager_parity_rejects_changed_signal(defect: str) -> None:
    model = _model()
    opt = build_posttrain_optimizer(model, lr=3e-5)
    parity = calibration.UpdateParity(list(model.parameters()), opt)
    parity.eager_logp.append(_update(model, opt))
    parity.finish_eager(clip=1.0)
    scores = _update(model, opt)
    if defect == "shape":
        scores = scores[:, :1]
    elif defect == "score":
        scores += 0.5
    elif defect == "delta":
        _ = model.token_emb.detach().add_(0.1)
    else:
        assert model.token_emb.grad is not None
        _ = model.token_emb.grad.fill_(20.0)
    with pytest.raises(ValueError, match=r"SFT (?:action count|.*failed)"):
        _ = parity.compare([scores], clip=1.0)


def test_trial_uses_slowest_replica_per_warm_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "resume.pt"
    with pytest.raises(ValueError, match="ranks"):
        _ = calibration.trial_summary(path, [])
    records: list[dict[str, object]] = [{
        "rank": rank, "startup_s": 10.0, "boundary_s": 3.0, "reload_s": 3.0, "step_s": [3.0, 1.0, 2.0, 1.0],
        "peak_allocated_bytes": 55 << 30, "peak_reserved_bytes": 62 << 30, "device_bytes": 80 << 30,
        "errors": dict.fromkeys(calibration.PARITY_LIMITS, 0.0), "diagnostics_exact": True,
    } for rank in range(4)]
    records[3]["step_s"] = [4.0, 2.0, 1.0, 1.0]
    root = tmp_path / "probes" / "segment"
    root.mkdir(parents=True)
    for step in (0, 4):
        _ = (root / f"{step}.json").write_text('{"sim":{"max_error":0.000009}}')
    log: dict[str, object] = {
        "segment_id": "segment", "lineage": {"execution": "hopper-bf16-test"},
        "probe_reports": [{"step": i, "elapsed_s": i + 1, "path": f"{i}.json"} for i in (0, 4)],
    }

    def _verified(_path: Path) -> dict[str, object]:
        return log

    monkeypatch.setattr(calibration, "validate_sft_boundary", _verified)
    out = calibration.trial_summary(path, records)
    assert out["startup_s"] == pytest.approx(14.0)
    assert out["warm_steps_s"] == [2.0, 2.0, 1.0]
    assert out["short_sft_pos_per_s"] == pytest.approx(3 * 16_384 / 5)
    assert out["probe_s"] == 5
    assert out["sim_max"] == pytest.approx(0.000009)
    for defect, bad in (
        ("rank", 0), ("peak_allocated_bytes", 70 << 30), ("peak_reserved_bytes", 81 << 30),
        ("boundary_s", float("nan")), ("errors", {}), ("errors", dict.fromkeys(calibration.PARITY_LIMITS, 1.0)),
        ("step_s", [1, 2, 3]), ("reload_s", -1), ("device_bytes", None), ("diagnostics_exact", False),
    ):
        with pytest.raises(ValueError, match=r"rank|peak memory"):
            _ = calibration.trial_summary(path, [*records[:3], {**records[3], defect: bad}])
