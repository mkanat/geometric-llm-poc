"""Tests for FP64 precision infrastructure, exact-loss parity, checkpoint loading, and Modal helpers."""

from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    from aro.train.scaling_runner import ScalingJobSpec

import modal
import pytest
import torch
from torch import nn

from aro.geometry import alg_gap_log_probs, alg_gap_nll
from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import (
    backward_loss,
    configure_highest_precision,
    module_device,
    peak_vram_mib,
    resolve_device,
    resolve_precision_dtype,
    seed_all,
)
from aro.train.modal_train import (
    build_modal_image,
    configure_triton_libdevice,
    load_portable_compile_cache,
    portable_compile_cache_key,
    save_portable_compile_cache,
)
from aro.train.train_lm import (
    CudaGraphStepRunner,
    save_model_checkpoint,
)


def test_highest_precision_disables_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    configure_highest_precision()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.get_float32_matmul_precision() == "highest"


def test_device_and_dtype_helpers() -> None:
    assert resolve_precision_dtype("fp64") == torch.float64
    assert resolve_precision_dtype("fp32") == torch.float32
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto") == torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    assert module_device(nn.Identity()) == torch.device("cpu")
    assert module_device(nn.Linear(2, 2, dtype=torch.float64)) == torch.device("cpu")
    assert peak_vram_mib(torch.device("cpu")) == pytest.approx(0.0)


def test_seed_all_makes_global_sampling_reproducible() -> None:
    seed_all(7)
    first = torch.randn(4)
    seed_all(7)
    assert torch.equal(torch.randn(4), first)
    seed_all(8)
    assert not torch.equal(torch.randn(4), first)


def test_modal_image_definition_builds() -> None:
    assert isinstance(build_modal_image(), modal.Image)


def _tiny_aro_cfg(*, eod_token_id: int | None = 0) -> AROLMConfig:
    return AROLMConfig(
        vocab_size=32,
        max_seq_len=16,
        num_channels=6,
        spatial_dim=4,
        emergent_frame_dim=4,
        n_layers=1,
        n_heads=2,
        scalar_dim=8,
        eod_token_id=eod_token_id,
    )


def test_checkpoint_roundtrip_dtype_and_validation(tmp_path: Path) -> None:
    seed_all(13)
    cfg = _tiny_aro_cfg()
    model = AROLanguageModel(cfg).to(dtype=torch.float64)
    ckpt = tmp_path / "tiny_fp64.pt"
    save_model_checkpoint(ckpt, model, model_kind="aro", precision="fp64")

    loaded64 = load_checkpoint(ckpt).model
    loaded32 = load_checkpoint(ckpt, dtype=torch.float32).model
    assert isinstance(loaded64, AROLanguageModel)
    assert loaded64.token_emb.dtype == torch.float64
    assert loaded32.token_emb.dtype == torch.float32
    ids = torch.tensor([[1, 5, 9, 3, 7]])
    with torch.no_grad():
        assert torch.allclose(
            loaded32.forward(ids).double(), loaded64.forward(ids), atol=1e-4
        )

    # Validation errors on missing model_kind and mixed floating dtypes.
    no_kind = tmp_path / "no_kind.pt"
    torch.save({"model_cfg": asdict(cfg), "state_dict": model.state_dict()}, no_kind)
    with pytest.raises(ValueError, match="no model_kind"):
        _ = load_checkpoint(no_kind)

    mixed_state = dict(cast("dict[str, torch.Tensor]", model.state_dict()))
    mixed_state["log_gamma"] = mixed_state["log_gamma"].float()
    mixed_path = tmp_path / "mixed.pt"
    torch.save(
        {"model_kind": "aro", "model_cfg": asdict(cfg), "state_dict": mixed_state},
        mixed_path,
    )
    with pytest.raises(ValueError, match="mixes floating dtypes"):
        _ = load_checkpoint(mixed_path)


def test_compiled_aro_step_matches_eager_and_exports_compile_cache(
    tmp_path: Path,
) -> None:
    seed_all(19)
    cfg = _tiny_aro_cfg()
    eager = AROLanguageModel(cfg)
    compiled = AROLanguageModel(cfg)
    _ = compiled.load_state_dict(eager.state_dict())
    compiled.compile_backbone_layers()

    ids = torch.randint(0, 32, (2, 8), generator=torch.Generator().manual_seed(20))
    targets = torch.randint(0, 32, (2, 8), generator=torch.Generator().manual_seed(21))
    eager_loss = eager.forward_loss(ids, targets)
    backward_loss(eager_loss)
    compiled_loss = compiled.forward_loss(ids, targets)
    backward_loss(compiled_loss)
    assert float(compiled_loss.item()) == pytest.approx(float(eager_loss.item()), abs=1e-5)

    # Compiling above populated the Inductor cache, so a portable artifact can be exported and restored.
    art_dir = tmp_path / "artifacts"
    key = portable_compile_cache_key("tiny/aro", torch.device("cpu"))
    assert load_portable_compile_cache(art_dir, key)["loaded"] is False
    saved = save_portable_compile_cache(art_dir, key)
    assert saved["saved"] is True
    assert (art_dir / f"{key}.bin").stat().st_size == saved["bytes"]
    loaded = load_portable_compile_cache(art_dir, key)
    assert loaded["loaded"] is True
    assert loaded["bytes"] == saved["bytes"]


def test_portable_compile_cache_key_is_deterministic_and_path_safe() -> None:
    cpu = torch.device("cpu")
    key = portable_compile_cache_key("wf-m/32x1", cpu, libdevice_sha="abc")
    assert key == portable_compile_cache_key("wf-m/32x1", cpu, libdevice_sha="abc")
    assert key.startswith("wf-m_32x1_")
    assert "/" not in key
    assert key != portable_compile_cache_key("wf-m/32x2", cpu, libdevice_sha="abc")
    assert key != portable_compile_cache_key("wf-m/32x1", cpu, libdevice_sha="def")


def test_configure_triton_libdevice_pins_first_existing_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bc = tmp_path / "libdevice.10.bc"
    _ = fake_bc.write_bytes(b"fake-libdevice-bitcode-bytes")
    # Register TRITON_LIBDEVICE_PATH with monkeypatch before mutating os.environ so teardown
    # always restores the original state instead of restoring `fake_bc`.
    monkeypatch.setenv("TRITON_LIBDEVICE_PATH", "")
    _ = os.environ.pop("TRITON_LIBDEVICE_PATH", None)

    path, sha = configure_triton_libdevice([tmp_path / "missing.bc", fake_bc])
    assert path == str(fake_bc)
    assert len(sha) == 16
    assert os.environ["TRITON_LIBDEVICE_PATH"] == str(fake_bc)

    # A valid pinned path takes precedence over any candidates.
    assert configure_triton_libdevice([tmp_path / "other.bc"]) == (str(fake_bc), sha)

    _ = os.environ.pop("TRITON_LIBDEVICE_PATH", None)
    assert configure_triton_libdevice([tmp_path / "nope.bc"]) == ("", "none")
    assert "TRITON_LIBDEVICE_PATH" not in os.environ


def test_alg_gap_nll_matches_reference_loss_and_gradients() -> None:
    d2_vals = [[[0.5, 0.5, 1.2, 2.7], [1.0, 0.2, 0.2, 0.9]]]
    targets = torch.tensor([[1, 3]], dtype=torch.long)
    d2_ref = torch.tensor(d2_vals, dtype=torch.float64, requires_grad=True)
    gamma_ref = torch.tensor(8.5, dtype=torch.float64, requires_grad=True)
    lp_ref = alg_gap_log_probs(d2_ref, gamma_ref, log2_power=5)
    loss_ref = torch.nn.functional.nll_loss(lp_ref.reshape(-1, 4), targets.reshape(-1))
    g_d2_ref, g_gam_ref = torch.autograd.grad(loss_ref, (d2_ref, gamma_ref))

    d2_opt = torch.tensor(d2_vals, dtype=torch.float64, requires_grad=True)
    gamma_opt = torch.tensor(8.5, dtype=torch.float64, requires_grad=True)
    loss_opt = alg_gap_nll(d2_opt, targets, gamma_opt, log2_power=5)
    g_d2_opt, g_gam_opt = torch.autograd.grad(loss_opt, (d2_opt, gamma_opt))

    assert loss_opt.item() == pytest.approx(loss_ref.item(), abs=1e-14)
    assert torch.allclose(g_d2_opt, g_d2_ref, atol=1e-13, rtol=1e-13)
    assert torch.allclose(g_gam_opt, g_gam_ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("eod_token_id", [None, 0])
def test_aro_lm_forward_loss_matches_forward_then_loss(
    *, eod_token_id: int | None
) -> None:
    seed_all(7)
    cfg = _tiny_aro_cfg(eod_token_id=eod_token_id)
    mod = AROLanguageModel(cfg).to(dtype=torch.float64)
    ids = torch.randint(0, 32, (2, 6), generator=torch.Generator().manual_seed(11))
    if eod_token_id is not None:
        ids[(0, 2)] = eod_token_id
    tgt = torch.randint(0, 32, (2, 6), generator=torch.Generator().manual_seed(12))
    l_ref = torch.nn.functional.nll_loss(mod.forward(ids).reshape(-1, 32), tgt.reshape(-1))
    g_ref = torch.autograd.grad(l_ref, tuple(mod.parameters()))
    l_dir = mod.forward_loss(ids, tgt)
    g_dir = torch.autograd.grad(l_dir, tuple(mod.parameters()))
    assert l_dir.item() == pytest.approx(l_ref.item(), abs=1e-13)
    for gr, gd in zip(g_ref, g_dir, strict=True):
        assert torch.allclose(gd, gr, atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA Graph capture requires a CUDA device"
)
def test_cuda_graph_step_runner_matches_eager_step() -> None:
    dev = torch.device("cuda")
    cfg = _tiny_aro_cfg()
    seed_all(5)
    eager = AROLanguageModel(cfg).to(dev)
    graphed = AROLanguageModel(cfg).to(dev)
    _ = graphed.load_state_dict(eager.state_dict())
    gen = torch.Generator().manual_seed(6)
    xb = torch.randint(0, 32, (2, 6), generator=gen).to(dev)
    yb = torch.randint(0, 32, (2, 6), generator=gen).to(dev)

    opt_e = torch.optim.SGD(eager.parameters(), lr=0.1)
    opt_e.zero_grad()
    loss_e = eager.forward_loss(xb, yb)
    backward_loss(loss_e)

    opt_g = torch.optim.SGD(graphed.parameters(), lr=0.1)
    runner = CudaGraphStepRunner(graphed.forward_loss, opt_g, (xb, yb))
    loss_g = runner.forward_backward(xb, yb)
    assert float(loss_g.item()) == pytest.approx(float(loss_e.item()), abs=1e-5)
    for p_e, p_g in zip(eager.parameters(), graphed.parameters(), strict=True):
        assert (p_e.grad is None) == (p_g.grad is None)
        if p_e.grad is not None and p_g.grad is not None:
            assert torch.allclose(p_g.grad, p_e.grad, atol=1e-5)


def test_posttrain_torchrun_worker_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`launch_torchrun_worker` enforces allowlist and dispatches allowlisted workers."""
    from aro.train.modal_train import launch_torchrun_worker  # noqa: PLC0415

    with pytest.raises(ValueError, match="Unsupported torchrun worker"):
        _ = launch_torchrun_worker(
            "os.system",
            {},
            world_size=2,
            data_root=str(tmp_path),
            output_root=str(tmp_path),
            device_type="cpu",
        )

    seen_cmd: list[str] = []

    def _fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> None:
        assert check is True
        assert "OMP_NUM_THREADS" in env
        seen_cmd.extend(cmd)
        out_p = Path(cmd[cmd.index("--result-out") + 1])
        _ = out_p.write_text('{"ok": true}', encoding="utf-8")

    monkeypatch.setattr("aro.train.modal_train.subprocess.run", _fake_run)
    res = launch_torchrun_worker(
        "aro.train.posttrain_worker",
        {"stage": "sft"},
        world_size=2,
        data_root=str(tmp_path),
        output_root=str(tmp_path),
        device_type="cpu",
    )
    assert res["ok"] is True
    assert "aro.train.posttrain_worker" in seen_cmd


def test_modal_train_sota_cooldown_v2_dry_run_and_extension_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Cooldown V2 launcher wires min_lr, 1-sqrt curve, auto tail milestones, extension_parent, and skip-main cost."""
    from aro.train.sota_717m import make_717m_phase_spec, resolve_717m_preset  # noqa: PLC0415

    arch, sched = resolve_717m_preset("717m_21b", arch_override="c8")
    ext_spec = make_717m_phase_spec(
        arch,
        sched,
        run_name="cd2_ext",
        corpus_subdir="scaling_v5/sota_v5_21b/cd2_01",
        phase="extension",
        optimizer="muon_adamw",
        fp8_mode="safe",
        gpu="H100:8",
        global_batch_tokens=131_072,
        segment_steps_override=3_200,
        peak_lr=0.01,
        min_lr_override=1e-5,
        cooldown_curve="one_minus_sqrt",
        extra_milestone_steps=(159_500, 159_750),
    )
    assert ext_spec.expected_parent_step == 144_000
    assert ext_spec.target_steps == 160_000
    assert ext_spec.min_lr == pytest.approx(1e-5)
    assert ext_spec.cooldown_curve == "one_minus_sqrt"
    assert ext_spec.extra_milestone_steps == (159_500, 159_750)
    assert ext_spec.model_cfg["readout_log2_power"] == 7
    assert ext_spec.model_cfg["attn_log2_power"] == 4

    class _EntryInfo(Protocol):
        raw_f: Callable[..., None]

    class _ModalEntry(Protocol):
        info: _EntryInfo

    mod_path = Path(__file__).resolve().parents[1] / "tools" / "modal_train_sota.py"
    spec = importlib.util.spec_from_file_location("modal_train_sota_under_test", mod_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    entry_fn = cast("_ModalEntry", vars(mod)["main"]).info.raw_f

    entry_fn(
        preset="717m_21b",
        arch="c8",
        run_name="aro717_v5_c8_cd2_21b",
        corpus_subdir="scaling_v5/sota_v5_21b/cd2_01",
        extension_parent="orig_main/resume_step_144000.pt",
        skip_main=True,
        optimizer="muon_adamw",
        fp8_mode="safe",
        peak_lr=0.01,
        min_lr=1e-5,
        cooldown_curve="one_minus_sqrt",
        global_batch_tokens=131_072,
        segment_steps=3_200,
        gpu="H100:8",
        dry_run=True,
    )
    out = capsys.readouterr().out
    plan_line = next(ln for ln in out.splitlines() if ln.startswith("[modal_train_sota] plan="))
    plan = cast("dict[str, object]", json.loads(plan_line.removeprefix("[modal_train_sota] plan=")))
    assert plan["total_tokens"] == 2_097_152_000
    assert float(str(plan["est_h100_usd"])) < 100.0
    assert plan["ext_min_lr"] == pytest.approx(1e-5)
    assert plan["cooldown_curve"] == "one_minus_sqrt"
    assert plan["extra_milestone_steps"] == [159_500, 159_750]
    assert plan["extension_parent"] == "orig_main/resume_step_144000.pt"

    # Non-dry-run with skip_main=True launches ONLY extension phase with extension_parent override.
    launched: list[tuple[str, str | None, bool]] = []

    def _fake_phase_loop(
        phase_spec: ScalingJobSpec,
        *,
        initial_resume: str | None,
        initial_reset_cursor: bool,
        auto_resume: bool = True,
    ) -> dict[str, object]:
        _ = auto_resume
        launched.append((phase_spec.corpus_phase, initial_resume, initial_reset_cursor))
        return {"completed": True}

    monkeypatch.setattr(mod, "_run_phase_loop", _fake_phase_loop)
    monkeypatch.chdir(tmp_path)
    entry_fn(
        preset="717m_21b",
        arch="c8",
        run_name="aro717_v5_c8_cd2_21b",
        corpus_subdir="scaling_v5/sota_v5_21b/cd2_01",
        extension_parent="orig_main/resume_step_144000.pt",
        skip_main=True,
        peak_lr=0.01,
        min_lr=1e-5,
        cooldown_curve="one_minus_sqrt",
        global_batch_tokens=131_072,
        segment_steps=3_200,
        gpu="H100:8",
        dry_run=False,
    )
    assert launched == [("extension", "orig_main/resume_step_144000.pt", True)]
