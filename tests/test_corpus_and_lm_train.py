from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, cast

import pytest
import torch

from aro.kernels import aro_runtime_mode
from aro.models.aro_lm import (
    AROLanguageModel,
    AROLMConfig,
    lm_log_probs,
)
from aro.models.checkpoint import load_checkpoint
from aro.nn_utils import (
    build_adamw,
    cpu_threads_scope,
    highest_precision_scope,
    seed_all,
    step_optimizer,
)
from aro.train.train_lm import (
    WsdSchedule,
    eager_accum_step,
    exact_masked_text_bpb,
    load_token_tensor,
    measure_lm_sim_invariance,
    next_strided_packed_batch,
    save_model_checkpoint,
    write_checkpoint,
    wsd_lr,
)
from tests.tiny_corpus import write_tiny_v5_corpus

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


type _TorchGlobals = tuple[int, str, bool, bool, bool]


def _torch_globals() -> _TorchGlobals:
    matmul = torch.backends.cuda.matmul
    return (
        torch.get_num_threads(),
        torch.get_float32_matmul_precision(),
        bool(matmul.allow_tf32),
        torch.backends.cudnn.allow_tf32,
        bool(matmul.allow_bf16_reduced_precision_reduction),
    )


def _set_torch_globals(state: _TorchGlobals) -> None:
    matmul = torch.backends.cuda.matmul
    torch.set_num_threads(state[0])
    torch.set_float32_matmul_precision(state[1])
    matmul.allow_tf32 = state[2]
    torch.backends.cudnn.allow_tf32 = state[3]
    matmul.allow_bf16_reduced_precision_reduction = state[4]


@pytest.fixture
def relaxed_torch_globals() -> Iterator[_TorchGlobals]:
    """Set non-strict process-wide torch settings for the test, then restore the originals."""
    original = _torch_globals()
    relaxed: _TorchGlobals = (2, "high", True, True, True)
    _set_torch_globals(relaxed)
    try:
        yield relaxed
    finally:
        _set_torch_globals(original)


_VOCAB = 128


@pytest.fixture(scope="module")
def lm_corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    corpus_dir = write_tiny_v5_corpus(
        tmp_path_factory.mktemp("lm_corpus"),
        vocab_size=_VOCAB,
        main_updates=4,
        update_tokens=64,
        seq_len=16,
        dev_tokens=256,
        final_tokens=256,
        include_extension=False,
        include_long_docs=False,
    )
    return corpus_dir / "eval" / "dev.bin", corpus_dir / "tokenizer.json"


def _tiny_aro(*, eod_token_id: int | None = 0) -> AROLanguageModel:
    seed_all(0)
    return AROLanguageModel(
        AROLMConfig(
            vocab_size=_VOCAB,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            emergent_frame_dim=4,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
            eod_token_id=eod_token_id,
        )
    ).to(dtype=torch.float64)


def _load_state(path: Path) -> dict[str, torch.Tensor]:
    payload = cast("dict[str, object]", torch.load(path, weights_only=True))
    return cast("dict[str, torch.Tensor]", payload["state_dict"])


def test_train_aro_fp64_is_sim_invariant_and_checkpointed(
    tmp_path: Path, lm_corpus: tuple[Path, Path]
) -> None:
    seed_all(0)
    data = load_token_tensor(lm_corpus[0])
    aro = AROLanguageModel(
        AROLMConfig(
            vocab_size=_VOCAB,
            max_seq_len=16,
            num_channels=6,
            spatial_dim=4,
            emergent_frame_dim=4,
            n_layers=2,
            n_heads=2,
            scalar_dim=16,
        )
    ).to(dtype=torch.float64)
    opt = build_adamw(aro.parameters(), lr=1e-3, use_fused=False)
    dev = torch.device("cpu")
    for step in range(3):
        xb, yb = next_strided_packed_batch(data, step, effective_batch=2, seq_len=12)
        loss = eager_accum_step(aro.forward_loss, opt, [(xb, yb)], dev)
        assert math.isfinite(float(loss.item()))
        step_optimizer(opt)

    sample_ids = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(1))
    assert measure_lm_sim_invariance(aro, sample_ids) < 1e-10
    assert all(p.dtype == torch.float64 for p in aro.parameters())

    ckpt = tmp_path / "ckpt" / "aro.pt"
    save_model_checkpoint(ckpt, aro, model_kind="aro", precision="fp64")
    saved = _load_state(ckpt)
    for k, v in cast("dict[str, torch.Tensor]", aro.state_dict()).items():
        assert torch.equal(saved[k], v), k
    loaded = load_checkpoint(ckpt).model
    assert torch.equal(loaded.forward(sample_ids), aro.forward(sample_ids))


def test_precision_and_thread_scopes_restore_global_torch_settings(
    relaxed_torch_globals: tuple[int, str, bool, bool, bool],
) -> None:
    with cpu_threads_scope(torch.device("cpu"), 1), highest_precision_scope():
        assert torch.get_num_threads() == 1
        assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is False
    assert _torch_globals() == relaxed_torch_globals
    # Non-CPU device leaves CPU thread count untouched.
    with cpu_threads_scope(torch.device("meta"), 1):
        assert torch.get_num_threads() == relaxed_torch_globals[0]


@pytest.mark.parametrize("eod_token_id", [None, 0])
def test_sim_invariance_preserves_training_mode(*, eod_token_id: int | None) -> None:
    model = _tiny_aro(eod_token_id=eod_token_id)
    ids = torch.randint(0, 64, (2, 8), generator=torch.Generator().manual_seed(3))
    for training in (True, False):
        _ = model.train(training)
        assert measure_lm_sim_invariance(model, ids) < 1e-10
        assert model.training is training


def test_aro_generate_matches_between_eval_sessions_and_train_mode_loop() -> None:
    model = _tiny_aro(eod_token_id=0).float()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Eval mode: short generation uses StaticInferenceSession.generate, long uses generate_rolling.
    _ = model.eval()
    short_eval = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    rolling_eval = model.generate(
        prompt, max_new_tokens=14, temperature=0.8, top_k=8, generator=torch.Generator().manual_seed(5)
    )
    stoch_eval = model.generate(
        prompt, max_new_tokens=2, temperature=0.9, top_k=0, generator=torch.Generator().manual_seed(6)
    )
    assert short_eval.shape == (1, 7)
    assert rolling_eval.shape == (1, 18)
    assert torch.equal(rolling_eval[:, :4], prompt)

    # Train mode runs the eager generate loop, which samples the same tokens.
    _ = model.train()
    short_train = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert torch.equal(short_train, short_eval)
    rolling_train = model.generate(
        prompt, max_new_tokens=14, temperature=0.8, top_k=8, generator=torch.Generator().manual_seed(5)
    )
    assert torch.equal(rolling_train, rolling_eval)
    stoch_train = model.generate(
        prompt, max_new_tokens=2, temperature=0.9, top_k=0, generator=torch.Generator().manual_seed(6)
    )
    assert torch.equal(stoch_train, stoch_eval)

    _ = model.eval()
    aro_lp = lm_log_probs(model, prompt)
    with torch.no_grad():
        assert torch.equal(aro_lp, model.forward(prompt))


def test_load_token_tensor_reads_uint16_and_rejects_truncated_files(
    tmp_path: Path,
) -> None:
    u16_path = tmp_path / "u16.bin"
    _ = u16_path.write_bytes(b"".join(v.to_bytes(2, "little") for v in (3, 0, 4, 65535)))
    assert torch.equal(load_token_tensor(u16_path).long(), torch.tensor([3, 0, 4, 65535]))

    path = tmp_path / "train.bin"
    _ = path.write_bytes(b"\x01\x00\x02")
    with pytest.raises(ValueError, match="Truncated token file"):
        _ = load_token_tensor(path)


def test_exact_masked_text_bpb_large_vocab_aro_matches_full_log_prob_loss() -> None:
    seed_all(0)
    model = AROLanguageModel(
        AROLMConfig(
            vocab_size=5000,
            spatial_dim=4,
            emergent_frame_dim=4,
            num_channels=8,
            n_layers=1,
            n_heads=2,
            scalar_dim=8,
            max_seq_len=16,
        )
    )
    seq_len = 12
    # A split of exactly seq_len + 1 tokens leaves one window, so every batch row is known.
    data = torch.randint(0, 5000, (seq_len + 1,))
    with aro_runtime_mode("stage2b"):
        metrics = exact_masked_text_bpb(
            model,
            data,
            [2] * 5000,
            n_batches=1,
            batch_size=1,
            seq_len=seq_len,
            excluded_ids=(),
        )
    with torch.no_grad():
        x = data[:-1].unsqueeze(0)
        y = data[1:].unsqueeze(0)
        log_probs = model.forward(x)
        expected = torch.nn.functional.nll_loss(log_probs.reshape(-1, 5000), y.reshape(-1))
    assert metrics.mean_nll == pytest.approx(float(expected), rel=1e-5)
    assert (metrics.scored_targets, metrics.scored_utf8_bytes) == (seq_len, 2 * seq_len)
    assert metrics.bpb == pytest.approx(float(expected) / (2.0 * math.log(2.0)), rel=1e-5)


@pytest.mark.parametrize("training", [True, False])
def test_eval_and_step_helpers_leave_training_mode_unchanged(
    lm_corpus: tuple[Path, Path], *, training: bool
) -> None:
    data = load_token_tensor(lm_corpus[0])
    model = _tiny_aro(eod_token_id=None)
    _ = model.train(training)
    assert math.isfinite(
        exact_masked_text_bpb(
            model,
            data,
            [1] * _VOCAB,
            n_batches=1,
            batch_size=2,
            seq_len=8,
            excluded_ids=(),
        ).mean_nll
    )
    assert model.training is training
    xb, yb = next_strided_packed_batch(data, 0, effective_batch=2, seq_len=8)
    assert math.isfinite(float(model.forward_loss(xb, yb).item()))
    opt = build_adamw(model.parameters(), lr=1e-3, use_fused=False)
    with pytest.raises(ValueError, match="non-empty"):
        _ = eager_accum_step(model.forward_loss, opt, [], torch.device("cpu"))


def test_write_checkpoint_never_leaves_a_torn_file(tmp_path: Path) -> None:
    path = tmp_path / "run" / "resume_latest.pt"
    write_checkpoint(path, {"global_step": 1})
    with pytest.raises(Exception, match="lambda"):
        write_checkpoint(path, {"global_step": 2, "bad": lambda: None})
    assert sorted(p.name for p in path.parent.iterdir()) == ["resume_latest.pt"]
    assert torch.load(path, weights_only=True) == {"global_step": 1}


def test_wsd_lr_one_minus_sqrt_curve_and_boundaries() -> None:
    linear = WsdSchedule(
        peak_lr=1e-2,
        min_lr=1e-5,
        warmup_steps=500,
        cooldown_start_step=144_000,
        cooldown_steps=16_000,
    )
    sqrt_cd = WsdSchedule(
        peak_lr=1e-2,
        min_lr=1e-5,
        warmup_steps=500,
        cooldown_start_step=144_000,
        cooldown_steps=16_000,
        cooldown_curve="one_minus_sqrt",
    )
    assert linear.cooldown_curve == "linear"
    # Warmup and stable plateau are identical across curves.
    for step in (0, 249, 499, 500, 143_999):
        assert wsd_lr(step, sqrt_cd) == pytest.approx(wsd_lr(step, linear))
    assert wsd_lr(143_999, sqrt_cd) == pytest.approx(1e-2)

    # Exact Codex V2 cooldown trajectory checkpoints (`step` is 0-based; global step = step + 1).
    assert wsd_lr(144_000, sqrt_cd) == pytest.approx(
        1e-5 + (1e-2 - 1e-5) * (1.0 - math.sqrt(1.0 / 16_000.0))
    )
    assert wsd_lr(147_999, sqrt_cd) == pytest.approx(0.005005)
    assert wsd_lr(159_499, sqrt_cd) == pytest.approx(1.673326e-4, rel=1e-4)
    assert wsd_lr(159_749, sqrt_cd) == pytest.approx(8.8354e-5, rel=1e-4)
    assert wsd_lr(159_999, sqrt_cd) == pytest.approx(1e-5)
    # Post-cooldown clamps cleanly at min_lr.
    assert wsd_lr(160_000, sqrt_cd) == pytest.approx(1e-5)
    assert wsd_lr(200_000, sqrt_cd) == pytest.approx(1e-5)
    # Interior points are strictly lower than linear decay and monotonically decreasing.
    sample_steps = (144_000, 148_000, 152_000, 156_000, 159_499, 159_749, 159_999)
    lrs = [wsd_lr(s, sqrt_cd) for s in sample_steps]
    assert all(a > b for a, b in itertools.pairwise(lrs))
    for s in sample_steps[:-1]:
        assert wsd_lr(s, sqrt_cd) < wsd_lr(s, linear)
