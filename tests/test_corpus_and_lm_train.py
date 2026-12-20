from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, cast, final, override

import pytest
import torch
from torch import nn

from aro.kernels import aro_runtime_mode
from aro.models.aro_lm import (
    AROLanguageModel,
    AROLMConfig,
    compute_lm_loss,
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
    compile_lm_forward,
    eager_accum_step,
    load_token_tensor,
    make_lm_loss_fn,
    measure_lm_sim_invariance,
    next_packed_batch,
    packed_dev_nll,
    save_model_checkpoint,
    write_checkpoint,
)
from tests.tiny_corpus import write_tiny_corpus

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_SAMPLE_TEXT = (
    "Once upon a time a little girl named Lily saw a red apple and a sweet banana. "
    + "The big dog ran to the park and found warm soup by the green forest.\n"
) * 60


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


@pytest.fixture(scope="module")
def lm_corpus(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    corpus = write_tiny_corpus(
        tmp_path_factory.mktemp("lm_corpus"), _SAMPLE_TEXT, vocab_size=64
    )
    return corpus.train_bin, corpus.tokenizer_path


def _tiny_aro(*, eod_token_id: int | None = 0) -> AROLanguageModel:
    seed_all(0)
    return AROLanguageModel(
        AROLMConfig(
            vocab_size=64,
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
            vocab_size=64,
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
    loss_fn = make_lm_loss_fn(aro, aro.forward, use_direct_loss=True)
    dev = torch.device("cpu")
    cursor = 0
    for _ in range(3):
        xb, yb, cursor = next_packed_batch(data, cursor, batch_size=2, seq_len=12)
        loss = eager_accum_step(loss_fn, opt, [(xb, yb)], dev)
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


def test_aro_generate_and_lm_log_probs_cover_eval_train_and_logit_modules() -> None:
    model = _tiny_aro(eod_token_id=0).float()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Eval mode: short generation uses StaticInferenceSession.generate, long uses generate_rolling.
    _ = model.eval()
    short_eval = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert short_eval.shape == (1, 7)
    rolling_eval = model.generate(
        prompt, max_new_tokens=14, temperature=0.8, top_k=8, generator=torch.Generator().manual_seed(5)
    )
    assert rolling_eval.shape == (1, 18)

    # Train mode exercises the eager generate loop and matches greedy eval generation.
    _ = model.train()
    short_train = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert torch.equal(short_train, short_eval)
    stoch_train = model.generate(
        prompt, max_new_tokens=2, temperature=0.9, top_k=0, generator=torch.Generator().manual_seed(6)
    )
    assert stoch_train.shape == (1, 6)

    # lm_log_probs and compute_lm_loss work for both AROLanguageModel and raw-logit modules.
    _ = model.eval()
    aro_lp = lm_log_probs(model, prompt)
    with torch.no_grad():
        assert torch.equal(aro_lp, model.forward(prompt))

    @final
    class _LogitLM(nn.Module):
        emb: nn.Embedding

        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)

        @override
        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.embedding(ids, self.emb.weight)

    raw_mod = _LogitLM()
    raw_lp = lm_log_probs(raw_mod, prompt)
    targets = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    torch.testing.assert_close(
        compute_lm_loss(raw_lp.reshape(-1, 16), targets, already_log_probs=True),
        compute_lm_loss(
            raw_mod.forward(prompt).reshape(-1, 16), targets, already_log_probs=False
        ),
    )


def _write_u32(path: Path, values: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"".join(v.to_bytes(4, "little") for v in values))


def test_load_token_tensor_uses_recorded_dtype(tmp_path: Path) -> None:
    values = [70000, 1, 65536]
    from_manifest = tmp_path / "packed" / "train.bin"
    _write_u32(from_manifest, values)
    _ = (from_manifest.parent / "manifest.json").write_text(
        json.dumps({"token_dtype": "uint32"}), encoding="utf-8"
    )
    from_sidecar = tmp_path / "raw" / "train.bin"
    _write_u32(from_sidecar, values)
    _ = from_sidecar.with_suffix(".bin.dtype").write_text("uint32", encoding="ascii")
    for path in (from_manifest, from_sidecar):
        assert torch.equal(load_token_tensor(path).long(), torch.tensor(values))
    # Unversioned data keeps the historical uint16 interpretation.
    legacy = tmp_path / "legacy" / "train.bin"
    _write_u32(legacy, [3, 4])
    assert torch.equal(load_token_tensor(legacy).long(), torch.tensor([3, 0, 4, 0]))


def test_load_token_tensor_rejects_unknown_dtype_and_truncated_files(
    tmp_path: Path,
) -> None:
    path = tmp_path / "train.bin"
    _ = path.write_bytes(b"\x01\x00\x02")
    with pytest.raises(ValueError, match="Unsupported token dtype"):
        _ = load_token_tensor(path, token_dtype="int8")  # noqa: S106
    with pytest.raises(ValueError, match="Truncated token file"):
        _ = load_token_tensor(path)


def test_packed_dev_nll_large_vocab_aro_matches_full_log_prob_loss() -> None:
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
        loss = packed_dev_nll(model, data, n_batches=1, batch_size=1, seq_len=seq_len)
    with torch.no_grad():
        x = data[:-1].unsqueeze(0)
        y = data[1:].unsqueeze(0)
        log_probs = model.forward(x)
        expected = compute_lm_loss(
            log_probs.reshape(-1, 5000), y.reshape(-1), already_log_probs=True
        )
    assert loss == pytest.approx(float(expected), rel=1e-5)


@pytest.mark.parametrize("training", [True, False])
def test_eval_and_step_helpers_leave_training_mode_unchanged(
    lm_corpus: tuple[Path, Path], *, training: bool
) -> None:
    data = load_token_tensor(lm_corpus[0])
    model = _tiny_aro(eod_token_id=None)
    _ = model.train(training)
    assert math.isfinite(
        packed_dev_nll(model, data, n_batches=1, batch_size=2, seq_len=8)
    )
    assert model.training is training
    assert compile_lm_forward(model, use_compile=False) == model.forward
    loss_via_lp = make_lm_loss_fn(model, model.forward, use_direct_loss=False)
    xb, yb, _ = next_packed_batch(data, 0, batch_size=2, seq_len=8)
    assert math.isfinite(float(loss_via_lp(xb, yb).item()))
    opt = build_adamw(model.parameters(), lr=1e-3, use_fused=False)
    with pytest.raises(ValueError, match="non-empty"):
        _ = eager_accum_step(loss_via_lp, opt, [], torch.device("cpu"))


def test_write_checkpoint_never_leaves_a_torn_file(tmp_path: Path) -> None:
    path = tmp_path / "run" / "resume_latest.pt"
    write_checkpoint(path, {"global_step": 1})
    with pytest.raises(Exception, match="lambda"):
        write_checkpoint(path, {"global_step": 2, "bad": lambda: None})
    assert sorted(p.name for p in path.parent.iterdir()) == ["resume_latest.pt"]
    assert torch.load(path, weights_only=True) == {"global_step": 1}
