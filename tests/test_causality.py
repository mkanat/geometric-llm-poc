from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import sample_from_probs, seed_all

if TYPE_CHECKING:
    from collections.abc import Callable


def _greedy_reference(
    forward: Callable[[torch.Tensor], torch.Tensor],
    prompt: torch.Tensor,
    steps: int,
    window: int,
) -> torch.Tensor:
    """Re-run the full model on the trailing `window` tokens and append the argmax each step."""
    out = prompt
    for _ in range(steps):
        logits = forward(out[:, -window:])[:, -1, :]
        out = torch.cat([out, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return out


@pytest.fixture(scope="module")
def small_lm() -> AROLanguageModel:
    seed_all(3)
    cfg = AROLMConfig(
        vocab_size=20,
        max_seq_len=6,
        num_channels=6,
        spatial_dim=4,
        n_layers=2,
        n_heads=2,
        scalar_dim=12,
        dropout=0.1,
    )
    return AROLanguageModel(cfg).eval()


# All pairs of the three binary options, in four cases instead of eight.
@pytest.mark.parametrize(
    ("scalar_dim", "time_mode", "use_bipolar_roles"),
    [(0, "log", False), (0, "linear", True), (16, "log", True), (16, "linear", False)],
)
def test_aro_lm_strict_causality(
    scalar_dim: int, time_mode: str, *, use_bipolar_roles: bool
) -> None:
    seed_all(17)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=12,
        num_channels=8,
        spatial_dim=6,
        n_layers=2,
        n_heads=4,
        scalar_dim=scalar_dim,
        dropout=0.0,
        time_ruler_mode="log" if time_mode == "log" else "linear",
        use_bipolar_roles=use_bipolar_roles,
    )
    model = AROLanguageModel(cfg).double().eval()

    ids_a = torch.tensor([[1, 5, 9, 12, 3, 7, 14, 2]])
    ids_b = ids_a.clone()
    ids_b[:, 4:] = torch.tensor([[20, 21, 22, 23]])

    # Sec. 10 No Imaginary Points: positions 0..3 must be bit-identical despite mutating 4..7.
    logits_a = model.forward(ids_a)
    logits_b = model.forward(ids_b)
    assert torch.equal(logits_a[:, :4], logits_b[:, :4])
    assert not torch.equal(logits_a[:, 4:], logits_b[:, 4:])

    ws_a = model.forward_with_workspace(ids_a)
    ws_b = model.forward_with_workspace(ids_b)
    assert torch.equal(ws_a.predicted_points[:, :4], ws_b.predicted_points[:, :4])


def test_aro_lm_dropout_is_stochastic_only_in_training(
    small_lm: AROLanguageModel,
) -> None:
    ids = torch.randint(0, 20, (2, 5), generator=torch.Generator().manual_seed(0))
    try:
        _ = small_lm.train()
        seed_all(0)
        train_a = small_lm.forward(ids)
        train_b = small_lm.forward(ids)
    finally:
        _ = small_lm.eval()
    assert not torch.equal(train_a, train_b)
    assert torch.equal(small_lm.forward(ids), small_lm.forward(ids))


@pytest.mark.parametrize("new_tokens", [2, 5], ids=["within_window", "rolling_window"])
def test_aro_lm_greedy_generation_matches_full_forward(
    small_lm: AROLanguageModel, new_tokens: int
) -> None:
    prompt = torch.tensor([[1, 2, 3, 4], [7, 0, 19, 4]])
    generated = small_lm.generate(prompt, max_new_tokens=new_tokens, temperature=0.0)
    expected = _greedy_reference(
        small_lm.forward, prompt, new_tokens, small_lm.cfg.max_seq_len
    )
    assert torch.equal(generated, expected)


def test_aro_lm_sampling_is_seeded_and_respects_top_k(
    small_lm: AROLanguageModel,
) -> None:
    prompt = torch.tensor([[1, 2, 3]])
    top_k = 3
    samples = [
        small_lm.generate(
            prompt,
            max_new_tokens=1,
            temperature=0.9,
            top_k=top_k,
            generator=torch.Generator().manual_seed(seed),
        )
        for seed in range(12)
    ]
    allowed = {int(i) for i in small_lm.forward(prompt)[(0, -1)].topk(top_k).indices}
    assert {int(s[(0, -1)].item()) for s in samples} <= allowed

    def sample(seed: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return small_lm.generate(
            prompt, max_new_tokens=3, temperature=1.0, top_k=0, generator=gen
        )

    first = sample(5)
    assert torch.equal(first[:, :3], prompt)
    assert torch.equal(first, sample(5))
    assert int(first.max().item()) < small_lm.cfg.vocab_size


def test_aro_lm_vocabulary_distance_queries(small_lm: AROLanguageModel) -> None:
    point = small_lm.token_emb[7].detach()
    nearest = small_lm.nearest_tokens(point, top_k=3)
    assert nearest[0][0] == 7
    assert nearest[0][1] < 1e-6
    assert [d for _, d in nearest] == sorted(d for _, d in nearest)
    assert small_lm.token_distance(0, 0) <= 0.0
    assert small_lm.token_distance(0, 1) == pytest.approx(small_lm.token_distance(1, 0))
    assert small_lm.token_distance(0, 1) > 0.0


@pytest.fixture(scope="module")
def small_gpt() -> StandardGPTBaseline:
    seed_all(11)
    cfg = GPTConfig(
        vocab_size=24,
        max_seq_len=8,
        d_model=16,
        n_layers=2,
        n_heads=4,
        ffn_mult=2,
        dropout=0.1,
    )
    return StandardGPTBaseline(cfg).eval()


def test_standard_gpt_dropout_is_stochastic_only_in_training(
    small_gpt: StandardGPTBaseline,
) -> None:
    ids = torch.randint(0, 24, (2, 6), generator=torch.Generator().manual_seed(0))
    try:
        _ = small_gpt.train()
        seed_all(0)
        train_a = small_gpt.forward(ids)
        train_b = small_gpt.forward(ids)
    finally:
        _ = small_gpt.eval()
    assert not torch.equal(train_a, train_b)
    assert torch.equal(small_gpt.forward(ids), small_gpt.forward(ids))


def test_standard_gpt_causality(small_gpt: StandardGPTBaseline) -> None:
    out_a = small_gpt.forward(torch.tensor([[1, 2, 3, 4, 5, 6]]))
    out_b = small_gpt.forward(torch.tensor([[1, 2, 3, 9, 8, 7]]))
    torch.testing.assert_close(out_a[:, :3], out_b[:, :3], rtol=0, atol=1e-6)
    assert not torch.allclose(out_a[:, 3:], out_b[:, 3:])


def test_standard_gpt_generation(small_gpt: StandardGPTBaseline) -> None:
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    greedy = small_gpt.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert torch.equal(
        greedy,
        _greedy_reference(small_gpt.forward, prompt, 5, small_gpt.cfg.max_seq_len),
    )

    top_k = 2
    allowed = {int(i) for i in small_gpt.forward(prompt)[(0, -1)].topk(top_k).indices}
    for seed in range(8):
        gen = torch.Generator().manual_seed(seed)
        sampled = small_gpt.generate(
            prompt, max_new_tokens=1, temperature=0.8, top_k=top_k, generator=gen
        )
        assert int(sampled[(0, -1)].item()) in allowed


def test_sample_from_probs_without_top_k_draws_from_full_distribution() -> None:
    probs = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
    draws = {
        int(
            sample_from_probs(
                probs, top_k=0, generator=torch.Generator().manual_seed(seed)
            ).item()
        )
        for seed in range(64)
    }
    assert draws == {0, 1, 2, 3}
