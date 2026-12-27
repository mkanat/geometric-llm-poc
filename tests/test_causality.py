from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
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
        eod_token_id=0,
    )
    return AROLanguageModel(cfg).eval()


@pytest.mark.parametrize(
    ("emergent_frame_dim", "eod_token_id"),
    [(None, None), (None, 0), (4, None), (4, 0)],
)
def test_aro_lm_strict_causality(
    emergent_frame_dim: int | None, eod_token_id: int | None
) -> None:
    seed_all(17)
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=12,
        num_channels=8,
        spatial_dim=6,
        emergent_frame_dim=emergent_frame_dim,
        n_layers=2,
        n_heads=4,
        scalar_dim=16,
        eod_token_id=eod_token_id,
    )
    model = AROLanguageModel(cfg).double().eval()

    ids_a = torch.tensor([[1, 5, 9, 12, 3, 7, 14, 2]])
    ids_b = ids_a.clone()
    ids_b[:, 4:] = torch.tensor([[20, 21, 22, 23]])

    # Sec. 10 No Imaginary Points: positions 0..3 must be bit-identical despite mutating 4..7.
    with torch.no_grad():
        logits_a = model.forward(ids_a)
        logits_b = model.forward(ids_b)
        probs_a = model.forward_pure_probs(ids_a)
        probs_b = model.forward_pure_probs(ids_b)
    assert torch.equal(logits_a[:, :4], logits_b[:, :4])
    assert not torch.equal(logits_a[:, 4:], logits_b[:, 4:])
    assert torch.equal(probs_a[:, :4], probs_b[:, :4])
    assert not torch.equal(probs_a[:, 4:], probs_b[:, 4:])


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
    drawn = {int(s[(0, -1)].item()) for s in samples}
    assert drawn <= allowed
    assert len(drawn) > 1

    def sample(seed: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return small_lm.generate(
            prompt, max_new_tokens=3, temperature=1.0, top_k=0, generator=gen
        )

    first = sample(5)
    assert torch.equal(first[:, :3], prompt)
    assert torch.equal(first, sample(5))
    assert any(not torch.equal(first, sample(seed)) for seed in range(5))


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
