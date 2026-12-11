from __future__ import annotations

import pytest
import torch

from aro.models.aro_lm import AROLanguageModel, AROLMConfig
from aro.models.baselines import GPTConfig, StandardGPTBaseline
from aro.nn_utils import seed_all


@pytest.mark.parametrize("scalar_dim", [0, 16])
@pytest.mark.parametrize("time_mode", ["log", "linear"])
@pytest.mark.parametrize("use_bipolar_roles", [False, True])
def test_aro_lm_strict_causality(
    scalar_dim: int,
    time_mode: str,
    *,
    use_bipolar_roles: bool,
) -> None:
    seed_all(17)
    mode = "log" if time_mode == "log" else "linear"
    cfg = AROLMConfig(
        vocab_size=32,
        max_seq_len=12,
        num_channels=8,
        spatial_dim=6,
        n_layers=2,
        n_heads=4,
        scalar_dim=scalar_dim,
        dropout=0.0,
        time_ruler_mode=mode,
        use_bipolar_roles=use_bipolar_roles,
    )
    model = AROLanguageModel(cfg).double()
    _ = model.eval()

    ids_a = torch.tensor([[1, 5, 9, 12, 3, 7, 14, 2]])
    ids_b = ids_a.clone()
    ids_b[:, 4:] = torch.tensor([[20, 21, 22, 23]])

    logits_a = model.forward(ids_a)
    logits_b = model.forward(ids_b)
    # Sec. 10 No Imaginary Points: positions 0..3 must be bit-identical despite mutating 4..7!
    max_leak = float((logits_a[:, :4, :] - logits_b[:, :4, :]).abs().max().item())
    assert max_leak <= 1e-15

    ws_a = model.forward_with_workspace(ids_a)
    ws_b = model.forward_with_workspace(ids_b)
    assert len(ws_a.layer_diagnostics) == 2
    pt_leak = float((ws_a.predicted_points[:, :4] - ws_b.predicted_points[:, :4]).abs().max().item())
    assert pt_leak <= 1e-15
    assert float(ws_a.non_coincidence.mean().item()) >= 0.0


def test_aro_lm_generation_and_workspace_inspection() -> None:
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
    model = AROLanguageModel(cfg)
    _ = model.train(mode=True)
    # Exercise training dropout branch
    _ = model.forward(torch.randint(0, 20, (2, 5)))
    _ = model.eval()

    prompt = torch.tensor([[1, 2, 3, 4]])
    # Greedy decoding + context window truncation (> max_seq_len)
    gen_greedy = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert gen_greedy.shape == (1, 9)

    # Top-k sampling and unfiltered sampling
    g = torch.Generator().manual_seed(0)
    gen_topk = model.generate(prompt, max_new_tokens=3, temperature=0.9, top_k=5, generator=g)
    gen_full = model.generate(prompt, max_new_tokens=2, temperature=1.0, top_k=0, generator=g)
    assert gen_topk.shape == (1, 7)
    assert gen_full.shape == (1, 6)

    # Nearest tokens and pairwise token distance inspection
    pt0 = model.token_emb[0].detach()
    nearest = model.nearest_tokens(pt0, top_k=3)
    assert nearest[0][0] == 0
    assert nearest[0][1] < 1e-6
    assert model.token_distance(0, 0) <= 1e-15
    assert model.token_distance(0, 1) > 0.0


def test_standard_gpt_causality_and_generation() -> None:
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
    gpt = StandardGPTBaseline(cfg)
    _ = gpt.train(mode=True)
    _ = gpt.forward(torch.randint(0, 24, (2, 6)))
    _ = gpt.eval()

    ids_a = torch.tensor([[1, 2, 3, 4, 5, 6]])
    ids_b = torch.tensor([[1, 2, 3, 9, 8, 7]])
    out_a = gpt.forward(ids_a)
    out_b = gpt.forward(ids_b)
    assert float((out_a[:, :3, :] - out_b[:, :3, :]).abs().max().item()) < 1e-6

    gen_g = gpt.generate(torch.tensor([[1, 2]]), max_new_tokens=4, temperature=0.0)
    gen_s = gpt.generate(torch.tensor([[1, 2]]), max_new_tokens=3, temperature=0.8, top_k=5)
    assert gen_g.shape == (1, 6)
    assert gen_s.shape == (1, 5)
