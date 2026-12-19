from __future__ import annotations

import torch

from aro.geometry import safe_sqrt
from aro.observer import (
    RelaxOrderConfig,
    bipolar_order_energy,
    non_coincidence_energy,
    relax_bipolar_ordering,
)


def test_axiom_energy_functions() -> None:
    # Non-coincidence on both 3D (B, n, N) and 4D (B, n, C, N)
    pts_close = torch.tensor([[[0.0, 0.0], [0.001, 0.0], [10.0, 0.0]]])
    assert float(non_coincidence_energy(pts_close, margin=0.25).item()) > 0.0
    pts_spread = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.5, 0.866]]]).unsqueeze(2)
    assert float(non_coincidence_energy(pts_spread, margin=0.25).item()) <= 1e-15

    # Bipolar order energy
    pts_ord = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    edges = torch.tensor([[0, 1]])
    axis = torch.tensor([1.0, 0.0])
    assert float(bipolar_order_energy(pts_ord, edges, axis, margin=1.0).item()) <= 1e-15


def test_relax_bipolar_ordering_transitivity_and_cycle_contradiction() -> None:
    # Consistent chain 0 < 1 < 2 < 3 < 4 < 5
    chain = torch.tensor([[i, i + 1] for i in range(5)], dtype=torch.long)
    pts_ok, axis_ok, energy_ok = relax_bipolar_ordering(
        6, chain, RelaxOrderConfig(spatial_dim=8, steps=150, seed=1)
    )
    assert energy_ok < 1e-2
    for i in range(6):
        for j in range(i + 2, 6):
            d_pos = float(
                safe_sqrt(((pts_ok[j] - (pts_ok[i] + axis_ok)) ** 2).sum()).item()
            )
            d_neg = float(
                safe_sqrt(((pts_ok[j] - (pts_ok[i] - axis_ok)) ** 2).sum()).item()
            )
            assert d_pos < d_neg

    # Contradictory 3-cycle: Alice < Bob < Zed < Alice (using default config branch too)
    cycle = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.long)
    _, _, energy_bad = relax_bipolar_ordering(3, cycle)
    assert energy_bad > 0.5
