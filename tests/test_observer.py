from __future__ import annotations

import math

import torch

from aro.geometry import random_orthogonal, safe_sqrt
from aro.nn_utils import seed_all
from aro.observer import (
    BipolarAxisBank,
    ObserverConfig,
    ObserverWorkspace,
    RelaxOrderConfig,
    bipolar_order_energy,
    non_coincidence_energy,
    relax_bipolar_ordering,
)


def test_bipolar_axis_bank_free_angles() -> None:
    seed_all(88)
    bank = BipolarAxisBank(num_axes=3, spatial_dim=6)
    with torch.no_grad():
        theta = math.radians(35.0)
        _ = bank.axis_vectors.zero_()
        bank.axis_vectors[(0, 0)] = 1.0
        bank.axis_vectors[(1, 0)] = math.cos(theta)
        bank.axis_vectors[(1, 1)] = math.sin(theta)
        bank.axis_vectors[(2, 2)] = 1.0
    assert bank.axes().shape == (3, 6)
    assert math.isclose(bank.angle_between_deg(0, 1), 35.0, abs_tol=1e-4)
    assert math.isclose(bank.angle_between_deg(0, 2), 90.0, abs_tol=1e-4)
    assert math.isclose(
        bank.mean_off_diagonal_angle_deg(), (35.0 + 90.0 + 90.0) / 3.0, abs_tol=1e-4
    )

    bank_single = BipolarAxisBank(num_axes=1, spatial_dim=4)
    assert math.isclose(bank_single.mean_off_diagonal_angle_deg(), 0.0, abs_tol=1e-6)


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


def test_observer_workspace_sim_equivariance_with_relaxation() -> None:
    seed_all(33)
    for scalar_dim, relax_steps in ((0, 3), (12, 0)):
        cfg = ObserverConfig(
            num_channels=6,
            num_witnesses=2,
            n_heads=2,
            scalar_dim=scalar_dim,
            relax_steps=relax_steps,
            relax_lr=0.05,
            non_coincidence_margin=0.35,
        )
        ws = ObserverWorkspace(cfg).double()
        x = torch.randn(2, 4, 6, 8, dtype=torch.float64)
        s = (
            torch.randn(2, 4, scalar_dim, dtype=torch.float64)
            if scalar_dim > 0
            else None
        )

        res = ws.forward(x, s)
        assert res.x_all.shape == (2, 6, 6, 8)
        assert res.witnesses.shape == (2, 2, 6, 8)

        rot = random_orthogonal(8, dtype=torch.float64)
        shift = torch.randn(1, 1, 1, 8, dtype=torch.float64) * 30.0
        lam = 15.0
        res_t = ws.forward((x * lam) @ rot.T + shift, s)
        expected = (res.x_all * lam) @ rot.T + shift
        assert float((res_t.x_all - expected).abs().max().item()) < 1e-10
        assert (
            float(
                (res_t.non_coincidence_energy - res.non_coincidence_energy)
                .abs()
                .max()
                .item()
            )
            < 1e-10
        )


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
