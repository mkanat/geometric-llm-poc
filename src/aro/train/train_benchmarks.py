"""Track 1 head-to-head benchmark suite: ARO-R vs. parameter-matched Transformers.

Runs all six axiom stress tests derived from `space_from_any_triangle.md` (secs. 1-24)
in N-dimensional spaces (N = 8..16) and writes structured JSON results.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as fn

from aro.data.benchmarks import (
    make_entity_binding_dataset,
    make_geometric_batch,
    make_reversal_dataset,
    make_soup_forests_dataset,
    make_soup_stew_dataset,
)
from aro.geometry import channel_pairwise_dist, safe_div, safe_sqrt
from aro.layers import AROLayer, AROLayerConfig
from aro.models.aro_relational import (
    AROBipolarKG,
    AROEntityBinder,
    AROGeometricConstructor,
    AROSoupForestsModel,
    EntityBinderConfig,
    GeometricConstructorConfig,
)
from aro.models.baselines import (
    BilinearKGBaseline,
    StandardEntityBinder,
    StandardSoupForestsBaseline,
    TransformerGeometricBaseline,
)
from aro.nn_utils import backward_loss, seed_all, step_optimizer
from aro.observer import RelaxOrderConfig, relax_bipolar_ordering


@dataclass(frozen=True, slots=True)
class BenchmarkSuiteConfig:
    """Step budgets and dimensions for the 6-task Track 1 suite."""

    kg_steps: int = 350
    geo_steps: int = 450
    sf_steps: int = 500
    bind_steps: int = 600
    order_relax_steps: int = 200
    geo_batch_size: int = 256
    bind_train_size: int = 1536
    bind_val_size: int = 256
    num_threads: int = 16


@dataclass(frozen=True, slots=True)
class ReversalResult:
    """Results for Benchmark 1 (sec. 7/20.2 Reversal Curse with free relation angles)."""

    aro_forward_acc: float
    aro_reverse_acc: float
    aro_mean_rel_angle_deg: float
    baseline_forward_acc: float
    baseline_reverse_acc: float


@dataclass(frozen=True, slots=True)
class TransitivityResult:
    """Results for Benchmark 2 (secs. 8, 14, 18 Transitivity & Cycle Contradictions)."""

    unseen_multihop_acc: float
    consistent_mean_energy: float
    contradiction_mean_energy: float
    contradiction_detection_acc: float


@dataclass(frozen=True, slots=True)
class GeometricOODResult:
    """Results for Benchmark 3 (secs. 22-23 Scale & O(N) Rotation Generalization in R^10)."""

    spatial_dim: int
    aro_params: int
    baseline_params: int
    aro_val_rel_mse: float
    aro_ood_10x_rel_mse: float
    aro_ood_100x_rot_rel_mse: float
    baseline_val_rel_mse: float
    baseline_ood_10x_rel_mse: float
    baseline_ood_100x_rot_rel_mse: float


@dataclass(frozen=True, slots=True)
class BisectorResult:
    """Results for Benchmark 4 (sec. 23 Bisector Unbiasedness in R^12)."""

    spatial_dim: int
    aro_mean_drift: float
    baseline_mean_drift: float


@dataclass(frozen=True, slots=True)
class SoupForestsResult:
    """Results for Benchmark 5 (sec. 20.1 Discovered 90 deg Soup/Forests & 35 deg Soup/Stew)."""

    spatial_dim: int
    aro_id_acc: float
    aro_distractor_100x_acc: float
    aro_discovered_indep_angle_deg: float
    aro_discovered_tilted_angle_deg: float
    aro_tilted_acc: float
    baseline_id_acc: float
    baseline_distractor_100x_acc: float


@dataclass(frozen=True, slots=True)
class EntityBindingResult:
    """Results for Benchmark 6 (sec. 17 Non-Coincidence Entity Binding in R^8)."""

    aro_val_acc: float
    aro_non_coincidence_energy: float
    baseline_val_acc: float


@dataclass(frozen=True, slots=True)
class FullBenchmarkReport:
    """Aggregated results for all six Track 1 benchmarks."""

    reversal: ReversalResult
    transitivity: TransitivityResult
    geometric_ood: GeometricOODResult
    bisector: BisectorResult
    soup_forests: SoupForestsResult
    entity_binding: EntityBindingResult
    elapsed_seconds: float


def _count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _rel_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    centered = target - target.mean(dim=0, keepdim=True)
    var = (centered * centered).sum(dim=-1).mean().clamp_min(1e-30)
    return ((pred - target) ** 2).sum(dim=-1).mean() / var


def run_reversal_benchmark(steps: int = 350) -> ReversalResult:
    """Benchmark 1: Train forward-only `(a, r) -> b` in R^16; zero-shot test reverse."""
    seed_all(7)
    data = make_reversal_dataset(num_relations=4, pairs_per_relation=16, seed=7)
    aro = AROBipolarKG(data.num_entities, data.num_relations, spatial_dim=16)
    base = BilinearKGBaseline(data.num_entities, data.num_relations, spatial_dim=16)

    opt_aro: torch.optim.Optimizer = torch.optim.Adam(aro.parameters(), lr=0.05)
    opt_base: torch.optim.Optimizer = torch.optim.Adam(base.parameters(), lr=0.05)
    for _ in range(steps):
        opt_aro.zero_grad()
        loss_a = fn.cross_entropy(aro.query_logits(data.src, data.rel), data.dst)
        backward_loss(loss_a + 0.05 * aro.non_coincidence_loss())
        step_optimizer(opt_aro)

        opt_base.zero_grad()
        loss_b = fn.cross_entropy(base.query_logits(data.src, data.rel), data.dst)
        backward_loss(loss_b)
        step_optimizer(opt_base)

    with torch.no_grad():
        a_fwd = float((aro.query_logits(data.src, data.rel).argmax(-1) == data.dst).float().mean().item())
        a_rev = float(
            (aro.query_logits(data.dst, data.rel, reverse=True).argmax(-1) == data.src).float().mean().item()
        )
        b_fwd = float((base.query_logits(data.src, data.rel).argmax(-1) == data.dst).float().mean().item())
        b_rev = float(
            (base.query_logits(data.dst, data.rel, reverse=True).argmax(-1) == data.src).float().mean().item()
        )
    return ReversalResult(
        aro_forward_acc=a_fwd,
        aro_reverse_acc=a_rev,
        aro_mean_rel_angle_deg=aro.axes_bank.mean_off_diagonal_angle_deg(),
        baseline_forward_acc=b_fwd,
        baseline_reverse_acc=b_rev,
    )


def run_transitivity_benchmark(relax_steps: int = 200) -> TransitivityResult:
    """Benchmark 2: Unseen 2..11-hop transitivity and cycle contradiction detection in R^12."""
    correct_hops = 0
    total_hops = 0
    ok_energies: list[float] = []
    for chain_len in (6, 8, 10, 12):
        edges = torch.tensor([[i, i + 1] for i in range(chain_len - 1)], dtype=torch.long)
        pts, axis, energy = relax_bipolar_ordering(
            chain_len,
            edges,
            RelaxOrderConfig(spatial_dim=12, steps=relax_steps, seed=chain_len),
        )
        ok_energies.append(energy)
        for i in range(chain_len):
            for j in range(i + 2, chain_len):
                d_pos = float(safe_sqrt(((pts[j] - (pts[i] + axis)) ** 2).sum()).item())
                d_neg = float(safe_sqrt(((pts[j] - (pts[i] - axis)) ** 2).sum()).item())
                correct_hops += int(d_pos < d_neg)
                total_hops += 1

    bad_energies: list[float] = []
    for cycle_len in (3, 4, 5, 6):
        cyc = torch.tensor(
            [[i, (i + 1) % cycle_len] for i in range(cycle_len)],
            dtype=torch.long,
        )
        _, _, energy = relax_bipolar_ordering(
            cycle_len,
            cyc,
            RelaxOrderConfig(spatial_dim=12, steps=relax_steps, seed=100 + cycle_len),
        )
        bad_energies.append(energy)

    threshold = 0.1
    detected = sum(e < threshold for e in ok_energies) + sum(e >= threshold for e in bad_energies)
    total_graphs = len(ok_energies) + len(bad_energies)
    return TransitivityResult(
        unseen_multihop_acc=correct_hops / max(1, total_hops),
        consistent_mean_energy=sum(ok_energies) / len(ok_energies),
        contradiction_mean_energy=sum(bad_energies) / len(bad_energies),
        contradiction_detection_acc=detected / total_graphs,
    )


def run_geometric_ood_benchmark(steps: int = 400, batch_size: int = 256) -> GeometricOODResult:
    """Benchmark 3: Parallelogram completion in R^10; zero-shot test 10x and 100x+O(10)."""
    seed_all(42)
    spatial_dim = 10
    aro = AROGeometricConstructor(
        GeometricConstructorConfig(num_channels=12, n_layers=2, n_heads=4, num_witnesses=2)
    )
    base = TransformerGeometricBaseline(spatial_dim=spatial_dim, d_model=48, n_layers=3, n_heads=4)

    train_b = make_geometric_batch(batch_size, spatial_dim, scale=1.0, shift=0.0, seed=1)
    val_b = make_geometric_batch(batch_size, spatial_dim, scale=1.0, shift=0.0, seed=2)
    ood10 = make_geometric_batch(batch_size, spatial_dim, scale=10.0, shift=0.0, seed=3)
    ood100 = make_geometric_batch(
        batch_size, spatial_dim, scale=100.0, shift=500.0, rotate=True, seed=4
    )

    opt_a: torch.optim.Optimizer = torch.optim.AdamW(aro.parameters(), lr=0.015, weight_decay=1e-4)
    opt_b: torch.optim.Optimizer = torch.optim.AdamW(base.parameters(), lr=0.01, weight_decay=1e-4)
    for step in range(steps):
        decay = 0.1 + 0.9 * (1.0 - step / max(1, steps))
        for g in opt_a.param_groups:
            g["lr"] = 0.015 * decay
        opt_a.zero_grad()
        pred_a, _ = aro.forward(train_b.pts)
        backward_loss(_rel_mse(pred_a, train_b.target))
        _ = torch.nn.utils.clip_grad_norm_(aro.parameters(), 1.0)
        step_optimizer(opt_a)

        opt_b.zero_grad()
        backward_loss(_rel_mse(base.forward(train_b.pts), train_b.target))
        _ = torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
        step_optimizer(opt_b)

    with torch.no_grad():
        pa_val, _ = aro.forward(val_b.pts)
        pa_10, _ = aro.forward(ood10.pts)
        pa_100, _ = aro.forward(ood100.pts)
        return GeometricOODResult(
            spatial_dim=spatial_dim,
            aro_params=_count_params(aro),
            baseline_params=_count_params(base),
            aro_val_rel_mse=float(_rel_mse(pa_val, val_b.target).item()),
            aro_ood_10x_rel_mse=float(_rel_mse(pa_10, ood10.target).item()),
            aro_ood_100x_rot_rel_mse=float(_rel_mse(pa_100, ood100.target).item()),
            baseline_val_rel_mse=float(_rel_mse(base.forward(val_b.pts), val_b.target).item()),
            baseline_ood_10x_rel_mse=float(_rel_mse(base.forward(ood10.pts), ood10.target).item()),
            baseline_ood_100x_rot_rel_mse=float(_rel_mse(base.forward(ood100.pts), ood100.target).item()),
        )


def _sample_bisector_workspace(num_ch: int, dim: int) -> torch.Tensor:
    """Sample a 5-point bisector-symmetric workspace `(A, B, P, Q, M)` in R^{dim}."""
    u = torch.randn(dim, dtype=torch.float64)
    u = safe_div(u, safe_sqrt((u * u).sum()))
    r_bis = torch.eye(dim, dtype=torch.float64) - 2.0 * torch.outer(u, u)
    pt_a = torch.randn(num_ch, dim, dtype=torch.float64)
    raw_pq = torch.randn(2, num_ch, dim, dtype=torch.float64)
    pq = raw_pq - (raw_pq @ u).unsqueeze(-1) * u
    pt_m = 0.5 * (pq[0] + pq[1])
    return torch.stack([pt_a, pt_a @ r_bis.T, pq[0], pq[1], pt_m], dim=0).unsqueeze(0)


def run_bisector_benchmark(trials: int = 16) -> BisectorResult:
    """Benchmark 4: Measure sec. 23 bisector drift `|d(M', A') - d(M', B')|` in R^12."""
    seed_all(23)
    dim, num_ch = 12, 8
    aro_layers = [
        AROLayer(AROLayerConfig(num_channels=num_ch, n_heads=4, scalar_dim=0, causal=False)).double()
        for _ in range(4)
    ]
    tf_base = TransformerGeometricBaseline(
        spatial_dim=dim, d_model=48, n_layers=4, n_heads=4
    ).double()

    aro_drifts: list[float] = []
    tf_drifts: list[float] = []
    with torch.no_grad():
        for _ in range(trials):
            ws = _sample_bisector_workspace(num_ch, dim)
            y = ws
            for layer in aro_layers:
                y, _ = layer.forward(y)
            d_aro = channel_pairwise_dist(y)[0]
            aro_drifts.append(
                abs(float(d_aro[(4, 0)].item()) - float(d_aro[(4, 1)].item()))
                / float(d_aro.mean().clamp_min(1e-12).item())
            )

            out_pt = tf_base.forward(ws[:, :, 0, :])[0]
            d_ma = float(safe_sqrt(((out_pt - ws[(0, 0, 0)]) ** 2).sum()).item())
            d_mb = float(safe_sqrt(((out_pt - ws[(0, 1, 0)]) ** 2).sum()).item())
            tf_drifts.append(abs(d_ma - d_mb) / max(1e-12, d_ma + d_mb))

    return BisectorResult(
        spatial_dim=dim,
        aro_mean_drift=sum(aro_drifts) / len(aro_drifts),
        baseline_mean_drift=sum(tf_drifts) / len(tf_drifts),
    )


def _train_tilted_soup_stew(spatial_dim: int, steps: int) -> tuple[float, float]:
    """Train free bipolar axes on genuinely tilted concepts (35 deg) and return `(angle, acc)`."""
    tr_tilt = make_soup_stew_dataset(2048, spatial_dim, tilt_deg=35.0, seed=15)
    va_tilt = make_soup_stew_dataset(512, spatial_dim, tilt_deg=35.0, seed=16)
    aro_tilt = AROSoupForestsModel(spatial_dim=spatial_dim, num_factors=2)
    opt_t: torch.optim.Optimizer = torch.optim.Adam(aro_tilt.parameters(), lr=0.05)
    for _ in range(steps):
        opt_t.zero_grad()
        backward_loss(fn.binary_cross_entropy_with_logits(aro_tilt.forward(tr_tilt.x), tr_tilt.labels))
        step_optimizer(opt_t)
    with torch.no_grad():
        # Evaluate on va_tilt using tr_tilt's true_axes for labels consistency
        va_scores = torch.matmul(va_tilt.x, tr_tilt.true_axes.transpose(-1, -2))
        va_labels = (va_scores > 0.0).to(torch.float32)
        acc = float(((aro_tilt.forward(va_tilt.x) > 0.0) == (va_labels > 0.5)).float().mean().item())
        return aro_tilt.axes_bank.angle_between_deg(0, 1), acc


def run_soup_forests_benchmark(steps: int = 500) -> SoupForestsResult:
    """Benchmark 5: Discover 90 deg (Soup/Forests) & 35 deg (Soup/Stew) with ZERO forced orth."""
    seed_all(11)
    spatial_dim = 16
    num_factors = 4
    train_d = make_soup_forests_dataset(
        2048, spatial_dim, num_factors, distractor_scale=1.0, seed=10
    )
    val_d = make_soup_forests_dataset(
        512, spatial_dim, num_factors, distractor_scale=1.0, true_axes=train_d.true_axes, seed=11
    )
    ood_d = make_soup_forests_dataset(
        512, spatial_dim, num_factors, distractor_scale=100.0, true_axes=train_d.true_axes, seed=12
    )

    aro = AROSoupForestsModel(spatial_dim=spatial_dim, num_factors=num_factors)
    base = StandardSoupForestsBaseline(spatial_dim=spatial_dim, num_factors=num_factors)
    opt_a: torch.optim.Optimizer = torch.optim.Adam(aro.parameters(), lr=0.05)
    opt_b: torch.optim.Optimizer = torch.optim.Adam(base.parameters(), lr=0.03)
    for _ in range(steps):
        opt_a.zero_grad()
        backward_loss(fn.binary_cross_entropy_with_logits(aro.forward(train_d.x), train_d.labels))
        step_optimizer(opt_a)

        opt_b.zero_grad()
        backward_loss(fn.binary_cross_entropy_with_logits(base.forward(train_d.x), train_d.labels))
        step_optimizer(opt_b)

    tilt_angle, tilt_acc = _train_tilted_soup_stew(spatial_dim, steps)
    with torch.no_grad():
        a_id = float(((aro.forward(val_d.x) > 0.0) == (val_d.labels > 0.5)).float().mean().item())
        a_ood = float(
            ((aro.forward(ood_d.x)[:, 0] > 0.0) == (ood_d.labels[:, 0] > 0.5)).float().mean().item()
        )
        b_id = float(((base.forward(val_d.x) > 0.0) == (val_d.labels > 0.5)).float().mean().item())
        b_ood = float(
            ((base.forward(ood_d.x)[:, 0] > 0.0) == (ood_d.labels[:, 0] > 0.5))
            .float()
            .mean()
            .item()
        )
    return SoupForestsResult(
        spatial_dim=spatial_dim,
        aro_id_acc=a_id,
        aro_distractor_100x_acc=a_ood,
        aro_discovered_indep_angle_deg=aro.axes_bank.mean_off_diagonal_angle_deg(),
        aro_discovered_tilted_angle_deg=tilt_angle,
        aro_tilted_acc=tilt_acc,
        baseline_id_acc=b_id,
        baseline_distractor_100x_acc=b_ood,
    )


def run_entity_binding_benchmark(
    steps: int = 450,
    train_size: int = 1024,
    val_size: int = 256,
) -> EntityBindingResult:
    """Benchmark 6: Long-context entity-attribute binding with Non-Coincidence in R^8."""
    seed_all(19)
    tr = make_entity_binding_dataset(
        train_size, num_entities=24, num_attrs=8, num_pairs=6, seed=20
    )
    va = make_entity_binding_dataset(val_size, num_entities=24, num_attrs=8, num_pairs=6, seed=21)

    aro = AROEntityBinder(
        EntityBinderConfig(
            num_tokens=tr.num_tokens,
            num_classes=tr.num_classes,
            num_channels=10,
            spatial_dim=8,
            n_layers=3,
            n_heads=4,
            scalar_dim=48,
            relax_steps=1,
        )
    )
    base = StandardEntityBinder(
        num_tokens=tr.num_tokens,
        num_classes=tr.num_classes,
        d_model=64,
        n_layers=3,
        n_heads=4,
    )
    opt_a: torch.optim.Optimizer = torch.optim.AdamW(aro.parameters(), lr=6e-3, weight_decay=1e-4)
    opt_b: torch.optim.Optimizer = torch.optim.AdamW(base.parameters(), lr=4e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(22)
    for _ in range(steps):
        idx = torch.randint(0, train_size, (min(128, train_size),), generator=gen)
        opt_a.zero_grad()
        logits_a, nc_e = aro.forward(tr.token_ids[idx])
        backward_loss(fn.cross_entropy(logits_a, tr.targets[idx]) + 0.05 * nc_e)
        step_optimizer(opt_a)

        opt_b.zero_grad()
        backward_loss(fn.cross_entropy(base.forward(tr.token_ids[idx]), tr.targets[idx]))
        step_optimizer(opt_b)

    with torch.no_grad():
        va_logits_a, va_nc = aro.forward(va.token_ids)
        return EntityBindingResult(
            aro_val_acc=float((va_logits_a.argmax(-1) == va.targets).float().mean().item()),
            aro_non_coincidence_energy=float(va_nc.item()),
            baseline_val_acc=float(
                (base.forward(va.token_ids).argmax(-1) == va.targets).float().mean().item()
            ),
        )


def run_all_benchmarks(
    cfg: BenchmarkSuiteConfig | None = None,
    output_path: Path | None = None,
) -> FullBenchmarkReport:
    """Execute all six Track 1 benchmarks and optionally write JSON report."""
    conf = cfg if cfg is not None else BenchmarkSuiteConfig()
    torch.set_num_threads(conf.num_threads)
    t0 = time.perf_counter()

    rev = run_reversal_benchmark(steps=conf.kg_steps)
    trans = run_transitivity_benchmark(relax_steps=conf.order_relax_steps)
    geo = run_geometric_ood_benchmark(steps=conf.geo_steps, batch_size=conf.geo_batch_size)
    bis = run_bisector_benchmark(trials=16)
    sf = run_soup_forests_benchmark(steps=conf.sf_steps)
    bind = run_entity_binding_benchmark(
        steps=conf.bind_steps,
        train_size=conf.bind_train_size,
        val_size=conf.bind_val_size,
    )

    report = FullBenchmarkReport(
        reversal=rev,
        transitivity=trans,
        geometric_ood=geo,
        bisector=bis,
        soup_forests=sf,
        entity_binding=bind,
        elapsed_seconds=time.perf_counter() - t0,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _ = output_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def format_report_summary(report: FullBenchmarkReport) -> str:
    """Render a concise tabular summary of all six Track 1 benchmarks."""
    lines = [
        f"=== Track 1: ARO-R vs. Matched Transformer ({report.elapsed_seconds:.1f}s) ===",
        f"1. Reversal Curse (R^16):   ARO fwd={report.reversal.aro_forward_acc:.1%} rev={report.reversal.aro_reverse_acc:.1%} "
        + f"| Base fwd={report.reversal.baseline_forward_acc:.1%} rev={report.reversal.baseline_reverse_acc:.1%}",
        f"2. Transitivity & Cycles:   unseen hops={report.transitivity.unseen_multihop_acc:.1%} "
        + f"| ok_E={report.transitivity.consistent_mean_energy:.4f} cyc_E={report.transitivity.contradiction_mean_energy:.4f} "
        + f"| detect={report.transitivity.contradiction_detection_acc:.1%}",
        f"3. Geometric OOD (R^{report.geometric_ood.spatial_dim}):   "
        + f"ARO ({report.geometric_ood.aro_params}p) val={report.geometric_ood.aro_val_rel_mse:.5f} "
        + f"100x+O(N)={report.geometric_ood.aro_ood_100x_rot_rel_mse:.5f} "
        + f"| TF ({report.geometric_ood.baseline_params}p) val={report.geometric_ood.baseline_val_rel_mse:.5f} "
        + f"100x+O(N)={report.geometric_ood.baseline_ood_100x_rot_rel_mse:.5f}",
        f"4. Sec 23 Bisector (R^{report.bisector.spatial_dim}):  "
        + f"ARO drift={report.bisector.aro_mean_drift:.2e} | TF drift={report.bisector.baseline_mean_drift:.2e}",
        f"5. Soup/Forests & Stew (R^{report.soup_forests.spatial_dim}): "
        + f"ARO id={report.soup_forests.aro_id_acc:.1%} 100x={report.soup_forests.aro_distractor_100x_acc:.1%} "
        + f"(indep={report.soup_forests.aro_discovered_indep_angle_deg:.1f}deg, "
        + f"stew={report.soup_forests.aro_discovered_tilted_angle_deg:.1f}deg/{report.soup_forests.aro_tilted_acc:.1%}) "
        + f"| MLP id={report.soup_forests.baseline_id_acc:.1%} 100x={report.soup_forests.baseline_distractor_100x_acc:.1%}",
        f"6. Entity Binding (R^8):    ARO val={report.entity_binding.aro_val_acc:.1%} "
        + f"(nc_E={report.entity_binding.aro_non_coincidence_energy:.4f}) "
        + f"| TF val={report.entity_binding.baseline_val_acc:.1%}",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for running the Track 1 benchmark suite."""
    out = Path("results/benchmark_results.json")
    report = run_all_benchmarks(output_path=out)
    print(format_report_summary(report))


if __name__ == "__main__":  # pragma: no cover
    main()
