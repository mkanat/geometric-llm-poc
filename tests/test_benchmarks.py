from __future__ import annotations

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

import pytest
import torch

from aro.train.train_benchmarks import (
    BenchmarkSuiteConfig,
    format_report_summary,
    run_all_benchmarks,
    run_bisector_benchmark,
    run_transitivity_benchmark,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def restore_torch_threads() -> Iterator[None]:
    """`run_all_benchmarks` sets the global torch thread count; keep it from leaking."""
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def test_aro_layers_preserve_bisector_symmetry_exactly() -> None:
    """Sec. 23: ARO layers keep M equidistant from mirror-image A and B; a Transformer does not."""
    res = run_bisector_benchmark(trials=4)
    assert res.aro_mean_drift < 1e-10
    assert res.baseline_mean_drift > 1e-4


def test_bipolar_ordering_infers_unseen_hops_and_flags_cycles() -> None:
    res = run_transitivity_benchmark(relax_steps=50)
    assert res.unseen_multihop_acc == pytest.approx(1.0)
    assert res.contradiction_mean_energy > 10 * res.consistent_mean_energy


@pytest.mark.usefixtures("restore_torch_threads")
def test_run_all_benchmarks_is_deterministic_and_writes_json_report(
    tmp_path: Path,
) -> None:
    cfg = BenchmarkSuiteConfig(
        kg_steps=2,
        geo_steps=2,
        sf_steps=2,
        bind_steps=2,
        order_relax_steps=5,
        geo_batch_size=16,
        bind_train_size=32,
        bind_val_size=16,
        num_threads=1,
    )
    out_file = tmp_path / "nested" / "bench.json"
    report = run_all_benchmarks(cfg, output_path=out_file)
    # Every benchmark is seeded, so a rerun (without writing a file) reproduces the report.
    rerun = run_all_benchmarks(cfg)
    assert replace(rerun, elapsed_seconds=report.elapsed_seconds) == report
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["bench.json", "nested"]
    assert json.loads(out_file.read_text(encoding="utf-8")) == json.loads(
        json.dumps(asdict(report))
    )
    assert report.elapsed_seconds > 0.0
    for acc in (
        report.reversal.aro_forward_acc,
        report.transitivity.contradiction_detection_acc,
        report.soup_forests.aro_id_acc,
        report.entity_binding.aro_val_acc,
    ):
        assert 0.0 <= acc <= 1.0
    # Header plus one line per benchmark.
    assert len(format_report_summary(report).splitlines()) == 7
