from __future__ import annotations

from typing import TYPE_CHECKING

from aro.train.train_benchmarks import (
    BenchmarkSuiteConfig,
    format_report_summary,
    main,
    run_all_benchmarks,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_track1_benchmarks_smoke_and_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = BenchmarkSuiteConfig(
        kg_steps=2,
        geo_steps=2,
        sf_steps=2,
        bind_steps=2,
        order_relax_steps=5,
        geo_batch_size=16,
        bind_train_size=32,
        bind_val_size=16,
        num_threads=2,
    )
    out_file = tmp_path / "bench.json"
    report = run_all_benchmarks(cfg, output_path=out_file)
    assert out_file.exists()
    summary = format_report_summary(report)
    assert "Reversal Curse" in summary
    assert "Entity Binding" in summary

    # Exercise default cfg / output_path=None branch and main() via fast stubbed config
    report_no_file = run_all_benchmarks(cfg, output_path=None)
    assert report_no_file.elapsed_seconds >= 0.0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "aro.train.train_benchmarks.BenchmarkSuiteConfig",
        lambda: cfg,
    )
    main()
    assert (tmp_path / "results" / "benchmark_results.json").exists()
