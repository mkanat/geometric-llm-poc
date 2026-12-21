"""Agent-oriented training telemetry & health inspector for ARO scaling runs.

Reads local or Modal (`aro-runs`) lightweight JSON/JSONL telemetry artifacts (`telemetry.json`,
`metrics.jsonl`, `segment_result.json`, `failures/*.json`) without touching large checkpoints,
evaluates automated anomaly checks, computes local BPB scaling slopes and ETA/cost forecasts,
and supports multi-run sweep comparisons.

Usage:
  uv run python tools/inspect_run.py tmp/my_run
  uv run python tools/inspect_run.py --modal aro717_c6_7b_main
  uv run python tools/inspect_run.py --modal --json run_a run_b run_c
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

from aro.train.sota_717m import MODAL_H100_USD_PER_HOUR


def _load_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
        return cast("dict[str, object]", raw) if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _load_metrics_history(
    run_dir: Path, res_latest: dict[str, object] | None = None
) -> list[dict[str, object]]:
    """Load deduplicated, step-ordered eval history from `metrics.jsonl` or `segment_result.json`."""
    by_step: dict[int, dict[str, object]] = {}
    jsonl_path = run_dir / "metrics.jsonl"
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                rec = cast("object", json.loads(line_s))
            except ValueError:
                rec = None
            if isinstance(rec, dict) and "step" in rec:
                rec_d = cast("dict[str, object]", rec)
                by_step[int(cast("int", rec_d["step"]))] = rec_d
    if res_latest is not None and isinstance(res_latest.get("history"), list):
        for item in cast("list[object]", res_latest["history"]):
            if isinstance(item, dict) and "step" in item:
                item_d = cast("dict[str, object]", item)
                step = int(cast("int", item_d["step"]))
                _ = by_step.setdefault(step, item_d)
    return [by_step[s] for s in sorted(by_step)]


def _local_bpb_slope(history: list[dict[str, object]]) -> float | None:
    """Compute local log-learning slope `-ΔBPB / Δln(tokens)` over the second half of eval points."""
    pts = [
        (int(cast("int", h["tokens_seen"])), float(cast("float", h["dev_bpb"])))
        for h in history
        if int(cast("int", h.get("tokens_seen", 0))) > 0
        and isinstance(h.get("dev_bpb"), (int, float))
        and math.isfinite(float(cast("float", h["dev_bpb"])))
    ]
    if len(pts) < 2:
        return None
    start_idx = max(0, len(pts) // 2 - 1)
    t0, b0 = pts[start_idx]
    t1, b1 = pts[-1]
    if t1 <= t0:
        return None
    return round(-(b1 - b0) / math.log(float(t1) / float(t0)), 5)


def summarize_run_dir(run_dir: Path, *, gpu_count: int = 4) -> dict[str, object]:  # noqa: PLR0912, PLR0914, PLR0915
    """Summarize telemetry, scaling slope, ETA/cost, and health alerts for one run directory."""
    tel = _load_json(run_dir / "telemetry.json")
    res_latest = _load_json(run_dir / "segment_result.json")
    history = _load_metrics_history(run_dir, res_latest)
    failures_dir = run_dir / "failures"
    failures: list[dict[str, object]] = []
    if failures_dir.is_dir():
        for fp in sorted(failures_dir.glob("*.json")):
            fdoc = _load_json(fp)
            if fdoc is not None:
                failures.append(
                    {
                        "file": fp.name,
                        **{
                            k: fdoc[k]
                            for k in ("error_type", "error_message", "last_step_reached", "attempt_id")
                            if k in fdoc
                        },
                    }
                )

    run_name = run_dir.name
    if tel is not None and isinstance(tel.get("run_name"), str):
        run_name = str(tel["run_name"])
    elif res_latest is not None and isinstance(res_latest.get("run_name"), str):
        run_name = str(res_latest["run_name"])

    counters = cast("dict[str, object]", tel.get("counters", {})) if tel is not None else {}
    dev_eval = cast("dict[str, object]", tel.get("dev_eval", {})) if tel is not None else {}
    opt_info = cast("dict[str, object]", tel.get("optimization", {})) if tel is not None else {}
    last_h = history[-1] if history else {}

    step = int(cast("int", counters.get("end_step", last_h.get("step", 0))))
    target_steps = int(
        cast(
            "int",
            counters.get(
                "target_steps",
                last_h.get("target_steps", (res_latest or {}).get("target_steps", 0)),
            ),
        )
    )
    tokens_seen = int(cast("int", counters.get("tokens_seen", last_h.get("tokens_seen", 0))))
    nonfinite = int(cast("int", counters.get("nonfinite_events", last_h.get("nonfinite_events", 0))))
    cum_clipped = int(
        cast("int", counters.get("cumulative_clipped_steps", last_h.get("cumulative_clipped_steps", 0)))
    )
    clip_frac = float(cum_clipped) / float(max(1, step))

    dev_bpbs = [float(cast("float", h["dev_bpb"])) for h in history if isinstance(h.get("dev_bpb"), (int, float))]
    dev_nlls = [float(cast("float", h["dev_nll"])) for h in history if isinstance(h.get("dev_nll"), (int, float))]
    tps_vals = [
        float(cast("float", h["tokens_per_sec"]))
        for h in history
        if isinstance(h.get("tokens_per_sec"), (int, float)) and float(cast("float", h["tokens_per_sec"])) > 0
    ]
    max_gns = [
        float(cast("float", h["max_grad_norm_interval"]))
        for h in history
        if isinstance(h.get("max_grad_norm_interval"), (int, float))
    ]

    latest_bpb = (
        float(cast("float", dev_eval["dev_bpb"]))
        if isinstance(dev_eval.get("dev_bpb"), (int, float))
        else (dev_bpbs[-1] if dev_bpbs else None)
    )
    latest_nll = (
        float(cast("float", dev_eval["dev_nll"]))
        if isinstance(dev_eval.get("dev_nll"), (int, float))
        else (dev_nlls[-1] if dev_nlls else None)
    )
    min_bpb = min(dev_bpbs) if dev_bpbs else latest_bpb
    min_nll = min(dev_nlls) if dev_nlls else latest_nll
    median_tps = statistics.median(tps_vals) if tps_vals else (
        float(cast("float", res_latest["tokens_per_sec"]))
        if res_latest is not None and isinstance(res_latest.get("tokens_per_sec"), (int, float))
        else None
    )
    latest_tps = tps_vals[-1] if tps_vals else median_tps
    peak_vram = (
        float(cast("float", res_latest["peak_vram_mib"]))
        if res_latest is not None and isinstance(res_latest.get("peak_vram_mib"), (int, float))
        else (
            float(cast("float", last_h["peak_vram_mib"]))
            if isinstance(last_h.get("peak_vram_mib"), (int, float))
            else None
        )
    )
    max_gn = max(max_gns) if max_gns else None
    last_gn = (
        float(cast("float", last_h["grad_norm"]))
        if isinstance(last_h.get("grad_norm"), (int, float))
        else (
            float(cast("float", opt_info["last_grad_norm"]))
            if isinstance(opt_info.get("last_grad_norm"), (int, float))
            else None
        )
    )

    mod_gns_raw = opt_info.get("module_grad_norms")
    mod_gns = (
        {str(k): round(float(cast("float", v)), 5) for k, v in cast("dict[str, object]", mod_gns_raw).items()}
        if isinstance(mod_gns_raw, dict)
        else None
    )

    # Automated anomaly detection.
    severity = "HEALTHY"
    alerts: list[str] = []

    def _raise_sev(level: str, msg: str) -> None:
        nonlocal severity
        alerts.append(f"{level}: {msg}")
        if level == "CRITICAL" or (level == "WARN" and severity == "HEALTHY"):
            severity = level

    if nonfinite > 0:
        _raise_sev("CRITICAL", f"nonfinite_events={nonfinite}")
    if failures:
        run_done = tel is not None and tel.get("status") == "completed"
        _raise_sev("WARN" if run_done else "CRITICAL", f"{len(failures)} failure receipt(s) recorded")
    if latest_nll is not None and min_nll is not None and len(dev_nlls) >= 3:
        reg = latest_nll - min_nll
        if reg > 0.25:
            _raise_sev("CRITICAL", f"dev_nll regressed +{reg:.4f} above min ({min_nll:.4f} -> {latest_nll:.4f})")
        elif reg > 0.05:
            _raise_sev("WARN", f"dev_nll regressed +{reg:.4f} above min ({min_nll:.4f} -> {latest_nll:.4f})")
    if step >= 50 and clip_frac > 0.25:
        _raise_sev("WARN", f"high clip_fraction={clip_frac:.1%}")
    if max_gn is not None and max_gn > 5.0:
        _raise_sev("WARN", f"grad norm spike max_grad_norm={max_gn:.2f}")
    if len(tps_vals) >= 3 and median_tps is not None and latest_tps is not None and latest_tps < 0.85 * median_tps:
        _raise_sev("WARN", f"throughput drop latest={latest_tps:,.0f} < 85% of median={median_tps:,.0f} tok/s")
    if mod_gns:
        pos_vals = [v for v in mod_gns.values() if v > 0.0]
        zero_mods = [k for k, v in mod_gns.items() if v <= 0.0]
        if zero_mods:
            _raise_sev("WARN", f"zero module grad norm(s): {zero_mods}")
        if len(pos_vals) >= 2:
            med_m = statistics.median(pos_vals)
            hot_mods = [k for k, v in mod_gns.items() if v > 10.0 * med_m]
            if hot_mods:
                _raise_sev("WARN", f"module grad norm >10x median ({med_m:.4f}): {hot_mods}")

    # Progress & ETA forecast.
    tok_per_step = int(tokens_seen // step) if step > 0 else 0
    rem_steps = max(0, target_steps - step) if target_steps > 0 else 0
    rem_tokens = rem_steps * tok_per_step
    eta_hours = (
        round(rem_tokens / (median_tps * 3600.0), 3)
        if (rem_tokens > 0 and median_tps is not None and median_tps > 0)
        else 0.0
    )
    est_rem_usd = round(eta_hours * MODAL_H100_USD_PER_HOUR * float(gpu_count), 2)

    return {
        "run_name": run_name,
        "run_status": str(tel.get("status", "in_progress")) if tel is not None else ("in_progress" if history else "empty"),
        "health": severity,
        "alerts": alerts,
        "step": step,
        "target_steps": target_steps,
        "pct_done": round(100.0 * step / float(target_steps), 2) if target_steps > 0 else 0.0,
        "tokens_seen": tokens_seen,
        "latest_dev_bpb": round(latest_bpb, 5) if latest_bpb is not None else None,
        "min_dev_bpb": round(min_bpb, 5) if min_bpb is not None else None,
        "latest_dev_nll": round(latest_nll, 5) if latest_nll is not None else None,
        "min_dev_nll": round(min_nll, 5) if min_nll is not None else None,
        "local_bpb_slope": _local_bpb_slope(history),
        "latest_train_loss": (
            round(float(cast("float", last_h["train_loss"])), 5)
            if isinstance(last_h.get("train_loss"), (int, float))
            else None
        ),
        "latest_lr": (
            float(cast("float", last_h["lr"])) if isinstance(last_h.get("lr"), (int, float)) else None
        ),
        "latest_grad_norm": round(last_gn, 4) if last_gn is not None else None,
        "max_grad_norm": round(max_gn, 4) if max_gn is not None else None,
        "clip_fraction": round(clip_frac, 4),
        "nonfinite_events": nonfinite,
        "median_tok_per_s": round(median_tps, 1) if median_tps is not None else None,
        "latest_tok_per_s": round(latest_tps, 1) if latest_tps is not None else None,
        "peak_vram_mib": round(peak_vram, 1) if peak_vram is not None else None,
        "eta_hours": eta_hours,
        "est_remaining_usd": est_rem_usd,
        "eval_points": len(history),
        "module_grad_norms": mod_gns,
        "geometry_diagnostics": tel.get("geometry_diagnostics") if tel is not None else None,
        "precision_diagnostics": tel.get("precision_diagnostics") if tel is not None else None,
        "failures": failures,
    }


def fetch_modal_run_telemetry(run_name: str, dest_dir: Path, *, volume_name: str = "aro-runs") -> Path:
    """Download only lightweight telemetry files for `run_name` from Modal `aro-runs`."""
    run_out = dest_dir / run_name
    run_out.mkdir(parents=True, exist_ok=True)
    for rel in ("telemetry.json", "metrics.jsonl", "segment_result.json"):
        _ = subprocess.run(  # noqa: S603
            ["modal", "volume", "get", "--force", volume_name, f"/{run_name}/{rel}", str(run_out / rel)],  # noqa: S607
            check=False,
            capture_output=True,
        )
    _ = subprocess.run(  # noqa: S603
        ["modal", "volume", "get", "--force", volume_name, f"/{run_name}/failures", str(run_out / "failures")],  # noqa: S607
        check=False,
        capture_output=True,
    )
    return run_out


def _format_table(summaries: list[dict[str, object]]) -> str:
    hdr = (
        f"{'run_name':34s} {'health':8s} {'step':13s} {'dev_bpb':8s} {'min_bpb':8s} "
        + f"{'slope':7s} {'max_gn':7s} {'clip%':6s} {'tok/s':9s} {'vram':7s}"
    )
    lines = [hdr, "-" * len(hdr)]
    for s in summaries:
        step_str = f"{s['step']}/{s['target_steps']}"
        bpb_s = f"{s['latest_dev_bpb']:.4f}" if isinstance(s["latest_dev_bpb"], float) else "-"
        mbpb_s = f"{s['min_dev_bpb']:.4f}" if isinstance(s["min_dev_bpb"], float) else "-"
        sl_s = f"{s['local_bpb_slope']:.4f}" if isinstance(s["local_bpb_slope"], float) else "-"
        gn_s = f"{s['max_grad_norm']:.2f}" if isinstance(s["max_grad_norm"], float) else "-"
        cl_s = f"{100.0 * float(cast('float', s['clip_fraction'])):5.1f}%"
        tps_s = f"{s['median_tok_per_s']:,.0f}" if isinstance(s["median_tok_per_s"], float) else "-"
        vr_s = f"{s['peak_vram_mib']:.0f}M" if isinstance(s["peak_vram_mib"], float) else "-"
        lines.append(
            f"{str(s['run_name'])[:34]:34s} {s['health']!s:8s} {step_str:13s} "
            + f"{bpb_s:8s} {mbpb_s:8s} {sl_s:7s} {gn_s:7s} {cl_s:6s} {tps_s:9s} {vr_s:7s}"
        )
        alerts = cast("list[str]", s["alerts"])
        for a in alerts:
            lines.append(f"  ! {a}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for inspecting one or more local or Modal ARO training runs."""
    parser = argparse.ArgumentParser(description="Inspect ARO training run telemetry and health.")
    _ = parser.add_argument("runs", nargs="+", help="Local run directories or Modal run names (with --modal).")
    _ = parser.add_argument("--modal", action="store_true", help="Fetch lightweight telemetry from Modal aro-runs.")
    _ = parser.add_argument("--volume", default="aro-runs", help="Modal runs volume name (default: aro-runs).")
    _ = parser.add_argument("--gpu-count", type=int, default=4, help="GPU count for ETA cost forecast (default: 4).")
    _ = parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)
    run_targets = cast("list[str]", args.runs)
    use_modal = bool(cast("bool", args.modal))
    volume = str(cast("str", args.volume))
    gpu_count = int(cast("int", args.gpu_count))
    as_json = bool(cast("bool", args.as_json))

    summaries: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="aro_inspect_") as td:
        tmp_root = Path(td)
        for target in run_targets:
            run_dir = (
                fetch_modal_run_telemetry(target, tmp_root, volume_name=volume)
                if use_modal
                else Path(target)
            )
            summaries.append(summarize_run_dir(run_dir, gpu_count=gpu_count))

    if as_json:
        payload: object = summaries[0] if len(summaries) == 1 else summaries
        _ = sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    else:
        _ = sys.stdout.write(_format_table(summaries) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
