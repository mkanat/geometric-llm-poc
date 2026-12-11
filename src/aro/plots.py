"""Pure-Python vector SVG plots for Track 1 (ARO-R) and Track 2 (ARO-LM vs. GPT)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from html import escape
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class _BarPanel:
    """Layout and series data for one grouped bar panel."""

    x0: float
    y0: float
    w: float
    h: float
    title: str
    labels: list[str]
    aro_vals: list[float]
    base_vals: list[float]
    log_scale: bool = False
    y_max: float | None = None


def _as_float(mapping: dict[str, object], key: str) -> float:
    return float(str(mapping[key]))


def _scale_y(val: float, lo: float, hi: float, *, log_scale: bool) -> float:
    if log_scale:
        lv = math.log10(max(val, 1e-18))
        l_lo = math.log10(max(lo, 1e-18))
        l_hi = math.log10(max(hi, 1e-17))
        return max(0.0, min(1.0, (lv - l_lo) / max(1e-9, l_hi - l_lo)))
    return max(0.0, min(1.0, (val - lo) / max(1e-9, hi - lo)))


def _render_bar_panel(panel: _BarPanel) -> str:
    all_vals = panel.aro_vals + panel.base_vals
    lo = min(all_vals) * 0.2 if panel.log_scale else 0.0
    hi = (
        panel.y_max
        if panel.y_max is not None
        else max(all_vals) * (3.0 if panel.log_scale else 1.15)
    )
    plot_x, plot_y = panel.x0 + 42.0, panel.y0 + 44.0
    plot_w, plot_h = panel.w - 60.0, panel.h - 92.0
    parts = [
        f'<rect x="{panel.x0:.1f}" y="{panel.y0:.1f}" width="{panel.w:.1f}" height="{panel.h:.1f}" '
        + 'fill="#ffffff" stroke="#e2e8f0" rx="8"/>',
        f'<text x="{panel.x0 + panel.w / 2:.1f}" y="{panel.y0 + 24:.1f}" text-anchor="middle" '
        + f'font-size="14" font-weight="600" fill="#0f172a">{escape(panel.title)}</text>',
        f'<line x1="{plot_x:.1f}" y1="{plot_y + plot_h:.1f}" x2="{plot_x + plot_w:.1f}" '
        + f'y2="{plot_y + plot_h:.1f}" stroke="#94a3b8" stroke-width="1.2"/>',
    ]
    slot_w = plot_w / float(len(panel.labels))
    bar_w = min(38.0, slot_w * 0.32)
    for idx, label in enumerate(panel.labels):
        cx = plot_x + (idx + 0.5) * slot_w
        for offset, val, color in (
            (-bar_w * 0.55, panel.aro_vals[idx], "#2563eb"),
            (bar_w * 0.55, panel.base_vals[idx], "#dc2626"),
        ):
            bh = max(2.0, _scale_y(val, lo, hi, log_scale=panel.log_scale) * plot_h)
            bx = cx + offset - bar_w * 0.5
            by = plot_y + plot_h - bh
            lbl = f"{val:.1e}" if panel.log_scale else f"{val:.1f}"
            parts.extend(
                [
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>',
                    f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                    + f'font-size="10" fill="#334155">{lbl}</text>',
                ]
            )
        parts.append(
            f'<text x="{cx:.1f}" y="{plot_y + plot_h + 18:.1f}" text-anchor="middle" '
            + f'font-size="11" fill="#334155">{escape(label)}</text>'
        )
    return "\n".join(parts)


def plot_track1_benchmarks(report_json: Path, out_svg: Path) -> None:
    """Render a crisp 2x2 vector SVG comparing ARO-R vs. matched Transformers."""
    data = cast("dict[str, dict[str, object]]", json.loads(report_json.read_text(encoding="utf-8")))
    rev, geo, bis = data["reversal"], data["geometric_ood"], data["bisector"]
    sf, bind, tr = data["soup_forests"], data["entity_binding"], data["transitivity"]

    panels = [
        _BarPanel(
            20,
            56,
            460,
            270,
            "Accuracy (%): Symmetry, Orthogonality & Binding",
            ["Reversal (0-shot)", "Soup/Forest 100x", "Entity Binding"],
            [
                _as_float(rev, "aro_reverse_acc") * 100.0,
                _as_float(sf, "aro_distractor_100x_acc") * 100.0,
                _as_float(bind, "aro_val_acc") * 100.0,
            ],
            [
                _as_float(rev, "baseline_reverse_acc") * 100.0,
                _as_float(sf, "baseline_distractor_100x_acc") * 100.0,
                _as_float(bind, "baseline_val_acc") * 100.0,
            ],
            y_max=115.0,
        ),
        _BarPanel(
            500,
            56,
            460,
            270,
            "Sec. 22-23 Geometric OOD in R^10 (log rel-MSE, lower better)",
            ["Val (1x)", "OOD (10x)", "OOD (100x+O(10))"],
            [
                max(1e-8, _as_float(geo, "aro_val_rel_mse")),
                max(1e-8, _as_float(geo, "aro_ood_10x_rel_mse")),
                max(1e-8, _as_float(geo, "aro_ood_100x_rot_rel_mse")),
            ],
            [
                max(1e-8, _as_float(geo, "baseline_val_rel_mse")),
                max(1e-8, _as_float(geo, "baseline_ood_10x_rel_mse")),
                max(1e-8, _as_float(geo, "baseline_ood_100x_rot_rel_mse")),
            ],
            log_scale=True,
        ),
        _BarPanel(
            20,
            344,
            460,
            250,
            "Sec. 23 Roundness: Bisector Drift in R^12 (log, lower better)",
            ["Bisector Drift"],
            [max(1e-18, _as_float(bis, "aro_mean_drift"))],
            [max(1e-18, _as_float(bis, "baseline_mean_drift"))],
            log_scale=True,
        ),
        _BarPanel(
            500,
            344,
            460,
            250,
            "Secs. 8, 14, 18: Observer Axiom Energy (Consistent vs. Cycle)",
            ["Consistent vs Cycle"],
            [_as_float(tr, "consistent_mean_energy")],
            [_as_float(tr, "contradiction_mean_energy")],
            y_max=1.3,
        ),
    ]
    svg_parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="616" viewBox="0 0 980 616" '
        + 'style="font-family: system-ui, sans-serif; background: #f8fafc;">',
        '<text x="490" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">'
        + "Track 1: ARO-R (Blue) vs. Standard Transformer / Cycle (Red)</text>",
        *[_render_bar_panel(p) for p in panels],
        "</svg>",
    ]
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    _ = out_svg.write_text("\n".join(svg_parts), encoding="utf-8")


def _render_curve_panel(
    x0: float,
    title: str,
    aro_pts: list[tuple[float, float]],
    gpt_pts: list[tuple[float, float]],
) -> str:
    w, h, y0 = 450.0, 290.0, 56.0
    px, py, pw, ph = x0 + 52.0, y0 + 42.0, w - 72.0, h - 86.0
    xs = [p[0] for p in aro_pts + gpt_pts]
    ys = [p[1] for p in aro_pts + gpt_pts]
    x_min = min(xs)
    x_max = max(*xs, x_min + 1.0)
    y_min, y_max = min(ys) * 0.9, max(ys) * 1.08

    def poly(pts: list[tuple[float, float]]) -> str:
        coords = [
            f"{px + (x - x_min) / (x_max - x_min) * pw:.1f},"
            + f"{py + ph - (y - y_min) / max(1e-9, y_max - y_min) * ph:.1f}"
            for x, y in pts
        ]
        return " ".join(coords)

    return "\n".join(
        [
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#ffffff" stroke="#e2e8f0" rx="8"/>',
            f'<text x="{x0 + w / 2:.1f}" y="{y0 + 24:.1f}" text-anchor="middle" font-size="14" font-weight="600" fill="#0f172a">{escape(title)}</text>',
            f'<line x1="{px:.1f}" y1="{py + ph:.1f}" x2="{px + pw:.1f}" y2="{py + ph:.1f}" stroke="#94a3b8"/>',
            f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px:.1f}" y2="{py + ph:.1f}" stroke="#94a3b8"/>',
            f'<polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{poly(aro_pts)}"/>',
            f'<polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="{poly(gpt_pts)}"/>',
            f'<text x="{px - 6:.1f}" y="{py + 6:.1f}" text-anchor="end" font-size="10" fill="#475569">{y_max:.2f}</text>',
            f'<text x="{px - 6:.1f}" y="{py + ph:.1f}" text-anchor="end" font-size="10" fill="#475569">{y_min:.2f}</text>',
            f'<text x="{px + pw:.1f}" y="{py + ph + 16:.1f}" text-anchor="end" font-size="10" fill="#475569">step {int(x_max)}</text>',
        ]
    )


def plot_track2_lm_curves(aro_json: Path, gpt_json: Path, out_svg: Path) -> None:
    """Render side-by-side validation loss and perplexity curves as a vector SVG."""
    aro = cast("dict[str, object]", json.loads(aro_json.read_text(encoding="utf-8")))
    gpt = cast("dict[str, object]", json.loads(gpt_json.read_text(encoding="utf-8")))
    aro_hist = cast("list[dict[str, object]]", aro["history"])
    gpt_hist = cast("list[dict[str, object]]", gpt["history"])

    aro_loss = [(_as_float(r, "step"), _as_float(r, "val_loss")) for r in aro_hist]
    gpt_loss = [(_as_float(r, "step"), _as_float(r, "val_loss")) for r in gpt_hist]
    aro_ppl = [(_as_float(r, "step"), math.log10(max(1.0, _as_float(r, "val_ppl")))) for r in aro_hist]
    gpt_ppl = [(_as_float(r, "step"), math.log10(max(1.0, _as_float(r, "val_ppl")))) for r in gpt_hist]

    svg = "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="368" viewBox="0 0 960 368" '
            + 'style="font-family: system-ui, sans-serif; background: #f8fafc;">',
            '<text x="480" y="30" text-anchor="middle" font-size="17" font-weight="700" fill="#0f172a">'
            + "Track 2 (TinyStories): ARO-LM (Blue) vs. Matched GPT Baseline (Red)</text>",
            _render_curve_panel(20.0, "Validation Cross-Entropy Loss", aro_loss, gpt_loss),
            _render_curve_panel(490.0, "log10(Validation Perplexity)", aro_ppl, gpt_ppl),
            "</svg>",
        ]
    )
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    _ = out_svg.write_text(svg, encoding="utf-8")
