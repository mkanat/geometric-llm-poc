"""Frozen, forward-only ARO measurements for the CD2 SFT campaign."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, cast, final

import torch

from aro.data.scaling_corpus import atomic_write_json, sha256_file
from aro.geometry import (
    alg_gap_log_probs,
    alg_gap_weights,
    alg_positive,
    bipolar_pair_dist_sq,
    build_emergent_spatial_frame,
    cached_causal_mask,
    frame_role_axes,
    measure_embedding_geometry,
    safe_div,
    safe_sqrt,
    time_ruler_dist_sq,
    time_ruler_matrix,
)
from aro.kernels import (
    document_distances,
    fast_hopper_enabled,
    fused_causal_prefix_rms_scale,
)
from aro.layers import REF_SCALE_WEIGHT
from aro.models.aro_lm import AROLanguageModel
from aro.nn_utils import uncapped_ppl
from aro.train.posttrain_execution import evaluation_numerics
from aro.train.train_lm import (
    load_token_tensor,
    measure_sim_invariance_breakdown,
    sim_invariance_transforms,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor

    from aro.geometry import EmergentSpatialFrame
    from aro.layers import MetricGapAttention

PROBE_VERSION = "aro-sft-forward-1"
SIM_LIMIT = 1e-4
SIM_WARNING = 5e-5
SHORT_CONTEXT = 32
LONG_CONTEXT = 192
DEV_OFFSET = 128 * 2049


def _digest(value: object) -> str:
    serial = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serial.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ProbePanel:
    """The prefix and next-token targets lie entirely within one development document."""

    tokenizer_sha256: str
    raw_sha256: str
    lengths_sha256: str
    offset: int
    ids: tuple[int, ...]
    byte_lengths: tuple[int, ...]
    frequent: tuple[int, ...]
    transform_seed: int = 1234

    def identity(self) -> dict[str, object]:
        """Bind the selection, complete causal mask, buckets and exact shifted targets."""
        length = len(self.ids) - 1
        return {
            "schema": PROBE_VERSION,
            **asdict(self),
            "document_id": f"{self.raw_sha256}@{self.offset}",
            "selection": "first full ordinary-token window after dev retention prefix",
            "contexts": [min(length, SHORT_CONTEXT), length],
            "attention": "causal inclusive within one document",
            "last_visible_key": list(range(length)),
            "target_mask": [False] + [True] * length,
            "frequency": "512 most frequent nonempty tokens in dev.bin, ties by ascending token ID",
            "recent": "same adjacent pair previously observed in the preceding 64 tokens",
            "sim_positions": list(range(min(length, SHORT_CONTEXT))),
            "attribution": "raw next-token, all targets, no chat template",
            "model_mode": "eval",
            "precision": "float32",
        }

    def digest(self) -> str:
        """Produce the readback hash used in the campaign approval."""
        return _digest(self.identity())


def load_probe_panel(
    raw: Path,
    byte_file: Path,
    tokenizer_sha256: str,
    *,
    offset: int = DEV_OFFSET,
    length: int = LONG_CONTEXT,
) -> ProbePanel:
    """Freeze a development slice disjoint from the ordinary retention windows."""
    ids = load_token_tensor(raw).long()
    lengths = load_token_tensor(byte_file).long()
    if length < 2 or offset < 0 or offset + length >= ids.numel() or ids.max().item() >= lengths.numel():
        raise ValueError("Missing or invalid diagnostic token and byte tables")
    counts = ids.bincount(minlength=lengths.numel())
    counts[lengths == 0] = -1
    top = counts.argsort(descending=True, stable=True)
    frequent = top[counts[top] > 0][:512]
    while offset + length < ids.numel():
        sample = ids[offset:offset + length + 1]
        invalid = ((lengths[sample] == 0) | (sample == 0)).nonzero()
        if not len(invalid):
            return ProbePanel(
                tokenizer_sha256, sha256_file(raw), sha256_file(byte_file), offset,
                tuple(int(x) for x in sample), tuple(int(x) for x in lengths[sample]), tuple(int(x) for x in frequent),
            )
        offset += int(invalid[-1].item()) + 1
    raise ValueError("No complete within-document diagnostic window")


def _numbers(values: Tensor) -> list[float]:
    return cast("list[float]", values.flatten().tolist())  # pyright: ignore[reportUnknownMemberType]


def _quantiles(values: Tensor) -> dict[str, float]:
    vals = values.double()
    return {
        "min": float(vals.min()), "median": float(vals.quantile(0.5)),
        "mean": float(vals.mean()), "max": float(vals.max()),
    }


def _geometry(  # noqa: PLR0914
    model: AROLanguageModel, frame: EmergentSpatialFrame, initial: Tensor, previous: Tensor, seed: int
) -> dict[str, object]:
    emb = model.token_emb
    cumulative = measure_embedding_geometry(emb, initial)
    interval = measure_embedding_geometry(emb, previous)
    scale = cumulative["vocab_scale"]
    centered = frame.vocab_centered_flat.view_as(emb)
    points = centered.double().flatten(0, 1)
    eig = cast("Callable[[Tensor], Tensor]", torch.linalg.eigvalsh)
    spectrum = eig((points.T @ points) / len(points)).clamp_min(0)
    axes = frame.q_axes.double()
    proj = model.frame_contrasts.to(emb.dtype) @ centered.mean(dim=1)
    svd = cast("Callable[[Tensor], Tensor]", torch.linalg.svdvals)
    singular = svd(proj.double())
    generator = torch.Generator(device="cpu").manual_seed(seed)
    subset = torch.randperm(len(emb), generator=generator)[:512]
    x = frame.vocab_centered_flat[subset.to(emb.device)].double()
    distances = torch.cdist(x, x) / scale
    mask = torch.eye(len(x), dtype=torch.bool, device=x.device)
    pairs = distances[~mask]
    nearest = distances.masked_fill(mask, math.inf).min(dim=-1).values
    return {
        "cumulative": cumulative,
        "interval": interval,
        "vocab_rms_scale": scale,
        "geometry_ids": _numbers(subset), "normalized_pairwise_cv": float(pairs.std(correction=0) / pairs.mean()),
        "nearest_separation_over_mean": float(nearest.mean() / pairs.mean()),
        "effective_dimension": float(spectrum.sum().square() / spectrum.square().sum()),
        "spatial_eigenvalues": _numbers(spectrum),
        "spatial_condition": float(spectrum.max() / spectrum.min()),
        "frame_method": "QR", "sigma_max": float(singular.max()), "sigma_min": float(singular.min()),
        "sigma_min_normalized": float(singular.min()) / scale,
        "frame_condition": float(singular.max() / singular.min()),
        "frame_ortho_err": float((axes @ axes.T - torch.eye(len(axes), device=axes.device)).abs().max()),
    }


def _by_position(
    alpha: Tensor, lag: Tensor, metric: Tensor, components: dict[str, Tensor]
) -> dict[str, object]:
    """Aggregate attention statistics separately per head and causal query band."""
    length = alpha.size(-1)
    count = torch.arange(1, length + 1, device=alpha.device, dtype=alpha.dtype)
    entropy = -(alpha * alpha.clamp_min(torch.finfo(alpha.dtype).tiny).log()).sum(dim=-1)
    # A single visible key has zero entropy by convention.
    norm_entropy = entropy / count.clamp_min(2).log()
    values = {
        "entropy": entropy, "normalized_entropy": norm_entropy,
        "self_mass": alpha.diagonal(dim1=-2, dim2=-1),
        "mass_beyond_128": (alpha * (lag > 128)).sum(-1),
        "weighted_lag": (alpha * lag).sum(-1),
        "weighted_metric_distance": (alpha * safe_sqrt(metric)).sum(-1),
        **{key: (alpha * value).sum(-1) for key, value in components.items()},
    }
    out: dict[str, object] = {}
    for start, end in ((0, 32), (32, 128), (128, length)):
        if start >= length:
            continue
        stop = min(end, length)
        means = {k: _numbers(v[:, :, start:stop].mean(dim=(0, 2))) for k, v in values.items()}
        # Each query contributes unit mass. Rotate reversed keys to align a lag of zero.
        positions = torch.arange(start, stop, device=alpha.device)
        cols = (positions[:, None] - torch.arange(length, device=alpha.device)) % length
        ordered = alpha[:, :, start:stop].gather(-1, cols.expand(alpha.size(0), alpha.size(1), -1, -1))
        cdf = ordered.mean(dim=(0, 2)).cumsum(-1)
        for q in (0.5, 0.9, 0.99):
            means[f"lag_q{int(q * 100)}"] = _numbers((cdf < q).sum(-1))
        out[f"{start}:{stop}"] = means
    return out


def _attention(  # noqa: PLR0914
    layer: MetricGapAttention, x: Tensor, s: Tensor, scale: Tensor, axes: Tensor
) -> tuple[Tensor, Tensor, dict[str, object]]:
    """Reconstruct the per-head weights from the exact input to each deployed layer."""
    length = x.size(1)
    starts = torch.zeros_like(x[:, :, 0, 0], dtype=torch.long)
    u, v = layer.project_uv(x - x[:, :1], w_uv=torch.cat([layer.w_proj, layer.w_v], dim=0))
    v_flat = v.permute(0, 2, 1, 3, 4).flatten(-2)
    d_scale = fused_causal_prefix_rms_scale(
        u, ref_scale=layer.head_reference_scale(scale, x.dtype), ref_weight=REF_SCALE_WEIGHT, starts=starts
    ).repeat_interleave(2, dim=1)
    beta, gamma, tau, lam_s = layer.head_params(x.dtype)
    spatial = document_distances(u, None, starts, fast_hopper=False, already_anchored=True)
    semantic = bipolar_pair_dist_sq(spatial, u, layer.compute_role_shifts(axes, x.dtype))
    lag = time_ruler_matrix(length, device=x.device, dtype=x.dtype)
    clock = time_ruler_dist_sq(gamma[None, :, None, None], d_scale, lag, tau[None, :, None, None])
    den = d_scale.square()
    partial = safe_div(semantic + clock, den)
    total, sv = layer.scalar_branch.fuse_metric_sq(partial, s, starts, None, lam_s_scaled=lam_s, fast_hopper=False)
    alpha = layer.radial_kernel.weights(total, cached_causal_mask(length, x.device), beta=beta)
    components = {
        "spatial_d2": safe_div(spatial.repeat_interleave(2, dim=1), den),
        "role_shift_d2": safe_div(semantic - spatial.repeat_interleave(2, dim=1), den),
        "temporal_d2": safe_div(clock, den),
        "scalar_d2": total - partial,
        "total_d2": total,
    }
    reference = layer.combine_outputs(
        x, s, alpha @ v_flat - v_flat, alpha @ sv,
        ((alpha * safe_sqrt(total)).sum(-1), (alpha * total).sum(-1)),
    )
    actual = layer.forward(x, s, ref_scale=scale, frame_axes=axes, starts=starts)
    errors = [float((ref - val).abs().max()) for ref, val in zip(reference, actual, strict=True)]
    for ref, val in zip(reference, actual, strict=True):
        torch.testing.assert_close(ref, val, atol=2e-5, rtol=2e-5)
    return actual[0], actual[1], {
        "head_statistics": _by_position(alpha, lag, total, components),
        "reconstruction_max_abs": errors,
        "gamma_time": _quantiles(gamma), "tau": _quantiles(tau),
    }


def _bucket(nll: Tensor, lengths: Tensor, selected: Tensor) -> dict[str, float | int | str]:
    count = int(selected.sum())
    if not count:
        return {"status": "inapplicable", "count": 0}
    total = float(nll[selected].double().sum())
    n_bytes = int(lengths[selected].sum())
    return {
        "status": "applicable", "count": count, "bytes": n_bytes, "sum_nll": total,
        "nll": total / count, "ppl": uncapped_ppl(total / count), "bpb": total / (math.log(2) * n_bytes),
    }


def _readout(  # noqa: PLR0914
    model: AROLanguageModel, panel: ProbePanel, d2: Tensor, frame: EmergentSpatialFrame
) -> tuple[Tensor, dict[str, object]]:
    gamma = alg_positive(model.log_gamma.to(d2.dtype))
    power = model.cfg.readout_log2_power
    lp = alg_gap_log_probs(d2, gamma, log2_power=power)[0]
    prob = alg_gap_weights(d2, gamma, log2_power=power)[0]
    length = len(lp)
    targets = torch.tensor(panel.ids[1:length + 1], device=lp.device)
    lengths = torch.tensor(panel.byte_lengths[1:length + 1], device=lp.device)
    positions = torch.arange(length, device=lp.device)
    correct = lp[(positions, targets)]
    competitors = lp.clone()
    competitors[(positions, targets)] = -math.inf
    foil = competitors.argmax(-1)
    freq = torch.tensor(panel.frequent, device=lp.device, dtype=torch.long)
    frequent = torch.isin(targets, freq)
    last: dict[tuple[int, int], int] = {}
    repeats: list[bool] = []
    for j in range(length):
        key = panel.ids[j], panel.ids[j + 1]
        repeats.append(last.get(key, -1000) >= j - 64)
        last[key] = j
    recent = torch.tensor(repeats, device=lp.device)
    stats = {
        label: _bucket(-correct, lengths, mask)
        for label, mask in (
            ("all", torch.ones_like(recent)), ("frequent", frequent), ("rare", ~frequent),
            ("recent_bigram", recent), ("absent_bigram", ~recent),
        )
    }
    norms = frame.vocab_sq_norms.sqrt()
    frequent_vocab = torch.zeros_like(norms, dtype=torch.bool)
    frequent_vocab[freq] = True
    return prob, {
        "gamma": float(gamma), "entropy": float(-(prob * lp).sum(dim=-1).mean()),
        "top1": float((lp.argmax(-1) == targets).float().mean()),
        "target_rank": float(1 + (lp > correct[:, None]).sum(-1).float().mean()),
        "logit_margin": float((correct - lp[(positions, foil)]).mean()),
        "prob_margin": float((prob[(positions, targets)] - prob[(positions, foil)]).mean()),
        "foil_minus_correct_d2": float((d2[(0, positions, foil)] - d2[(0, positions, targets)]).mean()),
        "target_nll": _numbers(-correct),
        "buckets": stats,
        "norm_by_frequency": {
            name: _quantiles(norms[valid]) for name, valid in (("frequent", frequent_vocab), ("rare", ~frequent_vocab))
            if bool(valid.any())
        },
    }


def _forward_report(
    model: AROLanguageModel, panel: ProbePanel, frame: EmergentSpatialFrame, ids: Tensor
) -> dict[str, object]:
    x = model.token_emb[ids]
    s = model.encode_initial_scalars(x, frame)
    axes = frame_role_axes(frame, model.cfg.num_channels)
    layers: list[dict[str, object]] = []
    starts = torch.zeros_like(ids)
    previous = x, s
    for layer in model.aro_layers:
        previous = x, s
        x, s, metrics = _attention(layer.attn, x, s, frame.vocab_scale, axes)
        x, s = layer.geom_ffn.forward(x, s, starts=starts)
        delta = (x - previous[0]).flatten(-2).square().sum(dim=-1).sqrt().mean()
        metrics.update({"displacement": float(delta), "relative_displacement": float(delta / frame.vocab_scale)})
        layers.append(metrics)
    preds = model.readout.forward(x, s, frame, starts)
    probs, readout = _readout(model, panel, model.vocab_gap_scores(preds, frame), frame)
    actual = model.forward_pure_probs(ids)[0]
    torch.testing.assert_close(probs, actual, atol=2e-5, rtol=2e-5)
    skipped = model.readout.forward(*previous, frame, starts)
    d2 = model.vocab_gap_scores(skipped, frame)
    alternate = alg_gap_weights(d2, alg_positive(model.log_gamma), log2_power=model.cfg.readout_log2_power)[0]
    return {
        "layers": layers, "readout": readout,
        "reconstruction_max_abs": float((actual - probs).abs().max()),
        "final_layer_relative_displacement": layers[-1]["relative_displacement"],
        "skip_final_layer_mean_tv": float((alternate - actual).abs().sum(-1).mean() / 2),
    }


def _matched_double(
    model: AROLanguageModel, ids: Tensor, transforms: tuple[Tensor, Tensor, Tensor]
) -> dict[str, float]:
    """Reuse the actual FP32 transforms to separate rounded inputs from downstream arithmetic."""
    emb = model.token_emb
    with torch.device("cpu"):
        twin = AROLanguageModel(model.cfg)
    _ = twin.to(device=emb.device, dtype=torch.float64)
    _ = twin.load_state_dict(model.state_dict(), strict=True)
    _ = twin.frame_contrasts.copy_(model.frame_contrasts)
    _ = twin.eval()
    points = twin.token_emb
    baseline = twin.forward_pure_probs(ids)
    rot, refl, translation = (value.double() for value in transforms)
    results: dict[str, float] = {}
    overrides = {
        "rotation": points @ rot.T,
        "reflection": points @ refl.T,
        "translation": points + translation,
        "scale": points * 50,
        "joint": (points * 50) @ (rot @ refl).T + translation,
        "translation_rounded_fp32": (emb + transforms[2]).double(),
    }
    for name, value in overrides.items():
        results[name] = float((twin.forward_pure_probs(ids, emb_override=value) - baseline).abs().max())
    return results


def _warnings(geometry: dict[str, object], report: dict[str, object]) -> list[str]:
    warnings: list[str] = []
    cumulative = cast("dict[str, float]", geometry["cumulative"])
    interval = cast("dict[str, float]", geometry["interval"])
    if float(str(geometry["sigma_min"])) < 0.02 or float(str(geometry["sigma_min_normalized"])) < 1e-5:
        warnings.append("weak_frame")
    if interval["signed_radial_delta_frac"] < -0.01 or cumulative["radial_update_frac"] > 0.70:
        warnings.append("embedding_drift")
    if float(str(report["final_layer_relative_displacement"])) > 0.8:
        warnings.append("large_final_displacement")
    return warnings


@torch.no_grad()
def measure_probe(  # noqa: PLR0914
    model: AROLanguageModel, panel: ProbePanel, initial: Tensor, previous: Tensor
) -> dict[str, object]:
    """Run exact diagnostic forwards while preserving gradients, module mode and RNG state."""
    emb = model.token_emb
    if emb.dtype != torch.float32 or fast_hopper_enabled() or torch.get_float32_matmul_precision() != "highest":
        raise ValueError("Forward probes require strict FP32")
    if len(panel.ids) < 3 or len(panel.ids) != len(panel.byte_lengths):
        raise ValueError("Mismatched diagnostic token and byte lengths")
    if (
        min(panel.byte_lengths) <= 0 or model.cfg.eod_token_id in panel.ids
        or len(panel.ids) - 1 > model.cfg.max_seq_len
        or not 0 <= min(panel.ids) <= max(panel.ids) < model.cfg.vocab_size
    ):
        raise ValueError("Invalid diagnostic window")
    device = emb.device
    was_training = model.training
    start = time.perf_counter()
    versions = model.param_versions()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), model.eager_mode():  # pyright: ignore[reportUnknownMemberType]
            _ = model.eval()
            ids = torch.tensor([panel.ids[:-1]], device=device)
            short = ids[:, :SHORT_CONTEXT]
            frame = build_emergent_spatial_frame(emb, model.frame_contrasts)
            geom = _geometry(model, frame, initial, previous, panel.transform_seed)
            contexts = {str(x.size(1)): _forward_report(model, panel, frame, x) for x in (short, ids)}
            warnings = _warnings(geom, contexts[str(ids.size(1))])
            sim = measure_sim_invariance_breakdown(model, short, seed=panel.transform_seed)
            transforms = sim_invariance_transforms(emb, seed=panel.transform_seed)
            sim_report: dict[str, object] = {
                **asdict(sim), "translation_over_scale": float(transforms[2].square().sum().sqrt() / frame.vocab_scale),
                "matched_fp64": {"status": "inapplicable"},
            }
            if sim.max_error > SIM_WARNING:
                warnings.append("sim_warning")
                sim_report["matched_fp64"] = {"status": "applicable", **_matched_double(model, short, transforms)}
            if versions != model.param_versions():
                raise ValueError("Probe mutated a model parameter")
            result: dict[str, object] = {
                "schema": PROBE_VERSION, "panel_sha256": panel.digest(),
                "device": str(device), "dtype": str(emb.dtype), "geometry": geom,
                "readout_gap_version": model.cfg.readout_gap_version,
                "sim": sim_report, "contexts": contexts, "warnings": warnings,
                "qualified": sim.max_error <= SIM_LIMIT, "elapsed_s": time.perf_counter() - start,
            }
            _ = _digest(result)
            return result
    finally:
        _ = model.train(was_training)


@final
class ProbeSeries:
    """Keep the initial parent reference and the most recent interval reference distinct."""

    def __init__(self, panel: ProbePanel, model: AROLanguageModel, root: Path) -> None:
        """Capture the shared parent before any optimizer state is restored."""
        self.panel = panel
        self.root = root
        self.parent: Tensor = model.token_emb.detach().clone()
        self.previous: Tensor = self.parent
        self.previous_step: int = 0

    def begin_segment(self, model: AROLanguageModel, step: int) -> None:
        """Start the interval at the loaded boundary. Cumulative drift still uses the parent."""
        self.previous = model.token_emb.detach().clone() if step else self.parent
        self.previous_step = step

    def record(self, model: AROLanguageModel, step: int) -> dict[str, object]:
        """Persist the complete report before applying the fixed numerical eligibility gate."""
        with evaluation_numerics(model.token_emb.device):
            report = measure_probe(model, self.panel, self.parent, self.previous)
        report.update({"step": step, "previous_step": self.previous_step})
        path = self.root / f"probe_{step:06d}.json"
        if path.exists():
            raise ValueError("Refusing to overwrite an existing diagnostic reproduction")
        digest = atomic_write_json(path, report)
        if not report["qualified"]:
            raise ValueError("Five-transform strict FP32 invariance gate failed")
        self.previous_step = step
        self.previous = model.token_emb.detach().clone()
        return {
            "step": step, "path": path.name, "sha256": digest, "panel_sha256": self.panel.digest(),
            "warnings": report["warnings"], "elapsed_s": report["elapsed_s"],
        }
