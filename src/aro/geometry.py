"""Core N-dimensional Euclidean geometric primitives for ARO.

All primitives work in arbitrary spatial dimension N >= 1 and preserve exact
Sim(N) = R^N rtimes (R_{>0} x O(N)) equivariance/invariance matching the formal
Lean 4 proofs in `lean/AxiomaticAI.lean`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, final, override

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor
    from torch.autograd.function import FunctionCtx


type TimeRulerMode = Literal["linear", "log", "rational_subquad"]

_STATIC_GEOM_CACHE: dict[tuple[object, ...], Tensor] = {}
_MAX_STATIC_CACHE_ENTRIES = 128


def clear_static_geometry_cache() -> None:
    """Clear shared read-only static geometry buffers."""
    _STATIC_GEOM_CACHE.clear()


def _canonical_device(device: torch.device) -> torch.device:
    dev_idx = cast("int | None", device.index)
    if device.type == "cuda" and dev_idx is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _get_static_tensor(key: tuple[object, ...], builder: Callable[[], Tensor]) -> Tensor:
    norm_key = tuple(_canonical_device(x) if isinstance(x, torch.device) else x for x in key)
    cached = _STATIC_GEOM_CACHE.get(norm_key)
    if cached is not None:
        return cached
    if len(_STATIC_GEOM_CACHE) >= _MAX_STATIC_CACHE_ENTRIES:
        _STATIC_GEOM_CACHE.clear()
    # Positional arg required: PyTorch 2.15 Dynamo asserts `torch.inference_mode` receives 0 kwargs.
    with torch.inference_mode(False), torch.no_grad():  # noqa: FBT003
        val = builder()
    _STATIC_GEOM_CACHE[norm_key] = val
    return val


def cached_eye_bool(seq_len: int, device: torch.device) -> Tensor:
    """Return cached read-only `(seq_len, seq_len)` boolean identity mask."""
    return _get_static_tensor(
        ("eye_bool", seq_len, device),
        lambda: torch.eye(seq_len, device=device, dtype=torch.bool),
    )


def cached_eye_float(seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Return cached read-only `(seq_len, seq_len)` floating identity matrix."""
    return _get_static_tensor(
        ("eye_float", seq_len, device, dtype),
        lambda: torch.eye(seq_len, device=device, dtype=dtype),
    )


def cached_causal_mask(seq_len: int, device: torch.device) -> Tensor:
    """Return cached read-only `(1, 1, seq_len, seq_len)` lower-triangular causal bool mask."""
    return _get_static_tensor(
        ("causal_mask", seq_len, device),
        lambda: torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)).view(
            1, 1, seq_len, seq_len
        ),
    )


def cached_valid_past_mask(seq_len: int, device: torch.device) -> Tensor:
    """Return cached read-only `(1, 1, seq_len, seq_len)` strict-past mask with `(0, 0)=True`."""

    def _build() -> Tensor:
        mask = torch.tril(
            torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=-1
        )
        mask[(0, 0)] = True
        return mask.view(1, 1, seq_len, seq_len)

    return _get_static_tensor(("valid_past", seq_len, device), _build)


def cached_arange_1(seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Return cached read-only `(seq_len,)` tensor `[1, 2, ..., seq_len]`."""
    return _get_static_tensor(
        ("arange_1", seq_len, device, dtype),
        lambda: torch.arange(1, seq_len + 1, device=device, dtype=dtype),
    )


def cached_pos0_mask(seq_len: int, device: torch.device) -> Tensor:
    """Return cached read-only `(1, 1, seq_len)` boolean mask that is `True` only at index 0."""
    return _get_static_tensor(
        ("pos0_bool", seq_len, device),
        lambda: (torch.arange(seq_len, device=device) == 0).view(1, 1, seq_len),
    )


def cached_causal_delta(seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Return cached read-only `(1, 1, seq_len, seq_len)` clamped causal distance `max(0, i - j)`."""

    def _build() -> Tensor:
        pos = torch.arange(seq_len, device=device, dtype=dtype)
        return (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp_min(0.0).view(1, 1, seq_len, seq_len)

    return _get_static_tensor(("causal_delta", seq_len, device, dtype), _build)


def cached_shifted_index(seq_len: int, offset: int, device: torch.device) -> Tensor:
    """Return cached read-only `(seq_len,)` clamped left-shift index `(arange - offset).clamp_min(0)`."""
    return _get_static_tensor(
        ("shift_idx", seq_len, offset, device),
        lambda: (torch.arange(seq_len, device=device, dtype=torch.long) - offset).clamp_min(0),
    )


def prewarm_static_geometry_cache(
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_shift: int = 4,
) -> None:
    """Populate static read-only geometry buffers for `seq_len` before `torch.compile` tracing."""
    dev = _canonical_device(device)
    work_dtype = work_float_dtype(dtype)
    _ = cached_eye_bool(seq_len, dev)
    _ = cached_eye_float(seq_len, dev, work_dtype)
    _ = cached_causal_mask(seq_len, dev)
    _ = cached_valid_past_mask(seq_len, dev)
    _ = cached_arange_1(seq_len, dev, dtype)
    _ = cached_arange_1(seq_len, dev, work_dtype)
    _ = cached_pos0_mask(seq_len, dev)
    _ = cached_causal_delta(seq_len, dev, work_dtype)
    for offset in range(1, max_shift + 1):
        _ = cached_shifted_index(seq_len, offset, dev)
    _ = time_ruler_matrix(seq_len, mode="linear", device=dev, dtype=work_dtype)
    _ = time_ruler_matrix(seq_len, mode="log", device=dev, dtype=work_dtype)


def work_float_dtype(dtype: torch.dtype) -> torch.dtype:
    """Select float64 for float64 inputs, otherwise float32 for metric stability."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def safe_sqrt(x: Tensor, min_val: float = 1e-30) -> Tensor:
    """Compute exact sqrt(x) for x > min_val and 0 elsewhere with finite zero grad.

    Using double `torch.where` with scalar broadcasts avoids allocating full-sized
    constant tensors while keeping graphs break-free and preserving zero grad at exact zeros.
    """
    mask = x > min_val
    safe_x = torch.where(mask, x, 1.0)
    return torch.where(mask, torch.sqrt(safe_x), 0.0)


def safe_div(num: Tensor, den: Tensor, min_den: float = 1e-30) -> Tensor:
    """Perform scale-faithful guarded division (exact wherever |den| > min_den)."""
    mask = den.abs() > min_den
    safe_den = torch.where(mask, den, 1.0)
    return torch.where(mask, num / safe_den, 0.0)


# Pairwise squared distances between point sets `(..., L, C, N)` live here:
#   - `channel_pairwise_dist_sq` / `channel_pairwise_dist`: all pairs within one set (zero diagonal).
#   - `pairwise_point_dist_sq`: query set to key set via one Gram GEMM.
#   - `exact_pairwise_point_dist_sq`: query set to key set by direct differences (no cancellation).
# All anchor on the first key point so global translations cancel, return non-negative values,
# and accept empty point sets. Triton fast paths live in `aro.kernels`.


def _anchor_point(query: Tensor, keys: Tensor) -> Tensor:
    """Return the translation anchor: the first key point, or the first query point without keys."""
    return keys[..., :1, :, :] if keys.shape[-3] > 0 else query[..., :1, :, :]


def _gram_dist_sq(q_w: Tensor, q_sq: Tensor, k_w: Tensor, k_sq: Tensor) -> Tensor:
    # Run the Gram GEMM in full work dtype (fp64 for fp64 inputs, strict IEEE fp32 otherwise)
    # to limit cancellation error in ||q_i||^2 + ||k_j||^2 - 2<q_i, k_j>.
    gram = torch.matmul(q_w, k_w.transpose(-1, -2))
    return (q_sq.unsqueeze(-1) + k_sq.unsqueeze(-2) - 2.0 * gram).clamp_min(0.0)


def channel_pairwise_dist_sq(u: Tensor) -> Tensor:
    """Compute exact pairwise squared Frobenius distances for `(..., n, C, N)` points."""
    work_dtype = work_float_dtype(u.dtype)
    # Subtract the position-0 anchor to eliminate floating-point cancellation under large
    # translations while preserving ||(u_i - u_0) - (u_j - u_0)||^2 = ||u_i - u_j||^2.
    u_w = (u - _anchor_point(u, u)).flatten(-2).to(work_dtype)
    sq = (u_w * u_w).sum(dim=-1)
    d2 = _gram_dist_sq(u_w, sq, u_w, sq)
    num_pts = u.shape[-3]
    eye = cached_eye_bool(num_pts, u.device)
    return d2.masked_fill(eye, 0.0)


def bipolar_pair_dist_sq(d2_unshifted: Tensor, u: Tensor, r_pos: Tensor) -> Tensor:
    """Compute paired opposite-pole squared distances `[d2(+r), d2(-r)]` from one pairwise Gram.

    Implements the exact Lean Part 11 identities (`bipolarHeadDistSq_expansion` and
    `bipolarHeadDistSq_neg_expansion`):
      `||u_j - (u_i +/- r)||_F^2 = ||u_j - u_i||_F^2 + ||r||_F^2 +/- 2(<u_i, r> - <u_j, r>)`
    guaranteeing exact twin reversal `d2(-r)[i, j] = d2(+r)[j, i]` with zero extra O(L^2) GEMMs.
    """
    work_dtype = d2_unshifted.dtype
    u_w = u.to(work_dtype)
    r_w = r_pos.to(work_dtype)
    r_sq = (r_w * r_w).sum(dim=(-2, -1)).unsqueeze(-1)
    proj = (u_w * r_w).sum(dim=(-2, -1))
    shift_term = 2.0 * (proj.unsqueeze(-1) - proj.unsqueeze(-2))
    base = d2_unshifted + r_sq
    d2_pos = (base + shift_term).clamp_min(0.0)
    d2_neg = (base - shift_term).clamp_min(0.0)
    *lead, n_pairs, seq_len, _ = d2_unshifted.shape
    return torch.stack([d2_pos, d2_neg], dim=-3).reshape(*lead, 2 * n_pairs, seq_len, seq_len)


@dataclass(frozen=True, slots=True)
class EmergentSpatialFrame:
    """Emergent secs. 20-21 orthonormal spatial reference frame from existing vocabulary points.

    Constructed purely from existing points `emb` (zero external coordinates and zero
    pre-determined task-concept orthogonality; only the spatial frame axes are orthogonal).
    Matches Part 10 (`zeroSumContrast`, `gramSchmidtResidual`, `normalizeVec`) in
    `lean/AxiomaticAI.lean`, and shares autograd-attached centered vocabulary geometry across
    the forward pass to eliminate redundant `V x C x N` reductions.
    """

    q_axes: Tensor
    coord_scale: Tensor
    vocab_centroid: Tensor
    vocab_scale: Tensor
    vocab_centered_flat: Tensor
    vocab_sq_norms: Tensor
    vocab_scale_sq: Tensor


def zero_sum_contrast_matrix(
    num_axes: int, num_points: int, *, seed: int = 777, legacy_sqrt: bool = False
) -> Tensor:
    """Build zero-sum unit rows, optionally reproducing the host-native checkpoint recipe."""
    if num_points <= num_axes:
        msg = (
            f"Need num_points ({num_points}) > num_axes ({num_axes}) to span an "
            + "emergent spatial reference frame."
        )
        raise ValueError(msg)
    # Design choice (Euclidean-respecting, not uniquely forced by secs. 20-21):
    # To construct N linearly independent relational directions purely from existing
    # vocabulary points (zero external coordinate axes), we break symmetry with a fixed
    # zero-sum random contrast matrix (`seed=777`) before Gram-Schmidt orthogonalization.
    gen = torch.Generator().manual_seed(seed)
    weights = torch.randn((num_axes, num_points), generator=gen, device="cpu")
    centered = weights - weights.mean(dim=-1, keepdim=True)
    squared = (centered * centered).sum(dim=-1, keepdim=True)
    # CPU float32 sqrt can vary by one ULP across math libraries. Widen only
    # these K roots at initialization, then round once before FP32 division.
    norms = safe_sqrt(squared) if legacy_sqrt else safe_sqrt(squared.double()).to(weights.dtype)
    return safe_div(centered, norms)


def build_emergent_spatial_frame(
    emb: Tensor,
    contrast_weights: Tensor,
    *,
    compute_axes: bool = True,
    frame_method: Literal["mgs", "qr"] = "mgs",
) -> EmergentSpatialFrame:
    """Construct exact Sim(N)-equivariant spatial frame `(Q, sigma, mu, D)` from `emb`.

    Supports both Modified Gram-Schmidt (`frame_method='mgs'`) and sign-canonicalized
    Householder QR (`frame_method='qr'`), as well as low-rank frames `K <= N` when
    `contrast_weights` has shape `(K, V)`.
    """
    _, num_ch, dim = emb.shape
    mu_w, centered_w, e_w, e_sq = _centered_vocab(emb)
    v_scale_sq = 2.0 * e_sq.mean()
    v_scale = safe_sqrt(v_scale_sq)
    coord_scale = v_scale / math.sqrt(2.0 * float(num_ch * dim))
    if compute_axes:
        # Center before applying zero-sum contrasts so large translations cancel in any dtype.
        e_centered = centered_w.mean(dim=1).to(emb.dtype)
        proj = torch.matmul(contrast_weights.to(e_centered.dtype), e_centered)
        q_axes = (
            qr_orthonormal_rows(proj)
            if frame_method == "qr"
            else gram_schmidt_orthogonalize(proj)
        )
    else:
        q_axes = emb.new_empty((0, dim))
    return EmergentSpatialFrame(
        q_axes=q_axes,
        coord_scale=coord_scale,
        vocab_centroid=mu_w.to(emb.dtype),
        vocab_scale=v_scale,
        vocab_centered_flat=e_w,
        vocab_sq_norms=e_sq,
        vocab_scale_sq=v_scale_sq,
    )


@dataclass(frozen=True, slots=True)
class FrameConditioningStats:
    """Complete read-only conditioning summary for an emergent spatial frame."""

    ortho_err: float
    sigma_min: float
    sigma_max: float
    scale_norm_sigma_min: float
    cond_ratio: float
    vocab_scale: float
    frame_method: Literal["mgs", "qr"]


@torch.no_grad()
def measure_frame_conditioning_full(
    emb: Tensor,
    contrast_weights: Tensor,
    *,
    frame_method: Literal["mgs", "qr"] = "mgs",
) -> FrameConditioningStats:
    """Return full scale-aware conditioning diagnostics for an emergent spatial frame."""
    _, centered, _, _ = _centered_vocab(emb.detach())
    v_scale = float(vocab_rms_scale(emb.detach()).item())
    proj = torch.matmul(contrast_weights.to(centered.dtype), centered.mean(dim=1))
    svdvals_fn = cast("Callable[[Tensor], Tensor]", torch.linalg.svdvals)
    svals = svdvals_fn(proj)
    sigma_min = float(svals.amin().item())
    sigma_max = float(svals.amax().item())
    q_axes = qr_orthonormal_rows(proj) if frame_method == "qr" else gram_schmidt_orthogonalize(proj)
    eye = torch.eye(q_axes.shape[0], device=q_axes.device, dtype=q_axes.dtype)
    ortho_err = float((torch.matmul(q_axes, q_axes.transpose(0, 1)) - eye).abs().max().item())
    return FrameConditioningStats(
        ortho_err=ortho_err,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        scale_norm_sigma_min=_scale_ratio(sigma_min, v_scale),
        cond_ratio=sigma_max / max(sigma_min, 1e-30),
        vocab_scale=v_scale,
        frame_method=frame_method,
    )


@torch.no_grad()
def measure_frame_conditioning(
    emb: Tensor,
    contrast_weights: Tensor,
    *,
    frame_method: Literal["mgs", "qr"] = "mgs",
) -> tuple[float, float]:
    """Return read-only `(||Q Q^T - I||_max, min_singular_value)` for an emergent spatial frame."""
    st = measure_frame_conditioning_full(emb, contrast_weights, frame_method=frame_method)
    return st.ortho_err, st.sigma_min


def _embedding_step_deltas(e_w: Tensor, prev_emb: Tensor) -> dict[str, float]:
    p_w = prev_emb.detach().to(torch.float64)
    mu_curr = e_w.mean(dim=0, keepdim=True)
    mu_prev = p_w.mean(dim=0, keepdim=True)
    p_rel = p_w - mu_prev
    delta_c = (e_w - mu_curr) - p_rel
    centroid_delta = mu_curr - mu_prev
    prev_sq = float((p_rel * p_rel).sum().item())
    delta_c_sq = float((delta_c * delta_c).sum().item())
    ref_rms_r = math.sqrt(max(1e-30, float((p_rel * p_rel).sum(dim=-1).mean().item())))
    centroid_shift_frac = (
        math.sqrt(float((centroid_delta * centroid_delta).sum(dim=-1).mean().item())) / ref_rms_r
    )
    rel_step_rho = math.sqrt(delta_c_sq / max(prev_sq, 1e-30))
    if delta_c_sq <= max(1e-30, 1e-24 * prev_sq):
        return {
            "rel_step_rho": rel_step_rho,
            "centroid_shift_frac": centroid_shift_frac,
            "radial_update_frac": 0.0,
            "signed_radial_delta_frac": 0.0,
            "tangential_update_frac": 0.0,
        }
    p_norms = safe_sqrt((p_rel * p_rel).sum(dim=-1, keepdim=True))
    p_unit = safe_div(p_rel, p_norms)
    rad_proj = (delta_c * p_unit).sum(dim=-1)
    rad_frac = float((rad_proj * rad_proj).sum().item()) / delta_c_sq
    return {
        "rel_step_rho": rel_step_rho,
        "centroid_shift_frac": centroid_shift_frac,
        "radial_update_frac": rad_frac,
        "signed_radial_delta_frac": float(rad_proj.mean().item()) / ref_rms_r,
        "tangential_update_frac": max(0.0, 1.0 - rad_frac),
    }


@torch.no_grad()
def measure_embedding_geometry(
    emb: Tensor,
    prev_emb: Tensor | None = None,
) -> dict[str, float]:
    """Compute read-only scale-flatness & covariance diagnostics on `emb: (V, C, N)`."""
    e_w = emb.detach().to(torch.float64)
    mu = e_w.mean(dim=0, keepdim=True)
    rel = e_w - mu
    v_scale = float(vocab_rms_scale(e_w).item())
    centroid_norm = math.sqrt(float((mu * mu).sum().item()))
    pts = rel.reshape(-1, e_w.shape[-1])
    cov = torch.matmul(pts.transpose(0, 1), pts) / float(max(1, pts.shape[0]))
    eigvalsh_fn = cast("Callable[[Tensor], Tensor]", torch.linalg.eigvalsh)
    evals = eigvalsh_fn(cov).clamp_min(0.0)
    tot = float(evals.sum().item())
    probs = (evals / tot).clamp_min(1e-30) if tot > 0.0 else evals
    eff_rank = math.exp(float(-(probs * torch.log(probs)).sum().item())) if tot > 0.0 else 0.0
    out: dict[str, float] = {
        "vocab_scale": v_scale,
        "centroid_norm_ratio": _scale_ratio(centroid_norm, v_scale),
        "cov_eff_rank": eff_rank,
    }
    if prev_emb is not None:
        out.update(_embedding_step_deltas(e_w, prev_emb))
    return out


def frame_role_axes(frame: EmergentSpatialFrame, num_channels: int) -> Tensor:
    """Tile the orthonormal spatial frame into `(num_channels, N)` scale-equivariant role axes."""
    # Design choice (Euclidean-respecting, not uniquely forced by secs. 20-21):
    # We tile the N emergent spatial frame axes across all C channels (scaled by vocab RMS)
    # so paired bipolar role projections `w_role_pairs` have full C-channel capacity while
    # transforming strictly equivariantly under Sim(N).
    dim = frame.q_axes.shape[0]
    reps = (num_channels + dim - 1) // dim
    scaled = frame.q_axes * (frame.vocab_scale.to(frame.q_axes.dtype) / math.sqrt(float(num_channels)))
    return scaled.repeat(reps, 1)[:num_channels]


def channel_pairwise_dist(u: Tensor) -> Tensor:
    """Compute exact pairwise Frobenius distances `(..., n, n)` from `(..., n, C, N)`."""
    return safe_sqrt(channel_pairwise_dist_sq(u))


def pairwise_rms_scale(
    d2: Tensor,
    *,
    causal: bool = False,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-4,
) -> Tensor:
    """Compute Sim(N)-equivariant RMS pairwise distance scale from squared distances `d2`."""
    # Design choice (Euclidean-respecting, not uniquely forced by secs. 16/19/22):
    # Instead of picking one discrete segment AB as the sec. 16 unit ruler, we normalize
    # smoothly by the RMS pairwise distance over all existing prefix points (plus a small
    # `ref_weight` fraction of the vocabulary RMS scale to prevent 0/0 at position 0 when
    # only a single token exists). Preserves exact sec. 22 scale Flatness.
    if causal:
        seq_len = d2.shape[-1]
        prefix_sum = d2.cumsum(dim=-2).cumsum(dim=-1).diagonal(dim1=-2, dim2=-1)
        counts = cached_arange_1(seq_len, d2.device, d2.dtype)
        mean_d2 = (prefix_sum / (counts * counts)).unsqueeze(-1)
    else:
        mean_d2 = d2.mean(dim=(-2, -1), keepdim=True)

    if ref_scale is not None:
        ref_d2 = (ref_scale.to(d2.dtype) ** 2) * ref_weight
        while ref_d2.ndim < mean_d2.ndim:
            ref_d2 = ref_d2.unsqueeze(-1)
        mean_d2 = torch.add(mean_d2, ref_d2)

    return safe_sqrt(mean_d2)


@final
class _CausalPrefixMeanDistSqFn(torch.autograd.Function):
    """Exact O(L) causal prefix mean squared pairwise distance with centered analytic backward."""

    @staticmethod
    @override
    def forward(ctx: FunctionCtx, u_flat: Tensor) -> Tensor:
        """Compute `v_t = (1/(t+1)^2) sum_{i,j<=t} ||u_i - u_j||_2^2` in O(L) time and memory."""
        y = u_flat - u_flat[..., :1, :]
        seq_len = int(y.shape[-2])
        counts = cached_arange_1(seq_len, y.device, y.dtype)
        y_sum = y.cumsum(dim=-2)
        mu = y_sum / counts.unsqueeze(-1)
        sq_sum = (y * y).sum(dim=-1).cumsum(dim=-1)
        mean_d2 = (2.0 * (sq_sum / counts - (mu * mu).sum(dim=-1))).clamp_min(0.0)
        ctx.save_for_backward(y, mu)
        return mean_d2

    @staticmethod
    @override
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor]:
        """Propagate exact gradient via suffix moments relative to the current prefix mean."""
        y, mu = cast("_SavedTensorCtx", cast("object", ctx)).saved_tensors
        g_v = grad_outputs[0].to(y.dtype)
        seq_len = int(y.shape[-2])
        counts = cached_arange_1(seq_len, y.device, y.dtype)
        w = (4.0 * g_v) / counts
        s_suf = w.flip(-1).cumsum(-1).flip(-1)
        if seq_len > 1:
            d_mu = mu[..., 1:, :] - mu[..., :-1, :]
            b_head = (s_suf[..., 1:].unsqueeze(-1) * d_mu).flip(-2).cumsum(-2).flip(-2)
            b_suf = torch.cat([b_head, torch.zeros_like(mu[..., :1, :])], dim=-2)
        else:
            b_suf = torch.zeros_like(mu)
        g_y = s_suf.unsqueeze(-1) * (y - mu) - b_suf
        # Because `sum_k g_{y_k} == 0` identically, `g_u == g_y` even after anchor subtraction.
        return (g_y,)


def causal_prefix_mean_dist_sq_ref(u: Tensor) -> Tensor:
    """Compute exact O(L) causal prefix mean squared pairwise distance `(..., L)` from `(..., L, C, N)`."""
    work_dtype = work_float_dtype(u.dtype)
    apply_fn = cast("Callable[[Tensor], Tensor]", _CausalPrefixMeanDistSqFn.apply)
    return apply_fn(u.flatten(-2).to(work_dtype))


def causal_prefix_rms_scale(
    u: Tensor,
    *,
    causal: bool = False,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-4,
    mean_d2_override: Tensor | None = None,
) -> Tensor:
    """Compute O(L) Sim(N)-equivariant RMS pairwise distance scale directly from `u: (..., L, C, N)`.

    Mathematically identical to `pairwise_rms_scale(channel_pairwise_dist_sq(u), ...)` using the
    identity `(1/n^2) sum_{i,j<=n} ||u_i - u_j||^2 = 2 * ((1/n) sum ||u_i||^2 - ||mean(u)||^2)`.
    """
    work_dtype = work_float_dtype(u.dtype)
    if mean_d2_override is not None:
        mean_d2 = mean_d2_override.to(work_dtype).unsqueeze(-1)
    elif causal:
        mean_d2 = causal_prefix_mean_dist_sq_ref(u).unsqueeze(-1)
    else:
        y = (u - u.mean(dim=-3, keepdim=True)).flatten(-2).to(work_dtype)
        mean_d2 = (2.0 * (y * y).sum(dim=-1).mean(dim=-1, keepdim=True)).unsqueeze(-1)

    if ref_scale is not None:
        ref_d2 = (ref_scale.to(work_dtype) ** 2) * ref_weight
        while ref_d2.ndim < mean_d2.ndim:
            ref_d2 = ref_d2.unsqueeze(-1)
        mean_d2 = torch.add(mean_d2, ref_d2)

    return safe_sqrt(mean_d2)


def _centered_vocab(emb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return `(centroid, centered, centered_flat, sq_norms)` of `emb: (V, C, N)` in work dtype."""
    emb_w = emb.to(work_float_dtype(emb.dtype))
    mu_w = emb_w.mean(dim=0)
    centered_w = emb_w - mu_w.unsqueeze(0)
    e_w = centered_w.flatten(-2)
    return mu_w, centered_w, e_w, (e_w * e_w).sum(dim=-1)


def vocab_rms_scale(emb: Tensor) -> Tensor:
    """Compute exact O(V * C * N) Sim(N)-equivariant RMS pairwise distance of `emb: (V, C, N)`.

    This is the single definition of the vocabulary scale `D = sqrt(2 * mean ||e_v - mu||^2)`
    (also built inside `build_emergent_spatial_frame`). Coincident points give exactly `0`.
    """
    _, _, _, e_sq = _centered_vocab(emb)
    return safe_sqrt(2.0 * e_sq.mean())


def _scale_ratio(value: float, scale: float) -> float:
    """Divide a diagnostic by a vocabulary scale, giving `0` for a degenerate zero scale."""
    return value / scale if scale > 0.0 else 0.0


def causal_or_global_centroid(x: Tensor, *, causal: bool = False) -> Tensor:
    """Compute translation-equivariant centroid `(B, L_or_1, 1, N)` of `x: (B, L, C, N)`."""
    if not causal:
        return x.mean(dim=(1, 2), keepdim=True)
    tok_mean = x.mean(dim=2, keepdim=True)
    seq_len = x.shape[1]
    counts = cached_arange_1(seq_len, x.device, x.dtype).view(1, seq_len, 1, 1)
    return tok_mean.cumsum(dim=1) / counts


def centered_from_causal_or_global(x: Tensor, *, causal: bool = False) -> Tensor:
    """Compute `x - centroid(x)` in anchored coordinates so identical translated points cancel to 0."""
    anchor = x[:, :1, :1, :]
    x_a = x - anchor
    return x_a - causal_or_global_centroid(x_a, causal=causal)


def gram_schmidt_orthogonalize(vectors: Tensor, eps: float = 1e-12) -> Tensor:
    """Perform differentiable Modified Gram-Schmidt orthogonalization in R^N for K <= N."""
    num_axes, spatial_dim = vectors.shape[-2], vectors.shape[-1]
    if num_axes > spatial_dim:
        msg = (
            f"Cannot construct {num_axes} mutually perpendicular axes in R^{spatial_dim}; "
            + "need num_axes <= spatial_dim."
        )
        raise ValueError(msg)
    orig_dtype = vectors.dtype
    work_dtype = work_float_dtype(orig_dtype)
    v = vectors.to(work_dtype)
    basis: list[Tensor] = []
    for k in range(num_axes):
        u = v[..., k, :]
        for q in basis:
            proj = (u * q).sum(dim=-1, keepdim=True)
            u = torch.sub(u, proj * q)
        norm = safe_sqrt((u * u).sum(dim=-1, keepdim=True))
        basis.append(safe_div(u, norm, min_den=eps))
    return torch.stack(basis, dim=-2).to(orig_dtype)


def disable_compiler[F](fn: F) -> F:
    """Wrap `fn` with `torch.compiler.disable` while preserving its exact static type."""
    disable_fn = cast("Callable[[object], object]", torch.compiler.disable)
    return cast("F", disable_fn(fn))


def _qr_orthonormal_rows_impl(mat: Tensor) -> Tensor:
    qr_fn = cast("Callable[..., tuple[Tensor, Tensor]]", torch.linalg.qr)
    q_col, r_mat = qr_fn(mat.transpose(-1, -2), mode="reduced")
    signs = torch.where(torch.diagonal(r_mat, dim1=-2, dim2=-1) >= 0.0, 1.0, -1.0).to(
        dtype=mat.dtype
    )
    return (q_col * signs.unsqueeze(-2)).transpose(-1, -2)


_QR_ORTHONORMAL_ROWS_EAGER = disable_compiler(_qr_orthonormal_rows_impl)


def qr_orthonormal_rows(mat: Tensor) -> Tensor:
    """Orthonormalize rows of `(K, N)` matrix (`K <= N`) via sign-canonicalized Householder QR."""
    return _QR_ORTHONORMAL_ROWS_EAGER(mat)


def random_orthogonal(
    dim: int,
    *,
    include_reflection: bool = True,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample a random orthogonal matrix R in O(dim) (or SO(dim) if include_reflection=False)."""
    mat = torch.randn((dim, dim), device=device, dtype=dtype, generator=generator)
    q = qr_orthonormal_rows(mat)
    if include_reflection:
        should_flip = torch.rand((), device=device, generator=generator).item() < 0.5
    else:
        should_flip = float(torch.det(q.to(torch.float64)).item()) < 0.0
    if should_flip:
        flip = torch.ones((dim, 1), device=device, dtype=dtype)
        flip[(0, 0)] = -1.0
        return q * flip
    return q


def build_equivariant_point_channels(
    pts: Tensor,
    num_channels: int,
    role_ids: Tensor | None = None,
) -> Tensor:
    """Lift raw spatial coordinates `(B, n, N)` to Sim(N)-equivariant `(B, n, C, N)`."""
    num_pts = pts.shape[1]
    centroid = pts.mean(dim=1, keepdim=True)
    if role_ids is None:
        roles = torch.arange(1, num_pts + 1, device=pts.device, dtype=pts.dtype).view(
            1, num_pts, 1, 1
        )
    else:
        roles = (role_ids.to(pts.dtype) + 1.0).unsqueeze(-1).unsqueeze(-1)
    c_idx = torch.linspace(-1.0, 1.0, num_channels, device=pts.device, dtype=pts.dtype).view(
        1, 1, num_channels, 1
    )
    weights = 0.25 * c_idx * (roles / max(float(num_pts), 1.0))
    return (1.0 - weights) * pts.unsqueeze(2) + weights * centroid.unsqueeze(2)


def time_ruler_matrix(
    seq_len: int,
    *,
    mode: TimeRulerMode = "log",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Compute cached 1D straight time ruler distances phi(|i - j|) (sections 18-19)."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    base_mode: Literal["linear", "log"] = "log" if mode == "log" else "linear"

    def _build() -> Tensor:
        pos = torch.arange(seq_len, device=dev, dtype=dtype)
        diff = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs()
        return diff if base_mode == "linear" else torch.log1p(diff)

    return _get_static_tensor(("time_ruler", seq_len, base_mode, dev, dtype), _build)


def rational_subquad_tau(raw: Tensor, *, base_scale: float = 256.0) -> Tensor:
    """Pure-algebraic positive crossover length `tau = base_scale * (u + sqrt(1 + u^2))`."""
    return base_scale * (raw + torch.sqrt(1.0 + raw * raw))


def time_ruler_dist_sq(
    gamma_t: Tensor,
    d_scale: Tensor,
    phi: Tensor,
    tau_t: Tensor | None = None,
) -> Tensor:
    """Compute squared 1D time-ruler term `(gamma_t * d_scale * phi)^2 [/ (1 + phi / tau_t)]`."""
    d_time = gamma_t * d_scale * phi
    d_time_sq = d_time * d_time
    if tau_t is None:
        return d_time_sq
    return d_time_sq / (1.0 + phi / tau_t)


def check_triangle_inequality_defect(d_mat: Tensor) -> float:
    """Return max violation max_{i,j,k}(D_ik - D_ij - D_jk), <= 0 for an exact metric."""
    diff = d_mat.unsqueeze(1) - (d_mat.unsqueeze(2) + d_mat.unsqueeze(0))
    return float(diff.max().clamp_min(0.0).item())


def cosine_sim_dimless(u: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact Sim(N)-invariant cos(u, k) and norms ||u||, ||k||."""
    nu = safe_sqrt((u * u).sum(dim=-1, keepdim=True))
    nk = safe_sqrt((k * k).sum(dim=-1, keepdim=True))
    dot = (u * k).sum(dim=-1, keepdim=True)
    cos_theta = safe_div(dot, nu * nk).clamp(-1.0, 1.0)
    return cos_theta, nu, nk


def bounded_norm_ratio(nu: Tensor, nk: Tensor, max_ratio: float = 4.0) -> Tensor:
    """Compute scale- and rotation-invariant bounded norm ratio in [0, max_ratio)."""
    # Design choice (Euclidean-respecting, not uniquely forced by secs. 22-23):
    # Smoothly caps the scale-invariant length ratio ||u|| / ||k|| below `max_ratio` (4.0)
    # via pure algebra so the Vector-Neuron block stays numerically stable when ||k|| -> 0.
    rho = safe_div(nu, nk)
    return rho / (1.0 + rho / max_ratio)


def effective_angle_deg(v1: Tensor, v2: Tensor) -> float:
    """Compute angle in degrees between two vectors in R^N."""
    cos_val = float(
        safe_div(
            (v1 * v2).sum(),
            safe_sqrt((v1 * v1).sum()) * safe_sqrt((v2 * v2).sum()),
        )
        .clamp(-1.0, 1.0)
        .item()
    )
    return math.degrees(math.acos(cos_val))


def alg_tanh(z: Tensor) -> Tensor:
    """Right-triangle algebraic squasher `z / sqrt(1 + z^2)` in `(-1, 1)` (Lean Part 12)."""
    # `1 + z^2 >= 1` everywhere on R with smooth derivative `(1 + z^2)^(-3/2)`, so direct
    # sqrt/div is exact with zero `torch.where` guard overhead.
    return z / torch.sqrt(1.0 + z * z)


def alg_sigmoid(z: Tensor) -> Tensor:
    """Shifted right-triangle algebraic gate `(1 + alg_tanh(z)) / 2` in `(0, 1)` (Lean Part 12)."""
    return 0.5 * (1.0 + alg_tanh(z))


def rational_sigmoid(z: Tensor) -> Tensor:
    """Degree-4 Horner rational sigmoid approximation in `(0, 1)` (zero transcendentals).

    For `t = |z|` (evaluated via `torch.where(z < 0, -z, z)` so there is no `abs` subgradient
    kink at `0`), evaluates `P(t) = 2 + t + t^2/2 + t^3/6 + t^4/24` in Horner form and returns
    `1 / P(t)` for `z < 0`, else `1 - 1 / P(t)`. Smoothly matches `g(0) = 0.5`, `g'(0) = 0.25`,
    and `g''(0) = 0` with zero `exp` or `sqrt` calls.
    """
    t = torch.where(z < 0.0, -z, z)
    poly = 2.0 + t * (1.0 + t * (0.5 + t * ((1.0 / 6.0) + t * (1.0 / 24.0))))
    inv_p = 1.0 / poly
    return torch.where(z < 0.0, inv_p, 1.0 - inv_p)


def alg_positive(raw: Tensor) -> Tensor:
    """Strictly positive algebraic map `(raw + sqrt(raw^2 + 1)) / 2 > 0` (zero `exp`)."""
    # Design choice: purely algebraic positivity constraint for learned sharpness/time scalars
    # so parameters remain strictly positive without invoking `exp` or `softplus`.
    # `raw^2 + 1 >= 1` everywhere on R, so direct `torch.sqrt` is exact.
    return 0.5 * (raw + torch.sqrt(raw * raw + 1.0))


def inv_alg_positive(val: float) -> float:
    """Exact closed-form inverse of `alg_positive`: `y - 1 / (4 y)` for `y > 0`."""
    return val - 0.25 / val


def repeated_square_inv_pow(base: Tensor, log2_power: int) -> Tensor:
    """Compute `base^(-2^log2_power)` for `base >= 1` via one division and `log2_power` squarings."""
    inv = 1.0 / base
    for _ in range(log2_power):
        inv = torch.square(inv)
    return inv


class _SavedTensorCtx(Protocol):
    """Typed view of PyTorch's `FunctionCtx` exposing `saved_tensors`."""

    @property
    def saved_tensors(self) -> tuple[Tensor, ...]: ...


@final
class _AlgGapLogZFn(torch.autograd.Function):
    """Exact repeated-squaring `log(sum_v (1 + x_v)^(-p))` saving only one backward tensor."""

    @staticmethod
    @override
    def forward(ctx: FunctionCtx, scaled_gap: Tensor, log2_power: int) -> Tensor:
        """Compute `log(clamp_min(sum_v (1 + scaled_gap_v)^(-2^log2_power), 1.0))`."""
        power = float(1 << log2_power)
        u = 1.0 + scaled_gap
        inv = 1.0 / u
        w = inv
        for _ in range(log2_power):
            w = torch.square(w)
        z = w.sum(dim=-1, keepdim=True)
        z_clamped = z.clamp_min(1.0)
        grad_factor = torch.where(z >= 1.0, (-power / z_clamped) * w * inv, 0.0)
        ctx.save_for_backward(grad_factor)
        return torch.log(z_clamped)

    @staticmethod
    @override
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        """Propagate exact gradient `grad_output * (-p / Z) * (1 + x)^(-(p+1))`."""
        (grad_factor,) = cast("_SavedTensorCtx", cast("object", ctx)).saved_tensors
        return grad_outputs[0] * grad_factor, None


def alg_gap_log_z(scaled_gap: Tensor, *, log2_power: int) -> Tensor:
    """Compute exact `log(sum_v (1 + scaled_gap_v)^(-2^log2_power))` with minimal saved memory."""
    apply_fn = cast("Callable[[Tensor, int], Tensor]", _AlgGapLogZFn.apply)
    return apply_fn(scaled_gap, log2_power)


def alg_gap_nll(
    d2: Tensor,
    targets: Tensor,
    gamma: Tensor,
    *,
    log2_power: int,
) -> Tensor:
    """Compute exact mean NLL of `alg_gap_weights` without materializing `(..., V)` log-probs.

    Preserves exact `amin` tie-breaking, clamp semantics, and `gamma` / `d2` gradients while
    avoiding full-vocabulary `log1p` and intermediate squaring storages.
    """
    d2_min = d2.amin(dim=-1, keepdim=True)
    gap = (d2 - d2_min).clamp_min(0.0)
    power = float(1 << log2_power)
    scale = gamma / power
    scaled_gap = gap * scale
    log_z = alg_gap_log_z(scaled_gap, log2_power=log2_power).squeeze(-1)
    target_scaled_gap = scaled_gap.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (power * torch.log1p(target_scaled_gap) + log_z).mean()


def alg_gap_weights_and_min(
    d2: Tensor,
    beta: Tensor,
    *,
    log2_power: int,
    mask: Tensor | None = None,
    assume_nonempty_rows: bool = False,
) -> tuple[Tensor, Tensor]:
    """Compute `(normalized_weights, masked_row_min)` in a single min-reduction pass (zero `exp`)."""
    d2_for_min = d2.masked_fill(~mask, float("inf")) if mask is not None else d2
    d2_min = d2_for_min.amin(dim=-1, keepdim=True)
    gap = (d2 - d2_min).clamp_min(0.0)
    if mask is not None:
        gap = gap.masked_fill(~mask, 0.0)
    power = float(1 << log2_power)
    weights = repeated_square_inv_pow(1.0 + beta * gap / power, log2_power)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0.0)
    denom = weights.sum(dim=-1, keepdim=True)
    norm_w = weights / denom if (mask is None or assume_nonempty_rows) else safe_div(weights, denom)
    return norm_w, d2_min


def alg_gap_weights(
    d2: Tensor,
    beta: Tensor,
    *,
    log2_power: int,
    mask: Tensor | None = None,
    assume_nonempty_rows: bool = False,
) -> Tensor:
    """Compute normalized sec. 13 nearest-distance gap algebraic weights (Lean Part 12).

    Evaluates `g_j = d2_j - min_m d2_m`, `w_j = (1 + beta * g_j / p)^(-p)` where `p = 2^log2_power`
    via repeated squaring (zero `exp`, zero `softmax`), and normalizes `w_j / sum_m w_m`.
    """
    # Design choice (Euclidean-respecting, not uniquely forced by sec. 13):
    # Subtracting `min_m d2_m` cancels shared baseline offsets via sec. 13 gaps (preventing
    # severe calibration blowup when all candidates sit far from 0). The specific rational
    # kernel `(1 + beta * g / p)^(-p)` and exponent `p = 2^log2_power` (16 in attention,
    # 32 in readout) are empirical sharpness choices rather than unique axiom consequences;
    # at large `p`, it behaves closely to `exp(-beta * g)` near `g = 0` with polynomial tails.
    weights, _ = alg_gap_weights_and_min(
        d2,
        beta,
        log2_power=log2_power,
        mask=mask,
        assume_nonempty_rows=assume_nonempty_rows,
    )
    return weights


def alg_gap_log_probs(d2: Tensor, gamma: Tensor, *, log2_power: int) -> Tensor:
    """Compute exact log probabilities of `alg_gap_weights` without underflowing target gradients.

    Uses `log P(v) = -p * log1p(gamma * g_v / p) - log(sum_u (1 + gamma * g_u / p)^(-p))`,
    where the partition sum is computed purely via repeated squaring (`1 <= Z <= V`, zero `exp`).
    """
    d2_min = d2.amin(dim=-1, keepdim=True)
    gap = (d2 - d2_min).clamp_min(0.0)
    power = float(1 << log2_power)
    scaled_gap = gamma * gap / power
    log_z = alg_gap_log_z(scaled_gap, log2_power=log2_power)
    return -power * torch.log1p(scaled_gap) - log_z


def pairwise_point_dist_sq(query: Tensor, keys: Tensor) -> Tensor:
    """Compute exact squared Frobenius distances `||keys_j - query_i||_F^2` for `(..., L, C, N)`."""
    work_dtype = work_float_dtype(query.dtype)
    # Subtract the position-0 key anchor from both tensors so global translations cancel.
    anchor = _anchor_point(query, keys)
    q_w = (query - anchor).flatten(-2).to(work_dtype)
    k_w = (keys - anchor).flatten(-2).to(work_dtype)
    return _gram_dist_sq(q_w, (q_w * q_w).sum(dim=-1), k_w, (k_w * k_w).sum(dim=-1))


_EXACT_DIST_CHUNK_SIZE = 16


class _SavedPairwiseDistCtx(Protocol):
    """Typed view of `FunctionCtx.saved_tensors` for `_ExactPairwiseDistSqFn`."""

    saved_tensors: tuple[Tensor, Tensor]


@final
class _ExactPairwiseDistSqFn(torch.autograd.Function):
    """Cancellation-free chunked pairwise squared distance `||q_i - k_j||^2` of `(..., L, D)`."""

    @staticmethod
    @override
    def forward(ctx: FunctionCtx, q_flat: Tensor, k_flat: Tensor) -> Tensor:
        """Compute non-negative distances `(..., L_q, L_k)` without saving `(..., L_q, L_k, D)`."""
        seq_len = int(q_flat.shape[-2])
        parts: list[Tensor] = []
        for i0 in range(0, seq_len, _EXACT_DIST_CHUNK_SIZE):
            i1 = min(seq_len, i0 + _EXACT_DIST_CHUNK_SIZE)
            diff = q_flat[..., i0:i1, :].unsqueeze(-2) - k_flat.unsqueeze(-3)
            parts.append((diff * diff).sum(dim=-1))
        ctx.save_for_backward(q_flat, k_flat)
        if not parts:
            return (q_flat.unsqueeze(-2) - k_flat.unsqueeze(-3)).sum(dim=-1)
        return torch.cat(parts, dim=-2)

    @staticmethod
    @override
    def backward(ctx: FunctionCtx, *grad_outputs: Tensor) -> tuple[Tensor, Tensor]:
        """Propagate exact cancellation-free gradients to `(q_flat, k_flat)`."""
        q_flat, k_flat = cast("_SavedPairwiseDistCtx", cast("object", ctx)).saved_tensors
        grad_d2 = grad_outputs[0]
        seq_len = int(q_flat.shape[-2])
        gq_parts: list[Tensor] = []
        grad_k = torch.zeros_like(k_flat)
        for i0 in range(0, seq_len, _EXACT_DIST_CHUNK_SIZE):
            i1 = min(seq_len, i0 + _EXACT_DIST_CHUNK_SIZE)
            diff = q_flat[..., i0:i1, :].unsqueeze(-2) - k_flat.unsqueeze(-3)
            term = (2.0 * grad_d2[..., i0:i1, :]).unsqueeze(-1) * diff
            gq_parts.append(term.sum(dim=-2))
            # Out of place: when keys broadcast over leading dims, autograd sums the result.
            grad_k = torch.sub(grad_k, term.sum(dim=-3))
        grad_q = torch.cat(gq_parts, dim=-2) if gq_parts else torch.zeros_like(q_flat)
        return grad_q, grad_k


def exact_pairwise_point_dist_sq(query: Tensor, keys: Tensor) -> Tensor:
    """Compute cancellation-free squared Frobenius distances `||keys_j - query_i||_F^2`.

    Takes `(..., L_q, C, N)` and `(..., L_k, C, N)` with broadcastable leading dims. Uses direct
    differences instead of a Gram GEMM, so nearly coincident points keep full relative accuracy.
    """
    wd = work_float_dtype(query.dtype)
    anchor = _anchor_point(query, keys)
    q_flat = (query - anchor).to(wd).flatten(-2)
    k_flat = (keys - anchor).to(wd).flatten(-2)
    apply_fn = cast("Callable[[Tensor, Tensor], Tensor]", _ExactPairwiseDistSqFn.apply)
    return apply_fn(q_flat, k_flat)


def geometric_scalar_features(x: Tensor) -> Tensor:
    """Derive 2*C strictly Sim(N)-invariant features purely from point cloud `x: (B, L, C, N)`."""
    mu = x.mean(dim=-2, keepdim=True)
    rel = x - mu
    norms = safe_sqrt((rel * rel).sum(dim=-1))
    rms = safe_sqrt((norms * norms).mean(dim=-1, keepdim=True))
    rel_norms = safe_div(norms, rms)
    rel_shift = torch.roll(rel, shifts=1, dims=-2)
    n_shift = torch.roll(norms, shifts=1, dims=-1)
    adj_cos = safe_div((rel * rel_shift).sum(dim=-1), norms * n_shift).clamp(-1.0, 1.0)
    return torch.cat([rel_norms, adj_cos], dim=-1)
