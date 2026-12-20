"""Core N-dimensional Euclidean geometric primitives for ARO.

All primitives operate in arbitrary spatial dimension N >= 1 and preserve exact
Sim(N) = R^N rtimes (R_{>0} x O(N)) equivariance/invariance matching the formal
Lean 4 proofs in `src/aro/lean/AxiomaticAI.lean` (up to the `1e-30` numerical
division/sqrt guard floor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast, final, override

import torch
from torch.nn import functional as fn

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor
    from torch.autograd.function import FunctionCtx

_STATIC_GEOM_CACHE: dict[tuple[object, ...], Tensor] = {}
# Keys read while a CUDA graph was capturing. Replays read those buffers by address,
# so they are never evicted (they are bounded by the distinct captured shapes).
_GRAPH_PINNED_KEYS: set[tuple[object, ...]] = set()
_MAX_STATIC_CACHE_ENTRIES = 1024


def clear_static_geometry_cache() -> None:
    """Drop shared static geometry buffers, except any a captured CUDA graph may still read."""
    for key in [k for k in _STATIC_GEOM_CACHE if k not in _GRAPH_PINNED_KEYS]:
        del _STATIC_GEOM_CACHE[key]


def _canonical_device(device: torch.device) -> torch.device:
    dev_idx = cast("int | None", device.index)
    if device.type == "cuda" and dev_idx is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _graph_capturing(key: tuple[object, ...]) -> bool:
    """Return whether an eager CUDA lookup of `key` is being recorded into a CUDA graph."""
    return (
        not torch.compiler.is_compiling()
        and any(isinstance(x, torch.device) and x.type == "cuda" for x in key)
        and torch.cuda.is_current_stream_capturing()
    )


def _get_static_tensor(key: tuple[object, ...], builder: Callable[[], Tensor]) -> Tensor:
    norm_key = tuple(_canonical_device(x) if isinstance(x, torch.device) else x for x in key)
    cached = _STATIC_GEOM_CACHE.get(norm_key)
    capturing = _graph_capturing(norm_key)
    if capturing:
        _GRAPH_PINNED_KEYS.add(norm_key)
    if cached is not None:
        return cached
    if capturing:  # pragma: no cover
        raise RuntimeError(
            f"Static geometry cache miss for {norm_key} during CUDA graph capture; "
            + "call prewarm_static_geometry_cache() before capturing"
        )
    if len(_STATIC_GEOM_CACHE) >= _MAX_STATIC_CACHE_ENTRIES:
        oldest = next((k for k in _STATIC_GEOM_CACHE if k not in _GRAPH_PINNED_KEYS), None)
        if oldest is not None:
            del _STATIC_GEOM_CACHE[oldest]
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


def cached_causal_mask(seq_len: int, device: torch.device) -> Tensor:
    """Return cached read-only `(1, 1, seq_len, seq_len)` lower-triangular causal bool mask."""
    return _get_static_tensor(
        ("causal_mask", seq_len, device),
        lambda: torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool)).view(
            1, 1, seq_len, seq_len
        ),
    )


def cached_arange_1(seq_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Return cached read-only `(seq_len,)` tensor `[1, 2, ..., seq_len]`."""
    return _get_static_tensor(
        ("arange_1", seq_len, device, dtype),
        lambda: torch.arange(1, seq_len + 1, device=device, dtype=dtype),
    )


def prewarm_static_geometry_cache(
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Populate static read-only geometry buffers for `seq_len` before `torch.compile` tracing."""
    dev = _canonical_device(device)
    work_dtype = work_float_dtype(dtype)
    _ = cached_eye_bool(seq_len, dev)
    _ = cached_causal_mask(seq_len, dev)
    _ = cached_arange_1(seq_len, dev, dtype)
    _ = cached_arange_1(seq_len, dev, work_dtype)
    _ = time_ruler_matrix(seq_len, device=dev, dtype=work_dtype)


def work_float_dtype(dtype: torch.dtype) -> torch.dtype:
    """Select float64 for float64 inputs, otherwise float32 for metric stability."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def safe_sqrt(x: Tensor, min_val: float = 1e-30) -> Tensor:
    """Compute exact sqrt(x) for x > min_val and 0 elsewhere with finite zero grad."""
    mask = x > min_val
    safe_x = torch.where(mask, x, 1.0)
    return torch.where(mask, torch.sqrt(safe_x), 0.0)


def safe_div(num: Tensor, den: Tensor, min_den: float = 1e-30) -> Tensor:
    """Perform scale-faithful guarded division (exact wherever |den| > min_den)."""
    mask = den.abs() > min_den
    safe_den = torch.where(mask, den, 1.0)
    return torch.where(mask, num / safe_den, 0.0)


def _anchor_point(query: Tensor, keys: Tensor) -> Tensor:
    """Return the translation anchor: the first key point, or the first query point without keys."""
    return keys[..., :1, :, :] if keys.shape[-3] > 0 else query[..., :1, :, :]


def _gram_dist_sq(q_w: Tensor, q_sq: Tensor, k_w: Tensor, k_sq: Tensor) -> Tensor:
    gram = torch.matmul(q_w, k_w.transpose(-1, -2))
    return (q_sq.unsqueeze(-1) + k_sq.unsqueeze(-2) - 2.0 * gram).clamp_min(0.0)


def channel_pairwise_dist_sq(u: Tensor) -> Tensor:
    """Compute exact pairwise squared Frobenius distances for `(..., n, C, N)` points."""
    work_dtype = work_float_dtype(u.dtype)
    u_w = (u - _anchor_point(u, u)).flatten(-2).to(work_dtype)
    sq = (u_w * u_w).sum(dim=-1)
    d2 = _gram_dist_sq(u_w, sq, u_w, sq)
    return d2.masked_fill(cached_eye_bool(u.shape[-3], u.device), 0.0)


def pairwise_point_dist_sq(query: Tensor, keys: Tensor) -> Tensor:
    """Compute squared Frobenius distances `||keys_j - query_i||_F^2` for `(..., L, C, N)`."""
    work_dtype = work_float_dtype(query.dtype)
    anchor = _anchor_point(query, keys)
    q_w = (query - anchor).flatten(-2).to(work_dtype)
    k_w = (keys - anchor).flatten(-2).to(work_dtype)
    return _gram_dist_sq(q_w, (q_w * q_w).sum(dim=-1), k_w, (k_w * k_w).sum(dim=-1))


def bipolar_pair_dist_sq(d2_unshifted: Tensor, u: Tensor, r_pos: Tensor) -> Tensor:
    """Compute paired opposite-pole squared distances `[d2(+r), d2(-r)]` from one pairwise Gram.

    Implements `||u_j - (u_i +/- r)||_F^2 = ||u_j - u_i||_F^2 + ||r||_F^2 +/- 2(<u_i, r> - <u_j, r>)`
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
class ReadoutFrame:
    """Minimal frame view needed by `_SpatialFrameReadout` (`q_axes`, `coord_scale`, `vocab_centroid`)."""

    q_axes: Tensor
    coord_scale: Tensor
    vocab_centroid: Tensor


@dataclass(frozen=True, slots=True)
class EmergentSpatialFrame:
    """Emergent orthonormal spatial reference frame built purely from vocabulary points."""

    q_axes: Tensor
    coord_scale: Tensor
    vocab_centroid: Tensor
    vocab_scale: Tensor
    vocab_centered_flat: Tensor
    vocab_sq_norms: Tensor
    vocab_scale_sq: Tensor


def zero_sum_contrast_matrix(num_axes: int, num_points: int, *, seed: int = 777) -> Tensor:
    """Build `(num_axes, num_points)` zero-sum unit-norm contrast rows."""
    if num_points <= num_axes:
        msg = (
            f"Need num_points ({num_points}) > num_axes ({num_axes}) to span an "
            + "emergent spatial reference frame."
        )
        raise ValueError(msg)
    gen = torch.Generator().manual_seed(seed)
    weights = torch.randn((num_axes, num_points), generator=gen, device="cpu", dtype=torch.float32)
    centered = weights - weights.mean(dim=-1, keepdim=True)
    squared = (centered * centered).sum(dim=-1, keepdim=True)
    norms = safe_sqrt(squared.double()).to(weights.dtype)
    return safe_div(centered, norms)


def _centered_vocab(emb: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return `(centroid, centered, centered_flat, sq_norms)` of `emb: (V, C, N)` in work dtype."""
    emb_w = emb.to(work_float_dtype(emb.dtype))
    mu_w = emb_w.mean(dim=0)
    centered_w = emb_w - mu_w.unsqueeze(0)
    e_w = centered_w.flatten(-2)
    return mu_w, centered_w, e_w, (e_w * e_w).sum(dim=-1)


def build_emergent_spatial_frame(
    emb: Tensor,
    contrast_weights: Tensor,
) -> EmergentSpatialFrame:
    """Construct exact Sim(N)-equivariant QR spatial frame `(Q, sigma, mu, D)` from `emb`."""
    _, num_ch, dim = emb.shape
    mu_w, centered_w, e_w, e_sq = _centered_vocab(emb)
    v_scale_sq = 2.0 * e_sq.mean()
    v_scale = safe_sqrt(v_scale_sq)
    coord_scale = v_scale / math.sqrt(2.0 * float(num_ch * dim))
    e_centered = centered_w.mean(dim=1).to(emb.dtype)
    proj = torch.matmul(contrast_weights.to(e_centered.dtype), e_centered)
    q_axes = qr_orthonormal_rows(proj)
    return EmergentSpatialFrame(
        q_axes=q_axes,
        coord_scale=coord_scale,
        vocab_centroid=mu_w.to(emb.dtype),
        vocab_scale=v_scale,
        vocab_centered_flat=e_w,
        vocab_sq_norms=e_sq,
        vocab_scale_sq=v_scale_sq,
    )


def frame_role_axes(frame: EmergentSpatialFrame, num_channels: int) -> Tensor:
    """Tile the orthonormal spatial frame into `(num_channels, N)` scale-equivariant role axes."""
    dim = frame.q_axes.shape[0]
    reps = (num_channels + dim - 1) // dim
    scaled = frame.q_axes * (frame.vocab_scale.to(frame.q_axes.dtype) / math.sqrt(float(num_channels)))
    return scaled.repeat(reps, 1)[:num_channels]


def vocab_rms_scale(emb: Tensor) -> Tensor:
    """Compute exact O(V * C * N) Sim(N)-equivariant RMS pairwise distance of `emb: (V, C, N)`."""
    _, _, _, e_sq = _centered_vocab(emb)
    return safe_sqrt(2.0 * e_sq.mean())


def _scale_ratio(value: float, scale: float) -> float:
    return value / scale if scale > 0.0 else 0.0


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


def pairwise_rms_scale(
    d2: Tensor,
    *,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-4,
) -> Tensor:
    """Compute causal Sim(N)-equivariant RMS pairwise distance scale from squared distances `d2`."""
    seq_len = d2.shape[-1]
    prefix_sum = d2.cumsum(dim=-2).cumsum(dim=-1).diagonal(dim1=-2, dim2=-1)
    counts = cached_arange_1(seq_len, d2.device, d2.dtype)
    mean_d2 = (prefix_sum / (counts * counts)).unsqueeze(-1)
    if ref_scale is not None:
        ref_d2 = (ref_scale.to(d2.dtype) ** 2) * ref_weight
        while ref_d2.ndim < mean_d2.ndim:
            ref_d2 = ref_d2.unsqueeze(-1)
        mean_d2 = torch.add(mean_d2, ref_d2)
    return safe_sqrt(mean_d2)


class _SavedTensorCtx(Protocol):
    """Typed view of PyTorch's `FunctionCtx` exposing `saved_tensors` and `needs_input_grad`."""

    @property
    def saved_tensors(self) -> tuple[Tensor, ...]: ...

    @property
    def needs_input_grad(self) -> tuple[bool, ...]: ...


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
        return (g_y,)


def causal_prefix_mean_dist_sq_ref(u: Tensor) -> Tensor:
    """Compute exact O(L) causal prefix mean squared pairwise distance `(..., L)` from `(..., L, C, N)`."""
    work_dtype = work_float_dtype(u.dtype)
    apply_fn = cast("Callable[[Tensor], Tensor]", _CausalPrefixMeanDistSqFn.apply)
    return apply_fn(u.flatten(-2).to(work_dtype))


def causal_prefix_rms_scale(
    u: Tensor,
    *,
    ref_scale: Tensor | None = None,
    ref_weight: float = 1e-4,
    mean_d2_override: Tensor | None = None,
) -> Tensor:
    """Compute O(L) causal Sim(N)-equivariant RMS pairwise distance scale from `u: (..., L, C, N)`."""
    work_dtype = work_float_dtype(u.dtype)
    mean_d2 = (
        mean_d2_override.to(work_dtype).unsqueeze(-1)
        if mean_d2_override is not None
        else causal_prefix_mean_dist_sq_ref(u).unsqueeze(-1)
    )
    if ref_scale is not None:
        ref_d2 = (ref_scale.to(work_dtype) ** 2) * ref_weight
        while ref_d2.ndim < mean_d2.ndim:
            ref_d2 = ref_d2.unsqueeze(-1)
        mean_d2 = torch.add(mean_d2, ref_d2)
    return safe_sqrt(mean_d2)


def causal_centroid(x: Tensor) -> Tensor:
    """Compute causal translation-equivariant centroid `(B, L, 1, N)` of `x: (B, L, C, N)`."""
    anchor = x[:, :1, :1, :]
    tok_mean = (x - anchor).mean(dim=2, keepdim=True)
    seq_len = x.shape[1]
    counts = cached_arange_1(seq_len, x.device, x.dtype).view(1, seq_len, 1, 1)
    return anchor + tok_mean.cumsum(dim=1) / counts


def causal_centered(x: Tensor) -> Tensor:
    """Compute `x - causal_centroid(x)` in anchored coordinates so translations cancel identically."""
    anchor = x[:, :1, :1, :]
    x_a = x - anchor
    tok_mean = x_a.mean(dim=2, keepdim=True)
    seq_len = x.shape[1]
    counts = cached_arange_1(seq_len, x.device, x.dtype).view(1, seq_len, 1, 1)
    return x_a - tok_mean.cumsum(dim=1) / counts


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
    # Sign-canonical QR of a Gaussian matrix is already Haar-distributed on O(dim)
    # (equal probability of det = +1 and det = -1). Flip row 0 only when SO(dim) is requested.
    mat = torch.randn((dim, dim), device=device, dtype=dtype, generator=generator)
    q = qr_orthonormal_rows(mat)
    if not include_reflection and float(torch.det(q.to(torch.float64)).item()) < 0.0:
        flip = torch.ones((dim, 1), device=q.device, dtype=dtype)
        flip[(0, 0)] = -1.0
        return q * flip
    return q


def time_ruler_matrix(
    seq_len: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Compute cached 1D straight time ruler distances `|i - j|`."""
    dev = torch.device("cpu") if device is None else torch.device(device)

    def _build() -> Tensor:
        pos = torch.arange(seq_len, device=dev, dtype=dtype)
        return (pos.unsqueeze(1) - pos.unsqueeze(0)).abs()

    return _get_static_tensor(("time_ruler", seq_len, dev, dtype), _build)


def rational_subquad_tau(raw: Tensor, *, base_scale: float = 256.0) -> Tensor:
    """Pure-algebraic positive crossover length `tau = base_scale * (u + sqrt(1 + u^2))`."""
    return base_scale * (raw + torch.sqrt(1.0 + raw * raw))


def time_ruler_dist_sq(
    gamma_t: Tensor,
    d_scale: Tensor,
    phi: Tensor,
    tau_t: Tensor,
) -> Tensor:
    """Compute rational-subquadratic 1D time-ruler squared distance `(gamma_t * d_scale * phi)^2 / (1 + phi / tau_t)`."""
    d_time = gamma_t * d_scale * phi
    return (d_time * d_time) / (1.0 + phi / tau_t)


def cosine_sim_dimless(u: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact Sim(N)-invariant cos(u, k) and norms ||u||, ||k||."""
    nu = safe_sqrt((u * u).sum(dim=-1, keepdim=True))
    nk = safe_sqrt((k * k).sum(dim=-1, keepdim=True))
    dot = (u * k).sum(dim=-1, keepdim=True)
    cos_theta = safe_div(dot, nu * nk).clamp(-1.0, 1.0)
    return cos_theta, nu, nk


def bounded_norm_ratio(nu: Tensor, nk: Tensor, max_ratio: float = 4.0) -> Tensor:
    """Compute scale- and rotation-invariant bounded norm ratio in [0, max_ratio)."""
    rho = safe_div(nu, nk)
    return rho / (1.0 + rho / max_ratio)


def alg_tanh(z: Tensor) -> Tensor:
    """Right-triangle algebraic squasher `z / sqrt(1 + z^2)` in `(-1, 1)`."""
    return z / torch.sqrt(1.0 + z * z)


def alg_sigmoid(z: Tensor) -> Tensor:
    """Shifted right-triangle algebraic gate `(1 + alg_tanh(z)) / 2` in `(0, 1)`."""
    return 0.5 * (1.0 + alg_tanh(z))


def rational_sigmoid(z: Tensor) -> Tensor:
    """Degree-4 Horner rational sigmoid approximation in `(0, 1)` (zero transcendentals)."""
    t = torch.where(z < 0.0, -z, z)
    poly = 2.0 + t * (1.0 + t * (0.5 + t * ((1.0 / 6.0) + t * (1.0 / 24.0))))
    inv_p = 1.0 / poly
    return torch.where(z < 0.0, inv_p, 1.0 - inv_p)


def alg_positive(raw: Tensor) -> Tensor:
    """Strictly positive algebraic map `(raw + sqrt(raw^2 + 1)) / 2 > 0` (zero `exp`)."""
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
        if cast("_SavedTensorCtx", cast("object", ctx)).needs_input_grad[0]:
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
    """Compute exact mean NLL of `alg_gap_weights` without materializing `(..., V)` log-probs."""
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
    """Compute normalized nearest-distance gap algebraic weights (zero `exp`, zero `softmax`)."""
    weights, _ = alg_gap_weights_and_min(
        d2,
        beta,
        log2_power=log2_power,
        mask=mask,
        assume_nonempty_rows=assume_nonempty_rows,
    )
    return weights


def alg_gap_log_probs(d2: Tensor, gamma: Tensor, *, log2_power: int) -> Tensor:
    """Compute exact log probabilities of `alg_gap_weights` without underflowing target gradients."""
    d2_min = d2.amin(dim=-1, keepdim=True)
    gap = (d2 - d2_min).clamp_min(0.0)
    power = float(1 << log2_power)
    scaled_gap = gamma * gap / power
    log_z = alg_gap_log_z(scaled_gap, log2_power=log2_power)
    return -power * torch.log1p(scaled_gap) - log_z


def document_starts(token_ids: Tensor, eod_token_id: int) -> Tensor:
    """Return each position's document start `(B, L)`; every EOD and the token after it open a document."""
    eod = token_ids == eod_token_id
    reset = eod | fn.pad(eod[:, :-1], (1, 0))
    pos = torch.arange(token_ids.shape[1], device=token_ids.device)
    return torch.where(reset, pos, 0).cummax(1).values


def check_temperature(temperature: float) -> None:
    """Reject a non-positive sampling temperature (greedy decoding lives in `generate`)."""
    if not temperature > 0.0:
        raise ValueError(
            f"temperature must be > 0, got {temperature}; generate() treats temperature <= 0 as greedy"
        )


def vocab_d2_hat(p_sq: Tensor, e_sq: Tensor, dot: Tensor, scale_sq: Tensor) -> Tensor:
    """Scale-normalized squared readout distances from `||p||^2`, `||e||^2`, and `p . e`."""
    return safe_div((p_sq + e_sq - 2.0 * dot).clamp_min(0.0), scale_sq)
