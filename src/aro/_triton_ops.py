"""Strict IEEE-754 Triton CUDA kernels for ARO training and inference.

Imported lazily by `aro.kernels` only when CUDA + Triton are installed so CPU-only
environments (including local unit tests and typechecking) have zero Triton dependency.
"""

# Triton's `@triton.jit` AST compiler evaluates parameter annotations as runtime globals and
# rejects non-`tl.constexpr` annotations; all Python launchers below are strictly typed by basedpyright.
# ruff: noqa: ANN001

from __future__ import annotations

import ast
import ctypes
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch

ADAMW_BLOCK_SIZE = 512

PURE_FORWARD_TRITON_KERNEL_NAMES: tuple[str, ...] = (
    "_rational_horner",
    "_rational_swiglu_packed_fwd_kernel",
    "_alg_gap_weights_stats_fwd_kernel",
    "_exact_pairwise_dist_sq_fwd_kernel",
    "_affine_overwrite_weights_fwd_kernel",
)
LOSS_ONLY_TRITON_KERNEL_NAMES: tuple[str, ...] = ("_vocab_alg_gap_nll_fwd_kernel",)
_PROHIBITED_TRITON_OPS: frozenset[str] = frozenset(
    {"exp", "exp2", "log", "log2", "sin", "cos", "sigmoid", "tanh", "erf"}
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    class _TritonLauncher(Protocol):
        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., object]: ...

    class triton:  # noqa: N801
        """Minimal typed static namespace matching `triton` helper functions."""

        @staticmethod
        def cdiv(_x: int, _y: int) -> int:
            raise NotImplementedError

        @staticmethod
        def next_power_of_2(_x: int) -> int:
            raise NotImplementedError

    TRITON_AVAILABLE: bool = False
    _rational_swiglu_packed_fwd_kernel: _TritonLauncher
    _rational_swiglu_packed_bwd_kernel: _TritonLauncher
    _strict_adamw_kernel: _TritonLauncher
    _alg_gap_weights_stats_fwd_kernel: _TritonLauncher
    _alg_gap_weights_stats_bwd_kernel: _TritonLauncher
    _vocab_alg_gap_nll_fwd_kernel: _TritonLauncher
    _vocab_alg_gap_nll_bwd_kernel: _TritonLauncher
    _exact_pairwise_dist_sq_fwd_kernel: _TritonLauncher
    _exact_pairwise_dist_sq_bwd_one_kernel: _TritonLauncher
    _affine_overwrite_weights_fwd_kernel: _TritonLauncher
    _affine_overwrite_weights_bwd_kernel: _TritonLauncher
else:
    try:  # pragma: no cover
        import triton
        import triton.language as tl

        TRITON_AVAILABLE = True
    except ImportError:  # pragma: no cover
        TRITON_AVAILABLE = False

    if TRITON_AVAILABLE:  # pragma: no cover
        _POS_INF = tl.constexpr(float("inf"))
        _AFFINE_MAX_M = tl.constexpr(1.0 - 1e-5)

        @triton.jit
        def _rational_horner(a):  # noqa: ANN202
            # Same branch at signed zero and same rounding points as rational_sigmoid.
            t = tl.where(a < 0.0, -a, a)
            c3 = (1.0 / 6.0) + t * (1.0 / 24.0)
            c2 = 0.5 + t * c3
            c1 = 1.0 + t * c2
            inv = tl.div_rn(1.0, 2.0 + t * c1)
            gate = tl.where(a < 0.0, inv, 1.0 - inv)
            return gate, inv, t, c1, c2, c3

        @triton.jit
        def _rational_swiglu_packed_fwd_kernel(  # noqa: ANN202
            ab_ptr, out_ptr, width: tl.constexpr, block: tl.constexpr
        ):
            pid = tl.program_id(0)
            tiles: tl.constexpr = tl.cdiv(width, block)
            row = (pid // tiles).to(tl.int64)
            col = (pid % tiles) * block + tl.arange(0, block)
            off = row * (2 * width) + col
            a = tl.load(ab_ptr + off, mask=col < width, other=0.0)
            b = tl.load(ab_ptr + off + width, mask=col < width, other=0.0)
            gate, _, _, _, _, _ = _rational_horner(a)
            tl.store(out_ptr + row * width + col, (a * gate) * b, mask=col < width)

        @triton.jit
        def _rational_swiglu_packed_bwd_kernel(  # noqa: ANN202, PLR0914
            ab_ptr, grad_ptr, out_ptr, width: tl.constexpr, block: tl.constexpr
        ):
            pid = tl.program_id(0)
            tiles: tl.constexpr = tl.cdiv(width, block)
            row = (pid // tiles).to(tl.int64)
            col = (pid % tiles) * block + tl.arange(0, block)
            off = row * (2 * width) + col
            a = tl.load(ab_ptr + off, mask=col < width, other=0.0)
            b = tl.load(ab_ptr + off + width, mask=col < width, other=0.0)
            dy = tl.load(grad_ptr + row * width + col, mask=col < width, other=0.0)
            gate, inv, t, c1, c2, c3 = _rational_horner(a)
            tl.store(out_ptr + off + width, dy * (a * gate), mask=col < width)
            # Reverse the Horner chain in autograd order. Both signs give
            # g'(a) = P'(t) / P(t)^2, including g'(0) = 1/4.
            u = dy * b
            inv2 = inv * inv
            # Delay one factor in the extreme tail where squaring the
            # reciprocal would lose significant bits or underflow to zero.
            tail = inv2 < 1.1754943508222875e-38
            v = tl.where(tail, u * (a * inv), (u * a) * inv2)
            delta = v * c1
            v = v * t
            delta += v * c2
            v = v * t
            delta += v * c3
            delta += (v * t) * (1.0 / 24.0)
            delta = tl.where(tail, delta * inv, delta)
            # If P overflowed, the rounded reciprocal is zero. Avoid 0 * inf.
            da = u * gate + tl.where(inv == 0.0, 0.0, delta)
            tl.store(out_ptr + off, da, mask=col < width)

        @triton.jit
        def _strict_adamw_kernel(  # noqa: ANN202, PLR0913, PLR0917
            p_ptrs_ptr,
            g_ptrs_ptr,
            m_ptrs_ptr,
            v_ptrs_ptr,
            tensor_numels_ptr,
            chunk_tensor_idx_ptr,
            chunk_offsets_ptr,
            wd_scale,
            one_minus_b1,
            b1_val,
            b2_val,
            one_minus_b2,
            sqrt_bc2,
            eps_val,
            step_size,
            use_wd: tl.constexpr,
            b1_small: tl.constexpr,
            block_size: tl.constexpr,
        ):
            pid = tl.program_id(0)
            t_idx = tl.load(chunk_tensor_idx_ptr + pid)
            t_off = tl.load(chunk_offsets_ptr + pid)
            t_numel = tl.load(tensor_numels_ptr + t_idx)
            p_base = tl.load(p_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
            g_base = tl.load(g_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
            m_base = tl.load(m_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
            v_base = tl.load(v_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
            offs = t_off + tl.arange(0, block_size)
            mask = offs < t_numel
            # Pointer-table loads hide alignment from Triton. A contiguous parameter
            # can still be an unaligned slice, so check all four addresses per CTA.
            addresses = p_base.to(tl.int64) | g_base.to(tl.int64) | m_base.to(tl.int64) | v_base.to(tl.int64)
            full = ((addresses & 15) == 0) & (t_off + block_size <= t_numel)
            if full:
                p = tl.load(tl.multiple_of(p_base + offs, 16))
                g = tl.load(tl.multiple_of(g_base + offs, 16))
                m = tl.load(tl.multiple_of(m_base + offs, 16))
                v = tl.load(tl.multiple_of(v_base + offs, 16))
            else:
                p = tl.load(p_base + offs, mask=mask, other=0.0)
                g = tl.load(g_base + offs, mask=mask, other=0.0)
                m = tl.load(m_base + offs, mask=mask, other=0.0)
                v = tl.load(v_base + offs, mask=mask, other=0.0)
            if use_wd:
                p *= wd_scale
            # Match PyTorch CUDA unfused `_multi_tensor_adam` (`lerp_`, `addcmul_`, `addcdiv_`),
            # which NVCC compiles with IEEE FMA (`max_m == 0.0`, `max_v == 0.0` bitwise exact).
            if b1_small:
                m = tl.fma(one_minus_b1, g - m, m)
            else:
                m = tl.fma(-b1_val, g - m, g)
            v = tl.fma(one_minus_b2, g * g, v * b2_val)
            denom = tl.div_rn(tl.sqrt_rn(v), sqrt_bc2) + eps_val
            p = tl.fma(step_size, tl.div_rn(m, denom), p)
            if full:
                tl.store(tl.multiple_of(p_base + offs, 16), p)
                tl.store(tl.multiple_of(m_base + offs, 16), m)
                tl.store(tl.multiple_of(v_base + offs, 16), v)
            else:
                tl.store(p_base + offs, p, mask=mask)
                tl.store(m_base + offs, m, mask=mask)
                tl.store(v_base + offs, v, mask=mask)

        @triton.jit
        def _alg_gap_weights_stats_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            d2_ptr,
            beta_ptr,
            alpha_ptr,
            d2_min_ptr,
            mean_d_ptr,
            mean_d2_ptr,
            seq_len,
            rows_per_head,
            n_heads,
            log2_power: tl.constexpr,
            mask_mode: tl.constexpr,
            compute_stats: tl.constexpr,
            block_n: tl.constexpr,
        ):
            row = tl.program_id(0)
            cols = tl.arange(0, block_n)
            in_bounds = cols < seq_len
            row_in_seq = row % seq_len
            if mask_mode == 1:
                valid = in_bounds & (cols <= row_in_seq)
            elif mask_mode == 2:
                valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
            else:
                valid = in_bounds
            row_off = row.to(tl.int64) * seq_len + cols
            d2_row = tl.load(d2_ptr + row_off, mask=in_bounds, other=0.0)
            d2_min = tl.min(tl.where(valid, d2_row, _POS_INF), axis=0)
            gap = tl.where(valid, tl.maximum(d2_row - d2_min, 0.0), 0.0)
            h_idx = (row // rows_per_head) % n_heads
            b = tl.load(beta_ptr + h_idx)
            inv_p = 1.0 / (1 << log2_power)
            u = 1.0 + (b * gap) * inv_p
            w = tl.div_rn(1.0, u)
            for _ in tl.static_range(log2_power):
                w *= w
            w = tl.where(valid, w, 0.0)
            z = tl.sum(w, axis=0)
            alpha = tl.div_rn(w, z)
            tl.store(alpha_ptr + row_off, alpha, mask=in_bounds)
            tl.store(d2_min_ptr + row, d2_min)
            if compute_stats:
                pos = valid & (d2_row > 1e-30)
                s_row = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_row, 1.0)), 0.0)
                tl.store(mean_d_ptr + row, tl.sum(alpha * s_row, axis=0))
                tl.store(mean_d2_ptr + row, tl.sum(alpha * d2_row, axis=0))

        @triton.jit
        def _alg_gap_weights_stats_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            d2_ptr,
            beta_ptr,
            alpha_ptr,
            d2_min_ptr,
            g_alpha_ptr,
            g_d2_min_ptr,
            g_mean_d_ptr,
            g_mean_d2_ptr,
            g_d2_ptr,
            row_g_beta_ptr,
            seq_len,
            rows_per_head,
            n_heads,
            log2_power: tl.constexpr,
            mask_mode: tl.constexpr,
            has_stats: tl.constexpr,
            has_g_min: tl.constexpr,
            block_n: tl.constexpr,
        ):
            row = tl.program_id(0)
            cols = tl.arange(0, block_n)
            in_bounds = cols < seq_len
            row_in_seq = row % seq_len
            if mask_mode == 1:
                valid = in_bounds & (cols <= row_in_seq)
            elif mask_mode == 2:
                valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
            else:
                valid = in_bounds
            row_off = row.to(tl.int64) * seq_len + cols
            d2_row = tl.load(d2_ptr + row_off, mask=in_bounds, other=0.0)
            alpha_row = tl.load(alpha_ptr + row_off, mask=in_bounds, other=0.0)
            ga_row = tl.load(g_alpha_ptr + row_off, mask=in_bounds, other=0.0)
            d2_min = tl.load(d2_min_ptr + row)
            h_idx = (row // rows_per_head) % n_heads
            b = tl.load(beta_ptr + h_idx)
            if has_stats:
                g_md = tl.load(g_mean_d_ptr + row)
                g_md2 = tl.load(g_mean_d2_ptr + row)
                pos = valid & (d2_row > 1e-30)
                s_row = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_row, 1.0)), 0.0)
                ga_eff = tl.where(valid, ga_row + g_md * s_row + g_md2 * d2_row, 0.0)
                inv_2s = tl.where(pos, tl.div_rn(0.5, tl.where(pos, s_row, 1.0)), 0.0)
                gd_direct = tl.where(valid, g_md2 * alpha_row + g_md * alpha_row * inv_2s, 0.0)
            else:
                ga_eff = tl.where(valid, ga_row, 0.0)
                gd_direct = tl.zeros((block_n,), dtype=tl.float32)
            c_row = tl.sum(ga_eff * alpha_row, axis=0)
            gap = tl.where(valid, tl.maximum(d2_row - d2_min, 0.0), 0.0)
            inv_p = 1.0 / (1 << log2_power)
            u = 1.0 + (b * gap) * inv_p
            q = tl.where(valid, tl.div_rn(alpha_row * (ga_eff - c_row), u), 0.0)
            tl.store(row_g_beta_ptr + row, -tl.sum(q * gap, axis=0))
            g_gap = tl.where(valid & (d2_row > d2_min), -b * q, 0.0)
            if has_g_min:
                g_min_in = tl.load(g_d2_min_ptr + row)
            else:
                g_min_in = tl.full((), 0.0, dtype=tl.float32)
            g_m_tot = g_min_in - tl.sum(g_gap, axis=0)
            is_min = valid & (d2_row == d2_min)
            k_min = tl.maximum(tl.sum(tl.where(is_min, 1.0, 0.0), axis=0), 1.0)
            g_d2 = gd_direct + g_gap + tl.where(is_min, tl.div_rn(g_m_tot, k_min), 0.0)
            tl.store(g_d2_ptr + row_off, g_d2, mask=in_bounds)

        @triton.jit
        def _vocab_alg_gap_nll_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            dot_ptr,
            p_sq_ptr,
            e_sq_ptr,
            denom_ptr,
            targets_ptr,
            gamma_ptr,
            nll_ptr,
            d2_min_ptr,
            z_out_ptr,
            k_min_ptr,
            vocab_size,
            norm_bias_lam,
            log2_power: tl.constexpr,
            block_v: tl.constexpr,
            use_norm_bias: tl.constexpr,
        ):
            row = tl.program_id(0)
            p_i = tl.load(p_sq_ptr + row)
            den = tl.load(denom_ptr)
            gam = tl.load(gamma_ptr)
            tgt = tl.load(targets_ptr + row)
            den_ok = tl.abs(den) > 1e-30
            safe_den = tl.where(den_ok, den, 1.0)
            row_base = row.to(tl.int64) * vocab_size

            d2_min = tl.full((), _POS_INF, dtype=tl.float32)
            for v_off in range(0, vocab_size, block_v):
                v_idx = v_off + tl.arange(0, block_v)
                v_mask = v_idx < vocab_size
                dot_v = tl.load(dot_ptr + row_base + v_idx, mask=v_mask, other=0.0)
                e_v = tl.load(e_sq_ptr + v_idx, mask=v_mask, other=0.0)
                dist = tl.maximum(p_i + e_v - 2.0 * dot_v, 0.0)
                d2 = tl.where(den_ok, tl.div_rn(dist, safe_den), 0.0)
                if use_norm_bias:
                    u2 = tl.where(den_ok, tl.div_rn(e_v, safe_den), 0.0)
                    d2 -= norm_bias_lam * u2
                tile_min = tl.min(tl.where(v_mask, d2, _POS_INF), axis=0)
                d2_min = tl.minimum(d2_min, tile_min)

            power = 1.0 * (1 << log2_power)
            scale = gam * (1.0 / (1 << log2_power))
            z_sum = tl.full((), 0.0, dtype=tl.float32)
            k_min = tl.full((), 0.0, dtype=tl.float32)
            tgt_x = tl.full((), 0.0, dtype=tl.float32)
            for v_off in range(0, vocab_size, block_v):
                v_idx = v_off + tl.arange(0, block_v)
                v_mask = v_idx < vocab_size
                dot_v = tl.load(dot_ptr + row_base + v_idx, mask=v_mask, other=0.0)
                e_v = tl.load(e_sq_ptr + v_idx, mask=v_mask, other=0.0)
                dist = tl.maximum(p_i + e_v - 2.0 * dot_v, 0.0)
                d2 = tl.where(den_ok, tl.div_rn(dist, safe_den), 0.0)
                if use_norm_bias:
                    u2 = tl.where(den_ok, tl.div_rn(e_v, safe_den), 0.0)
                    d2 -= norm_bias_lam * u2
                gap = tl.maximum(d2 - d2_min, 0.0)
                x = gap * scale
                w = tl.div_rn(1.0, 1.0 + x)
                for _ in tl.static_range(log2_power):
                    w *= w
                z_sum += tl.sum(tl.where(v_mask, w, 0.0), axis=0)
                k_min += tl.sum(tl.where(v_mask & (d2 == d2_min), 1.0, 0.0), axis=0)
                tgt_x += tl.sum(tl.where(v_mask & (v_idx == tgt), x, 0.0), axis=0)

            u_t = 1.0 + tgt_x
            u_diff = u_t - 1.0
            log1p_t = tl.where(
                u_t <= 1.0,
                tgt_x,
                tl.log(u_t) * tl.div_rn(tgt_x, tl.where(u_t <= 1.0, 1.0, u_diff)),
            )
            tgt_valid = (tgt >= 0) & (tgt < vocab_size)
            zero_f32 = tl.full((), 0.0, dtype=tl.float32)
            nan_f32 = tl.div_rn(zero_f32, zero_f32)
            nll_val = tl.where(tgt_valid, power * log1p_t + tl.log(tl.maximum(z_sum, 1.0)), nan_f32)
            tl.store(nll_ptr + row, nll_val)
            tl.store(d2_min_ptr + row, d2_min)
            tl.store(z_out_ptr + row, z_sum)
            tl.store(k_min_ptr + row, k_min)

        @triton.jit
        def _vocab_alg_gap_nll_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            dot_ptr,
            p_sq_ptr,
            e_sq_ptr,
            denom_ptr,
            targets_ptr,
            gamma_ptr,
            d2_min_ptr,
            z_out_ptr,
            k_min_ptr,
            g_out_ptr,
            g_dot_ptr,
            g_e_mat_ptr,
            g_p_sq_ptr,
            row_g_denom_ptr,
            row_g_gamma_ptr,
            n_rows_f,
            vocab_size,
            norm_bias_lam,
            log2_power: tl.constexpr,
            block_v: tl.constexpr,
            use_norm_bias: tl.constexpr,
        ):
            row = tl.program_id(0)
            p_i = tl.load(p_sq_ptr + row)
            den = tl.load(denom_ptr)
            gam = tl.load(gamma_ptr)
            tgt = tl.load(targets_ptr + row)
            d2_min = tl.load(d2_min_ptr + row)
            z_raw = tl.load(z_out_ptr + row)
            k_min = tl.load(k_min_ptr + row)
            c_row = tl.div_rn(tl.load(g_out_ptr), n_rows_f)
            den_ok = tl.abs(den) > 1e-30
            safe_den = tl.where(den_ok, den, 1.0)
            power = 1.0 * (1 << log2_power)
            inv_p = 1.0 / (1 << log2_power)
            scale = gam * inv_p
            z_ge1 = z_raw >= 1.0
            inv_zc = tl.div_rn(1.0, tl.maximum(z_raw, 1.0))
            row_base = row.to(tl.int64) * vocab_size

            s_gap = tl.full((), 0.0, dtype=tl.float32)
            r_gam = tl.full((), 0.0, dtype=tl.float32)
            for v_off in range(0, vocab_size, block_v):
                v_idx = v_off + tl.arange(0, block_v)
                v_mask = v_idx < vocab_size
                dot_v = tl.load(dot_ptr + row_base + v_idx, mask=v_mask, other=0.0)
                e_v = tl.load(e_sq_ptr + v_idx, mask=v_mask, other=0.0)
                dist = tl.maximum(p_i + e_v - 2.0 * dot_v, 0.0)
                d2 = tl.where(den_ok, tl.div_rn(dist, safe_den), 0.0)
                if use_norm_bias:
                    u2 = tl.where(den_ok, tl.div_rn(e_v, safe_den), 0.0)
                    d2 -= norm_bias_lam * u2
                gap = tl.maximum(d2 - d2_min, 0.0)
                inv = tl.div_rn(1.0, 1.0 + gap * scale)
                w = inv
                for _ in tl.static_range(log2_power):
                    w *= w
                g_x = (
                    c_row
                    * power
                    * inv
                    * (tl.where(v_idx == tgt, 1.0, 0.0) - tl.where(z_ge1, w * inv_zc, 0.0))
                )
                g_gap = tl.where(v_mask & (d2 > d2_min), g_x * scale, 0.0)
                s_gap += tl.sum(g_gap, axis=0)
                r_gam += tl.sum(tl.where(v_mask, g_x * gap * inv_p, 0.0), axis=0)

            tie_term = tl.div_rn(s_gap, tl.maximum(k_min, 1.0))
            r_psq = tl.full((), 0.0, dtype=tl.float32)
            r_den = tl.full((), 0.0, dtype=tl.float32)
            for v_off in range(0, vocab_size, block_v):
                v_idx = v_off + tl.arange(0, block_v)
                v_mask = v_idx < vocab_size
                dot_v = tl.load(dot_ptr + row_base + v_idx, mask=v_mask, other=0.0)
                e_v = tl.load(e_sq_ptr + v_idx, mask=v_mask, other=0.0)
                raw = p_i + e_v - 2.0 * dot_v
                dist = tl.maximum(raw, 0.0)
                d2 = tl.where(den_ok, tl.div_rn(dist, safe_den), 0.0)
                if use_norm_bias:
                    u2 = tl.where(den_ok, tl.div_rn(e_v, safe_den), 0.0)
                    d2 -= norm_bias_lam * u2
                gap = tl.maximum(d2 - d2_min, 0.0)
                inv = tl.div_rn(1.0, 1.0 + gap * scale)
                w = inv
                for _ in tl.static_range(log2_power):
                    w *= w
                g_x = (
                    c_row
                    * power
                    * inv
                    * (tl.where(v_idx == tgt, 1.0, 0.0) - tl.where(z_ge1, w * inv_zc, 0.0))
                )
                g_gap = tl.where(v_mask & (d2 > d2_min), g_x * scale, 0.0)
                g_d = g_gap - tl.where(v_mask & (d2 == d2_min), tie_term, 0.0)
                g_dist = tl.where(den_ok, tl.div_rn(g_d, safe_den), 0.0)
                r_den -= tl.sum(tl.where(v_mask & den_ok, g_d * tl.div_rn(d2, safe_den), 0.0), axis=0)
                g_raw = tl.where(v_mask & (raw > 0.0), g_dist, 0.0)
                tgt_valid = (tgt >= 0) & (tgt < vocab_size)
                zero_f32 = tl.full((), 0.0, dtype=tl.float32)
                nan_f32 = tl.div_rn(zero_f32, zero_f32)
                g_dot_v = tl.where(tgt_valid, -2.0 * g_raw, nan_f32)
                tl.store(g_dot_ptr + row_base + v_idx, g_dot_v, mask=v_mask)
                if use_norm_bias:
                    g_e_v = tl.where(tgt_valid, g_raw - norm_bias_lam * g_dist, nan_f32)
                    tl.store(g_e_mat_ptr + row_base + v_idx, g_e_v, mask=v_mask)
                r_psq += tl.sum(g_raw, axis=0)

            tgt_valid_row = (tgt >= 0) & (tgt < vocab_size)
            zero_row = tl.full((), 0.0, dtype=tl.float32)
            nan_row = tl.div_rn(zero_row, zero_row)
            tl.store(g_p_sq_ptr + row, tl.where(tgt_valid_row, r_psq, nan_row))
            tl.store(row_g_denom_ptr + row, tl.where(tgt_valid_row, r_den, nan_row))
            tl.store(row_g_gamma_ptr + row, tl.where(tgt_valid_row, r_gam, nan_row))

        @triton.jit
        def _exact_pairwise_dist_sq_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0917
            q_ptr,
            k_ptr,
            out_ptr,
            l_q,
            l_k,
            d_dim: tl.constexpr,
            causal: tl.constexpr,
            bm: tl.constexpr,
            bn: tl.constexpr,
        ):
            """Spill-free 2D register-tiled cancellation-free `sum_d (q_id - k_jd)^2`."""
            m_blk = tl.program_id(0)
            n_blk = tl.program_id(1)
            b_idx = tl.program_id(2).to(tl.int64)
            m_idx = m_blk * bm + tl.arange(0, bm)
            n_idx = n_blk * bn + tl.arange(0, bn)
            m_mask = m_idx < l_q
            n_mask = n_idx < l_k
            q_base = q_ptr + b_idx * l_q * d_dim
            k_base = k_ptr + b_idx * l_k * d_dim
            acc = tl.zeros((bm, bn), dtype=tl.float32)
            # A causal tile entirely above the diagonal still writes defined zeros.
            stop = d_dim
            if causal:
                stop = tl.where(n_blk * bn >= (m_blk + 1) * bm, 0, d_dim)
            if d_dim % 4 == 0:
                # Coalesce consecutive features, then undo split's even/odd
                # interleave. Reduce in original order without reassociation.
                for d in range(0, stop, 4):
                    cols = d + tl.arange(0, 4)
                    qv = tl.load(
                        q_base + m_idx[:, None] * d_dim + cols[None, :], mask=m_mask[:, None], other=0.0
                    )
                    kv = tl.load(
                        k_base + n_idx[:, None] * d_dim + cols[None, :], mask=n_mask[:, None], other=0.0
                    )
                    q02, q13 = tl.split(tl.reshape(qv, (bm, 2, 2)))
                    k02, k13 = tl.split(tl.reshape(kv, (bn, 2, 2)))
                    q0, q2 = tl.split(q02)
                    q1, q3 = tl.split(q13)
                    k0, k2 = tl.split(k02)
                    k1, k3 = tl.split(k13)
                    qs = (q0, q1, q2, q3)
                    ks = (k0, k1, k2, k3)
                    for i in tl.static_range(4):
                        diff = qs[i][:, None] - ks[i][None, :]
                        acc += diff * diff
            else:
                for d in range(stop):
                    qv = tl.load(q_base + m_idx * d_dim + d, mask=m_mask, other=0.0)
                    kv = tl.load(k_base + n_idx * d_dim + d, mask=n_mask, other=0.0)
                    diff = qv[:, None] - kv[None, :]
                    acc += diff * diff
            if causal:
                acc = tl.where(m_idx[:, None] >= n_idx[None, :], acc, 0.0)
            out_base = out_ptr + b_idx * l_q * l_k
            tl.store(
                out_base + m_idx[:, None] * l_k + n_idx[None, :],
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
            )

        @triton.jit
        def _exact_pairwise_dist_sq_bwd_one_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            tgt_ptr,
            src_ptr,
            w_ptr,
            out_ptr,
            l_tgt,
            l_src,
            w_batch_stride,
            w_src_stride,
            w_tgt_stride,
            d_dim: tl.constexpr,
            causal: tl.constexpr,
            query_grad: tl.constexpr,
            bm: tl.constexpr,
            bd: tl.constexpr,
        ):
            """Deterministic spill-free direct difference-reduction backward `2 * sum_s w[s,i]*(tgt[i]-src[s])`."""
            m_blk = tl.program_id(0)
            d_blk = tl.program_id(1)
            b_idx = tl.program_id(2).to(tl.int64)
            zero64 = tl.full((), 0, dtype=tl.int64)
            l_tgt_64 = zero64 + l_tgt
            l_src_64 = zero64 + l_src
            d_dim_64 = zero64 + d_dim
            tgt_idx = m_blk * bm + tl.arange(0, bm)
            d_idx = d_blk * bd + tl.arange(0, bd)
            tgt_mask = tgt_idx < l_tgt
            d_mask = d_idx < d_dim
            tgt_idx_64 = tgt_idx.to(tl.int64)
            d_idx_64 = d_idx.to(tl.int64)
            tgt_base = tgt_ptr + b_idx * l_tgt_64 * d_dim_64
            src_base = src_ptr + b_idx * l_src_64 * d_dim_64
            w_base = w_ptr + b_idx * w_batch_stride + tgt_idx_64 * w_tgt_stride
            out_base = out_ptr + b_idx * l_tgt_64 * d_dim_64
            tgt_tile = tl.load(
                tgt_base + tgt_idx_64[:, None] * d_dim_64 + d_idx_64[None, :],
                mask=tgt_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            acc = tl.zeros((bm, bd), dtype=tl.float32)
            comp = tl.zeros((bm, bd), dtype=tl.float32)
            # For dQ only keys up to the last query can contribute. For dK
            # start at the first key. Keep increasing source order in both cases.
            start = 0
            stop = l_src
            if causal:
                if query_grad:
                    stop = tl.minimum(stop, (m_blk + 1) * bm)
                else:
                    start = m_blk * bm
            for s in range(start, stop):
                s_64 = zero64 + s
                valid = tgt_mask
                if causal:
                    if query_grad:
                        valid = valid & (tgt_idx >= s)
                    else:
                        valid = valid & (tgt_idx <= s)
                w_vec = tl.load(w_base + s_64 * w_src_stride, mask=valid, other=0.0)
                src_vec = tl.load(src_base + s_64 * d_dim_64 + d_idx_64, mask=d_mask, other=0.0)
                # Pure IEEE-754 FP32 TwoDiff + TwoProd (tl.fma) + Neumaier compensated sum:
                # eliminates catastrophic cancellation & long-sum drift without FP64 or atomics.
                s_row = src_vec[None, :]
                diff_hi = tgt_tile - s_row
                v_diff = diff_hi - tgt_tile
                diff_lo = (tgt_tile - (diff_hi - v_diff)) - (s_row + v_diff)
                w_col = w_vec[:, None]
                prod_hi = w_col * diff_hi
                prod_lo = tl.fma(w_col, diff_hi, -prod_hi) + w_col * diff_lo
                t = acc + prod_hi
                c_step = tl.where(
                    tl.abs(acc) >= tl.abs(prod_hi),
                    (acc - t) + prod_hi,
                    (prod_hi - t) + acc,
                )
                comp += c_step + prod_lo
                acc = t
            tl.store(
                out_base + tgt_idx_64[:, None] * d_dim_64 + d_idx_64[None, :],
                2.0 * (acc + comp),
                mask=tgt_mask[:, None] & d_mask[None, :],
            )

        @triton.jit
        def _affine_overwrite_weights_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0917
            d2_ptr,
            beta_ptr,
            tau_ptr,
            w_ptr,
            suf_ptr,
            seq_len,
            rows_per_head,
            n_heads,
        ):
            """CUDA-Graph-safe exact affine-overwrite weights (zero `cumprod`, zero sync)."""
            row = tl.program_id(0)
            row_in_seq = row % seq_len
            if row_in_seq == 0:
                return
            h_idx = (row // rows_per_head) % n_heads
            b = tl.load(beta_ptr + h_idx)
            tau = tl.load(tau_ptr)
            row_off = row.to(tl.int64) * seq_len
            suf = tl.full((), 1.0, dtype=tl.float32)
            for rev in range(row_in_seq):
                j = row_in_seq - 1 - rev
                d_val = tl.load(d2_ptr + row_off + j)
                z = b * (tau - d_val)
                r = tl.sqrt_rn(1.0 + z * z)
                sig = 0.5 * (1.0 + tl.div_rn(z, r))
                m_val = tl.minimum(sig, _AFFINE_MAX_M)
                tl.store(suf_ptr + row_off + j, suf)
                tl.store(w_ptr + row_off + j, m_val * suf)
                suf *= 1.0 - m_val

        @triton.jit
        def _affine_overwrite_weights_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            d2_ptr,
            beta_ptr,
            tau_ptr,
            w_ptr,
            suf_ptr,
            gw_ptr,
            gd2_ptr,
            row_g_beta_ptr,
            row_g_tau_ptr,
            seq_len,
            rows_per_head,
            n_heads,
        ):
            """CUDA-Graph-safe analytic backward for affine-overwrite weights (zero `cumprod`)."""
            row = tl.program_id(0)
            row_in_seq = row % seq_len
            if row_in_seq == 0:
                tl.store(row_g_beta_ptr + row, 0.0)
                tl.store(row_g_tau_ptr + row, 0.0)
                return
            h_idx = (row // rows_per_head) % n_heads
            b = tl.load(beta_ptr + h_idx)
            tau = tl.load(tau_ptr)
            row_off = row.to(tl.int64) * seq_len
            acc = tl.full((), 0.0, dtype=tl.float32)
            r_beta = tl.full((), 0.0, dtype=tl.float32)
            r_tau = tl.full((), 0.0, dtype=tl.float32)
            for k in range(row_in_seq):
                d_val = tl.load(d2_ptr + row_off + k)
                w_k = tl.load(w_ptr + row_off + k)
                suf_k = tl.load(suf_ptr + row_off + k)
                gw_k = tl.load(gw_ptr + row_off + k)
                diff = tau - d_val
                z = b * diff
                z2p1 = 1.0 + z * z
                r = tl.sqrt_rn(z2p1)
                sig = 0.5 * (1.0 + tl.div_rn(z, r))
                m_val = tl.minimum(sig, _AFFINE_MAX_M)
                g_m = gw_k * suf_k - tl.div_rn(acc, 1.0 - m_val)
                acc += gw_k * w_k
                g_sig = tl.where(sig < _AFFINE_MAX_M, g_m, 0.0)
                g_z = g_sig * tl.div_rn(0.5, r * z2p1)
                tl.store(gd2_ptr + row_off + k, -b * g_z)
                r_beta += diff * g_z
                r_tau += b * g_z
            tl.store(row_g_beta_ptr + row, r_beta)
            tl.store(row_g_tau_ptr + row, r_tau)


def _f32_scalar(val: float) -> float:  # pragma: no cover
    """Round a Python float to exact IEEE-754 float32 value matching ATen scalar casts."""
    return ctypes.c_float(val).value


def launch_strict_adamw(  # noqa: PLR0913 # pragma: no cover
    tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    total_chunks: int,
    scalars: tuple[float, float, float, float, float, float, float, float],
    *,
    use_wd: bool,
    b1_small: bool,
    block_size: int = ADAMW_BLOCK_SIZE,
) -> None:
    """Launch strict IEEE-754 multi-tensor Triton AdamW matching PyTorch unfused `_multi_tensor_adam`."""
    f32_s = tuple(_f32_scalar(v) for v in scalars)
    with torch.cuda.device(tables[0].device):
        _ = _strict_adamw_kernel[(total_chunks,)](
            *tables,
            *f32_s,
            use_wd=int(use_wd),
            b1_small=int(b1_small),
            block_size=block_size,
            enable_fp_fusion=False,
        )


def launch_alg_gap_weights_stats_fwd(  # noqa: PLR0913 # pragma: no cover
    d2_2d: Tensor,
    beta_1d: Tensor,
    *,
    rows_per_head: int,
    log2_power: int,
    mask_mode: int,
    compute_stats: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Launch fused algebraic gap weights (+ optional `mean_d, mean_d2`) forward kernel."""
    n_rows, seq_len = d2_2d.shape
    n_heads = int(beta_1d.shape[0])
    block_n = max(32, int(triton.next_power_of_2(seq_len)))
    alpha = torch.empty_like(d2_2d)
    d2_min = torch.empty((n_rows,), device=d2_2d.device, dtype=d2_2d.dtype)
    mean_d = (
        torch.empty((n_rows,), device=d2_2d.device, dtype=d2_2d.dtype)
        if compute_stats
        else torch.empty((0,), device=d2_2d.device, dtype=d2_2d.dtype)
    )
    mean_d2 = (
        torch.empty((n_rows,), device=d2_2d.device, dtype=d2_2d.dtype)
        if compute_stats
        else torch.empty((0,), device=d2_2d.device, dtype=d2_2d.dtype)
    )
    _ = _alg_gap_weights_stats_fwd_kernel[(n_rows,)](
        d2_2d,
        beta_1d,
        alpha,
        d2_min,
        mean_d,
        mean_d2,
        seq_len,
        rows_per_head,
        n_heads,
        log2_power=log2_power,
        mask_mode=mask_mode,
        compute_stats=int(compute_stats),
        block_n=block_n,
    )
    return alpha, d2_min, mean_d, mean_d2


def launch_alg_gap_weights_stats_bwd(  # noqa: PLR0914 # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor],
    grads: tuple[Tensor, Tensor | None, Tensor | None, Tensor | None],
    meta: tuple[int, int, int, bool],
) -> tuple[Tensor, Tensor]:
    """Launch fused algebraic gap weights (+ stats) analytic backward kernel."""
    d2_2d, beta_1d, alpha_2d, d2_min_1d = saved
    g_alpha, g_d2_min, g_mean_d, g_mean_d2 = grads
    rows_per_head, log2_power, mask_mode, compute_stats = meta
    n_rows, seq_len = d2_2d.shape
    n_heads = int(beta_1d.shape[0])
    block_n = max(32, int(triton.next_power_of_2(seq_len)))
    g_d2 = torch.empty_like(d2_2d)
    row_g_beta = torch.empty((n_rows,), device=d2_2d.device, dtype=d2_2d.dtype)
    dummy = d2_min_1d
    has_g_min = g_d2_min is not None
    has_stats = compute_stats and (g_mean_d is not None or g_mean_d2 is not None)
    g_md_buf = (
        g_mean_d.contiguous()
        if g_mean_d is not None
        else (torch.zeros_like(d2_min_1d) if has_stats else dummy)
    )
    g_md2_buf = (
        g_mean_d2.contiguous()
        if g_mean_d2 is not None
        else (torch.zeros_like(d2_min_1d) if has_stats else dummy)
    )
    _ = _alg_gap_weights_stats_bwd_kernel[(n_rows,)](
        d2_2d,
        beta_1d,
        alpha_2d,
        d2_min_1d,
        g_alpha.contiguous(),
        g_d2_min.contiguous() if g_d2_min is not None else dummy,
        g_md_buf,
        g_md2_buf,
        g_d2,
        row_g_beta,
        seq_len,
        rows_per_head,
        n_heads,
        log2_power=log2_power,
        mask_mode=mask_mode,
        has_stats=int(has_stats),
        has_g_min=int(has_g_min),
        block_n=block_n,
    )
    g_beta = row_g_beta.view(-1, n_heads, rows_per_head).sum(dim=(0, 2))
    return g_d2, g_beta


def launch_vocab_alg_gap_nll_fwd(  # noqa: PLR0914 # pragma: no cover
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
    norm_bias_lambda: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Launch fused vocabulary squared-distance + algebraic-gap NLL forward kernel."""
    dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d = inputs
    n_rows, vocab_size = dot_2d.shape
    dev = dot_2d.device
    dt = dot_2d.dtype
    nll = torch.empty((n_rows,), device=dev, dtype=dt)
    d2_min = torch.empty((n_rows,), device=dev, dtype=dt)
    z_out = torch.empty((n_rows,), device=dev, dtype=dt)
    k_min = torch.empty((n_rows,), device=dev, dtype=dt)
    use_nb = abs(norm_bias_lambda) > 0.0
    _ = _vocab_alg_gap_nll_fwd_kernel[(n_rows,)](
        dot_2d,
        p_sq_1d,
        e_sq_1d,
        denom_0d,
        targets_1d,
        gamma_0d,
        nll,
        d2_min,
        z_out,
        k_min,
        vocab_size,
        _f32_scalar(norm_bias_lambda),
        log2_power=log2_power,
        block_v=1024,
        use_norm_bias=int(use_nb),
    )
    return nll.mean(), d2_min, z_out, k_min


def launch_vocab_alg_gap_nll_bwd(  # noqa: PLR0914 # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    g_out: Tensor,
    *,
    log2_power: int,
    norm_bias_lambda: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch fused vocabulary squared-distance + algebraic-gap NLL analytic backward kernel."""
    dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, d2_min, z_out, k_min = saved
    n_rows, vocab_size = dot_2d.shape
    dev = dot_2d.device
    dt = dot_2d.dtype
    use_nb = abs(norm_bias_lambda) > 0.0
    g_dot = torch.empty_like(dot_2d)
    g_e_mat = torch.empty_like(dot_2d) if use_nb else g_dot
    g_p_sq = torch.empty_like(p_sq_1d)
    row_g_denom = torch.empty((n_rows,), device=dev, dtype=dt)
    row_g_gamma = torch.empty((n_rows,), device=dev, dtype=dt)
    _ = _vocab_alg_gap_nll_bwd_kernel[(n_rows,)](
        dot_2d,
        p_sq_1d,
        e_sq_1d,
        denom_0d,
        targets_1d,
        gamma_0d,
        d2_min,
        z_out,
        k_min,
        g_out.reshape(()).contiguous(),
        g_dot,
        g_e_mat,
        g_p_sq,
        row_g_denom,
        row_g_gamma,
        _f32_scalar(float(n_rows)),
        vocab_size,
        _f32_scalar(norm_bias_lambda),
        log2_power=log2_power,
        block_v=1024,
        use_norm_bias=int(use_nb),
    )
    g_e_sq = g_e_mat.sum(dim=0) if use_nb else (-0.5) * g_dot.sum(dim=0)
    return g_dot, g_p_sq, g_e_sq, row_g_denom.sum(), row_g_gamma.sum()


def launch_rational_swiglu_packed(
    ab: Tensor, grad: Tensor | None = None, *, bf16_output: bool = False
) -> Tensor:  # pragma: no cover
    """Round only the final store when feeding a BF16 GEMM operand."""
    width = ab.shape[-1] // 2
    block = min(512, triton.next_power_of_2(width))
    grid = (ab.numel() // (2 * width) * triton.cdiv(width, block),)
    dtype = torch.bfloat16 if bf16_output else ab.dtype
    if grad is None:
        out = ab.new_empty((*ab.shape[:-1], width), dtype=dtype)
        _ = _rational_swiglu_packed_fwd_kernel[grid](ab, out, width, block, enable_fp_fusion=False)
    else:
        out = torch.empty_like(ab, dtype=dtype)
        _ = _rational_swiglu_packed_bwd_kernel[grid](
            ab, grad.contiguous(), out, width, block, enable_fp_fusion=False
        )
    return out


def launch_exact_pairwise_dist_sq_fwd(  # pragma: no cover
    q_3d: Tensor, k_3d: Tensor, *, causal: bool = False
) -> Tensor:
    """Launch spill-free 2D `sum_d (q_id - k_jd)^2` forward kernel on `(B, L_q, D)` & `(B, L_k, D)`."""
    bsz, l_q, d_dim = q_3d.shape
    l_k = int(k_3d.shape[1])
    out = torch.empty((bsz, l_q, l_k), device=q_3d.device, dtype=q_3d.dtype)
    bm, bn = 32, 32
    grid = (int(triton.cdiv(l_q, bm)), int(triton.cdiv(l_k, bn)), bsz)
    _ = _exact_pairwise_dist_sq_fwd_kernel[grid](
        q_3d, k_3d, out, l_q, l_k, d_dim, causal, bm=bm, bn=bn, enable_fp_fusion=False
    )
    return out


def launch_exact_pairwise_dist_sq_bwd(  # pragma: no cover
    q_3d: Tensor,
    k_3d: Tensor,
    grad_out_3d: Tensor,
    *,
    causal: bool = False,
) -> tuple[Tensor, Tensor]:
    """Launch deterministic direct difference-reduction Triton backward for `exact_pairwise_dist_sq`."""
    bsz, l_q, d_dim = q_3d.shape
    l_k = int(k_3d.shape[1])
    bm, bd = (32, 32) if d_dim <= 32 else (16, 64)
    # 92 features occupy three 32-wide tiles instead of two 64-wide
    # tiles. Halve the warps as well to keep eight accumulators per thread.
    warps = 4
    if d_dim == 92:
        bd, warps = 32, 2
    g_q = torch.empty_like(q_3d)
    g_k = torch.empty_like(k_3d)
    batch_stride, q_stride, k_stride = grad_out_3d.stride()
    grid_q = (int(triton.cdiv(l_q, bm)), int(triton.cdiv(d_dim, bd)), bsz)
    grid_k = (int(triton.cdiv(l_k, bm)), int(triton.cdiv(d_dim, bd)), bsz)
    _ = _exact_pairwise_dist_sq_bwd_one_kernel[grid_q](
        q_3d, k_3d, grad_out_3d, g_q, l_q, l_k, batch_stride, k_stride, q_stride,
        d_dim, causal, True, bm=bm, bd=bd, num_warps=warps, enable_fp_fusion=False,
    )
    _ = _exact_pairwise_dist_sq_bwd_one_kernel[grid_k](
        k_3d, q_3d, grad_out_3d, g_k, l_k, l_q, batch_stride, q_stride, k_stride,
        d_dim, causal, False, bm=bm, bd=bd, num_warps=warps, enable_fp_fusion=False,
    )
    return g_q, g_k


def launch_affine_overwrite_weights_fwd(  # pragma: no cover
    d2_2d: Tensor,
    beta_1d: Tensor,
    tau_0d: Tensor,
    *,
    rows_per_head: int,
) -> tuple[Tensor, Tensor]:
    """Launch CUDA-Graph-safe exact affine-overwrite weights forward kernel."""
    n_rows, seq_len = d2_2d.shape
    n_heads = int(beta_1d.shape[0])
    w_out = torch.zeros_like(d2_2d)
    suf_out = torch.ones_like(d2_2d)
    _ = _affine_overwrite_weights_fwd_kernel[(n_rows,)](
        d2_2d, beta_1d, tau_0d, w_out, suf_out, seq_len, rows_per_head, n_heads
    )
    return w_out, suf_out


def launch_affine_overwrite_weights_bwd(  # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    g_w_2d: Tensor,
    *,
    rows_per_head: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Launch CUDA-Graph-safe exact affine-overwrite weights analytic backward kernel."""
    d2_2d, beta_1d, tau_0d, w_2d, suf_2d = saved
    n_rows, seq_len = d2_2d.shape
    n_heads = int(beta_1d.shape[0])
    dev = d2_2d.device
    dt = d2_2d.dtype
    g_d2 = torch.zeros_like(d2_2d)
    row_g_beta = torch.empty((n_rows,), device=dev, dtype=dt)
    row_g_tau = torch.empty((n_rows,), device=dev, dtype=dt)
    _ = _affine_overwrite_weights_bwd_kernel[(n_rows,)](
        d2_2d,
        beta_1d,
        tau_0d,
        w_2d,
        suf_2d,
        g_w_2d.contiguous(),
        g_d2,
        row_g_beta,
        row_g_tau,
        seq_len,
        rows_per_head,
        n_heads,
    )
    g_beta = row_g_beta.view(-1, n_heads, rows_per_head).sum(dim=(0, 2))
    return g_d2, g_beta, row_g_tau.sum()


def triton_available() -> bool:
    """Return whether Triton GPU kernels are available in this runtime."""
    return TRITON_AVAILABLE


def audit_triton_ast_for_transcendentals(tree: ast.AST) -> tuple[str, ...]:
    """Return sorted prohibited `tl.<op>` calls found in AST node `tree`."""
    found: set[str] = set()
    for sub in ast.walk(tree):
        if (
            isinstance(sub, ast.Attribute)
            and isinstance(sub.value, ast.Name)
            and sub.value.id == "tl"
            and sub.attr in _PROHIBITED_TRITON_OPS
        ):
            found.add(f"tl.{sub.attr}")
    return tuple(sorted(found))


def audit_triton_kernel_sources() -> dict[str, tuple[str, ...]]:
    """Audit AST of all pure-forward Triton kernels for prohibited transcendental calls."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in PURE_FORWARD_TRITON_KERNEL_NAMES
    }
    violations: dict[str, tuple[str, ...]] = {}
    for name in PURE_FORWARD_TRITON_KERNEL_NAMES:
        fn_node = funcs.get(name)
        if fn_node is None:  # pragma: no cover
            violations[name] = ("missing_kernel_definition",)
            continue
        violations[name] = audit_triton_ast_for_transcendentals(fn_node)
    return violations
