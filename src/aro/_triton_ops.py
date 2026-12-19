"""Reference and fast Hopper Triton CUDA kernels for ARO training and inference.

Imported lazily by `aro.kernels` only when CUDA + Triton are installed so CPU-only
environments (including local unit tests and typechecking) have zero Triton dependency.
"""

# Triton's `@triton.jit` AST compiler evaluates parameter annotations as runtime globals and
# rejects non-`tl.constexpr` annotations; all Python launchers below are strictly typed by basedpyright.
# ruff: noqa: ANN001

from __future__ import annotations

import ast
import ctypes
import os
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import torch

ADAMW_BLOCK_SIZE = 512

FAST_HOPPER: ContextVar[bool] = ContextVar("aro_fast_hopper", default=False)
PURE_FORWARD_TRITON_KERNEL_NAMES: tuple[str, ...] = (
    "_segment_combine",
    "_segment_scan_kernel",
    "_readout_mm_kernel",
    "_readout_mm_pack_kernel",
    "_readout_mm_bf16_kernel",
    "_rational_horner",
    "_rational_swiglu_packed_fwd_kernel",
    "_alg_gap_weights_stats_fwd_kernel",
    "_alg_gap_weights_stats_tiled_fwd_kernel",
    "_causal_prefix_mean_d2_fwd_kernel",
    "_geom_channel_inputs",
    "_geom_equiv_block_fwd_kernel",
    "_direct_dist_sq_tile",
    "_hopper_query_stop",
    "_hopper_pad_row",
    "_hopper_gram_kernel",
    "_hopper_apply_kernel",
    "_hopper_rows_kernel",
    "_hopper_row",
    "_hopper_dot_acc",
    "_flash_norms_kernel",
    "_attention_dot",
    "_scalar_distance_tile",
    "_flash_alg_attn_fwd_kernel",
    "_exact_pairwise_dist_sq_fwd_kernel",
    "_affine_overwrite_weights_fwd_kernel",
)
LOSS_ONLY_TRITON_KERNEL_NAMES: tuple[str, ...] = ("_vocab_alg_gap_nll_fwd_kernel",)
_PROHIBITED_TRITON_OPS: frozenset[str] = frozenset(
    {"exp", "exp2", "log", "log2", "sin", "cos", "sigmoid", "tanh", "erf"}
)

if TYPE_CHECKING:  # noqa: PLR1702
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
    _hopper_muon_pack_kernel: _TritonLauncher
    _strict_adamw_kernel: _TritonLauncher
    _alg_gap_weights_stats_fwd_kernel: _TritonLauncher
    _alg_gap_weights_stats_bwd_kernel: _TritonLauncher
    _alg_gap_weights_stats_tiled_fwd_kernel: _TritonLauncher
    _alg_gap_weights_stats_tiled_bwd_kernel: _TritonLauncher
    _causal_prefix_mean_d2_fwd_kernel: _TritonLauncher
    _causal_prefix_mean_d2_bwd_kernel: _TritonLauncher
    _geom_equiv_block_fwd_kernel: _TritonLauncher
    _geom_equiv_block_bwd_kernel: _TritonLauncher
    _hopper_rows_column_sum_kernel: _TritonLauncher
    _hopper_gram_kernel: _TritonLauncher
    _hopper_apply_kernel: _TritonLauncher
    _segment_scan_kernel: _TritonLauncher
    _readout_mm_kernel: _TritonLauncher
    _readout_mm_pack_kernel: _TritonLauncher
    _readout_mm_bf16_kernel: _TritonLauncher
    _hopper_rows_kernel: _TritonLauncher
    _hopper_bipolar_kernel: _TritonLauncher
    _flash_norms_kernel: _TritonLauncher
    _flash_row_dot_kernel: _TritonLauncher
    _flash_alg_attn_fwd_kernel: _TritonLauncher
    _flash_alg_attn_bwd_q_kernel: _TritonLauncher
    _flash_alg_attn_bwd_kv_kernel: _TritonLauncher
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
        _EMULATE_BF16 = tl.constexpr(os.environ.get("TRITON_INTERPRET") == "1")
        _POS_INF = tl.constexpr(float("inf"))
        _AFFINE_MAX_M = tl.constexpr(1.0 - 1e-5)

        @triton.jit
        def _segment_combine(a, i, b, j):  # noqa: ANN202
            # Monotone segment labels make this associative in either direction.
            return tl.where(i == j, a + b, b), j

        @triton.jit
        def _segment_scan_kernel(  # noqa: ANN202, PLR0913, PLR0917
            x, starts, out, width, length: tl.constexpr, block: tl.constexpr, reverse: tl.constexpr,
        ):
            row = tl.program_id(0)
            k = tl.arange(0, block)
            j = length - 1 - k if reverse else k
            label = tl.load(starts + row // width * length + j, k < length, -1).to(tl.int32)
            off = row * length + j
            value = tl.load(x + off, k < length, 0.0)
            total, _ = tl.associative_scan((value, label), 0, _segment_combine)
            tl.store(out + off, total, k < length)

        @triton.jit
        def _readout_mm_kernel(  # noqa: ANN202, PLR0913, PLR0917
            a, b, out, m, n, k, trans_a: tl.constexpr, trans_b: tl.constexpr,
            accumulate: tl.constexpr, precision: tl.constexpr,
        ):
            # Keep FP32 masters. TF32x3 includes both first-order residual products.
            i = tl.program_id(0) * 64 + tl.arange(0, 64)
            j = tl.program_id(1) * 64 + tl.arange(0, 64)
            acc = tl.zeros((64, 64), tl.float32)
            for start in range(0, k, 32):
                d = start + tl.arange(0, 32)
                ai = d[None, :] * m + i[:, None] if trans_a else i[:, None] * k + d[None, :]
                bj = j[None, :] * k + d[:, None] if trans_b else d[:, None] * n + j[None, :]
                left = tl.load(a + ai, (i[:, None] < m) & (d[None, :] < k), 0.0)
                right = tl.load(b + bj, (j[None, :] < n) & (d[:, None] < k), 0.0)
                acc = tl.dot(left, right, acc, input_precision=precision)
            offset = i[:, None] * n + j[None, :]
            valid = (i[:, None] < m) & (j[None, :] < n)
            if accumulate:
                acc += tl.load(out + offset, valid, 0.0)
            tl.store(out + offset, acc, valid)

        @triton.jit
        def _readout_mm_pack_kernel(src, dst, size):  # noqa: ANN202
            i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
            x = tl.load(src + i, i < size, 0.0)
            hi = x.to(tl.bfloat16)
            tl.store(dst + i, hi, i < size)
            tl.store(dst + size + i, x - hi.to(tl.float32), i < size)

        @triton.jit
        def _readout_mm_bf16_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            a, b, out, m, n, k, trans_a: tl.constexpr, trans_b: tl.constexpr,
            accumulate: tl.constexpr, splits: tl.constexpr, bn: tl.constexpr,
            compensated: tl.constexpr, bk: tl.constexpr,
        ):
            # One FP32 accumulator for either a native BF16 product or
            # the three-term expansion used for unaligned panels.
            i = tl.program_id(0) * 64 + tl.arange(0, 64)
            j = tl.program_id(1) * bn + tl.arange(0, bn)
            part = tl.program_id(2)
            span = tl.cdiv(k, bk * splits) * bk
            acc = tl.zeros((64, bn), tl.float32)
            for start in range(part * span, (part + 1) * span, bk):
                d = start + tl.arange(0, bk)
                ai = d[None, :] * m + i[:, None] if trans_a else i[:, None] * k + d[None, :]
                bj = j[None, :] * k + d[:, None] if trans_b else d[:, None] * n + j[None, :]
                ma = (i[:, None] < m) & (d[None, :] < k)
                mb = (j[None, :] < n) & (d[:, None] < k)
                ah = tl.load(a + ai, ma, 0.0)
                bh = tl.load(b + bj, mb, 0.0)
                if compensated:
                    al = tl.load(a + m * k + ai, ma, 0.0)
                    bl = tl.load(b + n * k + bj, mb, 0.0)
                    acc = _hopper_dot_acc(al, bh, acc)
                    acc = _hopper_dot_acc(ah, bl, acc)
                acc = _hopper_dot_acc(ah, bh, acc)
            offset = (part * m + i[:, None]) * n + j[None, :]
            valid = (i[:, None] < m) & (j[None, :] < n)
            if accumulate:
                acc += tl.load(out + offset, valid, 0.0)
            tl.store(out + offset, acc, valid)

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
            a = tl.load(ab_ptr + off, mask=col < width, other=0.0).to(tl.float32)
            b = tl.load(ab_ptr + off + width, mask=col < width, other=0.0).to(tl.float32)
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
            a = tl.load(ab_ptr + off, mask=col < width, other=0.0).to(tl.float32)
            b = tl.load(ab_ptr + off + width, mask=col < width, other=0.0).to(tl.float32)
            dy = tl.load(grad_ptr + row * width + col, mask=col < width, other=0.0).to(tl.float32)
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
            v *= t
            delta += v * c2
            v *= t
            delta += v * c3
            delta += (v * t) * (1.0 / 24.0)
            delta = tl.where(tail, delta * inv, delta)
            # If P overflowed, the rounded reciprocal is zero. Avoid 0 * inf.
            da = u * gate + tl.where(inv <= 0.0, 0.0, delta)
            tl.store(out_ptr + off, da, mask=col < width)

        @triton.jit
        def _hopper_muon_pack_kernel(  # noqa: ANN202, PLR0913, PLR0917
            grad, buf, packed, partial, size, momentum: tl.constexpr, nesterov: tl.constexpr,
            block: tl.constexpr,
        ):
            # Match lerp's interpolation from the nearer endpoint. Only the
            # Newton-Schulz operand is rounded. Momentum stays in FP32.
            pid = tl.program_id(0)
            i = pid * block + tl.arange(0, block)
            g = tl.load(grad + i, i < size, 0.0)
            old = tl.load(buf + i, i < size, 0.0)
            if momentum > 0.5:
                new = old + (1.0 - momentum) * (g - old)
            else:
                new = g - momentum * (g - old)
            tl.store(buf + i, new, i < size)
            if nesterov:
                if momentum >= 0.5:
                    update = new - (1.0 - momentum) * (new - g)
                else:
                    update = g + momentum * (new - g)
            else:
                update = new
            rounded = update.to(tl.bfloat16)
            tl.store(packed + i, rounded, i < size)
            x = rounded.to(tl.float32)
            tl.store(partial + pid, tl.sum(x * x, axis=0))

        @triton.jit
        def _strict_adamw_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            p_ptrs_ptr,
            g_ptrs_ptr,
            m_ptrs_ptr,
            v_ptrs_ptr,
            tensor_numels_ptr,
            chunk_tensor_idx_ptr,
            chunk_offsets_ptr,
            grad_scale_ptr,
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
            use_grad_scale: tl.constexpr,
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
            if use_grad_scale:
                gs = tl.load(grad_scale_ptr)
                g *= gs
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
                d2_valid = tl.where(valid, d2_row, 0.0)
                tl.store(mean_d_ptr + row, tl.sum(alpha * s_row, axis=0))
                tl.store(mean_d2_ptr + row, tl.sum(alpha * d2_valid, axis=0))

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
        def _alg_gap_weights_stats_tiled_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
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
            """Multi-tile exact algebraic gap forward supporting arbitrary `seq_len > 2048`."""
            row = tl.program_id(0)
            row_in_seq = row % seq_len
            row_base = row.to(tl.int64) * seq_len
            h_idx = (row // rows_per_head) % n_heads
            b = tl.load(beta_ptr + h_idx)
            inv_p = 1.0 / (1 << log2_power)

            d2_min = tl.full((), _POS_INF, dtype=tl.float32)
            for c_off in range(0, seq_len, block_n):
                cols = c_off + tl.arange(0, block_n)
                in_bounds = cols < seq_len
                if mask_mode == 1:
                    valid = in_bounds & (cols <= row_in_seq)
                elif mask_mode == 2:
                    valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
                else:
                    valid = in_bounds
                d2_tile = tl.load(d2_ptr + row_base + cols, mask=in_bounds, other=0.0)
                d2_min = tl.minimum(d2_min, tl.min(tl.where(valid, d2_tile, _POS_INF), axis=0))

            z_sum = tl.full((), 0.0, dtype=tl.float32)
            md_sum = tl.full((), 0.0, dtype=tl.float32)
            md2_sum = tl.full((), 0.0, dtype=tl.float32)
            for c_off in range(0, seq_len, block_n):
                cols = c_off + tl.arange(0, block_n)
                in_bounds = cols < seq_len
                if mask_mode == 1:
                    valid = in_bounds & (cols <= row_in_seq)
                elif mask_mode == 2:
                    valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
                else:
                    valid = in_bounds
                d2_tile = tl.load(d2_ptr + row_base + cols, mask=in_bounds, other=0.0)
                gap = tl.where(valid, tl.maximum(d2_tile - d2_min, 0.0), 0.0)
                u = 1.0 + (b * gap) * inv_p
                w = tl.div_rn(1.0, u)
                for _ in tl.static_range(log2_power):
                    w *= w
                w = tl.where(valid, w, 0.0)
                z_sum += tl.sum(w, axis=0)
                tl.store(alpha_ptr + row_base + cols, w, mask=in_bounds)
                if compute_stats:
                    pos = valid & (d2_tile > 1e-30)
                    s_tile = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_tile, 1.0)), 0.0)
                    d2_valid = tl.where(valid, d2_tile, 0.0)
                    md_sum += tl.sum(w * s_tile, axis=0)
                    md2_sum += tl.sum(w * d2_valid, axis=0)

            for c_off in range(0, seq_len, block_n):
                cols = c_off + tl.arange(0, block_n)
                in_bounds = cols < seq_len
                w_tile = tl.load(alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                tl.store(alpha_ptr + row_base + cols, tl.div_rn(w_tile, z_sum), mask=in_bounds)
            tl.store(d2_min_ptr + row, d2_min)
            if compute_stats:
                tl.store(mean_d_ptr + row, tl.div_rn(md_sum, z_sum))
                tl.store(mean_d2_ptr + row, tl.div_rn(md2_sum, z_sum))

        @triton.jit
        def _alg_gap_weights_stats_tiled_bwd_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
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
            """Multi-tile exact algebraic gap backward supporting arbitrary `seq_len > 2048`."""
            row = tl.program_id(0)
            row_in_seq = row % seq_len
            row_base = row.to(tl.int64) * seq_len
            d2_min = tl.load(d2_min_ptr + row)
            h_idx = (row // rows_per_head) % n_heads
            b = tl.load(beta_ptr + h_idx)
            inv_p = 1.0 / (1 << log2_power)
            if has_stats:
                g_md = tl.load(g_mean_d_ptr + row)
                g_md2 = tl.load(g_mean_d2_ptr + row)
            else:
                g_md = tl.full((), 0.0, dtype=tl.float32)
                g_md2 = tl.full((), 0.0, dtype=tl.float32)

            c_row = tl.full((), 0.0, dtype=tl.float32)
            k_min = tl.full((), 0.0, dtype=tl.float32)
            for c_off in range(0, seq_len, block_n):
                cols = c_off + tl.arange(0, block_n)
                in_bounds = cols < seq_len
                if mask_mode == 1:
                    valid = in_bounds & (cols <= row_in_seq)
                elif mask_mode == 2:
                    valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
                else:
                    valid = in_bounds
                d2_t = tl.load(d2_ptr + row_base + cols, mask=in_bounds, other=0.0)
                a_t = tl.load(alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                ga_t = tl.load(g_alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                if has_stats:
                    pos = valid & (d2_t > 1e-30)
                    s_t = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_t, 1.0)), 0.0)
                    ga_eff = tl.where(valid, ga_t + g_md * s_t + g_md2 * d2_t, 0.0)
                else:
                    ga_eff = tl.where(valid, ga_t, 0.0)
                c_row += tl.sum(ga_eff * a_t, axis=0)
                k_min += tl.sum(tl.where(valid & (d2_t == d2_min), 1.0, 0.0), axis=0)

            r_beta = tl.full((), 0.0, dtype=tl.float32)
            s_gap = tl.full((), 0.0, dtype=tl.float32)
            for c_off in range(0, seq_len, block_n):
                cols = c_off + tl.arange(0, block_n)
                in_bounds = cols < seq_len
                if mask_mode == 1:
                    valid = in_bounds & (cols <= row_in_seq)
                elif mask_mode == 2:
                    valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
                else:
                    valid = in_bounds
                d2_t = tl.load(d2_ptr + row_base + cols, mask=in_bounds, other=0.0)
                a_t = tl.load(alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                ga_t = tl.load(g_alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                if has_stats:
                    pos = valid & (d2_t > 1e-30)
                    s_t = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_t, 1.0)), 0.0)
                    ga_eff = tl.where(valid, ga_t + g_md * s_t + g_md2 * d2_t, 0.0)
                else:
                    ga_eff = tl.where(valid, ga_t, 0.0)
                gap = tl.where(valid, tl.maximum(d2_t - d2_min, 0.0), 0.0)
                u = 1.0 + (b * gap) * inv_p
                q = tl.where(valid, tl.div_rn(a_t * (ga_eff - c_row), u), 0.0)
                r_beta -= tl.sum(q * gap, axis=0)
                g_gap = tl.where(valid & (d2_t > d2_min), -b * q, 0.0)
                s_gap += tl.sum(g_gap, axis=0)

            if has_g_min:
                g_min_in = tl.load(g_d2_min_ptr + row)
            else:
                g_min_in = tl.full((), 0.0, dtype=tl.float32)
            tie_term = tl.div_rn(g_min_in - s_gap, tl.maximum(k_min, 1.0))
            tl.store(row_g_beta_ptr + row, r_beta)

            for c_off in range(0, seq_len, block_n):
                cols = c_off + tl.arange(0, block_n)
                in_bounds = cols < seq_len
                if mask_mode == 1:
                    valid = in_bounds & (cols <= row_in_seq)
                elif mask_mode == 2:
                    valid = in_bounds & ((cols < row_in_seq) | ((row_in_seq == 0) & (cols == 0)))
                else:
                    valid = in_bounds
                d2_t = tl.load(d2_ptr + row_base + cols, mask=in_bounds, other=0.0)
                a_t = tl.load(alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                ga_t = tl.load(g_alpha_ptr + row_base + cols, mask=in_bounds, other=0.0)
                if has_stats:
                    pos = valid & (d2_t > 1e-30)
                    s_t = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_t, 1.0)), 0.0)
                    ga_eff = tl.where(valid, ga_t + g_md * s_t + g_md2 * d2_t, 0.0)
                    inv_2s = tl.where(pos, tl.div_rn(0.5, tl.where(pos, s_t, 1.0)), 0.0)
                    gd_direct = tl.where(valid, g_md2 * a_t + g_md * a_t * inv_2s, 0.0)
                else:
                    ga_eff = tl.where(valid, ga_t, 0.0)
                    gd_direct = tl.zeros((block_n,), dtype=tl.float32)
                gap = tl.where(valid, tl.maximum(d2_t - d2_min, 0.0), 0.0)
                u = 1.0 + (b * gap) * inv_p
                q = tl.where(valid, tl.div_rn(a_t * (ga_eff - c_row), u), 0.0)
                g_gap = tl.where(valid & (d2_t > d2_min), -b * q, 0.0)
                g_d2 = gd_direct + g_gap + tl.where(valid & (d2_t == d2_min), tie_term, 0.0)
                tl.store(g_d2_ptr + row_base + cols, g_d2, mask=in_bounds)

        @triton.jit
        def _causal_prefix_mean_d2_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            u_ptr,
            out_ptr,
            seq_len,
            d_dim,
            n_d_tiles,
            bd: tl.constexpr,
        ):
            """Exact O(L) Welford causal prefix variance scan (zero cancellation, zero L^2 work)."""
            bh = tl.program_id(0).to(tl.int64)
            d_blk = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            d_dim_64 = zero64 + d_dim
            seq_64 = zero64 + seq_len
            d_offs = d_blk * bd + tl.arange(0, bd)
            d_mask = d_offs < d_dim
            d_offs_64 = d_offs.to(tl.int64)
            u_base = u_ptr + bh * seq_64 * d_dim_64
            out_base = out_ptr + (bh * n_d_tiles + d_blk) * seq_64
            u0 = tl.load(u_base + d_offs_64, mask=d_mask, other=0.0)
            mu = tl.zeros((bd,), dtype=tl.float32)
            m2 = tl.full((), 0.0, dtype=tl.float32)
            tl.store(out_base, 0.0)
            for t in range(1, seq_len):
                t64 = zero64 + t
                u_t = tl.load(u_base + t64 * d_dim_64 + d_offs_64, mask=d_mask, other=0.0)
                y_t = tl.where(d_mask, u_t - u0, 0.0)
                delta = y_t - mu
                inv_n = tl.div_rn(1.0, (t64 + 1).to(tl.float32))
                mu += delta * inv_n
                delta2 = y_t - mu
                m2 += tl.sum(delta * delta2, axis=0)
                tl.store(out_base + t64, 2.0 * m2 * inv_n)

        @triton.jit
        def _causal_prefix_mean_d2_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            u_ptr,
            g_out_ptr,
            mu_tmp_ptr,
            gu_ptr,
            seq_len,
            d_dim,
            bd: tl.constexpr,
        ):
            """Exact O(L) centered reverse-suffix backward for causal prefix variance scan."""
            bh = tl.program_id(0).to(tl.int64)
            d_blk = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            d_dim_64 = zero64 + d_dim
            seq_64 = zero64 + seq_len
            d_offs = d_blk * bd + tl.arange(0, bd)
            d_mask = d_offs < d_dim
            d_offs_64 = d_offs.to(tl.int64)
            u_base = u_ptr + bh * seq_64 * d_dim_64
            mu_base = mu_tmp_ptr + bh * seq_64 * d_dim_64
            gu_base = gu_ptr + bh * seq_64 * d_dim_64
            g_base = g_out_ptr + bh * seq_64

            u0 = tl.load(u_base + d_offs_64, mask=d_mask, other=0.0)
            mu = tl.zeros((bd,), dtype=tl.float32)
            tl.store(mu_base + d_offs_64, mu, mask=d_mask)
            for t in range(1, seq_len):
                t64 = zero64 + t
                u_t = tl.load(u_base + t64 * d_dim_64 + d_offs_64, mask=d_mask, other=0.0)
                y_t = tl.where(d_mask, u_t - u0, 0.0)
                inv_n = tl.div_rn(1.0, (t64 + 1).to(tl.float32))
                mu += (y_t - mu) * inv_n
                tl.store(mu_base + t64 * d_dim_64 + d_offs_64, mu, mask=d_mask)

            mu_next = mu
            s_acc = tl.full((), 0.0, dtype=tl.float32)
            b_acc = tl.zeros((bd,), dtype=tl.float32)
            for rev in range(seq_len):
                t = seq_len - 1 - rev
                t64 = zero64 + t
                g_t = tl.load(g_base + t64)
                w_t = tl.div_rn(4.0 * g_t, (t64 + 1).to(tl.float32))
                mu_t = tl.load(mu_base + t64 * d_dim_64 + d_offs_64, mask=d_mask, other=0.0)
                u_t = tl.load(u_base + t64 * d_dim_64 + d_offs_64, mask=d_mask, other=0.0)
                y_t = tl.where(d_mask, u_t - u0, 0.0)
                b_acc += s_acc * (mu_next - mu_t)
                s_acc += w_t
                gu_t = s_acc * (y_t - mu_t) - b_acc
                mu_next = mu_t
                tl.store(gu_base + t64 * d_dim_64 + d_offs_64, gu_t, mask=d_mask)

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
            tie_grad_ptr,
            vocab_size,
            norm_bias_lam,
            log2_power: tl.constexpr,
            block_v: tl.constexpr,
            use_norm_bias: tl.constexpr,
            save_tie_grad: tl.constexpr,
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
            moment = tl.full((), 0.0, dtype=tl.float32)
            target_inv = tl.full((), 0.0, dtype=tl.float32)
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
                inv = tl.div_rn(1.0, 1.0 + x)
                w = inv
                for _ in tl.static_range(log2_power):
                    w *= w
                if save_tie_grad:
                    # Sum the two terms of dGap separately before Z is
                    # available. Exclude every tied minimum from both.
                    active = v_mask & (d2 > d2_min)
                    moment += tl.sum(tl.where(active, w * inv, 0.0), axis=0)
                    target_inv += tl.sum(tl.where(active & (v_idx == tgt), inv, 0.0), axis=0)
                z_sum += tl.sum(tl.where(v_mask, w, 0.0), axis=0)
                k_min += tl.sum(tl.where(v_mask & (d2 == d2_min), 1.0, 0.0), axis=0)
                tgt_x += tl.sum(tl.where(v_mask & (v_idx == tgt), x, 0.0), axis=0)

            if save_tie_grad:
                total = gam * (target_inv - tl.div_rn(moment, tl.maximum(z_sum, 1.0)))
                tl.store(tie_grad_ptr + row, tl.div_rn(total, tl.maximum(k_min, 1.0)))
            u_t = 1.0 + tgt_x
            u_diff = u_t - 1.0
            log1p_t = tl.where(
                u_t <= 1.0,
                tgt_x,
                tl.log(u_t) * tl.div_rn(tgt_x, tl.where(u_t <= 1.0, 1.0, u_diff)),
            )
            tgt_valid = (tgt >= 0) & (tgt < vocab_size)
            nan_f32 = tl.full((), float("nan"), dtype=tl.float32)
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
            tie_grad_ptr,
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
            bf16_dot: tl.constexpr,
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
            if bf16_dot:
                tie_term = c_row * tl.load(tie_grad_ptr + row)
            else:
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
                if bf16_dot:
                    r_gam += tl.sum(tl.where(v_mask, g_x * gap * inv_p, 0.0), axis=0)
                g_gap = tl.where(v_mask & (d2 > d2_min), g_x * scale, 0.0)
                g_d = g_gap - tl.where(v_mask & (d2 == d2_min), tie_term, 0.0)
                g_dist = tl.where(den_ok, tl.div_rn(g_d, safe_den), 0.0)
                r_den -= tl.sum(
                    tl.where(v_mask, tl.where(den_ok, g_d * tl.div_rn(d2, safe_den), 0.0), 0.0),
                    axis=0,
                )
                g_raw = tl.where(v_mask & (raw > 0.0), g_dist, 0.0)
                tgt_valid = (tgt >= 0) & (tgt < vocab_size)
                nan_f32 = tl.full((), float("nan"), dtype=tl.float32)
                g_dot_v = tl.where(tgt_valid, -2.0 * g_raw, nan_f32)
                tl.store(g_dot_ptr + row_base + v_idx, g_dot_v, mask=v_mask)
                if use_norm_bias:
                    g_e_v = tl.where(tgt_valid, g_raw - norm_bias_lam * g_dist, nan_f32)
                    tl.store(g_e_mat_ptr + row_base + v_idx, g_e_v, mask=v_mask)
                elif bf16_dot:
                    # Feed both GEMMs directly, preserving unrounded norm gradients.
                    tl.store(g_e_mat_ptr + row_base + v_idx, tl.where(tgt_valid, g_raw, nan_f32), mask=v_mask)
                r_psq += tl.sum(g_raw, axis=0)

            tgt_valid_row = (tgt >= 0) & (tgt < vocab_size)
            nan_row = tl.full((), float("nan"), dtype=tl.float32)
            tl.store(g_p_sq_ptr + row, tl.where(tgt_valid_row, r_psq, nan_row))
            tl.store(row_g_denom_ptr + row, tl.where(tgt_valid_row, r_den, nan_row))
            tl.store(row_g_gamma_ptr + row, tl.where(tgt_valid_row, r_gam, nan_row))

        @triton.jit
        def _exact_pairwise_dist_sq_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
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
                        valid = (tgt_idx >= s) & tgt_mask
                    else:
                        valid = (tgt_idx <= s) & tgt_mask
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

        @triton.jit
        def _geom_channel_inputs(vc_ptr, w1_ptr, w2_ptr, w3_ptr):  # noqa: ANN202
            # Pad eight channels in registers for BF16 tensor cores. No
            # transposed activation or hidden vector reaches global memory.
            c = tl.arange(0, 16)
            d = tl.arange(0, 64)
            vc = tl.load(vc_ptr + c[:, None] * 64 + d[None, :], c[:, None] < 8, 0.0)
            offset = c[:, None] * 8 + c[None, :]
            w1 = tl.load(w1_ptr + offset, c[None, :] < 8, 0.0).to(tl.bfloat16)
            w2 = tl.load(w2_ptr + offset, c[None, :] < 8, 0.0).to(tl.bfloat16)
            w3 = tl.load(w3_ptr + c[:, None] * 16 + c[None, :], c[:, None] < 8, 0.0).to(tl.bfloat16)
            u = _hopper_dot_acc(w1, vc, tl.zeros((16, 64), tl.float32))
            k = _hopper_dot_acc(w2, vc, tl.zeros((16, 64), tl.float32))
            return vc, w1, w2, w3, u, k

        @triton.jit
        def _geom_equiv_block_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            x_ptr,
            vc_ptr,
            w1_ptr,
            w2_ptr,
            w3_ptr,
            g1_w_ptr,
            g1_b_ptr,
            g2_w_ptr,
            res_alpha_ptr,
            dg1_ptr,
            dg2_ptr,
            x_out_ptr,
            cos_out_ptr,
            nu_out_ptr,
            n_tok,
            num_ch: tl.constexpr,
            hid_ch: tl.constexpr,
            dim_n: tl.constexpr,
            h_pad: tl.constexpr,
            n_pad: tl.constexpr,
            has_dg: tl.constexpr,
            tok_blk: tl.constexpr,
            mixed: tl.constexpr,
        ):
            """Fused register-resident GeometricEquivariantBlock forward (zero skinny SGEMMs)."""
            pid = tl.program_id(0)
            zero64 = tl.full((), 0, dtype=tl.int64)
            h_offs = tl.arange(0, h_pad)
            n_offs = tl.arange(0, n_pad)
            h_mask = h_offs < hid_ch
            n_mask = n_offs < dim_n
            g1_w = tl.load(g1_w_ptr + h_offs, mask=h_mask, other=0.0)
            g1_b = tl.load(g1_b_ptr + h_offs, mask=h_mask, other=0.0)
            g2_w = tl.load(g2_w_ptr + h_offs, mask=h_mask, other=0.0)
            res_alpha = tl.load(res_alpha_ptr)
            stride_cn = zero64 + num_ch * dim_n
            stride_h = zero64 + hid_ch

            for t_i in range(tok_blk):
                tok = pid * tok_blk + t_i
                if tok < n_tok:
                    tok64 = zero64 + tok
                    x_tok_base = x_ptr + tok64 * stride_cn
                    vc_tok_base = vc_ptr + tok64 * stride_cn
                    xo_tok_base = x_out_ptr + tok64 * stride_cn
                    if mixed:
                        _vc, _w1, _w2, w3, u, k = _geom_channel_inputs(vc_tok_base, w1_ptr, w2_ptr, w3_ptr)
                    else:
                        u = tl.zeros((h_pad, n_pad), dtype=tl.float32)
                        k = tl.zeros((h_pad, n_pad), dtype=tl.float32)
                        for c in tl.static_range(num_ch):
                            vc_c = tl.load(vc_tok_base + c * dim_n + n_offs, mask=n_mask, other=0.0)
                            w1_c = tl.load(w1_ptr + h_offs * num_ch + c, mask=h_mask, other=0.0)
                            w2_c = tl.load(w2_ptr + h_offs * num_ch + c, mask=h_mask, other=0.0)
                            u += w1_c[:, None] * vc_c[None, :]
                            k += w2_c[:, None] * vc_c[None, :]
                    u2 = tl.sum(u * u, axis=1)
                    k2 = tl.sum(k * k, axis=1)
                    dot_uk = tl.sum(u * k, axis=1)
                    u_pos = u2 > 1e-30
                    k_pos = k2 > 1e-30
                    nu = tl.where(u_pos, tl.sqrt_rn(tl.where(u_pos, u2, 1.0)), 0.0)
                    nk = tl.where(k_pos, tl.sqrt_rn(tl.where(k_pos, k2, 1.0)), 0.0)
                    den = nu * nk
                    den_ok = den > 1e-30
                    raw_cos = tl.where(den_ok, tl.div_rn(dot_uk, tl.where(den_ok, den, 1.0)), 0.0)
                    cos_t = tl.minimum(tl.maximum(raw_cos, -1.0), 1.0)
                    if has_dg:
                        dg1 = tl.load(dg1_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                        dg2 = tl.load(dg2_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                    else:
                        dg1 = tl.zeros((h_pad,), dtype=tl.float32)
                        dg2 = tl.zeros((h_pad,), dtype=tl.float32)
                    l1 = cos_t * g1_w + g1_b + dg1
                    l2 = cos_t * g2_w + dg2
                    g1 = 0.5 * (1.0 + tl.div_rn(l1, tl.sqrt_rn(1.0 + l1 * l1)))
                    g2 = tl.div_rn(l2, tl.sqrt_rn(1.0 + l2 * l2))
                    nk_ok = nk > 1e-30
                    rho = tl.where(nk_ok, tl.div_rn(nu, tl.where(nk_ok, nk, 1.0)), 0.0)
                    ratio = tl.div_rn(rho, 1.0 + 0.25 * rho)
                    c2 = g2 * ratio
                    z = g1[:, None] * u + c2[:, None] * k
                    if mixed:
                        dx = _hopper_dot_acc(w3, z.to(tl.bfloat16), tl.zeros((16, 64), tl.float32))
                        idx = h_offs[:, None] * 64 + n_offs[None, :]
                        live = h_offs[:, None] < 8
                        x = tl.load(x_tok_base + idx, live, 0.0)
                        tl.store(xo_tok_base + idx, x + res_alpha * dx, live)
                    else:
                        for c in tl.static_range(num_ch):
                            w3_c = tl.load(w3_ptr + c * hid_ch + h_offs, mask=h_mask, other=0.0)
                            dx_c = tl.sum(w3_c[:, None] * z, axis=0)
                            x_c = tl.load(x_tok_base + c * dim_n + n_offs, mask=n_mask, other=0.0)
                            tl.store(
                                xo_tok_base + c * dim_n + n_offs,
                                x_c + res_alpha * dx_c,
                                mask=n_mask,
                            )
                    tl.store(cos_out_ptr + tok64 * stride_h + h_offs, cos_t, mask=h_mask)
                    tl.store(nu_out_ptr + tok64 * stride_h + h_offs, nu, mask=h_mask)

        @triton.jit
        def _geom_equiv_block_bwd_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
            vc_ptr,
            w1_ptr,
            w2_ptr,
            w3_ptr,
            g1_w_ptr,
            g1_b_ptr,
            g2_w_ptr,
            res_alpha_ptr,
            dg1_ptr,
            dg2_ptr,
            gx_out_ptr,
            g_cos_ptr,
            g_nu_ptr,
            g_vc_ptr,
            g_dg1_ptr,
            g_dg2_ptr,
            part_gw1_ptr,
            part_gw2_ptr,
            part_gw3_ptr,
            part_gg1w_ptr,
            part_gg1b_ptr,
            part_gg2w_ptr,
            part_gra_ptr,
            n_tok,
            num_ch: tl.constexpr,
            hid_ch: tl.constexpr,
            dim_n: tl.constexpr,
            c_pad: tl.constexpr,
            h_pad: tl.constexpr,
            n_pad: tl.constexpr,
            has_dg: tl.constexpr,
            has_g_cos: tl.constexpr,
            has_g_nu: tl.constexpr,
            tok_blk: tl.constexpr,
            mixed: tl.constexpr,
        ):
            """Deterministic recomputing analytic backward for fused GeometricEquivariantBlock."""
            pid = tl.program_id(0)
            zero64 = tl.full((), 0, dtype=tl.int64)
            pid64 = zero64 + pid
            c_offs = tl.arange(0, c_pad)
            h_offs = tl.arange(0, h_pad)
            n_offs = tl.arange(0, n_pad)
            c_mask = c_offs < num_ch
            h_mask = h_offs < hid_ch
            n_mask = n_offs < dim_n
            g1_w = tl.load(g1_w_ptr + h_offs, mask=h_mask, other=0.0)
            g1_b = tl.load(g1_b_ptr + h_offs, mask=h_mask, other=0.0)
            g2_w = tl.load(g2_w_ptr + h_offs, mask=h_mask, other=0.0)
            res_alpha = tl.load(res_alpha_ptr)
            stride_cn = zero64 + num_ch * dim_n
            stride_h = zero64 + hid_ch

            acc_gw1 = tl.zeros((h_pad, c_pad), dtype=tl.float32)
            acc_gw2 = tl.zeros((h_pad, c_pad), dtype=tl.float32)
            acc_gw3 = tl.zeros((c_pad, h_pad), dtype=tl.float32)
            acc_gg1w = tl.zeros((h_pad,), dtype=tl.float32)
            acc_gg1b = tl.zeros((h_pad,), dtype=tl.float32)
            acc_gg2w = tl.zeros((h_pad,), dtype=tl.float32)
            acc_gra = tl.full((), 0.0, dtype=tl.float32)

            for t_i in range(tok_blk):
                tok = pid * tok_blk + t_i
                if tok < n_tok:
                    tok64 = zero64 + tok
                    vc_tok_base = vc_ptr + tok64 * stride_cn
                    gx_tok_base = gx_out_ptr + tok64 * stride_cn
                    gvc_tok_base = g_vc_ptr + tok64 * stride_cn
                    if mixed:
                        _vc, w1, w2, w3, u, k = _geom_channel_inputs(vc_tok_base, w1_ptr, w2_ptr, w3_ptr)
                    else:
                        u = tl.zeros((h_pad, n_pad), dtype=tl.float32)
                        k = tl.zeros((h_pad, n_pad), dtype=tl.float32)
                        for c in tl.static_range(num_ch):
                            vc_c = tl.load(vc_tok_base + c * dim_n + n_offs, mask=n_mask, other=0.0)
                            w1_c = tl.load(w1_ptr + h_offs * num_ch + c, mask=h_mask, other=0.0)
                            w2_c = tl.load(w2_ptr + h_offs * num_ch + c, mask=h_mask, other=0.0)
                            u += w1_c[:, None] * vc_c[None, :]
                            k += w2_c[:, None] * vc_c[None, :]
                    u2 = tl.sum(u * u, axis=1)
                    k2 = tl.sum(k * k, axis=1)
                    dot_uk = tl.sum(u * k, axis=1)
                    u_pos = u2 > 1e-30
                    k_pos = k2 > 1e-30
                    nu = tl.where(u_pos, tl.sqrt_rn(tl.where(u_pos, u2, 1.0)), 0.0)
                    nk = tl.where(k_pos, tl.sqrt_rn(tl.where(k_pos, k2, 1.0)), 0.0)
                    den = nu * nk
                    den_ok = den > 1e-30
                    raw_cos = tl.where(den_ok, tl.div_rn(dot_uk, tl.where(den_ok, den, 1.0)), 0.0)
                    cos_t = tl.minimum(tl.maximum(raw_cos, -1.0), 1.0)
                    if has_dg:
                        dg1 = tl.load(dg1_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                        dg2 = tl.load(dg2_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                    else:
                        dg1 = tl.zeros((h_pad,), dtype=tl.float32)
                        dg2 = tl.zeros((h_pad,), dtype=tl.float32)
                    l1 = cos_t * g1_w + g1_b + dg1
                    l2 = cos_t * g2_w + dg2
                    l1_sq_p1 = 1.0 + l1 * l1
                    l2_sq_p1 = 1.0 + l2 * l2
                    r1 = tl.sqrt_rn(l1_sq_p1)
                    r2 = tl.sqrt_rn(l2_sq_p1)
                    g1 = 0.5 * (1.0 + tl.div_rn(l1, r1))
                    g2 = tl.div_rn(l2, r2)
                    nk_ok = nk > 1e-30
                    rho = tl.where(nk_ok, tl.div_rn(nu, tl.where(nk_ok, nk, 1.0)), 0.0)
                    one_p_r = 1.0 + 0.25 * rho
                    ratio = tl.div_rn(rho, one_p_r)
                    c2 = g2 * ratio
                    z = g1[:, None] * u + c2[:, None] * k

                    if mixed:
                        idx = c_offs[:, None] * 64 + n_offs[None, :]
                        gx = tl.load(gx_tok_base + idx, c_mask[:, None], 0.0)
                        z16 = z.to(tl.bfloat16)
                        dx = _hopper_dot_acc(w3, z16, tl.zeros((16, 64), tl.float32))
                        acc_gra += tl.sum(gx * dx)
                        dy = (gx * res_alpha).to(tl.bfloat16)
                        acc_gw3 = _hopper_dot_acc(dy, tl.trans(z16), acc_gw3)
                        g_z = _hopper_dot_acc(tl.trans(w3), dy, tl.zeros((16, 64), tl.float32))
                    else:
                        g_z = tl.zeros((h_pad, n_pad), dtype=tl.float32)
                        for c in tl.static_range(num_ch):
                            gx_c = tl.load(gx_tok_base + c * dim_n + n_offs, mask=n_mask, other=0.0)
                            w3_c = tl.load(w3_ptr + c * hid_ch + h_offs, mask=h_mask, other=0.0)
                            dx_c = tl.sum(w3_c[:, None] * z, axis=0)
                            acc_gra += tl.sum(gx_c * dx_c, axis=0)
                            dot_gz = tl.sum(gx_c[None, :] * z, axis=1)
                            acc_gw3 += tl.where(c_offs[:, None] == c, (res_alpha * dot_gz)[None, :], 0.0)
                            g_z += (res_alpha * w3_c)[:, None] * gx_c[None, :]

                    g_g1 = tl.sum(g_z * u, axis=1)
                    g_c2 = tl.sum(g_z * k, axis=1)
                    g_g2 = g_c2 * ratio
                    g_ratio = g_c2 * g2
                    g_rho = tl.div_rn(g_ratio, one_p_r * one_p_r)
                    inv_nk = tl.where(nk_ok, tl.div_rn(1.0, tl.where(nk_ok, nk, 1.0)), 0.0)
                    inv_nu = tl.where(u_pos, tl.div_rn(1.0, tl.where(u_pos, nu, 1.0)), 0.0)
                    inv_den = tl.where(den_ok, tl.div_rn(1.0, tl.where(den_ok, den, 1.0)), 0.0)
                    g_nu_rho = g_rho * inv_nk
                    g_nk_rho = -g_rho * rho * inv_nk

                    g_l1 = g_g1 * tl.div_rn(0.5, r1 * l1_sq_p1)
                    g_l2 = g_g2 * tl.div_rn(1.0, r2 * l2_sq_p1)
                    acc_gg1w += g_l1 * cos_t
                    acc_gg1b += g_l1
                    acc_gg2w += g_l2 * cos_t
                    if has_dg:
                        tl.store(g_dg1_ptr + tok64 * stride_h + h_offs, g_l1, mask=h_mask)
                        tl.store(g_dg2_ptr + tok64 * stride_h + h_offs, g_l2, mask=h_mask)

                    g_cos_in = (
                        tl.load(g_cos_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                        if has_g_cos
                        else tl.zeros((h_pad,), dtype=tl.float32)
                    )
                    g_nu_in = (
                        tl.load(g_nu_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                        if has_g_nu
                        else tl.zeros((h_pad,), dtype=tl.float32)
                    )
                    g_cos = g_cos_in + g_l1 * g1_w + g_l2 * g2_w
                    in_clamp = (raw_cos > -1.0) & (raw_cos < 1.0)
                    g_raw_cos = tl.where(in_clamp, g_cos, 0.0)
                    g_dot = g_raw_cos * inv_den
                    g_nu_cos = tl.where(den_ok, -g_raw_cos * raw_cos * inv_nu, 0.0)
                    g_nk_cos = tl.where(den_ok, -g_raw_cos * raw_cos * inv_nk, 0.0)
                    g_nu = g_nu_in + g_nu_rho + g_nu_cos
                    g_nk = g_nk_rho + g_nk_cos

                    g_u = g1[:, None] * g_z + g_dot[:, None] * k + (g_nu * inv_nu)[:, None] * u
                    g_k = c2[:, None] * g_z + g_dot[:, None] * u + (g_nk * inv_nk)[:, None] * k

                    if mixed:
                        du = g_u.to(tl.bfloat16)
                        dk = g_k.to(tl.bfloat16)
                        dvc = _hopper_dot_acc(tl.trans(w1), du, tl.zeros((16, 64), tl.float32))
                        dvc = _hopper_dot_acc(tl.trans(w2), dk, dvc)
                        tl.store(gvc_tok_base + idx, dvc, c_mask[:, None])
                        for ch in tl.static_range(num_ch):
                            vc_c = tl.load(vc_tok_base + ch * 64 + n_offs).to(tl.float32)
                            dw1 = tl.sum(du.to(tl.float32) * vc_c[None, :], axis=1)
                            dw2 = tl.sum(dk.to(tl.float32) * vc_c[None, :], axis=1)
                            acc_gw1 += tl.where(c_offs[None, :] == ch, dw1[:, None], 0.0)
                            acc_gw2 += tl.where(c_offs[None, :] == ch, dw2[:, None], 0.0)
                    else:
                        for c in tl.static_range(num_ch):
                            vc_c = tl.load(vc_tok_base + c * dim_n + n_offs, mask=n_mask, other=0.0)
                            w1_c = tl.load(w1_ptr + h_offs * num_ch + c, mask=h_mask, other=0.0)
                            w2_c = tl.load(w2_ptr + h_offs * num_ch + c, mask=h_mask, other=0.0)
                            gvc_c = tl.sum(w1_c[:, None] * g_u + w2_c[:, None] * g_k, axis=0)
                            tl.store(gvc_tok_base + c * dim_n + n_offs, gvc_c, mask=n_mask)
                            du_c = tl.sum(g_u * vc_c[None, :], axis=1)
                            dk_c = tl.sum(g_k * vc_c[None, :], axis=1)
                            acc_gw1 += tl.where(c_offs[None, :] == c, du_c[:, None], 0.0)
                            acc_gw2 += tl.where(c_offs[None, :] == c, dk_c[:, None], 0.0)

            hc_mask = h_mask[:, None] & c_mask[None, :]
            ch_mask = c_mask[:, None] & h_mask[None, :]
            tl.store(
                part_gw1_ptr + pid64 * (hid_ch * num_ch) + h_offs[:, None] * num_ch + c_offs[None, :],
                acc_gw1,
                mask=hc_mask,
            )
            tl.store(
                part_gw2_ptr + pid64 * (hid_ch * num_ch) + h_offs[:, None] * num_ch + c_offs[None, :],
                acc_gw2,
                mask=hc_mask,
            )
            tl.store(
                part_gw3_ptr + pid64 * (num_ch * hid_ch) + c_offs[:, None] * hid_ch + h_offs[None, :],
                acc_gw3,
                mask=ch_mask,
            )
            tl.store(part_gg1w_ptr + pid64 * hid_ch + h_offs, acc_gg1w, mask=h_mask)
            tl.store(part_gg1b_ptr + pid64 * hid_ch + h_offs, acc_gg1b, mask=h_mask)
            tl.store(part_gg2w_ptr + pid64 * hid_ch + h_offs, acc_gg2w, mask=h_mask)
            tl.store(part_gra_ptr + pid64, acc_gra)

        @triton.jit
        def _direct_dist_sq_tile(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            q_base,
            k_base,
            i64,
            j64,
            i_mask,
            j_mask,
            d_dim: tl.constexpr,
            bm: tl.constexpr,
            bn: tl.constexpr,
        ):
            """Exact strictly-causal cancellation-free `sum_d (q_id - k_jd)^2` over `(bm, bn)`."""
            acc = tl.zeros((bm, bn), dtype=tl.float32)
            if d_dim % 4 == 0:
                for d in range(0, d_dim, 4):
                    cols = d + tl.arange(0, 4)
                    qv = tl.load(
                        q_base + i64[:, None] * d_dim + cols[None, :],
                        mask=i_mask[:, None],
                        other=0.0,
                    )
                    kv = tl.load(
                        k_base + j64[:, None] * d_dim + cols[None, :],
                        mask=j_mask[:, None],
                        other=0.0,
                    )
                    q02, q13 = tl.split(tl.reshape(qv, (bm, 2, 2)))
                    k02, k13 = tl.split(tl.reshape(kv, (bn, 2, 2)))
                    q0, q2 = tl.split(q02)
                    q1, q3 = tl.split(q13)
                    k0, k2 = tl.split(k02)
                    k1, k3 = tl.split(k13)
                    qs = (q0, q1, q2, q3)
                    ks = (k0, k1, k2, k3)
                    for idx in tl.static_range(4):
                        diff = qs[idx][:, None] - ks[idx][None, :]
                        acc += diff * diff
            else:
                for d in range(d_dim):
                    qv = tl.load(q_base + i64 * d_dim + d, mask=i_mask, other=0.0)
                    kv = tl.load(k_base + j64 * d_dim + d, mask=j_mask, other=0.0)
                    diff = qv[:, None] - kv[None, :]
                    acc += diff * diff
            return acc

        @triton.jit
        def _hopper_dot_acc(a, b, acc):  # noqa: ANN202
            if _EMULATE_BF16:
                return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
            else:  # noqa: RET505
                return tl.dot(a, b, acc)

        @triton.jit
        def _hopper_query_stop(starts, batch, key_tile, length: tl.constexpr):  # noqa: ANN202
            # A query tile can reach a key tile iff its first document
            # starts before the end of that key tile. Starts are monotone.
            q = tl.arange(0, 32) * 64
            first = tl.load(starts + batch * length + q, q < length, length)
            return tl.min(tl.where(first >= (key_tile + 1) * 64, q, length), axis=0)

        @triton.jit
        def _hopper_rows_column_sum_kernel(  # noqa: ANN202
            gsem, cols, starts, heads: tl.constexpr, length: tl.constexpr,
        ):
            # Sum only the tiles written by packed rows. Unreachable tiles
            # can contain arbitrary data from a previous batch chunk.
            m = tl.program_id(0)
            bh = tl.program_id(1)
            stop = _hopper_query_stop(starts, bh // heads, m, length)
            j = m * 64 + tl.arange(0, 64)
            acc = tl.zeros((64,), tl.float32)
            for k in range(m * 64, stop, 64):
                row = bh * length + k + tl.arange(0, 64)
                acc += tl.sum(tl.load(gsem + row[:, None] * length + j[None, :]), axis=0)
            tl.store(cols + bh * length + j, acc)

        @triton.jit
        def _hopper_gram_kernel(  # noqa: ANN202, PLR0913, PLR0917
            left_ptr, right_ptr, out_ptr, z_ptr, starts, packed_heads: tl.constexpr, length: tl.constexpr,
            width: tl.constexpr, mode: tl.constexpr, bk: tl.constexpr,
        ):
            # Causal X @ Y.T. In backward accumulate dW in two launches so
            # the scalar and vector streams keep their distinct rounding points.
            m = tl.program_id(0)
            n = tl.program_id(1)
            if n > m:
                return
            bh = tl.program_id(2)
            if packed_heads:
                first = tl.load(starts + (bh // packed_heads) * length + m * 64)
                if first >= (n + 1) * 64:
                    return
            i = m * 64 + tl.arange(0, 64)
            j = n * 64 + tl.arange(0, 64)
            row = bh * length + i
            if mode == "vector":
                inv_z = tl.div_rn(1.0, tl.load(z_ptr + row))
            acc = tl.zeros((64, 64), tl.float32)
            for start in range(0, width, bk):
                d = start + tl.arange(0, bk)
                x = tl.load(left_ptr + row[:, None] * width + d[None, :])
                y = tl.load(right_ptr + (bh * length + j[:, None]) * width + d[None, :])
                acc = _hopper_dot_acc(x.to(tl.bfloat16), tl.trans(y), acc)
            off = row[:, None] * length + j[None, :]
            if mode == "vector":
                acc = tl.load(out_ptr + off) + acc * inv_z[:, None]
            tl.store(out_ptr + off, acc)

        @triton.jit
        def _hopper_pad_row(  # noqa: ANN202, PLR0913, PLR0917
            labels, row, begin, weights, gram_s, gw, gsem, length: tl.constexpr, backward: tl.constexpr,
        ):
            # A longer document earlier in this query tile may extend the
            # apply/column loops beyond the short row's window.
            first = tl.load(labels + (row % length) // 64 * 64).to(tl.int32)
            for k in range(first // 64 * 64, begin, 64):
                pad = row * length + k + tl.arange(0, 64)
                tl.store(weights + pad, 0.0)
                if backward:
                    tl.store(gram_s + pad, 0.0)
                    tl.store(gw + pad, 0.0)
                    tl.store(gsem + pad, 0.0)

        @triton.jit
        def _hopper_rows_kernel(  # noqa: ANN202, PLR0913, PLR0917
            gram_u, gram_s, weights, usq, udr, rsq, scale, qq, kk, beta, gamma, tau, lam,
            md, md2, minimum, z, ties, gw, c, gm, gm2, gsem, row_params, stride, starts, packed: tl.constexpr,
            heads: tl.constexpr, length: tl.constexpr, block: tl.constexpr,
            power: tl.constexpr, backward: tl.constexpr,
        ):
            # The full-width fallback is usually idle on packed data.
            # One CTA checks eight consecutive rows within a query tile.
            # Only launch the expensive reductions for the long prefixes.
            if packed and length > 256 and block > 256:
                first = tl.program_id(0) * 8
                i = first % length
                begin = (i // 64 + 1) * 64 - 256
                labels = starts + (first // (heads * length)) * length
                if tl.load(labels + i) >= begin:
                    return
                stop = first + 8
            else:
                first = tl.program_id(0)
                stop = first + 1
            for row in range(first, stop):
                _hopper_row(
                    row, gram_u, gram_s, weights, usq, udr, rsq, scale, qq, kk, beta, gamma, tau, lam,
                    md, md2, minimum, z, ties, gw, c, gm, gm2, gsem, row_params, stride, starts,
                    packed, heads, length, block, power, backward,
                )

        @triton.jit
        def _hopper_row(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            row, gram_u, gram_s, weights, usq, udr, rsq, scale, qq, kk, beta, gamma, tau, lam,
            md, md2, minimum, z, ties, gw, c, gm, gm2, gsem, row_params, stride, starts, packed: tl.constexpr,
            heads: tl.constexpr, length: tl.constexpr, block: tl.constexpr,
            power: tl.constexpr, backward: tl.constexpr,
        ):
            # Reduce the entire row including cross-tile ties.
            i = row % length
            bh = row // length
            h = bh % heads
            mh = bh // 2
            j = tl.arange(0, block)
            if packed:
                labels = starts + (bh // heads) * length
                doc = tl.load(labels + i).to(tl.int32)
            else:
                doc = 0
            if packed and length > 256:
                # Select the reduction layout from this row alone. A
                # different document sharing the tile must not affect
                # the alignment or summation order of the live keys.
                begin = tl.maximum((i // 64 + 1) * 64 - 256, 0)
                if block == 256:
                    if doc < begin:
                        return
                    j += begin
                    _hopper_pad_row(
                        labels, row, begin, weights, gram_s, gw, gsem, length, backward,
                    )
                elif doc >= begin:
                    return
            valid = (j <= i) & (j >= doc)
            off = row * length + j
            mi = mh * length + i
            mj = mh * length + j
            sign = tl.where(h % 2 == 0, 2.0, -2.0)
            b = tl.load(beta + h)
            g = tl.load(gamma + h)
            t = tl.load(tau + h)
            lambda_s = tl.load(lam + h)
            ds = tl.load(scale + mi)
            ok = ds * ds > 1e-30
            inv = tl.where(ok, tl.div_rn(1.0, tl.where(ok, ds * ds, 1.0)), 0.0)
            uu = tl.load(gram_u + mi * length + j, valid, 0.0)
            raw = tl.load(usq + mi) + tl.load(usq + mj, valid, 0.0) - 2.0 * uu
            active = (j != i) & (raw > 0.0)
            spatial = tl.where(active, raw, 0.0) + tl.load(rsq + h // 2)
            spatial += sign * (tl.load(udr + mi) - tl.load(udr + mj, valid, 0.0))
            sem = tl.maximum(spatial, 0.0) * inv
            cross = tl.load(gram_s + off, valid, 0.0)
            scalar = tl.maximum(tl.load(qq + row) + tl.load(kk + bh * length + j, valid, 0.0) - 2.0 * cross, 0.0)
            delta = tl.maximum(i - j, 0).to(tl.float32)
            denom = 1.0 + tl.div_rn(delta, t)
            time = tl.where(ok, tl.div_rn((g * delta) * (g * delta), denom), 0.0)
            d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
            low = tl.min(tl.where(valid, d2, _POS_INF), axis=0)
            tied = valid & (d2 == low)
            count = tl.sum(tied.to(tl.float32), axis=0)
            gap = tl.maximum(d2 - low, 0.0)
            base = 1.0 + b * gap * (1.0 / (1 << power))
            w = tl.div_rn(1.0, base)
            for _ in tl.static_range(power):
                w *= w
            w = tl.where(valid, w, 0.0)
            # Fill the diagonal tile above the causal boundary with zeros.
            tile = (j // 64 <= i // 64) & (j < length)
            tl.store(weights + off, w, tile)
            pos = d2 > 1e-30
            root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)
            if not backward:
                total = tl.sum(w, axis=0)
                iz = tl.div_rn(1.0, total)
                tl.store(md + row, tl.sum(w * root, axis=0) * iz)
                tl.store(md2 + row, tl.sum(w * d2, axis=0) * iz)
                tl.store(minimum + row, low)
                tl.store(z + row, total)
                tl.store(ties + row, count)
            else:
                iz = tl.div_rn(1.0, tl.load(z + row))
                dm = tl.load(gm + row)
                dm2 = tl.load(gm2 + row)
                dw = tl.load(gw + off, valid, 0.0) + (dm * root + dm2 * d2 - tl.load(c + row)) * iz
                qgap = tl.div_rn(w * dw, base)
                dg = tl.where(valid & (d2 > low), -b * qgap, 0.0)
                tie = tl.div_rn(-tl.sum(dg, axis=0), count)
                dr = tl.where(pos, tl.div_rn(0.5, tl.where(pos, root, 1.0)), 0.0)
                grad = w * iz * (dm2 + dm * dr) + dg + tl.where(tied, tie, 0.0)
                gs = tl.where(valid & (spatial > 0.0), grad * inv, 0.0)
                # Reuse the scalar Gram and dW scratch for both sides of
                # each distance derivative. Keep FP32 for the row/column sums.
                tl.store(gram_s + off, grad * lambda_s, tile)
                tl.store(gw + off, tl.where(active, gs, 0.0), tile)
                if packed and length > 256:
                    tl.store(gsem + off, gs, tile)
                else:
                    tl.store(gsem + off, gs, j < length)
                tl.store(row_params + row, tl.sum(gs, axis=0))
                tl.store(row_params + stride + row, tl.div_rn(-2.0 * tl.sum(grad * sem, axis=0), tl.where(ok, ds, 1.0)))
                tl.store(row_params + 2 * stride + row, -tl.sum(qgap * gap, axis=0))
                gt = tl.div_rn(2.0 * g * delta * delta, denom)
                tl.store(row_params + 3 * stride + row, tl.where(ok, tl.sum(grad * gt, axis=0), 0.0))
                dt = tl.div_rn(time * delta, t * t * denom)
                tl.store(row_params + 4 * stride + row, tl.sum(grad * dt, axis=0))
                tl.store(row_params + 5 * stride + row, tl.sum(grad * scalar, axis=0))

        @triton.jit
        def _hopper_apply_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            matrix, x, y, z, out, starts, packed_heads: tl.constexpr, length: tl.constexpr, width: tl.constexpr,
            transpose: tl.constexpr, distance: tl.constexpr, vector: tl.constexpr,
            shared: tl.constexpr, bn: tl.constexpr,
        ):
            # W @ V, W.T @ dV or 2 * (diag(G @ 1) @ X - G @ Y).
            m = tl.program_id(0)
            bh = tl.program_id(2)
            i = m * 64 + tl.arange(0, 64)
            d = tl.program_id(1) * bn + tl.arange(0, bn)
            row = bh * length + i
            base = (bh // 2 if shared else bh) * length
            start = m * 64 if transpose else 0
            stop = length if transpose else (m + 1) * 64
            if packed_heads:
                if transpose:
                    stop = _hopper_query_stop(starts, bh // packed_heads, m, length)
                else:
                    first = tl.load(starts + (bh // packed_heads) * length + m * 64)
                    start = first.to(tl.int32) // 64 * 64
            acc = tl.zeros((64, bn), tl.float32)
            sums = tl.zeros((64,), tl.float32)
            for k in range(start, stop, 64):
                j = k + tl.arange(0, 64)
                if transpose:
                    a = tl.trans(tl.load(matrix + (bh * length + j[:, None]) * length + i[None, :]))
                else:
                    a = tl.load(matrix + row[:, None] * length + j[None, :])
                b = tl.load(y + (base + j[:, None]) * width + d[None, :])
                if distance:
                    sums += tl.sum(a, axis=1)
                acc = _hopper_dot_acc(a.to(tl.bfloat16), b.to(tl.bfloat16), acc)
            if distance:
                own = tl.load(x + (base + i[:, None]) * width + d[None, :])
                acc = 2.0 * (sums[:, None] * own.to(tl.float32) - acc)
            elif not transpose:
                acc *= tl.div_rn(1.0, tl.load(z + row))[:, None]
            off = row[:, None] * width + d[None, :]
            if vector:
                acc -= tl.load(x + off).to(tl.float32)
            tl.store(out + off, acc)

        @triton.jit
        def _hopper_bipolar_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            u, role, guq, guk, rows, cols, gu, partial, length: tl.constexpr,
            width: tl.constexpr, metrics: tl.constexpr,
        ):
            # Combine polarities before the BF16 store. Reduce dRole in
            # blocks to avoid materializing a full spatial FP32 product.
            mh = tl.program_id(1)
            i = tl.program_id(0) * 16 + tl.arange(0, 16)
            d = tl.arange(0, width)
            a = 2 * mh * length + i
            b = a + length
            da = tl.load(rows + a) - tl.load(cols + a)
            db = tl.load(rows + b) - tl.load(cols + b)
            coeff = 2.0 * (da - db)
            ia = a[:, None] * width + d[None, :]
            ib = b[:, None] * width + d[None, :]
            ga = tl.load(guq + ia) + tl.load(guk + ia)
            gb = tl.load(guq + ib) + tl.load(guk + ib)
            r = tl.load(role + (mh % metrics) * width + d)
            off = (mh * length + i[:, None]) * width + d[None, :]
            tl.store(gu + off, ga + gb + coeff[:, None] * r[None, :])
            x = tl.load(u + off).to(tl.float32)
            dr = tl.sum(coeff[:, None] * x, axis=0)
            tl.store(partial + (mh * (length // 16) + tl.program_id(0)) * width + d, dr)

        @triton.jit
        def _flash_norms_kernel(  # noqa: ANN202, PLR0913, PLR0917
            u_ptr, role_ptr, sq_ptr, sk_ptr, usq_ptr, udr_ptr, qq_ptr, kk_ptr,
            length, heads, du: tl.constexpr, ds: tl.constexpr,
            bu: tl.constexpr, bs: tl.constexpr, bipolar: tl.constexpr,
        ):
            # Each pair of polarities shares spatial coordinates. Compute their
            # norms once and use identical FP32 terms across all tile layouts.
            bh = tl.program_id(1)
            rows = tl.program_id(0) * 8 + tl.arange(0, 8)
            valid = rows < length
            idx = bh.to(tl.int64) * length + rows
            d = tl.arange(0, bs)
            offsets = idx[:, None] * ds + d[None, :]
            mask = valid[:, None] & (d[None, :] < ds)
            q = tl.load(sq_ptr + offsets, mask, 0.0).to(tl.float32)
            k = tl.load(sk_ptr + offsets, mask, 0.0).to(tl.float32)
            tl.store(qq_ptr + idx, tl.sum(q * q, axis=1), valid)
            tl.store(kk_ptr + idx, tl.sum(k * k, axis=1), valid)
            if (bh % 2 == 0) | (not bipolar):
                mh = bh // 2 if bipolar else bh
                pos = mh.to(tl.int64) * length + rows
                c = tl.arange(0, bu)
                x = tl.load(
                    u_ptr + pos[:, None] * du + c[None, :],
                    valid[:, None] & (c[None, :] < du), 0.0,
                ).to(tl.float32)
                tl.store(usq_ptr + pos, tl.sum(x * x, axis=1), valid)
                if bipolar:
                    r = tl.load(role_ptr + (mh % heads) * du + c, c < du, 0.0)
                    tl.store(udr_ptr + pos, tl.sum(x * r[None, :], axis=1), valid)

        @triton.jit
        def _flash_row_dot_kernel(  # noqa: ANN202, PLR0913, PLR0917
            gs_ptr, s_ptr, gv_ptr, v_ptr, vv_ptr, gm_ptr, m_ptr, gm2_ptr, m2_ptr,
            out_ptr, rows, ds: tl.constexpr, dv: tl.constexpr, bs: tl.constexpr, bv: tl.constexpr,
            z_ptr, gs_scaled, gv_scaled, pack: tl.constexpr,
        ):
            i = tl.program_id(0) * 8 + tl.arange(0, 8)
            valid = i < rows
            d = tl.arange(0, bs)
            si = i[:, None] * ds + d[None, :]
            sm = valid[:, None] & (d[None, :] < ds)
            gs = tl.load(gs_ptr + si, sm, 0.0)
            acc = tl.sum(gs * tl.load(s_ptr + si, sm, 0.0), axis=1)
            c = tl.arange(0, bv)
            vi = i[:, None] * dv + c[None, :]
            vm = valid[:, None] & (c[None, :] < dv)
            vals = tl.load(v_ptr + vi, vm, 0.0) + tl.load(vv_ptr + vi, vm, 0.0).to(tl.float32)
            gv = tl.load(gv_ptr + vi, vm, 0.0)
            if pack:
                # Round once per token, outside all the causal matrix loops.
                inv = tl.div_rn(1.0, tl.load(z_ptr + i, valid, 1.0))
                tl.store(gs_scaled + si, gs * inv[:, None], sm)
                tl.store(gv_scaled + vi, gv * inv[:, None], vm)
            acc += tl.sum(gv * vals, axis=1)
            acc += tl.load(gm_ptr + i, valid, 0.0) * tl.load(m_ptr + i, valid, 0.0)
            acc += tl.load(gm2_ptr + i, valid, 0.0) * tl.load(m2_ptr + i, valid, 0.0)
            tl.store(out_ptr + i, acc, valid)

        @triton.jit
        def _attention_dot(left, right, fast: tl.constexpr):  # noqa: ANN202
            if fast:
                a = left.to(tl.bfloat16)
                b = right.to(tl.bfloat16)
                # Triton 3.9's interpreter otherwise multiplies BF16 storage as uint16.
                if _EMULATE_BF16:
                    return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee")
                else:  # noqa: RET505
                    return tl.dot(a, b, out_dtype=tl.float32)
            else:
                return tl.dot(left, right, input_precision="ieee")

        @triton.jit
        def _scalar_distance_tile(  # noqa: ANN202, PLR0913, PLR0917
            sq, sk, q_norm, k_norm, i, j, mi, mj, width: tl.constexpr, bd: tl.constexpr,
            bm: tl.constexpr, bn: tl.constexpr, fast: tl.constexpr,
        ):
            if fast:
                # Inputs share the query at token zero as origin. Use the same
                # rounded operands in norms and cross terms in all five passes.
                d = tl.arange(0, bd)
                q = tl.load(sq + i[:, None] * width + d[None, :], mi[:, None] & (d[None, :] < width), 0.0)
                k = tl.load(sk + j[:, None] * width + d[None, :], mj[:, None] & (d[None, :] < width), 0.0)
                qq = tl.load(q_norm + i, mi, 0.0)
                kk = tl.load(k_norm + j, mj, 0.0)
                cross = _attention_dot(q, tl.trans(k), fast)
                return tl.maximum(qq[:, None] + kk[None, :] - 2.0 * cross, 0.0)
            else:  # noqa: RET505
                return _direct_dist_sq_tile(sq, sk, i, j, mi, mj, width, bm, bn)

        @triton.jit
        def _flash_alg_attn_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            u_sq_ptr,
            u_dot_r_ptr,
            r_sq_ptr,
            d_scale_ptr,
            sq_ptr,
            sk_ptr,
            q_norm_ptr,
            k_norm_ptr,
            sv_ptr,
            v_vec_ptr,
            beta_ptr,
            gamma_t_ptr,
            tau_ptr,
            lam_s_ptr,
            s_agg_ptr,
            v_agg_ptr,
            mean_d_ptr,
            mean_d2_ptr,
            d2_min_ptr,
            z_out_ptr,
            k_min_ptr,
            seq_len,
            n_heads,
            n_metric_heads,
            d_u: tl.constexpr,
            d_s: tl.constexpr,
            d_sv: tl.constexpr,
            d_v: tl.constexpr,
            bd_u: tl.constexpr,
            bd_s: tl.constexpr,
            bd_sv: tl.constexpr,
            bd_v: tl.constexpr,
            log2_power: tl.constexpr,
            use_bipolar: tl.constexpr,
            use_subquad_time: tl.constexpr,
            bf16_sv: tl.constexpr,
            fast: tl.constexpr,
            bm: tl.constexpr,
            bn: tl.constexpr,
        ):
            """2-pass tiled SRAM Flash-Algebraic causal attention (O(L) memory, zero exp/log)."""
            q_blk = tl.program_id(0)
            bh = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b_idx = bh // n_heads
            h_idx = bh % n_heads
            m_idx = (h_idx // 2) if use_bipolar else h_idx
            bm_idx = (zero64 + b_idx) * n_metric_heads + m_idx
            bh64 = zero64 + bh
            seq64 = zero64 + seq_len
            sign_h = tl.where((h_idx % 2) == 0, 1.0, -1.0)

            i_idx = q_blk * bm + tl.arange(0, bm)
            i_mask = i_idx < seq_len
            i64 = i_idx.to(tl.int64)
            du_offs = tl.arange(0, bd_u)
            dsv_offs = tl.arange(0, bd_sv)
            dv_offs = tl.arange(0, bd_v)
            du_mask = du_offs < d_u
            dsv_mask = dsv_offs < d_sv
            dv_mask = dv_offs < d_v

            u_base = u_ptr + bm_idx * seq64 * d_u
            usq_base = u_sq_ptr + bm_idx * seq64
            udr_base = u_dot_r_ptr + bm_idx * seq64
            ds_scale_base = d_scale_ptr + bm_idx * seq64
            sq_base = sq_ptr + bh64 * seq64 * d_s
            sk_base = sk_ptr + bh64 * seq64 * d_s
            sv_base = sv_ptr + bh64 * seq64 * d_sv
            vv_base = v_vec_ptr + bh64 * seq64 * d_v

            beta_h = tl.load(beta_ptr + h_idx)
            gamma_t_h = tl.load(gamma_t_ptr + h_idx)
            tau_h = tl.load(tau_ptr + h_idx)
            lam_s_h = tl.load(lam_s_ptr + h_idx)
            r_sq_m = tl.load(r_sq_ptr + m_idx) if use_bipolar else tl.full((), 0.0, dtype=tl.float32)

            u_q = tl.load(
                u_base + i64[:, None] * d_u + du_offs[None, :],
                mask=i_mask[:, None] & du_mask[None, :],
                other=0.0,
            )
            u_sq_i = tl.load(usq_base + i64, mask=i_mask, other=0.0)
            udr_i = (
                tl.load(udr_base + i64, mask=i_mask, other=0.0)
                if use_bipolar
                else tl.zeros((bm,), dtype=tl.float32)
            )
            d_scale_i = tl.load(ds_scale_base + i64, mask=i_mask, other=0.0)
            ds2_i = d_scale_i * d_scale_i
            scale_ok = ds2_i > 1e-30
            inv_ds2 = tl.where(scale_ok, tl.div_rn(1.0, tl.where(scale_ok, ds2_i, 1.0)), 0.0)

            max_j = tl.minimum(seq_len, (q_blk + 1) * bm)
            m_i = tl.full((bm,), _POS_INF, dtype=tl.float32)
            # Pass 1: exact causal row minimum m_i in SRAM.
            for j_start in range(0, max_j, bn):
                j_idx = j_start + tl.arange(0, bn)
                j_mask = j_idx < seq_len
                j64 = j_idx.to(tl.int64)
                valid = i_mask[:, None] & j_mask[None, :] & (j_idx[None, :] <= i_idx[:, None])
                u_k = tl.load(
                    u_base + j64[:, None] * d_u + du_offs[None, :],
                    mask=j_mask[:, None] & du_mask[None, :],
                    other=0.0,
                )
                u_sq_j = tl.load(usq_base + j64, mask=j_mask, other=0.0)
                gram_u = _attention_dot(u_q, tl.trans(u_k), fast)
                raw_d2_u = u_sq_i[:, None] + u_sq_j[None, :] - 2.0 * gram_u
                d2_u = tl.where(
                    (i_idx[:, None] == j_idx[None, :]) | (raw_d2_u <= 0.0), 0.0, raw_d2_u
                )
                if use_bipolar:
                    udr_j = tl.load(udr_base + j64, mask=j_mask, other=0.0)
                    d2_sem = tl.maximum(
                        d2_u + r_sq_m + sign_h * 2.0 * (udr_i[:, None] - udr_j[None, :]), 0.0
                    )
                else:
                    d2_sem = d2_u
                delta = tl.maximum((i_idx[:, None] - j_idx[None, :]).to(tl.float32), 0.0)
                gt_d = gamma_t_h * delta
                d2_t = gt_d * gt_d
                if use_subquad_time:
                    d2_t = tl.div_rn(d2_t, 1.0 + tl.div_rn(delta, tau_h))
                d2_t = tl.where(scale_ok[:, None], d2_t, 0.0)
                d2_s = _scalar_distance_tile(
                    sq_base, sk_base, q_norm_ptr + bh64 * seq64, k_norm_ptr + bh64 * seq64,
                    i64, j64, i_mask, j_mask, d_s, bd_s, bm, bn, fast
                )
                d2_hat = d2_sem * inv_ds2[:, None] + d2_t + lam_s_h * d2_s
                m_i = tl.minimum(m_i, tl.min(tl.where(valid, d2_hat, _POS_INF), axis=1))

            # Pass 2: exact algebraic gap weights, value streams, and distance moments.
            inv_p = 1.0 / (1 << log2_power)
            z_i = tl.zeros((bm,), dtype=tl.float32)
            k_min_i = tl.zeros((bm,), dtype=tl.float32)
            md_acc = tl.zeros((bm,), dtype=tl.float32)
            md2_acc = tl.zeros((bm,), dtype=tl.float32)
            s_acc = tl.zeros((bm, bd_sv), dtype=tl.float32)
            v_acc = tl.zeros((bm, bd_v), dtype=tl.float32)
            for j_start in range(0, max_j, bn):
                j_idx = j_start + tl.arange(0, bn)
                j_mask = j_idx < seq_len
                j64 = j_idx.to(tl.int64)
                valid = i_mask[:, None] & j_mask[None, :] & (j_idx[None, :] <= i_idx[:, None])
                u_k = tl.load(
                    u_base + j64[:, None] * d_u + du_offs[None, :],
                    mask=j_mask[:, None] & du_mask[None, :],
                    other=0.0,
                )
                u_sq_j = tl.load(usq_base + j64, mask=j_mask, other=0.0)
                gram_u = _attention_dot(u_q, tl.trans(u_k), fast)
                raw_d2_u = u_sq_i[:, None] + u_sq_j[None, :] - 2.0 * gram_u
                d2_u = tl.where(
                    (i_idx[:, None] == j_idx[None, :]) | (raw_d2_u <= 0.0), 0.0, raw_d2_u
                )
                if use_bipolar:
                    udr_j = tl.load(udr_base + j64, mask=j_mask, other=0.0)
                    d2_sem = tl.maximum(
                        d2_u + r_sq_m + sign_h * 2.0 * (udr_i[:, None] - udr_j[None, :]), 0.0
                    )
                else:
                    d2_sem = d2_u
                delta = tl.maximum((i_idx[:, None] - j_idx[None, :]).to(tl.float32), 0.0)
                gt_d = gamma_t_h * delta
                d2_t = gt_d * gt_d
                if use_subquad_time:
                    d2_t = tl.div_rn(d2_t, 1.0 + tl.div_rn(delta, tau_h))
                d2_t = tl.where(scale_ok[:, None], d2_t, 0.0)
                d2_s = _scalar_distance_tile(
                    sq_base, sk_base, q_norm_ptr + bh64 * seq64, k_norm_ptr + bh64 * seq64,
                    i64, j64, i_mask, j_mask, d_s, bd_s, bm, bn, fast
                )
                d2_hat = d2_sem * inv_ds2[:, None] + d2_t + lam_s_h * d2_s

                gap = tl.where(valid, tl.maximum(d2_hat - m_i[:, None], 0.0), 0.0)
                u_gap = 1.0 + (beta_h * gap) * inv_p
                w = tl.div_rn(1.0, u_gap)
                for _ in tl.static_range(log2_power):
                    w *= w
                w = tl.where(valid, w, 0.0)
                z_i += tl.sum(w, axis=1)
                k_min_i += tl.sum(tl.where(valid & (d2_hat == m_i[:, None]), 1.0, 0.0), axis=1)
                pos = valid & (d2_hat > 1e-30)
                s_ij = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_hat, 1.0)), 0.0)
                d2_valid = tl.where(valid, d2_hat, 0.0)
                md_acc += tl.sum(w * s_ij, axis=1)
                md2_acc += tl.sum(w * d2_valid, axis=1)

                sv_k = tl.load(
                    sv_base + j64[:, None] * d_sv + dsv_offs[None, :],
                    mask=j_mask[:, None] & dsv_mask[None, :],
                    other=0.0,
                )
                if bf16_sv:
                    s_acc += _attention_dot(w, sv_k, bf16_sv)
                else:
                    s_acc += _attention_dot(w, sv_k, fast)
                vv_k = tl.load(
                    vv_base + j64[:, None] * d_v + dv_offs[None, :],
                    mask=j_mask[:, None] & dv_mask[None, :],
                    other=0.0,
                )
                v_acc += _attention_dot(w, vv_k, fast)

            inv_z = tl.where(i_mask, tl.div_rn(1.0, tl.where(i_mask, z_i, 1.0)), 0.0)
            vv_i = tl.load(
                vv_base + i64[:, None] * d_v + dv_offs[None, :],
                mask=i_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )
            s_out = s_acc * inv_z[:, None]
            v_out = v_acc * inv_z[:, None] - vv_i
            tl.store(
                s_agg_ptr + bh64 * seq64 * d_sv + i64[:, None] * d_sv + dsv_offs[None, :],
                s_out,
                mask=i_mask[:, None] & dsv_mask[None, :],
            )
            tl.store(
                v_agg_ptr + bh64 * seq64 * d_v + i64[:, None] * d_v + dv_offs[None, :],
                v_out,
                mask=i_mask[:, None] & dv_mask[None, :],
            )
            tl.store(mean_d_ptr + bh64 * seq64 + i64, md_acc * inv_z, mask=i_mask)
            tl.store(mean_d2_ptr + bh64 * seq64 + i64, md2_acc * inv_z, mask=i_mask)
            tl.store(d2_min_ptr + bh64 * seq64 + i64, m_i, mask=i_mask)
            tl.store(z_out_ptr + bh64 * seq64 + i64, z_i, mask=i_mask)
            tl.store(k_min_ptr + bh64 * seq64 + i64, k_min_i, mask=i_mask)

        @triton.jit
        def _flash_alg_attn_bwd_q_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            u_sq_ptr,
            u_dot_r_ptr,
            r_sq_ptr,
            d_scale_ptr,
            sq_ptr,
            sk_ptr,
            q_norm_ptr,
            k_norm_ptr,
            sv_ptr,
            v_vec_ptr,
            beta_ptr,
            gamma_t_ptr,
            tau_ptr,
            lam_s_ptr,
            d2_min_ptr,
            z_out_ptr,
            k_min_ptr,
            c_row_ptr,
            g_s_agg_ptr,
            g_v_agg_ptr,
            g_md_ptr,
            g_md2_ptr,
            tie_term_ptr,
            g_u_q_ptr,
            g_udr_q_ptr,
            g_rsq_row_ptr,
            g_dscale_row_ptr,
            g_sq_ptr,
            g_beta_row_ptr,
            g_gt_row_ptr,
            g_tau_row_ptr,
            g_lams_row_ptr,
            seq_len,
            n_heads,
            n_metric_heads,
            d_u: tl.constexpr,
            d_s: tl.constexpr,
            d_sv: tl.constexpr,
            d_v: tl.constexpr,
            bd_u: tl.constexpr,
            bd_s: tl.constexpr,
            bd_sv: tl.constexpr,
            bd_v: tl.constexpr,
            log2_power: tl.constexpr,
            use_bipolar: tl.constexpr,
            use_subquad_time: tl.constexpr,
            bf16_sv: tl.constexpr,
            fast: tl.constexpr,
            bm: tl.constexpr,
            bn: tl.constexpr,
        ):
            """Query-parallel zero-atomic 2-pass backward for Flash-Algebraic causal attention."""
            q_blk = tl.program_id(0)
            bh = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b_idx = bh // n_heads
            h_idx = bh % n_heads
            m_idx = (h_idx // 2) if use_bipolar else h_idx
            bm_idx = (zero64 + b_idx) * n_metric_heads + m_idx
            bh64 = zero64 + bh
            seq64 = zero64 + seq_len
            sign_h = tl.where((h_idx % 2) == 0, 1.0, -1.0)

            i_idx = q_blk * bm + tl.arange(0, bm)
            i_mask = i_idx < seq_len
            i64 = i_idx.to(tl.int64)
            du_offs = tl.arange(0, bd_u)
            ds_offs = tl.arange(0, bd_s)
            dsv_offs = tl.arange(0, bd_sv)
            dv_offs = tl.arange(0, bd_v)
            du_mask = du_offs < d_u
            ds_mask = ds_offs < d_s
            dsv_mask = dsv_offs < d_sv
            dv_mask = dv_offs < d_v

            u_base = u_ptr + bm_idx * seq64 * d_u
            usq_base = u_sq_ptr + bm_idx * seq64
            udr_base = u_dot_r_ptr + bm_idx * seq64
            ds_scale_base = d_scale_ptr + bm_idx * seq64
            sq_base = sq_ptr + bh64 * seq64 * d_s
            sk_base = sk_ptr + bh64 * seq64 * d_s
            sv_base = sv_ptr + bh64 * seq64 * d_sv
            vv_base = v_vec_ptr + bh64 * seq64 * d_v

            beta_h = tl.load(beta_ptr + h_idx)
            gamma_t_h = tl.load(gamma_t_ptr + h_idx)
            tau_h = tl.load(tau_ptr + h_idx)
            lam_s_h = tl.load(lam_s_ptr + h_idx)
            r_sq_m = tl.load(r_sq_ptr + m_idx) if use_bipolar else tl.full((), 0.0, dtype=tl.float32)

            u_q = tl.load(
                u_base + i64[:, None] * d_u + du_offs[None, :],
                mask=i_mask[:, None] & du_mask[None, :],
                other=0.0,
            )
            u_sq_i = tl.load(usq_base + i64, mask=i_mask, other=0.0)
            udr_i = (
                tl.load(udr_base + i64, mask=i_mask, other=0.0)
                if use_bipolar
                else tl.zeros((bm,), dtype=tl.float32)
            )
            d_scale_i = tl.load(ds_scale_base + i64, mask=i_mask, other=0.0)
            ds2_i = d_scale_i * d_scale_i
            scale_ok = ds2_i > 1e-30
            inv_ds2 = tl.where(scale_ok, tl.div_rn(1.0, tl.where(scale_ok, ds2_i, 1.0)), 0.0)

            sq_q_raw = tl.load(
                sq_base + i64[:, None] * d_s + ds_offs[None, :],
                mask=i_mask[:, None] & ds_mask[None, :],
                other=0.0,
            )

            m_i = tl.load(d2_min_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
            z_i = tl.load(z_out_ptr + bh64 * seq64 + i64, mask=i_mask, other=1.0)
            k_min_i = tl.load(k_min_ptr + bh64 * seq64 + i64, mask=i_mask, other=1.0)
            c_i = tl.load(c_row_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
            g_md_i = tl.load(g_md_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
            g_md2_i = tl.load(g_md2_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
            inv_z = tl.where(i_mask, tl.div_rn(1.0, tl.where(i_mask, z_i, 1.0)), 0.0)

            g_s_q = tl.load(
                g_s_agg_ptr + bh64 * seq64 * d_sv + i64[:, None] * d_sv + dsv_offs[None, :],
                mask=i_mask[:, None] & dsv_mask[None, :],
                other=0.0,
            )
            g_v_q = tl.load(
                g_v_agg_ptr + bh64 * seq64 * d_v + i64[:, None] * d_v + dv_offs[None, :],
                mask=i_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )

            inv_p = 1.0 / (1 << log2_power)
            max_j = tl.minimum(seq_len, (q_blk + 1) * bm)

            # Pass B1: compute row tie_term and g_beta_row.
            g_beta_acc = tl.zeros((bm,), dtype=tl.float32)
            s_gap_acc = tl.zeros((bm,), dtype=tl.float32)
            for j_start in range(0, max_j, bn):
                j_idx = j_start + tl.arange(0, bn)
                j_mask = j_idx < seq_len
                j64 = j_idx.to(tl.int64)
                valid = i_mask[:, None] & j_mask[None, :] & (j_idx[None, :] <= i_idx[:, None])
                u_k = tl.load(
                    u_base + j64[:, None] * d_u + du_offs[None, :],
                    mask=j_mask[:, None] & du_mask[None, :],
                    other=0.0,
                )
                u_sq_j = tl.load(usq_base + j64, mask=j_mask, other=0.0)
                gram_u = _attention_dot(u_q, tl.trans(u_k), fast)
                raw_d2_u = u_sq_i[:, None] + u_sq_j[None, :] - 2.0 * gram_u
                d2_u = tl.where(
                    (i_idx[:, None] == j_idx[None, :]) | (raw_d2_u <= 0.0), 0.0, raw_d2_u
                )
                if use_bipolar:
                    udr_j = tl.load(udr_base + j64, mask=j_mask, other=0.0)
                    d2_sem = tl.maximum(
                        d2_u + r_sq_m + sign_h * 2.0 * (udr_i[:, None] - udr_j[None, :]), 0.0
                    )
                else:
                    d2_sem = d2_u
                delta = tl.maximum((i_idx[:, None] - j_idx[None, :]).to(tl.float32), 0.0)
                gt_d = gamma_t_h * delta
                d2_t = gt_d * gt_d
                if use_subquad_time:
                    d2_t = tl.div_rn(d2_t, 1.0 + tl.div_rn(delta, tau_h))
                d2_t = tl.where(scale_ok[:, None], d2_t, 0.0)
                d2_s = _scalar_distance_tile(
                    sq_base, sk_base, q_norm_ptr + bh64 * seq64, k_norm_ptr + bh64 * seq64,
                    i64, j64, i_mask, j_mask, d_s, bd_s, bm, bn, fast
                )
                d2_hat = d2_sem * inv_ds2[:, None] + d2_t + lam_s_h * d2_s

                gap = tl.where(valid, tl.maximum(d2_hat - m_i[:, None], 0.0), 0.0)
                u_gap = 1.0 + (beta_h * gap) * inv_p
                w = tl.div_rn(1.0, u_gap)
                for _ in tl.static_range(log2_power):
                    w *= w
                w_valid = tl.where(valid, w, 0.0)
                alpha = w_valid * inv_z[:, None]

                sv_k = tl.load(
                    sv_base + j64[:, None] * d_sv + dsv_offs[None, :],
                    mask=j_mask[:, None] & dsv_mask[None, :],
                    other=0.0,
                )
                vv_k = tl.load(
                    vv_base + j64[:, None] * d_v + dv_offs[None, :],
                    mask=j_mask[:, None] & dv_mask[None, :],
                    other=0.0,
                )
                ga_v = _attention_dot(g_v_q, tl.trans(vv_k), fast)
                pos = valid & (d2_hat > 1e-30)
                s_ij = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_hat, 1.0)), 0.0)
                d2_valid = tl.where(valid, d2_hat, 0.0)
                ga_other = ga_v + g_md_i[:, None] * s_ij + g_md2_i[:, None] * d2_valid
                if bf16_sv:
                    g_s_scaled = g_s_q * inv_z[:, None]
                    gw_s = _attention_dot(g_s_scaled, tl.trans(sv_k), bf16_sv)
                    gw_total = gw_s + (ga_other - c_i[:, None]) * inv_z[:, None]
                    q_gap = tl.where(valid, tl.div_rn(w_valid * gw_total, u_gap), 0.0)
                else:
                    ga_s = _attention_dot(g_s_q, tl.trans(sv_k), fast)
                    ga_eff = tl.where(valid, ga_s + ga_other, 0.0)
                    q_gap = tl.where(valid, tl.div_rn(alpha * (ga_eff - c_i[:, None]), u_gap), 0.0)
                g_beta_acc -= tl.sum(q_gap * gap, axis=1)
                g_gap = tl.where(valid & (d2_hat > m_i[:, None]), -beta_h * q_gap, 0.0)
                s_gap_acc += tl.sum(g_gap, axis=1)

            tie_term_i = tl.div_rn(-s_gap_acc, tl.maximum(k_min_i, 1.0))
            tl.store(tie_term_ptr + bh64 * seq64 + i64, tie_term_i, mask=i_mask)
            tl.store(g_beta_row_ptr + bh64 * seq64 + i64, g_beta_acc, mask=i_mask)

            # Pass B2: accumulate query-side grads with exact tie_term_i.
            g_u_sum_j = tl.zeros((bm,), dtype=tl.float32)
            g_u_cross = tl.zeros((bm, bd_u), dtype=tl.float32)
            g_sq_acc = tl.zeros((bm, bd_s), dtype=tl.float32)
            k_local_offs = tl.arange(0, bn)
            g_udr_acc = tl.zeros((bm,), dtype=tl.float32)
            g_rsq_acc = tl.zeros((bm,), dtype=tl.float32)
            g_dscale_acc = tl.zeros((bm,), dtype=tl.float32)
            g_gt_acc = tl.zeros((bm,), dtype=tl.float32)
            g_tau_acc = tl.zeros((bm,), dtype=tl.float32)
            g_lams_acc = tl.zeros((bm,), dtype=tl.float32)

            for j_start in range(0, max_j, bn):
                j_idx = j_start + tl.arange(0, bn)
                j_mask = j_idx < seq_len
                j64 = j_idx.to(tl.int64)
                valid = i_mask[:, None] & j_mask[None, :] & (j_idx[None, :] <= i_idx[:, None])
                u_k = tl.load(
                    u_base + j64[:, None] * d_u + du_offs[None, :],
                    mask=j_mask[:, None] & du_mask[None, :],
                    other=0.0,
                )
                u_sq_j = tl.load(usq_base + j64, mask=j_mask, other=0.0)
                gram_u = _attention_dot(u_q, tl.trans(u_k), fast)
                raw_d2_u = u_sq_i[:, None] + u_sq_j[None, :] - 2.0 * gram_u
                d2_u = tl.where(
                    (i_idx[:, None] == j_idx[None, :]) | (raw_d2_u <= 0.0), 0.0, raw_d2_u
                )
                if use_bipolar:
                    udr_j = tl.load(udr_base + j64, mask=j_mask, other=0.0)
                    raw_d2_sem = d2_u + r_sq_m + sign_h * 2.0 * (udr_i[:, None] - udr_j[None, :])
                    d2_sem = tl.maximum(raw_d2_sem, 0.0)
                    sem_pos = raw_d2_sem > 0.0
                else:
                    d2_sem = d2_u
                    sem_pos = d2_u >= 0.0
                delta = tl.maximum((i_idx[:, None] - j_idx[None, :]).to(tl.float32), 0.0)
                gt_d = gamma_t_h * delta
                d2_t_lin = gt_d * gt_d
                if use_subquad_time:
                    denom_t = 1.0 + tl.div_rn(delta, tau_h)
                    d2_t = tl.div_rn(d2_t_lin, denom_t)
                else:
                    denom_t = tl.full((bm, bn), 1.0, dtype=tl.float32)
                    d2_t = d2_t_lin
                d2_t = tl.where(scale_ok[:, None], d2_t, 0.0)
                d2_s = _scalar_distance_tile(
                    sq_base, sk_base, q_norm_ptr + bh64 * seq64, k_norm_ptr + bh64 * seq64,
                    i64, j64, i_mask, j_mask, d_s, bd_s, bm, bn, fast
                )
                d2_sem_norm = d2_sem * inv_ds2[:, None]
                d2_hat = d2_sem_norm + d2_t + lam_s_h * d2_s

                gap = tl.where(valid, tl.maximum(d2_hat - m_i[:, None], 0.0), 0.0)
                u_gap = 1.0 + (beta_h * gap) * inv_p
                w = tl.div_rn(1.0, u_gap)
                for _ in tl.static_range(log2_power):
                    w *= w
                w_valid = tl.where(valid, w, 0.0)
                alpha = w_valid * inv_z[:, None]

                sv_k = tl.load(
                    sv_base + j64[:, None] * d_sv + dsv_offs[None, :],
                    mask=j_mask[:, None] & dsv_mask[None, :],
                    other=0.0,
                )
                vv_k = tl.load(
                    vv_base + j64[:, None] * d_v + dv_offs[None, :],
                    mask=j_mask[:, None] & dv_mask[None, :],
                    other=0.0,
                )
                ga_v = _attention_dot(g_v_q, tl.trans(vv_k), fast)
                pos = valid & (d2_hat > 1e-30)
                s_ij = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_hat, 1.0)), 0.0)
                inv_2s = tl.where(pos, tl.div_rn(0.5, tl.where(pos, s_ij, 1.0)), 0.0)
                d2_valid = tl.where(valid, d2_hat, 0.0)
                ga_other = ga_v + g_md_i[:, None] * s_ij + g_md2_i[:, None] * d2_valid
                gd_direct = tl.where(valid, alpha * (g_md2_i[:, None] + g_md_i[:, None] * inv_2s), 0.0)
                if bf16_sv:
                    g_s_scaled = g_s_q * inv_z[:, None]
                    gw_s = _attention_dot(g_s_scaled, tl.trans(sv_k), bf16_sv)
                    gw_total = gw_s + (ga_other - c_i[:, None]) * inv_z[:, None]
                    q_gap = tl.where(valid, tl.div_rn(w_valid * gw_total, u_gap), 0.0)
                else:
                    ga_s = _attention_dot(g_s_q, tl.trans(sv_k), fast)
                    ga_eff = tl.where(valid, ga_s + ga_other, 0.0)
                    q_gap = tl.where(valid, tl.div_rn(alpha * (ga_eff - c_i[:, None]), u_gap), 0.0)
                g_gap = tl.where(valid & (d2_hat > m_i[:, None]), -beta_h * q_gap, 0.0)
                g_d2_hat = (
                    gd_direct
                    + g_gap
                    + tl.where(valid & (d2_hat == m_i[:, None]), tie_term_i[:, None], 0.0)
                )

                g_d2_sem = tl.where(valid & scale_ok[:, None] & sem_pos, g_d2_hat * inv_ds2[:, None], 0.0)
                g_d2_u = tl.where(
                    (i_idx[:, None] != j_idx[None, :]) & (raw_d2_u > 0.0), g_d2_sem, 0.0
                )
                g_d2_s = tl.where(valid, g_d2_hat * lam_s_h, 0.0)

                g_u_sum_j += tl.sum(g_d2_u, axis=1)
                g_u_cross += _attention_dot(g_d2_u, u_k, fast)
                if fast:
                    partner = tl.load(
                        sk_base + j64[:, None] * d_s + ds_offs[None, :],
                        mask=j_mask[:, None] & ds_mask[None, :],
                        other=0.0,
                    )
                    g_sq_acc += tl.sum(g_d2_s, axis=1)[:, None] * sq_q_raw.to(tl.float32) - _attention_dot(
                        g_d2_s, partner, fast
                    )
                else:
                    for k_loc in range(bn):
                        j_cur = j_start + k_loc
                        j_cur64 = zero64 + j_cur
                        j_cur_ok = tl.full((bd_s,), j_cur, dtype=tl.int32) < seq_len
                        sk_row = tl.load(
                            sk_base + j_cur64 * d_s + ds_offs,
                            mask=ds_mask & j_cur_ok,
                            other=0.0,
                        )
                        w_col = tl.sum(tl.where(k_local_offs[None, :] == k_loc, g_d2_s, 0.0), axis=1)
                        g_sq_acc += w_col[:, None] * (sq_q_raw - sk_row[None, :])
                if use_bipolar:
                    s_sem = tl.sum(g_d2_sem, axis=1)
                    g_udr_acc += 2.0 * sign_h * s_sem
                    g_rsq_acc += s_sem
                g_dscale_acc += tl.sum(
                    tl.where(valid & scale_ok[:, None], g_d2_hat * d2_sem_norm, 0.0), axis=1
                )
                g_lams_acc += tl.sum(tl.where(valid, g_d2_hat * d2_s, 0.0), axis=1)
                if use_subquad_time:
                    g_gt_acc += tl.sum(
                        tl.where(
                            valid & scale_ok[:, None],
                            g_d2_hat * tl.div_rn(2.0 * gamma_t_h * delta * delta, denom_t),
                            0.0,
                        ),
                        axis=1,
                    )
                    g_tau_acc += tl.sum(
                        tl.where(
                            valid & scale_ok[:, None],
                            g_d2_hat * tl.div_rn(d2_t * delta, tau_h * tau_h * denom_t),
                            0.0,
                        ),
                        axis=1,
                    )
                else:
                    g_gt_acc += tl.sum(
                        tl.where(
                            valid & scale_ok[:, None],
                            g_d2_hat * (2.0 * gamma_t_h * delta * delta),
                            0.0,
                        ),
                        axis=1,
                    )

            g_u_q = 2.0 * (g_u_sum_j[:, None] * u_q - g_u_cross)
            g_sq = 2.0 * g_sq_acc
            g_dscale_final = tl.where(
                scale_ok,
                tl.div_rn(-2.0 * g_dscale_acc, tl.where(scale_ok, d_scale_i, 1.0)),
                0.0,
            )
            tl.store(
                g_u_q_ptr + bh64 * seq64 * d_u + i64[:, None] * d_u + du_offs[None, :],
                g_u_q,
                mask=i_mask[:, None] & du_mask[None, :],
            )
            tl.store(
                g_sq_ptr + bh64 * seq64 * d_s + i64[:, None] * d_s + ds_offs[None, :],
                g_sq,
                mask=i_mask[:, None] & ds_mask[None, :],
            )
            tl.store(g_udr_q_ptr + bh64 * seq64 + i64, g_udr_acc, mask=i_mask)
            tl.store(g_rsq_row_ptr + bh64 * seq64 + i64, g_rsq_acc, mask=i_mask)
            tl.store(g_dscale_row_ptr + bh64 * seq64 + i64, g_dscale_final, mask=i_mask)
            tl.store(g_gt_row_ptr + bh64 * seq64 + i64, g_gt_acc, mask=i_mask)
            tl.store(g_tau_row_ptr + bh64 * seq64 + i64, g_tau_acc, mask=i_mask)
            tl.store(g_lams_row_ptr + bh64 * seq64 + i64, g_lams_acc, mask=i_mask)

        @triton.jit
        def _flash_alg_attn_bwd_kv_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            u_sq_ptr,
            u_dot_r_ptr,
            r_sq_ptr,
            d_scale_ptr,
            sq_ptr,
            sk_ptr,
            q_norm_ptr,
            k_norm_ptr,
            sv_ptr,
            v_vec_ptr,
            beta_ptr,
            gamma_t_ptr,
            tau_ptr,
            lam_s_ptr,
            d2_min_ptr,
            z_out_ptr,
            c_row_ptr,
            tie_term_ptr,
            g_s_agg_ptr,
            g_v_agg_ptr,
            g_md_ptr,
            g_md2_ptr,
            g_sv_ptr,
            g_v_vec_ptr,
            g_sk_ptr,
            g_u_k_ptr,
            g_udr_k_ptr,
            seq_len,
            n_heads,
            n_metric_heads,
            d_u: tl.constexpr,
            d_s: tl.constexpr,
            d_sv: tl.constexpr,
            d_v: tl.constexpr,
            bd_u: tl.constexpr,
            bd_s: tl.constexpr,
            bd_sv: tl.constexpr,
            bd_v: tl.constexpr,
            log2_power: tl.constexpr,
            use_bipolar: tl.constexpr,
            use_subquad_time: tl.constexpr,
            bf16_sv: tl.constexpr,
            fast: tl.constexpr,
            bm: tl.constexpr,
            bn: tl.constexpr,
        ):
            """Key/value-parallel zero-atomic 1-pass backward for Flash-Algebraic causal attention."""
            k_blk = tl.program_id(0)
            bh = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b_idx = bh // n_heads
            h_idx = bh % n_heads
            m_idx = (h_idx // 2) if use_bipolar else h_idx
            bm_idx = (zero64 + b_idx) * n_metric_heads + m_idx
            bh64 = zero64 + bh
            seq64 = zero64 + seq_len
            sign_h = tl.where((h_idx % 2) == 0, 1.0, -1.0)

            j_idx = k_blk * bn + tl.arange(0, bn)
            j_mask = j_idx < seq_len
            j64 = j_idx.to(tl.int64)
            du_offs = tl.arange(0, bd_u)
            ds_offs = tl.arange(0, bd_s)
            dsv_offs = tl.arange(0, bd_sv)
            dv_offs = tl.arange(0, bd_v)
            du_mask = du_offs < d_u
            ds_mask = ds_offs < d_s
            dsv_mask = dsv_offs < d_sv
            dv_mask = dv_offs < d_v

            u_base = u_ptr + bm_idx * seq64 * d_u
            usq_base = u_sq_ptr + bm_idx * seq64
            udr_base = u_dot_r_ptr + bm_idx * seq64
            ds_scale_base = d_scale_ptr + bm_idx * seq64
            sq_base = sq_ptr + bh64 * seq64 * d_s
            sk_base = sk_ptr + bh64 * seq64 * d_s
            sv_base = sv_ptr + bh64 * seq64 * d_sv
            vv_base = v_vec_ptr + bh64 * seq64 * d_v

            beta_h = tl.load(beta_ptr + h_idx)
            gamma_t_h = tl.load(gamma_t_ptr + h_idx)
            tau_h = tl.load(tau_ptr + h_idx)
            lam_s_h = tl.load(lam_s_ptr + h_idx)
            r_sq_m = tl.load(r_sq_ptr + m_idx) if use_bipolar else tl.full((), 0.0, dtype=tl.float32)

            u_k = tl.load(
                u_base + j64[:, None] * d_u + du_offs[None, :],
                mask=j_mask[:, None] & du_mask[None, :],
                other=0.0,
            )
            u_sq_j = tl.load(usq_base + j64, mask=j_mask, other=0.0)
            udr_j = (
                tl.load(udr_base + j64, mask=j_mask, other=0.0)
                if use_bipolar
                else tl.zeros((bn,), dtype=tl.float32)
            )
            sk_k_raw = tl.load(
                sk_base + j64[:, None] * d_s + ds_offs[None, :],
                mask=j_mask[:, None] & ds_mask[None, :],
                other=0.0,
            )
            sv_k = tl.load(
                sv_base + j64[:, None] * d_sv + dsv_offs[None, :],
                mask=j_mask[:, None] & dsv_mask[None, :],
                other=0.0,
            )
            vv_k = tl.load(
                vv_base + j64[:, None] * d_v + dv_offs[None, :],
                mask=j_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )

            g_sv_acc = tl.zeros((bn, bd_sv), dtype=tl.float32)
            g_vv_acc = tl.zeros((bn, bd_v), dtype=tl.float32)
            g_u_sum_i = tl.zeros((bn,), dtype=tl.float32)
            g_u_cross = tl.zeros((bn, bd_u), dtype=tl.float32)
            g_sk_acc = tl.zeros((bn, bd_s), dtype=tl.float32)
            q_local_offs = tl.arange(0, bm)
            g_udr_k_acc = tl.zeros((bn,), dtype=tl.float32)

            inv_p = 1.0 / (1 << log2_power)
            start_i = (k_blk * bn // bm) * bm
            for i_start in range(start_i, seq_len, bm):
                i_idx = i_start + tl.arange(0, bm)
                i_mask = i_idx < seq_len
                i64 = i_idx.to(tl.int64)
                valid = i_mask[:, None] & j_mask[None, :] & (j_idx[None, :] <= i_idx[:, None])

                u_q = tl.load(
                    u_base + i64[:, None] * d_u + du_offs[None, :],
                    mask=i_mask[:, None] & du_mask[None, :],
                    other=0.0,
                )
                u_sq_i = tl.load(usq_base + i64, mask=i_mask, other=0.0)
                gram_u = _attention_dot(u_q, tl.trans(u_k), fast)
                raw_d2_u = u_sq_i[:, None] + u_sq_j[None, :] - 2.0 * gram_u
                d2_u = tl.where(
                    (i_idx[:, None] == j_idx[None, :]) | (raw_d2_u <= 0.0), 0.0, raw_d2_u
                )
                if use_bipolar:
                    udr_i = tl.load(udr_base + i64, mask=i_mask, other=0.0)
                    raw_d2_sem = d2_u + r_sq_m + sign_h * 2.0 * (udr_i[:, None] - udr_j[None, :])
                    d2_sem = tl.maximum(raw_d2_sem, 0.0)
                    sem_pos = raw_d2_sem > 0.0
                else:
                    d2_sem = d2_u
                    sem_pos = d2_u >= 0.0

                d_scale_i = tl.load(ds_scale_base + i64, mask=i_mask, other=0.0)
                ds2_i = d_scale_i * d_scale_i
                scale_ok = ds2_i > 1e-30
                inv_ds2 = tl.where(scale_ok, tl.div_rn(1.0, tl.where(scale_ok, ds2_i, 1.0)), 0.0)
                delta = tl.maximum((i_idx[:, None] - j_idx[None, :]).to(tl.float32), 0.0)
                gt_d = gamma_t_h * delta
                d2_t = gt_d * gt_d
                if use_subquad_time:
                    d2_t = tl.div_rn(d2_t, 1.0 + tl.div_rn(delta, tau_h))
                d2_t = tl.where(scale_ok[:, None], d2_t, 0.0)

                d2_s = _scalar_distance_tile(
                    sq_base, sk_base, q_norm_ptr + bh64 * seq64, k_norm_ptr + bh64 * seq64,
                    i64, j64, i_mask, j_mask, d_s, bd_s, bm, bn, fast
                )
                d2_hat = d2_sem * inv_ds2[:, None] + d2_t + lam_s_h * d2_s

                m_i = tl.load(d2_min_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
                z_i = tl.load(z_out_ptr + bh64 * seq64 + i64, mask=i_mask, other=1.0)
                c_i = tl.load(c_row_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
                tie_i = tl.load(tie_term_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
                g_md_i = tl.load(g_md_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
                g_md2_i = tl.load(g_md2_ptr + bh64 * seq64 + i64, mask=i_mask, other=0.0)
                inv_z = tl.where(i_mask, tl.div_rn(1.0, tl.where(i_mask, z_i, 1.0)), 0.0)

                gap = tl.where(valid, tl.maximum(d2_hat - m_i[:, None], 0.0), 0.0)
                u_gap = 1.0 + (beta_h * gap) * inv_p
                w = tl.div_rn(1.0, u_gap)
                for _ in tl.static_range(log2_power):
                    w *= w
                w_valid = tl.where(valid, w, 0.0)
                alpha = w_valid * inv_z[:, None]

                g_s_q = tl.load(
                    g_s_agg_ptr + bh64 * seq64 * d_sv + i64[:, None] * d_sv + dsv_offs[None, :],
                    mask=i_mask[:, None] & dsv_mask[None, :],
                    other=0.0,
                )
                g_v_q = tl.load(
                    g_v_agg_ptr + bh64 * seq64 * d_v + i64[:, None] * d_v + dv_offs[None, :],
                    mask=i_mask[:, None] & dv_mask[None, :],
                    other=0.0,
                )
                if fast:
                    g_vv_acc += _attention_dot(tl.trans(w_valid), g_v_q * inv_z[:, None], fast)
                else:
                    g_vv_acc += _attention_dot(tl.trans(alpha), g_v_q, fast)
                ga_v = _attention_dot(g_v_q, tl.trans(vv_k), fast)

                pos = valid & (d2_hat > 1e-30)
                s_ij = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2_hat, 1.0)), 0.0)
                inv_2s = tl.where(pos, tl.div_rn(0.5, tl.where(pos, s_ij, 1.0)), 0.0)
                d2_valid = tl.where(valid, d2_hat, 0.0)
                ga_other = ga_v + g_md_i[:, None] * s_ij + g_md2_i[:, None] * d2_valid
                gd_direct = tl.where(valid, alpha * (g_md2_i[:, None] + g_md_i[:, None] * inv_2s), 0.0)
                if bf16_sv:
                    g_s_scaled = g_s_q * inv_z[:, None]
                    g_sv_acc += _attention_dot(tl.trans(w_valid), g_s_scaled, bf16_sv)
                    gw_s = _attention_dot(g_s_scaled, tl.trans(sv_k), bf16_sv)
                    gw_total = gw_s + (ga_other - c_i[:, None]) * inv_z[:, None]
                    q_gap = tl.where(valid, tl.div_rn(w_valid * gw_total, u_gap), 0.0)
                else:
                    g_sv_acc += _attention_dot(tl.trans(alpha), g_s_q, fast)
                    ga_s = _attention_dot(g_s_q, tl.trans(sv_k), fast)
                    ga_eff = tl.where(valid, ga_s + ga_other, 0.0)
                    q_gap = tl.where(valid, tl.div_rn(alpha * (ga_eff - c_i[:, None]), u_gap), 0.0)
                g_gap = tl.where(valid & (d2_hat > m_i[:, None]), -beta_h * q_gap, 0.0)
                g_d2_hat = (
                    gd_direct
                    + g_gap
                    + tl.where(valid & (d2_hat == m_i[:, None]), tie_i[:, None], 0.0)
                )

                g_d2_sem = tl.where(valid & scale_ok[:, None] & sem_pos, g_d2_hat * inv_ds2[:, None], 0.0)
                g_d2_u = tl.where(
                    (i_idx[:, None] != j_idx[None, :]) & (raw_d2_u > 0.0), g_d2_sem, 0.0
                )
                g_d2_s = tl.where(valid, g_d2_hat * lam_s_h, 0.0)

                g_u_sum_i += tl.sum(g_d2_u, axis=0)
                g_u_cross += _attention_dot(tl.trans(g_d2_u), u_q, fast)
                if fast:
                    partner = tl.load(
                        sq_base + i64[:, None] * d_s + ds_offs[None, :],
                        mask=i_mask[:, None] & ds_mask[None, :],
                        other=0.0,
                    )
                    g_sk_acc += tl.sum(g_d2_s, axis=0)[:, None] * sk_k_raw.to(tl.float32) - _attention_dot(
                        tl.trans(g_d2_s), partner, fast
                    )
                else:
                    for q_loc in range(bm):
                        i_cur = i_start + q_loc
                        i_cur64 = zero64 + i_cur
                        i_cur_ok = tl.full((bd_s,), i_cur, dtype=tl.int32) < seq_len
                        sq_row = tl.load(
                            sq_base + i_cur64 * d_s + ds_offs,
                            mask=ds_mask & i_cur_ok,
                            other=0.0,
                        )
                        w_row = tl.sum(tl.where(q_local_offs[:, None] == q_loc, g_d2_s, 0.0), axis=0)
                        g_sk_acc += w_row[:, None] * (sk_k_raw - sq_row[None, :])
                if use_bipolar:
                    g_udr_k_acc -= 2.0 * sign_h * tl.sum(g_d2_sem, axis=0)

            g_v_agg_j = tl.load(
                g_v_agg_ptr + bh64 * seq64 * d_v + j64[:, None] * d_v + dv_offs[None, :],
                mask=j_mask[:, None] & dv_mask[None, :],
                other=0.0,
            )
            g_u_k = 2.0 * (g_u_sum_i[:, None] * u_k - g_u_cross)
            g_sk = 2.0 * g_sk_acc
            tl.store(
                g_sv_ptr + bh64 * seq64 * d_sv + j64[:, None] * d_sv + dsv_offs[None, :],
                g_sv_acc,
                mask=j_mask[:, None] & dsv_mask[None, :],
            )
            tl.store(
                g_v_vec_ptr + bh64 * seq64 * d_v + j64[:, None] * d_v + dv_offs[None, :],
                g_vv_acc - g_v_agg_j,
                mask=j_mask[:, None] & dv_mask[None, :],
            )
            tl.store(
                g_sk_ptr + bh64 * seq64 * d_s + j64[:, None] * d_s + ds_offs[None, :],
                g_sk,
                mask=j_mask[:, None] & ds_mask[None, :],
            )
            tl.store(
                g_u_k_ptr + bh64 * seq64 * d_u + j64[:, None] * d_u + du_offs[None, :],
                g_u_k,
                mask=j_mask[:, None] & du_mask[None, :],
            )
            tl.store(g_udr_k_ptr + bh64 * seq64 + j64, g_udr_k_acc, mask=j_mask)


def _f32_scalar(val: float) -> float:  # pragma: no cover
    """Round a Python float to exact IEEE-754 float32 value matching ATen scalar casts."""
    return ctypes.c_float(val).value


def launch_segment_scan(x: Tensor, starts: Tensor, *, reverse: bool) -> Tensor:  # pragma: no cover
    """Scan contiguous (batch, coordinates, length) rows, resetting on label changes."""
    batch, width, length = x.shape
    out = torch.empty_like(x)
    _ = _segment_scan_kernel[(batch * width,)](
        x, starts, out, width, length, triton.next_power_of_2(length), reverse,
    )
    return out


def pack_readout(x: Tensor) -> Tensor:  # pragma: no cover
    """Split contiguous FP32 readout operands once for reuse by both GEMMs."""
    if not FAST_HOPPER.get():
        return x
    planes = x.new_empty((2, *x.shape), dtype=torch.bfloat16)
    _ = _readout_mm_pack_kernel[(triton.cdiv(x.numel(), 1024),)](x, planes, x.numel())
    return planes


def launch_readout_mm(  # noqa: PLR0913 # pragma: no cover
    a: Tensor, b: Tensor, out: Tensor, *, trans_a: bool = False, trans_b: bool = False,
    accumulate: bool = False,
) -> None:
    """Multiply a bounded readout panel, optionally accumulating into the vocabulary gradient."""
    m, n = out.shape
    if a.dtype == torch.bfloat16:
        compensated = a.ndim == 3
        # dPoints has only 80 output tiles at 1280 x 512. Split its long
        # vocabulary reduction, with a fixed reduction order and no atomics.
        k = a.shape[-2 if trans_a else -1]
        splits = 8 if not (trans_a or trans_b or accumulate) and k >= 8192 else 1
        dst = out if splits == 1 else out.new_empty((splits, m, n))
        # Scalar loads for odd strides require a narrower tile to avoid spills.
        bn = 64 if n % 16 or (m if trans_a else k) % 16 else 128
        _ = _readout_mm_bf16_kernel[(triton.cdiv(m, 64), triton.cdiv(n, bn), splits)](
            a, b, dst, m, n, k, trans_a, trans_b, accumulate, splits, bn,
            compensated, 32 if compensated else 64, num_stages=3,
        )
        if splits > 1:
            _ = torch.sum(dst, dim=0, out=out)
        return
    _ = _readout_mm_kernel[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
        a, b, out, m, n, a.shape[0 if trans_a else 1], trans_a, trans_b, accumulate,
        "tf32x3" if FAST_HOPPER.get() else "ieee", num_stages=2,
    )


def launch_hopper_muon_pack(  # pragma: no cover
    grads: list[Tensor], buffers: list[Tensor], momentum: float, *, nesterov: bool,
) -> tuple[Tensor, Tensor]:
    """Update contiguous FP32 momentum and directly pack normalized-GEMM inputs."""
    block = 1024
    size = grads[0].numel()
    blocks = triton.cdiv(size, block)
    packed = grads[0].new_empty((len(grads), *grads[0].shape), dtype=torch.bfloat16)
    partial = grads[0].new_empty((len(grads), blocks))
    for i, (g, buf) in enumerate(zip(grads, buffers, strict=True)):
        _ = _hopper_muon_pack_kernel[(blocks,)](
            g, buf, packed[i], partial[i], size, momentum, nesterov, block, enable_fp_fusion=True,
        )
    return packed, partial.sum(dim=1).sqrt().view(-1, 1, 1)


def launch_strict_adamw(  # noqa: PLR0913 # pragma: no cover
    tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    total_chunks: int,
    scalars: tuple[float, float, float, float, float, float, float, float],
    *,
    use_wd: bool,
    b1_small: bool,
    grad_scale: Tensor | None = None,
    block_size: int = ADAMW_BLOCK_SIZE,
) -> None:
    """Launch strict IEEE-754 multi-tensor Triton AdamW with optional fused gradient clip scale."""
    f32_s = tuple(_f32_scalar(v) for v in scalars)
    gs_buf = grad_scale.reshape(()).contiguous() if grad_scale is not None else tables[4]
    with torch.cuda.device(tables[0].device):
        _ = _strict_adamw_kernel[(total_chunks,)](
            *tables,
            gs_buf,
            *f32_s,
            use_wd=int(use_wd),
            b1_small=int(b1_small),
            use_grad_scale=int(grad_scale is not None),
            block_size=block_size,
            enable_fp_fusion=False,
        )


def launch_causal_prefix_mean_d2_fwd(u_3d: Tensor) -> Tensor:  # pragma: no cover
    """Launch exact O(L) Welford causal prefix mean squared pairwise distance kernel."""
    bsz, seq_len, d_dim = u_3d.shape
    bd = min(256, max(32, int(triton.next_power_of_2(d_dim))))
    n_d_tiles = int(triton.cdiv(d_dim, bd))
    if n_d_tiles == 1:
        out = torch.empty((bsz, seq_len), device=u_3d.device, dtype=u_3d.dtype)
        _ = _causal_prefix_mean_d2_fwd_kernel[(bsz, 1)](
            u_3d, out, seq_len, d_dim, 1, bd=bd, enable_fp_fusion=False
        )
        return out
    partial = torch.empty((bsz, n_d_tiles, seq_len), device=u_3d.device, dtype=u_3d.dtype)
    _ = _causal_prefix_mean_d2_fwd_kernel[(bsz, n_d_tiles)](
        u_3d, partial, seq_len, d_dim, n_d_tiles, bd=bd, enable_fp_fusion=False
    )
    return partial.sum(dim=1)


def launch_causal_prefix_mean_d2_bwd(u_3d: Tensor, g_out_2d: Tensor) -> Tensor:  # pragma: no cover
    """Launch exact O(L) centered reverse-suffix backward for causal prefix variance scan."""
    bsz, seq_len, d_dim = u_3d.shape
    bd = min(128, max(32, int(triton.next_power_of_2(d_dim))))
    n_d_tiles = int(triton.cdiv(d_dim, bd))
    mu_tmp = torch.empty_like(u_3d)
    gu = torch.empty_like(u_3d)
    _ = _causal_prefix_mean_d2_bwd_kernel[(bsz, n_d_tiles)](
        u_3d, g_out_2d.contiguous(), mu_tmp, gu, seq_len, d_dim, bd=bd, enable_fp_fusion=False
    )
    return gu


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
    if seq_len <= 2048:
        block_n = max(32, int(triton.next_power_of_2(seq_len)))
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
            enable_fp_fusion=False,
        )
    else:
        _ = _alg_gap_weights_stats_tiled_fwd_kernel[(n_rows,)](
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
            block_n=1024,
            enable_fp_fusion=False,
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
    if seq_len <= 2048:
        block_n = max(32, int(triton.next_power_of_2(seq_len)))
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
            enable_fp_fusion=False,
        )
    else:
        _ = _alg_gap_weights_stats_tiled_bwd_kernel[(n_rows,)](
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
            block_n=1024,
            enable_fp_fusion=False,
        )
    g_beta = row_g_beta.view(-1, n_heads, rows_per_head).sum(dim=(0, 2))
    return g_d2, g_beta


def launch_vocab_alg_gap_nll_fwd(  # noqa: PLR0914 # pragma: no cover
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
    norm_bias_lambda: float = 0.0,
    tie_grad: Tensor | None = None,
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
        k_min if tie_grad is None else tie_grad,
        vocab_size,
        _f32_scalar(norm_bias_lambda),
        log2_power=log2_power,
        block_v=4096 if FAST_HOPPER.get() and vocab_size == 4096 else 1024,
        enable_fp_fusion=FAST_HOPPER.get(),
        use_norm_bias=int(use_nb),
        save_tie_grad=tie_grad is not None,
    )
    return nll.mean(), d2_min, z_out, k_min


def launch_vocab_alg_gap_nll_bwd(  # noqa: PLR0913, PLR0914 # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    g_out: Tensor,
    *,
    log2_power: int,
    norm_bias_lambda: float = 0.0,
    tie_grad: Tensor | None = None,
    fast_hopper: bool | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch fused vocabulary squared-distance + algebraic-gap NLL analytic backward kernel.

    `fast_hopper` defaults to the current `FAST_HOPPER` scope; autograd passes the forward's.
    """
    fast = FAST_HOPPER.get() if fast_hopper is None else fast_hopper
    dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, d2_min, z_out, k_min = saved
    n_rows, vocab_size = dot_2d.shape
    dev = dot_2d.device
    dt = dot_2d.dtype
    use_nb = abs(norm_bias_lambda) > 0.0
    bf16_dot = tie_grad is not None
    g_dot = torch.empty_like(dot_2d, dtype=torch.bfloat16 if bf16_dot else dt)
    g_e_mat = torch.empty_like(dot_2d) if use_nb or bf16_dot else g_dot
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
        k_min if tie_grad is None else tie_grad,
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
        block_v=4096 if fast and vocab_size == 4096 else 1024,
        enable_fp_fusion=fast,
        use_norm_bias=int(use_nb),
        bf16_dot=bf16_dot,
    )
    g_e_sq = g_e_mat.sum(dim=0) if use_nb or bf16_dot else (-0.5) * g_dot.sum(dim=0)
    return g_dot, g_p_sq, g_e_sq, row_g_denom.sum(), row_g_gamma.sum()


def launch_rational_swiglu_packed(
    ab: Tensor, grad: Tensor | None = None, *, bf16_output: bool = False
) -> Tensor:  # pragma: no cover
    """Round only the final store when feeding a BF16 GEMM operand."""
    width = ab.shape[-1] // 2
    # One 128-bit vector per thread on the aligned mixed forward. The
    # derivative has more live temporaries, so keep its smaller block.
    wide = ab.dtype == torch.bfloat16 and grad is None
    block = min(1024 if wide else 512, triton.next_power_of_2(width))
    grid = (ab.numel() // (2 * width) * triton.cdiv(width, block),)
    dtype = torch.bfloat16 if bf16_output else ab.dtype
    if grad is None:
        out = ab.new_empty((*ab.shape[:-1], width), dtype=dtype)
        _ = _rational_swiglu_packed_fwd_kernel[grid](ab, out, width, block, enable_fp_fusion=ab.dtype == torch.bfloat16)
    else:
        out = torch.empty_like(ab, dtype=dtype)
        _ = _rational_swiglu_packed_bwd_kernel[grid](
            ab, grad.contiguous(), out, width, block, enable_fp_fusion=ab.dtype == torch.bfloat16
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
        d_dim, causal, True, bm=bm, bd=bd, num_warps=warps, enable_fp_fusion=False,  # noqa: FBT003
    )
    _ = _exact_pairwise_dist_sq_bwd_one_kernel[grid_k](
        k_3d, q_3d, grad_out_3d, g_k, l_k, l_q, batch_stride, q_stride, k_stride,
        d_dim, causal, False, bm=bm, bd=bd, num_warps=warps, enable_fp_fusion=False,  # noqa: FBT003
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


def launch_geom_equiv_block_fwd(  # noqa: PLR0914 # pragma: no cover
    inputs: tuple[
        Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
    ],
    *,
    has_dg: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Launch fused register-resident GeometricEquivariantBlock forward kernel."""
    x_3d, vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d = inputs
    n_tok, num_ch, dim_n = x_3d.shape
    hid_ch = int(w1.shape[0])
    h_pad = max(16, int(triton.next_power_of_2(hid_ch)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    mixed = vc_3d.dtype == torch.bfloat16
    tok_blk = 1 if mixed else 8
    x_out = torch.empty_like(x_3d)
    cos_out = x_3d.new_empty((n_tok, hid_ch))
    nu_out = x_3d.new_empty((n_tok, hid_ch))
    grid = (int(triton.cdiv(n_tok, tok_blk)),)
    _ = _geom_equiv_block_fwd_kernel[grid](
        x_3d,
        vc_3d,
        w1,
        w2,
        w3,
        g1_w,
        g1_b,
        g2_w,
        res_alpha,
        dg1_2d if has_dg else g1_w,
        dg2_2d if has_dg else g1_w,
        x_out,
        cos_out,
        nu_out,
        n_tok,
        num_ch=num_ch,
        hid_ch=hid_ch,
        dim_n=dim_n,
        h_pad=h_pad,
        n_pad=n_pad,
        has_dg=int(has_dg),
        tok_blk=tok_blk,
        mixed=mixed,
        num_warps=2 if mixed else 4,
        enable_fp_fusion=mixed,
    )
    return x_out, cos_out, nu_out


def launch_geom_equiv_block_bwd(  # noqa: PLR0914 # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    grads: tuple[Tensor, Tensor | None, Tensor | None],
    *,
    has_dg: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch deterministic recomputing backward for fused GeometricEquivariantBlock."""
    vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d = saved
    gx_out_3d, g_cos_2d, g_nu_2d = grads
    n_tok, num_ch, dim_n = vc_3d.shape
    hid_ch = int(w1.shape[0])
    c_pad = max(8, int(triton.next_power_of_2(num_ch)))
    h_pad = max(16, int(triton.next_power_of_2(hid_ch)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    mixed = vc_3d.dtype == torch.bfloat16
    if mixed:
        c_pad = 16
    tok_blk = 1 if mixed else 16
    n_ctas = int(triton.cdiv(n_tok, tok_blk))
    g_vc = torch.empty_like(vc_3d)
    g_dg1 = dg1_2d.new_empty((n_tok, hid_ch)) if has_dg else vc_3d.new_empty((0, hid_ch))
    g_dg2 = dg2_2d.new_empty((n_tok, hid_ch)) if has_dg else vc_3d.new_empty((0, hid_ch))
    part_gw1 = w1.new_empty((n_ctas, hid_ch, num_ch))
    part_gw2 = w2.new_empty((n_ctas, hid_ch, num_ch))
    part_gw3 = w3.new_empty((n_ctas, num_ch, hid_ch))
    part_gg1w = g1_w.new_empty((n_ctas, hid_ch))
    part_gg1b = g1_b.new_empty((n_ctas, hid_ch))
    part_gg2w = g2_w.new_empty((n_ctas, hid_ch))
    part_gra = res_alpha.new_empty((n_ctas,))
    _ = _geom_equiv_block_bwd_kernel[(n_ctas,)](
        vc_3d,
        w1,
        w2,
        w3,
        g1_w,
        g1_b,
        g2_w,
        res_alpha,
        dg1_2d if has_dg else g1_w,
        dg2_2d if has_dg else g1_w,
        gx_out_3d.contiguous(),
        g_cos_2d.contiguous() if g_cos_2d is not None else g1_w,
        g_nu_2d.contiguous() if g_nu_2d is not None else g1_w,
        g_vc,
        g_dg1 if has_dg else g1_w,
        g_dg2 if has_dg else g1_w,
        part_gw1,
        part_gw2,
        part_gw3,
        part_gg1w,
        part_gg1b,
        part_gg2w,
        part_gra,
        n_tok,
        num_ch=num_ch,
        hid_ch=hid_ch,
        dim_n=dim_n,
        c_pad=c_pad,
        h_pad=h_pad,
        n_pad=n_pad,
        has_dg=int(has_dg),
        has_g_cos=int(g_cos_2d is not None),
        has_g_nu=int(g_nu_2d is not None),
        tok_blk=tok_blk,
        mixed=mixed,
        num_warps=4,
        enable_fp_fusion=mixed,
    )
    return (
        g_vc,
        part_gw1.sum(dim=0),
        part_gw2.sum(dim=0),
        part_gw3.sum(dim=0),
        part_gg1w.sum(dim=0),
        part_gg1b.sum(dim=0),
        part_gg2w.sum(dim=0),
        part_gra.sum(),
        g_dg1,
        g_dg2,
    )


# Cap pair scratch at 32M entries (512 MiB in backward). Nothing quadratic
# survives a layer. The original streaming implementation covers other shapes.
_HOPPER_PAIRS = 1 << 25


def hopper_staged(  # noqa: PLR0913 # pragma: no cover
    u: Tensor, q: Tensor, sv: Tensor, vec: Tensor, *, bipolar: bool, subquad: bool, mixed: bool,
) -> bool:
    """Whether the shared-Gram Hopper path supports this configuration."""
    _, heads, length, ds = q.shape
    return (
        bipolar and subquad and mixed and q.dtype == torch.bfloat16
        and u.dtype == sv.dtype == vec.dtype == torch.bfloat16
        and length % 64 == 0 and 64 <= length <= 2048
        and heads * length * length <= _HOPPER_PAIRS
        and u.shape[-1] == 256 and vec.shape[-1] == 128
        and (ds, sv.shape[-1]) in {(96, 192), (128, 256)}
    )


def _hopper_gram(  # noqa: PLR0913, PLR0917 # pragma: no cover
    left: Tensor, right: Tensor, out: Tensor, z: Tensor, mode: str, starts: Tensor | None,
) -> None:
    batch, heads, length, width = left.shape
    _ = _hopper_gram_kernel[(length // 64, length // 64, batch * heads)](
        left, right, out, z, z if starts is None else starts, 0 if starts is None else heads,
        length, width, mode, 32 if width % 64 else 64,
        num_warps=4, num_stages=3, enable_fp_fusion=True,
    )


def _hopper_apply(  # noqa: PLR0913, PLR0917 # pragma: no cover
    matrix: Tensor, x: Tensor, y: Tensor, z: Tensor, out: Tensor, starts: Tensor | None, *,
    transpose: bool = False, distance: bool = False, vector: bool = False,
) -> None:
    batch, heads, length, width = out.shape
    # Two key blocks at L=128 cannot use a third pipeline stage.
    bn = 128 if width % 128 == 0 else (32 if width % 64 else 64)
    _ = _hopper_apply_kernel[(length // 64, width // bn, batch * heads)](
        matrix, x, y, z, out, z if starts is None else starts, 0 if starts is None else heads,
        length, width, transpose, distance, vector, y.shape[1] != heads, bn,
        num_warps=4, num_stages=2 if length <= 128 else 3, enable_fp_fusion=True,
    )


class _HopperBackward(NamedTuple):
    """Linear-size inputs and destinations shared across pair chunks."""

    gs_scaled: Tensor
    gv: Tensor
    gv_scaled: Tensor
    gm: Tensor
    gm2: Tensor
    c: Tensor
    guq: Tensor
    guk: Tensor
    gq: Tensor
    gk: Tensor
    gsv: Tensor
    gvec: Tensor
    params: Tensor
    cols: Tensor


def _hopper_pairs(  # noqa: PLR0913, PLR0914 # pragma: no cover
    inputs: tuple[Tensor, ...], norms: tuple[Tensor, ...], stats: tuple[Tensor, ...],
    power: int, backward: _HopperBackward | None = None, *, starts: Tensor | None = None,
) -> None:
    """Reuse one chunk of pair scratch across batches, including both sides of backward."""
    u, scale, q, k, sv, vec, beta, gamma, tau, lam = inputs
    usq, udr, rsq, qq, kk = norms
    s, v, md, md2, low, z, ties = stats
    batch, heads, length, _ = q.shape
    chunk = min(batch, _HOPPER_PAIRS // (heads * length * length))
    gram_u = beta.new_empty((chunk, heads // 2, length, length))
    gram_s = beta.new_empty((chunk, heads, length, length))
    weights = gram_s.new_empty(gram_s.shape, dtype=torch.bfloat16)
    gw = torch.empty_like(gram_s) if backward else gram_s
    gsem = torch.empty_like(gram_s) if backward else gram_s
    for start in range(0, batch, chunk):
        sl = slice(start, start + chunk)
        size = q[sl].shape[0]
        packed = starts[sl] if starts is not None and length > 256 else None
        _hopper_gram(u[sl], u[sl], gram_u, z[sl], "gram", packed)
        _hopper_gram(q[sl], k[sl], gram_s, z[sl], "gram", packed)
        if backward is not None:
            c, gm, gm2 = backward.c, backward.gm, backward.gm2
            _hopper_gram(backward.gs_scaled[sl], sv[sl], gw, z[sl], "gram", packed)
            _hopper_gram(backward.gv[sl], vec[sl], gw, z[sl], "vector", packed)
            rows = backward.params[:, sl]
        else:
            c = gm = gm2 = rows = z
        full = triton.next_power_of_2(length)
        for block in ((256, full) if packed is not None else (full,)):
            group = 8 if packed is not None and block > 256 else 1
            _ = _hopper_rows_kernel[(size * heads * length // group,)](
                gram_u, gram_s, weights, usq[sl], udr[sl], rsq, scale[sl], qq[sl], kk[sl],
                beta, gamma, tau, lam, md[sl], md2[sl], low[sl], z[sl], ties[sl],
                gw, c[sl], gm[sl], gm2[sl], gsem, rows, z.numel(),
                z if starts is None else starts[sl], starts is not None, heads, length, block,
                power, backward is not None, num_warps=1 if block <= 256 else (4 if block <= 1024 else 8),
                enable_fp_fusion=True,
            )
        if backward is not None:
            if packed is None:
                _ = torch.sum(gsem[:size], dim=2, out=backward.cols[sl])
            else:
                _ = _hopper_rows_column_sum_kernel[(length // 64, size * heads)](
                    gsem, backward.cols[sl], packed, heads, length,
                )
            _hopper_apply(gw, u[sl], u[sl], z[sl], backward.guq[sl], packed, distance=True)
            _hopper_apply(gw, u[sl], u[sl], z[sl], backward.guk[sl], packed, distance=True, transpose=True)
            _hopper_apply(gram_s, q[sl], k[sl], z[sl], backward.gq[sl], packed, distance=True)
            _hopper_apply(gram_s, k[sl], q[sl], z[sl], backward.gk[sl], packed, distance=True, transpose=True)
            _hopper_apply(weights, backward.gs_scaled[sl], backward.gs_scaled[sl], z[sl], backward.gsv[sl], packed, transpose=True)
            _hopper_apply(weights, backward.gv[sl], backward.gv_scaled[sl], z[sl], backward.gvec[sl], packed, transpose=True, vector=True)
        else:
            _hopper_apply(weights, sv[sl], sv[sl], z[sl], s[sl], packed)
            _hopper_apply(weights, vec[sl], vec[sl], z[sl], v[sl], packed, vector=True)


def _flash_norms(  # pragma: no cover
    u: Tensor, role: Tensor, q: Tensor, k: Tensor, *, bipolar: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if q.dtype != torch.bfloat16:
        usq = (u * u).sum(dim=-1)
        udr = (u * role[None, :, None, :]).sum(dim=-1) if bipolar else usq
        return usq, udr, usq, usq
    batch, heads, length, ds = q.shape
    du = u.shape[-1]
    usq = u.new_empty(u.shape[:-1], dtype=torch.float32)
    udr = torch.empty_like(usq) if bipolar else usq
    qq = usq.new_empty(q.shape[:-1])
    kk = torch.empty_like(qq)
    _ = _flash_norms_kernel[(int(triton.cdiv(length, 8)), batch * heads)](
        u, role, q, k, usq, udr, qq, kk, length, u.shape[1], du, ds,
        triton.next_power_of_2(du), triton.next_power_of_2(ds), bipolar, enable_fp_fusion=True,
    )
    return usq, udr, qq, kk


def launch_flash_alg_attn_fwd(  # noqa: PLR0913, PLR0914 # pragma: no cover
    inputs: tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ],
    *,
    log2_power: int,
    use_bipolar: bool,
    use_subquad_time: bool,
    bf16_sv: bool,
    starts: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch causal algebraic attention with either staged or streaming pair evaluation."""
    u_c, r_pos, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s = inputs
    bsz, n_heads, seq_len, d_sv = sv.shape
    n_metric_heads = int(u_c.shape[1])
    d_u = int(u_c.shape[-1])
    d_s = int(sq_c.shape[-1])
    d_v = int(v_vec.shape[-1])
    bd_u = max(16, int(triton.next_power_of_2(d_u)))
    bd_sv = max(16, int(triton.next_power_of_2(d_sv)))
    bd_v = max(16, int(triton.next_power_of_2(d_v)))

    fast = sq_c.dtype == torch.bfloat16
    u_sq, u_dot_r, q_norm, k_norm = _flash_norms(u_c, r_pos, sq_c, sk_c, bipolar=use_bipolar)
    r_sq = (r_pos * r_pos).sum(dim=-1) if use_bipolar else beta

    s_agg = beta.new_empty(sv.shape)
    v_agg = beta.new_empty(v_vec.shape)
    mean_d = beta.new_empty((bsz, n_heads, seq_len))
    mean_d2 = beta.new_empty((bsz, n_heads, seq_len))
    d2_min = beta.new_empty((bsz, n_heads, seq_len))
    z_out = beta.new_empty((bsz, n_heads, seq_len))
    k_min = beta.new_empty((bsz, n_heads, seq_len))

    if hopper_staged(u_c, sq_c, sv, v_vec, bipolar=use_bipolar, subquad=use_subquad_time, mixed=bf16_sv):
        _hopper_pairs(
            (u_c, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s),
            (u_sq, u_dot_r, r_sq, q_norm, k_norm),
            (s_agg, v_agg, mean_d, mean_d2, d2_min, z_out, k_min), log2_power, starts=starts,
        )
        return s_agg, v_agg, mean_d, mean_d2, d2_min, z_out, k_min

    bm, bn = (16, 16) if max(bd_u, bd_sv) >= 512 else (16, 32)
    warps = 8 if max(bd_u, bd_sv) >= 512 else 4
    if fast:
        bm, bn, warps = 32, 32, 8
    grid = (int(triton.cdiv(seq_len, bm)), bsz * n_heads)
    _ = _flash_alg_attn_fwd_kernel[grid](
        u_c,
        u_sq,
        u_dot_r,
        r_sq,
        d_scale_m,
        sq_c,
        sk_c,
        q_norm,
        k_norm,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        d2_min,
        z_out,
        k_min,
        seq_len,
        n_heads,
        n_metric_heads,
        d_u=d_u,
        d_s=d_s,
        d_sv=d_sv,
        d_v=d_v,
        bd_u=bd_u,
        bd_s=max(16, int(triton.next_power_of_2(d_s))),
        bd_sv=bd_sv,
        bd_v=bd_v,
        log2_power=log2_power,
        use_bipolar=int(use_bipolar),
        use_subquad_time=int(use_subquad_time),
        bf16_sv=int(bf16_sv),
        fast=fast,
        bm=bm,
        bn=bn,
        num_warps=warps,
        num_stages=1 if fast else 2,
        enable_fp_fusion=fast,
    )
    return s_agg, v_agg, mean_d, mean_d2, d2_min, z_out, k_min


def launch_flash_alg_attn_bwd(  # noqa: PLR0913, PLR0914, PLR0915 # pragma: no cover
    saved: tuple[
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ],
    grads: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
    use_bipolar: bool,
    use_subquad_time: bool,
    bf16_sv: bool,
    starts: Tensor | None = None,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
]:
    """Launch the atomic-free staged or streaming algebraic attention backward."""
    (
        u_c,
        r_pos,
        d_scale_m,
        sq_c,
        sk_c,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        d2_min,
        z_out,
        k_min,
    ) = saved
    g_s_agg, g_v_agg, g_md, g_md2 = grads
    bsz, n_heads, seq_len, d_sv = sv.shape
    n_metric_heads = int(u_c.shape[1])
    d_u = int(u_c.shape[-1])
    d_s = int(sq_c.shape[-1])
    d_v = int(v_vec.shape[-1])
    bd_u = max(16, int(triton.next_power_of_2(d_u)))
    bd_s = max(16, int(triton.next_power_of_2(d_s)))
    bd_sv = max(16, int(triton.next_power_of_2(d_sv)))
    bd_v = max(16, int(triton.next_power_of_2(d_v)))

    fast = sq_c.dtype == torch.bfloat16
    u_sq, u_dot_r, q_norm, k_norm = _flash_norms(u_c, r_pos, sq_c, sk_c, bipolar=use_bipolar)
    r_sq = (r_pos * r_pos).sum(dim=-1) if use_bipolar else beta

    # Exact O(L) row-dot c_i = <g_s_agg, s_agg> + <g_v_agg, v_agg + v_vec> + g_md*mean_d + g_md2*mean_d2.
    staged = hopper_staged(u_c, sq_c, sv, v_vec, bipolar=use_bipolar, subquad=use_subquad_time, mixed=bf16_sv)
    gs_scaled = torch.empty_like(sv) if staged else sv
    gv_scaled = torch.empty_like(v_vec) if staged else v_vec
    if fast:
        c_row = torch.empty_like(mean_d)
        _ = _flash_row_dot_kernel[(int(triton.cdiv(c_row.numel(), 8)),)](
            g_s_agg, s_agg, g_v_agg, v_agg, v_vec, g_md, mean_d, g_md2, mean_d2,
            c_row, c_row.numel(), d_sv, d_v, bd_sv, bd_v, z_out, gs_scaled, gv_scaled, staged, enable_fp_fusion=True,
        )
    else:
        c_row = (
            (g_s_agg * s_agg).sum(dim=-1)
            + (g_v_agg * (v_agg + v_vec)).sum(dim=-1)
            + g_md * mean_d
            + g_md2 * mean_d2
        ).contiguous()

    if staged:
        g_u_q = beta.new_empty((bsz, n_heads, seq_len, d_u))
        g_u_k = torch.empty_like(g_u_q)
        g_sq, g_sk = torch.empty_like(sq_c), torch.empty_like(sk_c)
        g_sv, g_v_vec = torch.empty_like(sv), torch.empty_like(v_vec)
        params = beta.new_empty((6, bsz, n_heads, seq_len))
        cols = torch.empty_like(mean_d)
        _hopper_pairs(
            (u_c, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s),
            (u_sq, u_dot_r, r_sq, q_norm, k_norm),
            (s_agg, v_agg, mean_d, mean_d2, d2_min, z_out, k_min), log2_power,
            _HopperBackward(
                gs_scaled, g_v_agg, gv_scaled, g_md, g_md2, c_row,
                g_u_q, g_u_k, g_sq, g_sk, g_sv, g_v_vec, params, cols,
            ), starts=starts,
        )
        g_u_c = torch.empty_like(u_c)
        partial = beta.new_empty((bsz, n_metric_heads, seq_len // 16, d_u))
        _ = _hopper_bipolar_kernel[(seq_len // 16, bsz * n_metric_heads)](
            u_c, r_pos, g_u_q, g_u_k, params[0], cols, g_u_c, partial,
            seq_len, d_u, n_metric_heads, enable_fp_fusion=True,
        )
        g_rsq = params[0].view(bsz, n_metric_heads, 2, seq_len).sum(dim=(0, 2, 3))
        g_role = partial.sum(dim=(0, 2)) + 2.0 * g_rsq[:, None] * r_pos
        g_scale = params[1].view(bsz, n_metric_heads, 2, seq_len).sum(dim=2)
        gb, gg, gt, gl = (t.clone() for t in params[2:].sum(dim=(1, 3)).unbind())
        return g_u_c, g_role, g_scale, g_sq, g_sk, g_sv, g_v_vec, gb, gg, gt, gl

    tie_term = beta.new_empty((bsz, n_heads, seq_len))
    g_u_q = beta.new_empty((bsz, n_heads, seq_len, d_u))
    g_udr_q = beta.new_empty((bsz, n_heads, seq_len))
    g_rsq_row = beta.new_empty((bsz, n_heads, seq_len))
    g_dscale_row = beta.new_empty((bsz, n_heads, seq_len))
    g_sq = sq_c.new_empty(sq_c.shape)
    g_beta_row = beta.new_empty((bsz, n_heads, seq_len))
    g_gt_row = beta.new_empty((bsz, n_heads, seq_len))
    g_tau_row = beta.new_empty((bsz, n_heads, seq_len))
    g_lams_row = beta.new_empty((bsz, n_heads, seq_len))

    bm_q, bn_q = (16, 16) if max(bd_u, bd_sv) >= 512 else (16, 32)
    warps_q = 8 if max(bd_u, bd_sv) >= 512 else 4
    if fast:
        bm_q, bn_q, warps_q = 16, 16, 8
    _ = _flash_alg_attn_bwd_q_kernel[(int(triton.cdiv(seq_len, bm_q)), bsz * n_heads)](
        u_c,
        u_sq,
        u_dot_r,
        r_sq,
        d_scale_m,
        sq_c,
        sk_c,
        q_norm,
        k_norm,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        d2_min,
        z_out,
        k_min,
        c_row,
        g_s_agg,
        g_v_agg,
        g_md,
        g_md2,
        tie_term,
        g_u_q,
        g_udr_q,
        g_rsq_row,
        g_dscale_row,
        g_sq,
        g_beta_row,
        g_gt_row,
        g_tau_row,
        g_lams_row,
        seq_len,
        n_heads,
        n_metric_heads,
        d_u=d_u,
        d_s=d_s,
        d_sv=d_sv,
        d_v=d_v,
        bd_u=bd_u,
        bd_s=bd_s,
        bd_sv=bd_sv,
        bd_v=bd_v,
        log2_power=log2_power,
        use_bipolar=int(use_bipolar),
        use_subquad_time=int(use_subquad_time),
        bf16_sv=int(bf16_sv),
        fast=fast,
        bm=bm_q,
        bn=bn_q,
        num_warps=warps_q,
        num_stages=1 if fast else 2,
        enable_fp_fusion=fast,
    )

    g_sv = sv.new_empty(sv.shape)
    g_v_vec = v_vec.new_empty(v_vec.shape)
    g_sk = sk_c.new_empty(sk_c.shape)
    g_u_k = beta.new_empty((bsz, n_heads, seq_len, d_u))
    g_udr_k = beta.new_empty((bsz, n_heads, seq_len))

    bm_k, bn_k = (16, 16) if max(bd_u, bd_sv) >= 512 else (32, 16)
    if fast:
        bm_k, bn_k = 16, 16
    _ = _flash_alg_attn_bwd_kv_kernel[(int(triton.cdiv(seq_len, bn_k)), bsz * n_heads)](
        u_c,
        u_sq,
        u_dot_r,
        r_sq,
        d_scale_m,
        sq_c,
        sk_c,
        q_norm,
        k_norm,
        sv,
        v_vec,
        beta,
        gamma_t,
        tau,
        lam_s,
        d2_min,
        z_out,
        c_row,
        tie_term,
        g_s_agg,
        g_v_agg,
        g_md,
        g_md2,
        g_sv,
        g_v_vec,
        g_sk,
        g_u_k,
        g_udr_k,
        seq_len,
        n_heads,
        n_metric_heads,
        d_u=d_u,
        d_s=d_s,
        d_sv=d_sv,
        d_v=d_v,
        bd_u=bd_u,
        bd_s=bd_s,
        bd_sv=bd_sv,
        bd_v=bd_v,
        log2_power=log2_power,
        use_bipolar=int(use_bipolar),
        use_subquad_time=int(use_subquad_time),
        bf16_sv=int(bf16_sv),
        fast=fast,
        bm=bm_k,
        bn=bn_k,
        num_warps=8,
        num_stages=1 if fast else 2,
        enable_fp_fusion=fast,
    )

    g_u_head = g_u_q + g_u_k
    if use_bipolar:
        g_u_m = g_u_head.view(bsz, n_metric_heads, 2, seq_len, d_u).sum(dim=2)
        g_udr_m = (g_udr_q + g_udr_k).view(bsz, n_metric_heads, 2, seq_len).sum(dim=2)
        g_u_c = g_u_m + g_udr_m.unsqueeze(-1) * r_pos.view(1, n_metric_heads, 1, d_u)
        g_rsq_m = g_rsq_row.view(bsz, n_metric_heads, 2, seq_len).sum(dim=(0, 2, 3))
        g_r_pos = (g_udr_m.unsqueeze(-1) * u_c).sum(dim=(0, 2)) + 2.0 * g_rsq_m.unsqueeze(-1) * r_pos
        g_d_scale_m = g_dscale_row.view(bsz, n_metric_heads, 2, seq_len).sum(dim=2)
    else:
        g_u_c = g_u_head
        g_r_pos = torch.zeros_like(r_pos)
        g_d_scale_m = g_dscale_row

    return (
        g_u_c.to(u_c.dtype),
        g_r_pos,
        g_d_scale_m,
        g_sq,
        g_sk,
        g_sv,
        g_v_vec,
        g_beta_row.sum(dim=(0, 2)),
        g_gt_row.sum(dim=(0, 2)),
        g_tau_row.sum(dim=(0, 2)),
        g_lams_row.sum(dim=(0, 2)),
    )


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
