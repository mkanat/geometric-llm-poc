"""Reference and fast Hopper Triton CUDA kernels for ARO training and inference.

Triton itself is imported conditionally behind `try: import triton` so CPU-only
environments (including local unit tests and typechecking) have zero Triton dependency.
"""

# Triton's `@triton.jit` AST compiler evaluates parameter annotations as runtime globals and
# rejects non-`tl.constexpr` annotations; all Python launchers below are strictly typed by basedpyright.
# ruff: noqa: ANN001

from __future__ import annotations

import ast
import ctypes
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import torch

PURE_FORWARD_TRITON_KERNEL_NAMES: tuple[str, ...] = (
    "_segment_combine",
    "_segment_scan_kernel",
    "_readout_mm_kernel",
    "_readout_mm_pack_kernel",
    "_readout_mm_bf16_kernel",
    "_rational_horner",
    "_rational_swiglu_packed_fwd_kernel",
    "_geom_channel_inputs",
    "_geom_equiv_block_fwd_kernel",
    "_hopper_query_stop",
    "_hopper_pad_row",
    "_hopper_gram_kernel",
    "_hopper_apply_kernel",
    "_hopper_rows_kernel",
    "_hopper_row",
    "_hopper_rows_tiled_kernel",
    "_hopper_dot_acc",
    "_flash_norms_kernel",
)
# Transcendental math, matched on the last name of any call chain (`tl.exp`, `tl.math.exp2`,
# `libdevice.expf`, `tl.extra.cuda.libdevice.fast_logf`, a bare imported `exp`, ...).
_PROHIBITED_TRITON_OP = re.compile(
    r"(?:fast_)?(?:exp|exp2|exp10|expm1|log|log2|log10|log1p|logb|pow|"
    + r"sin|cos|tan|sinpi|cospi|sinh|cosh|tanh|asin|acos|atan|atan2|asinh|acosh|atanh|"
    + r"sigmoid|softmax|erf|erfc|erfinv|erfcinv|lgamma|tgamma)f?"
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
    _hopper_rows_tiled_kernel: _TritonLauncher
    _hopper_bipolar_kernel: _TritonLauncher
    _flash_norms_kernel: _TritonLauncher
    _flash_row_dot_kernel: _TritonLauncher
    _vocab_alg_gap_nll_fwd_kernel: _TritonLauncher
    _vocab_alg_gap_nll_bwd_kernel: _TritonLauncher
    _vocab_alg_gap_nll_bwd_tiled_kernel: _TritonLauncher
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
            log2_power: tl.constexpr,
            block_v: tl.constexpr,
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
                tile_min = tl.min(tl.where(v_mask, d2, _POS_INF), axis=0)
                d2_min = tl.minimum(d2_min, tile_min)

            power = 1.0 * (1 << log2_power)
            scale = gam * (1.0 / (1 << log2_power))
            z_sum = tl.full((), 0.0, dtype=tl.float32)
            k_min = tl.full((), 0.0, dtype=tl.float32)
            moment = tl.full((), 0.0, dtype=tl.float32)
            tgt_x = tl.full((), 0.0, dtype=tl.float32)
            for v_off in range(0, vocab_size, block_v):
                v_idx = v_off + tl.arange(0, block_v)
                v_mask = v_idx < vocab_size
                dot_v = tl.load(dot_ptr + row_base + v_idx, mask=v_mask, other=0.0)
                e_v = tl.load(e_sq_ptr + v_idx, mask=v_mask, other=0.0)
                dist = tl.maximum(p_i + e_v - 2.0 * dot_v, 0.0)
                d2 = tl.where(den_ok, tl.div_rn(dist, safe_den), 0.0)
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
                z_sum += tl.sum(tl.where(v_mask, w, 0.0), axis=0)
                k_min += tl.sum(tl.where(v_mask & (d2 == d2_min), 1.0, 0.0), axis=0)
                if not save_tie_grad:
                    tgt_x += tl.sum(tl.where(v_mask & (v_idx == tgt), x, 0.0), axis=0)

            if save_tie_grad:
                # Gather the one target directly instead of reducing two
                # one-hot vectors across every vocabulary tile.
                safe_tgt = tl.where((tgt >= 0) & (tgt < vocab_size), tgt, 0)
                target_dot = tl.load(dot_ptr + row_base + safe_tgt)
                target_e = tl.load(e_sq_ptr + safe_tgt)
                target_dist = tl.maximum(p_i + target_e - 2.0 * target_dot, 0.0)
                target_d2 = tl.where(den_ok, tl.div_rn(target_dist, safe_den), 0.0)
                tgt_x = tl.maximum(target_d2 - d2_min, 0.0) * scale
                target_inv = tl.where(target_d2 > d2_min, tl.div_rn(1.0, 1.0 + tgt_x), 0.0)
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
            log2_power: tl.constexpr,
            block_v: tl.constexpr,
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
                if bf16_dot:
                    # Feed both GEMMs directly, preserving unrounded norm gradients.
                    tl.store(g_e_mat_ptr + row_base + v_idx, tl.where(tgt_valid, g_raw, nan_f32), mask=v_mask)
                r_psq += tl.sum(g_raw, axis=0)

            tgt_valid_row = (tgt >= 0) & (tgt < vocab_size)
            nan_row = tl.full((), float("nan"), dtype=tl.float32)
            tl.store(g_p_sq_ptr + row, tl.where(tgt_valid_row, r_psq, nan_row))
            tl.store(row_g_denom_ptr + row, tl.where(tgt_valid_row, r_den, nan_row))
            tl.store(row_g_gamma_ptr + row, tl.where(tgt_valid_row, r_gam, nan_row))

        @triton.jit
        def _vocab_alg_gap_nll_bwd_tiled_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            dot_ptr,
            p_sq_ptr,
            e_sq_ptr,
            denom_ptr,
            targets_ptr,
            gamma_ptr,
            d2_min_ptr,
            z_out_ptr,
            tie_grad_ptr,
            g_out_ptr,
            g_dot_ptr,
            g_e_part_ptr,
            g_p_sq_part_ptr,
            row_g_denom_part_ptr,
            row_g_gamma_part_ptr,
            n_rows,
            n_rows_f,
            vocab_size,
            n_v_tiles,
            log2_power: tl.constexpr,
            block_v: tl.constexpr,
            row_group: tl.constexpr,
        ):
            """2D tiled BF16-dot readout backward: eliminates full `(n_rows, V)` `g_e_mat` scratch."""
            gid = tl.program_id(0)
            vid = tl.program_id(1)
            v_idx = vid * block_v + tl.arange(0, block_v)
            v_mask = v_idx < vocab_size
            e_v = tl.load(e_sq_ptr + v_idx, mask=v_mask, other=0.0)
            den = tl.load(denom_ptr)
            gam = tl.load(gamma_ptr)
            c_row = tl.div_rn(tl.load(g_out_ptr), n_rows_f)
            den_ok = tl.abs(den) > 1e-30
            safe_den = tl.where(den_ok, den, 1.0)
            power = 1.0 * (1 << log2_power)
            inv_p = 1.0 / (1 << log2_power)
            scale = gam * inv_p
            nan_f32 = tl.full((), float("nan"), dtype=tl.float32)

            acc_ge = tl.zeros((block_v,), dtype=tl.float32)
            base_row = gid * row_group
            for r_off in range(row_group):
                row = base_row + r_off
                if row < n_rows:
                    p_i = tl.load(p_sq_ptr + row)
                    tgt = tl.load(targets_ptr + row)
                    d2_min = tl.load(d2_min_ptr + row)
                    z_raw = tl.load(z_out_ptr + row)
                    tie_term = c_row * tl.load(tie_grad_ptr + row)
                    z_ge1 = z_raw >= 1.0
                    inv_zc = tl.div_rn(1.0, tl.maximum(z_raw, 1.0))
                    row_base = row.to(tl.int64) * vocab_size
                    dot_v = tl.load(dot_ptr + row_base + v_idx, mask=v_mask, other=0.0)
                    raw = p_i + e_v - 2.0 * dot_v
                    dist = tl.maximum(raw, 0.0)
                    d2 = tl.where(den_ok, tl.div_rn(dist, safe_den), 0.0)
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
                    r_gam = tl.sum(tl.where(v_mask, g_x * gap * inv_p, 0.0), axis=0)
                    g_gap = tl.where(v_mask & (d2 > d2_min), g_x * scale, 0.0)
                    g_d = g_gap - tl.where(v_mask & (d2 == d2_min), tie_term, 0.0)
                    g_dist = tl.where(den_ok, tl.div_rn(g_d, safe_den), 0.0)
                    r_den = -tl.sum(
                        tl.where(v_mask, tl.where(den_ok, g_d * tl.div_rn(d2, safe_den), 0.0), 0.0),
                        axis=0,
                    )
                    g_raw = tl.where(v_mask & (raw > 0.0), g_dist, 0.0)
                    tgt_valid = (tgt >= 0) & (tgt < vocab_size)
                    g_dot_v = tl.where(tgt_valid, -2.0 * g_raw, nan_f32)
                    tl.store(g_dot_ptr + row_base + v_idx, g_dot_v, mask=v_mask)
                    acc_ge += tl.where(tgt_valid, g_raw, nan_f32)
                    r_psq = tl.sum(g_raw, axis=0)
                    part_off = row.to(tl.int64) * n_v_tiles + vid
                    tl.store(g_p_sq_part_ptr + part_off, tl.where(tgt_valid, r_psq, nan_f32))
                    tl.store(row_g_denom_part_ptr + part_off, tl.where(tgt_valid, r_den, nan_f32))
                    tl.store(row_g_gamma_part_ptr + part_off, tl.where(tgt_valid, r_gam, nan_f32))
            tl.store(g_e_part_ptr + gid.to(tl.int64) * vocab_size + v_idx, acc_ge, mask=v_mask)

        @triton.jit
        def _geom_channel_inputs(  # noqa: ANN202, PLR0913, PLR0917
            vc_ptr,
            w1_ptr,
            w2_ptr,
            w3_ptr,
            num_ch: tl.constexpr,
            hid_ch: tl.constexpr,
            dim_n: tl.constexpr,
            n_pad: tl.constexpr,
        ):
            # Pad channels and hidden rows to 16 in registers for BF16 tensor cores.
            # No transposed activation or hidden vector reaches global memory.
            r = tl.arange(0, 16)
            d = tl.arange(0, n_pad)
            vc_mask = (r[:, None] < num_ch) & (d[None, :] < dim_n)
            vc = tl.load(vc_ptr + r[:, None] * dim_n + d[None, :], vc_mask, 0.0)
            w12_off = r[:, None] * num_ch + r[None, :]
            w12_mask = (r[:, None] < hid_ch) & (r[None, :] < num_ch)
            w1 = tl.load(w1_ptr + w12_off, w12_mask, 0.0).to(tl.bfloat16)
            w2 = tl.load(w2_ptr + w12_off, w12_mask, 0.0).to(tl.bfloat16)
            w3_mask = (r[:, None] < num_ch) & (r[None, :] < hid_ch)
            w3 = tl.load(w3_ptr + r[:, None] * hid_ch + r[None, :], w3_mask, 0.0).to(tl.bfloat16)
            u = _hopper_dot_acc(w1, vc, tl.zeros((16, n_pad), tl.float32))
            k = _hopper_dot_acc(w2, vc, tl.zeros((16, n_pad), tl.float32))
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
                        _vc, _w1, _w2, w3, u, k = _geom_channel_inputs(
                            vc_tok_base, w1_ptr, w2_ptr, w3_ptr, num_ch, hid_ch, dim_n, n_pad
                        )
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
                    dg1 = tl.load(dg1_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                    dg2 = tl.load(dg2_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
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
                        z_live = tl.where(h_mask[:, None], z, 0.0)
                        dx = _hopper_dot_acc(w3, z_live.to(tl.bfloat16), tl.zeros((16, n_pad), tl.float32))
                        idx = h_offs[:, None] * dim_n + n_offs[None, :]
                        live = (h_offs[:, None] < num_ch) & n_mask[None, :]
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
        def _geom_equiv_block_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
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
                        _vc, w1, w2, w3, u, k = _geom_channel_inputs(
                            vc_tok_base, w1_ptr, w2_ptr, w3_ptr, num_ch, hid_ch, dim_n, n_pad
                        )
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
                    dg1 = tl.load(dg1_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
                    dg2 = tl.load(dg2_ptr + tok64 * stride_h + h_offs, mask=h_mask, other=0.0)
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
                        idx = c_offs[:, None] * dim_n + n_offs[None, :]
                        c_live = c_mask[:, None] & n_mask[None, :]
                        gx = tl.load(gx_tok_base + idx, c_live, 0.0)
                        z16 = tl.where(h_mask[:, None], z, 0.0).to(tl.bfloat16)
                        dx = _hopper_dot_acc(w3, z16, tl.zeros((16, n_pad), tl.float32))
                        acc_gra += tl.sum(gx * dx)
                        dy = (gx * res_alpha).to(tl.bfloat16)
                        acc_gw3 = _hopper_dot_acc(dy, tl.trans(z16), acc_gw3)
                        g_z = _hopper_dot_acc(tl.trans(w3), dy, tl.zeros((16, n_pad), tl.float32))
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
                    in_clamp = (raw_cos >= -1.0) & (raw_cos <= 1.0)
                    g_raw_cos = tl.where(in_clamp, g_cos, 0.0)
                    g_dot = g_raw_cos * inv_den
                    g_nu_cos = tl.where(den_ok, -g_raw_cos * raw_cos * inv_nu, 0.0)
                    g_nk_cos = tl.where(den_ok, -g_raw_cos * raw_cos * inv_nk, 0.0)
                    g_nu = g_nu_in + g_nu_rho + g_nu_cos
                    g_nk = g_nk_rho + g_nk_cos

                    g_u = g1[:, None] * g_z + g_dot[:, None] * k + (g_nu * inv_nu)[:, None] * u
                    g_k = c2[:, None] * g_z + g_dot[:, None] * u + (g_nk * inv_nk)[:, None] * k

                    if mixed:
                        du = tl.where(h_mask[:, None], g_u, 0.0).to(tl.bfloat16)
                        dk = tl.where(h_mask[:, None], g_k, 0.0).to(tl.bfloat16)
                        dvc = _hopper_dot_acc(tl.trans(w1), du, tl.zeros((16, n_pad), tl.float32))
                        dvc = _hopper_dot_acc(tl.trans(w2), dk, dvc)
                        tl.store(gvc_tok_base + idx, dvc, c_live)
                        for ch in tl.static_range(num_ch):
                            vc_c = tl.load(vc_tok_base + ch * dim_n + n_offs, mask=n_mask, other=0.0).to(tl.float32)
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
            gsem, cols, starts, packed_heads: tl.constexpr, length: tl.constexpr,
        ):
            # Sum only the causal tiles written by rows (and reachable under packed docs).
            m = tl.program_id(0)
            bh = tl.program_id(1)
            stop = _hopper_query_stop(starts, bh // packed_heads, m, length) if packed_heads else length
            j = m * 64 + tl.arange(0, 64)
            acc = tl.zeros((64,), tl.float32)
            for k in range(m * 64, stop, 64):
                row = bh * length + k + tl.arange(0, 64)
                acc += tl.sum(tl.load(gsem + row[:, None] * length + j[None, :]).to(tl.float32), axis=0)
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
            # The apply kernels read complete 64-column tiles, including
            # earlier documents in this query tile and the causal tail.
            i = row % length
            first = tl.load(labels + i // 64 * 64).to(tl.int32)
            # A half-tile shift leaves 32 zero columns on each side.
            lane = tl.arange(0, 64)
            for k in range(first // 64 * 64, begin // 64 * 64, 64):
                pad = row * length + k + lane
                tl.store(weights + pad, 0.0)
                if backward:
                    tl.store(gram_s + pad, 0.0)
                    tl.store(gw + pad, 0.0)
                    tl.store(gsem + pad, 0.0)
            if begin % 64 != 0:
                pad = row * length + begin - 32 + lane + tl.where(lane < 32, 0, 128)
                tl.store(weights + pad, 0.0)
                if backward:
                    tl.store(gram_s + pad, 0.0)
                    tl.store(gw + pad, 0.0)
                    tl.store(gsem + pad, 0.0)

        @triton.jit
        def _hopper_rows_kernel(  # noqa: ANN202, PLR0913, PLR0917
            gram_u, gram_s, weights, usq, udr, rsq, scale, qq, kk, beta, gamma, tau, lam,
            md, md2, z, gw, c, gm, gm2, gsem, row_params, stride, starts, packed: tl.constexpr,
            heads: tl.constexpr, length: tl.constexpr, block: tl.constexpr,
            power: tl.constexpr, backward: tl.constexpr,
        ):
            # Wider fallbacks are usually idle on packed data.
            # One CTA checks eight consecutive rows within a query tile.
            # Only launch the expensive reductions for the long prefixes.
            if packed and length > 256 and block > 128:
                first = tl.program_id(0) * 8
                i = first % length
                # All eight rows share both window origins. Starts are monotone.
                begin = (i // 32 + 1) * 32 - 128 if block == 256 else (i // 64 + 1) * 64 - 256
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
                    md, md2, z, gw, c, gm, gm2, gsem, row_params, stride, starts,
                    packed, heads, length, block, power, backward,
                )

        @triton.jit
        def _hopper_row(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            row, gram_u, gram_s, weights, usq, udr, rsq, scale, qq, kk, beta, gamma, tau, lam,
            md, md2, z, gw, c, gm, gm2, gsem, row_params, stride, starts, packed: tl.constexpr,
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
                # Align short windows to half a tile to reduce padding.
                # Longer documents retain the medium and full reductions.
                short = tl.maximum((i // 32 + 1) * 32 - 128, 0)
                medium = tl.maximum((i // 64 + 1) * 64 - 256, 0)
                if block <= 256:
                    begin = short if block == 128 else medium
                    if doc < begin:
                        return
                    if block == 256 and doc >= short:
                        return
                    j += begin
                    _hopper_pad_row(
                        labels, row, begin, weights, gram_s, gw, gsem, length, backward,
                    )
                elif doc >= medium:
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
                tl.store(z + row, total)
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
        def _hopper_rows_tiled_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
            gram_u, gram_s, weights, usq, udr, rsq, scale, qq, kk, beta, lam,
            time_tbl, gt_tbl, dt_tbl,
            md, md2, z, dmin_ptr, kmin_ptr,
            gw, c, gm, gm2, gsem, gs_bwd, gw_bwd, row_params, stride, starts,
            packed: tl.constexpr,
            heads: tl.constexpr, length: tl.constexpr,
            power: tl.constexpr, backward: tl.constexpr,
            save_min: tl.constexpr, has_min: tl.constexpr,
        ):
            """Spill-free tiled row reduction with 1-pass fast paths for prefixes <= 256 and <= 512."""
            row = tl.program_id(0)
            i = row % length
            bh = row // length
            h = bh % heads
            mh = bh // 2
            if packed:
                labels = starts + (bh // heads) * length
                doc = tl.load(labels + i).to(tl.int32)
                first_in_tile = tl.load(labels + (i // 64) * 64).to(tl.int32)
                pad_start = (first_in_tile // 64) * 64
            else:
                doc = 0
                pad_start = 0
            live_start = (doc // 64) * 64
            live_end = ((i // 64) + 1) * 64
            lane64 = tl.arange(0, 64)
            for k_pad in range(pad_start, live_start, 64):
                pad = row.to(tl.int64) * length + k_pad + lane64
                tl.store(weights + pad, 0.0)
                if backward:
                    tl.store(gs_bwd + pad, 0.0)
                    tl.store(gw_bwd + pad, 0.0)
                    tl.store(gsem + pad, 0.0)

            mi = mh * length + i
            sign = tl.where(h % 2 == 0, 2.0, -2.0)
            b = tl.load(beta + h)
            lambda_s = tl.load(lam + h)
            ds = tl.load(scale + mi)
            ok = ds * ds > 1e-30
            inv = tl.where(ok, tl.div_rn(1.0, tl.where(ok, ds * ds, 1.0)), 0.0)
            usq_i = tl.load(usq + mi)
            udr_i = tl.load(udr + mi)
            rsq_h = tl.load(rsq + h // 2)
            qq_i = tl.load(qq + row)
            inv_pow = 1.0 / (1 << power)
            row64 = row.to(tl.int64)
            mi64 = mi.to(tl.int64)
            bh64 = bh.to(tl.int64)
            mh64 = mh.to(tl.int64)
            h_time = h.to(tl.int64) * length
            span = live_end - live_start

            if span <= 256:
                j = live_start + tl.arange(0, 256)
                in_tile = j < live_end
                valid = (j <= i) & (j >= doc)
                off = row64 * length + j
                mj = mh64 * length + j
                uu = tl.load(gram_u + mi64 * length + j, valid, 0.0)
                raw = usq_i + tl.load(usq + mj, valid, 0.0) - 2.0 * uu
                active = (j != i) & (raw > 0.0)
                spatial = tl.where(active, raw, 0.0) + rsq_h + sign * (udr_i - tl.load(udr + mj, valid, 0.0))
                sem = tl.maximum(spatial, 0.0) * inv
                cross = tl.load(gram_s + off, valid, 0.0)
                scalar = tl.maximum(qq_i + tl.load(kk + bh64 * length + j, valid, 0.0) - 2.0 * cross, 0.0)
                delta_i = tl.where(valid, i - j, 0)
                time = tl.where(ok, tl.load(time_tbl + h_time + delta_i, valid, 0.0), 0.0)
                d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
                low = tl.min(tl.where(valid, d2, _POS_INF), axis=0)
                tied = valid & (d2 == low)
                count = tl.sum(tied.to(tl.float32), axis=0)
                gap = tl.maximum(d2 - low, 0.0)
                base = 1.0 + b * gap * inv_pow
                w = tl.div_rn(1.0, base)
                for _ in tl.static_range(power):
                    w *= w
                w = tl.where(valid, w, 0.0)
                tl.store(weights + off, w, in_tile)
                pos = d2 > 1e-30
                root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)
                if not backward:
                    total = tl.sum(w, axis=0)
                    iz = tl.div_rn(1.0, total)
                    tl.store(md + row, tl.sum(w * root, axis=0) * iz)
                    tl.store(md2 + row, tl.sum(w * d2, axis=0) * iz)
                    tl.store(z + row, total)
                    if save_min:
                        tl.store(dmin_ptr + row, low)
                        tl.store(kmin_ptr + row, count)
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
                    tl.store(gs_bwd + off, grad * lambda_s, in_tile)
                    tl.store(gw_bwd + off, tl.where(active, gs, 0.0), in_tile)
                    tl.store(gsem + off, gs, in_tile)
                    tl.store(row_params + row, tl.sum(gs, axis=0))
                    tl.store(row_params + stride + row, tl.div_rn(-2.0 * tl.sum(grad * sem, axis=0), tl.where(ok, ds, 1.0)))
                    tl.store(row_params + 2 * stride + row, -tl.sum(qgap * gap, axis=0))
                    gt = tl.load(gt_tbl + h_time + delta_i, valid, 0.0)
                    dt_v = tl.load(dt_tbl + h_time + delta_i, valid, 0.0)
                    tl.store(row_params + 3 * stride + row, tl.where(ok, tl.sum(grad * gt, axis=0), 0.0))
                    tl.store(row_params + 4 * stride + row, tl.where(ok, tl.sum(grad * dt_v, axis=0), 0.0))
                    tl.store(row_params + 5 * stride + row, tl.sum(grad * scalar, axis=0))
                return

            # Spill-free tiled multi-pass path for prefixes > 256 tokens.
            cols = tl.arange(0, 256)
            if backward and has_min:
                low = tl.load(dmin_ptr + row)
                count = tl.load(kmin_ptr + row)
            else:
                low = tl.full((), _POS_INF, dtype=tl.float32)
                count = tl.full((), 0.0, dtype=tl.float32)
                for col0 in range(live_start, live_end, 256):
                    j = col0 + cols
                    valid = (j <= i) & (j >= doc)
                    off = row64 * length + j
                    mj = mh64 * length + j
                    uu = tl.load(gram_u + mi64 * length + j, valid, 0.0)
                    raw = usq_i + tl.load(usq + mj, valid, 0.0) - 2.0 * uu
                    active = (j != i) & (raw > 0.0)
                    spatial = tl.where(active, raw, 0.0) + rsq_h + sign * (udr_i - tl.load(udr + mj, valid, 0.0))
                    sem = tl.maximum(spatial, 0.0) * inv
                    cross = tl.load(gram_s + off, valid, 0.0)
                    scalar = tl.maximum(qq_i + tl.load(kk + bh64 * length + j, valid, 0.0) - 2.0 * cross, 0.0)
                    delta_i = tl.where(valid, i - j, 0)
                    time = tl.where(ok, tl.load(time_tbl + h_time + delta_i, valid, 0.0), 0.0)
                    d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
                    tile_min = tl.min(tl.where(valid, d2, _POS_INF), axis=0)
                    new_min = tl.minimum(low, tile_min)
                    same_old = low == new_min
                    tile_ties = tl.sum((valid & (d2 == new_min)).to(tl.float32), axis=0)
                    count = tl.where(same_old, count, 0.0) + tile_ties
                    low = new_min

            if not backward:
                total = tl.full((), 0.0, dtype=tl.float32)
                md_acc = tl.full((), 0.0, dtype=tl.float32)
                md2_acc = tl.full((), 0.0, dtype=tl.float32)
                for col0 in range(live_start, live_end, 256):
                    j = col0 + cols
                    in_tile = j < live_end
                    valid = (j <= i) & (j >= doc)
                    off = row64 * length + j
                    mj = mh64 * length + j
                    uu = tl.load(gram_u + mi64 * length + j, valid, 0.0)
                    raw = usq_i + tl.load(usq + mj, valid, 0.0) - 2.0 * uu
                    active = (j != i) & (raw > 0.0)
                    spatial = tl.where(active, raw, 0.0) + rsq_h + sign * (udr_i - tl.load(udr + mj, valid, 0.0))
                    sem = tl.maximum(spatial, 0.0) * inv
                    cross = tl.load(gram_s + off, valid, 0.0)
                    scalar = tl.maximum(qq_i + tl.load(kk + bh64 * length + j, valid, 0.0) - 2.0 * cross, 0.0)
                    delta_i = tl.where(valid, i - j, 0)
                    time = tl.where(ok, tl.load(time_tbl + h_time + delta_i, valid, 0.0), 0.0)
                    d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
                    gap = tl.maximum(d2 - low, 0.0)
                    base = 1.0 + b * gap * inv_pow
                    w = tl.div_rn(1.0, base)
                    for _ in tl.static_range(power):
                        w *= w
                    w = tl.where(valid, w, 0.0)
                    tl.store(weights + off, w, in_tile)
                    pos = d2 > 1e-30
                    root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)
                    total += tl.sum(w, axis=0)
                    md_acc += tl.sum(w * root, axis=0)
                    md2_acc += tl.sum(w * d2, axis=0)
                iz = tl.div_rn(1.0, total)
                tl.store(md + row, md_acc * iz)
                tl.store(md2 + row, md2_acc * iz)
                tl.store(z + row, total)
                if save_min:
                    tl.store(dmin_ptr + row, low)
                    tl.store(kmin_ptr + row, count)
            else:
                iz = tl.div_rn(1.0, tl.load(z + row))
                dm = tl.load(gm + row)
                dm2 = tl.load(gm2 + row)
                c_val = tl.load(c + row)
                dg_sum = tl.full((), 0.0, dtype=tl.float32)
                for col0 in range(live_start, live_end, 256):
                    j = col0 + cols
                    valid = (j <= i) & (j >= doc)
                    off = row64 * length + j
                    mj = mh64 * length + j
                    uu = tl.load(gram_u + mi64 * length + j, valid, 0.0)
                    raw = usq_i + tl.load(usq + mj, valid, 0.0) - 2.0 * uu
                    active = (j != i) & (raw > 0.0)
                    spatial = tl.where(active, raw, 0.0) + rsq_h + sign * (udr_i - tl.load(udr + mj, valid, 0.0))
                    sem = tl.maximum(spatial, 0.0) * inv
                    cross = tl.load(gram_s + off, valid, 0.0)
                    scalar = tl.maximum(qq_i + tl.load(kk + bh64 * length + j, valid, 0.0) - 2.0 * cross, 0.0)
                    delta_i = tl.where(valid, i - j, 0)
                    time = tl.where(ok, tl.load(time_tbl + h_time + delta_i, valid, 0.0), 0.0)
                    d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
                    gap = tl.maximum(d2 - low, 0.0)
                    base = 1.0 + b * gap * inv_pow
                    w = tl.div_rn(1.0, base)
                    for _ in tl.static_range(power):
                        w *= w
                    w = tl.where(valid, w, 0.0)
                    pos = d2 > 1e-30
                    root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)
                    dw = tl.load(gw + off, valid, 0.0) + (dm * root + dm2 * d2 - c_val) * iz
                    qgap = tl.div_rn(w * dw, base)
                    dg = tl.where(valid & (d2 > low), -b * qgap, 0.0)
                    dg_sum += tl.sum(dg, axis=0)
                tie = tl.div_rn(-dg_sum, count)

                p0 = tl.full((), 0.0, dtype=tl.float32)
                p1 = tl.full((), 0.0, dtype=tl.float32)
                p2 = tl.full((), 0.0, dtype=tl.float32)
                p3 = tl.full((), 0.0, dtype=tl.float32)
                p4 = tl.full((), 0.0, dtype=tl.float32)
                p5 = tl.full((), 0.0, dtype=tl.float32)
                for col0 in range(live_start, live_end, 256):
                    j = col0 + cols
                    in_tile = j < live_end
                    valid = (j <= i) & (j >= doc)
                    off = row64 * length + j
                    mj = mh64 * length + j
                    uu = tl.load(gram_u + mi64 * length + j, valid, 0.0)
                    raw = usq_i + tl.load(usq + mj, valid, 0.0) - 2.0 * uu
                    active = (j != i) & (raw > 0.0)
                    spatial = tl.where(active, raw, 0.0) + rsq_h + sign * (udr_i - tl.load(udr + mj, valid, 0.0))
                    sem = tl.maximum(spatial, 0.0) * inv
                    cross = tl.load(gram_s + off, valid, 0.0)
                    scalar = tl.maximum(qq_i + tl.load(kk + bh64 * length + j, valid, 0.0) - 2.0 * cross, 0.0)
                    delta_i = tl.where(valid, i - j, 0)
                    time = tl.where(ok, tl.load(time_tbl + h_time + delta_i, valid, 0.0), 0.0)
                    d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
                    tied = valid & (d2 == low)
                    gap = tl.maximum(d2 - low, 0.0)
                    base = 1.0 + b * gap * inv_pow
                    w = tl.div_rn(1.0, base)
                    for _ in tl.static_range(power):
                        w *= w
                    w = tl.where(valid, w, 0.0)
                    tl.store(weights + off, w, in_tile)
                    pos = d2 > 1e-30
                    root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)
                    dw = tl.load(gw + off, valid, 0.0) + (dm * root + dm2 * d2 - c_val) * iz
                    qgap = tl.div_rn(w * dw, base)
                    dg = tl.where(valid & (d2 > low), -b * qgap, 0.0)
                    dr = tl.where(pos, tl.div_rn(0.5, tl.where(pos, root, 1.0)), 0.0)
                    grad = w * iz * (dm2 + dm * dr) + dg + tl.where(tied, tie, 0.0)
                    gs = tl.where(valid & (spatial > 0.0), grad * inv, 0.0)
                    tl.store(gs_bwd + off, grad * lambda_s, in_tile)
                    tl.store(gw_bwd + off, tl.where(active, gs, 0.0), in_tile)
                    tl.store(gsem + off, gs, in_tile)
                    p0 += tl.sum(gs, axis=0)
                    p1 += tl.sum(grad * sem, axis=0)
                    p2 -= tl.sum(qgap * gap, axis=0)
                    gt = tl.load(gt_tbl + h_time + delta_i, valid, 0.0)
                    dt_v = tl.load(dt_tbl + h_time + delta_i, valid, 0.0)
                    p3 += tl.sum(grad * gt, axis=0)
                    p4 += tl.sum(grad * dt_v, axis=0)
                    p5 += tl.sum(grad * scalar, axis=0)
                tl.store(row_params + row, p0)
                tl.store(row_params + stride + row, tl.div_rn(-2.0 * p1, tl.where(ok, ds, 1.0)))
                tl.store(row_params + 2 * stride + row, p2)
                tl.store(row_params + 3 * stride + row, tl.where(ok, p3, 0.0))
                tl.store(row_params + 4 * stride + row, tl.where(ok, p4, 0.0))
                tl.store(row_params + 5 * stride + row, p5)

        @triton.jit
        def _hopper_apply_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0917
            matrix, x, y, z, out, starts, packed_heads: tl.constexpr, length: tl.constexpr, width: tl.constexpr,
            transpose: tl.constexpr, distance: tl.constexpr, vector: tl.constexpr,
            shared: tl.constexpr, pair_sum: tl.constexpr, bn: tl.constexpr,
        ):
            # W @ V, W.T @ dV or 2 * (diag(G @ 1) @ X - G @ Y).
            # When `pair_sum` is True, sum bipolar polarity pairs `(2*bh, 2*bh+1)` in registers,
            # halving spatial backward GEMM work on shared metric heads.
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
                if pair_sum:
                    m0 = 2 * bh
                    m1 = m0 + 1
                    if transpose:
                        a0 = tl.trans(tl.load(matrix + (m0 * length + j[:, None]) * length + i[None, :])).to(tl.float32)
                        a1 = tl.trans(tl.load(matrix + (m1 * length + j[:, None]) * length + i[None, :])).to(tl.float32)
                    else:
                        a0 = tl.load(matrix + (m0 * length + i[:, None]) * length + j[None, :]).to(tl.float32)
                        a1 = tl.load(matrix + (m1 * length + i[:, None]) * length + j[None, :]).to(tl.float32)
                    a = a0 + a1
                elif transpose:
                    a = tl.trans(tl.load(matrix + (bh * length + j[:, None]) * length + i[None, :])).to(tl.float32)
                else:
                    a = tl.load(matrix + row[:, None] * length + j[None, :]).to(tl.float32)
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
        def _hopper_bipolar_kernel(  # noqa: ANN202, PLR0913, PLR0917
            u, role, guq, guk, rows, cols, gu, partial, scales, g_scale, length: tl.constexpr,
            width: tl.constexpr, metrics: tl.constexpr,
        ):
            # Combine pre-summed bipolar spatial gradients with role-shift term.
            mh = tl.program_id(1)
            i = tl.program_id(0) * 16 + tl.arange(0, 16)
            d = tl.arange(0, width)
            a = 2 * mh * length + i
            b = a + length
            tl.store(g_scale + mh * length + i, tl.load(scales + a) + tl.load(scales + b))
            da = tl.load(rows + a) - tl.load(cols + a)
            db = tl.load(rows + b) - tl.load(cols + b)
            coeff = 2.0 * (da - db)
            r = tl.load(role + (mh % metrics) * width + d)
            off = (mh * length + i[:, None]) * width + d[None, :]
            g_pair = tl.load(guq + off) + tl.load(guk + off)
            tl.store(gu + off, g_pair + coeff[:, None] * r[None, :])
            x = tl.load(u + off).to(tl.float32)
            dr = tl.sum(coeff[:, None] * x, axis=0)
            tl.store(partial + (mh * (length // 16) + tl.program_id(0)) * width + d, dr)

        @triton.jit
        def _flash_norms_kernel(  # noqa: ANN202, PLR0913, PLR0917
            u_ptr, role_ptr, sq_ptr, sk_ptr, usq_ptr, udr_ptr, qq_ptr, kk_ptr,
            length, heads, du: tl.constexpr, ds: tl.constexpr,
            bu: tl.constexpr, bs: tl.constexpr,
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
            if bh % 2 == 0:
                mh = bh // 2
                pos = mh.to(tl.int64) * length + rows
                c = tl.arange(0, bu)
                x = tl.load(
                    u_ptr + pos[:, None] * du + c[None, :],
                    valid[:, None] & (c[None, :] < du), 0.0,
                ).to(tl.float32)
                tl.store(usq_ptr + pos, tl.sum(x * x, axis=1), valid)
                r = tl.load(role_ptr + (mh % heads) * du + c, c < du, 0.0)
                tl.store(udr_ptr + pos, tl.sum(x * r[None, :], axis=1), valid)

        @triton.jit
        def _flash_row_dot_kernel(  # noqa: ANN202, PLR0913, PLR0917
            gs_ptr, s_ptr, gv_ptr, v_ptr, vv_ptr, gm_ptr, m_ptr, gm2_ptr, m2_ptr,
            out_ptr, rows, ds: tl.constexpr, dv: tl.constexpr, bs: tl.constexpr, bv: tl.constexpr,
            z_ptr, gs_scaled, gv_scaled,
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
            # Round once per token, outside all the causal matrix loops.
            inv = tl.div_rn(1.0, tl.load(z_ptr + i, valid, 1.0))
            tl.store(gs_scaled + si, gs * inv[:, None], sm)
            tl.store(gv_scaled + vi, gv * inv[:, None], vm)
            acc += tl.sum(gv * vals, axis=1)
            acc += tl.load(gm_ptr + i, valid, 0.0) * tl.load(m_ptr + i, valid, 0.0)
            acc += tl.load(gm2_ptr + i, valid, 0.0) * tl.load(m2_ptr + i, valid, 0.0)
            tl.store(out_ptr + i, acc, valid)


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


def pack_readout(x: Tensor, *, fast_hopper: bool) -> Tensor:  # pragma: no cover
    """Split contiguous FP32 readout operands once for reuse by both GEMMs."""
    if not fast_hopper:
        return x
    planes = x.new_empty((2, *x.shape), dtype=torch.bfloat16)
    _ = _readout_mm_pack_kernel[(triton.cdiv(x.numel(), 1024),)](x, planes, x.numel())
    return planes


def launch_readout_mm(  # noqa: PLR0913 # pragma: no cover
    a: Tensor, b: Tensor, out: Tensor, *, trans_a: bool = False, trans_b: bool = False,
    accumulate: bool = False, fast_hopper: bool = False,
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
        "tf32x3" if fast_hopper else "ieee", num_stages=2,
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


def launch_vocab_alg_gap_nll_fwd(  # noqa: PLR0914 # pragma: no cover
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
    tie_grad: Tensor | None = None,
    fast_hopper: bool = False,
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
    use_wide = fast_hopper and (vocab_size == 4096 or (tie_grad is not None and vocab_size >= 4096))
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
        log2_power=log2_power,
        block_v=4096 if use_wide else (2048 if tie_grad is not None else 1024),
        num_warps=8 if use_wide else 4,
        enable_fp_fusion=fast_hopper,
        save_tie_grad=tie_grad is not None,
    )
    return nll.mean(), d2_min, z_out, k_min


def launch_vocab_alg_gap_nll_bwd(  # noqa: PLR0914 # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    g_out: Tensor,
    *,
    log2_power: int,
    tie_grad: Tensor | None = None,
    fast_hopper: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch fused vocabulary squared-distance + algebraic-gap NLL analytic backward kernel."""
    fast = fast_hopper
    dot_2d, p_sq_1d, e_sq_1d, denom_0d, targets_1d, gamma_0d, d2_min, z_out, k_min = saved
    n_rows, vocab_size = dot_2d.shape
    dev = dot_2d.device
    dt = dot_2d.dtype
    bf16_dot = tie_grad is not None
    if bf16_dot:
        block_v = 1024
        row_group = 32 if n_rows >= 128 else 8
        n_groups = int(triton.cdiv(n_rows, row_group))
        n_v_tiles = int(triton.cdiv(vocab_size, block_v))
        g_dot = torch.empty_like(dot_2d, dtype=torch.bfloat16)
        g_e_part = torch.empty((n_groups, vocab_size), device=dev, dtype=dt)
        g_p_sq_part = torch.empty((n_rows, n_v_tiles), device=dev, dtype=dt)
        row_g_denom_part = torch.empty((n_rows, n_v_tiles), device=dev, dtype=dt)
        row_g_gamma_part = torch.empty((n_rows, n_v_tiles), device=dev, dtype=dt)
        _ = _vocab_alg_gap_nll_bwd_tiled_kernel[(n_groups, n_v_tiles)](
            dot_2d,
            p_sq_1d,
            e_sq_1d,
            denom_0d,
            targets_1d,
            gamma_0d,
            d2_min,
            z_out,
            tie_grad,
            g_out.reshape(()).contiguous(),
            g_dot,
            g_e_part,
            g_p_sq_part,
            row_g_denom_part,
            row_g_gamma_part,
            n_rows,
            _f32_scalar(float(n_rows)),
            vocab_size,
            n_v_tiles,
            log2_power=log2_power,
            block_v=block_v,
            row_group=row_group,
            num_warps=4,
            enable_fp_fusion=fast,
        )
        return (
            g_dot,
            g_p_sq_part.sum(dim=1),
            g_e_part.sum(dim=0),
            row_g_denom_part.sum(),
            row_g_gamma_part.sum(),
        )
    g_dot = torch.empty_like(dot_2d, dtype=dt)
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
        k_min,
        g_out.reshape(()).contiguous(),
        g_dot,
        g_dot,
        g_p_sq,
        row_g_denom,
        row_g_gamma,
        _f32_scalar(float(n_rows)),
        vocab_size,
        log2_power=log2_power,
        block_v=4096 if fast and vocab_size == 4096 else 1024,
        enable_fp_fusion=fast,
        bf16_dot=False,
    )
    g_e_sq = (-0.5) * g_dot.sum(dim=0)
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


def launch_geom_equiv_block_fwd(  # noqa: PLR0914 # pragma: no cover
    inputs: tuple[
        Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor
    ],
) -> tuple[Tensor, Tensor, Tensor]:
    """Launch fused register-resident GeometricEquivariantBlock forward kernel."""
    x_3d, vc_3d, w1, w2, w3, g1_w, g1_b, g2_w, res_alpha, dg1_2d, dg2_2d = inputs
    n_tok, num_ch, dim_n = x_3d.shape
    hid_ch = int(w1.shape[0])
    h_pad = max(16, int(triton.next_power_of_2(hid_ch)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    mixed = vc_3d.dtype == torch.bfloat16
    if mixed and h_pad != 16:
        raise ValueError(f"Mixed geom_equiv_block kernel requires h_pad == 16, got {h_pad}")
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
        dg1_2d,
        dg2_2d,
        x_out,
        cos_out,
        nu_out,
        n_tok,
        num_ch=num_ch,
        hid_ch=hid_ch,
        dim_n=dim_n,
        h_pad=h_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        mixed=mixed,
        num_warps=(4 if n_pad > 64 else 2) if mixed else 4,
        enable_fp_fusion=mixed,
    )
    return x_out, cos_out, nu_out


def launch_geom_equiv_block_bwd(  # noqa: PLR0914 # pragma: no cover
    saved: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    grads: tuple[Tensor, Tensor | None, Tensor | None],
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
        if h_pad != 16:
            raise ValueError(f"Mixed geom_equiv_block kernel requires h_pad == 16, got {h_pad}")
        c_pad = 16
    # Accumulate four tokens locally to quarter the FP32 parameter partials.
    tok_blk = 4 if mixed else 16
    n_ctas = int(triton.cdiv(n_tok, tok_blk))
    # Keep the spatial residual gradient in FP32 even when centered operands are BF16.
    g_vc = torch.empty(vc_3d.shape, device=vc_3d.device, dtype=torch.float32)
    g_dg1 = dg1_2d.new_empty((n_tok, hid_ch))
    g_dg2 = dg2_2d.new_empty((n_tok, hid_ch))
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
        dg1_2d,
        dg2_2d,
        gx_out_3d.contiguous(),
        g_cos_2d.contiguous() if g_cos_2d is not None else g1_w,
        g_nu_2d.contiguous() if g_nu_2d is not None else g1_w,
        g_vc,
        g_dg1,
        g_dg2,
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
# survives a layer.
_HOPPER_PAIRS = 1 << 25


def hopper_staged_shapes(  # noqa: PLR0913 # pragma: no cover
    heads: int,
    length: int,
    *,
    d_u: int,
    d_v: int,
    d_s: int,
    d_sv: int,
) -> bool:
    """Whether the shared-Gram Hopper path supports these head/sequence/width dimensions."""
    return (
        length % 64 == 0
        and 64 <= length <= 2048
        and heads * length * length <= _HOPPER_PAIRS
        and d_u == 256
        and d_v == 128
        and (d_s, d_sv) in {(96, 192), (128, 256)}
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
    transpose: bool = False, distance: bool = False, vector: bool = False, pair_sum: bool = False,
) -> None:
    batch, heads, length, width = out.shape
    # Two key blocks at L=128 cannot use a third pipeline stage.
    bn = 128 if width % 128 == 0 else (32 if width % 64 else 64)
    _ = _hopper_apply_kernel[(length // 64, width // bn, batch * heads)](
        matrix, x, y, z, out, z if starts is None else starts, 0 if starts is None else heads,
        length, width, transpose, distance, vector, y.shape[1] != heads, pair_sum, bn,
        num_warps=4, num_stages=2 if length <= 128 else 3, enable_fp_fusion=True,
    )


def _precompute_time_tables(
    gamma: Tensor, tau: Tensor, length: int
) -> tuple[Tensor, Tensor, Tensor]:  # pragma: no cover
    """Precompute `(H, L)` rational time ruler value and derivatives once per attention call."""
    delta = torch.arange(length, device=gamma.device, dtype=torch.float32)[None, :]
    g = gamma[:, None]
    t = tau[:, None]
    denom = 1.0 + delta / t
    g_delta = g * delta
    time_tbl = (g_delta * g_delta) / denom
    gt_tbl = (2.0 * g * delta * delta) / denom
    dt_tbl = (time_tbl * delta) / (t * t * denom)
    return time_tbl.contiguous(), gt_tbl.contiguous(), dt_tbl.contiguous()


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
    d_min: Tensor | None = None, k_min: Tensor | None = None,
) -> None:
    """Reuse one chunk of pair scratch across batches, including both sides of backward."""
    u, scale, q, k, sv, vec, beta, gamma, tau, lam = inputs
    usq, udr, rsq, qq, kk = norms
    s, v, md, md2, z = stats
    batch, heads, length, _ = q.shape
    time_tbl, gt_tbl, dt_tbl = _precompute_time_tables(gamma, tau, length)
    chunk = min(batch, _HOPPER_PAIRS // (heads * length * length))
    gram_u = beta.new_empty((chunk, heads // 2, length, length))
    gram_s = beta.new_empty((chunk, heads, length, length))
    weights = gram_s.new_empty(gram_s.shape, dtype=torch.bfloat16)
    gw = torch.empty_like(gram_s) if backward else gram_s
    # Store backward distance-derivative pair matrices in BF16 (2x less HBM traffic;
    # `_hopper_apply_kernel` already rounds them to BF16 before every WGMMA).
    gs_bwd = gram_s.new_empty(gram_s.shape, dtype=torch.bfloat16) if backward else weights
    gw_bwd = gram_s.new_empty(gram_s.shape, dtype=torch.bfloat16) if backward else weights
    gsem = gram_s.new_empty(gram_s.shape, dtype=torch.bfloat16) if backward else weights
    has_min = d_min is not None and k_min is not None
    save_min = backward is None and has_min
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
        dmin_sl = z[sl] if d_min is None else d_min[sl]
        kmin_sl = z[sl] if k_min is None else k_min[sl]
        _ = _hopper_rows_tiled_kernel[(size * heads * length,)](
            gram_u, gram_s, weights, usq[sl], udr[sl], rsq, scale[sl], qq[sl], kk[sl],
            beta, lam, time_tbl, gt_tbl, dt_tbl,
            md[sl], md2[sl], z[sl], dmin_sl, kmin_sl,
            gw, c[sl], gm[sl], gm2[sl], gsem, gs_bwd, gw_bwd, rows, z.numel(),
            z if starts is None else starts[sl],
            starts is not None, heads, length, power, backward is not None,
            save_min, has_min,
            num_warps=2, enable_fp_fusion=True,
        )
        if backward is not None:
            _ = _hopper_rows_column_sum_kernel[(length // 64, size * heads)](
                gsem, backward.cols[sl], z if packed is None else packed,
                0 if packed is None else heads, length,
            )
            _hopper_apply(gw_bwd, u[sl], u[sl], z[sl], backward.guq[sl], packed, distance=True, pair_sum=True)
            _hopper_apply(gw_bwd, u[sl], u[sl], z[sl], backward.guk[sl], packed, distance=True, transpose=True, pair_sum=True)
            _hopper_apply(gs_bwd, q[sl], k[sl], z[sl], backward.gq[sl], packed, distance=True)
            _hopper_apply(gs_bwd, k[sl], q[sl], z[sl], backward.gk[sl], packed, distance=True, transpose=True)
            _hopper_apply(weights, backward.gs_scaled[sl], backward.gs_scaled[sl], z[sl], backward.gsv[sl], packed, transpose=True)
            _hopper_apply(weights, backward.gv[sl], backward.gv_scaled[sl], z[sl], backward.gvec[sl], packed, transpose=True, vector=True)
        else:
            _hopper_apply(weights, sv[sl], sv[sl], z[sl], s[sl], packed)
            _hopper_apply(weights, vec[sl], vec[sl], z[sl], v[sl], packed, vector=True)


def _flash_norms(  # pragma: no cover
    u: Tensor, role: Tensor, q: Tensor, k: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch, heads, length, ds = q.shape
    du = u.shape[-1]
    usq = u.new_empty(u.shape[:-1], dtype=torch.float32)
    udr = torch.empty_like(usq)
    qq = usq.new_empty(q.shape[:-1])
    kk = torch.empty_like(qq)
    _ = _flash_norms_kernel[(int(triton.cdiv(length, 8)), batch * heads)](
        u, role, q, k, usq, udr, qq, kk, length, u.shape[1], du, ds,
        triton.next_power_of_2(du), triton.next_power_of_2(ds), enable_fp_fusion=True,
    )
    return usq, udr, qq, kk


def launch_flash_alg_attn_fwd(  # noqa: PLR0914 # pragma: no cover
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
    starts: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch staged Hopper causal bipolar algebraic attention forward."""
    u_c, r_pos, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s = inputs
    bsz, n_heads, seq_len, _ = sv.shape
    if seq_len > 2048:
        raise ValueError(f"Staged Hopper attention supports seq_len <= 2048, got {seq_len}")
    u_sq, u_dot_r, q_norm, k_norm = _flash_norms(u_c, r_pos, sq_c, sk_c)
    r_sq = (r_pos * r_pos).sum(dim=-1)

    s_agg = beta.new_empty(sv.shape)
    v_agg = beta.new_empty(v_vec.shape)
    mean_d = beta.new_empty((bsz, n_heads, seq_len))
    mean_d2 = beta.new_empty((bsz, n_heads, seq_len))
    z_out = beta.new_empty((bsz, n_heads, seq_len))

    _hopper_pairs(
        (u_c, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s),
        (u_sq, u_dot_r, r_sq, q_norm, k_norm),
        (s_agg, v_agg, mean_d, mean_d2, z_out),
        log2_power,
        starts=starts,
    )
    return s_agg, v_agg, mean_d, mean_d2, z_out


def launch_flash_alg_attn_fwd_cached(  # noqa: PLR0914 # pragma: no cover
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
    starts: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch staged Hopper attention forward and return cached `(d_min, k_min)` for backward."""
    u_c, r_pos, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s = inputs
    bsz, n_heads, seq_len, _ = sv.shape
    if seq_len > 2048:
        raise ValueError(f"Staged Hopper attention supports seq_len <= 2048, got {seq_len}")
    u_sq, u_dot_r, q_norm, k_norm = _flash_norms(u_c, r_pos, sq_c, sk_c)
    r_sq = (r_pos * r_pos).sum(dim=-1)

    s_agg = beta.new_empty(sv.shape)
    v_agg = beta.new_empty(v_vec.shape)
    mean_d = beta.new_empty((bsz, n_heads, seq_len))
    mean_d2 = beta.new_empty((bsz, n_heads, seq_len))
    z_out = beta.new_empty((bsz, n_heads, seq_len))
    d_min = beta.new_empty((bsz, n_heads, seq_len))
    k_min = beta.new_empty((bsz, n_heads, seq_len))

    _hopper_pairs(
        (u_c, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s),
        (u_sq, u_dot_r, r_sq, q_norm, k_norm),
        (s_agg, v_agg, mean_d, mean_d2, z_out),
        log2_power,
        starts=starts,
        d_min=d_min,
        k_min=k_min,
    )
    return s_agg, v_agg, mean_d, mean_d2, z_out, d_min, k_min


def launch_flash_alg_attn_bwd(  # noqa: PLR0914 # pragma: no cover
    saved: tuple[Tensor, ...],
    grads: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    log2_power: int,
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
    """Launch atomic-free staged Hopper causal bipolar algebraic attention backward.

    Activation inputs `u_c, sq_c, sk_c, sv, v_vec` are BF16; all returned gradients are FP32.
    Accepts either the 16-tensor tuple from `launch_flash_alg_attn_fwd` or the 18-tensor tuple
    (including cached `d_min, k_min`) from `launch_flash_alg_attn_fwd_cached`.
    """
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
        z_out,
    ) = saved[:16]
    d_min = saved[16] if len(saved) >= 18 else None
    k_min = saved[17] if len(saved) >= 18 else None
    g_s_agg, g_v_agg, g_md, g_md2 = grads
    bsz, n_heads, seq_len, d_sv = sv.shape
    if seq_len > 2048:
        raise ValueError(f"Staged Hopper attention supports seq_len <= 2048, got {seq_len}")
    n_metric_heads = int(u_c.shape[1])
    d_u = int(u_c.shape[-1])
    d_v = int(v_vec.shape[-1])
    bd_sv = max(16, int(triton.next_power_of_2(d_sv)))
    bd_v = max(16, int(triton.next_power_of_2(d_v)))

    u_sq, u_dot_r, q_norm, k_norm = _flash_norms(u_c, r_pos, sq_c, sk_c)
    r_sq = (r_pos * r_pos).sum(dim=-1)

    gs_scaled = torch.empty_like(sv)
    gv_scaled = torch.empty_like(v_vec)
    c_row = torch.empty_like(mean_d)
    _ = _flash_row_dot_kernel[(int(triton.cdiv(c_row.numel(), 8)),)](
        g_s_agg, s_agg, g_v_agg, v_agg, v_vec, g_md, mean_d, g_md2, mean_d2,
        c_row, c_row.numel(), d_sv, d_v, bd_sv, bd_v, z_out, gs_scaled, gv_scaled,
        enable_fp_fusion=True,
    )

    g_u_q = beta.new_empty((bsz, n_metric_heads, seq_len, d_u))
    g_u_k = torch.empty_like(g_u_q)
    g_sq, g_sk = beta.new_empty(sq_c.shape), beta.new_empty(sk_c.shape)
    g_sv, g_v_vec = beta.new_empty(sv.shape), beta.new_empty(v_vec.shape)
    params = beta.new_empty((6, bsz, n_heads, seq_len))
    cols = torch.empty_like(mean_d)
    _hopper_pairs(
        (u_c, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s),
        (u_sq, u_dot_r, r_sq, q_norm, k_norm),
        (s_agg, v_agg, mean_d, mean_d2, z_out),
        log2_power,
        _HopperBackward(
            gs_scaled, g_v_agg, gv_scaled, g_md, g_md2, c_row,
            g_u_q, g_u_k, g_sq, g_sk, g_sv, g_v_vec, params, cols,
        ),
        starts=starts,
        d_min=d_min,
        k_min=k_min,
    )
    g_u_c = beta.new_empty(u_c.shape)
    partial = beta.new_empty((bsz, n_metric_heads, seq_len // 16, d_u))
    g_scale = torch.empty_like(d_scale_m)
    _ = _hopper_bipolar_kernel[(seq_len // 16, bsz * n_metric_heads)](
        u_c, r_pos, g_u_q, g_u_k, params[0], cols, g_u_c, partial, params[1], g_scale,
        seq_len, d_u, n_metric_heads, enable_fp_fusion=True,
    )
    g_rsq = params[0].view(bsz, n_metric_heads, 2, seq_len).sum(dim=(0, 2, 3))
    g_role = partial.sum(dim=(0, 2)) + 2.0 * g_rsq[:, None] * r_pos
    gb, gg, gt, gl = (t.clone() for t in params[2:].sum(dim=(1, 3)).unbind())
    return g_u_c, g_role, g_scale, g_sq, g_sk, g_sv, g_v_vec, gb, gg, gt, gl


def triton_available() -> bool:
    """Return whether Triton GPU kernels are available in this runtime."""
    return TRITON_AVAILABLE


def _dotted_name(node: ast.expr) -> str | None:
    """Return `a.b.c` for a pure name/attribute chain, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def audit_triton_ast_for_transcendentals(tree: ast.AST) -> tuple[str, ...]:
    """Return sorted prohibited transcendental calls (full dotted names) found in AST `tree`."""
    found: set[str] = set()
    for sub in ast.walk(tree):
        # Any reference `<chain>.exp` (called or aliased), or a call of a bare imported `exp`.
        if isinstance(sub, ast.Attribute) and _PROHIBITED_TRITON_OP.fullmatch(sub.attr):
            found.add(_dotted_name(sub) or f"<expr>.{sub.attr}")
        elif (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and _PROHIBITED_TRITON_OP.fullmatch(sub.func.id)
        ):
            found.add(sub.func.id)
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
