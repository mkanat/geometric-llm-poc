"""Zero-HBM-pair-scratch tiled Hopper Flash-Algebraic Attention (forward + backward).

Eliminates all O(L^2) HBM pair scratch buffers (`gram_u`, `gram_s`, `weights`, `gw`, `gsem`)
by streaming 64x64 query/key tiles through Hopper WGMMA tensor cores with exact two-pass
row-minimum + tie-count tracking in forward and atomic-free query-tile / key-tile backward
passes. Used for long sequences (`L > 2048`) beyond the staged pair-scratch budget.

Triton itself is imported conditionally behind `try: import triton` so CPU-only environments
(including local unit tests and typechecking) have zero Triton dependency.
"""

# Triton's `@triton.jit` AST compiler evaluates parameter annotations as runtime globals and
# rejects non-`tl.constexpr` annotations; all Python launchers below are strictly typed by basedpyright.
# ruff: noqa: ANN001

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch

from aro._triton_ops import normalize_attention_starts

PURE_FORWARD_TRITON_ATTN_KERNEL_NAMES: tuple[str, ...] = (
    "_tiled_dot_acc",
    "_tiled_query_stop",
    "_tiled_norms_kernel",
    "_tiled_pair_terms",
    "_tiled_pair_weights",
    "_tiled_flash_fwd_kernel",
)
# Transcendental math, matched on the last name of any call chain.
_PROHIBITED_TRITON_OP = re.compile(
    r"(?:fast_)?(?:exp|exp2|exp10|expm1|log|log2|log10|log1p|logb|pow|"
    + r"sin|cos|tan|sinpi|cospi|sinh|cosh|tanh|asin|acos|atan|atan2|asinh|acosh|atanh|"
    + r"sigmoid|softmax|erf|erfc|erfinv|erfcinv|lgamma|tgamma)f?"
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
    _tiled_norms_kernel: _TritonLauncher
    _tiled_row_dot_kernel: _TritonLauncher
    _tiled_bipolar_kernel: _TritonLauncher
    _tiled_flash_fwd_kernel: _TritonLauncher
    _tiled_flash_bwd_q_kernel: _TritonLauncher
    _tiled_flash_bwd_kv_kernel: _TritonLauncher
    _tiled_flash_bwd_k_kernel: _TritonLauncher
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
        def _tiled_dot_acc(a, b, acc):  # noqa: ANN202
            if _EMULATE_BF16:
                return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
            else:  # noqa: RET505
                return tl.dot(a, b, acc)

        @triton.jit
        def _tiled_query_stop(  # noqa: ANN202
            starts,
            batch,
            key_tile,
            length: tl.constexpr,
            n_q_tiles_pow2: tl.constexpr,
        ):
            # A query tile can reach a key tile iff its first document starts before
            # the end of that key tile. `starts` is monotone non-decreasing.
            q = tl.arange(0, n_q_tiles_pow2) * 64
            first = tl.load(starts + batch * length + q, q < length, length)
            return tl.min(tl.where(first >= (key_tile + 1) * 64, q, length), axis=0)

        @triton.jit
        def _tiled_norms_kernel(  # noqa: ANN202, PLR0913, PLR0917
            u_ptr,
            role_ptr,
            sq_ptr,
            sk_ptr,
            usq_ptr,
            udr_ptr,
            qq_ptr,
            kk_ptr,
            length,
            heads,
            du: tl.constexpr,
            ds: tl.constexpr,
            bu: tl.constexpr,
            bs: tl.constexpr,
        ):
            # Each pair of polarities shares spatial coordinates. Compute their
            # norms once and use identical FP32 terms across all tile layouts.
            bh = tl.program_id(1).to(tl.int64)
            rows = tl.program_id(0) * 8 + tl.arange(0, 8)
            valid = rows < length
            idx = bh * length + rows
            d = tl.arange(0, bs)
            offsets = idx[:, None] * ds + d[None, :]
            mask = valid[:, None] & (d[None, :] < ds)
            q = tl.load(sq_ptr + offsets, mask, 0.0).to(tl.float32)
            k = tl.load(sk_ptr + offsets, mask, 0.0).to(tl.float32)
            tl.store(qq_ptr + idx, tl.sum(q * q, axis=1), valid)
            tl.store(kk_ptr + idx, tl.sum(k * k, axis=1), valid)
            if bh % 2 == 0:
                mh = bh // 2
                pos = mh * length + rows
                c = tl.arange(0, bu)
                x = tl.load(
                    u_ptr + pos[:, None] * du + c[None, :],
                    valid[:, None] & (c[None, :] < du),
                    0.0,
                ).to(tl.float32)
                tl.store(usq_ptr + pos, tl.sum(x * x, axis=1), valid)
                r = tl.load(role_ptr + (mh % heads) * du + c, c < du, 0.0)
                tl.store(udr_ptr + pos, tl.sum(x * r[None, :], axis=1), valid)

        @triton.jit
        def _tiled_row_dot_kernel(  # noqa: ANN202, PLR0913, PLR0917
            gs_ptr,
            s_ptr,
            gv_ptr,
            v_ptr,
            vv_ptr,
            gm_ptr,
            m_ptr,
            gm2_ptr,
            m2_ptr,
            out_ptr,
            rows,
            ds: tl.constexpr,
            dv: tl.constexpr,
            bs: tl.constexpr,
            bv: tl.constexpr,
            z_ptr,
            gs_scaled,
            gv_scaled,
        ):
            i = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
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

        @triton.jit
        def _tiled_bipolar_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            u,
            role,
            guq,
            guk,
            rows,
            cols,
            gu,
            partial,
            scales,
            g_scale,
            length: tl.constexpr,
            width: tl.constexpr,
            metrics: tl.constexpr,
        ):
            # Combine polarities and reduce dRole in 16-row blocks.
            mh = tl.program_id(1).to(tl.int64)
            i = tl.program_id(0) * 16 + tl.arange(0, 16)
            d = tl.arange(0, width)
            a = 2 * mh * length + i
            b = a + length
            tl.store(g_scale + mh * length + i, tl.load(scales + a) + tl.load(scales + b))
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
        def _tiled_pair_terms(  # noqa: ANN202, PLR0913, PLR0917
            i,
            j,
            valid,
            uu,
            cross,
            usq_i,
            usq_j,
            udr_i,
            udr_j,
            qq_i,
            kk_j,
            rsq_h,
            sign,
            ok,
            inv,
            g,
            t,
            lambda_s,
        ):
            # Exact pair distance decomposition matching `_hopper_row`.
            raw = usq_i[:, None] + usq_j[None, :] - 2.0 * uu
            active = (j[None, :] != i[:, None]) & (raw > 0.0)
            spatial = tl.where(active, raw, 0.0) + rsq_h + sign * (udr_i[:, None] - udr_j[None, :])
            sem = tl.maximum(spatial, 0.0) * inv[:, None]
            scalar = tl.maximum(qq_i[:, None] + kk_j[None, :] - 2.0 * cross, 0.0)
            delta = tl.maximum(i[:, None] - j[None, :], 0).to(tl.float32)
            denom = 1.0 + tl.div_rn(delta, t)
            g_delta = g * delta
            time = tl.where(ok[:, None], tl.div_rn(g_delta * g_delta, denom), 0.0)
            d2 = tl.where(valid, sem + time + lambda_s * scalar, 0.0)
            return d2, active, spatial, sem, scalar, delta, denom, time

        @triton.jit
        def _tiled_pair_weights(  # noqa: ANN202
            d2,
            row_min,
            valid,
            b,
            power: tl.constexpr,
        ):
            # Rational algebraic kernel (1 + beta * gap / 2^p)^(-2^p) via repeated squaring.
            gap = tl.maximum(d2 - row_min[:, None], 0.0)
            base = 1.0 + b * gap * (1.0 / (1 << power))
            w = tl.div_rn(1.0, base)
            for _ in tl.static_range(power):
                w *= w
            w = tl.where(valid, w, 0.0)
            return w, gap, base

        @triton.jit
        def _tiled_flash_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            usq_ptr,
            udr_ptr,
            rsq_ptr,
            scale_ptr,
            sq_ptr,
            sk_ptr,
            qq_ptr,
            kk_ptr,
            sv_ptr,
            v_ptr,
            beta_ptr,
            gamma_ptr,
            tau_ptr,
            lam_ptr,
            starts_ptr,
            s_out_ptr,
            v_out_ptr,
            md_ptr,
            md2_ptr,
            z_ptr,
            dmin_ptr,
            kmin_ptr,
            packed: tl.constexpr,
            heads: tl.constexpr,
            length: tl.constexpr,
            d_s: tl.constexpr,
            ds0: tl.constexpr,
            ds1: tl.constexpr,
            has_ds1: tl.constexpr,
            d_sv: tl.constexpr,
            dsv1: tl.constexpr,
            power: tl.constexpr,
        ):
            # Grid: (L // 64, B * H). Zero HBM pair scratch; exact two-pass minima + tie counts.
            m = tl.program_id(0)
            bh = tl.program_id(1).to(tl.int64)
            h = (bh % heads).to(tl.int32)
            mh = bh // 2
            batch = bh // heads

            i = m * 64 + tl.arange(0, 64)
            row = bh * length + i
            mi = mh * length + i

            if packed:
                labels = starts_ptr + batch * length
                doc_i = tl.load(labels + i).to(tl.int32)
                first_doc = tl.load(labels + m * 64).to(tl.int32)
                start_k = (first_doc // 64) * 64
            else:
                start_k = 0
            end_k = (m + 1) * 64

            sign = tl.where(h % 2 == 0, 2.0, -2.0)
            b = tl.load(beta_ptr + h)
            g = tl.load(gamma_ptr + h)
            t = tl.load(tau_ptr + h)
            lambda_s = tl.load(lam_ptr + h)
            rsq_h = tl.load(rsq_ptr + h // 2)

            ds = tl.load(scale_ptr + mi)
            ds2 = ds * ds
            ok = ds2 > 1e-30
            inv = tl.where(ok, tl.div_rn(1.0, tl.where(ok, ds2, 1.0)), 0.0)
            usq_i = tl.load(usq_ptr + mi)
            udr_i = tl.load(udr_ptr + mi)
            qq_i = tl.load(qq_ptr + row)

            d128 = tl.arange(0, 128)
            d_s0 = tl.arange(0, ds0)
            d_s1 = 64 + tl.arange(0, ds1)
            d_sv1 = 128 + tl.arange(0, dsv1)

            # Pin query coordinates in registers (44-48 regs/thread at 8 warps, 0 SMEM).
            q_u0 = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :])
            q_u1 = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :])
            q_s0 = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :])
            if has_ds1:
                q_s1 = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :])

            # Pass 1: exact row minima and cross-tile tie counts.
            row_min = tl.full((64,), _POS_INF, tl.float32)
            row_k_min = tl.zeros((64,), tl.float32)
            for k0 in range(start_k, end_k, 64):
                j = k0 + tl.arange(0, 64)
                mj = mh * length + j
                col = bh * length + j
                if packed:
                    valid = (j[None, :] <= i[:, None]) & (j[None, :] >= doc_i[:, None])
                else:
                    valid = j[None, :] <= i[:, None]

                k_u0 = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
                uu = _tiled_dot_acc(q_u0, tl.trans(k_u0), tl.zeros((64, 64), tl.float32))
                k_u1 = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
                uu = _tiled_dot_acc(q_u1, tl.trans(k_u1), uu)

                k_s0 = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
                cross = _tiled_dot_acc(q_s0, tl.trans(k_s0), tl.zeros((64, 64), tl.float32))
                if has_ds1:
                    k_s1 = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])
                    cross = _tiled_dot_acc(q_s1, tl.trans(k_s1), cross)

                usq_j = tl.load(usq_ptr + mj)
                udr_j = tl.load(udr_ptr + mj)
                kk_j = tl.load(kk_ptr + col)
                d2, _, _, _, _, _, _, _ = _tiled_pair_terms(
                    i,
                    j,
                    valid,
                    uu,
                    cross,
                    usq_i,
                    usq_j,
                    udr_i,
                    udr_j,
                    qq_i,
                    kk_j,
                    rsq_h,
                    sign,
                    ok,
                    inv,
                    g,
                    t,
                    lambda_s,
                )
                tile_min = tl.min(tl.where(valid, d2, _POS_INF), axis=1)
                new_min = tl.minimum(row_min, tile_min)
                same_old = row_min == new_min
                tile_ties = tl.sum((valid & (d2 == new_min[:, None])).to(tl.float32), axis=1)
                row_k_min = tl.where(same_old, row_k_min, 0.0) + tile_ties
                row_min = new_min

            # Pass 2: exact weights, moments, and W @ V aggregation.
            z_acc = tl.zeros((64,), tl.float32)
            md_acc = tl.zeros((64,), tl.float32)
            md2_acc = tl.zeros((64,), tl.float32)
            acc_s0 = tl.zeros((64, 128), tl.float32)
            acc_s1 = tl.zeros((64, dsv1), tl.float32)
            acc_v = tl.zeros((64, 128), tl.float32)

            for k0 in range(start_k, end_k, 64):
                j = k0 + tl.arange(0, 64)
                mj = mh * length + j
                col = bh * length + j
                if packed:
                    valid = (j[None, :] <= i[:, None]) & (j[None, :] >= doc_i[:, None])
                else:
                    valid = j[None, :] <= i[:, None]

                k_u0 = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
                uu = _tiled_dot_acc(q_u0, tl.trans(k_u0), tl.zeros((64, 64), tl.float32))
                k_u1 = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
                uu = _tiled_dot_acc(q_u1, tl.trans(k_u1), uu)

                k_s0 = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
                cross = _tiled_dot_acc(q_s0, tl.trans(k_s0), tl.zeros((64, 64), tl.float32))
                if has_ds1:
                    k_s1 = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])
                    cross = _tiled_dot_acc(q_s1, tl.trans(k_s1), cross)

                usq_j = tl.load(usq_ptr + mj)
                udr_j = tl.load(udr_ptr + mj)
                kk_j = tl.load(kk_ptr + col)
                d2, _, _, _, _, _, _, _ = _tiled_pair_terms(
                    i,
                    j,
                    valid,
                    uu,
                    cross,
                    usq_i,
                    usq_j,
                    udr_i,
                    udr_j,
                    qq_i,
                    kk_j,
                    rsq_h,
                    sign,
                    ok,
                    inv,
                    g,
                    t,
                    lambda_s,
                )
                w, _, _ = _tiled_pair_weights(d2, row_min, valid, b, power)
                pos = d2 > 1e-30
                root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)

                z_acc += tl.sum(w, axis=1)
                md_acc += tl.sum(w * root, axis=1)
                md2_acc += tl.sum(w * d2, axis=1)

                w16 = w.to(tl.bfloat16)
                v_s0 = tl.load(sv_ptr + col[:, None] * d_sv + d128[None, :])
                acc_s0 = _tiled_dot_acc(w16, v_s0, acc_s0)
                v_s1 = tl.load(sv_ptr + col[:, None] * d_sv + d_sv1[None, :])
                acc_s1 = _tiled_dot_acc(w16, v_s1, acc_s1)
                v_u = tl.load(v_ptr + col[:, None] * 128 + d128[None, :])
                acc_v = _tiled_dot_acc(w16, v_u, acc_v)

            iz = tl.div_rn(1.0, z_acc)
            tl.store(md_ptr + row, md_acc * iz)
            tl.store(md2_ptr + row, md2_acc * iz)
            tl.store(z_ptr + row, z_acc)
            tl.store(dmin_ptr + row, row_min)
            tl.store(kmin_ptr + row, row_k_min)

            tl.store(s_out_ptr + row[:, None] * d_sv + d128[None, :], acc_s0 * iz[:, None])
            tl.store(s_out_ptr + row[:, None] * d_sv + d_sv1[None, :], acc_s1 * iz[:, None])
            v_self = tl.load(v_ptr + row[:, None] * 128 + d128[None, :]).to(tl.float32)
            tl.store(v_out_ptr + row[:, None] * 128 + d128[None, :], acc_v * iz[:, None] - v_self)

        @triton.jit
        def _tiled_flash_bwd_q_kernel(  # noqa: ANN202, PLR0912, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            usq_ptr,
            udr_ptr,
            rsq_ptr,
            scale_ptr,
            sq_ptr,
            sk_ptr,
            qq_ptr,
            kk_ptr,
            sv_ptr,
            v_ptr,
            gs_scaled_ptr,
            gv_scaled_ptr,
            beta_ptr,
            gamma_ptr,
            tau_ptr,
            lam_ptr,
            starts_ptr,
            z_ptr,
            dmin_ptr,
            kmin_ptr,
            c_ptr,
            gm_ptr,
            gm2_ptr,
            tie_out_ptr,
            guq_ptr,
            gq_ptr,
            row_params_ptr,
            stride,
            packed: tl.constexpr,
            heads: tl.constexpr,
            length: tl.constexpr,
            d_s: tl.constexpr,
            ds0: tl.constexpr,
            ds1: tl.constexpr,
            has_ds1: tl.constexpr,
            d_sv: tl.constexpr,
            dsv1: tl.constexpr,
            power: tl.constexpr,
        ):
            # Grid: (L // 64, B * H).
            # Sub-pass 1 computes exact tie_term[64]; Sub-pass 2 accumulates g_u_q, g_sq, and row_params.
            # Query BF16 slices are streamed from L1 right before each dot to avoid register spills.
            m = tl.program_id(0)
            bh = tl.program_id(1).to(tl.int64)
            h = (bh % heads).to(tl.int32)
            mh = bh // 2
            batch = bh // heads

            i = m * 64 + tl.arange(0, 64)
            row = bh * length + i
            mi = mh * length + i

            if packed:
                labels = starts_ptr + batch * length
                doc_i = tl.load(labels + i).to(tl.int32)
                first_doc = tl.load(labels + m * 64).to(tl.int32)
                start_k = (first_doc // 64) * 64
            else:
                start_k = 0
            end_k = (m + 1) * 64

            sign = tl.where(h % 2 == 0, 2.0, -2.0)
            b = tl.load(beta_ptr + h)
            g = tl.load(gamma_ptr + h)
            t = tl.load(tau_ptr + h)
            lambda_s = tl.load(lam_ptr + h)
            rsq_h = tl.load(rsq_ptr + h // 2)

            ds = tl.load(scale_ptr + mi)
            ds2 = ds * ds
            ok = ds2 > 1e-30
            inv = tl.where(ok, tl.div_rn(1.0, tl.where(ok, ds2, 1.0)), 0.0)
            usq_i = tl.load(usq_ptr + mi)
            udr_i = tl.load(udr_ptr + mi)
            qq_i = tl.load(qq_ptr + row)

            row_min = tl.load(dmin_ptr + row)
            row_k_min = tl.load(kmin_ptr + row)
            iz = tl.div_rn(1.0, tl.load(z_ptr + row))
            c_row = tl.load(c_ptr + row)
            dm = tl.load(gm_ptr + row)
            dm2 = tl.load(gm2_ptr + row)

            d128 = tl.arange(0, 128)
            d_s0 = tl.arange(0, ds0)
            d_s1 = 64 + tl.arange(0, ds1)
            d_sv1 = 128 + tl.arange(0, dsv1)

            # Sub-pass 1: exact tie correction scalar per query row.
            dg_sum = tl.zeros((64,), tl.float32)
            for k0 in range(start_k, end_k, 64):
                j = k0 + tl.arange(0, 64)
                mj = mh * length + j
                col = bh * length + j
                if packed:
                    valid = (j[None, :] <= i[:, None]) & (j[None, :] >= doc_i[:, None])
                else:
                    valid = j[None, :] <= i[:, None]

                q_u0 = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :])
                k_u0 = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
                uu = _tiled_dot_acc(q_u0, tl.trans(k_u0), tl.zeros((64, 64), tl.float32))
                q_u1 = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :])
                k_u1 = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
                uu = _tiled_dot_acc(q_u1, tl.trans(k_u1), uu)

                q_s0 = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :])
                k_s0 = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
                cross = _tiled_dot_acc(q_s0, tl.trans(k_s0), tl.zeros((64, 64), tl.float32))
                if has_ds1:
                    q_s1 = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :])
                    k_s1 = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])
                    cross = _tiled_dot_acc(q_s1, tl.trans(k_s1), cross)

                usq_j = tl.load(usq_ptr + mj)
                udr_j = tl.load(udr_ptr + mj)
                kk_j = tl.load(kk_ptr + col)
                d2, _, _, _, _, _, _, _ = _tiled_pair_terms(
                    i,
                    j,
                    valid,
                    uu,
                    cross,
                    usq_i,
                    usq_j,
                    udr_i,
                    udr_j,
                    qq_i,
                    kk_j,
                    rsq_h,
                    sign,
                    ok,
                    inv,
                    g,
                    t,
                    lambda_s,
                )
                w, _, base = _tiled_pair_weights(d2, row_min, valid, b, power)
                pos = d2 > 1e-30
                root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)

                gs_s0 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d128[None, :])
                v_s0 = tl.load(sv_ptr + col[:, None] * d_sv + d128[None, :])
                dw_val = _tiled_dot_acc(gs_s0, tl.trans(v_s0), tl.zeros((64, 64), tl.float32))
                gs_s1 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d_sv1[None, :])
                v_s1 = tl.load(sv_ptr + col[:, None] * d_sv + d_sv1[None, :])
                dw_val = _tiled_dot_acc(gs_s1, tl.trans(v_s1), dw_val)
                gv_s = tl.load(gv_scaled_ptr + row[:, None] * 128 + d128[None, :])
                v_u = tl.load(v_ptr + col[:, None] * 128 + d128[None, :])
                dw_val = _tiled_dot_acc(gv_s, tl.trans(v_u), dw_val)

                dw = dw_val + (dm[:, None] * root + dm2[:, None] * d2 - c_row[:, None]) * iz[:, None]
                qgap = tl.where(valid, tl.div_rn(w * dw, base), 0.0)
                dg = tl.where(valid & (d2 > row_min[:, None]), -b * qgap, 0.0)
                dg_sum += tl.sum(dg, axis=1)

            tie_term = tl.div_rn(-dg_sum, row_k_min)
            tl.store(tie_out_ptr + row, tie_term)

            # Sub-pass 2: query-side gradients (`g_u_q`, `g_sq`) and all 6 `row_params`.
            guq_dot0 = tl.zeros((64, 128), tl.float32)
            guq_dot1 = tl.zeros((64, 128), tl.float32)
            gq_dot0 = tl.zeros((64, ds0), tl.float32)
            if has_ds1:
                gq_dot1 = tl.zeros((64, ds1), tl.float32)
            sum_gs_act = tl.zeros((64,), tl.float32)
            sum_g_s = tl.zeros((64,), tl.float32)
            p0_acc = tl.zeros((64,), tl.float32)
            p1_acc = tl.zeros((64,), tl.float32)
            p2_acc = tl.zeros((64,), tl.float32)
            p3_acc = tl.zeros((64,), tl.float32)
            p4_acc = tl.zeros((64,), tl.float32)
            p5_acc = tl.zeros((64,), tl.float32)

            for k0 in range(start_k, end_k, 64):
                j = k0 + tl.arange(0, 64)
                mj = mh * length + j
                col = bh * length + j
                if packed:
                    valid = (j[None, :] <= i[:, None]) & (j[None, :] >= doc_i[:, None])
                else:
                    valid = j[None, :] <= i[:, None]

                q_u0 = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :])
                k_u0 = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
                uu = _tiled_dot_acc(q_u0, tl.trans(k_u0), tl.zeros((64, 64), tl.float32))
                q_u1 = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :])
                k_u1 = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
                uu = _tiled_dot_acc(q_u1, tl.trans(k_u1), uu)

                q_s0 = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :])
                k_s0 = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
                cross = _tiled_dot_acc(q_s0, tl.trans(k_s0), tl.zeros((64, 64), tl.float32))
                if has_ds1:
                    q_s1 = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :])
                    k_s1 = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])
                    cross = _tiled_dot_acc(q_s1, tl.trans(k_s1), cross)

                usq_j = tl.load(usq_ptr + mj)
                udr_j = tl.load(udr_ptr + mj)
                kk_j = tl.load(kk_ptr + col)
                d2, active, spatial, sem, scalar, delta, denom, time = _tiled_pair_terms(
                    i,
                    j,
                    valid,
                    uu,
                    cross,
                    usq_i,
                    usq_j,
                    udr_i,
                    udr_j,
                    qq_i,
                    kk_j,
                    rsq_h,
                    sign,
                    ok,
                    inv,
                    g,
                    t,
                    lambda_s,
                )
                w, gap, base = _tiled_pair_weights(d2, row_min, valid, b, power)
                pos = d2 > 1e-30
                root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)

                gs_s0 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d128[None, :])
                v_s0 = tl.load(sv_ptr + col[:, None] * d_sv + d128[None, :])
                dw_val = _tiled_dot_acc(gs_s0, tl.trans(v_s0), tl.zeros((64, 64), tl.float32))
                gs_s1 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d_sv1[None, :])
                v_s1 = tl.load(sv_ptr + col[:, None] * d_sv + d_sv1[None, :])
                dw_val = _tiled_dot_acc(gs_s1, tl.trans(v_s1), dw_val)
                gv_s = tl.load(gv_scaled_ptr + row[:, None] * 128 + d128[None, :])
                v_u = tl.load(v_ptr + col[:, None] * 128 + d128[None, :])
                dw_val = _tiled_dot_acc(gv_s, tl.trans(v_u), dw_val)

                dw = dw_val + (dm[:, None] * root + dm2[:, None] * d2 - c_row[:, None]) * iz[:, None]
                qgap = tl.where(valid, tl.div_rn(w * dw, base), 0.0)
                dg = tl.where(valid & (d2 > row_min[:, None]), -b * qgap, 0.0)
                tied = valid & (d2 == row_min[:, None])
                dr = tl.where(pos, tl.div_rn(0.5, tl.where(pos, root, 1.0)), 0.0)
                grad = tl.where(
                    valid,
                    w * iz[:, None] * (dm2[:, None] + dm[:, None] * dr)
                    + dg
                    + tl.where(tied, tie_term[:, None], 0.0),
                    0.0,
                )
                gs = tl.where(valid & (spatial > 0.0), grad * inv[:, None], 0.0)
                gs_act = tl.where(active, gs, 0.0)
                g_s_dist = tl.where(valid & (scalar > 0.0), grad * lambda_s, 0.0)

                p0_acc += tl.sum(gs, axis=1)
                p1_acc += tl.sum(tl.where(valid, grad * sem, 0.0), axis=1)
                p2_acc += tl.sum(tl.where(valid, qgap * gap, 0.0), axis=1)
                gt = tl.div_rn(2.0 * g * delta * delta, denom)
                p3_acc += tl.sum(tl.where(valid, grad * gt, 0.0), axis=1)
                dt = tl.div_rn(time * delta, t * t * denom)
                p4_acc += tl.sum(tl.where(valid, grad * dt, 0.0), axis=1)
                p5_acc += tl.sum(tl.where(valid, grad * scalar, 0.0), axis=1)

                gs_act_16 = gs_act.to(tl.bfloat16)
                g_s_16 = g_s_dist.to(tl.bfloat16)
                sum_gs_act += tl.sum(gs_act_16.to(tl.float32), axis=1)
                sum_g_s += tl.sum(g_s_16.to(tl.float32), axis=1)

                k_u0_b = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
                guq_dot0 = _tiled_dot_acc(gs_act_16, k_u0_b, guq_dot0)
                k_u1_b = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
                guq_dot1 = _tiled_dot_acc(gs_act_16, k_u1_b, guq_dot1)

                k_s0_b = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
                gq_dot0 = _tiled_dot_acc(g_s_16, k_s0_b, gq_dot0)
                if has_ds1:
                    k_s1_b = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])
                    gq_dot1 = _tiled_dot_acc(g_s_16, k_s1_b, gq_dot1)

            q_u0_f = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :]).to(tl.float32)
            q_u1_f = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :]).to(tl.float32)
            tl.store(
                guq_ptr + row[:, None] * 256 + d128[None, :],
                2.0 * (sum_gs_act[:, None] * q_u0_f - guq_dot0),
            )
            tl.store(
                guq_ptr + row[:, None] * 256 + (128 + d128)[None, :],
                2.0 * (sum_gs_act[:, None] * q_u1_f - guq_dot1),
            )

            q_s0_f = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :]).to(tl.float32)
            tl.store(
                gq_ptr + row[:, None] * d_s + d_s0[None, :],
                2.0 * (sum_g_s[:, None] * q_s0_f - gq_dot0),
            )
            if has_ds1:
                q_s1_f = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :]).to(tl.float32)
                tl.store(
                    gq_ptr + row[:, None] * d_s + d_s1[None, :],
                    2.0 * (sum_g_s[:, None] * q_s1_f - gq_dot1),
                )

            s64 = tl.zeros((), tl.int64) + stride
            tl.store(row_params_ptr + row, p0_acc)
            tl.store(
                row_params_ptr + s64 + row,
                tl.div_rn(-2.0 * p1_acc, tl.where(ok, ds, 1.0)),
            )
            tl.store(row_params_ptr + 2 * s64 + row, -p2_acc)
            tl.store(row_params_ptr + 3 * s64 + row, tl.where(ok, p3_acc, 0.0))
            tl.store(row_params_ptr + 4 * s64 + row, tl.where(ok, p4_acc, 0.0))
            tl.store(row_params_ptr + 5 * s64 + row, p5_acc)

        @triton.jit
        def _tiled_flash_bwd_kv_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            usq_ptr,
            udr_ptr,
            rsq_ptr,
            scale_ptr,
            sq_ptr,
            sk_ptr,
            qq_ptr,
            kk_ptr,
            gs_scaled_ptr,
            gv_scaled_ptr,
            gv_ptr,
            beta_ptr,
            gamma_ptr,
            tau_ptr,
            lam_ptr,
            starts_ptr,
            dmin_ptr,
            gsv_ptr,
            gvec_ptr,
            packed: tl.constexpr,
            heads: tl.constexpr,
            length: tl.constexpr,
            n_q_tiles_pow2: tl.constexpr,
            d_s: tl.constexpr,
            ds0: tl.constexpr,
            ds1: tl.constexpr,
            has_ds1: tl.constexpr,
            d_sv: tl.constexpr,
            dsv1: tl.constexpr,
            power: tl.constexpr,
        ):
            # Grid: (L // 64, B * H). Single pass over reachable Q tiles for value grads `g_sv`, `g_v_vec`.
            # Separating value grads from key grads keeps every kernel spill-free with K pinned in regs.
            n = tl.program_id(0)
            bh = tl.program_id(1).to(tl.int64)
            h = (bh % heads).to(tl.int32)
            mh = bh // 2
            batch = bh // heads

            j = n * 64 + tl.arange(0, 64)
            col = bh * length + j
            mj = mh * length + j

            if packed:
                labels = starts_ptr + batch * length
                stop_m = _tiled_query_stop(starts_ptr, batch, n, length, n_q_tiles_pow2)
            else:
                stop_m = length

            sign = tl.where(h % 2 == 0, 2.0, -2.0)
            b = tl.load(beta_ptr + h)
            g = tl.load(gamma_ptr + h)
            t = tl.load(tau_ptr + h)
            lambda_s = tl.load(lam_ptr + h)
            rsq_h = tl.load(rsq_ptr + h // 2)

            usq_j = tl.load(usq_ptr + mj)
            udr_j = tl.load(udr_ptr + mj)
            kk_j = tl.load(kk_ptr + col)

            d128 = tl.arange(0, 128)
            d_s0 = tl.arange(0, ds0)
            d_s1 = 64 + tl.arange(0, ds1)
            d_sv1 = 128 + tl.arange(0, dsv1)

            k_u0 = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
            k_u1 = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
            k_s0 = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
            if has_ds1:
                k_s1 = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])

            acc_gsv0 = tl.zeros((64, 128), tl.float32)
            acc_gsv1 = tl.zeros((64, dsv1), tl.float32)
            acc_gv = tl.zeros((64, 128), tl.float32)

            for m0 in range(n * 64, stop_m, 64):
                i = m0 + tl.arange(0, 64)
                row = bh * length + i
                mi = mh * length + i
                if packed:
                    doc_i = tl.load(labels + i).to(tl.int32)
                    valid = (j[None, :] <= i[:, None]) & (j[None, :] >= doc_i[:, None])
                else:
                    valid = j[None, :] <= i[:, None]

                ds = tl.load(scale_ptr + mi)
                ds2 = ds * ds
                ok = ds2 > 1e-30
                inv = tl.where(ok, tl.div_rn(1.0, tl.where(ok, ds2, 1.0)), 0.0)
                usq_i = tl.load(usq_ptr + mi)
                udr_i = tl.load(udr_ptr + mi)
                qq_i = tl.load(qq_ptr + row)
                row_min = tl.load(dmin_ptr + row)

                q_u0 = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :])
                uu = _tiled_dot_acc(q_u0, tl.trans(k_u0), tl.zeros((64, 64), tl.float32))
                q_u1 = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :])
                uu = _tiled_dot_acc(q_u1, tl.trans(k_u1), uu)

                q_s0 = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :])
                cross = _tiled_dot_acc(q_s0, tl.trans(k_s0), tl.zeros((64, 64), tl.float32))
                if has_ds1:
                    q_s1 = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :])
                    cross = _tiled_dot_acc(q_s1, tl.trans(k_s1), cross)

                d2, _, _, _, _, _, _, _ = _tiled_pair_terms(
                    i,
                    j,
                    valid,
                    uu,
                    cross,
                    usq_i,
                    usq_j,
                    udr_i,
                    udr_j,
                    qq_i,
                    kk_j,
                    rsq_h,
                    sign,
                    ok,
                    inv,
                    g,
                    t,
                    lambda_s,
                )
                w, _, _ = _tiled_pair_weights(d2, row_min, valid, b, power)
                w_t = tl.trans(w.to(tl.bfloat16))

                gs_s0 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d128[None, :])
                acc_gsv0 = _tiled_dot_acc(w_t, gs_s0, acc_gsv0)
                gs_s1 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d_sv1[None, :])
                acc_gsv1 = _tiled_dot_acc(w_t, gs_s1, acc_gsv1)
                gv_s = tl.load(gv_scaled_ptr + row[:, None] * 128 + d128[None, :])
                acc_gv = _tiled_dot_acc(w_t, gv_s, acc_gv)

            tl.store(gsv_ptr + col[:, None] * d_sv + d128[None, :], acc_gsv0)
            tl.store(gsv_ptr + col[:, None] * d_sv + d_sv1[None, :], acc_gsv1)
            gv_self = tl.load(gv_ptr + col[:, None] * 128 + d128[None, :]).to(tl.float32)
            tl.store(gvec_ptr + col[:, None] * 128 + d128[None, :], acc_gv - gv_self)

        @triton.jit
        def _tiled_flash_bwd_k_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            u_ptr,
            usq_ptr,
            udr_ptr,
            rsq_ptr,
            scale_ptr,
            sq_ptr,
            sk_ptr,
            qq_ptr,
            kk_ptr,
            sv_ptr,
            v_ptr,
            gs_scaled_ptr,
            gv_scaled_ptr,
            beta_ptr,
            gamma_ptr,
            tau_ptr,
            lam_ptr,
            starts_ptr,
            z_ptr,
            dmin_ptr,
            c_ptr,
            gm_ptr,
            gm2_ptr,
            tie_ptr,
            guk_ptr,
            gk_ptr,
            cols_ptr,
            packed: tl.constexpr,
            heads: tl.constexpr,
            length: tl.constexpr,
            n_q_tiles_pow2: tl.constexpr,
            d_s: tl.constexpr,
            ds0: tl.constexpr,
            ds1: tl.constexpr,
            has_ds1: tl.constexpr,
            d_sv: tl.constexpr,
            dsv1: tl.constexpr,
            power: tl.constexpr,
        ):
            # Grid: (L // 64, B * H). Single pass over reachable Q tiles for `g_u_k`, `g_sk`, `cols`.
            # Consumes precomputed `d_min` and `tie_term` per query row.
            n = tl.program_id(0)
            bh = tl.program_id(1).to(tl.int64)
            h = (bh % heads).to(tl.int32)
            mh = bh // 2
            batch = bh // heads

            j = n * 64 + tl.arange(0, 64)
            col = bh * length + j
            mj = mh * length + j

            if packed:
                labels = starts_ptr + batch * length
                stop_m = _tiled_query_stop(starts_ptr, batch, n, length, n_q_tiles_pow2)
            else:
                stop_m = length

            sign = tl.where(h % 2 == 0, 2.0, -2.0)
            b = tl.load(beta_ptr + h)
            g = tl.load(gamma_ptr + h)
            t = tl.load(tau_ptr + h)
            lambda_s = tl.load(lam_ptr + h)
            rsq_h = tl.load(rsq_ptr + h // 2)

            usq_j = tl.load(usq_ptr + mj)
            udr_j = tl.load(udr_ptr + mj)
            kk_j = tl.load(kk_ptr + col)

            d128 = tl.arange(0, 128)
            d_s0 = tl.arange(0, ds0)
            d_s1 = 64 + tl.arange(0, ds1)
            d_sv1 = 128 + tl.arange(0, dsv1)

            guk_dot0 = tl.zeros((64, 128), tl.float32)
            guk_dot1 = tl.zeros((64, 128), tl.float32)
            gk_dot0 = tl.zeros((64, ds0), tl.float32)
            if has_ds1:
                gk_dot1 = tl.zeros((64, ds1), tl.float32)
            col_gs = tl.zeros((64,), tl.float32)
            col_gs_act = tl.zeros((64,), tl.float32)
            col_g_s = tl.zeros((64,), tl.float32)

            for m0 in range(n * 64, stop_m, 64):
                i = m0 + tl.arange(0, 64)
                row = bh * length + i
                mi = mh * length + i
                if packed:
                    doc_i = tl.load(labels + i).to(tl.int32)
                    valid = (j[None, :] <= i[:, None]) & (j[None, :] >= doc_i[:, None])
                else:
                    valid = j[None, :] <= i[:, None]

                ds = tl.load(scale_ptr + mi)
                ds2 = ds * ds
                ok = ds2 > 1e-30
                inv = tl.where(ok, tl.div_rn(1.0, tl.where(ok, ds2, 1.0)), 0.0)
                usq_i = tl.load(usq_ptr + mi)
                udr_i = tl.load(udr_ptr + mi)
                qq_i = tl.load(qq_ptr + row)

                row_min = tl.load(dmin_ptr + row)
                iz = tl.div_rn(1.0, tl.load(z_ptr + row))
                c_row = tl.load(c_ptr + row)
                dm = tl.load(gm_ptr + row)
                dm2 = tl.load(gm2_ptr + row)
                tie_term = tl.load(tie_ptr + row)

                q_u0 = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :])
                k_u0 = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :])
                uu = _tiled_dot_acc(q_u0, tl.trans(k_u0), tl.zeros((64, 64), tl.float32))
                q_u1 = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :])
                k_u1 = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :])
                uu = _tiled_dot_acc(q_u1, tl.trans(k_u1), uu)

                q_s0 = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :])
                k_s0 = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :])
                cross = _tiled_dot_acc(q_s0, tl.trans(k_s0), tl.zeros((64, 64), tl.float32))
                if has_ds1:
                    q_s1 = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :])
                    k_s1 = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :])
                    cross = _tiled_dot_acc(q_s1, tl.trans(k_s1), cross)

                d2, active, spatial, _, scalar, _, _, _ = _tiled_pair_terms(
                    i,
                    j,
                    valid,
                    uu,
                    cross,
                    usq_i,
                    usq_j,
                    udr_i,
                    udr_j,
                    qq_i,
                    kk_j,
                    rsq_h,
                    sign,
                    ok,
                    inv,
                    g,
                    t,
                    lambda_s,
                )
                w, _, base = _tiled_pair_weights(d2, row_min, valid, b, power)
                pos = d2 > 1e-30
                root = tl.where(pos, tl.sqrt_rn(tl.where(pos, d2, 1.0)), 0.0)

                gs_s0 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d128[None, :])
                v_s0 = tl.load(sv_ptr + col[:, None] * d_sv + d128[None, :])
                dw_val = _tiled_dot_acc(gs_s0, tl.trans(v_s0), tl.zeros((64, 64), tl.float32))
                gs_s1 = tl.load(gs_scaled_ptr + row[:, None] * d_sv + d_sv1[None, :])
                v_s1 = tl.load(sv_ptr + col[:, None] * d_sv + d_sv1[None, :])
                dw_val = _tiled_dot_acc(gs_s1, tl.trans(v_s1), dw_val)
                gv_s = tl.load(gv_scaled_ptr + row[:, None] * 128 + d128[None, :])
                v_u = tl.load(v_ptr + col[:, None] * 128 + d128[None, :])
                dw_val = _tiled_dot_acc(gv_s, tl.trans(v_u), dw_val)

                dw = dw_val + (dm[:, None] * root + dm2[:, None] * d2 - c_row[:, None]) * iz[:, None]
                qgap = tl.where(valid, tl.div_rn(w * dw, base), 0.0)
                dg = tl.where(valid & (d2 > row_min[:, None]), -b * qgap, 0.0)
                tied = valid & (d2 == row_min[:, None])
                dr = tl.where(pos, tl.div_rn(0.5, tl.where(pos, root, 1.0)), 0.0)
                grad = tl.where(
                    valid,
                    w * iz[:, None] * (dm2[:, None] + dm[:, None] * dr)
                    + dg
                    + tl.where(tied, tie_term[:, None], 0.0),
                    0.0,
                )
                gs = tl.where(valid & (spatial > 0.0), grad * inv[:, None], 0.0)
                gs_act = tl.where(active, gs, 0.0)
                g_s_dist = tl.where(valid & (scalar > 0.0), grad * lambda_s, 0.0)

                gs_act_16 = gs_act.to(tl.bfloat16)
                g_s_16 = g_s_dist.to(tl.bfloat16)
                col_gs += tl.sum(gs, axis=0)
                col_gs_act += tl.sum(gs_act_16.to(tl.float32), axis=0)
                col_g_s += tl.sum(g_s_16.to(tl.float32), axis=0)

                gs_act_t = tl.trans(gs_act_16)
                q_u0_b = tl.load(u_ptr + mi[:, None] * 256 + d128[None, :])
                guk_dot0 = _tiled_dot_acc(gs_act_t, q_u0_b, guk_dot0)
                q_u1_b = tl.load(u_ptr + mi[:, None] * 256 + (128 + d128)[None, :])
                guk_dot1 = _tiled_dot_acc(gs_act_t, q_u1_b, guk_dot1)

                g_s_t = tl.trans(g_s_16)
                q_s0_b = tl.load(sq_ptr + row[:, None] * d_s + d_s0[None, :])
                gk_dot0 = _tiled_dot_acc(g_s_t, q_s0_b, gk_dot0)
                if has_ds1:
                    q_s1_b = tl.load(sq_ptr + row[:, None] * d_s + d_s1[None, :])
                    gk_dot1 = _tiled_dot_acc(g_s_t, q_s1_b, gk_dot1)

            k_u0_f = tl.load(u_ptr + mj[:, None] * 256 + d128[None, :]).to(tl.float32)
            k_u1_f = tl.load(u_ptr + mj[:, None] * 256 + (128 + d128)[None, :]).to(tl.float32)
            tl.store(
                guk_ptr + col[:, None] * 256 + d128[None, :],
                2.0 * (col_gs_act[:, None] * k_u0_f - guk_dot0),
            )
            tl.store(
                guk_ptr + col[:, None] * 256 + (128 + d128)[None, :],
                2.0 * (col_gs_act[:, None] * k_u1_f - guk_dot1),
            )

            k_s0_f = tl.load(sk_ptr + col[:, None] * d_s + d_s0[None, :]).to(tl.float32)
            tl.store(
                gk_ptr + col[:, None] * d_s + d_s0[None, :],
                2.0 * (col_g_s[:, None] * k_s0_f - gk_dot0),
            )
            if has_ds1:
                k_s1_f = tl.load(sk_ptr + col[:, None] * d_s + d_s1[None, :]).to(tl.float32)
                tl.store(
                    gk_ptr + col[:, None] * d_s + d_s1[None, :],
                    2.0 * (col_g_s[:, None] * k_s1_f - gk_dot1),
                )

            tl.store(cols_ptr + col, col_gs)


def tiled_flash_alg_attn_shapes(  # noqa: PLR0913
    heads: int,
    length: int,
    *,
    d_u: int,
    d_v: int,
    d_s: int,
    d_sv: int,
) -> bool:
    """Whether zero-HBM-pair-scratch tiled Hopper attention supports these dimensions."""
    return (
        heads >= 2
        and heads % 2 == 0
        and length >= 64
        and length % 64 == 0
        and d_u == 256
        and d_v == 128
        and (d_s, d_sv) in {(96, 192), (128, 256)}
    )


def _split_dims(d_s: int, d_sv: int) -> tuple[int, int, bool, int]:  # pragma: no cover
    ds0 = 64 if d_s == 96 else 128
    ds1 = 32
    has_ds1 = d_s == 96
    dsv1 = 64 if d_sv == 192 else 128
    return ds0, ds1, has_ds1, dsv1


def _pipe_stages(device: torch.device, seq_len: int, *, d_s: int = 96) -> int:  # pragma: no cover
    if seq_len <= 64 or device.type != "cuda" or d_s > 96:
        return 1
    major, _ = torch.cuda.get_device_capability(device)
    return 2 if major >= 9 else 1


def _tiled_norms(  # pragma: no cover
    u: Tensor,
    role: Tensor,
    q: Tensor,
    k: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch, heads, length, d_s = q.shape
    d_u = int(u.shape[-1])
    usq = u.new_empty(u.shape[:-1], dtype=torch.float32)
    udr = torch.empty_like(usq)
    qq = usq.new_empty(q.shape[:-1])
    kk = torch.empty_like(qq)
    _ = _tiled_norms_kernel[(int(triton.cdiv(length, 8)), batch * heads)](
        u,
        role,
        q,
        k,
        usq,
        udr,
        qq,
        kk,
        length,
        int(u.shape[1]),
        d_u,
        d_s,
        int(triton.next_power_of_2(d_u)),
        int(triton.next_power_of_2(d_s)),
        enable_fp_fusion=True,
    )
    return usq, udr, qq, kk


def launch_tiled_flash_alg_attn_fwd(  # noqa: PLR0914 # pragma: no cover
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
    """Launch zero-HBM-pair-scratch tiled Hopper causal bipolar algebraic attention forward.

    Returns `(s_agg, v_agg, mean_d, mean_d2, z_out, d_min, k_min)` in FP32.
    """
    u_c, r_pos, d_scale_m, sq_c, sk_c, sv, v_vec, beta, gamma_t, tau, lam_s = inputs
    bsz, n_heads, seq_len, d_sv = sv.shape
    d_u = int(u_c.shape[-1])
    d_v = int(v_vec.shape[-1])
    d_s = int(sq_c.shape[-1])
    if log2_power < 0 or not tiled_flash_alg_attn_shapes(
        n_heads, seq_len, d_u=d_u, d_v=d_v, d_s=d_s, d_sv=d_sv
    ):
        raise ValueError(
            f"Unsupported tiled Flash-Algebraic Attention shape: heads={n_heads}, "
            + f"seq_len={seq_len}, d_u={d_u}, d_v={d_v}, d_s={d_s}, d_sv={d_sv}, "
            + f"log2_power={log2_power}"
        )

    starts_c = normalize_attention_starts(starts, bsz, seq_len, sv.device)
    s_agg = beta.new_empty(sv.shape)
    v_agg = beta.new_empty(v_vec.shape)
    mean_d = beta.new_empty((bsz, n_heads, seq_len))
    mean_d2 = beta.new_empty((bsz, n_heads, seq_len))
    z_out = beta.new_empty((bsz, n_heads, seq_len))
    d_min = beta.new_empty((bsz, n_heads, seq_len))
    k_min = beta.new_empty((bsz, n_heads, seq_len))
    if bsz == 0:
        return s_agg, v_agg, mean_d, mean_d2, z_out, d_min, k_min

    u_sq, u_dot_r, q_norm, k_norm = _tiled_norms(u_c, r_pos, sq_c, sk_c)
    r_sq = (r_pos * r_pos).sum(dim=-1)

    ds0, ds1, has_ds1, dsv1 = _split_dims(d_s, d_sv)
    _ = _tiled_flash_fwd_kernel[(seq_len // 64, bsz * n_heads)](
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
        z_out if starts_c is None else starts_c,
        s_agg,
        v_agg,
        mean_d,
        mean_d2,
        z_out,
        d_min,
        k_min,
        starts_c is not None,
        n_heads,
        seq_len,
        d_s,
        ds0,
        ds1,
        has_ds1,
        d_sv,
        dsv1,
        log2_power,
        num_warps=8,
        num_stages=_pipe_stages(u_c.device, seq_len, d_s=d_s),
        enable_fp_fusion=True,
    )
    return s_agg, v_agg, mean_d, mean_d2, z_out, d_min, k_min


def launch_tiled_flash_alg_attn_bwd(  # noqa: PLR0914 # pragma: no cover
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
    """Launch zero-HBM-pair-scratch, atomic-free tiled Hopper algebraic attention backward.

    `saved` carries the 11 forward inputs followed by the 7 forward outputs
    `(s_agg, v_agg, mean_d, mean_d2, z_out, d_min, k_min)`.
    Activation inputs `u_c, sq_c, sk_c, sv, v_vec` are BF16; all returned gradients are FP32.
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
        d_min,
        k_min,
    ) = saved
    g_s_agg, g_v_agg, g_md, g_md2 = grads
    bsz, n_heads, seq_len, d_sv = sv.shape
    n_metric_heads = int(u_c.shape[1])
    d_u = int(u_c.shape[-1])
    d_v = int(v_vec.shape[-1])
    d_s = int(sq_c.shape[-1])
    if log2_power < 0 or not tiled_flash_alg_attn_shapes(
        n_heads, seq_len, d_u=d_u, d_v=d_v, d_s=d_s, d_sv=d_sv
    ):
        raise ValueError(
            f"Unsupported tiled Flash-Algebraic Attention shape: heads={n_heads}, "
            + f"seq_len={seq_len}, d_u={d_u}, d_v={d_v}, d_s={d_s}, d_sv={d_sv}, "
            + f"log2_power={log2_power}"
        )

    starts_c = normalize_attention_starts(starts, bsz, seq_len, sv.device)
    if bsz == 0:
        return (
            beta.new_empty(u_c.shape),
            torch.zeros_like(r_pos),
            torch.zeros_like(d_scale_m),
            beta.new_empty(sq_c.shape),
            beta.new_empty(sk_c.shape),
            beta.new_empty(sv.shape),
            beta.new_empty(v_vec.shape),
            torch.zeros_like(beta),
            torch.zeros_like(gamma_t),
            torch.zeros_like(tau),
            torch.zeros_like(lam_s),
        )

    bd_sv = max(16, int(triton.next_power_of_2(d_sv)))
    bd_v = max(16, int(triton.next_power_of_2(d_v)))
    ds0, ds1, has_ds1, dsv1 = _split_dims(d_s, d_sv)
    n_q_tiles_pow2 = max(32, int(triton.next_power_of_2(seq_len // 64)))
    eff_starts = z_out if starts_c is None else starts_c
    packed = starts_c is not None

    u_sq, u_dot_r, q_norm, k_norm = _tiled_norms(u_c, r_pos, sq_c, sk_c)
    r_sq = (r_pos * r_pos).sum(dim=-1)

    gs_scaled = torch.empty_like(sv)
    gv_scaled = torch.empty_like(v_vec)
    c_row = torch.empty_like(mean_d)
    _ = _tiled_row_dot_kernel[(int(triton.cdiv(c_row.numel(), 8)),)](
        g_s_agg,
        s_agg,
        g_v_agg,
        v_agg,
        v_vec,
        g_md,
        mean_d,
        g_md2,
        mean_d2,
        c_row,
        c_row.numel(),
        d_sv,
        d_v,
        bd_sv,
        bd_v,
        z_out,
        gs_scaled,
        gv_scaled,
        enable_fp_fusion=True,
    )

    tie_out = torch.empty_like(mean_d)
    g_u_q = beta.new_empty((bsz, n_heads, seq_len, d_u))
    g_u_k = torch.empty_like(g_u_q)
    g_sq = beta.new_empty(sq_c.shape)
    g_sk = beta.new_empty(sk_c.shape)
    g_sv = beta.new_empty(sv.shape)
    g_v_vec = beta.new_empty(v_vec.shape)
    params = beta.new_empty((6, bsz, n_heads, seq_len))
    cols = torch.empty_like(mean_d)

    grid = (seq_len // 64, bsz * n_heads)
    _ = _tiled_flash_bwd_q_kernel[grid](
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
        gs_scaled,
        gv_scaled,
        beta,
        gamma_t,
        tau,
        lam_s,
        eff_starts,
        z_out,
        d_min,
        k_min,
        c_row,
        g_md,
        g_md2,
        tie_out,
        g_u_q,
        g_sq,
        params,
        z_out.numel(),
        packed,
        n_heads,
        seq_len,
        d_s,
        ds0,
        ds1,
        has_ds1,
        d_sv,
        dsv1,
        log2_power,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=True,
    )

    _ = _tiled_flash_bwd_kv_kernel[grid](
        u_c,
        u_sq,
        u_dot_r,
        r_sq,
        d_scale_m,
        sq_c,
        sk_c,
        q_norm,
        k_norm,
        gs_scaled,
        gv_scaled,
        g_v_agg,
        beta,
        gamma_t,
        tau,
        lam_s,
        eff_starts,
        d_min,
        g_sv,
        g_v_vec,
        packed,
        n_heads,
        seq_len,
        n_q_tiles_pow2,
        d_s,
        ds0,
        ds1,
        has_ds1,
        d_sv,
        dsv1,
        log2_power,
        num_warps=8,
        num_stages=_pipe_stages(u_c.device, seq_len, d_s=d_s),
        enable_fp_fusion=True,
    )

    _ = _tiled_flash_bwd_k_kernel[grid](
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
        gs_scaled,
        gv_scaled,
        beta,
        gamma_t,
        tau,
        lam_s,
        eff_starts,
        z_out,
        d_min,
        c_row,
        g_md,
        g_md2,
        tie_out,
        g_u_k,
        g_sk,
        cols,
        packed,
        n_heads,
        seq_len,
        n_q_tiles_pow2,
        d_s,
        ds0,
        ds1,
        has_ds1,
        d_sv,
        dsv1,
        log2_power,
        num_warps=8,
        num_stages=1,
        enable_fp_fusion=True,
    )

    g_u_c = beta.new_empty(u_c.shape)
    partial = beta.new_empty((bsz, n_metric_heads, seq_len // 16, d_u))
    g_scale = torch.empty_like(d_scale_m)
    _ = _tiled_bipolar_kernel[(seq_len // 16, bsz * n_metric_heads)](
        u_c,
        r_pos,
        g_u_q,
        g_u_k,
        params[0],
        cols,
        g_u_c,
        partial,
        params[1],
        g_scale,
        seq_len,
        d_u,
        n_metric_heads,
        enable_fp_fusion=True,
    )
    g_rsq = params[0].view(bsz, n_metric_heads, 2, seq_len).sum(dim=(0, 2, 3))
    g_role = partial.sum(dim=(0, 2)) + 2.0 * g_rsq[:, None] * r_pos
    gb, gg, gt, gl = (t.clone() for t in params[2:].sum(dim=(1, 3)).unbind())
    return g_u_c, g_role, g_scale, g_sq, g_sk, g_sv, g_v_vec, gb, gg, gt, gl


def _dotted_name(node: ast.expr) -> str | None:  # pragma: no cover
    """Return `a.b.c` for a pure name/attribute chain, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def audit_tiled_attn_kernel_sources() -> dict[str, tuple[str, ...]]:
    """Audit AST of all pure-forward tiled attention Triton kernels for prohibited transcendentals."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in PURE_FORWARD_TRITON_ATTN_KERNEL_NAMES
    }
    violations: dict[str, tuple[str, ...]] = {}
    for name in PURE_FORWARD_TRITON_ATTN_KERNEL_NAMES:
        fn_node = funcs.get(name)
        if fn_node is None:  # pragma: no cover
            violations[name] = ("missing_kernel_definition",)
            continue
        found: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Attribute) and _PROHIBITED_TRITON_OP.fullmatch(sub.attr):
                found.add(_dotted_name(sub) or f"<expr>.{sub.attr}")  # pragma: no cover
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and _PROHIBITED_TRITON_OP.fullmatch(sub.func.id)
            ):
                found.add(sub.func.id)  # pragma: no cover
        violations[name] = tuple(sorted(found))
    return violations
