"""Fused Hopper Triton CUDA kernels for Arm C spatial channel projections and geometric stream.

Replaces skinny FP32 channel GEMMs (`cutlass_80`) and Inductor gather/permute/clone chains with
register-resident FP32 FMA Triton kernels directly on contiguous `(B, L, C, N)` spatial tensors:

  1. `launch_channel_proj_fwd` / `launch_channel_proj_bwd`:
     Fused channel mixing `out[..., c_out, d] = sum_{c_in} weight[c_out, c_in] * x[..., c_in, d]`.
  2. `launch_anchor_project_uv_fwd` / `launch_anchor_project_uv_bwd`:
     Fused document-anchor subtraction `x - x[starts]`, channel projection `w_uv`, and direct
     scatter into attention layouts `u_flat: (B, H_m, L, C_m * N)` and `v_flat: (B, H, L, C_h * N)`,
     with deterministic atomic-free two-pass tile-carry backward for `g_x` and `g_w_uv`.
  3. `launch_combine_spatial_out_fwd` / `launch_combine_spatial_out_bwd`:
     Fused head-unpermute + output channel projection + scaled residual add
     `x_out = x + res_alpha * (w_out @ v_agg)`.

Triton is imported conditionally behind `try: import triton` so CPU-only environments (local tests
and static typechecking) have zero Triton dependency. Every kernel is strictly transcendental-free.
"""

# Triton's `@triton.jit` AST compiler evaluates parameter annotations as runtime globals and
# rejects non-`tl.constexpr` annotations; all Python launchers below are strictly typed by basedpyright.
# ruff: noqa: ANN001

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import torch

from aro._triton_ops import audit_triton_ast_for_transcendentals

MAX_GEOM_CHANNELS = 16
MAX_GEOM_DIM = 256

PURE_GEOM_TRITON_KERNEL_NAMES: tuple[str, ...] = (
    "_channel_proj_fwd_kernel",
    "_channel_proj_bwd_kernel",
    "_anchor_project_uv_fwd_kernel",
    "_anchor_project_uv_bwd_kernel",
    "_anchor_carry_apply_kernel",
    "_combine_spatial_out_fwd_kernel",
    "_combine_spatial_out_bwd_kernel",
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
    _channel_proj_fwd_kernel: _TritonLauncher
    _channel_proj_bwd_kernel: _TritonLauncher
    _anchor_project_uv_fwd_kernel: _TritonLauncher
    _anchor_project_uv_bwd_kernel: _TritonLauncher
    _anchor_carry_apply_kernel: _TritonLauncher
    _combine_spatial_out_fwd_kernel: _TritonLauncher
    _combine_spatial_out_bwd_kernel: _TritonLauncher
else:
    try:  # pragma: no cover
        import triton
        import triton.language as tl

        TRITON_AVAILABLE = True
    except ImportError:  # pragma: no cover
        TRITON_AVAILABLE = False

    if TRITON_AVAILABLE:  # pragma: no cover

        @triton.jit
        def _channel_proj_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            w_ptr,
            x_ptr,
            out_ptr,
            n_tok,
            c_in: tl.constexpr,
            c_out: tl.constexpr,
            dim_n: tl.constexpr,
            co_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Register-resident FP32 FMA channel projection `(n_tok, C_in, N) -> (n_tok, C_out, N)`."""
            pid = tl.program_id(0)
            zero64 = tl.full((), 0, dtype=tl.int64)
            co_offs = tl.arange(0, co_pad)
            n_offs = tl.arange(0, n_pad)
            co_mask = co_offs < c_out
            n_mask = n_offs < dim_n
            out_offs = co_offs[:, None] * dim_n + n_offs[None, :]
            out_mask = co_mask[:, None] & n_mask[None, :]
            stride_in = zero64 + c_in * dim_n
            stride_out = zero64 + c_out * dim_n

            for t_i in range(tok_blk):
                tok = pid * tok_blk + t_i
                if tok < n_tok:
                    tok64 = zero64 + tok
                    x_base = x_ptr + tok64 * stride_in
                    out_base = out_ptr + tok64 * stride_out
                    acc = tl.zeros((co_pad, n_pad), dtype=tl.float32)
                    for c_i in tl.static_range(c_in):
                        x_c = tl.load(x_base + c_i * dim_n + n_offs, mask=n_mask, other=0.0)
                        w_c = tl.load(w_ptr + co_offs * c_in + c_i, mask=co_mask, other=0.0)
                        acc += w_c[:, None] * x_c[None, :]
                    tl.store(out_base + out_offs, acc, mask=out_mask)

        @triton.jit
        def _channel_proj_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            w_ptr,
            x_ptr,
            go_ptr,
            gx_ptr,
            part_gw_ptr,
            n_tok,
            c_in: tl.constexpr,
            c_out: tl.constexpr,
            dim_n: tl.constexpr,
            ci_pad: tl.constexpr,
            co_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Deterministic atomic-free backward for channel projection (`g_x` + CTA-partial `g_w`)."""
            pid = tl.program_id(0)
            zero64 = tl.full((), 0, dtype=tl.int64)
            pid64 = zero64 + pid
            ci_offs = tl.arange(0, ci_pad)
            co_offs = tl.arange(0, co_pad)
            n_offs = tl.arange(0, n_pad)
            ci_mask = ci_offs < c_in
            co_mask = co_offs < c_out
            n_mask = n_offs < dim_n
            in_offs = ci_offs[:, None] * dim_n + n_offs[None, :]
            in_mask = ci_mask[:, None] & n_mask[None, :]
            stride_in = zero64 + c_in * dim_n
            stride_out = zero64 + c_out * dim_n

            acc_gw = tl.zeros((co_pad, ci_pad), dtype=tl.float32)
            for t_i in range(tok_blk):
                tok = pid * tok_blk + t_i
                if tok < n_tok:
                    tok64 = zero64 + tok
                    x_base = x_ptr + tok64 * stride_in
                    go_base = go_ptr + tok64 * stride_out
                    gx_base = gx_ptr + tok64 * stride_in
                    x_tok = tl.load(x_base + in_offs, mask=in_mask, other=0.0)
                    gx_tok = tl.zeros((ci_pad, n_pad), dtype=tl.float32)
                    for c_o in tl.static_range(c_out):
                        dy_c = tl.load(go_base + c_o * dim_n + n_offs, mask=n_mask, other=0.0)
                        w_c = tl.load(w_ptr + c_o * c_in + ci_offs, mask=ci_mask, other=0.0)
                        gx_tok += w_c[:, None] * dy_c[None, :]
                        dot_c = tl.sum(x_tok * dy_c[None, :], axis=1)
                        acc_gw += tl.where(co_offs[:, None] == c_o, dot_c[None, :], 0.0)
                    tl.store(gx_base + in_offs, gx_tok, mask=in_mask)

            gw_offs = pid64 * (c_out * c_in) + co_offs[:, None] * c_in + ci_offs[None, :]
            tl.store(part_gw_ptr + gw_offs, acc_gw, mask=co_mask[:, None] & ci_mask[None, :])

        @triton.jit
        def _anchor_project_uv_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            x_ptr,
            starts_ptr,
            w_uv_ptr,
            u_ptr,
            v_ptr,
            seq_len,
            c_in: tl.constexpr,
            n_metric_heads: tl.constexpr,
            metric_head_ch: tl.constexpr,
            n_heads: tl.constexpr,
            head_ch: tl.constexpr,
            dim_n: tl.constexpr,
            m_pad: tl.constexpr,
            v_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Fused `x - x[starts]`, `w_uv` projection, and direct store into `(u_flat, v_flat)`."""
            pid_t = tl.program_id(0)
            b = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b64 = zero64 + b
            seq_len64 = zero64 + seq_len

            m_total: tl.constexpr = n_metric_heads * metric_head_ch
            v_total: tl.constexpr = n_heads * head_ch
            m_offs = tl.arange(0, m_pad)
            v_offs = tl.arange(0, v_pad)
            n_offs = tl.arange(0, n_pad)
            m_mask = m_offs < m_total
            v_mask = v_offs < v_total
            n_mask = n_offs < dim_n

            u_tok_stride: tl.constexpr = metric_head_ch * dim_n
            v_tok_stride: tl.constexpr = head_ch * dim_n
            u_head_stride = seq_len64 * u_tok_stride
            v_head_stride = seq_len64 * v_tok_stride
            stride_cn = zero64 + c_in * dim_n

            x_b_base = x_ptr + b64 * seq_len64 * stride_cn
            starts_b_base = starts_ptr + b64 * seq_len64
            u_b_base = u_ptr + b64 * (n_metric_heads * u_head_stride)
            v_b_base = v_ptr + b64 * (n_heads * v_head_stride)

            hm_idx = m_offs // metric_head_ch
            mc_idx = m_offs % metric_head_ch
            u_row_offs = hm_idx.to(tl.int64) * u_head_stride + mc_idx.to(tl.int64) * dim_n

            vh_idx = v_offs // head_ch
            vc_idx = v_offs % head_ch
            v_row_offs = vh_idx.to(tl.int64) * v_head_stride + vc_idx.to(tl.int64) * dim_n

            u_mask = m_mask[:, None] & n_mask[None, :]
            v_store_mask = v_mask[:, None] & n_mask[None, :]
            t_start = pid_t * tok_blk

            for t_i in range(tok_blk):
                t = t_start + t_i
                if t < seq_len:
                    t64 = zero64 + t
                    s = tl.load(starts_b_base + t64).to(tl.int64)
                    x_t_base = x_b_base + t64 * stride_cn
                    x_s_base = x_b_base + s * stride_cn
                    u_acc = tl.zeros((m_pad, n_pad), dtype=tl.float32)
                    v_acc = tl.zeros((v_pad, n_pad), dtype=tl.float32)
                    for c_i in tl.static_range(c_in):
                        x_c = tl.load(x_t_base + c_i * dim_n + n_offs, mask=n_mask, other=0.0)
                        a_c = tl.load(x_s_base + c_i * dim_n + n_offs, mask=n_mask, other=0.0)
                        xr_c = x_c - a_c
                        wu_c = tl.load(w_uv_ptr + m_offs * c_in + c_i, mask=m_mask, other=0.0)
                        wv_c = tl.load(
                            w_uv_ptr + (m_total + v_offs) * c_in + c_i,
                            mask=v_mask,
                            other=0.0,
                        )
                        u_acc += wu_c[:, None] * xr_c[None, :]
                        v_acc += wv_c[:, None] * xr_c[None, :]
                    u_t_base = u_b_base + t64 * u_tok_stride
                    v_t_base = v_b_base + t64 * v_tok_stride
                    tl.store(
                        u_t_base + u_row_offs[:, None] + n_offs[None, :],
                        u_acc,
                        mask=u_mask,
                    )
                    tl.store(
                        v_t_base + v_row_offs[:, None] + n_offs[None, :],
                        v_acc,
                        mask=v_store_mask,
                    )

        @triton.jit
        def _anchor_project_uv_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0915, PLR0917
            x_ptr,
            starts_ptr,
            w_uv_ptr,
            gu_ptr,
            gv_ptr,
            gx_ptr,
            part_gw_ptr,
            carry_s_ptr,
            carry_val_ptr,
            seq_len,
            n_t_tiles,
            c_in: tl.constexpr,
            n_metric_heads: tl.constexpr,
            metric_head_ch: tl.constexpr,
            n_heads: tl.constexpr,
            head_ch: tl.constexpr,
            dim_n: tl.constexpr,
            ci_pad: tl.constexpr,
            co_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Pass 1 of atomic-free backward for anchor+project_uv.

            Iterates backwards over each `[t_start, t_end)` tile to fuse intra-tile anchor
            gradient accumulation with `g_x_rel` and CTA-partial `g_w_uv`, emitting at most one
            cross-tile carry `(carry_s[b, pid_t], carry_val[b, pid_t])` for `starts[b, t_start]`.
            """
            pid_t = tl.program_id(0)
            b = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b64 = zero64 + b
            seq_len64 = zero64 + seq_len
            n_tiles64 = zero64 + n_t_tiles
            cta_id = b64 * n_tiles64 + pid_t

            m_total: tl.constexpr = n_metric_heads * metric_head_ch
            v_total: tl.constexpr = n_heads * head_ch
            c_out: tl.constexpr = m_total + v_total
            ci_offs = tl.arange(0, ci_pad)
            co_offs = tl.arange(0, co_pad)
            n_offs = tl.arange(0, n_pad)
            ci_mask = ci_offs < c_in
            co_mask = co_offs < c_out
            n_mask = n_offs < dim_n
            cn_offs = ci_offs[:, None] * dim_n + n_offs[None, :]
            cn_mask = ci_mask[:, None] & n_mask[None, :]

            stride_cn = zero64 + c_in * dim_n
            u_tok_stride: tl.constexpr = metric_head_ch * dim_n
            v_tok_stride: tl.constexpr = head_ch * dim_n
            u_head_stride = seq_len64 * u_tok_stride
            v_head_stride = seq_len64 * v_tok_stride

            x_b_base = x_ptr + b64 * seq_len64 * stride_cn
            starts_b_base = starts_ptr + b64 * seq_len64
            gu_b_base = gu_ptr + b64 * (n_metric_heads * u_head_stride)
            gv_b_base = gv_ptr + b64 * (n_heads * v_head_stride)
            gx_b_base = gx_ptr + b64 * seq_len64 * stride_cn

            acc_gw = tl.zeros((co_pad, ci_pad), dtype=tl.float32)
            doc_acc = tl.zeros((ci_pad, n_pad), dtype=tl.float32)
            cur_s = zero64 - 1
            t_start = pid_t * tok_blk
            t_start64 = zero64 + t_start

            for rev_i in range(tok_blk):
                t = t_start + (tok_blk - 1 - rev_i)
                if t < seq_len:
                    t64 = zero64 + t
                    s = tl.load(starts_b_base + t64).to(tl.int64)
                    x_tok = tl.load(x_b_base + t64 * stride_cn + cn_offs, mask=cn_mask, other=0.0)
                    x_anc = tl.load(x_b_base + s * stride_cn + cn_offs, mask=cn_mask, other=0.0)
                    x_rel = x_tok - x_anc

                    g_x_rel = tl.zeros((ci_pad, n_pad), dtype=tl.float32)
                    gu_t_base = gu_b_base + t64 * u_tok_stride
                    for m_i in tl.static_range(m_total):
                        hm = m_i // metric_head_ch
                        mc = m_i % metric_head_ch
                        gu_m = tl.load(
                            gu_t_base + hm * u_head_stride + mc * dim_n + n_offs,
                            mask=n_mask,
                            other=0.0,
                        )
                        w_m = tl.load(w_uv_ptr + m_i * c_in + ci_offs, mask=ci_mask, other=0.0)
                        g_x_rel += w_m[:, None] * gu_m[None, :]
                        dot_m = tl.sum(x_rel * gu_m[None, :], axis=1)
                        acc_gw += tl.where(co_offs[:, None] == m_i, dot_m[None, :], 0.0)

                    gv_t_base = gv_b_base + t64 * v_tok_stride
                    for v_i in tl.static_range(v_total):
                        vh = v_i // head_ch
                        vc = v_i % head_ch
                        gv_v = tl.load(
                            gv_t_base + vh * v_head_stride + vc * dim_n + n_offs,
                            mask=n_mask,
                            other=0.0,
                        )
                        w_v = tl.load(
                            w_uv_ptr + (m_total + v_i) * c_in + ci_offs,
                            mask=ci_mask,
                            other=0.0,
                        )
                        g_x_rel += w_v[:, None] * gv_v[None, :]
                        dot_v = tl.sum(x_rel * gv_v[None, :], axis=1)
                        acc_gw += tl.where(co_offs[:, None] == (m_total + v_i), dot_v[None, :], 0.0)

                    same_doc = s == cur_s
                    tail_sum = tl.where(same_doc, doc_acc, 0.0)
                    is_start = t64 == s
                    # At anchor t == s, +g_x_rel[s] and -g_x_rel[s] cancel analytically, avoiding
                    # floating-point cancellation; only strictly later doc tokens contribute.
                    out_gx = tl.where(is_start, 0.0 - tail_sum, g_x_rel)
                    tl.store(gx_b_base + t64 * stride_cn + cn_offs, out_gx, mask=cn_mask)
                    doc_acc = tail_sum + g_x_rel
                    cur_s = s

            has_carry = cur_s < t_start64
            tl.store(carry_s_ptr + cta_id, tl.where(has_carry, cur_s, zero64 - 1))
            if has_carry:
                tl.store(carry_val_ptr + cta_id * stride_cn + cn_offs, doc_acc, mask=cn_mask)

            gw_offs = cta_id * (c_out * c_in) + co_offs[:, None] * c_in + ci_offs[None, :]
            tl.store(part_gw_ptr + gw_offs, acc_gw, mask=co_mask[:, None] & ci_mask[None, :])

        @triton.jit
        def _anchor_carry_apply_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            starts_ptr,
            carry_s_ptr,
            carry_val_ptr,
            gx_ptr,
            seq_len,
            n_t_tiles,
            c_in: tl.constexpr,
            dim_n: tl.constexpr,
            ci_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Pass 2 of atomic-free anchor backward: fold cross-tile carries into document starts."""
            k = tl.program_id(0)
            b = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b64 = zero64 + b
            seq_len64 = zero64 + seq_len
            n_tiles64 = zero64 + n_t_tiles
            if k + 1 < n_t_tiles:
                t_start = k * tok_blk
                t_start64 = zero64 + t_start
                t_last = tl.minimum(t_start + tok_blk, seq_len) - 1
                s = tl.load(starts_ptr + b64 * seq_len64 + t_last).to(tl.int64)
                carry_s_b = carry_s_ptr + b64 * n_tiles64
                if s >= t_start64:
                    next_cs = tl.load(carry_s_b + k + 1)
                    if next_cs == s:
                        ci_offs = tl.arange(0, ci_pad)
                        n_offs = tl.arange(0, n_pad)
                        cn_offs = ci_offs[:, None] * dim_n + n_offs[None, :]
                        cn_mask = (ci_offs[:, None] < c_in) & (n_offs[None, :] < dim_n)
                        stride_cn = zero64 + c_in * dim_n
                        carry_val_b = carry_val_ptr + b64 * n_tiles64 * stride_cn
                        acc = tl.zeros((ci_pad, n_pad), dtype=tl.float32)
                        j = k + 1
                        keep = j < n_t_tiles
                        while keep:
                            if tl.load(carry_s_b + j) == s:
                                acc += tl.load(
                                    carry_val_b + (zero64 + j) * stride_cn + cn_offs,
                                    mask=cn_mask,
                                    other=0.0,
                                )
                                j += 1
                                keep = j < n_t_tiles
                            else:
                                keep = False
                        gx_s_ptr = gx_ptr + (b64 * seq_len64 + s) * stride_cn + cn_offs
                        gx_s = tl.load(gx_s_ptr, mask=cn_mask, other=0.0)
                        tl.store(gx_s_ptr, gx_s - acc, mask=cn_mask)

        @triton.jit
        def _combine_spatial_out_fwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            x_ptr,
            v_agg_ptr,
            w_out_ptr,
            res_alpha_ptr,
            x_out_ptr,
            seq_len,
            n_heads: tl.constexpr,
            head_ch: tl.constexpr,
            c_out: tl.constexpr,
            dim_n: tl.constexpr,
            co_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Fused `x + res_alpha * (w_out @ v_agg_flat)` directly from `(B, H, L, C_h * N)`."""
            pid_t = tl.program_id(0)
            b = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b64 = zero64 + b
            seq_len64 = zero64 + seq_len

            c_in: tl.constexpr = n_heads * head_ch
            co_offs = tl.arange(0, co_pad)
            n_offs = tl.arange(0, n_pad)
            co_mask = co_offs < c_out
            n_mask = n_offs < dim_n
            co_n_offs = co_offs[:, None] * dim_n + n_offs[None, :]
            co_n_mask = co_mask[:, None] & n_mask[None, :]

            res_alpha = tl.load(res_alpha_ptr)
            stride_co_n = zero64 + c_out * dim_n
            v_tok_stride: tl.constexpr = head_ch * dim_n
            v_head_stride = seq_len64 * v_tok_stride

            x_b_base = x_ptr + b64 * seq_len64 * stride_co_n
            xo_b_base = x_out_ptr + b64 * seq_len64 * stride_co_n
            v_b_base = v_agg_ptr + b64 * (n_heads * v_head_stride)
            t_start = pid_t * tok_blk

            for t_i in range(tok_blk):
                t = t_start + t_i
                if t < seq_len:
                    t64 = zero64 + t
                    v_t_base = v_b_base + t64 * v_tok_stride
                    acc = tl.zeros((co_pad, n_pad), dtype=tl.float32)
                    for k_i in tl.static_range(c_in):
                        h = k_i // head_ch
                        hc = k_i % head_ch
                        v_k = tl.load(
                            v_t_base + h * v_head_stride + hc * dim_n + n_offs,
                            mask=n_mask,
                            other=0.0,
                        )
                        w_k = tl.load(w_out_ptr + co_offs * c_in + k_i, mask=co_mask, other=0.0)
                        acc += w_k[:, None] * v_k[None, :]
                    x_tok = tl.load(
                        x_b_base + t64 * stride_co_n + co_n_offs,
                        mask=co_n_mask,
                        other=0.0,
                    )
                    tl.store(
                        xo_b_base + t64 * stride_co_n + co_n_offs,
                        x_tok + res_alpha * acc,
                        mask=co_n_mask,
                    )

        @triton.jit
        def _combine_spatial_out_bwd_kernel(  # noqa: ANN202, PLR0913, PLR0914, PLR0917
            v_agg_ptr,
            w_out_ptr,
            res_alpha_ptr,
            gx_out_ptr,
            gv_agg_ptr,
            part_raw_gw_ptr,
            seq_len,
            n_t_tiles,
            n_heads: tl.constexpr,
            head_ch: tl.constexpr,
            c_out: tl.constexpr,
            dim_n: tl.constexpr,
            ci_pad: tl.constexpr,
            co_pad: tl.constexpr,
            n_pad: tl.constexpr,
            tok_blk: tl.constexpr,
        ):
            """Deterministic backward for `combine_spatial_out` (`g_v_agg_flat` + CTA-partial `raw_gw`)."""
            pid_t = tl.program_id(0)
            b = tl.program_id(1)
            zero64 = tl.full((), 0, dtype=tl.int64)
            b64 = zero64 + b
            seq_len64 = zero64 + seq_len
            n_tiles64 = zero64 + n_t_tiles
            cta_id = b64 * n_tiles64 + pid_t

            c_in: tl.constexpr = n_heads * head_ch
            ci_offs = tl.arange(0, ci_pad)
            co_offs = tl.arange(0, co_pad)
            n_offs = tl.arange(0, n_pad)
            ci_mask = ci_offs < c_in
            co_mask = co_offs < c_out
            n_mask = n_offs < dim_n

            res_alpha = tl.load(res_alpha_ptr)
            stride_co_n = zero64 + c_out * dim_n
            v_tok_stride: tl.constexpr = head_ch * dim_n
            v_head_stride = seq_len64 * v_tok_stride

            v_b_base = v_agg_ptr + b64 * (n_heads * v_head_stride)
            gv_b_base = gv_agg_ptr + b64 * (n_heads * v_head_stride)
            gy_b_base = gx_out_ptr + b64 * seq_len64 * stride_co_n

            vh_idx = ci_offs // head_ch
            vc_idx = ci_offs % head_ch
            v_row_offs = vh_idx.to(tl.int64) * v_head_stride + vc_idx.to(tl.int64) * dim_n
            v_mask = ci_mask[:, None] & n_mask[None, :]

            acc_raw_gw = tl.zeros((co_pad, ci_pad), dtype=tl.float32)
            t_start = pid_t * tok_blk

            for t_i in range(tok_blk):
                t = t_start + t_i
                if t < seq_len:
                    t64 = zero64 + t
                    v_t_offs = t64 * v_tok_stride + v_row_offs[:, None] + n_offs[None, :]
                    v_tok = tl.load(v_b_base + v_t_offs, mask=v_mask, other=0.0)
                    gy_t_base = gy_b_base + t64 * stride_co_n
                    gv_acc = tl.zeros((ci_pad, n_pad), dtype=tl.float32)
                    for c_o in tl.static_range(c_out):
                        gy_c = tl.load(gy_t_base + c_o * dim_n + n_offs, mask=n_mask, other=0.0)
                        w_c = tl.load(w_out_ptr + c_o * c_in + ci_offs, mask=ci_mask, other=0.0)
                        gv_acc += w_c[:, None] * gy_c[None, :]
                        dot_c = tl.sum(v_tok * gy_c[None, :], axis=1)
                        acc_raw_gw += tl.where(co_offs[:, None] == c_o, dot_c[None, :], 0.0)
                    tl.store(gv_b_base + v_t_offs, res_alpha * gv_acc, mask=v_mask)

            gw_offs = cta_id * (c_out * c_in) + co_offs[:, None] * c_in + ci_offs[None, :]
            tl.store(part_raw_gw_ptr + gw_offs, acc_raw_gw, mask=co_mask[:, None] & ci_mask[None, :])


def triton_geom_available() -> bool:
    """Return whether the fused geometric Triton kernels can execute in this runtime."""
    return TRITON_AVAILABLE


def can_use_channel_proj_triton(weight: Tensor, x: Tensor) -> bool:
    """Return whether `(weight, x)` satisfies shape/dtype limits for `_channel_proj_*` kernels."""
    if weight.ndim != 2 or x.ndim < 2:
        return False
    c_out, c_in = int(weight.shape[0]), int(weight.shape[1])
    dim_n = int(x.shape[-1])
    return (
        weight.dtype == torch.float32
        and x.dtype == torch.float32
        and int(x.shape[-2]) == c_in
        and 1 <= c_in <= MAX_GEOM_CHANNELS
        and 1 <= c_out <= MAX_GEOM_CHANNELS
        and 1 <= dim_n <= MAX_GEOM_DIM
    )


def can_use_anchor_project_uv_triton(  # noqa: PLR0913, PLR0917
    x: Tensor,
    w_uv: Tensor,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> bool:
    """Return whether inputs satisfy shape/dtype limits for `_anchor_project_uv_*` kernels."""
    if x.ndim != 4 or w_uv.ndim != 2:
        return False
    c_in, dim_n = int(x.shape[2]), int(x.shape[3])
    m_total = n_metric_heads * metric_head_ch
    v_total = n_heads * head_ch
    return (
        x.dtype == torch.float32
        and w_uv.dtype == torch.float32
        and n_metric_heads >= 1
        and metric_head_ch >= 1
        and n_heads >= 1
        and head_ch >= 1
        and int(w_uv.shape[0]) == m_total + v_total
        and int(w_uv.shape[1]) == c_in
        and 1 <= c_in <= MAX_GEOM_CHANNELS
        and 1 <= m_total <= MAX_GEOM_CHANNELS
        and 1 <= v_total <= MAX_GEOM_CHANNELS
        and 1 <= dim_n <= MAX_GEOM_DIM
    )


def can_use_combine_spatial_out_triton(
    x: Tensor,
    v_agg_flat: Tensor,
    w_out: Tensor,
) -> bool:
    """Return whether inputs satisfy shape/dtype limits for `_combine_spatial_out_*` kernels."""
    if x.ndim != 4 or v_agg_flat.ndim != 4 or w_out.ndim != 2:
        return False
    batch, seq_len, c_out, dim_n = (int(s) for s in x.shape)
    if dim_n < 1 or dim_n > MAX_GEOM_DIM or int(v_agg_flat.shape[3]) % dim_n != 0:
        return False
    n_heads = int(v_agg_flat.shape[1])
    head_ch = int(v_agg_flat.shape[3]) // dim_n
    c_in = n_heads * head_ch
    return (
        x.dtype == torch.float32
        and v_agg_flat.dtype == torch.float32
        and w_out.dtype == torch.float32
        and int(v_agg_flat.shape[0]) == batch
        and int(v_agg_flat.shape[2]) == seq_len
        and n_heads >= 1
        and head_ch >= 1
        and int(w_out.shape[0]) == c_out
        and int(w_out.shape[1]) == c_in
        and 1 <= c_in <= MAX_GEOM_CHANNELS
        and 1 <= c_out <= MAX_GEOM_CHANNELS
    )


def _validate_channel_proj(weight: Tensor, x: Tensor) -> tuple[int, int, int, int]:  # pragma: no cover
    if not can_use_channel_proj_triton(weight, x):
        raise ValueError(
            f"Unsupported channel_proj shapes/dtypes: weight={tuple(weight.shape)} ({weight.dtype}), "
            + f"x={tuple(x.shape)} ({x.dtype})"
        )
    c_out, c_in = int(weight.shape[0]), int(weight.shape[1])
    dim_n = int(x.shape[-1])
    n_tok = x.numel() // (c_in * dim_n)
    return n_tok, c_in, c_out, dim_n


def launch_channel_proj_fwd(weight: Tensor, x: Tensor) -> Tensor:  # pragma: no cover
    """Launch fused FP32 register-resident channel projection `weight @ x` over `(..., C_in, N)`."""
    n_tok, c_in, c_out, dim_n = _validate_channel_proj(weight, x)
    out = x.new_empty((*x.shape[:-2], c_out, dim_n))
    if n_tok == 0:
        return out
    w_c = weight.contiguous()
    x_c = x.contiguous()
    co_pad = max(8, int(triton.next_power_of_2(c_out)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    tok_blk = 16
    grid = (int(triton.cdiv(n_tok, tok_blk)),)
    _ = _channel_proj_fwd_kernel[grid](
        w_c,
        x_c,
        out,
        n_tok,
        c_in=c_in,
        c_out=c_out,
        dim_n=dim_n,
        co_pad=co_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out


def launch_channel_proj_bwd(  # noqa: PLR0914 # pragma: no cover
    weight: Tensor, x: Tensor, grad_out: Tensor
) -> tuple[Tensor, Tensor]:
    """Launch deterministic atomic-free backward for channel projection, returning `(g_w, g_x)`."""
    n_tok, c_in, c_out, dim_n = _validate_channel_proj(weight, x)
    expected_go = (*x.shape[:-2], c_out, dim_n)
    if tuple(grad_out.shape) != expected_go or grad_out.dtype != torch.float32:
        raise ValueError(
            f"Expected FP32 grad_out of shape {expected_go}, got {tuple(grad_out.shape)} ({grad_out.dtype})"
        )
    if n_tok == 0:
        return weight.new_zeros(weight.shape), x.new_empty(x.shape)
    w_c = weight.contiguous()
    x_c = x.contiguous()
    go_c = grad_out.contiguous()
    ci_pad = max(8, int(triton.next_power_of_2(c_in)))
    co_pad = max(8, int(triton.next_power_of_2(c_out)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    tok_blk = 32
    n_ctas = int(triton.cdiv(n_tok, tok_blk))
    g_x = torch.empty_like(x_c)
    part_gw = w_c.new_empty((n_ctas, c_out, c_in))
    _ = _channel_proj_bwd_kernel[(n_ctas,)](
        w_c,
        x_c,
        go_c,
        g_x,
        part_gw,
        n_tok,
        c_in=c_in,
        c_out=c_out,
        dim_n=dim_n,
        ci_pad=ci_pad,
        co_pad=co_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return part_gw.sum(dim=0), g_x


def launch_anchor_project_uv_fwd(  # noqa: PLR0913, PLR0917 # pragma: no cover
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> tuple[Tensor, Tensor]:
    """Launch fused `x_rel = x - x[starts]`, `w_uv` projection, and direct store into `(u_flat, v_flat)`.

    `starts` has shape `(B, L)` with monotone document-start indices (`0 <= starts[b, t] <= t`).
    """
    if not can_use_anchor_project_uv_triton(
        x, w_uv, n_metric_heads, metric_head_ch, n_heads, head_ch
    ):
        raise ValueError(
            f"Unsupported anchor_project_uv shapes/dtypes: x={tuple(x.shape)} ({x.dtype}), "
            + f"w_uv={tuple(w_uv.shape)} ({w_uv.dtype}), heads=({n_metric_heads}x{metric_head_ch}, "
            + f"{n_heads}x{head_ch})"
        )
    batch, seq_len, c_in, dim_n = (int(s) for s in x.shape)
    if tuple(starts.shape) != (batch, seq_len):
        raise ValueError(f"Expected starts shape {(batch, seq_len)}, got {tuple(starts.shape)}")
    u_flat = x.new_empty((batch, n_metric_heads, seq_len, metric_head_ch * dim_n))
    v_flat = x.new_empty((batch, n_heads, seq_len, head_ch * dim_n))
    if batch == 0 or seq_len == 0:
        return u_flat, v_flat
    m_pad = max(8, int(triton.next_power_of_2(n_metric_heads * metric_head_ch)))
    v_pad = max(8, int(triton.next_power_of_2(n_heads * head_ch)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    tok_blk = 16
    grid = (int(triton.cdiv(seq_len, tok_blk)), batch)
    _ = _anchor_project_uv_fwd_kernel[grid](
        x.contiguous(),
        starts.contiguous(),
        w_uv.contiguous(),
        u_flat,
        v_flat,
        seq_len,
        c_in=c_in,
        n_metric_heads=n_metric_heads,
        metric_head_ch=metric_head_ch,
        n_heads=n_heads,
        head_ch=head_ch,
        dim_n=dim_n,
        m_pad=m_pad,
        v_pad=v_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return u_flat, v_flat


def launch_anchor_project_uv_bwd(  # noqa: PLR0914 # pragma: no cover
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    g_u_flat: Tensor,
    g_v_flat: Tensor,
) -> tuple[Tensor, Tensor]:
    """Launch deterministic atomic-free backward for `anchor_project_uv`, returning `(g_x, g_w_uv)`.

    Assumes `starts` satisfies the `document_starts` monotone segment invariant:
    `0 <= starts[b, t] <= t`, non-decreasing in `t`, and `starts[b, starts[b, t]] == starts[b, t]`.
    """
    if x.ndim != 4 or g_u_flat.ndim != 4 or g_v_flat.ndim != 4:
        raise ValueError(
            f"Expected 4D (x, g_u_flat, g_v_flat), got {x.ndim}D, {g_u_flat.ndim}D, {g_v_flat.ndim}D"
        )
    batch, seq_len, c_in, dim_n = (int(s) for s in x.shape)
    if dim_n < 1 or int(g_u_flat.shape[3]) % dim_n != 0 or int(g_v_flat.shape[3]) % dim_n != 0:
        raise ValueError(
            f"g_u_flat/g_v_flat last dims ({g_u_flat.shape[3]}, {g_v_flat.shape[3]}) not divisible by N={dim_n}"
        )
    n_metric_heads = int(g_u_flat.shape[1])
    metric_head_ch = int(g_u_flat.shape[3]) // dim_n
    n_heads = int(g_v_flat.shape[1])
    head_ch = int(g_v_flat.shape[3]) // dim_n
    if not can_use_anchor_project_uv_triton(
        x, w_uv, n_metric_heads, metric_head_ch, n_heads, head_ch
    ):
        raise ValueError(
            f"Unsupported anchor_project_uv_bwd shapes/dtypes: x={tuple(x.shape)} ({x.dtype}), "
            + f"w_uv={tuple(w_uv.shape)} ({w_uv.dtype})"
        )
    bad_shape = (
        tuple(starts.shape) != (batch, seq_len)
        or (int(g_u_flat.shape[0]), int(g_u_flat.shape[2])) != (batch, seq_len)
        or (int(g_v_flat.shape[0]), int(g_v_flat.shape[2])) != (batch, seq_len)
    )
    if bad_shape or g_u_flat.dtype != torch.float32 or g_v_flat.dtype != torch.float32:
        raise ValueError("Mismatched batch/seq_len/dtype across anchor_project_uv_bwd inputs")

    if batch == 0 or seq_len == 0:
        return x.new_empty(x.shape), w_uv.new_zeros(w_uv.shape)

    c_out = n_metric_heads * metric_head_ch + n_heads * head_ch
    ci_pad = max(8, int(triton.next_power_of_2(c_in)))
    co_pad = max(8, int(triton.next_power_of_2(c_out)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    tok_blk = 32
    n_t_tiles = int(triton.cdiv(seq_len, tok_blk))

    x_c = x.contiguous()
    starts_c = starts.contiguous()
    w_c = w_uv.contiguous()
    gu_c = g_u_flat.contiguous()
    gv_c = g_v_flat.contiguous()

    g_x = torch.empty_like(x_c)
    part_gw = w_c.new_empty((batch * n_t_tiles, c_out, c_in))
    carry_s = torch.empty((batch, n_t_tiles), device=x.device, dtype=torch.int64)
    carry_val = x_c.new_empty((batch, n_t_tiles, c_in, dim_n))

    _ = _anchor_project_uv_bwd_kernel[(n_t_tiles, batch)](
        x_c,
        starts_c,
        w_c,
        gu_c,
        gv_c,
        g_x,
        part_gw,
        carry_s,
        carry_val,
        seq_len,
        n_t_tiles,
        c_in=c_in,
        n_metric_heads=n_metric_heads,
        metric_head_ch=metric_head_ch,
        n_heads=n_heads,
        head_ch=head_ch,
        dim_n=dim_n,
        ci_pad=ci_pad,
        co_pad=co_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        num_warps=4,
        enable_fp_fusion=True,
    )
    if n_t_tiles > 1:
        _ = _anchor_carry_apply_kernel[(n_t_tiles, batch)](
            starts_c,
            carry_s,
            carry_val,
            g_x,
            seq_len,
            n_t_tiles,
            c_in=c_in,
            dim_n=dim_n,
            ci_pad=ci_pad,
            n_pad=n_pad,
            tok_blk=tok_blk,
            num_warps=4,
            enable_fp_fusion=True,
        )
    return g_x, part_gw.sum(dim=0)


def launch_combine_spatial_out_fwd(  # pragma: no cover
    x: Tensor,
    v_agg_flat: Tensor,
    w_out: Tensor,
    res_alpha: Tensor,
) -> Tensor:
    """Launch fused `x_out = x + res_alpha * (w_out @ v_agg_flat)` over `(B, H, L, head_ch * N)`."""
    if not can_use_combine_spatial_out_triton(x, v_agg_flat, w_out):
        raise ValueError(
            f"Unsupported combine_spatial_out shapes/dtypes: x={tuple(x.shape)} ({x.dtype}), "
            + f"v_agg_flat={tuple(v_agg_flat.shape)} ({v_agg_flat.dtype}), "
            + f"w_out={tuple(w_out.shape)} ({w_out.dtype})"
        )
    if res_alpha.ndim != 0 or res_alpha.dtype != torch.float32:
        raise ValueError(
            f"Expected 0-D FP32 scalar res_alpha, got shape {tuple(res_alpha.shape)} ({res_alpha.dtype})"
        )
    batch, seq_len, c_out, dim_n = (int(s) for s in x.shape)
    n_heads = int(v_agg_flat.shape[1])
    head_ch = int(v_agg_flat.shape[3]) // dim_n
    x_out = x.new_empty(x.shape)
    if batch == 0 or seq_len == 0:
        return x_out
    co_pad = max(8, int(triton.next_power_of_2(c_out)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    tok_blk = 16
    grid = (int(triton.cdiv(seq_len, tok_blk)), batch)
    _ = _combine_spatial_out_fwd_kernel[grid](
        x.contiguous(),
        v_agg_flat.contiguous(),
        w_out.contiguous(),
        res_alpha.reshape(()).contiguous(),
        x_out,
        seq_len,
        n_heads=n_heads,
        head_ch=head_ch,
        c_out=c_out,
        dim_n=dim_n,
        co_pad=co_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return x_out


def launch_combine_spatial_out_bwd(  # noqa: PLR0914 # pragma: no cover
    v_agg_flat: Tensor,
    w_out: Tensor,
    res_alpha: Tensor,
    g_x_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Launch deterministic backward for `combine_spatial_out`, returning `(g_v_agg_flat, g_w_out, g_res_alpha)`.

    Note: `g_x` is `g_x_out` directly (zero copy) and is not duplicated here.
    """
    if not can_use_combine_spatial_out_triton(g_x_out, v_agg_flat, w_out):
        raise ValueError(
            f"Unsupported combine_spatial_out_bwd shapes/dtypes: g_x_out={tuple(g_x_out.shape)} ({g_x_out.dtype}), "
            + f"v_agg_flat={tuple(v_agg_flat.shape)} ({v_agg_flat.dtype}), "
            + f"w_out={tuple(w_out.shape)} ({w_out.dtype})"
        )
    if res_alpha.ndim != 0 or res_alpha.dtype != torch.float32:
        raise ValueError(
            f"Expected 0-D FP32 scalar res_alpha, got shape {tuple(res_alpha.shape)} ({res_alpha.dtype})"
        )
    batch, seq_len, c_out, dim_n = (int(s) for s in g_x_out.shape)
    n_heads = int(v_agg_flat.shape[1])
    head_ch = int(v_agg_flat.shape[3]) // dim_n
    c_in = n_heads * head_ch
    if batch == 0 or seq_len == 0:
        return (
            v_agg_flat.new_empty(v_agg_flat.shape),
            w_out.new_zeros(w_out.shape),
            res_alpha.new_zeros(()),
        )
    ci_pad = max(8, int(triton.next_power_of_2(c_in)))
    co_pad = max(8, int(triton.next_power_of_2(c_out)))
    n_pad = max(16, int(triton.next_power_of_2(dim_n)))
    tok_blk = 32
    n_t_tiles = int(triton.cdiv(seq_len, tok_blk))

    v_c = v_agg_flat.contiguous()
    w_c = w_out.contiguous()
    alpha_c = res_alpha.reshape(()).contiguous()
    gy_c = g_x_out.contiguous()

    g_v_agg = torch.empty_like(v_c)
    part_raw_gw = w_c.new_empty((batch * n_t_tiles, c_out, c_in))
    _ = _combine_spatial_out_bwd_kernel[(n_t_tiles, batch)](
        v_c,
        w_c,
        alpha_c,
        gy_c,
        g_v_agg,
        part_raw_gw,
        seq_len,
        n_t_tiles,
        n_heads=n_heads,
        head_ch=head_ch,
        c_out=c_out,
        dim_n=dim_n,
        ci_pad=ci_pad,
        co_pad=co_pad,
        n_pad=n_pad,
        tok_blk=tok_blk,
        num_warps=4,
        enable_fp_fusion=True,
    )
    raw_gw = part_raw_gw.sum(dim=0)
    g_w_out = alpha_c * raw_gw
    g_res_alpha = (w_c * raw_gw).sum()
    return g_v_agg, g_w_out, g_res_alpha


def audit_triton_geom_kernel_sources() -> dict[str, tuple[str, ...]]:
    """Audit AST of all Triton kernels in `_triton_geom.py` for prohibited transcendental calls."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    funcs = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in PURE_GEOM_TRITON_KERNEL_NAMES
    }
    violations: dict[str, tuple[str, ...]] = {}
    for name in PURE_GEOM_TRITON_KERNEL_NAMES:
        fn_node = funcs.get(name)
        if fn_node is None:  # pragma: no cover
            violations[name] = ("missing_kernel_definition",)
            continue
        violations[name] = audit_triton_ast_for_transcendentals(fn_node)
    return violations


# ---------------------------------------------------------------------------
# Pure-PyTorch exact mathematical references (for CPU/GPU parity tests)
# ---------------------------------------------------------------------------


def ref_channel_proj_fwd(weight: Tensor, x: Tensor) -> Tensor:
    """Pure-PyTorch reference for `launch_channel_proj_fwd`."""
    c_out, c_in = weight.shape
    dim_n = x.shape[-1]
    out = torch.matmul(weight, x.reshape(-1, c_in, dim_n))
    return out.reshape(*x.shape[:-2], c_out, dim_n)


def ref_channel_proj_bwd(weight: Tensor, x: Tensor, grad_out: Tensor) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_channel_proj_bwd`, returning `(g_w, g_x)`."""
    c_out, c_in = weight.shape
    dim_n = x.shape[-1]
    x_3d = x.reshape(-1, c_in, dim_n)
    go_3d = grad_out.reshape(-1, c_out, dim_n)
    g_w = torch.einsum("tcd,tid->ci", go_3d, x_3d)
    g_x = torch.matmul(weight.transpose(0, 1), go_3d).reshape_as(x)
    return g_w, g_x


def ref_anchor_project_uv_fwd(  # noqa: PLR0913, PLR0917
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    n_metric_heads: int,
    metric_head_ch: int,
    n_heads: int,
    head_ch: int,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_anchor_project_uv_fwd`."""
    batch, seq_len, _, dim_n = x.shape
    anchor = x.gather(1, starts[:, :, None, None].expand_as(x))
    x_rel = x - anchor
    uv = ref_channel_proj_fwd(w_uv, x_rel)
    m_total = n_metric_heads * metric_head_ch
    v_total = n_heads * head_ch
    u_raw, v_raw = torch.split(uv, [m_total, v_total], dim=2)
    u_flat = (
        u_raw.view(batch, seq_len, n_metric_heads, metric_head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, n_metric_heads, seq_len, metric_head_ch * dim_n)
    )
    v_flat = (
        v_raw.view(batch, seq_len, n_heads, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, n_heads, seq_len, head_ch * dim_n)
    )
    return u_flat, v_flat


def ref_anchor_project_uv_bwd(
    x: Tensor,
    starts: Tensor,
    w_uv: Tensor,
    g_u_flat: Tensor,
    g_v_flat: Tensor,
) -> tuple[Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_anchor_project_uv_bwd`, returning `(g_x, g_w_uv)`."""
    batch, seq_len, _, dim_n = x.shape
    x_rel = x - x.gather(1, starts[:, :, None, None].expand_as(x))
    g_u_ch = (
        g_u_flat.view(batch, g_u_flat.shape[1], seq_len, g_u_flat.shape[3] // dim_n, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, -1, dim_n)
    )
    g_v_ch = (
        g_v_flat.view(batch, g_v_flat.shape[1], seq_len, g_v_flat.shape[3] // dim_n, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, -1, dim_n)
    )
    g_w_uv, g_x_rel = ref_channel_proj_bwd(w_uv, x_rel, torch.cat([g_u_ch, g_v_ch], dim=2))
    g_x = g_x_rel.clone()
    _ = g_x.scatter_add_(1, starts[:, :, None, None].expand_as(g_x_rel), -g_x_rel)
    return g_x, g_w_uv


def ref_combine_spatial_out_fwd(
    x: Tensor,
    v_agg_flat: Tensor,
    w_out: Tensor,
    res_alpha: Tensor,
) -> Tensor:
    """Pure-PyTorch reference for `launch_combine_spatial_out_fwd`."""
    batch, seq_len, _, dim_n = x.shape
    n_heads = v_agg_flat.shape[1]
    head_ch = v_agg_flat.shape[3] // dim_n
    agg = (
        v_agg_flat.view(batch, n_heads, seq_len, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, n_heads * head_ch, dim_n)
    )
    return x + res_alpha.reshape(()) * ref_channel_proj_fwd(w_out, agg)


def ref_combine_spatial_out_bwd(
    v_agg_flat: Tensor,
    w_out: Tensor,
    res_alpha: Tensor,
    g_x_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-PyTorch reference for `launch_combine_spatial_out_bwd`."""
    batch, seq_len, _, dim_n = g_x_out.shape
    n_heads = v_agg_flat.shape[1]
    head_ch = v_agg_flat.shape[3] // dim_n
    agg = (
        v_agg_flat.view(batch, n_heads, seq_len, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch, seq_len, n_heads * head_ch, dim_n)
    )
    raw_gw, g_agg_unscaled = ref_channel_proj_bwd(w_out, agg, g_x_out)
    alpha = res_alpha.reshape(())
    g_v_agg_flat = (
        (alpha * g_agg_unscaled)
        .view(batch, seq_len, n_heads, head_ch, dim_n)
        .permute(0, 2, 1, 3, 4)
        .reshape_as(v_agg_flat)
    )
    return g_v_agg_flat, alpha * raw_gw, (w_out * raw_gw).sum()
