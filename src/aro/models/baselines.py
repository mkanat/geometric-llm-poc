"""Parameter-matched Standard Transformer and GPT baselines for head-to-head evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.geometry import work_float_dtype
from aro.inference import document_starts
from aro.models.config_dict import config_from_dict
from aro.nn_utils import TypedLinear, TypedRMSNorm, sample_next_token

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor


@dataclass(frozen=True, slots=True)
class GPTConfig:
    """Configuration for `StandardGPTBaseline` (Pre-RMSNorm + RoPE + SwiGLU)."""

    vocab_size: int
    max_seq_len: int = 256
    d_model: int = 192
    n_layers: int = 6
    n_heads: int = 6
    ffn_mult: int = 4
    dropout: float = 0.0
    eod_token_id: int | None = None

    def __post_init__(self) -> None:
        """Validate the optional packed-document separator."""
        if self.eod_token_id is not None and not 0 <= self.eod_token_id < self.vocab_size:
            raise ValueError("eod_token_id outside vocabulary")

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> GPTConfig:
        """Construct a validated `GPTConfig`; missing keys take the dataclass defaults."""
        return config_from_dict(cls, raw)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embeddings to `x: (B, H, L, head_dim)`."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Compute `(cos, sin)` rotary caches of shape `(1, 1, L, head_dim // 2)`."""
    work_dtype = work_float_dtype(dtype)
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=work_dtype) / half))
    pos = torch.arange(seq_len, device=device, dtype=work_dtype)
    angles = torch.outer(pos, inv_freq).view(1, 1, seq_len, half)
    return angles.cos().to(dtype), angles.sin().to(dtype)


@dataclass(frozen=True, slots=True)
class GPTAttentionDiagnostics:
    """Reference-state per-layer GPT attention weights and exact SDPA-vs-manual attention parity."""

    logits: Tensor
    alphas: tuple[Tensor, ...]
    max_attn_abs_diff: float
    max_attn_rel_diff: float
    per_layer_attn_abs_diff: tuple[float, ...]
    per_layer_attn_rel_diff: tuple[float, ...]
    per_layer_attn_ref_max_abs: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _TransformerBlockConfig:
    """Configuration for a causal RoPE Transformer block."""

    d_model: int
    n_heads: int
    ffn_dim: int
    dropout: float = 0.0


def _document_causal_mask(token_ids: Tensor, eod_token_id: int) -> Tensor:
    """Return `(B, 1, L, L)` keys each query may attend: causal and within its own document."""
    starts = document_starts(token_ids, eod_token_id)
    pos = torch.arange(token_ids.shape[1], device=token_ids.device)
    keys = pos.view(1, 1, -1)
    return ((keys <= pos.view(1, -1, 1)) & (keys >= starts.unsqueeze(-1))).unsqueeze(1)


@final
class _StandardTransformerBlock(nn.Module):
    """Pre-RMSNorm causal multi-head RoPE dot-product attention + SwiGLU FFN block."""

    n_heads: int
    head_dim: int
    dropout_p: float
    norm1: TypedRMSNorm
    w_qkv: TypedLinear
    w_o: TypedLinear
    norm2: TypedRMSNorm
    w12: TypedLinear
    w3: TypedLinear

    def __init__(self, cfg: _TransformerBlockConfig) -> None:
        """Initialize standard Transformer block from `cfg`."""
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout_p = cfg.dropout

        self.norm1 = TypedRMSNorm(cfg.d_model)
        self.w_qkv = TypedLinear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.w_o = TypedLinear(cfg.d_model, cfg.d_model, bias=False)
        self.norm2 = TypedRMSNorm(cfg.d_model)
        self.w12 = TypedLinear(cfg.d_model, 2 * cfg.ffn_dim, bias=False)
        self.w3 = TypedLinear(cfg.ffn_dim, cfg.d_model, bias=False)

    def _compute_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, seq_len, _ = x.shape
        qkv = self.w_qkv.forward(self.norm1.forward(x)).view(
            batch, seq_len, 3, self.n_heads, self.head_dim
        )
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        cos, sin = _build_rope_cache(seq_len, self.head_dim, x.device, q.dtype)
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v

    def _attention_delta(self, x: Tensor, doc_mask: Tensor | None) -> Tensor:
        """Compute Pre-RMSNorm multi-head attention residual delta."""
        batch, seq_len, d_model = x.shape
        q, k, v = self._compute_qkv(x)
        attn_out = fn.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=doc_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=doc_mask is None,
        )
        return self.w_o.forward(attn_out.permute(0, 2, 1, 3).reshape(batch, seq_len, d_model))

    @torch.no_grad()
    def attention_alpha_and_sdpa_diff(
        self, x: Tensor, doc_mask: Tensor | None = None
    ) -> tuple[Tensor, float, float, float]:
        """Return `(alpha, attn_abs_diff, attn_rel_diff, sdpa_ref_max_abs)` on identical `(q, k, v)`."""
        seq_len = x.shape[1]
        q, k, v = self._compute_qkv(x)
        sdpa_out = fn.scaled_dot_product_attention(
            q, k, v, attn_mask=doc_mask, dropout_p=0.0, is_causal=doc_mask is None
        )
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        allowed = (
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool).tril()
            if doc_mask is None
            else doc_mask
        )
        alpha = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
        manual_out = torch.matmul(alpha, v)
        if not (
            bool(torch.isfinite(sdpa_out).all().item())
            and bool(torch.isfinite(manual_out).all().item())
            and bool(torch.isfinite(alpha).all().item())
        ):
            return alpha, float("inf"), float("inf"), float("inf")
        abs_d = float((sdpa_out - manual_out).abs().max().item())
        ref_max = float(sdpa_out.abs().max().item())
        return alpha, abs_d, abs_d / max(1e-12, ref_max), ref_max

    @override
    def forward(self, x: Tensor, doc_mask: Tensor | None = None) -> Tensor:
        """Run Pre-RMSNorm attention and SwiGLU residual update on `(B, L, D)`.

        `doc_mask` `(B, 1, L, L)` replaces the plain causal mask for packed documents.
        """
        mid = x + self._attention_delta(x, doc_mask)
        a, b = self.w12.forward(self.norm2.forward(mid)).chunk(2, dim=-1)
        ff = self.w3.forward(fn.silu(a) * b)
        if self.training and self.dropout_p > 0.0:
            ff = fn.dropout(ff, p=self.dropout_p, training=True)
        return mid + ff


@final
class StandardGPTBaseline(nn.Module):
    """Modern Pre-RMSNorm + RoPE + SwiGLU causal GPT baseline matched to ARO-LM.

    With `eod_token_id` set, attention is confined to each packed document using the same
    boundaries as `AROLanguageModel`: every EOD and the token after it open a new document.
    """

    cfg: GPTConfig
    token_emb: nn.Parameter
    _typed_layers: list[_StandardTransformerBlock]
    layers: nn.ModuleList
    norm_out: TypedRMSNorm

    def __init__(self, cfg: GPTConfig) -> None:
        """Initialize weight-tied causal GPT baseline from `cfg`."""
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Parameter(torch.randn(cfg.vocab_size, cfg.d_model) * 0.02)
        blk_cfg = _TransformerBlockConfig(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            ffn_dim=cfg.d_model * cfg.ffn_mult,
            dropout=cfg.dropout,
        )
        self._typed_layers = [_StandardTransformerBlock(blk_cfg) for _ in range(cfg.n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        self.norm_out = TypedRMSNorm(cfg.d_model)

    def _doc_mask(self, token_ids: Tensor) -> Tensor | None:
        if self.cfg.eod_token_id is None:
            return None
        return _document_causal_mask(token_ids, self.cfg.eod_token_id)

    @override
    def forward(self, token_ids: Tensor) -> Tensor:
        """Compute next-token dot-product logits `(B, L, V)`."""
        doc_mask = self._doc_mask(token_ids)
        h = self.token_emb[token_ids]
        for layer in self._typed_layers:
            h = layer.forward(h, doc_mask)
        h_out = self.norm_out.forward(h)
        return fn.linear(h_out, self.token_emb)

    @torch.no_grad()
    def forward_with_attention_diagnostics_detailed(
        self,
        token_ids: Tensor,
    ) -> GPTAttentionDiagnostics:
        """Run exact production SDPA forward while capturing post-RoPE alphas & per-layer parity."""
        was_train = self.training
        _ = self.eval()
        try:
            doc_mask = self._doc_mask(token_ids)
            h_ref = self.token_emb[token_ids]
            alphas: list[Tensor] = []
            diffs: list[list[float]] = []
            for layer in self._typed_layers:
                alpha, *layer_diffs = layer.attention_alpha_and_sdpa_diff(h_ref, doc_mask)
                alphas.append(alpha)
                diffs.append(layer_diffs)
                h_ref = layer.forward(h_ref, doc_mask)
            ref_logits = fn.linear(self.norm_out.forward(h_ref), self.token_emb)
            logits_ok = bool(torch.isfinite(ref_logits).all().item())
            abs_diffs, rel_diffs, ref_maxes = (tuple(d[i] for d in diffs) for i in range(3))
            return GPTAttentionDiagnostics(
                logits=ref_logits,
                alphas=tuple(alphas),
                max_attn_abs_diff=max(abs_diffs, default=0.0) if logits_ok else float("inf"),
                max_attn_rel_diff=max(rel_diffs, default=0.0) if logits_ok else float("inf"),
                per_layer_attn_abs_diff=abs_diffs,
                per_layer_attn_rel_diff=rel_diffs,
                per_layer_attn_ref_max_abs=ref_maxes,
            )
        finally:
            _ = self.train(was_train)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Autoregressively sample tokens from the GPT baseline."""
        out = prompt_ids.clone()
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            next_tok = sample_next_token(
                self.forward(ctx)[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                generator=generator,
            )
            out = torch.cat([out, next_tok], dim=1)
        return out
