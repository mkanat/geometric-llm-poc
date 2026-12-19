"""Parameter-matched Standard Transformer and GPT baselines for head-to-head evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, final, override

import torch
from torch import nn
from torch.nn import functional as fn

from aro.geometry import work_float_dtype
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
    """Configuration for a standard Transformer block."""

    d_model: int
    n_heads: int
    ffn_dim: int
    causal: bool = False
    use_rope: bool = False
    dropout: float = 0.0


@final
class _StandardTransformerBlock(nn.Module):
    """Pre-RMSNorm multi-head dot-product attention + SwiGLU FFN block."""

    n_heads: int
    head_dim: int
    causal: bool
    use_rope: bool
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
        self.causal = cfg.causal
        self.use_rope = cfg.use_rope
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
        if self.use_rope:
            cos, sin = _build_rope_cache(seq_len, self.head_dim, x.device, q.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
        return q, k, v

    def _attention_delta(self, x: Tensor) -> Tensor:
        """Compute Pre-RMSNorm multi-head attention residual delta."""
        batch, seq_len, d_model = x.shape
        q, k, v = self._compute_qkv(x)
        attn_out = fn.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=self.causal,
        )
        return self.w_o.forward(attn_out.permute(0, 2, 1, 3).reshape(batch, seq_len, d_model))

    @torch.no_grad()
    def attention_alpha_and_sdpa_diff(self, x: Tensor) -> tuple[Tensor, float, float, float]:
        """Return `(alpha, attn_abs_diff, attn_rel_diff, sdpa_ref_max_abs)` on identical `(q, k, v)`."""
        seq_len = x.shape[1]
        q, k, v = self._compute_qkv(x)
        sdpa_out = fn.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=self.causal)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(float(self.head_dim)))
        if self.causal:
            mask = torch.triu(
                torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask.view(1, 1, seq_len, seq_len), float("-inf"))
        alpha = torch.softmax(scores, dim=-1)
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

    @torch.no_grad()
    def forward_with_alpha(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Run evaluation block forward and also return exact post-RoPE attention weights `(B, H, L, L)`."""
        alpha, _, _, _ = self.attention_alpha_and_sdpa_diff(x)
        return self.forward(x), alpha

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Run Pre-RMSNorm attention and SwiGLU residual update on `(B, L, D)`."""
        mid = x + self._attention_delta(x)
        a, b = self.w12.forward(self.norm2.forward(mid)).chunk(2, dim=-1)
        ff = self.w3.forward(fn.silu(a) * b)
        if self.training and self.dropout_p > 0.0:
            ff = fn.dropout(ff, p=self.dropout_p, training=True)
        return mid + ff


@final
class TransformerGeometricBaseline(nn.Module):
    """Standard Transformer baseline for geometric construction tasks."""

    in_proj: TypedLinear
    query_token: nn.Parameter
    _typed_layers: list[_StandardTransformerBlock]
    layers: nn.ModuleList
    norm_out: TypedRMSNorm
    out_proj: TypedLinear

    def __init__(
        self,
        spatial_dim: int,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
    ) -> None:
        """Initialize standard Transformer geometric constructor."""
        super().__init__()
        self.in_proj = TypedLinear(spatial_dim, d_model)
        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        blk_cfg = _TransformerBlockConfig(
            d_model=d_model, n_heads=n_heads, ffn_dim=2 * d_model, causal=False, use_rope=False
        )
        self._typed_layers = [_StandardTransformerBlock(blk_cfg) for _ in range(n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        self.norm_out = TypedRMSNorm(d_model)
        self.out_proj = TypedLinear(d_model, spatial_dim)

    @override
    def forward(self, pts: Tensor) -> Tensor:
        """Predict target point `(B, N)` from `pts: (B, n, N)`."""
        batch = pts.shape[0]
        h = self.in_proj.forward(pts)
        q = self.query_token.expand(batch, 1, -1)
        h = torch.cat([h, q], dim=1)
        for layer in self._typed_layers:
            h = layer.forward(h)
        return self.out_proj.forward(self.norm_out.forward(h[:, -1, :]))


@final
class BilinearKGBaseline(nn.Module):
    """Standard asymmetric Q*K^T knowledge-graph baseline (exhibits Reversal Curse)."""

    entities: nn.Parameter
    w_q: nn.Parameter
    w_k: nn.Parameter

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        spatial_dim: int = 16,
    ) -> None:
        """Initialize asymmetric per-relation query/key projections."""
        super().__init__()
        self.entities = nn.Parameter(torch.randn(num_entities, spatial_dim) * 0.5)
        scale = 1.0 / math.sqrt(spatial_dim)
        self.w_q = nn.Parameter(torch.randn(num_relations, spatial_dim, spatial_dim) * scale)
        self.w_k = nn.Parameter(torch.randn(num_relations, spatial_dim, spatial_dim) * scale)

    def query_logits(
        self,
        src_ids: Tensor,
        rel_ids: Tensor,
        *,
        reverse: bool = False,
    ) -> Tensor:
        """Score all candidate entities via asymmetric bilinear attention."""
        src = self.entities[src_ids]
        wq = self.w_k[rel_ids] if reverse else self.w_q[rel_ids]
        wk = self.w_q[rel_ids] if reverse else self.w_k[rel_ids]
        q = torch.einsum("bij,bj->bi", wq, src)
        keys = torch.einsum("bij,vj->bvi", wk, self.entities)
        return torch.einsum("bvi,bi->bv", keys, q)


@final
class StandardSoupForestsBaseline(nn.Module):
    """Unconstrained linear/MLP baseline without orthogonal frame enforcement."""

    net_w1: TypedLinear
    net_w2: TypedLinear

    def __init__(self, spatial_dim: int, num_factors: int) -> None:
        """Initialize unconstrained 2-layer MLP for multi-factor classification."""
        super().__init__()
        hid = max(16, 2 * spatial_dim)
        self.net_w1 = TypedLinear(spatial_dim, hid)
        self.net_w2 = TypedLinear(hid, num_factors)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return factor logits `(B, K)` without orthogonality guarantees."""
        return self.net_w2.forward(fn.gelu(self.net_w1.forward(x)))


@final
class StandardEntityBinder(nn.Module):
    """Standard Transformer encoder baseline for long-context entity binding."""

    token_emb: nn.Parameter
    _typed_layers: list[_StandardTransformerBlock]
    layers: nn.ModuleList
    norm_out: TypedRMSNorm
    head: TypedLinear

    def __init__(
        self,
        num_tokens: int,
        num_classes: int,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
    ) -> None:
        """Initialize standard RoPE Transformer encoder for entity binding."""
        super().__init__()
        self.token_emb = nn.Parameter(torch.randn(num_tokens, d_model) * 0.05)
        blk_cfg = _TransformerBlockConfig(
            d_model=d_model, n_heads=n_heads, ffn_dim=2 * d_model, causal=False, use_rope=True
        )
        self._typed_layers = [_StandardTransformerBlock(blk_cfg) for _ in range(n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        self.norm_out = TypedRMSNorm(d_model)
        self.head = TypedLinear(d_model, num_classes)

    @override
    def forward(self, token_ids: Tensor) -> Tensor:
        """Return class logits `(B, num_classes)` from the final query token."""
        h = self.token_emb[token_ids]
        for layer in self._typed_layers:
            h = layer.forward(h)
        return self.head.forward(self.norm_out.forward(h[:, -1, :]))


@final
class StandardGPTBaseline(nn.Module):
    """Modern Pre-RMSNorm + RoPE + SwiGLU causal GPT baseline matched to ARO-LM."""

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
            causal=True,
            use_rope=True,
            dropout=cfg.dropout,
        )
        self._typed_layers = [_StandardTransformerBlock(blk_cfg) for _ in range(cfg.n_layers)]
        self.layers = nn.ModuleList(self._typed_layers)
        self.norm_out = TypedRMSNorm(cfg.d_model)

    @override
    def forward(self, token_ids: Tensor) -> Tensor:
        """Compute next-token dot-product logits `(B, L, V)`."""
        h = self.token_emb[token_ids]
        for layer in self._typed_layers:
            h = layer.forward(h)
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
            h_ref = self.token_emb[token_ids]
            alphas: list[Tensor] = []
            abs_diffs: list[float] = []
            rel_diffs: list[float] = []
            ref_maxes: list[float] = []
            for layer in self._typed_layers:
                alpha, abs_d, rel_d, ref_m = layer.attention_alpha_and_sdpa_diff(h_ref)
                alphas.append(alpha)
                abs_diffs.append(abs_d)
                rel_diffs.append(rel_d)
                ref_maxes.append(ref_m)
                h_ref = layer.forward(h_ref)
            ref_logits = fn.linear(self.norm_out.forward(h_ref), self.token_emb)
            logits_ok = bool(torch.isfinite(ref_logits).all().item())
            max_abs = max(abs_diffs, default=0.0) if logits_ok else float("inf")
            max_rel = max(rel_diffs, default=0.0) if logits_ok else float("inf")
            return GPTAttentionDiagnostics(
                logits=ref_logits,
                alphas=tuple(alphas),
                max_attn_abs_diff=max_abs,
                max_attn_rel_diff=max_rel,
                per_layer_attn_abs_diff=tuple(abs_diffs),
                per_layer_attn_rel_diff=tuple(rel_diffs),
                per_layer_attn_ref_max_abs=tuple(ref_maxes),
            )
        finally:
            _ = self.train(was_train)

    @torch.no_grad()
    def forward_with_attention_diagnostics(
        self,
        token_ids: Tensor,
    ) -> tuple[Tensor, tuple[Tensor, ...], float]:
        """Return `(ref_logits, per_layer_alphas, max_sdpa_attn_abs_diff)` in eval mode."""
        det = self.forward_with_attention_diagnostics_detailed(token_ids)
        return det.logits, det.alphas, det.max_attn_abs_diff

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
