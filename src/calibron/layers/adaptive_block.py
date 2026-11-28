"""Adaptive-depth causal Transformer block with Mixture-of-Depths routing."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from calibron.layers.fusion import RMSNorm, SwiGLU


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch SDPA for T4 FP16 and CPU."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if attention_mask is not None:
            # Build causal + padding mask: True means allowed
            causal = torch.tril(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
            ).unsqueeze(0).unsqueeze(0)
            key_ok = attention_mask.bool().unsqueeze(1).unsqueeze(2)
            attn_mask = causal & key_ok
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(out)


class AdaptiveDepthCausalBlock(nn.Module):
    """Pre-LN causal attention + SwiGLU block with optional Mixture-of-Depths routing.

    When adaptive depth is enabled, a scalar router selects the top-k tokens per
    sequence (capacity = ceil(capacity_ratio * K)) to execute the heavy attention
    and MLP transformations; unselected tokens bypass via the residual connection.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        use_adaptive_depth: bool = True,
        capacity_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.use_adaptive_depth = use_adaptive_depth
        self.capacity_ratio = capacity_ratio

        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

        if use_adaptive_depth:
            self.router = nn.Linear(d_model, 1)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return updated hidden states (B, K, D) and router probabilities (B, K)."""
        bsz, seq_len, d_model = x.shape

        if not self.use_adaptive_depth or self.capacity_ratio >= 1.0 or seq_len <= 2:
            h = x + self.drop(self.attn(self.norm1(x), attention_mask=attention_mask))
            h = h + self.drop(self.mlp(self.norm2(h)))
            ones = torch.ones(bsz, seq_len, device=x.device, dtype=x.dtype)
            return h, ones

        router_logits = self.router(x).squeeze(-1)
        router_probs = torch.sigmoid(router_logits)

        k = max(1, min(seq_len, math.ceil(self.capacity_ratio * seq_len)))
        # Always pin the final decision token (seq_len - 1) so current-step context is never skipped
        scores = router_probs.clone()
        scores[:, -1] = 2.0
        _, topk_idx = torch.topk(scores, k=k, dim=-1, sorted=False)
        topk_idx, _ = torch.sort(topk_idx, dim=-1)

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, d_model)
        x_selected = torch.gather(x, dim=1, index=gather_idx)
        weights_selected = torch.gather(router_probs, dim=1, index=topk_idx).unsqueeze(-1)

        mask_selected = None
        if attention_mask is not None:
            mask_selected = torch.gather(attention_mask, dim=1, index=topk_idx)

        h_sel = x_selected + self.drop(
            self.attn(self.norm1(x_selected), attention_mask=mask_selected)
        )
        h_sel = h_sel + self.drop(self.mlp(self.norm2(h_sel)))

        # Residual update weighted by differentiable router score
        delta = (h_sel - x_selected) * weights_selected
        out = x.clone()
        out.scatter_add_(1, gather_idx, delta)
        return out, router_probs
