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
