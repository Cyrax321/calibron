"""Normalization, SwiGLU MLP, and Gated State-Return Fusion Encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    """Swish-Gated Linear Unit feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))


class GatedStateReturnEncoder(nn.Module):
    """Fuses state, return-to-go, and previous action into a single compact token per step.

    When gating is enabled, a context-aware sigmoid gate conditioned on state and
    return-to-go dynamically weights state features before projection, reducing
    sensitivity to noisy or irrelevant state dimensions.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        d_model: int,
        d_ff: int,
        context_len: int,
