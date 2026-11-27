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
        is_discrete: bool = False,
        use_gating: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_gating = use_gating
        self.is_discrete = is_discrete
        self.action_dim = action_dim

        self.state_proj = nn.Linear(state_dim, d_model)
        self.state_norm = nn.LayerNorm(d_model)
        self.return_proj = nn.Linear(1, d_model)

        if is_discrete:
            # Extra index (= action_dim) represents the BOS/no-previous-action token
            self.prev_action_emb = nn.Embedding(action_dim + 1, d_model)
        else:
            self.prev_action_proj = nn.Linear(action_dim, d_model)

        if use_gating:
            self.gate_net = nn.Sequential(
                nn.Linear(state_dim + 1, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )

        self.pos_emb = nn.Embedding(context_len, d_model)
        self.fuse_mlp = SwiGLU(d_model, d_ff, dropout=dropout)
        self.out_norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        states: torch.Tensor,
        returns_to_go: torch.Tensor,
        prev_actions: torch.Tensor,
        timesteps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode (B, K, d_s), (B, K, 1), (B, K, ...) into fused tokens (B, K, d_model)."""
        bsz, seq_len, _ = states.shape
        s_feat = self.state_norm(self.state_proj(states))

        gate_weights: torch.Tensor | None = None
        if self.use_gating:
            gate_in = torch.cat([states, returns_to_go], dim=-1)
            gate_weights = self.gate_net(gate_in)
            s_feat = s_feat * gate_weights

        r_feat = self.return_proj(returns_to_go)
        if self.is_discrete:
            a_idx = prev_actions.long().clamp(min=0, max=self.action_dim)
            a_feat = self.prev_action_emb(a_idx)
        else:
            a_feat = self.prev_action_proj(prev_actions)

        if timesteps is None:
            pos_ids = torch.arange(seq_len, device=states.device).unsqueeze(0).expand(bsz, -1)
        else:
            pos_ids = timesteps.long().clamp(min=0, max=self.pos_emb.num_embeddings - 1)

        combined = s_feat + r_feat + a_feat + self.pos_emb(pos_ids)
        tokens = self.out_norm(combined + self.fuse_mlp(self.dropout(combined)))
        return tokens, gate_weights
