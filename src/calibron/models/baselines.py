"""Baseline architectures: MLP, Lightweight Transformer, and Decision Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from calibron.config import ModelConfig
from calibron.layers import CausalSelfAttention, RMSNorm, SwiGLU
from calibron.models.calibron import CalibronModel


class MLPBaseline(nn.Module):
    """Markovian 3-layer MLP behavior cloning baseline operating on current state."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        hidden = max(config.d_model, 256)
        self.net = nn.Sequential(
            nn.Linear(config.state_dim, hidden),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, config.action_dim),
        )

    def forward(
        self,
        states: torch.Tensor,
        returns_to_go: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = self.net(states)
        if self.config.is_discrete:
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
            return {"logits": logits, "probs": probs, "uncertainty": entropy}
        return {
            "action_mean": logits,
            "action_log_std": torch.zeros_like(logits) - 1.0,
            "uncertainty": torch.zeros(states.shape[:2], device=states.device),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LightweightTransformerBaseline(nn.Module):
    """Standard Pre-LN causal Transformer operating on (state, prev_action) tokens."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.state_proj = nn.Linear(config.state_dim, config.d_model)
        if config.is_discrete:
            self.act_emb: nn.Module = nn.Embedding(config.action_dim + 1, config.d_model)
        else:
            self.act_emb = nn.Linear(config.action_dim, config.d_model)
        self.pos_emb = nn.Embedding(config.context_len, config.d_model)
