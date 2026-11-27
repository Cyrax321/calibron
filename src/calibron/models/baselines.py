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

        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(config.d_model),
                        "attn": CausalSelfAttention(config.d_model, config.n_heads, config.dropout),
                        "norm2": RMSNorm(config.d_model),
                        "mlp": SwiGLU(config.d_model, config.d_ff, config.dropout),
                    }
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm_out = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.action_dim)

    def forward(
        self,
        states: torch.Tensor,
        returns_to_go: torch.Tensor | None = None,
        prev_actions: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = states.shape
        x = self.state_proj(states)
        if prev_actions is not None:
            if self.config.is_discrete:
                x = x + self.act_emb(prev_actions.long().clamp(0, self.config.action_dim))
            else:
                x = x + self.act_emb(prev_actions)

        pos = torch.arange(seq_len, device=states.device).unsqueeze(0).expand(bsz, -1)
        x = x + self.pos_emb(pos)

        for layer in self.layers:
            x = x + layer["attn"](layer["norm1"](x), attention_mask=attention_mask)
            x = x + layer["mlp"](layer["norm2"](x))

        h = self.norm_out(x)
        logits = self.head(h)
        if self.config.is_discrete:
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
            return {"logits": logits, "probs": probs, "uncertainty": entropy, "hidden": h}
        return {
            "action_mean": logits,
            "action_log_std": torch.zeros_like(logits) - 1.0,
            "uncertainty": torch.zeros(states.shape[:2], device=states.device),
            "hidden": h,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class DecisionTransformerBaseline(nn.Module):
    """Standard Decision Transformer with interleaved (R_hat, s, a) tokens (length 3K)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_return = nn.Linear(1, config.d_model)
        self.embed_state = nn.Linear(config.state_dim, config.d_model)
        if config.is_discrete:
            self.embed_action: nn.Module = nn.Embedding(config.action_dim + 1, config.d_model)
        else:
            self.embed_action = nn.Linear(config.action_dim, config.d_model)

        self.embed_timestep = nn.Embedding(config.context_len, config.d_model)
        self.embed_ln = nn.LayerNorm(config.d_model)

        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(config.d_model),
                        "attn": CausalSelfAttention(config.d_model, config.n_heads, config.dropout),
                        "norm2": RMSNorm(config.d_model),
                        "mlp": SwiGLU(config.d_model, config.d_ff, config.dropout),
                    }
                )
                for _ in range(config.n_layers)
            ]
        )
        self.norm_out = RMSNorm(config.d_model)
        self.predict_action = nn.Linear(config.d_model, config.action_dim)

    def forward(
        self,
        states: torch.Tensor,
        returns_to_go: torch.Tensor,
        prev_actions: torch.Tensor,
        actions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len, _ = states.shape
        pos = (
            torch.arange(seq_len, device=states.device).unsqueeze(0).expand(bsz, -1)
            if timesteps is None
            else timesteps.long().clamp(0, self.config.context_len - 1)
        )
        time_emb = self.embed_timestep(pos)

        r_emb = self.embed_return(returns_to_go) + time_emb
        s_emb = self.embed_state(states) + time_emb
        if self.config.is_discrete:
            a_emb = self.embed_action(prev_actions.long().clamp(0, self.config.action_dim)) + time_emb
        else:
            a_emb = self.embed_action(prev_actions) + time_emb

        # Interleave (R_t, s_t, a_t) -> (B, 3*K, d_model)
        stacked = torch.stack((r_emb, s_emb, a_emb), dim=2).reshape(bsz, 3 * seq_len, self.config.d_model)
        x = self.embed_ln(stacked)

        mask_3k = None
        if attention_mask is not None:
            mask_3k = attention_mask.unsqueeze(2).expand(-1, -1, 3).reshape(bsz, 3 * seq_len)

        for layer in self.layers:
            x = x + layer["attn"](layer["norm1"](x), attention_mask=mask_3k)
            x = x + layer["mlp"](layer["norm2"](x))

        h_all = self.norm_out(x).reshape(bsz, seq_len, 3, self.config.d_model)
        # Action prediction reads out from the state token position (index 1)
        h_state = h_all[:, :, 1, :]
        logits = self.predict_action(h_state)

        if self.config.is_discrete:
            probs = F.softmax(logits, dim=-1)
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
            return {"logits": logits, "probs": probs, "uncertainty": entropy, "hidden": h_state}
        return {
            "action_mean": logits,
            "action_log_std": torch.zeros_like(logits) - 1.0,
            "uncertainty": torch.zeros(states.shape[:2], device=states.device),
            "hidden": h_state,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: ModelConfig) -> nn.Module:
    """Instantiate a model by config.model_type."""
    registry = {
        "calibron": CalibronModel,
        "mlp": MLPBaseline,
        "transformer": LightweightTransformerBaseline,
        "decision_transformer": DecisionTransformerBaseline,
    }
    if config.model_type not in registry:
        raise ValueError(f"Unknown model_type '{config.model_type}'. Available: {list(registry)}")
    return registry[config.model_type](config)
