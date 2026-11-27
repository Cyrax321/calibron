"""Calibron: Calibrated Adaptive Decision Engine."""

from __future__ import annotations

import torch
import torch.nn as nn

from calibron.config import ModelConfig
from calibron.layers import (
    AdaptiveDepthCausalBlock,
    EvidentialDiscreteHead,
    ExpectileValueHead,
    GatedStateReturnEncoder,
    HeteroscedasticActionHead,
    LatentDynamicsHead,
    RMSNorm,
)


class CalibronModel(nn.Module):
    """Calibrated Adaptive Decision Engine for efficient sequential decision-making."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.encoder = GatedStateReturnEncoder(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            d_model=config.d_model,
            d_ff=config.d_ff,
            context_len=config.context_len,
            is_discrete=config.is_discrete,
            use_gating=config.use_gating,
            dropout=config.dropout,
        )

        self.blocks = nn.ModuleList(
            [
                AdaptiveDepthCausalBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                    use_adaptive_depth=config.use_adaptive_depth,
                    capacity_ratio=config.capacity_ratio,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)

        if config.is_discrete:
            self.action_head: nn.Module = EvidentialDiscreteHead(config.d_model, config.action_dim)
        else:
            self.action_head = HeteroscedasticActionHead(
                config.d_model,
                config.action_dim,
                log_std_min=config.log_std_min,
                log_std_max=config.log_std_max,
            )

        self.value_head = (
            ExpectileValueHead(config.d_model, config.action_dim, is_discrete=config.is_discrete)
            if config.use_expectile
            else None
        )
        self.dynamics_head = (
            LatentDynamicsHead(config.d_model, config.action_dim, is_discrete=config.is_discrete)
            if config.use_dynamics
            else None
        )

    def forward(
        self,
        states: torch.Tensor,
        returns_to_go: torch.Tensor,
        prev_actions: torch.Tensor,
        actions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning action predictions, uncertainty, values, and dynamics."""
        h, gate_weights = self.encoder(states, returns_to_go, prev_actions, timesteps=timesteps)

        router_probs_list: list[torch.Tensor] = []
        for block in self.blocks:
            h, r_probs = block(h, attention_mask=attention_mask)
            router_probs_list.append(r_probs)

        h = self.final_norm(h)
        outputs: dict[str, torch.Tensor] = {
            "hidden": h,
            "router_probs": torch.stack(router_probs_list, dim=1),  # (B, L, K)
        }
        if gate_weights is not None:
            outputs["gate_weights"] = gate_weights

        if self.config.is_discrete:
            disc = self.action_head(h)
            outputs.update(disc)
        else:
            mean, log_std = self.action_head(h)
            outputs["action_mean"] = mean
            outputs["action_log_std"] = log_std
            outputs["uncertainty"] = log_std.exp().mean(dim=-1)

        if self.value_head is not None:
            outputs["values"] = self.value_head.forward_v(h)
            if actions is not None:
                outputs["q_values"] = self.value_head.forward_q(h, actions)

        if self.dynamics_head is not None and actions is not None:
            outputs["next_hidden_pred"] = self.dynamics_head(h, actions)

        return outputs

    @torch.no_grad()
    def predict_action(
        self,
        states: torch.Tensor,
        returns_to_go: torch.Tensor,
        prev_actions: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Inference helper returning the final-step action and uncertainty estimate."""
        self.eval()
        out = self.forward(states, returns_to_go, prev_actions, attention_mask=attention_mask)
        if self.config.is_discrete:
            probs = out["probs"][:, -1, :]
            action = torch.argmax(probs, dim=-1)
            return {
                "action": action,
                "probs": probs,
                "uncertainty": out["uncertainty"][:, -1],
            }
        return {
            "action": out["action_mean"][:, -1, :],
            "log_std": out["action_log_std"][:, -1, :],
            "uncertainty": out["uncertainty"][:, -1],
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
