"""Output heads for uncertainty-aware actions, expectile values, and latent dynamics."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeteroscedasticActionHead(nn.Module):
    """Predicts continuous action mean and calibrated log-standard-deviation."""

    def __init__(
        self,
        d_model: int,
        action_dim: int,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.mean_head = nn.Linear(d_model, action_dim)
        self.log_std_head = nn.Linear(d_model, action_dim)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std


class EvidentialDiscreteHead(nn.Module):
    """Outputs Dirichlet evidence parameters for discrete action uncertainty."""

    def __init__(self, d_model: int, num_actions: int) -> None:
        super().__init__()
        self.evidence_head = nn.Linear(d_model, num_actions)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        evidence = F.softplus(self.evidence_head(h))
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / strength
        epistemic_uncertainty = alpha.shape[-1] / strength.squeeze(-1)
        return {
            "evidence": evidence,
            "alpha": alpha,
            "probs": probs,
            "uncertainty": epistemic_uncertainty,
        }


class ExpectileValueHead(nn.Module):
    """Implicit state-value V(h) and state-action Q(h, a) heads for expectile RL."""

    def __init__(self, d_model: int, action_dim: int, is_discrete: bool = False) -> None:
        super().__init__()
        self.is_discrete = is_discrete
        self.action_dim = action_dim
        self.v_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        q_in = d_model + action_dim
        self.q_net = nn.Sequential(
            nn.Linear(q_in, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

    def forward_v(self, h: torch.Tensor) -> torch.Tensor:
        return self.v_net(h).squeeze(-1)

    def forward_q(self, h: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.is_discrete:
            a_vec = F.one_hot(actions.long(), num_classes=self.action_dim).to(h.dtype)
        else:
            a_vec = actions
        return self.q_net(torch.cat([h, a_vec], dim=-1)).squeeze(-1)


class LatentDynamicsHead(nn.Module):
    """Predicts next latent representation h_{t+1} from (h_t, a_t)."""

    def __init__(self, d_model: int, action_dim: int, is_discrete: bool = False) -> None:
        super().__init__()
        self.is_discrete = is_discrete
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(d_model + action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, h: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if self.is_discrete:
            a_vec = F.one_hot(actions.long(), num_classes=self.action_dim).to(h.dtype)
        else:
            a_vec = actions
        return self.net(torch.cat([h, a_vec], dim=-1))
