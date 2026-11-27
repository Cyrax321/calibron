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


