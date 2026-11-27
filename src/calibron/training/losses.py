"""Loss functions for Calibron and baseline models."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from calibron.config import TrainingConfig


def expectile_loss(diff: torch.Tensor, tau: float = 0.7) -> torch.Tensor:
    """Asymmetric L2 expectile loss from IQL (Kostrikov et al., 2022)."""
    weight = torch.where(diff > 0, tau, 1.0 - tau)
    return weight * (diff ** 2)


def heteroscedastic_nll_loss(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gaussian negative log-likelihood with learned per-dimension log-std."""
    var = torch.exp(2.0 * log_std)
    nll = 0.5 * (((target - mean) ** 2) / var + 2.0 * log_std).mean(dim=-1)
    if weights is not None:
        nll = nll * weights
    denom = mask.sum().clamp_min(1.0)
    return (nll * mask).sum() / denom


def evidential_classification_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    kl_coeff: float = 0.05,
) -> torch.Tensor:
    """Evidential Dirichlet cross-entropy + KL regularizer (Sensoy et al., 2018)."""
    num_classes = alpha.shape[-1]
    y_onehot = F.one_hot(targets.long(), num_classes=num_classes).to(alpha.dtype)
    strength = alpha.sum(dim=-1, keepdim=True)
    ce_loss = (y_onehot * (torch.digamma(strength) - torch.digamma(alpha))).sum(dim=-1)

    alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
    s_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
    kl = (
        torch.lgamma(s_tilde.squeeze(-1))
        - torch.lgamma(torch.tensor(float(num_classes), device=alpha.device, dtype=alpha.dtype))
        - torch.lgamma(alpha_tilde).sum(dim=-1)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde))).sum(dim=-1)
    )
    loss = ce_loss + kl_coeff * kl
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def compute_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    train_cfg: TrainingConfig,
    is_discrete: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute unified loss for Calibron and baselines."""
    mask = batch["attention_mask"]
    actions = batch["actions"]
    rewards = batch["rewards"]
    denom = mask.sum().clamp_min(1.0)

    # 1. Optional expectile value + advantage weights
