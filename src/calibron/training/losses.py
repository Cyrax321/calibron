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
    adv_weights: torch.Tensor | None = None
    value_loss = torch.tensor(0.0, device=mask.device)
    if "values" in outputs and "q_values" in outputs:
        v_pred = outputs["values"]
        q_pred = outputs["q_values"]
        with torch.no_grad():
            advantage = q_pred - v_pred
            adv_std = advantage.std().clamp_min(1e-6)
            adv_norm = (advantage - advantage.mean()) / adv_std
            adv_weights = torch.exp(train_cfg.awr_beta * adv_norm).clamp(
                max=train_cfg.awr_max_weight
            )
        v_loss = expectile_loss(q_pred.detach() - v_pred, tau=train_cfg.expectile_tau)
        v_loss = (v_loss * mask).sum() / denom

        # 1-step TD target over shifted window using SmoothL1 for stability on large returns
        if v_pred.shape[1] > 1:
            td_target = rewards[:, :-1] + train_cfg.gamma * v_pred[:, 1:].detach()
            q_loss = F.smooth_l1_loss(q_pred[:, :-1], td_target, reduction="none") * mask[:, :-1]
            q_loss = q_loss.sum() / mask[:, :-1].sum().clamp_min(1.0)
        else:
            q_loss = torch.tensor(0.0, device=mask.device)
        value_loss = v_loss + q_loss

    # 2. Action loss (continuous heteroscedastic or discrete evidential/CE)
    if is_discrete:
        if "alpha" in outputs:
            act_loss = evidential_classification_loss(outputs["alpha"], actions, mask)
        else:
            logits = outputs["logits"]
            ce = F.cross_entropy(logits.view(-1, logits.shape[-1]), actions.view(-1).long(), reduction="none")
            ce = ce.view_as(mask)
            act_loss = (ce * mask).sum() / denom
    else:
        act_loss = heteroscedastic_nll_loss(
            outputs["action_mean"],
            outputs["action_log_std"],
            actions,
            mask,
            weights=adv_weights,
        )

    # 3. Optional latent predictive dynamics loss
    dyn_loss = torch.tensor(0.0, device=mask.device)
    if "next_hidden_pred" in outputs and "hidden" in outputs and outputs["hidden"].shape[1] > 1:
        pred_next = outputs["next_hidden_pred"][:, :-1, :]
        target_next = outputs["hidden"][:, 1:, :].detach()
        pair_mask = mask[:, 1:].unsqueeze(-1)
        dyn_loss = (((pred_next - target_next) ** 2) * pair_mask).sum() / (
            pair_mask.sum().clamp_min(1.0) * pred_next.shape[-1]
        )

    total = act_loss + train_cfg.lambda_value * value_loss + train_cfg.lambda_dyn * dyn_loss
    metrics = {
        "loss": float(total.item()),
        "action_loss": float(act_loss.item()),
        "value_loss": float(value_loss.item()),
        "dyn_loss": float(dyn_loss.item()),
    }
    return total, metrics
