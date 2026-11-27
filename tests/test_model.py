"""Unit tests for Calibron and baseline model forward/backward passes."""

import pytest
import torch

from calibron.config import ModelConfig
from calibron.models import build_model


@pytest.mark.parametrize("model_type", ["calibron", "mlp", "transformer", "decision_transformer"])
@pytest.mark.parametrize("is_discrete", [False, True])
def test_model_forward_and_backward(model_type: str, is_discrete: bool) -> None:
    cfg = ModelConfig(
        model_type=model_type,
        state_dim=6,
        action_dim=3,
        is_discrete=is_discrete,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        context_len=10,
        capacity_ratio=0.5,
    )
    model = build_model(cfg)
    bsz, seq_len = 4, 10
    states = torch.randn(bsz, seq_len, cfg.state_dim)
    rtg = torch.randn(bsz, seq_len, 1)
    mask = torch.ones(bsz, seq_len)

    if is_discrete:
        actions = torch.randint(0, cfg.action_dim, (bsz, seq_len))
        prev_actions = torch.randint(0, cfg.action_dim + 1, (bsz, seq_len))
    else:
        actions = torch.randn(bsz, seq_len, cfg.action_dim)
        prev_actions = torch.randn(bsz, seq_len, cfg.action_dim)

    out = model(states, rtg, prev_actions, actions=actions, attention_mask=mask)
    assert "uncertainty" in out
    assert out["uncertainty"].shape == (bsz, seq_len)

    if is_discrete:
        assert "probs" in out
        loss = -out["probs"].clamp_min(1e-6).log().mean()
    else:
        assert "action_mean" in out
        loss = out["action_mean"].pow(2).mean()

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
