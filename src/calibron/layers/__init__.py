"""Neural building blocks for Calibron."""

from calibron.layers.adaptive_block import AdaptiveDepthCausalBlock, CausalSelfAttention
from calibron.layers.fusion import GatedStateReturnEncoder, RMSNorm, SwiGLU
from calibron.layers.heads import (
    EvidentialDiscreteHead,
    ExpectileValueHead,
    HeteroscedasticActionHead,
    LatentDynamicsHead,
)

__all__ = [
    "AdaptiveDepthCausalBlock",
    "CausalSelfAttention",
    "EvidentialDiscreteHead",
    "ExpectileValueHead",
    "GatedStateReturnEncoder",
    "HeteroscedasticActionHead",
    "LatentDynamicsHead",
    "RMSNorm",
    "SwiGLU",
]
