# Calibron (`calibron-d1`): Calibrated Adaptive Decision Engine

`calibron` is a lightweight, uncertainty-aware neural decision-making architecture designed for sequential control and offline decision intelligence under strict compute and latency budgets. Rather than scaling parameter counts or relying on uncalibrated autoregressive token generation, `calibron-d1` investigates how single-token state-return fusion, adaptive-depth computation, implicit expectile value regularization, and heteroscedastic/evidential uncertainty estimation improve decision quality per FLOP.

Full literature analysis, dataset selection rationale, and ablation plans are documented in [research/FIRST_DELIVERABLES.md](research/FIRST_DELIVERABLES.md).

---

## 1. Motivation and Research Gaps

Existing offline decision-making architectures exhibit four structural limitations when deployed under tight parameter and latency constraints:

1. **Sequence Token Bloat:** Decision Transformer (Chen et al., 2021) interleaves $(\hat{R}_t, s_t, a_t)$ as three separate tokens per timestep, tripling sequence length to $3K$ and increasing self-attention complexity to $O(9K^2)$.
2. **Lack of Advantage Grounding:** Pure return-conditioned behavioral cloning weights all transitions matching a target return equally, limiting trajectory stitching across suboptimal demonstrations.
3. **Uniform Per-Step Compute:** Standard Transformers execute all layers for every timestep regardless of state ambiguity or transition difficulty.
4. **Uncalibrated Point Predictions:** Deterministic policy heads provide no native epistemic or aleatoric uncertainty signal for out-of-distribution (OOD) detection or risk-sensitive fallback.

---

## 2. Architecture Overview

`CalibronModel` addresses these gaps through four coupled components:

```text
Inputs at step t: state s_t, return-to-go R_hat_t, previous action a_{t-1}
   |
   v
[1. Gated State-Return Fusion Encoder]
   |  Fuses s_t, R_hat_t, a_{t-1} -> single compact token z_t in R^d (length K, not 3K)
   v
[2. Adaptive-Depth Causal Blocks (x L)]
   |  Mixture-of-Depths router selects top-k tokens (capacity_ratio c) for Attn + SwiGLU;
   |  remaining tokens bypass via weighted residual skip connection
   v
[3. Final Latent Representation h_t in R^d]
   +---> [Action Head]    Heteroscedastic (mu, log_std) or Evidential Dirichlet alpha_t
   +---> [Value Head]     Expectile V(h_t) and Q(h_t, a_t) for advantage weighting
   +---> [Dynamics Head]  Next-latent-state predictor f_dyn(h_t, a_t) -> h_hat_{t+1}
```

### Established vs. Proposed Contributions

- **Adopted Techniques:** Gated residual feature weighting (Lim et al., 2021), Pre-LN causal self-attention with RMSNorm and SwiGLU, top-$k$ Mixture-of-Depths routing (Raposo et al., 2024), implicit expectile regression (Kostrikov et al., 2022), and evidential Dirichlet classification (Sensoy et al., 2018).
- **Proposed Contributions:**
  1. Single-token state-return-action fusion reducing attention FLOPs by $9\times$ relative to $3K$-token Decision Transformer formulations.
  2. Joint latent next-state prediction with stop-gradient regularization coupled with advantage-weighted heteroscedastic/evidential action heads.
  3. Differentiable adaptive-depth routing integrated directly into causal offline decision trajectories.

---

## 3. Calibron Model Family

The `calibron-d1` specification defines four parameter tiers sharing a common codebase, evaluation protocol, and configuration schema:

| Model Identifier | Parameter Budget | Reference Configuration | Target Deployment Tier |
| :--- | :--- | :--- | :--- |
| `calibron-d1-nano` | ~0.3M to 0.6M (Reserved) | `d_model=96, n_layers=2` | Edge and CPU-only inference |
| `calibron-d1-small` | ~1.5M to 2.3M (Active) | `d_model=192, n_layers=4, n_heads=4` | Single-GPU (Colab T4 16 GB) research baseline |
| `calibron-d1-core` | ~6M to 10M (Reserved) | `d_model=384, n_layers=6, n_heads=6` | Multi-step planning and complex control |
| `calibron-d1-pro` | 20M+ (Reserved) | Scaled adaptive backbone | High-stakes and multi-domain decisioning |

---

## 4. Repository Structure

```text
calibron/
├── configs/
│   ├── calibron-d1-small.yaml   # Architecture hyperparameters
│   ├── training.yaml            # Optimizer, AMP, expectile, and loss weights
│   └── dataset.yaml             # Minari/synthetic dataset and split config
├── research/
│   └── FIRST_DELIVERABLES.md    # Literature review, math formulation, and roadmap
├── src/calibron/
│   ├── config.py                # Typed dataclass configs
│   ├── models/
│   │   ├── calibron.py          # CalibronModel implementation
│   │   └── baselines.py         # MLP, LightweightTransformer, DecisionTransformer
│   ├── layers/
│   │   ├── fusion.py            # RMSNorm, SwiGLU, GatedStateReturnEncoder
│   │   ├── adaptive_block.py    # CausalSelfAttention and AdaptiveDepthCausalBlock
│   │   └── heads.py             # Action, ExpectileValue, and LatentDynamics heads
│   ├── datasets/
│   │   └── minari_loader.py     # Episode-boundary splits, train-only scaler, windowing
│   ├── training/
│   │   ├── losses.py            # Expectile, heteroscedastic NLL, evidential, dynamics
│   │   └── trainer.py           # FP16 AMP trainer, checkpointing, early stopping
