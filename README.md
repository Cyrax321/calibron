# Calibron (`calibron-d1`): Calibrated Adaptive Decision Engine

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![CI](https://github.com/Cyrax321/calibron/actions/workflows/ci.yml/badge.svg)](https://github.com/Cyrax321/calibron/actions/workflows/ci.yml)

**Calibron (`calibron-d1`)** is an open-source research codebase implementing a compact, uncertainty-aware sequential decision architecture (**Calibrated Adaptive Decision Engine**). The project investigates whether combining single-token state-return fusion, adaptive-depth computation, implicit expectile value regularization, and calibrated uncertainty heads yields higher decision quality per FLOP than standard autoregressive Decision Transformers and Markovian offline reinforcement learning baselines.

For the full literature review, dataset analysis, and ablation protocol, see [research/FIRST_DELIVERABLES.md](research/FIRST_DELIVERABLES.md).

---

## Abstract

Offline sequential decision models typically face a trade-off between expressive trajectory modeling and inference efficiency. Sequence-modeling approaches such as Decision Transformer interleave return-to-go, state, and action tokens into sequences of length $3K$, incurring $O(9K^2)$ attention complexity while lacking explicit advantage weighting or calibrated epistemic uncertainty. Conversely, Markovian value-based methods such as Implicit Q-Learning (IQL) achieve strong trajectory stitching but omit temporal sequence context and out-of-distribution (OOD) uncertainty estimation.

`CalibronModel` unifies these paradigms within a sub-3M-parameter causal architecture:
1. **Single-Token State-Return Fusion:** Compresses $(s_t, \hat{R}_t, a_{t-1})$ into a single gated token per timestep, reducing sequence length from $3K$ to $K$ ($9\times$ fewer attention interactions).
2. **Adaptive-Depth Causal Backbone:** Applies top-$k$ Mixture-of-Depths routing over Pre-LN causal self-attention and SwiGLU blocks to allocate computation selectively across timesteps.
3. **Implicit Expectile & Latent Dynamics Regularization:** Couples expectile state-value estimation ($V_\tau, Q$) with a stop-gradient next-latent-state predictor to ground representations in transition dynamics and upweight high-advantage actions.
4. **Calibrated Uncertainty Heads:** Predicts heteroscedastic Gaussian parameters $(\mu_\theta, \sigma_\theta)$ for continuous control and Dirichlet evidence $\alpha_t$ for discrete control.

---

## Architecture Comparison

| Model | Tokenization | Temporal Context | Stitching / Value Grounding | Adaptive Compute | Native Uncertainty |
| :--- | :--- | :--- | :--- | :--- | :--- |
| MLP Behavior Cloning | Single-step $s_t$ | None (Markovian) | None | No | None |
| Lightweight Transformer | $(s_t, a_{t-1})$, length $K$ | Causal attention | None | No | Softmax entropy (discrete) |
| Decision Transformer | $(\hat{R}_t, s_t, a_t)$, length $3K$ | Causal attention | Return conditioning only | No | None |
| **Calibron (`calibron-d1`)** | **Fused $(s_t, \hat{R}_t, a_{t-1})$, length $K$** | **Causal attention** | **Expectile $V_\tau / Q$ + AWR + Latent Dynamics** | **Top-$k$ Mixture-of-Depths** | **Heteroscedastic $\sigma_\theta$ / Evidential Dirichlet** |

---

## Mathematical Formulation

Let a trajectory window of length $K$ be $\{(s_t, a_t, r_t)\}_{t=1}^K$ with return-to-go $\hat{R}_t = \sum_{j=t}^K r_j$.

### 1. Gated State-Return Fusion
A context-aware sigmoid gate weights state features conditioned on $(s_t, \hat{R}_t)$ before fusing them with return and previous-action embeddings:
$$g_t = \sigma(W_g [s_t; \hat{R}_t] + b_g), \quad \tilde{s}_t = g_t \odot \text{LayerNorm}(W_s s_t)$$
$$z_t = \text{RMSNorm}\big(u_t + \text{SwiGLU}(u_t)\big), \quad u_t = \tilde{s}_t + W_R \hat{R}_t + W_a a_{t-1} + e_t^{\text{pos}}$$

### 2. Adaptive-Depth Causal Routing
At layer $l \in \{1, \dots, L\}$, a linear router scores each token $p_t^{(l)} = \sigma(w_r^{(l)\top} h_t^{(l-1)})$. Given capacity ratio $c \in (0, 1]$, the top $k = \lceil cK \rceil$ tokens (sorted in temporal order to preserve causality) execute causal self-attention and SwiGLU; unselected tokens bypass via the identity residual path.

### 3. Joint Training Objective
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{act}} + \lambda_V (\mathcal{L}_V + \mathcal{L}_Q) + \lambda_{\text{dyn}} \mathcal{L}_{\text{dyn}}$$
- **Action Objective ($\mathcal{L}_{\text{act}}$):** Advantage-weighted heteroscedastic Gaussian NLL for continuous control, or evidential Dirichlet cross-entropy with KL regularization for discrete control, weighted by clipped advantage $w_t = \min(\exp(\beta(Q - V)), w_{\max})$.
- **Expectile Value Objective ($\mathcal{L}_V + \mathcal{L}_Q$):** Asymmetric $L_2^\tau$ expectile regression on $Q_{\bar{\psi}}(s_t, a_t) - V_\phi(h_t)$ paired with 1-step Bellman TD targets.
- **Latent Dynamics Objective ($\mathcal{L}_{\text{dyn}}$):** Mean-squared error $\|f_{\text{dyn}}(h_t, a_t) - \text{sg}(h_{t+1})\|_2^2$ with stop-gradient $\text{sg}(\cdot)$ to prevent representation collapse.

---

## Model Family Specification

| Identifier | Parameter Budget | Configuration | Status | Intended Scope |
| :--- | :--- | :--- | :--- | :--- |
| `calibron-d1-nano` | ~0.3M to 0.6M | `d_model=96, n_layers=2` | Reserved | Edge and CPU-only inference |
| `calibron-d1-small` | ~1.5M to 2.3M | `d_model=192, n_layers=4, n_heads=4` | Active | Single-GPU (Colab T4 16 GB) research baseline |
| `calibron-d1-core` | ~6M to 10M | `d_model=384, n_layers=6, n_heads=6` | Reserved | Multi-step planning and complex control |
| `calibron-d1-pro` | 20M+ | Scaled adaptive backbone | Reserved | High-stakes and multi-domain decisioning |

---

## Installation

```bash
git clone https://github.com/Cyrax321/calibron.git
cd calibron
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: MuJoCo runtime for Minari continuous-control benchmarks
pip install -e ".[mujoco]"
```

---

## Experimental Protocol & Usage

All dataset splits are constructed strictly at the **episode boundary** (`80%` train, `10%` validation, `10%` test) with feature scalers fit solely on training episodes to prevent temporal leakage.

### 1. Data Preparation
```bash
# Minari benchmark (default: mujoco/hopper/medium-v0)
python scripts/prepare_data.py --config configs/dataset.yaml

# Deterministic synthetic benchmark for CPU/CI verification
python scripts/prepare_data.py --config configs/dataset.yaml --source synthetic
```

### 2. Training and Baselines
```bash
python scripts/train.py --model-type calibron --source minari --seed 42
python scripts/train.py --model-type decision_transformer --source minari --seed 42
python scripts/train.py --model-type transformer --source minari --seed 42
python scripts/train.py --model-type mlp --source minari --seed 42
```

### 3. Evaluation (Accuracy/MSE, Calibration, Latency, Robustness)
```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/calibron/best_model.pt \
  --source minari \
  --noise-std 0.1 \
  --output runs/eval_calibron.json
```

### 4. Safetensors Export and Hugging Face Hub
```bash
python scripts/export.py \
  --checkpoint checkpoints/calibron/best_model.pt \
  --output-dir checkpoints/calibron-d1-small/hf_export \
  --model-name calibron-d1-small

export HF_TOKEN=your_token_here
python scripts/hf_hub.py upload \
  --model-dir checkpoints/calibron-d1-small/hf_export \
  --repo-id Cyrax321/calibron-d1-small
```

### 5. Automated Colab T4 Benchmark Runner
```bash
export HF_TOKEN=your_token_here
python scripts/colab_t4_run.py --repo-id Cyrax321/calibron-d1-small
```

### 6. Test Suite
```bash
pytest -v
```

---

## Verification Status & Hardware Profile

- **Unit & Integration Tests:** All 14 tests in [tests/](tests/) pass on CPU (`pytest -v`), covering episode splitting, leakage-free scaling, forward/backward passes across continuous and discrete action spaces, single-batch overfitting, checkpoint resume, `safetensors` export, and latency measurement.
- **T4 GPU Compatibility:** Configured for `FP16` mixed precision (`amp`) on NVIDIA T4 (16 GB VRAM) with < 1.5 GB peak training memory at `batch_size=64, context_len=20`.
- **Empirical Status:** Full multi-seed `mujoco/hopper/medium-v0` and `mujoco/halfcheetah/medium-v0` benchmark tables are pending Colab T4 execution; no simulated or extrapolated MuJoCo results are reported here.

---

## Repository Structure

```text
calibron/
├── .github/workflows/ci.yml       # Automated pytest CI pipeline
├── configs/
│   ├── calibron-d1-small.yaml     # Architecture hyperparameters
│   ├── training.yaml              # Optimization, AMP, and loss weights
│   └── dataset.yaml               # Minari/synthetic dataset configuration
├── research/
│   └── FIRST_DELIVERABLES.md      # Literature review, math, and roadmap
├── src/calibron/
│   ├── config.py                  # Typed YAML-backed configuration dataclasses
│   ├── models/                    # CalibronModel and baseline architectures
│   ├── layers/                    # Fusion, adaptive-depth blocks, and heads
│   ├── datasets/                  # Minari and synthetic trajectory loaders
│   ├── training/                  # Losses and FP16/CPU Trainer
│   ├── evaluation/                # NLL, ECE, perturbation, and latency metrics
│   ├── inference/                 # DecisionPredictor runtime wrapper
│   └── utils/                     # Deterministic seeding and JSONL tracking
├── scripts/                       # CLI entry points for train/eval/export/HF
├── tests/                         # Unit and integration tests
└── examples/                      # Minimal inference example
```

---

## Limitations

- Trained on offline trajectory benchmarks; out-of-distribution generalization depends on dataset state-action coverage.
- Should not be deployed in safety-critical control loops without domain-specific validation and calibration checks.

---

## References

1. Chen, L., et al. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling*. NeurIPS. [arXiv:2106.01345](https://arxiv.org/abs/2106.01345)
2. Kostrikov, I., Nair, A., & Levine, S. (2022). *Offline Reinforcement Learning with Implicit Q-Learning*. ICLR. [arXiv:2110.06169](https://arxiv.org/abs/2110.06169)
3. Lim, B., et al. (2021). *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting*. IJF. [arXiv:1912.09363](https://arxiv.org/abs/1912.09363)
4. Sensoy, M., Kaplan, L., & Kandemir, M. (2018). *Evidential Deep Learning to Quantify Classification Uncertainty*. NeurIPS. [arXiv:1806.01768](https://arxiv.org/abs/1806.01768)
5. Raposo, D., et al. (2024). *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models*. [arXiv:2404.02258](https://arxiv.org/abs/2404.02258)

---

## License and Citation

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).

```bibtex
@software{calibron2026,
  title   = {Calibron (calibron-d1): Calibrated Adaptive Decision Engine},
  author  = {Cyrax321},
  year    = {2026},
  version = {0.1.0},
  license = {AGPL-3.0},
  url     = {https://github.com/Cyrax321/calibron}
}
```
