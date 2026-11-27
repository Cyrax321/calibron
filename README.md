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
│   ├── evaluation/
│   │   └── metrics.py           # NLL, MSE/Accuracy, ECE, noise robustness, latency
│   ├── inference/
│   │   └── predictor.py         # Safetensors and checkpoint inference wrapper
│   └── utils/
│       ├── seed.py              # Deterministic seeding and device selection
│       └── logging.py           # Console logging and JSONL experiment tracking
├── scripts/
│   ├── prepare_data.py          # Dataset preparation and scaler metadata export
│   ├── train.py                 # Training entry point (with checkpoint resume)
│   ├── evaluate.py              # Controlled evaluation and perturbation benchmark
│   ├── export.py                # Safetensors + config + model card export
│   ├── hf_hub.py                # Hugging Face Hub upload/download CLI
│   └── colab_t4_run.py          # End-to-end 4-model benchmark and HF publish runner
├── tests/                       # Unit and integration tests (pytest)
└── examples/
    └── inference_example.py
```

---

## 5. Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: install MuJoCo bindings for Minari continuous-control benchmarks
pip install -e ".[mujoco]"
```

---

## 6. Reproducible Experimental Pipeline

### 6.1 Dataset Preparation
All splits are performed at the episode boundary (`80%` train, `10%` validation, `10%` test) with feature normalization fit strictly on training episodes to prevent temporal leakage.

```bash
# Minari benchmark (e.g., mujoco/hopper/medium-v0)
python scripts/prepare_data.py --config configs/dataset.yaml

# Deterministic synthetic benchmark for CPU/CI verification
python scripts/prepare_data.py --config configs/dataset.yaml --source synthetic
```

### 6.2 Training (`calibron-d1-small` and Baselines)
```bash
python scripts/train.py --model-type calibron --source minari --seed 42
python scripts/train.py --model-type decision_transformer --source minari --seed 42
python scripts/train.py --model-type transformer --source minari --seed 42
python scripts/train.py --model-type mlp --source minari --seed 42
```

### 6.3 Evaluation (Accuracy/MSE, Calibration, Latency, Robustness)
```bash
python scripts/evaluate.py --checkpoint checkpoints/calibron/best_model.pt --source minari --output runs/eval_calibron.json
```

### 6.4 Export and Hugging Face Hub Deployment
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

### 6.5 Automated Colab T4 Benchmark Runner
```bash
export HF_TOKEN=your_token_here
python scripts/colab_t4_run.py --repo-id Cyrax321/calibron-d1-small
```

### 6.6 Verification Suite
```bash
pytest -v
```

---

## 7. Hardware Requirements and Limitations

- **Training Hardware:** Designed to train in under 1.5 GB VRAM at batch size 64 (`context_len=20`) using `FP16` mixed precision on a single NVIDIA T4 (16 GB VRAM) GPU, with full CPU compatibility for unit tests and lightweight runs.
- **Current Status:** Architecture, data pipeline, training loop, evaluation harness, and 14 unit/integration tests are implemented and verified on CPU/synthetic benchmarks. Full multi-seed `mujoco/hopper/medium-v0` and `mujoco/halfcheetah/medium-v0` results will be reported after Colab T4 training runs complete.
- **Limitations:** Trained strictly on offline trajectory benchmarks; out-of-distribution generalization depends on dataset state-action coverage and should not be deployed in safety-critical control loops without domain-specific validation.

---

## 8. License and Citation

Released under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE). If you use this codebase or architecture in your research, please cite:

```bibtex
@software{calibron2026,
  title   = {Calibron (calibron-d1): Calibrated Adaptive Decision Engine},
  author  = {Cyrax321},
  year    = {2026},
  version = {0.1.0},
  license = {AGPL-3.0}
}
```
