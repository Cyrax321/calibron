# Decision Intelligence Model: First Deliverables (Phases 1 to 3)

**Project:** Calibrated Adaptive Decision Engine (`CADE-Net`)  
**Hardware Target:** Google Colab T4 (16 GB VRAM, FP16/FP32) and CPU-compatible testing  
**Rule:** Zero fabricated results; all baselines and ablations will be measured after Phase 4 implementation.

---

## 1. Research Literature Review

We investigated seven foundational paradigms in neural decision-making, offline reinforcement learning, uncertainty estimation, and adaptive computation:

1. **Decision Transformer (DT)**
   - **Citation:** Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., & Mordatch, I. (2021). *Decision Transformer: Reinforcement Learning via Sequence Modeling*. NeurIPS 2021. [arXiv:2106.01345](https://arxiv.org/abs/2106.01345) | [GitHub: kzl/decision-transformer](https://github.com/kzl/decision-transformer)
   - **Problem & Architecture:** Recasts offline RL as causal sequence modeling over interleaved triplets $(\hat{R}_t, s_t, a_t)$ using a GPT-2 style causal Transformer. Trained via supervised action prediction (MSE for continuous, cross-entropy for discrete) conditioned on target return-to-go $\hat{R}_t$.
   - **Datasets & Compute:** Evaluated on D4RL (HalfCheetah, Hopper, Walker2d), Atari, and Key-to-Door. Triples context length ($3K$ tokens for $K$ steps), creating $O(9K^2)$ attention cost.
   - **Limitations:** Cannot stitch suboptimal trajectories reliably, has no explicit mechanism to avoid out-of-distribution (OOD) actions, and outputs deterministic point actions without uncertainty calibration.

2. **Trajectory Transformer (TT)**
   - **Citation:** Janner, M., Li, Q., & Levine, S. (2021). *Offline Reinforcement Learning as One Big Sequence Modeling Problem*. NeurIPS 2021 (Spotlight). [arXiv:2106.02039](https://arxiv.org/abs/2106.02039) | [GitHub: jannerm/trajectory-transformer](https://github.com/jannerm/trajectory-transformer)
   - **Problem & Architecture:** Discretizes states, actions, and rewards into tokens and trains a causal Transformer as both dynamics model and planner, using beam search at inference time.
   - **Limitations:** Beam search over discretized state-action tokens is slow at inference (high latency) and scales poorly to high-dimensional continuous state spaces.

3. **Implicit Q-Learning (IQL)**
   - **Citation:** Kostrikov, I., Nair, A., & Levine, S. (2022). *Offline Reinforcement Learning with Implicit Q-Learning*. ICLR 2022. [arXiv:2110.06169](https://arxiv.org/abs/2110.06169) | [GitHub: ikostrikov/implicit_q_learning](https://github.com/ikostrikov/implicit_q_learning)
   - **Problem & Architecture:** Avoids querying OOD actions during Bellman updates by fitting a state-value function $V(s)$ via asymmetric expectile regression ($\tau \in (0.5, 1)$) on $Q(s, a) - V(s)$, then extracting policies via advantage-weighted regression (AWR).
   - **Strengths & Limitations:** Strong trajectory stitching and training stability on D4RL, but operates purely as a Markovian MLP without multi-step sequence memory or explicit epistemic uncertainty.

4. **Conservative Q-Learning (CQL)**
   - **Citation:** Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). *Conservative Q-Learning for Offline Reinforcement Learning*. NeurIPS 2020. [arXiv:2006.04779](https://arxiv.org/abs/2006.04779) | [GitHub: aviralkumar2907/CQL](https://github.com/aviralkumar2907/CQL)
   - **Problem & Architecture:** Adds a conservative regularizer that pushes down Q-values on unseen actions and pushes up Q-values on dataset actions, yielding a lower bound on policy value.
   - **Limitations:** Sensitive to the conservatism weight $\alpha$ and computationally heavier due to log-sum-exp sampling over actions.

5. **Deep Q-Networks (DQN) & Model-Based Planning (MuZero)**
   - **DQN Citation:** Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2013). *Playing Atari with Deep Reinforcement Learning*. NIPS Deep Learning Workshop 2013. [arXiv:1312.5602](https://arxiv.org/abs/1312.5602)
   - **MuZero Citation:** Schrittwieser, J., Antonoglou, I., Hubert, T., et al. (2020). *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*. Nature, 588, 604-609. [arXiv:1911.08265](https://arxiv.org/abs/1911.08265)
   - **Insights & Limits:** DQN established experience replay and target networks for discrete control, while MuZero showed that predicting only task-relevant latent dynamics (value, policy, reward) beats full observation reconstruction. However, MuZero's MCTS tree search is too slow for low-latency edge/real-time inference.

6. **Contextual Bandits with Uncertainty (NeuralUCB)**
   - **Citation:** Zhou, D., Li, L., & Gu, Q. (2020). *Neural Contextual Bandits with UCB-based Exploration*. ICML 2020. [arXiv:1911.04462](https://arxiv.org/abs/1911.04462) | [GitHub: uclaml/NeuralUCB](https://github.com/uclaml/NeuralUCB)
   - **Insights & Limits:** Combines deep representations with Upper Confidence Bound (UCB) uncertainty bonuses for single-step contextual decisions, but requires gradient-outer-product matrix inversions that scale poorly with parameter count.

7. **Feature Selection, Uncertainty, and Adaptive Compute**
   - **Variable Selection & Gated Residual Networks (TFT):** Lim, B., Arik, S. O., Loeff, N., & Pfister, T. (2021). *Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting*. International Journal of Forecasting. [arXiv:1912.09363](https://arxiv.org/abs/1912.09363)
   - **Evidential Deep Learning (EDL):** Sensoy, M., Kaplan, L., & Kandemir, M. (2018). *Evidential Deep Learning to Quantify Classification Uncertainty*. NeurIPS 2018. [arXiv:1806.01768](https://arxiv.org/abs/1806.01768)
   - **Mixture-of-Depths (MoD):** Raposo, D., Ritter, S., Richards, B., et al. (2024). *Mixture-of-Depths: Dynamically allocating compute in transformer-based language models*. [arXiv:2404.02258](https://arxiv.org/abs/2404.02258) | [Community GitHub: astramind-ai/Mixture-of-depths](https://github.com/astramind-ai/Mixture-of-depths)

---

## 2. Comparison of Existing Decision-Making Architectures

| Architecture | Paradigm | Information Flow | Training Objective | Compute Cost | Key Strength | Unsolved Gap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Decision Transformer** | Return-conditioned sequence BC | Interleaved $(\hat{R}_t, s_t, a_t)$ through causal GPT | Action MSE / CE | $O(9K^2)$ attention | Simple, stable offline training | No stitching; 3x token bloat; no uncertainty |
| **Trajectory Transformer** | Discretized model-based planning | Tokenized $(s_t, a_t, r_t)$ + beam search | Next-token CE | Very high at inference | Strong long-horizon planning | Too slow for real-time control |
| **IQL** | Offline value + AWR policy | Markovian MLP $(s_t, a_t) \to Q, V, \pi$ | Expectile loss + AWR | Very low | Trajectory stitching without OOD queries | No temporal memory; no epistemic uncertainty |
| **CQL** | Conservative Q-learning | Markovian MLP $(s_t, a_t) \to Q$ | Bellman + OOD Q-penalty | Low-Medium | Lower-bound value guarantee | Sensitive hyperparameter $\alpha$; no sequence context |
| **MuZero** | Latent model + MCTS | $s_t \to h_t$, recurrent dynamics + tree search | Value + policy + reward | High (MCTS search) | SOTA planning without simulator | Tree search latency too high |
| **NeuralUCB** | Contextual bandit | $x_t \to f_\theta(x_t)$ + gradient UCB | MSE + matrix inverse UCB | High in parameter dim | Principled exploration/uncertainty | Single-step only; $O(p^2)$ or $O(p)$ diagonal approx |

---

## 3. Dataset Comparison and Justified Selection

We evaluated four established offline decision-making dataset ecosystems against Colab T4 (16 GB VRAM) and CPU-reproducibility constraints:

| Dataset Ecosystem | Status & Maintenance | Environment Compatibility | Size & Download | Licensing | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Minari** (`Farama-Foundation/Minari`) | Actively maintained (official D4RL successor) | Modern `gymnasium` & `mujoco` | ~135 to 210 MB per task (`mujoco/hopper/medium-v0`, `mujoco/halfcheetah/medium-v0`) | MIT / Apache 2.0 (framework) | **Selected (Primary)** |
| **Legacy D4RL** | Unmaintained | Legacy `gym` + old `mujoco-py` (broken on modern Python/Colab) | ~200 MB per task | Apache 2.0 | Rejected (build/API friction) |
| **RL Unplugged** | Archived / older TFRecord format | `dm_control` / TFDS | Multi-GB | Apache 2.0 | Rejected (heavy I/O & TF dependency) |
| **Gymnasium DataCollector (Synthetic/Classic)** | Actively maintained | `gymnasium` (`CartPole-v1`, `LunarLander-v3`) | < 5 MB | MIT | **Selected (CI / CPU Smoke Tests)** |

### Justified Selection
1. **Primary Benchmark:** **Minari** datasets, specifically `mujoco/hopper/medium-v0` (1,327 episodes, 999,404 steps, ~139.6 MB) and `mujoco/halfcheetah/medium-v0` (1,000 episodes, 1,000,000 steps, ~210.2 MB).
   - **Why:** Medium-quality offline datasets contain mixed suboptimal and near-optimal trajectories, directly testing whether a model can stitch better behavior and avoid OOD failure rather than blindly cloning an expert. They also install cleanly via `pip install minari` and fit entirely in RAM on Colab T4.
2. **CPU / CI Verification Dataset:** A deterministic `CartPole-v1` offline dataset generated via `minari.DataCollector` (stored/reproduced via fixed seed) for unit tests, overfitting checks, and CI pipelines without MuJoCo overhead.
3. **Data Pipeline Standards:** Strict episode-level train/val/test split (no step-level leakage across episodes), per-feature training-split normalization (mean/std saved in scaler state), and pinned dataset version IDs.

---

## 4. Identified Research Gaps

1. **Sequence Token Bloat:** Decision Transformer's $(\hat{R}_t, s_t, a_t)$ interleaving triples sequence length ($3K$), inflating attention FLOPs by $9\times$ and memory by $3\times$-$9\times$.
2. **Lack of Advantage/Value Grounding in Sequence Models:** Pure return-conditioned behavioral cloning treats all transitions matching a target return equally, failing to upweight locally high-advantage decisions.
3. **Uniform Compute per Step:** Standard Transformers spend identical FLOPs on trivial steady-state steps and critical high-risk transitions.
4. **No Native Epistemic Uncertainty:** Deterministic action heads cannot signal when a state is OOD or when the model should defer/fall back.

---

## 5. Proposed Architecture: `CADE-Net` (Calibrated Adaptive Decision Engine)

`CADE-Net` is a compact, causal decision architecture designed to achieve higher decision return and calibrated uncertainty per FLOP than Decision Transformer and Markovian baselines.

### Distinguishing Established vs. Proposed Contributions
- **Established Components Adopted:**
  1. Gated Residual Feature Selection (from Temporal Fusion Transformer, Lim et al., 2021).
  2. Pre-LN Causal Transformer block with SwiGLU MLP and RMSNorm.
  3. Top-$k$ / threshold Mixture-of-Depths routing (from Raposo et al., 2024).
  4. Expectile value regression (from IQL, Kostrikov et al., 2022).
- **Proposed Contributions (To Be Validated via Ablations):**
  1. **Single-Token State-Return Fusion:** Replaces DT's $3K$ triplet sequence with $K$ fused tokens combining gated state features, return-to-go $\hat{R}_t$, and previous action $a_{t-1}$, cutting attention complexity by $9\times$.
  2. **Joint Latent-Dynamics + Expectile-Advantage Regularization:** Couples a causal sequence backbone with a next-latent-state predictor and an implicit expectile value head so the representation learns transition dynamics and weights policy updates by advantage.
  3. **Uncertainty-Aware Heteroscedastic Action Head + Adaptive Depth Routing:** Outputs both action mean/log-std (for continuous control) or Dirichlet evidence (for discrete control) and uses step uncertainty/routing scores to skip heavy Transformer blocks on routine steps.

---

## 6. Architecture & Information-Flow Diagram

```text
Inputs at step t: state s_t, return-to-go R_hat_t, prev action a_{t-1}
   │
   ▼
[1. Gated State-Return Fusion Encoder]  (Suppresses noisy state dims; fuses s_t, R_hat_t, a_{t-1})
   │  --> Compact token z_t in R^{d}  (Sequence length = K, NOT 3K)
   ▼
[2. Adaptive-Depth Causal Blocks (x L)]
   │  For each layer l:
   │    Router r_t = sigmoid(W_r h_t)
   │    If selected (top-k / r_t > thresh): h_t <- h_t + CausalAttn(RMSNorm(h_t)) + SwiGLU(RMSNorm(.))
   │    Else (skip path):                   h_t <- h_t  (residual bypass)
   ▼
[3. Final Latent Representation h_t in R^{d}]
   ├──► [Action Head]:   mu_theta(h_t), log_sigma_theta(h_t)  (or Dirichlet evidence alpha_t)
   ├──► [Dynamics Head]: h_hat_{t+1} = f_dyn(h_t, a_t)        (Latent next-state prediction)
   └──► [Value Head]:    V_theta(h_t), Q_theta(h_t, a_t)      (Expectile value & advantage weight)
```

---

## 7. Mathematical Formulation

Let trajectory $\tau = \{(s_t, a_t, r_t)\}_{t=1}^K$ with return-to-go $\hat{R}_t = \sum_{j=t}^K r_j$.

### 7.1 Gated State-Return Fusion
Given state $s_t \in \mathbb{R}^{d_s}$, previous action $a_{t-1} \in \mathbb{R}^{d_a}$, and $\hat{R}_t \in \mathbb{R}$:
$$g_t = \sigma(W_g [s_t; \hat{R}_t] + b_g), \quad \tilde{s}_t = g_t \odot \text{LayerNorm}(W_s s_t)$$
$$z_t = \text{SwiGLU}(\tilde{s}_t + W_R \hat{R}_t + W_a a_{t-1}) + e_t^{\text{pos}}$$

