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
