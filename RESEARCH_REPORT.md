# Compact, High-Performance Decision Models: Technical Research & Architecture Specification

**Objective:** Design a family of lightweight, high-accuracy decision-oriented language models that maximize decision quality per parameter, per token, and per unit of inference compute.

---

## 1. Literature & Competitive Landscape Review

The open-weight ecosystem splits into three distinct paradigms that are often conflated: **non-autoregressive typed decision models**, **agentic action-selection models**, and **general-purpose reasoning models**.

### 1.1 Non-Autoregressive Typed Decision Models (The Perplexity Paradigm)
Perplexity AI's `pplx-decider` series (`pplx-decider-v1.2`, `pplx-decider-v1.3`, `pplx-decider-flash-v1.2`, `pplx-decider-flash-v1.3`) represents the clearest reference architecture for dedicated decision models:
- **Core Mechanism:** Instead of streaming text tokens through a full-vocabulary `lm_head` and parsing JSON, the model takes a structured or unstructured `state` (text, JSON, or images up to ~1.6 MP) alongside a set of typed questions and outputs **calibrated probabilities** in a single forward pass.
- **Architectural Specifics:** Built on Qwen backbones (~26B/27B for `pplx-decider`, ~4B–5B for `pplx-decider-flash`). They replace causal generation with a specialized readout head (`readout.safetensors`, e.g., `[255, 5120]` in BF16), a **joint request format** that evaluates multiple questions simultaneously via marker tokens, **non-causal attention** in full-attention layers, and a saved **calibration temperature** applied to logits before normalization.
- **Supported Primitives:** `noul` (binary probability), `choice` (multi-class selection), `score` (rubric-based expected score), and `locate` (verbatim span extraction with character offsets and confidence).
- **Training & Post-Training:** Fine-tuned on decontaminated Decision Index splits for classification, routing, sentiment scoring, and retrieval verification, combined with checkpoint souping (weight averaging) for cross-domain stability.
- **Strengths & Limits:** Eliminates decoding latency and schema-parsing failures. However, single-pass classifiers cannot perform multi-step symbolic planning or open-ended chain-of-thought when a decision requires multi-hop deduction. `pplx-decider` (27B) also requires ~49 GiB VRAM in BF16, while `pplx-decider-flash` (4B–5B) trades world knowledge for routing/retrieval speed.

### 1.2 Agentic Action-Selection & Routing Models
- **LLM Routers:** `katanemo/Arch-Router-1.5B` (1.5B, domain/action preference alignment) and `routellm` (BERT, matrix factorization, or causal routers for cost-quality routing) focus on single-step dispatch. Encoder routers like `ModernBERT` (139M base / 395M large, 8,192 context, FlashAttention-2) and `DeBERTa-v3` (184M base / 435M large, 512 context) achieve millisecond-level routing at minimal cost.
- **Large Action Models (LAMs):** `Salesforce/xLAM` (1B–8B+ and MoE), `MadeAgents/Hammer2.1` (0.5B, 1.5B, 3B, 7B on Qwen-Coder using function masking), and `Team-ACE/ToolACE` (e.g., 8B on Llama-3.1) translate state and intent into executable API calls and detect irrelevant tools. They are autoregressive tool callers rather than calibrated probability estimators.

### 1.3 Small Reasoning Models & Test-Time Compute
- **Distilled & RL-Tuned Reasoners:** `DeepSeek-R1-Distill-Qwen-1.5B` and `Qwen3` dense models (0.6B, 1.7B, 4B, 8B) show that small models can solve multi-step logic and math when trained via SFT on teacher traces followed by Group Relative Policy Optimization (GRPO).
- **Known Failure Modes in Small Reasoners:** Standard GRPO on 1.5B–4B models suffers from **entropy collapse** (hurting `Pass@k` exploration), **overthinking loops** (excessive token generation), and **uncalibrated confidence**. Recent work addresses this via signal-calibrated on-policy distillation, negative-trace utilization (e.g., REDI-style objectives), and adaptive length penalties.
- **Adaptive Compute:** Mixture-of-Depths (MoD), early-exit heads, and recurrent-depth (looped) transformers allow a small parameter footprint to allocate extra compute only on hard tokens or hard decisions.

---

## 2. Catalog of Relevant Open-Weight Models & Repositories

| Model / Family | Hugging Face / Source | Params | Architecture / Type | License | Key Strength | Primary Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **pplx-decider-v1.3** | `perplexity-ai/pplx-decider-v1.3` | ~26B–27B | Non-causal Qwen + readout head | Open-weight (gated; Apache 2.0 on select releases) | Calibrated single-pass `noul`/`choice`/`score`/`locate` | ~49 GiB VRAM (BF16); no multi-step CoT |
| **pplx-decider-flash-v1.3** | `perplexity-ai/pplx-decider-flash-v1.3` | ~4B–5B | Non-causal Qwen + readout head | Open-weight (gated) | Fast routing/retrieval; joint multi-question pass | Lower world knowledge than 27B |
| **ModernBERT** | `answerdotai/ModernBERT-base`, `-large` | 139M / 395M | Bidirectional encoder (RoPE, FA-2) | Apache 2.0 | 8,192 context; 2–4× faster than legacy BERT | Classification/scoring only; no generation |
| **DeBERTa-v3** | `microsoft/deberta-v3-base`, `-large` | 184M / 435M | Disentangled-attention encoder | MIT | Strong short-text NLI and nuance | 512-token limit; slower than ModernBERT |
| **Arch-Router-1.5B** | `katanemo/Arch-Router-1.5B` | 1.5B | Causal router | Open-weight | Preference-aligned domain/action routing | Narrowly scoped to LLM routing |
| **Hammer2.1** | `MadeAgents/Hammer2.1-0.5b`..`7b` | 0.5B–7B | Causal Qwen-Coder fine-tune | Apache 2.0 | Function masking; irrelevance detection | Autoregressive JSON overhead |
| **xLAM / ToolACE** | `Salesforce/xLAM`, `Team-ACE/ToolACE-8B` | 1B–8B+ | Causal LAM / tool-use | Varied / Open | Multi-turn API synthesis & execution | Uncalibrated probabilities |
| **DeepSeek-R1-Distill-Qwen** | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | 1.5B / 7B | Causal CoT reasoner | MIT | Strong distilled math/logic CoT | Verbose; prone to overthinking loops |
| **Qwen3 (Dense)** | `Qwen/Qwen3-0.6B`, `1.7B`, `4B`, `8B` | 0.6B–8B | Causal dual-mode (Thinking/Non-Thinking) | Apache 2.0 | Native reasoning toggle; 32K–128K context | Needs decision-head & calibration tuning |
| **SmolLM2** | `HuggingFaceTB/SmolLM2-135M`, `360M`, `1.7B` | 135M–1.7B | Causal decoder (8K context) | Apache 2.0 | Ultra-compact; overtrained on up to 11T tokens | 8K context cap; limited deep reasoning |
| **Phi-4-mini** | `microsoft/Phi-4-mini-instruct` | ~3.8B | Causal decoder (128K context) | MIT | High logic density via synthetic data | Higher latency than single-pass heads |
| **Gemma 3** | `google/gemma-3-1b-it`, `4b-it`, `12b-it` | 1B–27B | Multimodal decoder (32K–128K) | Gemma Terms | Native vision-text; sliding window attention | Custom license terms (not Apache/MIT) |
| **Llama 3.2** | `meta-llama/Llama-3.2-1B`, `3B` | 1B / 3B | Causal decoder (128K) | Llama 3.2 Community | Edge-optimized multilingual baseline | Custom license; weaker native CoT than Qwen3 |

---

## 3. Architecture & Training Methodology Comparison

| Approach | How It Works | Latency / Cost | Accuracy Ceiling | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **A. Non-Autoregressive Readout Head** (like `pplx-decider`) | Single forward pass over `state + questions`; non-causal attention + temperature-scaled classification head | **Lowest** (1 forward pass; $O(1)$ output steps) | High on bounded choice, scoring, routing, span extraction | Production routing, guardrails, triage, multi-criteria evaluation |
| **B. Dual-Mode Hybrid (System 1 + System 2)** | Fast non-causal readout head by default; escalates to short latent/CoT reasoning only when entropy/uncertainty exceeds threshold | **Low average**, adaptive tail | **Highest** per average FLOP | General-purpose decision model family (recommended) |
| **C. Autoregressive SFT + Constrained Decoding** | Standard causal LLM forced into JSON schema via grammar/FSM | Medium–High ($O(N)$ generated tokens) | Good for API args; brittle on calibrated probabilities | Tool/API parameter generation |
| **D. Training from Scratch** | Custom compact architecture trained on curated decision pretraining data | Very high upfront training cost | Lower world knowledge per parameter | Only justified if tokenizer/attention differs radically (not recommended for v1) |

**Key Finding:** Training from scratch is unjustified for v1. Pretrained backbones (especially Qwen3 and ModernBERT) already encode world knowledge, instruction semantics, and long-context attention. The highest leverage comes from **adapting a strong pretrained backbone** with:
1. **A specialized non-causal readout head + joint multi-question formatting** (for System 1 single-pass decisions).
2. **Uncertainty-gated escalation to bounded CoT / GRPO reasoning** (for System 2 multi-step decisions).
3. **Post-hoc and training-time temperature calibration** (for reliable probability outputs).

