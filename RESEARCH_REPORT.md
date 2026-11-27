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

---

## 4. Decision-Intelligence Capability Taxonomy

A rigorous decision model is not just a chatbot that outputs JSON. It must separate **fundamental (core)** capabilities required in every tier from **specialized (variant)** capabilities introduced at larger budgets.

### Fundamental Capabilities (Required in All Tiers)
1. **Multi-Option Evaluation:** Scoring $K$ discrete candidates simultaneously in context without order bias.
2. **Constraint Satisfaction:** Checking hard boolean/numeric/policy rules before ranking options.
3. **Uncertainty Estimation & Confidence Calibration:** Outputting probabilities $P(y \mid x)$ where predicted confidence matches empirical accuracy (low ECE and NLL).
4. **Action Selection & Abstention:** Choosing an action, tool, or explicit `ABSTAIN / ESCALATE` when evidence is insufficient.
5. **Consistency Across Repeated Decisions:** Invariance to benign prompt/option reordering and deterministic repeatability.

### Specialized Capabilities (Scaled in Medium / Advanced Tiers)
6. **Context-Aware & Risk-Sensitive Tradeoffs:** Expected value, downside risk, and cost-benefit weighting under partial observability.
7. **Prioritization & Triage:** Jointly ranking competing tasks under resource/time budgets.
8. **Multi-Step Planning & Strategic Reasoning:** Lookahead state tracking, dependency resolution, and counterfactual evaluation.
9. **Feedback Adaptation:** Incorporating environment errors, user corrections, or reward signals across turns.

---

## 5. Benchmarking & Evaluation Strategy

Claims of "outperforming frontier models" are invalid unless scoped to **specific decision tasks, controlled latency/cost budgets, and calibrated probability metrics**. Every model must be evaluated along four axes:

| Axis | Primary Benchmarks | Core Metrics | What It Proves |
| :--- | :--- | :--- | :--- |
| **1. Typed Decision Quality & Calibration** | Decision Index, DecisionBench, ClaimBench | Chance-corrected Accuracy, **ECE**, **Brier Score**, **NLL** | Raw choice accuracy and whether confidence scores are trustworthy for gating/risk |
| **2. Planning & Constraint Satisfaction** | PlanBench, TravelPlanner, IFEval | Plan Validity Rate, Hard/Soft Constraint Pass Rate | Whether the model tracks state and obeys rules instead of hallucinating plans |
| **3. Tool & Agentic Action Selection** | BFCL (single/multi-turn), $\tau$-bench | AST/Execution Accuracy, Policy Compliance, Error Recovery | Reliability in real API and policy-constrained workflows |
| **4. Operational Efficiency (Pareto)** | Custom harness (vLLM / llama.cpp) | Median Latency (ms), Peak VRAM (GB), Cost per 1M decisions, Accuracy/FLOP | Whether the model wins on decision quality per parameter and per unit compute |

**Statistical Evidence Standard:** Report 95% bootstrap confidence intervals, option-order permutation variance (consistency rate), and Pareto frontier plots (Accuracy vs. Latency and ECE vs. Parameter Count) against baselines (`pplx-decider-flash`, `ModernBERT-large`, `Qwen3-4B`, and frontier API references).

---

## 6. Candidate Pretrained Backbones Shortlist

| Tier | Candidate Backbone | Why Shortlisted | License | Risk / Tradeoff |
| :--- | :--- | :--- | :--- | :--- |
| **Ultra-Small (Edge)** | `answerdotai/ModernBERT-base` (139M) & `-large` (395M) | 8,192 context, FlashAttention-2, native bidirectional attention for single-pass scoring | Apache 2.0 | No generative System 2 fallback |
| **Ultra-Small (Generative)** | `Qwen/Qwen3-0.6B` & `HuggingFaceTB/SmolLM2-360M` / `1.7B` | Apache 2.0; Qwen3-0.6B has 32K context and unified tokenizer with larger tiers | Apache 2.0 | SmolLM2 capped at 8K context |
| **Small (Core Workhorse)** | `Qwen/Qwen3-1.7B` & `Qwen/Qwen3-4B` | Apache 2.0; Qwen3-4B punches far above its weight in logic/instruction following; dual thinking mode | Apache 2.0 | Needs non-causal readout adaptation + calibration |
| **Small (Alternative)** | `microsoft/Phi-4-mini-instruct` (~3.8B) | MIT license; 128K context; dense synthetic reasoning capability | MIT | Different tokenizer family from Qwen3 |
| **Medium / Advanced** | `Qwen/Qwen3-8B` (and `14B` if needed) | Apache 2.0; 128K context; strong STEM/planning reasoning | Apache 2.0 | Higher VRAM (~16 GB BF16 for 8B) |

**Recommendation:** Standardize the entire family on the **Qwen3 tokenizer and architecture** (`0.6B`, `1.7B`, `4B`, `8B`), optionally paired with a `ModernBERT-base/large` ultra-fast encoder router. Sharing one tokenizer and architecture across tiers cuts engineering overhead and enables clean teacher-student logit distillation.

---

## 7. Proposed Training & Experimentation Pipeline

1. **Stage 1 — Data Curation & Decontamination:**
   - Assemble multi-domain decision triples: `(state, typed_questions, options/rubric, ground_truth, difficulty_tag)`.
   - Mix Decision Index/Bench public splits, synthetic constraint-satisfaction problems, BFCL/tool-selection traces, and hard negative/irrelevant-option cases. Strictly deduplicate and decontaminate against all eval sets.
2. **Stage 2 — Architectural Adaptation (System 1 Readout):**
   - Attach a lightweight linear/MLP decision readout head (`readout.safetensors` style) over marker tokens placed after each question's options.
   - Enable **non-causal attention** over the state + joint questions so options and questions attend bidirectionally in one forward pass.
3. **Stage 3 — Supervised Fine-Tuning & Logit Distillation:**
   - Distill soft probability distributions (KL divergence) from a strong teacher (e.g., 27B–32B teacher or frontier ensemble) alongside cross-entropy on ground-truth choices, preserving uncertainty on ambiguous cases.
4. **Stage 4 — RL & Calibration (System 2 + Risk):**
   - For multi-step/planning variants, apply **GRPO with length-calibrated and format-verifiable rewards** (preserving policy entropy and penalizing infinite loops).
   - Fit **temperature scaling** on a held-out calibration split to minimize ECE and NLL.
5. **Stage 5 — Checkpoint Souping & Quantization:**
   - Average weights (model souping) across domain-specialized checkpoints; validate INT4/FP8/GGUF quantization against ECE and accuracy degradation.

---

## 8. Compute & Dataset Requirements Estimate

*(Estimates based on standard QLoRA/full-BF16 fine-tuning scaling for 0.6B–8B dense models; exact throughput depends on sequence length and batching.)*

- **Dataset Scale:**
  - **SFT + Distillation Core:** 200K–500K high-quality, decontaminated decision examples (covering `noul`, `choice`, `score`, `locate`, and tool-routing) with teacher soft-labels.
  - **RL / GRPO Planning Split:** 20K–50K verifiable constraint-satisfaction and multi-step planning prompts.
  - **Calibration Split:** 5K–10K held-out stratified examples for temperature fitting.
- **Compute Budget (Prototyping to v1):**
  - **0.6B / 1.7B Tiers:** Trainable on 1–4× H100/A100 (80GB) GPUs in hours to ~1 day per run.
  - **4B Tier:** 4–8× H100 (80GB) for 1–3 days per full SFT + distillation + GRPO cycle.
  - **8B Tier:** 8× H100 (80GB) for 2–5 days.
  - **LoRA/QLoRA Prototyping:** Single 24GB–48GB GPU (e.g., RTX 4090 / A6000 / L40S) is sufficient to validate readout-head mechanics and calibration on 0.6B–4B before full-parameter runs.

---

## 9. Initial Model Specification: `Decision-1` Family

To balance speed, accuracy, and deployment range, the family should share the **Qwen3 Apache 2.0** backbone and a unified **Dual-Mode Decision Interface**:

| Variant | Target Tier | Backbone | Mode | Target VRAM (INT4 / BF16) | Primary Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Decision-1-Nano** | Ultra-Small / Edge | `Qwen3-0.6B` (or `ModernBERT-base` 139M) | System 1 (Single-pass readout) | ~0.5 GB / ~1.2 GB | On-device routing, guardrails, binary/choice triage |
| **Decision-1-Small** | Small (Flagship v1) | `Qwen3-1.7B` | System 1 + optional short CoT | ~1.2 GB / ~3.5 GB | High-throughput API/agent action selection & scoring |
| **Decision-1-Core** | Medium | `Qwen3-4B` | Hybrid System 1 → System 2 (entropy-gated) | ~2.5 GB / ~8 GB | Complex constraint satisfaction, risk scoring, multi-turn tools |
| **Decision-1-Pro** | Advanced | `Qwen3-8B` | Adaptive Think-Budget + Readout | ~5 GB / ~16 GB | Multi-step planning, strategic tradeoffs, high-stakes verification |

**Recommended First Build:** Start with **`Decision-1-Small` (`Qwen3-1.7B` + non-causal readout head + temperature calibration)**. It is small enough for rapid iteration on 1–4 GPUs, shares the exact tokenizer/architecture of the 0.6B/4B/8B tiers, and directly tests whether a 1.7B non-autoregressive decision model can match or beat 4B–7B autoregressive baselines on DecisionBench and BFCL.

---

## 10. Staged Experimental Roadmap

### Phase 0: Evaluation Harness & Baselines (Weeks 1–2)
- Build the unified evaluation harness measuring Accuracy, ECE, NLL, Latency, and Option-Order Consistency across DecisionBench, BFCL, IFEval, and PlanBench subsets.
- Benchmark off-the-shelf baselines (`ModernBERT-large`, `Qwen3-1.7B`, `Qwen3-4B`, `pplx-decider-flash`) to establish hard Pareto targets.

### Phase 1: Single-Pass Readout Prototype on 1.7B (Weeks 3–5)
- Implement the joint multi-question formatter, marker-token readout head, and non-causal attention mask on `Qwen3-1.7B`.
- Run LoRA/full-SFT + teacher logit distillation + temperature scaling.
- **Gate:** Must beat `Qwen3-1.7B` (autoregressive JSON) on both Accuracy and ECE at ≥3× lower latency before scaling.

### Phase 2: Hybrid System 1 / System 2 Escalation (Weeks 6–8)
- Add entropy-gated escalation: when `Decision-1-Small/Core` outputs high-entropy/uncertain probabilities, trigger bounded CoT reasoning (trained with length-calibrated GRPO) before final readout.
- **Gate:** Measurable gain on PlanBench / TravelPlanner / hard constraint tasks without degrading average System 1 latency by >20%.

### Phase 3: Family Scaling & Edge Packaging (Weeks 9–12)
- Train `Decision-1-Nano` (0.6B) via distillation from `Decision-1-Core` (4B) and scale up to `Decision-1-Pro` (8B).
- Run checkpoint souping, INT4/FP8/GGUF quantization audits, and publish weights, evaluation scripts, and calibration benchmarks.

---

## 11. Colab T4 (16 GB VRAM) Execution & Open-Dataset Plan

To train and validate the first models directly on **Google Colab T4 (16 GB VRAM, Turing `sm_75`)**, the pipeline must respect T4 hardware limits and use 100% open-access Hugging Face datasets.

### 11.1 T4 Hardware Constraints & Required Settings
Turing (`sm_75`) lacks native `BF16` tensor cores and `FlashAttention-2`. Training configs on T4 must use:
- **Precision:** `FP16` compute (`fp16=True`, `bnb_4bit_compute_dtype=torch.float16`) with `sdpa` or `eager` attention.
- **Memory Optimization:** `gradient_checkpointing=True`, `per_device_train_batch_size=1` (or `2`), `gradient_accumulation_steps=8`, and `paged_adamw_8bit` optimizer.
- **Model Fit on T4 (16 GB):**
  - `ModernBERT-base` (139M) / `ModernBERT-large` (395M): Fits in FP16 (< 6 GB VRAM) for fast single-pass classification/routing baselines.
  - `Qwen3-0.6B` (`Decision-1-Nano`): Fits in full LoRA or full fine-tuning (~1.2–1.8 GB base + activations) up to 4K context.
  - `Qwen3-1.7B` (`Decision-1-Small`): Fits via **4-bit NF4 QLoRA** (~1.0–1.5 GB base weights) with `max_seq_length` capped at **1024–2048 tokens** (using Unsloth or `transformers` + `peft` + `bitsandbytes`).
  - *Out of scope for T4:* Full-parameter training of `1.7B` in FP16 or `4B`/`8B` models without heavy sequence truncation.

### 11.2 Open-Access Hugging Face Datasets (`load_dataset`)
All training and evaluation data can be pulled directly via `datasets.load_dataset` with zero paid API generation:

| Capability | Hugging Face Dataset / Collection | Role in Pipeline |
| :--- | :--- | :--- |
| **Typed Decisions & Jev-Style Tasks** | `davanstrien/jev-style-decision-models-open-data` (Collection), `akhilaaa3/decision-bench` | Core `noul`, `choice`, and `score` training/eval pairs |
| **Evaluation & Leaderboards** | `decisionbench/code`, `multimodalart/decision-index-leaderboard` | Standardized scoring, step-skill tagging, and reference baselines |
| **Tool & Action Selection** | `Salesforce/xlam-function-calling-60k`, `Team-ACE/ToolACE` | Verifiable API selection, parameter mapping, and multi-step orchestration |
| **Intent Routing (Tool vs. Direct)** | `glaiveai/glaive-function-calling-v2` | Teaching abstention/routing when no external tool is needed |

### 11.3 T4 Training Recipe (Recommended First Colab Run)
1. **Run 1 — Fast Baseline (`ModernBERT-base`, 139M):** Fine-tune in FP16 on a 20K–50K subset of `akhilaaa3/decision-bench` + `glaive-function-calling-v2` (takes ~30–60 mins on T4) to establish a sub-10ms latency/accuracy baseline.
2. **Run 2 — `Decision-1-Nano` (`Qwen3-0.6B`) Readout Prototype:** Train with LoRA + non-causal readout head + temperature scaling on 50K–100K mixed decision + xLAM-60k examples (`max_seq_length=2048`).
3. **Run 3 — `Decision-1-Small` (`Qwen3-1.7B`, 4-bit QLoRA):** Train with `load_in_4bit=True`, `max_seq_length=1024–2048`, `gradient_checkpointing=True`, and post-hoc temperature calibration on a 5K held-out split.

