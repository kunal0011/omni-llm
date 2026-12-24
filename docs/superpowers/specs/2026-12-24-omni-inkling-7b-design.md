# Omni-Inkling-7B Design Spec

**Date:** 2026-12-24
**Status:** Draft (Pending User Approval)
**Repository Target:** `kunal0011/omni-inkling-7b-base` & `kunal0011/omni-inkling-7b-instruct`
**License:** Apache 2.0

---

## 1. Intent & Why

Build and open-source a production-ready, benchmark-competitive **7.24B total-parameter** Inkling-style Looped Mixture-of-Experts (MoE) + Host-Offloaded Engram N-Gram LLM — **Omni-Inkling-7B** — with native **Tool Calling / MCP / Plugin / Skill** capabilities.

The core objective is **shipping a benchmark-competitive 7B+ Instruct model within a bounded Google Colab Ultra compute budget** (single A100-40GB/80GB or H100-80GB, 83.5 GB Host RAM) while remaining locally testable, inspectable, and deployable on an Apple M4 Pro (24 GB unified RAM).

To achieve both research fidelity and competitive benchmark quality without requiring weeks of multi-node compute, this design combines:
1. **Sparse Upcycling** from `Qwen/Qwen3-0.6B-Base` (Apache 2.0) into an **Inkling-2-Mini-style looped MoE backbone** (`6 prelude + 12×3 looped core + 6 coda = 48 logical layers`).
2. **Host-Offloaded Engram N-Gram Conditional Memory** (5.12B hashed 2-gram/3-gram parameters in CPU RAM with row-wise Adagrad and context-aware gated fusion on GPU).
3. **First-class Tool Calling, MCP (`inputSchema` / `tools/call`), Plugin, and Skill-Routing training** integrated directly into SFT, verifiable-reward GRPO, and release evaluation gates.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Model Scale:** ≥ 7B total parameters (`7.243B` exact: `2.123B` GPU + `5.120B` Host Engram) with `400–650M` active GPU parameters per forward pass (`537.73M` active 1×; `915.67M` effective active across 3× loops).
- **Single-GPU Trainability:** Genuine end-to-end training on a single Colab Ultra GPU (A100-40GB, A100-80GB, or H100-80GB) using `bf16`, gradient checkpointing, 8-bit AdamW (`bitsandbytes`), CPU row-wise Adagrad for Engram, and atomic Google Drive + HF Hub checkpoint resume across 24h sessions.
- **Native Tool / MCP / Plugin / Skill Competence:** Train and verify structured `<tool_call>` / `<tool_response>` generation, MCP namespaced schemas (`mcp__<server>__<tool>`), resource reads, skill-routing flows, and proper abstention when no tool applies.
- **Two Verified HF Releases:**
  - `kunal0011/omni-inkling-7b-base` (after Stage 1 CPT/upcycling).
  - `kunal0011/omni-inkling-7b-instruct` (after Stage 2 SFT + Stage 3a DPO + Stage 3b verifiable GRPO).
- **Deployability:** `AutoConfig` + `AutoModelForCausalLM` + `AutoTokenizer` (`trust_remote_code=True`), `safetensors`, Apache 2.0 `LICENSE`, complete Model Cards, native Apple M4 Pro MLX inference (4-bit backbone + `mmap` quantized Engram), and an explicit unrolled backbone-only GGUF export path for `llama.cpp` / Ollama.
- **Engineering Discipline:** Strict CPU-fast TDD (< 15s local pytest suite using tiny synthetic configs, zero multi-GB downloads in tests), code review per task, and zero hardcoded/persisted tokens anywhere in the repository or notebooks.

### Non-Goals
- Multi-node distributed training (cluster FSDP / DeepSpeed ZeRO-3 / pipeline parallelism).
- Pretraining from scratch at 50–150B+ tokens (kept only as an `--init-mode scratch` option for unit tests and ablations).
- Training at 1M-token context length on Colab (we train at `2048 → 4096` tokens with RoPE `theta = 1,000,000`, capable of longer inference extrapolation up to 32k).
- Modifying upstream `llama.cpp` C++ kernels to support custom host-offloaded Engram tables, paired sigmoid router bias, loop embeddings, or hybrid per-layer SWA (MLX is the exact local runtime; GGUF export is scoped explicitly as an optional experimental `1×` backbone-only structural export unless a custom `llama.cpp` fork is requested later).

### Anti-Goals (Failure Conditions)
- Any leaked, hardcoded, or persisted Hugging Face / Git token in notebooks, configs, logs, or git history.
- Step-0 loss spikes or NaN divergence during Sparse Upcycling into looped MoE + Engram.
- Exceeding A100-40GB VRAM (~36 GB safe ceiling) or Colab's 83.5 GB Host RAM.
- Untestable monolithic training scripts or tests that require live network access or multi-GB downloads.
- Shipping Base or Instruct checkpoints without passing automated release gates and recording the `1× vs 2× vs 3×` inference loop ablation.

---

## 3. Hardware & Compute Budget Constraints

### Target Environments
- **Pretraining & Post-Training GPU:** Google Colab Ultra — single **A100-40GB**, **A100-80GB**, or **H100-80GB**, `bf16`, **83.5 GB Host RAM**, up to **24h** continuous background execution per session, Google Drive + HF Hub atomic checkpointing.
- **Local Workstation:** Apple M4 Pro (16-core GPU, 24 GB unified RAM) — CPU/MPS unit tests (tiny synthetic configs), local MLX quantized inference, evaluation orchestration, and HF packaging.

### Token & Colab Compute-Unit (CU) Budget

| Stage | Objective | Target Tokens / Data | Est. Time (H100-80GB) | Est. Time (A100-80GB) | Est. Time (A100-40GB) | Est. Colab CU |
|---|---|---|---|---|---|---|
| **Stage 1 (CPT / Upcycle)** | Specialize 16 MoE experts, ramp `1× → 2× → 3×` loops, populate 5.12B Engram | **~5.0B tokens** (`2048` → `4096`) | ~18–24h | ~48–60h | ~65–80h | ~250–350 CU |
| **Stage 2 (SFT)** | ChatML formatting, instruction following, Tool/MCP/Skill supervision | **~200M tokens** (~200k–250k examples) | ~2–3h | ~5h | ~7h | ~30–50 CU |
| **Stage 3a (DPO)** | Preference alignment (margin-filtered pairs) | ~25–30k pairs | ~1–2h | ~3h | ~4h | ~15–30 CU |
| **Stage 3b (GRPO)** | Verifiable math + tool/MCP schema reward | ~10–15k prompts | ~2–4h | ~5–8h | ~8–11h | ~35–60 CU |
| **Total End-to-End** | **Base + Instruct release** | **~5.2B tokens + RL** | **~1.5–2 days** | **~2.5–3.5 days** | **~3.5–4.5 days** | **~350–500 CU** |

### Throughput Gate & Fallback Ladder (Settled Default)
Before launching the full Stage 1 run, run a **10-minute throughput smoke benchmark** on the allocated GPU (`seq=2048`, `3×` loop) to measure real tokens/sec. If projected total CU would exceed the target `350–500 CU` envelope, apply cuts in this order:
1. Run Stage 3b GRPO rollouts at `num_loops = 2` (or reduce group size `G` from `8` to `4`) and/or reduce Stage 3b prompt count from `15k` to `8k`.
2. Shorten the Stage 1 `3×` loop curriculum tail (e.g., `20% 1× / 40% 2× / 40% 3×`).
3. Reduce Stage 1 CPT token budget from `5.0B` to `3.0B` (preserving the 50/30/20 data mix).
4. Add fused/grouped-GEMM MoE dispatch (`torch.compile` or Triton kernel) before reducing Engram table size.

---

## 4. Approaches Considered

| Approach | Description | Trade-offs | Decision |
|---|---|---|---|
| **Approach A (Selected)** | Sparse-Upcycle `Qwen/Qwen3-0.6B-Base` (Apache 2.0, 28 layers, `d_model=1024`, GQA 16Q/8KV, QK-Norm, 36T-token prior) → **7.243B** Looped MoE (`2.123B` GPU) + Host Engram (`5.120B` CPU) | Strongest reasoning, math, multilingual, and native tool-token prior per CU; exact top-2 FFN width match (`2×1536 = 3072`). Requires careful step-0 upcycling & layer mapping. | **Selected** |
| **Approach B** | Sparse-Upcycle `HuggingFaceTB/SmolLM2-360M` (Apache 2.0, 49k vocab, `d_model=960`) → ~7.1B Looped MoE + Host Engram | ~20–25% higher tokens/sec on A100-40GB from smaller vocab and ~420M active/pass, *but* weaker math/reasoning prior (4T tokens, no QK-Norm), needing ~2× more CPT tokens. | Rejected |
| **Approach C** | Pure from-scratch 7.24B Looped MoE + Host Engram | Maximum research purity with zero upstream weights, *but* reaching competitive MMLU/GSM8K/chat requires 50–100B+ tokens (~10–20 days on H100), exceeding a bounded Colab budget. | Rejected *(flag `--init-mode scratch` kept for tests & ablations)* |
| **Ruled Out** | Upcycling `Qwen3-1.7B` or `SmolLM2-1.7B` | Top-2 active params jump to ~1.4–1.7B/pass, breaking the 400–650M active/pass target and A100-40GB VRAM budget. | Ruled out |

---

## 5. Model Architecture & Exact Parameter / Memory Specification

### 5.1 Backbone Layout (`OmniInklingForCausalLM`)
Inkling-2-Mini-style physical-to-logical unrolling:
- **Physical decoder layers:** `24` (`6` prelude `[0..5]` + `12` looped core `[6..17]` + `6` coda `[18..23]`).
- **Logical depth (at `num_loops = 3`):** `6 + (3 × 12) + 6 = 48` logical transformer steps.
- **Hidden dimension (`d_model`):** `1024`.
- **Vocabulary (`vocab_size`):** `151,936` (tied `embed_tokens` and `lm_head`; Qwen3 tokenizer, Apache 2.0, includes native `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>` tokens).
- **Normalization:** `RMSNorm` (`eps = 1e-6`).
- **Max position embeddings:** `32,768` (trained at `2048` → `4096`; RoPE `theta = 1,000,000`).

### 5.2 Hybrid Local + Global Attention
- **Grouped-Query Attention (GQA):** `16` query heads, `8` KV heads, `head_dim = 128` (`q_dim = 2048`, `kv_dim = 1024`), no biases on `q_proj`, `k_proj`, `v_proj`, `o_proj`.
- **QK-Norm:** Per-head `RMSNorm` (`size = 128`) applied to `Q` and `K` prior to RoPE (inherited directly from Qwen3-0.6B-Base for stability across repeated loops).
- **Hybrid Pattern:**
  - **Global Attention:** Physical layers `3, 7, 11, 15, 19, 23` (`layer_idx % 4 == 3`).
  - **Local Sliding-Window Attention (`window_size = 1024`):** Remaining `18` physical layers.
- **Attention Backend:** `torch.nn.functional.scaled_dot_product_attention` (FlashAttention path on A100/H100 `bf16` when mask allows, causal/sliding-window mask fallback on CPU/MPS).
- **KV Cache Indexing:** During autoregressive inference, KV caches are indexed by **logical layer index** `0 .. (n_prelude + num_loops * n_core + n_coda - 1)` (`0..47` at `3×`), so loop passes never overwrite one another's keys/values.

### 5.3 Looped Core Mechanics
- **Loop Embeddings:** Learned `loop_embed` tensor of shape `[max_loops, d_model]` (`[3, 1024]`, zero-initialized), added to the hidden state entering the core block on each loop pass `k ∈ {0, 1, 2}`.
- **Loop Residual Gates:** Per-loop, per-core-layer learned scalar gate `g[k, i] = tanh(loop_gate[k, i])`:
  - Initialized so `k = 0` starts near identity (`tanh(atanh(0.999)) ≈ 1.0`, or exact `1.0` bypass parameter) and `k = 1, 2` start at `0.0` (ensuring loop passes `2` and `3` initially act as exact identity residuals and smoothly ramp in without disturbing the pretrained prior).
- **Optional Early-Exit Gate:** Linear head `exit_gate` (`[max_loops, d_model]` → scalar sigmoid probability, disabled during training `enable_early_exit=False` and configurable at inference via `early_exit_threshold: float | None` and `num_loops: int in {1, 2, 3}`).

### 5.4 Sparse Mixture-of-Experts (All 24 Physical Layers)
- **Experts:** `16` fine-grained SwiGLU experts (`gate_proj`, `up_proj`, `down_proj`), each with `d_exp = 1536`, organized as **two balanced groups** (`Group A: experts 0..7`, `Group B: experts 8..15`).
- **Routing (Paired Group Top-1+1, `top_k = 2`):** Each token selects `top-1` expert from `Group A` and `top-1` expert from `Group B` (`2 × 1536 = 3072`, matching `Qwen3-0.6B-Base`'s dense `intermediate_size` exactly). Using paired group routing guarantees **exact 100% dense-MLP equivalence at upcycling step 0** (unlike flat top-2 routing, where `46.7%` of tokens would pick two experts from the same half and drop the other half!).
- **Weighting:** Each selected expert receives exact base weight `1.0` plus a zero-initialized learnable delta: `p_a, p_b = softmax([logit_a, logit_b])`, `w_a = 1.0 + gate_scale * (2 * p_a - 1)`, `w_b = 1.0 + gate_scale * (2 * p_b - 1)`, with scalar `gate_scale` initialized to `0.0`. At step 0, `w_a = w_b = 1.0` exactly (`down_proj` is **not** multiplied by `2.0`), while training smoothly learns token-dependent weighting across groups.
  - *Builder decision:* Default to `routing_mode = "paired"`; retain optional `routing_mode = "global"` flag for ablations.
- **Load Balancing (DeepSeek-V3 Auxiliary-Loss-Free):**
  - Non-differentiable bias buffer `expert_bias`:
    - Shape `[max_loops, 16]` for looped core layers (`6..17`), so load balance is tracked independently per loop pass.
    - Shape `[1, 16]` for prelude (`0..5`) and coda (`18..23`).
  - Updated after each optimizer step (or micro-batch accumulation window) independently within Group A (`0..7`) and Group B (`8..15`) using sign-based error rule: `bias += gamma * sign(target_load - actual_load)`, `gamma = 1e-3`, `target_load = 1/8` per group.
  - Routing selection uses `sigmoid(logits) + expert_bias`.
- **Router Z-Loss:** Auxiliary stability loss `z_loss = coef * mean(logsumexp(logits, dim=-1)^2)` with `coef = 1e-4`.

### 5.5 Host-Offloaded Engram N-Gram Conditional Memory
- **Injection Sites:** Early prelude layers `1` and `5` (offloading local static lexical/entity pattern recall before the looped reasoning core).
- **Canonical Token Mapping:** Precomputed `canonical_id` buffer of shape `[151936]` (`int32`) normalizing tokens via NFKC + lowercase + whitespace collapse so equivalent token variants (e.g., `" Apple"` and `"apple"`) map to the same canonical N-gram key. Saved inside the checkpoint config/artifact.
- **Multi-Head Hashed Prime Tables:**
  - Per injection layer: **2-gram × 4 hash heads** + **3-gram × 4 hash heads** = `8` tables/layer (`16` tables total).
  - Table row counts: `16` distinct prime numbers starting at `2,500,009` (`2500009, 2500027, 2500049, 2500051, ..., 2500187, 2500213`).
  - Embedding dimension per head: `d_mem = 128` (`8 × 128 = 1024 = d_model` concatenated).
  - **Training Precision (`fp32` Master Weights on CPU):** During training, Engram master tables are stored in Host CPU RAM as **`fp32` (`20.48 GB`)** to prevent Adagrad's small updates from silently rounding to zero in `bf16` (7-bit mantissa). Only the gathered active rows are cast to `bf16` for H2D transfer. Release/inference checkpoints export `engram_tables.safetensors` strictly in **`bf16` (`10.24 GB`)**; training-resume checkpoints additionally save `engram_master_fp32.pt` (optional `--engram-master-dtype bf16_sr` flag supported for disk-constrained runs with stochastic rounding).
  - Storage (inference/release): `bf16` (`10.24 GB` total across `5.120B` parameters), initialized with small normal noise (`std = 1e-3`) or optional corpus-frequency init.
- **Deterministic Multi-Head Hash:** Multiplicative XOR rolling hash over canonicalized `[t-1, t]` (2-gram) and `[t-2, t-1, t]` (3-gram) using distinct odd 64-bit prime multipliers per head, modulo that table's prime bucket count (handling sequence boundaries with BOS/PAD canonical ID).
- **Host-GPU Transfer & Sparse Autograd (`HostOffloadedEmbeddingFn`):**
  - Custom `torch.autograd.Function` keeping tables on CPU.
  - Forward: deduplicates indices via `unique(return_inverse=True)`, gathers unique rows on CPU, copies via pinned-memory non-blocking H2D transfer (`cuda`) or direct slice (`cpu`/`mps`), scatters back on device.
  - Backward: transfers gradients for unique active rows back to CPU (`D2H`) and applies **Row-Wise Adagrad** (one `fp32` scalar sum-of-squares accumulator per table row = **`0.160 GB`** Host RAM total vs. `40+ GB` for full `fp32` CPU Adam!).
- **GPU Context-Aware Gated Fusion (per injection layer):**
  - `k = W_K(e_t)`, `v = W_V(e_t)` (`1024 → 1024`, bias-free).
  - Gate scalar: `alpha_t = sigmoid(dot(RMSNorm(h_t), RMSNorm(k)) / sqrt(d_model))`.
  - Short causal mixing: `u_t = alpha_t * v`, `out = SiLU(DepthwiseConv1d(k=4, groups=1024, causal_left_pad)(u_t)) + u_t`.
  - Residual injection: `h_t = h_t + beta * out`, where `beta` is a learnable scalar initialized to `0.0` so step-0 Engram contribution is strictly zero.

### 5.6 Exact Verified Parameter Count

| Component | Parameter Count | Location |
|---|---|---|
| Embeddings (tied `embed_tokens` / `lm_head`) | `155.58 M` | GPU |
| Attention (24 layers, GQA 16/8 + QK-Norm) | `151.00 M` | GPU |
| Sparse MoE (24 layers × 16 experts, `d_exp=1536`) | `1,812.33 M` | GPU |
| Engram GPU Fusion (`W_K`, `W_V`, causal Conv1d, norms × 2L) | `4.21 M` | GPU |
| Loop embeddings, residual gates & exit head | `0.0062 M` | GPU |
| **GPU Total Parameters** | **`2.123 B`** | GPU |
| **GPU Active Parameters (1× pass)** | **`537.73 M`** | GPU |
| **GPU Effective Active Parameters (3× loop)** | **`915.67 M`** | GPU |
| Host Engram N-Gram Tables (16 prime tables × 128d) | `5.120 B` | Host CPU RAM |
| **GRAND TOTAL PARAMETERS** | **`7.243 B`** | **GPU + Host** |

### 5.7 Exact Memory Budget

| Resource | Breakdown | Total | Target Ceiling |
|---|---|---|---|
| **GPU VRAM (Training, `seq=2048, mbs=4, 3×`)** | `4.25 GB` bf16 weights + `4.25 GB` bf16 grads + `4.25 GB` 8-bit AdamW (`bitsandbytes`) + `~10–14 GB` checkpointed activations | **`23–27 GB`** | 40 GB (A100-40GB) / 80 GB (A100/H100) |
| **Host CPU RAM (Training)** | `20.48 GB` fp32 Engram master + `0.160 GB` fp32 Row-wise Adagrad + `~3–4 GB` Python/streaming buffers (`~10.24 GB` during inference/export) | **`~24–25 GB`** | 83.5 GB (Colab Ultra) |
| **Local Apple M4 Pro Inference** | 4-bit MLX GPU backbone (`~1.3 GB`) + `mmap` INT8/INT4 Engram (`~2.6–5.1 GB`) + KV cache | **`< 7 GB`** | 24 GB unified RAM |

### 5.8 Exact Sparse Upcycling Recipe (`Qwen/Qwen3-0.6B-Base` → `OmniInklingForCausalLM`)
- **Source Layer Mapping (28 → 24 physical layers):**
  - Prelude `[0..5]` ← Qwen3 layers `[0, 1, 2, 3, 4, 5]`
  - Looped Core `[6..17]` ← Qwen3 layers `[6, 7, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21]`
  - Coda `[18..23]` ← Qwen3 layers `[22, 23, 24, 25, 26, 27]`
- **Attention & Norm Copy:** Exact copy of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `q_norm`, `k_norm`, `input_layernorm`, `post_attention_layernorm`, `embed_tokens`, and final `norm`.
- **SwiGLU MLP → 16-Expert Paired Split:**
  - Dense MLP has `intermediate_size = 3072`; each expert has `d_exp = 1536`.
  - Group A (experts `0..7`) receives first half `[0:1536]` of `gate_proj`/`up_proj` rows and `down_proj` columns.
  - Group B (experts `8..15`) receives second half `[1536:3072]`.
  - **`down_proj` scale is `1.0` (unscaled)** because paired group routing always selects exactly one expert from Group A and one from Group B, preserving `MLP_A + MLP_B = dense_MLP` identically at step 0 (`gate_scale = 0.0`).
  - Add small Gaussian symmetry-breaking noise (`std = 0.01 * tensor.std()`) to expert copies (deterministic seed) so experts diverge cleanly during CPT.
- **Step-0 Verification Gate:** At `num_loops = 1`, with zero-init `beta` on Engram fusion, `k = 0` loop gate = `1.0` (`k = 1, 2` gates = `0.0`), and paired Group A + B routing, the 4 dropped interior layers (`8, 11, 15, 18`) produce a bounded initial loss bump rather than routing collapse. Before launching full Stage 1, verify on 200 held-out FineWeb-Edu docs that: (a) logits are finite (zero NaNs/Infs), (b) `ppl_step0 <= 2.5 * ppl_qwen3_0.6b_base`, and (c) loss decreases monotonically over the first 500 CPT steps.

---

## 6. Data Pipeline & Preflight Validator CLI (HF Streaming)

All datasets are **non-gated** and loaded with `streaming=True` plus deterministic resume cursors. Model code and weights are released under **Apache 2.0**; upstream datasets carry their own licenses (**Apache 2.0** for `cosmopedia-v2`, `ToolACE`, `hermes-function-calling-v1`, `glaive-function-calling-v2`; **ODC-By-1.0** for `fineweb-edu`, `open-web-math`, and `tulu-3-sft-mixture`, which mixes per-subset licenses). All upstream dataset licenses and attributions are documented explicitly in the Model Cards, and `streaming.py` exposes an optional `--exclude-sources` filter on `tulu-3-sft-mixture` to exclude non-commercial subsets if desired.

### 6.1 Stage 1 — Continued Pretraining / Upcycling (Base Checkpoint, ~5.0B tokens)

| Dataset | Config | Split | Column | Mix | Target Tokens | Notes |
|---|---|---|---|---|---|---|
| `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `train` | `text` | **50%** | ~2.50B | First `2,000` docs strictly held out for Base validation PPL |
| `HuggingFaceTB/smollm-corpus` | `cosmopedia-v2` | `train` | `text` | **30%** | ~1.50B | Synthetic textbooks & tutorials (`python-edu` avoided because it stores only `blob_id` pointers) |
| `open-web-math/open-web-math` | `default` | `train` | `text` | **20%** | ~1.00B | LaTeX math reasoning priming loop depth & GSM8K/MATH |

- Sequence packing with document boundary EOS masking (`2048` tokens for steps 0–85%, extended to `4096` for final 15%).

### 6.2 Stage 2 — Supervised Fine-Tuning (~200M tokens)
Uses **Qwen3 ChatML + Hermes tool template in non-thinking default mode** (`<tools>` JSON schema in system prompt → `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` → `<tool_response>...</tool_response>`, no forced `<think>...</think>` wrapper so train and eval match plain-CoT/direct-tool datasets; `<think>` / `</think>` tokens remain untouched in the vocab for future reasoning-distillation fine-tunes). **Assistant-only loss masking:** `labels = -100` on system, user, and tool-response tokens.

| Dataset | Split | Column | Mix | Notes |
|---|---|---|---|---|
| `allenai/tulu-3-sft-mixture` | `train` | `messages` | **65%** | Core instruction following, IFEval, coding, math (optional `--exclude-sources` subset filter) |
| `HuggingFaceH4/ultrachat_200k` | `train_sft` / `test_sft` | `messages` | **15%** | Multi-turn chat (`test_sft` held out for SFT val loss) |
| `NousResearch/hermes-function-calling-v1` | `train` | schema/conv | **~7%** | Apache 2.0 single/multi-step `<tool_call>` (`500` hash-selected rows strictly held out for `tool_eval.py`) |
| `Team-ACE/ToolACE` | `train` | conversations | **~7%** | Apache 2.0 multi-turn, parallel calls, abstention (`500` hash-selected rows strictly held out for `tool_eval.py`) |
| `glaiveai/glaive-function-calling-v2` | `train` | system/chat | **~6%** | Apache 2.0 multi-turn tool use + irrelevant-tool refusal (`500` hash-selected rows strictly held out for `tool_eval.py`) |

- **Disjoint Tool/MCP Holdout Split:** Each tool dataset deterministically reserves `500` examples (`1,500` total) via stable ID hash before Stage 2 SFT and Stage 3b GRPO sampling so `tool_eval.py` never evaluates on training prompts.

- **Deterministic MCP & Skill-Routing Augmentation (25% of the 20% tool slice):** Rewrites selected tool trajectories into:
  1. **MCP Namespaced Tool Schemas:** `mcp__<server>__<tool>` with full JSON Schema `inputSchema`.
  2. **Resource Read / List Patterns:** `mcp__<server>__read_resource` / `list_resources`.
  3. **Skill-Routing (Progressive Disclosure):** `read_skill(name=...)` → simulated skill instructions in `<tool_response>` → final schema-valid downstream tool call.

### 6.3 Stage 3a — DPO Preference Alignment
- `HuggingFaceH4/ultrafeedback_binarized`: `train_prefs` (subsampled to top ~25–30k pairs by `score_chosen - score_rejected` margin), `test_prefs` held out for validation; columns `chosen` and `rejected`.
- Reference model uses frozen CPU-offloaded snapshot or LoRA-free reference logprob precomputation pass to stay well within A100-40GB VRAM.

### 6.4 Stage 3b — Verifiable-Reward GRPO
- **80% Math Reasoning:**
  - `openai/gsm8k` (`main`, `train` = 7.47k; **`test` = 1.32k strictly held out**).
  - `AI-MO/NuminaMath-CoT` (`train`, filtered to verifiable numeric/boxed answers, ~10–15k prompts).
  - **Math Verifier:** Extracts `\boxed{...}` or `#### <ans>`, compares normalized numeric/symbolic equivalence (with `sympy` fallback and timeout guard) + small format reward.
- **20% Tool-Call / MCP Compliance:**
  - Prompts drawn from held-in ToolACE / Hermes / MCP-augmented slice with ground-truth tool schemas and expected call/abstention labels.
  - **Tool Verifier:** Deterministic reward scoring: (a) valid `<tool_call>` XML wrapper & JSON parse, (b) exact tool name match (including `mcp__<server>__<tool>`), (c) required JSON-Schema fields & primitive type checks, (d) abstention reward (`+1.0`) when no tool fits vs. penalty on spurious calls.

### 6.5 Preflight Validator CLI
Command: `omni-inkling preflight --stage <all|pretrain|sft|dpo|grpo> [--samples 5] [--timeout 30]`
- Streams `N` sample rows per configured dataset with timeout and exponential backoff.
- Verifies dataset reachability, split existence, required column presence, non-empty text/messages, and tool-schema parser validity (for SFT/GRPO tool sets).
- Exits non-zero with a clear diagnostic report before burning GPU compute units.

---

## 7. Training Stack, Checkpointing, and Security

### 7.1 Training Mechanics
- **Stage 1 Loop Curriculum:**
  - Steps `0–15%`: `num_loops = 1` (stabilize MoE routing & Engram warmup).
  - Steps `15–40%`: `num_loops = 2`.
  - Steps `40–100%`: `num_loops = 3`.
- **Precision & Memory:** `bf16` autocast, activation/gradient checkpointing across decoder layers, `bitsandbytes` `AdamW8bit` for GPU weights, CPU Row-Wise Adagrad for Engram tables, optional `--compile` flag wrapping physical layers with `torch.compile` (disabled automatically on CPU/MPS).
- **Schedule:** Cosine LR decay with linear warmup (`3–5%` of stage steps), grad clipping `1.0`, weight decay `0.1` on 2D GPU weights only (zero weight decay on biases, norms, loop embeddings, and router bias).
- **Graceful 24h Colab Session Handling:** Configurable `--max-wall-minutes` triggers a clean atomic checkpoint + Drive/HF sync before Colab disconnects.

### 7.2 Atomic Checkpointing & Resume
Each checkpoint directory `ckpt_step_<N>/` is written to `.tmp_ckpt_step_<N>/` and atomically renamed upon completion:
- `config.json` (includes `canonical_id` table ref, prime sizes, hash multipliers, hybrid attention pattern, loop config).
- `model.safetensors` (GPU backbone weights + router biases).
- `engram_tables.safetensors` (CPU Engram `bf16` tables for release/inference).
- `engram_master_fp32.pt` (CPU Engram `fp32` master weights for exact Stage 1/2/3 training resume; omitted from HF release repos).
- `optimizer_gpu.pt` & `optimizer_engram_adagrad.pt` (separate files so inference packaging ignores optimizer states).
- `trainer_state.json` (global step, tokens seen, LR state, RNG states, **data stream cursors / shard offsets** for exact resumability).
- Background-safe sync helper copies completed checkpoints to Google Drive and optionally pushes to HF Hub (keeping last `K=2` checkpoints locally to protect disk).

### 7.3 Security & Token Hygiene
- **Zero hardcoded or persisted tokens** in git, Python source, configs, or `.ipynb` files.
- Colab notebooks read `HF_TOKEN` solely from `google.colab.userdata.get("HF_TOKEN")`.
- Any git push in Colab uses an ephemeral `GIT_ASKPASS` script writing credentials to memory/env (never embedded in remote URLs, never printed to logs, never stored in `.git-credentials`).
- Pre-commit/test check verifies notebooks contain no HF token prefixes (`hf_...`) and no persisted outputs with credentials.

---

## 8. Evaluation, Release Gates, and Packaging

### 8.1 Base Checkpoint Gate (`kunal0011/omni-inkling-7b-base`)
- **Held-out FineWeb-Edu Perplexity:** Computed on the first `2,000` strictly held-out documents (`sample-10BT`) at `1×`, `2×`, and `3×` loops.
  - *Proposed pass gate:* `ppl_3x <= ppl_1x` (confirming loops help rather than degrade) and `ppl_3x <= 1.25 * ppl_qwen3_0.6b_base` (and strictly lower than step-0 post-upcycle PPL).
- **Zero-Shot Sanity Benchmarks:** `HellaSwag`, `MMLU` (0-shot/5-shot subset), `GSM8K` (0-shot/5-shot CoT). Failure blocks automatic HF Hub promotion and writes a diagnostic report for hyperparameter adjustment.

### 8.2 Instruct Checkpoint Gate (`kunal0011/omni-inkling-7b-instruct`)
- **Reasoning & Instruction Following:** `GSM8K` (`test`), `MATH-500`, `IFEval`, and qualitative `MT-Bench`-style multi-turn chat suite.
- **Tool / MCP / Skill Compliance Suite (strictly held-out `1,500`-example split from §6.2):** Deterministic eval measuring (1) JSON validity rate (*proposed gate ≥ 90%*), (2) exact tool-name accuracy incl. `mcp__<server>__<tool>` (*proposed gate ≥ 85%*), (3) required-argument & type compliance rate (*proposed gate ≥ 80%*), (4) abstention accuracy on no-tool prompts (*proposed gate ≥ 75%*), (5) skill-routing sequence accuracy (`read_skill` → target call).
- **Mandatory Inference Loop Ablation:** Report scores, latency, and tokens/sec at **`num_loops = 1`, `2`, and `3`** side-by-side in the Model Card.

### 8.3 Hugging Face Packaging (`trust_remote_code=True`)
- Self-contained repo artifacts: `configuration_omni_inkling.py`, `modeling_omni_inkling.py`, `config.json`, `model.safetensors`, `engram_tables.safetensors` (loaded via `safetensors` `mmap` on CPU), `tokenizer.json` / `tokenizer_config.json` (with custom **non-thinking** ChatML + Hermes tool `chat_template`), `generation_config.json`, `LICENSE` (Apache 2.0), and complete `README.md` Model Cards for both Base and Instruct (including full upstream dataset license attributions).
- Registered via `AutoConfig.register` and `AutoModelForCausalLM.register` (`auto_map` in `config.json`) so `AutoModelForCausalLM.from_pretrained("kunal0011/omni-inkling-7b-instruct", trust_remote_code=True)` works out of the box.

### 8.4 Local Apple M4 Pro Deployment & GGUF Export
- **Primary (Exact Full Architecture):** Native **MLX** conversion & inference CLI (`4-bit` quantized GPU backbone `~1.3 GB` + `mmap` INT8/INT4 Engram tables `~2.6–5.1 GB`, `< 7 GB` total RAM, full `1×/2×/3×` loop support, paired MoE routing, hybrid SWA, and ChatML tool-calling demo).
- **GGUF Export Path (Optional Experimental `1×` Backbone-Only):** Conversion script exporting the `1×` (24-layer) physical GPU backbone as a structural diagnostic/export artifact, with an explicit warning that standard `llama.cpp` `Qwen3-MoE` kernels do **not** implement Host-Offloaded Engram tables, paired sigmoid routing with bias, `loop_embed[k]`, `tanh(loop_gate[k, i])`, or hybrid per-layer SWA — so `llama.cpp` / Ollama outputs are **not numerically equivalent** to the HF/MLX runtime. Users on Mac should use the native MLX export for exact model fidelity.

---

## 9. Repository Layout & Testing Discipline

### Planned Package Layout
```text
omni-llm/
├── pyproject.toml                  # uv-managed project, optional extras: [train], [mlx], [eval], [dev]
├── configs/                        # YAML configs: tiny.yaml, base_7b.yaml, sft_7b.yaml, dpo_7b.yaml, grpo_7b.yaml
├── src/omni_inkling/
│   ├── cli.py                      # Unified CLI (preflight, upcycle, train-*, eval, pack, export-mlx, export-gguf)
│   ├── model/
│   │   ├── configuration_omni_inkling.py
│   │   ├── modeling_omni_inkling.py
│   │   ├── attention.py            # Hybrid local/global GQA + QK-Norm + RoPE + logical KV cache
│   │   ├── moe.py                  # 16-expert SwiGLU + sigmoid aux-loss-free bias + z-loss
│   │   ├── engram.py               # Canonical map, prime hashing, HostOffloadedEmbeddingFn, Row-wise Adagrad, gated fusion
│   │   └── upcycle.py              # Qwen3-0.6B-Base -> OmniInklingForCausalLM sparse upcycling
│   ├── data/
│   │   ├── streaming.py            # Resilient HF streaming + packing + resumable cursors
│   │   ├── templates.py            # Qwen3 ChatML + Hermes tool template + assistant-only loss masking
│   │   ├── mcp_augment.py          # Deterministic MCP namespacing, resource reads, skill-routing formatter
│   │   └── preflight.py            # Fast schema/split/connectivity validator
│   ├── training/
│   │   ├── checkpoint.py           # Atomic checkpointing, Drive/HF sync, resume
│   │   ├── pretrain.py             # Stage 1 CPT loop + loop curriculum + 8-bit AdamW + CPU Adagrad
│   │   ├── sft.py                  # Stage 2 SFT trainer
│   │   ├── dpo.py                  # Stage 3a DPO trainer
│   │   ├── grpo.py                 # Stage 3b Verifiable-reward GRPO trainer
│   │   └── verifiers.py            # Deterministic Math & Tool-Call/MCP reward verifiers
│   ├── eval/
│   │   ├── ppl.py                  # Held-out FineWeb-Edu perplexity
│   │   ├── tool_eval.py            # Deterministic Tool/MCP/Skill compliance evaluator
│   │   └── loop_ablation.py        # 1x vs 2x vs 3x loop ablation runner
│   └── export/
│       ├── pack_hf.py              # HF Hub packaging, AutoModel files, Model Cards
│       ├── export_mlx.py           # 4-bit MLX backbone + mmap Engram export & runner
│       └── export_gguf.py          # Unrolled backbone-only GGUF exporter
├── notebooks/
│   ├── colab_stage1_pretrain.ipynb # Zero-secret Colab Ultra runner (userdata + GIT_ASKPASS)
│   └── colab_stage2_3_posttrain.ipynb
├── tests/                          # Fast CPU-only pytest suite (<15s, tiny synthetic configs, zero network)
└── docs/superpowers/specs/
```

### Testing Rules
- Default `pytest` suite runs strictly on **CPU** in **< 15 seconds** using `configs/tiny.yaml` (`d_model=64`, 4 physical layers `[1 prelude + 2×3 core + 1 coda]`, 4 experts top-2, 256-row Engram tables).
- **Zero multi-GB downloads or network calls** in default tests; live HF streaming smoke checks are tagged `@pytest.mark.network`.
- Strict TDD per task: failing test → minimal implementation → passing test → code review → commit.

---

## 10. What's Left to the Builder (Implementation Planning Phase)

During `superpowers:writing-plans`, the builder will specify:
- Exact class/function signatures and inter-module interfaces for every file above.
- Exact task-by-task TDD breakdown with concrete test assertions and commands.
- Exact `uv` dependency pins and optional extra groups (`[train]`, `[mlx]`, `[eval]`, `[dev]`).
- Exact YAML defaults (LR, batch sizes, gradient accumulation, warmup ratios) per GPU profile (`a100_40gb`, `a100_80gb`, `h100_80gb`).
- Exact Colab notebook cell structure, resume logic, and token-hygiene test assertions.
