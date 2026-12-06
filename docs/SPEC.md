# InklingMetal4 Technical Specification (`v17.0`)

Engineering specification for `inkling-metal4` — a standalone, zero-dependency C++20 / Objective-C++ / Apple Metal 4 inference engine for Thinking Machines Lab's **Inkling-2-Mini** (text, reasoning, tool calling, and vision) on Apple Silicon.

---

## 1. System Overview

| Property | Specification |
| :--- | :--- |
| **Version** | `v17.0` |
| **License** | MIT (`LICENSE`) |
| **Engine Runtime** | C++20 / Objective-C++ (`engine/inkling_metal4.mm`) + Metal 4.0 shaders (`engine/*.metal`) |
| **HTTP / SSE Server** | Python 3.10+ standard library only (`scripts/metal4_server.py`) |
| **Tokenizer** | Built-in pure-Python GGUF byte-level BPE (`scripts/gguf_tokenizer.py`) |
| **External Dependencies** | None (macOS Xcode Command Line Tools + Apple Frameworks: `Metal`, `Foundation`, `ImageIO`, `CoreGraphics`) |
| **Target Hardware** | Apple Silicon with Metal 4.0 (`MTLGPUFamilyApple10` / M5-series for NAX prefill & vision; tested on **Apple M5 Max**, 40-core GPU, 128 GB Unified Memory) |
| **Minimum Memory** | ≥ 32 GB Unified Memory (`32K` ctx); ≥ 64 GB recommended (`262K` ctx) |
| **Model Formats** | GGUF v3 (zero-copy `mmap`): target model (`inkling2`), DSpark drafter, optional vision projector (`mmproj-F16.gguf`) |
| **Build Outputs** | `build/inkling_metal4` (CLI + profiler), `build/libinkling_metal4.dylib` (C API shared library) |

---

## 2. Supported Model Architecture

### Target LLM (`Inkling-2-Mini`)

| Parameter | Value |
| :--- | :--- |
| **Total / Active Parameters** | 26.1B physical / ~3.4B active per token |
| **Layer Topology** | 24 physical layers → **48 logical passes**: Prelude (`blk.0..5`, 1×) + Looped Core (`blk.6..17`, 3× with cross-pass loop controllers) + Coda (`blk.18..23`, 1×) |
| **Hidden Size (`D`)** | `2304` |
| **Attention Heads** | `H = 24` query heads, `H_kv = 8` KV heads (3:1 GQA), `d_head = 128` |
| **Attention Schedule** | 5:1 hybrid — Sliding Window Attention (`SWA_WIN = 1024`) with Banded Relative Bias on 5/6 layers; Linear Full Attention on every 6th logical pass (`ip % 6 == 5`) |
| **Attention Extras** | Attention Residuals (`AttnRes`), 4-tap dynamic `ShortConv` on K/V, per-head L2 Q/R clipping, learned attention sinks, output sigmoid gating |
| **Mixture of Experts** | 128 experts/layer, `top_k = 8`, SiTU gating, `FF_EXP = 1152` |
| **Vocabulary** | `200,058` tokens (`gpt2` byte-level BPE, `o200k` pre-tokenizer, `60` control/special tokens) |
| **Max Context (`--ctx`)** | `262,144` tokens (`swa_cap = 1792 ≥ SWA_WIN 1024 + PREF_MAX_B 640`) |

### Speculative Drafter (`DSpark`)

| Parameter | Value |
| :--- | :--- |
| **Architecture** | 3-layer non-causal Transformer (`B = 8`: 1 anchor + up to 7 mask slots) + sequential rank-256 Markov RNN head |
| **Feature Taps** | GPU-resident `b_tfeats [4, MAX_B, D]` tapped from logical visits `5, 23, 41, 48` |
| **Draft Head Folding** | Precomputes $M = W_{\text{out}} W_{\text{joint}} \in \mathbb{R}^{200058 \times 256}$ in `Q4_0` (**28.8 MB**, SLC-resident) + one-shot `Q2_S32` base logit projection (`178 MB`) |

### Vision Encoder (`mmproj-F16.gguf`)

| Parameter | Value |
| :--- | :--- |
| **Image Decode** | Native macOS `ImageIO` / `CoreGraphics` (PNG, JPEG, WebP, HEIC, etc.) |
| **Encoder** | 23-layer ViT on Metal 4.0 NAX (`engine/v17_vision_kernels.metal`), dynamic resolution patching, spatial merge projector to `D = 2304` |
| **Multi-Turn Reuse** | BLAKE2b-64 content-hashed embedding LRU cache (16 slots) + synthetic KV cache keys for zero-recompute follow-up turns |

---

## 3. Weight Formats & Memory Layout

| Component | Recommended Format | Footprint | Notes |
| :--- | :--- | ---: | :--- |
| **MoE Experts (`blk.0..19`)** | Native `NVFP4` → load-time repacked **`NVFP4A`** | ~10.8 GB | 100% bit-exact repack (~630 ms on GPU): 36-byte unaligned blocks split into 128B-aligned `uint2` nibbles + separate `uint8` UE4M3 scales, with `Gate[r]`/`Up[r]` interleaved (`1,152 B` apart vs `1.49 MB`). |
| **Dense & Output Projections** | Surgical `Q4_0` → load-time **`Q4A`** | ~4.1 GB | Quantizes `attn_*`, `loop_*`, `coda` dense, and `output.weight` from BF16 (`22.87 GB → 14.94 GB` total target footprint). Engine also loads unmodified `UD-Q8_K_XL` / `BF16` GGUFs directly. |
| **DSpark Drafter** | Surgical `Q4_0` + `Q2_S32` base LM + `Q4_0` Folded `M` | ~0.55 GB | Hot Markov matrix `M` (`28.8 MB`) stays resident in M5 Max System Level Cache (SLC). |
| **Full-Attn KV Cache (`262K`)** | FP16 linear append-only | ~9.7 GB | Indexed directly by token position; zero copy on prefix rollback. |
| **SWA + Conv + RNN State** | FP16/FP32 ring buffers (`swa_cap = 1792`) | ~190 MB | Snapshotted for 3-tier prefix KV cache (`~2 ms` restore). |

---

## 4. Execution Pipelines

### 4.1 Decode Pipeline (Fused Single Command Buffer)
- **Batch Bound:** `MAX_B = 8` (strict zero-register-spill ceiling on Apple M5 Max).
- **Dispatches:** ~9 fused Metal dispatches per logical layer (~450 total across 48 passes, vs. `12,658` GGML nodes in `llama.cpp`), zero CPU round-trips per verification step:
  1. `k_fused_attn_res_mix_dual`, `k_loop_down_q4a_fc`, `k_loop_apply_q4a_par` — fused AttnRes mixing and 3D-parallel loop controllers.
  2. `k_fused_qkv_q4a_mma4sg` — single-dispatch fused `Q+K+V+R+Gate+Sink+DynConv` 4-simdgroup MMA (`K=128` bursts).
  3. `k_mega_kv_conv_qkvr` — 40-threadgroup (1:1 GPU core mapping) fused K/V ShortConv, rollback history snapshot, Q/R L2 clip, tau, and KV store.
  4. `k_fused_attn_split_gqa` + `k_attn_split_reduce` — banded relative-bias Split-GQA FlashAttention with tree-masked position offsets (`eff_pos`, `eff_kp`).
  5. `k_gemv_q4a_smemX256` — shared-activation true-FP32 `Wo` and LM-head GEMV.
  6. `k_moe_router_v12` — single-simdgroup exact Top-8 router, `SafeHighK` union builder, and deduplicated expert table (`UniqueExpList`).
  7. `k_moe_gu_nvfp4a_dedup`, `k_moe_dn_nvfp4a_dedup`, `k_moe_reduce8_masked` — 128B-aligned `NVFP4A` MoE with **100%-lane SIMD tail-packing** (2 rows/SG on `D=2304` Gate+Up, 4 rows/SG on `FF=1152` Down).

### 4.2 Speculative Decoding Policy (Default `v17.0`)
- **`SafeHighK 8/2` Asymmetric Routing (`--moe-v12-mode 1 --moe-draft-k 2`):** Anchor slot (`b=0`) always executes exact `Top-8` experts; draft slots (`b≥1`) guarantee their `Top-2` experts plus free reuse of any remaining `Top-8` experts already loaded for the batch union.
- **Constant-`B` 2-Branch Tree (`--tree-thresh 1.5 --tree-b-k 1`):** When DSpark `p0` top-1 vs. top-2 margin `< 1.5`, swaps the lowest-probability tail slot of Branch A for Branch B's runner-up at zero extra `B` and zero extra MoE DRAM; GPU kernels (`k_compact_tree_kv`, `k_compact_tfeats`) compact state in one dispatch if Branch B wins.
- **Calibrated `Optimal-K` Scheduler (`--n-draft 7 --tau -1`):** Evaluates empirical latency $T_{\text{verify}}(B) \approx 10.10 + 1.85\,\alpha_{\text{dk}}(B-1)\text{ ms}$ and calibrated acceptance probability $p(m) = \sigma(0.65(m - 1.80))$ each step to choose $(k_a^*, k_b^*) \in [1..7] \times \{0,1\}$ maximizing expected committed tokens/ms.
- **N-gram Fallback (`--ngram`):** Prompt/history N-gram draft matching for repetitive spans.

### 4.3 Metal 4.0 NAX Batched Cold Prefill (`v16.0`)
- Compiled at `MTLLanguageVersion4_0` using `<metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` (`mpp::tensor_ops::matmul2d`).
- **Chunking:** Balanced chunks up to `PREF_MAX_B = 640` tokens; LM head runs on final token only.
- **Zero-SMEM Activation Streaming:** Activations bound directly as `tensor<device half, dextents<int, 2>, tensor_inline>` streamed from L2/SLC while on-the-fly `Q4A`/`NVFP4A` dequantization fills an `8 KB` (`64×64 half`) `sh_W` tile.
- **Packed-Half MoE & NAX FlashAttention:** Adaptive `16/32/64 × 64 × 64` MoE tiles over packed active-expert tokens; zero-`sh_Q` `BQ=64, BKV=32` tiled NAX FlashAttention (`k_flash_attn_prefill_nax`) with fused 3:1 GQA, SWA ring addressing, RelBias (`dist < 1024`), sink, online softmax, and output sigmoid gate.

### 4.4 3-Tier Exact Prefix KV Cache
| Tier | Match Condition | Restore Mechanism | Restore Cost |
| :--- | :--- | :--- | ---: |
| **Tier 1 (Live Tail)** | Incoming prompt extends current KV tail | Zero-copy resume at `cur_pos` | `0 ms` |
| **Tier 2 (Prompt Checkpoint)** | Prefix matches prior turn pre-generation (e.g., stripped `<think>`) | Restore ~190 MB SWA/ShortConv/`f_rnn`; Full-Attn KV untouched | `~2 ms` |
| **Tier 3 (System/Tool Prefix)** | Prefix matches cached boundary at first `<|message_user|>` | Restore ~190 MB SWA/ShortConv/`f_rnn`; Full-Attn KV untouched | `~2 ms` |
| **Cold Miss** | No prefix match | Reset state and run NAX prefill from position `0` | NAX prefill |

---

## 5. Standalone Server & API Specification

### Built-In GGUF Tokenizer (`scripts/gguf_tokenizer.py`)
- Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.token_type`, and `tokenizer.ggml.merges` directly from GGUF v3 header in **~198 ms** (`1.18M tok/s` encode throughput).
- **Verified Bit-Exact Parity vs. `llama.cpp`:** `200,058/200,058` decode pieces, `240/240` special-token checks, `92/92` eval/source-file encodes (`32,628` tokens), `500/500` Unicode/ASCII fuzz cases (`0` mismatches).

### HTTP Endpoints (`scripts/metal4_server.py`)
- `GET /health` → `{"status": "ok", "model": "<alias>", "ctx": 262144, "vision": true|false}`
- `GET /v1/models` → OpenAI model list
- `POST /v1/chat/completions` → Streaming SSE & non-streaming, `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `tools` / `tool_calls`, `stop`, `cache_prompt`, multimodal `image_url` / `input_image` (base64 data URI, HTTP URL, or local file path)
- `POST /v1/responses` → OpenAI Responses API (streaming SSE & non-streaming, Codex-compatible)

### Production CLI Flags (`v17.0` Default)
```bash
python3 scripts/metal4_server.py \
  --model models/inkling-surg-q4_0-outq4_0.gguf \
  --dspark models/dspark-surg-q4.gguf \
  --mmproj /path/to/mmproj-F16.gguf \
  --port 8002 --ctx 262144 \
  --nvfp4a --top-k 8 --moe-v12-mode 1 --moe-draft-k 2 \
  --n-draft 7 --tau -1 --tree-thresh 1.5 --tree-b-k 1 \
  --dspark-lm-q2 1 --accept-delta 0.0 --ngram
```

---

## 6. Measured Performance & Quality Specifications

All measurements collected on the exact same **Apple M5 Max (40-core Metal 4 GPU, 128 GB Unified Memory)**.

### 6.1 Hardware Roofline & Subsystem Latencies

| Metric | Measured Value | Reference / Utilization |
| :--- | :--- | :--- |
| **M5 Max DRAM Streaming Peak** | `534.6 GB/s` | Coalesced GPU copy microbenchmark |
| **MoE Gate+Up Bandwidth (`NVFP4A`)** | **`529.7 GB/s`** | **99.1%** of hardware DRAM peak (`418.7 → 529.7 GB/s`) |
| **MoE Down Bandwidth (`NVFP4A`)** | **`463.1 GB/s`** | +29% via 4-row 100%-lane tail-packing (`358.5 → 463.1 GB/s`) |
| **Metal 4 NAX Compute Peak** | `47.4` / `57.0 TFLOPS` | FP16→FP32 / FP16→FP16 (vs ~14 TFLOPS legacy ALU) |
| **DSpark Draft Step (7 tokens)** | `~1.65 ms` total | `0.42 ms` `Q2_S32` base + `7 × 0.087 ms` SLC Markov head |
| **Verify Step Latency (`B=5`)** | `~14.8 ms` | Within ~10% of DRAM speed-of-light for active weights |
| **Cold Prefill (`1.1K` prompt)** | **`2,486 tok/s`** (`435.6 ms`) | Peak 640-tok chunk: `2,963 tok/s`; CLI: `2,531 tok/s`; MLX: `2,220 tok/s` |
| **Cold Prefill (`4.3K` / `17K` / `47.6K`)** | `2,162` / `1,953` / `1,592 tok/s` | `47.6K` cold prefill: `29.9s` (vs `283.6s` in `v15.6`) |
| **Warm Prefix Cached TTFT** | `4.8 ms` (`1.1K`) / `398 ms` (`49.5K`) | 91× / 75× faster than NAX cold prefill |
| **Vision ViT Encode (`mmproj`)** | `20–21 ms` (`640×640`) / `48.0 ms` (`1024×768`) / `56.9 ms` (`1280×720`) / `333 ms` (`2302×1091`, 6,496 patches) | `0.0003` max diff vs `llama.cpp`; `0 ms` on cached multi-turn reuse |

### 6.2 31-Task Multi-Reasoning Benchmark (`bench/thorough_eval.py`)

Domains: Coding (6), Math (6), Logic (5), IFEval (4), Long-Context (4), Agentic Tool Calling (3) across `none`, `low`, and `high` reasoning efforts (`28` scored core tasks + `3` stress/degeneracy checks).

| Runtime / Profile | Core Acc (28) | `eff=high` (8) | Degens (31) | Mean Decode | Peak | 31-Task Wall | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` Base (`UD-Q8_K_XL`) | — | — | — | `34.05 t/s` | — | — | — |
| `llama.cpp` + DSpark `n=3` (`UD-Q8_K_XL`) | `24/28 (85.7%)` | `5/8` | `2` | `46.01 t/s` | `58.8` | `607.0s` | `1.00×` |
| `MLX` 4-bit Plain (`inkling2-mlx v0.2.8`) | `25/28 (89.3%)` | `5/8` | `1` | `64.18 t/s` | `65.0` | `399.1s` | `1.52×` |
| `MLX` 4-bit + DSpark (`block 4`, auto-off) | `25/28 (89.3%)` | `5/8` | `1` | `63.56 t/s` | `84.7` | `396.5s` | `1.53×` |
| `InklingMetal4 v14.5` (`SafeHighK 8/3` + Tree) | **`27/28 (96.4%)`** | **`7/8`** | `1` | `135.98 t/s` | `242.8` | `171.1s` | `3.55×` |
| **`InklingMetal4 v17.0` (Default)** | **`26/28 (92.9%)`** | **`7/8`** | **`0`** | **`146.82 t/s`**\* | **`221.0`**\* | **`146.2s`** | **`4.15×`** |

*\*Bit-exact decode path with `v15.6` (`147.74 tok/s` mean, `230.1 tok/s` peak); `v16.0` NAX prefill reduced 31-task wall time from `162.7s → 146.2s` and `v17.0` added native NAX vision with zero text regression.*

### 6.3 Public Benchmark Sanity Check (`bench/standard_evals.py`, `effort=low`, `max_tokens=2048`)

| Benchmark (50 tasks each) | `llama.cpp` + DSpark (`UD-Q8_K_XL`) | `InklingMetal4` (Default) | Delta | Decode Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **GSM8K** (`openai/gsm8k`) | `49/50 (98.0%)` · `44.6 t/s` · `273.6s` | **`49/50 (98.0%)` · `143.2 t/s` · `107.2s`** | `0.0%` | `3.21×` |
| **HumanEval** (`pass@1`) | `49/50 (98.0%)` · `47.5 t/s` · `489.9s` | **`48/50 (96.0%)` · `154.7 t/s` · `205.0s`** | `-1 task` | `3.26×` |
| **MMLU-Pro** (10-choice) | `34/50 (68.0%)` · `38.3 t/s` · `942.4s` | **`34/50 (68.0%)` · `117.0 t/s` · `368.1s`** | `0.0%` | `3.05×` |
| **Total (150 tasks)** | `132/150 (88.0%)` · `1,705.9s` | **`131/150 (87.3%)` · `680.3s`** | **`-0.7%`** | **`3.18×` / `2.51×` wall** |

*(At `effort=none`, canonical HumanEval-164 scored `143/164 = 87.2% pass@1` at `181.4 tok/s`, and GSM8K-50 scored `49/50 = 98.0%` at `167.9 tok/s`.)*

---

## 7. Known Constraints & Quality Boundaries

Empirically validated limits from 137 logged experiments ([`results.tsv`](../results.tsv)):

| Boundary / Rejected Design | Measured Effect | Root Cause |
| :--- | :--- | :--- |
| **`MAX_B > 8` (`MAX_B = 16`)** | `-25%` decode throughput (`166.8 → 132.9 t/s`) | Per-thread `float[16]` accumulators exceed zero-spill register budget on M5 Max, halving occupancy. |
| **Top-1 Draft Routing (`Asym1` / `SafeHighK 8/1`)** | `0/28–1/28` core accuracy (reasoning collapse) | Accepted draft tokens persist KV states computed from 1 expert, poisoning multi-step KV cache. |
| **Sub-4-bit Looped Core MoE (`HAD64-Q2U_S16`, `3.0 bpw`)** | `158.3 t/s`, drops to `23/28 (82.1%)`, slower wall (`186.5s`) | 3-pass Core loop amplifies quantization error across 36 passes; preserve `4.5 bpw NVFP4A` on all 24 layers. |
| **2-bit Attention (`attn-q2`) or LM Head (`lm-q2`)** | `2/6` canary with degenerate loops | Attention scores and 200K logit margins do not tolerate 2-bit quantization. |
| **256-entry LUT VQ (`VQ4`/`VQ3`) & 3-Stream Bit-Planar** | Slower than `NVFP4A` (`11.5–31.2 ms` vs `9.75 ms`) | Divergent constant-cache/SMEM bank serialization and extra memory streams outweigh lower bpw. |
| **Single-Request Concurrency** | Serialized GPU lock per HTTP request | Engine targets lowest single-user latency; use `inkling2-mlx` for continuous multi-user batching or `1M` context. |

---

## 8. Source & Artifact Map

| Path | Role |
| :--- | :--- |
| `engine/inkling_metal4.mm` | Host C++20 / ObjC++ Metal 4 runtime, scheduler, 3-tier KV cache, C API |
| `engine/gguf.hpp` | Zero-copy GGUF v3 `mmap` parser |
| `engine/kernels.metal`, `v8`–`v12_kernels.metal` | Fused AttnRes, QKV MMA, Mega-QKVR, Split-GQA, 128B `NVFP4A` MoE, `SafeHighK`, Tree compact |
| `engine/dspark_kernels.metal`, `v15_fast_dense.metal` | GPU-resident 3-layer DSpark + 28.8 MB SLC Folded Markov head |
| `engine/v16_prefill_kernels.metal` | Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`) batched prefill & tiled FlashAttention |
| `engine/v17_vision_kernels.metal` | Metal 4.0 NAX 23-layer ViT vision encoder (`mmproj`) |
| `engine/v15_vq_kernels.metal`, `v15_vq_tables.metal` | Experimental zero-LUT 64-pt Hadamard `HAD64-Q2U` MoE kernels |
| `scripts/metal4_server.py`, `scripts/gguf_tokenizer.py` | Zero-dep OpenAI Chat + Responses server & standalone GGUF BPE tokenizer |
| `scripts/quantize_models.sh`, `scripts/generate_charts.py` | Surgical `Q4_0` quantization recipe & chart generator (`docs/assets/*.png`) |
| `bench/eval_harness.py`, `thorough_eval.py`, `standard_evals.py` | 4-prompt smoke harness, 31-task multi-reasoning suite, GSM8K/HumanEval/MMLU-Pro |
| `results.tsv`, `EXPERIMENTS.md`, `results/eval_v2_*.json` | Full 137-experiment ledger, lab log, and 22 audited 31-task evaluation runs |
