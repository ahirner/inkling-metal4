# Pushing Inkling-2-Mini to 99.1% of Apple M5 Max Memory Bandwidth

### A First-Principles Metal 4 Optimization & Autoresearch Study (34 → 148 tok/s Decode, 247 → 2,486 tok/s NAX Cold Prefill, 4.15× End-to-End Speedup)

*Audience: Software engineers, ML systems builders, and researchers interested in custom GPU kernels, speculative decoding on unified memory, MoE quantization boundaries, and disciplined empirical optimization.*

---

## TL;DR

We set out to see how fast we could make **Inkling-2-Mini** — Thinking Machines Lab's 26.1B-parameter **looped Mixture-of-Experts (MoE)** model with a **DSpark** semi-autoregressive drafter — run locally on an **Apple M5 Max** (40-core Metal 4 GPU, 128 GB Unified Memory, `534.6 GB/s` measured peak bandwidth).

Out-of-the-box `llama.cpp` ran Inkling-2-Mini at **34.05 tok/s** (base) and **46.01 tok/s** with DSpark (`607.0s` total wall time on a 31-task multi-reasoning benchmark). By writing a clean, native C++20/Metal 4 engine from scratch and iterating through **131 Autoresearch experiments** audited against **22 full 31-task multi-reasoning runs (682 evaluations)**, we reached:

- **146.8–147.7 tok/s mean decode** (**221–230 tok/s peak** on structured code/JSON) — **4.31×–4.34×** over baseline `llama.cpp`, **3.19×–3.21×** over `llama.cpp` + DSpark, and **2.29×–2.30×** over `inkling2-mlx`
- **2,486 tok/s cold prefill on live server** (**2,531 tok/s** CLI / **2,963 tok/s** peak 640-token chunk) via **Metal 4.0 Hardware Neural Accelerators (`mpp::tensor_ops::matmul2d`)** — a **10.1× speedup** over `v15.6`'s `~247 tok/s` prefill, beating `inkling2-mlx`'s `2,220 tok/s` by **+12%**, and cutting 47.6K-token cold prefill from `283.6s` → **`29.9s`**
- **146.2s total wall time** on the 31-task suite (**4.15× faster** than `llama.cpp`'s `607.0s` and **2.71× faster** than `inkling2-mlx`'s `396.5s`)
- **26/28 (92.9%) core accuracy with 0/31 degenerate outputs** — beating both `llama.cpp` (`24/28 = 85.7%`, `2` degenerates) and `inkling2-mlx` (`25/28 = 89.3%`, `1` degenerate), hitting **6/6 Coding**, **6/6 Math**, **4/4 IFEval**, **4/4 Long-Context**, **3/3 Agentic Tool Calling**, **11/11 `low`-effort**, and **7/8 `high`-effort** (and our `v14.5` profile hits **27/28 = 96.4%** at `136.0 tok/s` / `171.1s`)
- **529.7 GB/s achieved MoE bandwidth** (**99.1%** of Apple M5 Max's measured `534.6 GB/s` DRAM peak)
- **Native zero-dependency Metal 4.0 NAX Vision (`v17.0`, `--mmproj`):** encodes `640×640` images in **`20–21 ms`**, `1280×720` in **`56.9 ms`**, and unresized `2302×1091` charts (`6,496` patches) in **`333 ms`** (0.0003 exact match vs. `llama.cpp` `mmproj`), with content-hashed multi-turn image KV caching and zero impact on text performance
- **262,144-token context + 3-tier exact prefix KV caching** (`4.8 ms` cached TTFT on 1.1K prompts, `398 ms` on 49.5K long-context turns, plus multi-turn warm image KV reuse)

Along the way, we also hit **323–340 tok/s (9.5–10.0×)** with aggressive 2-bit MoE + Top-1 draft routing — and proved via rigorous 31-task testing that it **completely collapses on multi-step reasoning (`0/28`)**. This write-up shares both what worked *and* what failed, so other engineers don't have to rediscover the same hardware and quality cliffs.

![Autoresearch Progression and 31-Task Wall Time Speedup](assets/02_autoresearch_progression.png)

---

## 1. Why Was `llama.cpp` 4× Below the M5 Max Roofline?

Before writing a single line of Metal, we microbenchmarked the machine and profiled the model's exact memory footprint and execution graph:

| Machine Property | Measured Value |
| :--- | :--- |
| GPU | Apple M5 Max, 40-core Metal 4 (`MTLGPUFamilyApple10`), 128 GB Unified Memory |
| Measured Unified Memory Read Peak | **534.6 GB/s** (coalesced GPU streaming microbenchmark) |
| Serial Metal Dispatch Latency | **1.06 µs / dispatch** |
| Model Architecture | 24 physical layers (**6 Prelude + 12 Looped Core × 3 passes + 6 Coda = 48 logical layers**), `D = 2304`, `H = 24`, `H_kv = 8`, 128 MoE experts (`top_k = 8`, `FF = 1152`), Attention Residuals (`AttnRes`), 4-tap ShortConv with dynamic taps, Banded Relative-Bias Attention, Rank-256 Markov DSpark drafter |

When we profiled `llama.cpp` on this model (`Inkling-2-Mini-UD-Q8_K_XL.gguf`, `22.87 GB`), **three structural bottlenecks** immediately jumped out:

1. **The 12,658-Dispatch Tax (`13.45 ms` doing zero math!)**: Inkling-2-Mini is packed with fine-grained operations — `AttnRes` cross-block mixing, loop controller down/gain/forget gates, per-head L2 Q/R clipping, dynamic ShortConv taps, banded relative-bias attention, and SiTU MoE gating. Generic graph execution decomposes 48 logical passes into **12,658 GGML graph nodes** (~264 nodes/layer). At `1.06 µs/dispatch`, that burns **~13.5 ms per token** in command-encoding and barrier overhead alone!
   - *Proof (`EXP-006`):* Surgically quantizing `1.88 GB` of active BF16 weights to Q8 saved `3.7 ms` (`508 GB/s` — right on the DRAM roofline), proving **`18.8 ms` (73%) of `llama.cpp`'s `25.7 ms` single-token time** was pure graph-dispatch and unfused-kernel overhead.
2. **11.35 GB of Uncompressed BF16 Dense Weights**: While `blk.0..19` MoE experts were already natively quantized to 4.5-bpw `NVFP4`, all attention projections (`2.57 GB/tok` across 48 logical visits), loop controllers, coda experts, and the 200K-vocab LM head (`0.93 GB/tok`) were stored in BF16 — inflating active bytes per token to **`5.59 GB/tok`**.
3. **Broken Speculative Scaling on MoE**: In `llama.cpp`, verifying `B = 4` tokens (1 anchor + 3 DSpark drafts) took `67.6 ms` vs `29.8 ms` for `B = 1` (**2.27× slower**!) because MoE `mul_mv_id` didn't deduplicate shared experts across the batch and DSpark features round-tripped through host memory. That crushed DSpark's net gain to just **1.13–1.35×**.

![Apple M5 Max Hardware Roofline and Step Latency Breakdown](assets/03_gpu_step_roofline.png)

---

## 2. System Architecture (`InklingMetal4`)

Instead of patching a general-purpose graph executor, we built a dedicated C++20 / Objective-C++ / Metal 4 runtime ([`engine/inkling_metal4.mm`](../engine/inkling_metal4.mm)) with zero external ML dependencies and ~1-second incremental rebuilds.

### Looped Target + GPU-Resident Speculative Execution Pipeline

```mermaid
flowchart LR
    subgraph TARGET["Target Model (48 Logical Passes, ~450 Fused Metal Dispatches)"]
        E["Embed + Norm"] --> P["Prelude\n(blk 0..5, 6x)"]
        P --> C0["Core Pass 0\n(blk 6..17, 12x)"]
        C0 -->|"Loop Ctrl\n(Mix + Down/Gain/Forget)"| C1["Core Pass 1\n(blk 6..17, 12x)"]
        C1 -->|"Loop Ctrl"| C2["Core Pass 2\n(blk 6..17, 12x)"]
        C2 --> D["Coda\n(blk 18..23, 6x)"]
        D --> LM["Fused Mix + Norm +\n200K LM Head (Q4A)"]
    end

    P -. "visit 5" .-> TF["GPU b_tfeats\n[4, MAX_B, D]"]
    C1 -. "visit 23" .-> TF
    C2 -. "visit 41" .-> TF
    LM -. "visit 48" .-> TF

    subgraph DSPARK["GPU-Resident DSpark + Folded Markov Drafter (~1.65 ms)"]
        TF --> FM["Fuse 4 Visits +\nInject DSpark KV"]
        FM --> DS3["3-Layer DSpark\n(Fused Add+RMS, B=8)"]
        DS3 --> BL["Q2_S32 Base Logits\n(178 MB -> 0.42 ms)"]
        BL --> MK["7x SLC Folded Markov RNN\n(28.8 MB M_q4 -> 0.087 ms/step)"]
    end

    MK -->|"7 Drafts + Margins +\nBranch-B Runner-Up"| OPT["Calibrated Optimal-K\nScheduler (B = 2..8)"]
    OPT -->|"Verify Batch [vin]"| TARGET
    LM -->|"Exact d=0 Verify +\nGPU Conv Rollback / Tree Compact"| OUT["Commit 1..8 Tokens"]
```

### Inside Each of the 48 Logical Layers

We collapsed ~264 GGML ops per layer down to **~9 fused Metal dispatches**:
1. **Fused Dual-Output `AttnRes` Mix + 3D-Parallel Loop Controllers** (`k_fused_attn_res_mix_dual`, `k_loop_down_q4a_fc`, `k_loop_apply_q4a_par`): eliminates 48 intermediate prep dispatches and scales across all 40 GPU cores.
2. **Fused `Q+K+V+R+Gate+Sink+DynConv` 4-Simdgroup MMA** (`k_fused_qkv_q4a_mma4sg`): packs all 6–8 attention input projections into a single kernel using coalesced `K=128` 64-byte bursts and `simdgroup_half8x8 → float8x8` hardware MMA, placing `wsink` (24 rows) last so every 32-row threadgroup has uniform input stride.
3. **Mega-Fused `ShortConv_K + ShortConv_V + Q/R Clip + Tau + KV Store`** (`k_mega_kv_conv_qkvr`): 40 threadgroups (exact 1:1 fit on M5 Max's 40 cores!) execute K/V convolutions, history snapshots for speculative rollback, L2 clipping, and FP16 KV writes in **one dispatch** (`-96` barriers/pass).
4. **Banded Relative-Bias Split-GQA FlashAttention** (`k_fused_attn_split_gqa` + `k_attn_split_reduce`): computes relative position bias and per-head attention sink on the fly, with tree-masked position offsets (`eff_pos`, `eff_kp`) for speculative 2-branch verification.
5. **True-FP32 Shared-X `Wo` GEMV** (`k_gemv_q4a_smemX256`): caches activations in threadgroup memory and accumulates in true FP32 (`dot(float4, float4)`), beating half-precision MMA on `B=2..5` without precision drift.
6. **Single-SIMD Fused Router + Deduplicator (`k_moe_router_v12`)**: one 32-thread simdgroup computes exact Top-8 routing, applies `SafeHighK` free-reuse union construction, and builds the deduplicated expert table (`UniqueExpList`) in a single dispatch with zero indirect-dispatch stalls.
7. **128B-Aligned Split `NVFP4A` Deduplicated MoE Gate+Up+SiTU & Down+Reduce** (`k_moe_gu_nvfp4a_dedup`, `k_moe_dn_nvfp4a_dedup`, `k_moe_reduce8_masked`): **529.7 GB/s (99.1% peak!)**.

### 262,144-Token Context & 3-Tier Exact Prefix KV Cache

Multi-turn coding and agentic workflows repeatedly resend huge system prompts and conversation histories. Inkling-2-Mini mixes **Sliding Window Attention (SWA, window = 1024)** on 5 out of 6 layers with **Linear Full Attention** on every 6th layer (`ip % 6 == 5`).

```mermaid
flowchart TD
    REQ["Incoming Prompt Tokens [0 .. N-1]"] --> MATCH{"Longest Exact Prefix Match?"}
    MATCH -->|"Tier 1: Live Tail\n(Zero-Copy!)"| T1["Resume directly at cur_pos\n(0 ms restore)"]
    MATCH -->|"Tier 2: Prompt Checkpoint\n(Client stripped <think>)"| T2["Restore SWA + ShortConv + f_rnn\n(~180 MB memcpy -> ~2 ms)"]
    MATCH -->|"Tier 3: System/Tool Prefix\n(First <|message_user|>)"| T3["Restore SWA + ShortConv + f_rnn\n(~180 MB memcpy -> ~2 ms)"]
    MATCH -->|"Cold Miss"| T0["Reset KV & Prefill from 0"]

    T1 & T2 & T3 --> APPEND["Full-Attention KV (9.7 GB) stays\nuntouched (linear append-only!)"]
    APPEND --> PRE["Prefill ONLY uncached suffix tokens"]
```

**Why this is so fast (~2 ms restore for 262K context):** Full-attention KV buffers (`~9.7 GB` at 262K ctx) are strictly append-only indexed by token position, so rolling back to an earlier prefix requires **zero copying of full-attention KV**! We only snapshot the compact SWA ring buffers (`swa_cap = 1792`, sized `≥ SWA_WIN 1024 + PREF_MAX_B 640` so batched prefill never overwrites live sliding-window keys), ShortConv 3-tap states, and DSpark's `f_rnn` vector (`~190 MB` total). On a **1.1K prompt**, cached TTFT drops from **435.6 ms cold → 4.8 ms cached (91× faster)**; on a **~49K (>32K) Turn-2 prompt**, TTFT drops from **29.9s NAX cold (283.6s in v15.6) → 398 ms cached (75× faster than NAX cold, 713× faster than v15.6)**.

### Metal 4.0 Hardware Neural Accelerator (`NAX`) Batched Prefill (`v16.0`)

Through `v15.6`, our decode path was pinned to 99.1% of DRAM peak, but **cold prefill** still reused the `chunk = 8` decode loop (`~247 tok/s`, `4.4s` on 1.1K prompts, `283.6s` on 49K) — nearly `9×` slower than `inkling2-mlx`'s `2,220 tok/s`.

In `v16.0` (`EXP-122`–`EXP-130`), we built a dedicated **Metal 4.0** prefill kernel library ([`engine/v16_prefill_kernels.metal`](../engine/v16_prefill_kernels.metal), compiled at `MTLLanguageVersion4_0` using `#include <metal_tensor>` and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`) that targets Apple M5 Max's **Hardware Neural Accelerators (NAX)** via `mpp::tensor_ops::matmul2d`:

1. **Breaking the ~14 TFLOPS Legacy ALU Ceiling:** Our first zero-spill batched prefill (`PF-002`) used Metal 3 `simdgroup_float8x8` MMA and immediately plateaued at **`719–801 tok/s`** (~12–14 TFLOPS on legacy GPU ALUs). Switching to Metal 4.0 `mpp::tensor_ops::matmul2d` unlocked Apple M5 Max's dedicated **NAX matrix engines (47.4 TFLOPS FP16→FP32, 57.0 TFLOPS FP16→FP16)** — jumping single-chunk throughput `3.5–4.8×` to **`1,841 → 2,963 tok/s`**.
2. **Zero-SMEM Activation Streaming (`device half` Left + `8 KB` `sh_W` Right):** Instead of staging both `X` and `W` in threadgroup memory, `k_gemm_q4a_nax`, `k_fused_qkv_q4a_nax`, `k_loop_down/apply_q4a_nax`, and `k_moe_gu/dn_nvfp4a_nax` bind activations directly as `tensor<device half, dextents<int, 2>, tensor_inline>`. The NAX async tensor-load unit streams `X` straight from L2/SLC while on-the-fly `Q4A`/`NVFP4A` dequantization fills a tiny `8 KB` `sh_W` tile (`64 × 64 half`), sustaining high occupancy across all 40 cores.
3. **Single-Dispatch Fused QKV, Parallel ShortConv/MegaQKVR, & Packed-Half MoE (`64×64` Work Tiles):** We fused all 6–8 attention projections into one NAX dispatch (eliminating 336 barriers), made ShortConv and MegaQKVR 100% parallel across all `B` tokens (`0.82 ms` and `0.55 ms` across 48 layers), and packed MoE tokens per active expert into contiguous `half` buffers (`X_pack`, `H_pack`, `Y_pack`) with adaptive `16/32/64 × 64 × 64` NAX tiles.
4. **Zero-`sh_Q` `BQ=64, BKV=32` NAX Tiled FlashAttention (`k_flash_attn_prefill_nax`):** `k_mega_qkvr_prefill` writes pre-scaled `Q` directly in head-major `[24, B, 128] half` layout so FlashAttention streams `Q` straight from L2 via NAX tensor loads with zero `sh_Q` shared memory, fusing 3:1 GQA, SWA ring-buffer addressing (`swa_cap = 1792`), RelBias (`dist < 1024`), sink, online softmax, and output sigmoid gating — cutting 48-layer attention by `3.3–5×` (`72.2 → 14.1 ms` at `ctx=2048`).
5. **Balanced `PREF_MAX_B = 640` Chunking + Last-Token LM Head:** Balancing chunk sizes across up to `640` tokens/chunk amortizes all 48 logical passes while avoiding wasted tail chunks. Result: **`2,486.2 tok/s`** live server (`435.6 ms` on 1.1K `LONG_DOC`), **`2,531.1 tok/s`** CLI, **`2,962.6 tok/s`** single 640-token chunk, **`2,162 tok/s`** at 4.3K, **`1,953 tok/s`** at 17K, and **`1,592 tok/s`** (`29.9s`) at 47.6K — **10.1×–16.5× faster than `v15.6` and +12% faster than `inkling2-mlx` (`2,220 tok/s`)**, with bit-exact decode (`hash=be13d40c02262cc3`).

---

## 3. Squeezing 99.1% of M5 Max DRAM Bandwidth (`529.7 / 534.6 GB/s`)

Even after eliminating the 12,658-dispatch bottleneck and quantizing dense weights to 16B-aligned split-scale `Q4A`, MoE accounted for **~60% of every forward pass**. Our initial `NVFP4` MoE kernels hit `418.7 GB/s` (Gate+Up) and `358.5 GB/s` (Down) — leaving ~25–33% of M5 Max bandwidth on the table. Two hardware-aware layout changes closed that gap completely with **100% bit-exact math** (`hash = 9832f56606f04215`):

### 1. 128B-Aligned Split `NVFP4A` + Gate/Up Interleaving
Native GGUF `block_nvfp4` stores 64 weights as 36 bytes (`32B nibbles + 4B UE4M3 scales`). Because `36` is not a power of two, 32 contiguous SIMD lanes reading subblocks straddle cache lines with non-coalesced holes, and `Gate[r]` and `Up[r]` sit `1.49 MB` apart in memory.

At model load (~630 ms on GPU via `k_repack_nvfp4a_gu` / `k_repack_nvfp4a_dn`), we repack all 48 MoE tensors into:
- Contiguous 8-byte `uint2` nibble arrays (`16` weights/subblock → 32 lanes read **256 contiguous 128B-aligned bytes = 2 exact cache lines, zero holes!**)
- Separate 1-byte `uint8_t` scale arrays
- **Interleaved `Gate[r]` and `Up[r]` rows** placed `1,152 B` apart instead of `1.49 MB` apart, eliminating TLB and DRAM row-buffer thrashing.

### 2. 100%-Lane Tail-Packing
Inkling-2-Mini's hidden sizes are `D = 2304` (`144` subblocks of 16 weights) and `FF_EXP = 1152` (`72` subblocks of 16 weights). Neither `144` nor `72` is divisible by Apple GPU's 32-lane SIMD width!
- Naive `for (sb = lane; sb < 144; sb += 32)` runs 4 full iterations (`0..127`), then wastes **16 of 32 SIMD lanes (50% idle)** on the tail `128..143`!
- In Down (`nsb = 72 = 2×32 + 8`), the tail `64..71` wastes **24 of 32 SIMD lanes (75% idle)** on every single row!

Because each simdgroup already computes **2 rows** in Gate+Up (`row0, row0+1`) and **4 rows** in Down (`row0..row0+3`), we packed the tails horizontally across all 32 lanes:
- **Gate+Up tail:** lanes `0..15` process `row0`'s 16 tail subblocks while lanes `16..31` simultaneously process `row0+1`'s 16 tail subblocks (**32/32 lanes active = 100%!**).
- **Down tail:** lanes `0..7`, `8..15`, `16..23`, `24..31` process `row0`, `row0+1`, `row0+2`, `row0+3`'s 8 tail subblocks simultaneously (**32/32 lanes active = 100%!**).

Result: **Down jumped from `358.5 → 463.1 GB/s` (`4.60 → 3.56 ms`)** and **Gate+Up hit `529.7 GB/s` (99.1% of hardware peak!)** — bit-for-bit identical output.

### 3. Register Pressure Matters More Than Wider Batching (`MAX_B = 8` vs `MAX_B = 16`)
In `v15.5` (`EXP-118`), we built 2-tile `8×16` MMA kernels (`engine/v15_fast_dense.metal`) and widened `MAX_B` from `8` → `16` to support 15-token N-gram bursts and `2×` DSpark chaining. To our surprise, throughput **dropped by ~25%** across the board (`166.8 → 132.9 tok/s`).

Profiling pinpointed the exact cause: expanding per-thread accumulator arrays in `k_moe_gu_nvfp4a_dedup`, `k_moe_dn_nvfp4a_dedup`, `k_moe_router_v12`, and `k_loop_down_q4a_fc` from `[8]` → `[16]` pushed live registers past Apple M5 Max's zero-spill register file budget, causing thread-local memory spills and halving SIMD occupancy on every single `B = 2..8` step! Reverting to zero-spill `MAX_B = 8` immediately restored full bandwidth.

---

## 4. Speculative Decoding on Unified Memory

Speculative decoding on Apple Silicon behaves differently from H100s because decode is strictly memory-bandwidth bound and MoE batch verification scales with the **number of unique experts activated across the batch**. Four innovations turned DSpark from a `1.35×` speedup (`llama.cpp`) into a **`2.0–3.1×` lossless multiplier**:

### 1. 28.8 MB SLC-Resident Algebraically Folded Markov Head
DSpark proposes up to 7 draft tokens using a 3-layer Transformer (`B = 8`, non-causal attention over anchor + 7 mask slots) followed by a sequential **rank-256 Markov RNN head** that adds a token-conditioned bias to each step's 200K-vocab logits:

$$\text{logits}_s = \underbrace{W_{\text{out}} h_s + b_{\text{fold}}}_{\text{computed once for all } k \text{ steps}} + \underbrace{(W_{\text{out}} W_{\text{joint}})}_{M \in \mathbb{R}^{200058 \times 256}} z_s$$

Naively projecting through `W_out` (`260 MB`) on each of the 7 sequential Markov steps would cost `7 × 0.7 ms = 4.9 ms`. Instead, we precompute `M = W_out · W_joint` once at startup in `Q4_0` (**28.8 MB total** — fits cleanly inside Apple M5 Max's **System Level Cache**!). Each sequential Markov step reads `M` from SLC in **0.087 ms** (`0.60 ms` for all 7 steps!). Pairing this with **Fused DSpark `k_add_rms_multi`** (`-6` dispatches/step) and **`Q2_S32` DSpark Base Logits** (`--dspark-lm-q2 1`, cutting the one-time base projection from `260 MB → 178 MB` with zero effect on target weights) brought total DSpark drafting down to **`~1.65 ms/step`**.

### 2. `SafeHighK 8/2` Asymmetric Free-Reuse Routing
Why does verifying `B = 5..8` tokens on a 128-expert Top-8 MoE get expensive? With exact Top-8 on every draft token, `B = 5` activates ~24–28 unique experts (~3.2× the MoE bytes of `B = 1`).

Earlier (`v11–v12`), we tried giving draft tokens only their Top-1 expert (`Asym1`) plus free reuse from the anchor's Top-8. It was blazingly fast — and **completely destroyed multi-step reasoning (`1/28`!)**. Why? Even though verification checks exact argmax, **accepted draft tokens keep their KV cache entries written during the verify pass**. Computing an accepted token's KV states through only 1–2 experts instead of 8 subtly poisons the KV cache over hundreds of chain-of-thought tokens!

**`SafeHighK` (`k_moe_router_v12`) fixes this cleanly:**
- The **anchor token (`b = 0`)** ALWAYS executes its **exact `Top-8`** experts (`100%` untouched).
- Each **draft token (`b >= 1`)** guarantees its own **`Top-k_draft`** (`k_draft = 2` or `3`) experts AND receives **any of its remaining `Top-8` experts that are already in the batch union FOR FREE** (typically 4–6 of its Top-8 experts execute at zero extra DRAM cost!).

### 3. Constant-`B` Adaptive 2-Branch Speculative Tree
When DSpark's top-1 vs. top-2 logit margin at position `p0` is low (`margin < 1.5`), DSpark is roughly 50/50 between its top two candidates. Our 2-branch tree swaps the lowest-probability tail token of Branch A for Branch B's runner-up at **zero extra `B` and zero extra MoE DRAM** (reusing the already-computed base logits at `0.06 ms`), with tree-masked attention and a single-dispatch GPU KV/`tfeats` compaction kernel (`k_compact_tree_kv`, `k_compact_tfeats`) if Branch B wins (~20–26% rescue rate on uncertain steps!).

### 4. Calibrated Expected-Speedup `Optimal-K` Scheduler (`v15.2–v15.6`)
With `SafeHighK 8/2`, why did fixed `n_draft = 4` (`v14.5`) score `24/28 (85.7%)`, while `v15.6` with **`Optimal-K` (`--n-draft 7 --tau -1`)** jumped to **`26/28 (92.9%)` with `0/31` degenerates** AND ran faster (`147.74` vs `141.98 tok/s`, `162.7s` vs `205.9s` wall)?

We empirically measured M5 Max's exact verification latency law:
$$T_{\text{verify}}(B) = T_{\text{base}} + \sum_{j=1}^{B-1} c_j \approx 10.10 + 1.85 \cdot \alpha_{\text{dk}} (B - 1)\text{ ms}$$
and calibrated DSpark's logit-gap acceptance probability `p(m) = 1 / (1 + exp(-(m - 1.80) · 0.65))`. On every step, `pickOptimalDraftPlan()` chooses `(k_a*, k_b*) ∈ [1..7] × {0, 1}` maximizing expected throughput `E[committed] / T_step(1 + k_a + k_b)`:
- **On hard reasoning pivots** (low DSpark margins), `Optimal-K` automatically shrinks the batch to **`B = 2..3`**, keeping KV cache precision sharp (yielding **6/6 Math, 5/5 Logic, 7/8 `high` effort, 0/31 degenerates**!).
- **On high-confidence spans** (code, boilerplate, JSON, math derivations), `Optimal-K` bursts up to **`B = 6..8`** — reaching **230.1 tok/s** peak!

---

## 5. What Didn't Work — And the "10× Mirage"

One of the most valuable lessons from this project is **how badly short-prompt benchmarks can mislead you** — and why we insist on evaluating every candidate on our full 31-task multi-reasoning suite ([`bench/thorough_eval.py`](../bench/thorough_eval.py)) before promoting it.

![Apples-to-Apples Multi-Reasoning Quality Audit](assets/04_domain_effort_accuracy.png)

### The 10× Mirage (`EXP-070` / `EXP-104`)
Midway through Track D (`v11.6–v12.1`), stacking All-24 2-bit MoE (`Q2_S16`) + `Asym1` Top-1 draft routing + confidence-weighted softcap relaxation (`d = 3.25`) reached **`323.0–339.8 tok/s` (9.5–10.0× base, 430.9 tok/s peak)** and **passed** our 4-prompt short-generation harness (`eval_harness.py`). When we built the 31-task multi-reasoning suite (coding execution tests, Olympiad/modular math, FSM logic, strict IFEval, long-context needle retrieval, tool calling across `none`/`low`/`high` reasoning), that `340 tok/s` configuration collapsed to **`0/28 (0.0%)` with 20 degenerate loops**.

### Zero-LUT Hadamard-Rotated MoE (`HAD64-Q2U_S16`, `3.00 bpw`, `10.1+ dB`)
In `v15.0–v15.6`, we explored whether modern orthogonal rotation (64-pt Rademacher + Fast Walsh-Hadamard Transform, `engine/v15_vq_kernels.metal`) could compress the 12 looped Core MoE layers (75% of all MoE compute) below 4 bits without hurting reasoning:
1. **256-entry LUT Vector Quantization (`VQ4`/`VQ3`) failed on speed**: both `constant` cache and `threadgroup` SRAM LUTs serialized on Apple GPU (`18.2–31.2 ms` vs `NVFP4A`'s `18.25 ms`).
2. **Zero-LUT `HAD64-Q2U_S16` (`3.00 bpw`, 2-iter exact alternating least squares)** eliminated LUTs entirely using vectorized `uchar4 → half4` math, folding `W_scale · 16384` into `half d` to prevent FP16 overflow. It ran fast and **passed 6/6 (100%) on our 6-task hard canary at `180.6 tok/s` (`code_rle = 240.5 tok/s`)** — yet when audited on all 31 tasks, it scored **`23/28 (82.1%)` with 2 degenerates** at `158.31 tok/s` (`186.5s` wall).
3. **Key researcher takeaway:** Inkling-2-Mini's 3-pass looped Core feeds each layer's quantization error back through the same 12 physical layers three times. Even `10.1+ dB` Hadamard 3-bpw weights amplify enough drift across 36 looped Core passes to drop deep reasoning by ~10 percentage points. Preserving `4.5 bpw NVFP4A` on all 24 layers is essential for `≥ 92.9%` quality.

### Summary of Negative Results (All Logged in `results.tsv`)

| Experiment / Idea | Hypothesis | Measured Outcome | Root Cause |
| :--- | :--- | :--- | :--- |
| 256-entry LUT VQ (`VQ4`/`VQ3`) | 2.5 bpw codebook compression | `18.2–31.2 ms` (slower than 4-bit!) | Divergent constant-cache serialization & 32-bank SMEM conflicts on Apple GPU |
| 3-Bit Bit-Planar (`NF3_S16` / `HAD64-Q3U`) | 3.25–3.50 bpw, 14.5–16.3 dB SQNR | `11.53 ms` MoE (vs `9.75 ms` NVFP4A) | 3 separate memory streams (`q2+q1+d`) + bit-merge ALU slower than 2-stream 4-bit |
| `MAX_B = 16` + `2×` DSpark Chaining | Amortize dense layers over 16 tokens | `-25%` speed (`132.9` vs `166.8 t/s`) | `float[16]` accumulator arrays spilled registers; Wave 2 lacked target KV for `+0..+6` |
| `Core-12 HAD64-Q2U_S16` (`3.00 bpw`) | Cut Core MoE bytes 33% | `158.3 t/s`, **`23/28 (82.1%)`** | 3-pass Core loop amplifies sub-4-bit error on hard coding/math/logic |
| `SafeHighK 8/1` / `Asym1` Top-1 Drafts | Slash unique MoE experts ~50% | `1/28`–`4/6` reasoning collapse | Accepted drafts poison KV cache with 1-expert approximations |
| Zero-SMEM L1 `QKV`/`Wo` & 4-TG Loop RMS | Avoid SMEM barriers | QKV `1.82→2.35 ms`, Loop `1.40→4.55 ms` | L1 thrashing (`48 KB > 32 KB`) and severe GPU under-occupancy (4 TGs on 40 cores) |
| 2-bit Attention (`attn-q2 3`) & LM Head | Shrink dense weights 2× | `2/6` canary (3 degenerates) | Attention scores and 200K-vocab logit margins cannot tolerate 2-bit quantization |

---

## 6. Fair Comparison With Comparable Apple Silicon Projects

To present an honest, apples-to-apples picture, we separate **direct measurements on this exact M5 Max** from **published community benchmarks** on comparable Apple Silicon projects (which use different prompt suites, quantizations, and hardware SKUs):

![Prefix KV Cache Speedup and Fair Apple Silicon Ecosystem Comparison](assets/05_prefix_kv_cache_and_ecosystem.png)

| Project / Runtime | Target Weights & Speculation | Decode Speed (M5 Max) | 31-Task Core Acc | Context & KV Reuse | Primary Tradeoffs & Strengths |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`InklingMetal4 v17.0` (This Repo)** | Surgical `Q4A` + Bit-Exact `NVFP4A` + GPU Folded DSpark + `SafeHighK 8/2` + `Optimal-K` + **Metal 4 NAX Prefill & Vision** | **146.8–147.7 tok/s mean** (**221–230 peak**) *(measured)* | **26/28 (92.9%), 0 deg** (**`146.2s` wall**) | **262K** + **`2,486 tok/s` cold prefill** + **`20 ms` NAX vision** + 3-tier prefix cache | Fastest **decode** (**2.30×** MLX, **3.21×** `llama.cpp`), **cold prefill** (**+12%** over MLX), and **native Metal 4 vision** (`mmproj`, zero deps); model-specific engine |
| **`InklingMetal4 v14.5` (This Repo)** | Same decode engine with `SafeHighK 8/3` + fixed `n_draft=4` + Tree | **136.0 tok/s mean** (**242.8 peak**) *(measured)* | **27/28 (96.4%), 1 deg** (`171.1s` wall) | **262K** + 3-tier exact prefix cache | Highest accuracy option (+1 task on Coding/IFEval) at ~8% lower decode speed |
| **`MLX` 4-bit Plain (`internet-projects/inkling2-mlx v0.2.8`)** | `netprojects/Inkling-2-Mini-MLX-4bit` (affine 4-bit, fastest MLX build) | **64.2 tok/s mean** (**65.0 peak**) *(measured)* | **25/28 (89.3%), 1 deg** (`399.1s` wall) | **1M native** + `2,220 tok/s` cold prefill + continuous batching | Fast cold prefill (`2,220 tok/s` measured on 1.1K doc), full **vision (`mlx-vlm`)**, `16.8 GB` footprint, broad model ecosystem |
| **`MLX` 4-bit + DSpark (`inkling2-mlx v0.2.8`, block 4, auto-off)** | Same + bundled `mtp.safetensors` (`--draft-kind dflash --draft-block-size 4`) | **63.6 tok/s mean** (**84.7 peak**) *(measured)* | **25/28 (89.3%), 1 deg** (`396.5s` wall) | **1M native** + continuous batching | Auto-off disables DSpark on hard reasoning (full Top-8 verify is bandwidth-heavy on unified memory) and engages on code/tool calls (`70–85 tok/s`) |
| **`llama.cpp` (`llama-server` Metal)** | Unsloth `UD-Q8_K_XL` + DSpark `n=3` (or base) | **46.0 tok/s** (34.1 base) *(measured)* | **24/28 (85.7%), 2 deg** (`607.0s` wall) | **262K** + prompt cache | Cross-platform, full **vision (`mmproj`)** support, supports hundreds of models; suffers 12,658-dispatch overhead on Inkling's looped MoE |
| **`ARahim3/mlx-dspark`** | MLX DSpark / DFlash for Qwen & Gemma families | **1.4×–2.8×** lossless speedup over MLX base *(community reported)* | Lossless (exact verify) | Prefix caching + OpenAI/Anthropic API | Great general-purpose MLX DSpark reference; independently observed the exact same unified-memory draft-block length constraint we solved with `Optimal-K` |
| **`mistral.rs` / Ollama / LM Studio** | General-purpose Rust/Metal or MLX/llama.cpp routing | Tracks underlying MLX or `llama.cpp` backend | Tracks backend | Standard prefix caching | Turnkey UX, multi-model management, and continuous batching; no bespoke looped-MoE fused kernels |

**Why did `MLX + DSpark` (`63.6 tok/s`, `396.5s` wall) tie `MLX Plain` (`64.2 tok/s`, `399.1s` wall) while `InklingMetal4 v16.0` hit `146.8–147.7 tok/s` (`146.2s` wall — 2.71× faster)?**
Our direct apples-to-apples run confirms what the `inkling2-mlx` authors themselves noted in their release notes: once plain MLX decode is fast, verifying a 4-token speculative block through all 48 looped MoE layers with full Top-8 routing costs too much DRAM bandwidth on unified memory, so MLX's `auto-off` turns drafting *off* during free-form reasoning and only benefits on repetitive code/tool syntax (`70–85 tok/s`). `InklingMetal4 v16.0` breaks through that barrier on *both* sides simultaneously: (1) `128B NVFP4A` + `100% SIMD Tail-Packing` saturates 99.1% of M5 Max DRAM peak while `SafeHighK 8/2` trims speculative MoE traffic ~25% without poisoning Slot 0's KV cache, and (2) the 28.8 MB SLC-resident Folded Markov drafter + `Optimal-K` makes speculation pay off across every reasoning tier — while Metal 4.0 Hardware Neural Accelerators (`mpp::tensor_ops::matmul2d`) push cold prefill to **`2,486 tok/s`** (`+12%` faster than MLX's `2,220 tok/s`).

**Bottom line on fairness:** If you need **1M native context**, continuous multi-request batching, or broad multi-model support, **`inkling2-mlx` / `mlx-vlm`** and **`llama.cpp`** are fantastic choices. If you want the **fastest end-to-end Inkling-2-Mini inference on Apple Silicon — cold prefill (`2,486 tok/s`), steady-state reasoning/coding decode (`147 tok/s` mean, `230 tok/s` peak), and native `20 ms` Metal 4 vision (`mmproj`)** — with higher verified accuracy (`92.9%` vs. `89.3%` MLX / `85.7%` `llama.cpp`), `0/31` degenerates, and `4.8–398 ms` multi-turn KV reuse, `InklingMetal4 v17.0` delivers **2.71× faster end-to-end wall time than MLX** and **4.15× faster than `llama.cpp`**.

### Industry-Standard Benchmark Verification (`GSM8K`, `HumanEval`, `MMLU-Pro`)

As an independent sanity check against overfitting to our internal 31-task suite, we evaluated both `InklingMetal4 v15.6` and `llama.cpp` + DSpark (`UD-Q8_K_XL`) on three public industry-standard benchmarks (`effort=low`, `max_tokens=2048`, identical prompts and graders via [`bench/standard_evals.py`](../bench/standard_evals.py)):

| Public Benchmark (50 tasks each, `effort=low`) | `llama.cpp` + DSpark (`UD-Q8_K_XL`) | **`InklingMetal4 v15.6` (Default)** | Quality Delta | Decode Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **GSM8K** (`openai/gsm8k` test) | 49/50 (98.0%) · 44.6 t/s · 273.6s | **49/50 (98.0%) · 143.2 t/s · 107.2s** | **0.0% (tie)** | **3.21×** |
| **HumanEval** (`openai_humaneval`, `pass@1`) | 49/50 (98.0%) · 47.5 t/s · 489.9s | **48/50 (96.0%) · 154.7 t/s · 205.0s** | **-1 task** | **3.26×** |
| **MMLU-Pro** (`TIGER-Lab/MMLU-Pro`, 10-choice) | 34/50 (68.0%) · 38.3 t/s · 942.4s | **34/50 (68.0%) · 117.0 t/s · 368.1s** | **0.0% (tie)** | **3.05×** |
| **Combined (150 public tasks)** | **132/150 (88.0%) · 1,705.9s** | **131/150 (87.3%) · 680.3s** | **-0.7%** | **3.18× mean / 2.51× wall** |

Across 150 public math, code, and 10-choice reasoning tasks, `v15.6` matches `llama.cpp` (`131/150` vs. `132/150`, with exact ties on both GSM8K and MMLU-Pro) while decoding **3.05×–3.26× faster** (`2.51×` faster end-to-end wall time). On `effort=none`, `v15.6` also scored `143/164 (87.2% pass@1)` across the full canonical HumanEval-164 suite at `181.4 tok/s`.

---

## 7. Why We Stopped at ~148 tok/s Mean (230 tok/s Peak) — And What Would Reach a True Quality-Preserving 10×

Our original moonshot target was **10× (`340.5 tok/s`)**. Why is `~148–160 tok/s` mean (`230+ tok/s` peak) the honest, hard physical ceiling for **quality-preserving (`≥ 92.9%`)** inference on this machine?

Do the roofline math for one verification step of Inkling-2-Mini at `B = 5`:
- **Active weights read per step (`NVFP4A` + `Q4A`):** `~2.6 GB` (48× MoE unique experts + 48× Attention/Loop + 200K LM head)
- **Theoretical minimum DRAM time at `534.6 GB/s`:** `2.6 GB / 534.6 GB/s = 4.86 ms` (and with `B = 5` unique-expert fan-out across 48 logical layers, actual MoE + dense + DSpark minimum is **`~14–15 ms/step`**)
- **Actual measured step time (`v15.6`):** **`~14.8 ms/step`** — we are already within **~10% of the physical speed of light** for these exact weights!

To push a *quality-preserving* `Inkling-2-Mini` to **340+ tok/s (10×)** would require one of three changes *outside* pure inference-engine engineering:
1. **Higher-acceptance drafting (`mean_len ≥ 5.2`)**: e.g., a deeper or domain-distilled DSpark drafter trained on target trajectories so average accepted length doubles from `~2.5` → `5.2+`.
2. **Quantization-Aware Training (QAT) / Native 2–3 bit Looped Core**: training the 3-pass looped Core specifically for `2.5–3.0 bpw` weights (or fewer active experts `top_k = 4` during training) so post-training sub-4-bit drift disappears.
3. **Higher memory bandwidth hardware**: running this exact engine on an **M-series Ultra (~1,000+ GB/s)** would immediately scale `148 tok/s` → **`~270–300+ tok/s` mean (`420+ tok/s` peak)** with zero quality loss!

---

## Reproducibility & Full Audit Trail

Every single number and chart in this document is backed by checked-in artifacts in this repository:
- **137-experiment Autoresearch ledger:** [`results.tsv`](../results.tsv)
- **Full chronological lab log:** [`EXPERIMENTS.md`](../EXPERIMENTS.md)
- **22 complete 31-task evaluation JSONs (every prompt, response, reasoning trace, and timing — including direct `llama.cpp`, `MLX`, and `v16.0` runs):** [`results/eval_v2_*.json`](../results/)
- **Chart generation script:** [`scripts/generate_charts.py`](../scripts/generate_charts.py) (`make charts`)
