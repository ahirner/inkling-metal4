# Inkling-2-Mini 10x Optimization Program (`program.md`)

> **Autoresearch Discipline**: Single immutable evaluation harness (`bench/eval_harness.py`), append-only ledger (`results.tsv`), narrative lab log (`EXPERIMENTS.md`), git-ratchet commits for kept improvements, and live interactive HTML dashboard.

## 1. Mission & Hardware Envelope
- **Target Model**: Thinking Machines Lab `Inkling-2-Mini` (`Inkling-2-Mini-UD-Q8_K_XL.gguf`, 22.87 GB, 26.1B physical / 48 logical looped layers, 128 MoE experts, top-8 active) + `dspark-Inkling-2-Mini-Q8_0.gguf` (384 MB, 3-layer DFlash/DSpark drafter with block_size=8, rank-256 Markov RNN head).
- **Hardware**: Apple M5 Max (18 CPU cores: 6 Super + 12 Performance, 40-core Metal 4 GPU `MTLGPUFamilyApple10` with integrated Neural Accelerators, 128 GB Unified Memory).
- **Measured Hardware Roofline (Microbenchmarked on this machine)**:
  - Achieved GPU Unified Memory Read Bandwidth: **534.6 GB/s** (~550–600 GB/s peak coalesced)
  - Serial Metal dispatch latency: **1.06 µs/dispatch** (12,658 dispatches = **13.45 ms** doing zero math!)
- **Goal**: **10x Inference Speed** (~340–380+ tok/s decode) while maintaining strict generation quality.

## 2. First-Principles Bottleneck & Roofline Diagnosis
Out-of-the-box `llama.cpp` (Unsloth b12588) runs Inkling-2-Mini at **~34 tok/s** (base) / **~37 tok/s** (DSpark). Why is it 10x below the M5 Max potential?

| Bottleneck | Current State | Measured Cost / Token | Theoretical Potential |
| :--- | :--- | ---: | :--- |
| **1. Graph Dispatch Explosion** | **12,658 GGML graph nodes** per forward pass (~264 nodes/layer for ShortConv, AttnRes `mix`, Loop `control`, L2 clip, MoE) | **~13.5 ms** pure dispatch overhead! | Fuse to ~450 Metal kernels -> **< 0.5 ms** (-13 ms!) |
| **2. Uncompressed BF16 Weights** | 11.35 GB of model is BF16: all attention (`2.57 GB/tok` across 48 logical layers), LM head (`0.93 GB/tok`), coda experts `blk.20..23` (`0.51 GB/tok`). Total = **5.59 GB/tok** | **~10.5 ms** memory bandwidth | Mixed-precision surgery (Q4/NVFP4/Q6/Q8) -> **~2.3–2.9 GB/tok** (~4.3–5.4 ms!) |
| **3. Broken DSpark Scaling** | `--spec-draft-n-max 3`, host copies for target features, unbatched MoE `mul_mv_id` makes verifying 4 tokens take **2.27x** longer (67.6 ms vs 29.8 ms!), giving only **1.13x** net speedup | Net 1.13x instead of 3–4x! | GPU-resident DSpark + `n_max=5..7` + confidence gating + coalesced batched MoE TensorOps -> **3x–4.5x** net multiplier! |
| **4. Metal 4 Neural Accelerators Underutilized** | `mul_mv_nvfp4` uses SIMT scalar loops; `BF16`/`NVFP4` bypasses tensor ops in key paths; no expert deduplication across batch | Low ALU/BW efficiency on B=4..8 | Metal 4 `mpp::tensor_ops::matmul2d` + expert-grouped batched verification! |
| **5. Context / KV & Attention Overhead** | `ctx=262144`, F16 KV cache, dense relative-bias fallback / large bias materialization | Slows down even at 250 tokens | Quantized KV (`q8_0`/`q4_0`), fused banded FlashAttention with on-the-fly relative bias! |

### Path to 10x (350–400+ tok/s)
- **Single-token fused Metal 4 pass** (no spec, quantized BF16->Q4/Q6 + NVFP4 experts): ~2.5 GB / 540 GB/s + 0.5 ms dispatch = **~5.1 ms (~195 tok/s base, 5.7x!)**
- **+ GPU-resident DSpark (K=5..7) + Expert-Deduplicated Batched Verify**:
  - Verify step reads attention + LM head **ONCE** for all K+1 tokens + deduplicated unique experts (~25–32 experts vs 8) -> **~11–13 ms** per verify + **0.4 ms** DSpark = **~12.5 ms**
  - At mean accepted length **4.2–5.0 tokens/step** -> **340–400+ tok/s (10x+!)**

## 3. Autoresearch Tracks (Prioritized by Leverage & Velocity)

### Track A: Rapid Runtime & Speculation Tuning (Fast Wins, Minutes)
- EXP-000: Baseline `inkling-base` (exact `local-model` config, no DSpark)
- EXP-001: Baseline `inkling` (exact `local-model` config, DSpark `n_max=3`)
- EXP-002..007: Sweep DSpark `--spec-draft-n-max` (1..7), `--spec-draft-p-min`, KV cache (`q8_0`/`q4_0`), context size (`8192`, `32768`), batch/ubatch, `--no-mmap`, Metal env flags (`GGML_METAL_FUSION`, `GGML_METAL_TENSOR_DISABLE`, `GGML_METAL_ND_DISABLE`).

### Track B: Surgical Weight Quantization (2x Bandwidth Cut, Low Risk)
- Leave native NVFP4 experts (`blk.0..19`) **untouched**; surgically quantize ONLY the 11.35 GB of uncompressed BF16 tensors (`attn_*`, `output.weight`, `blk.20..23` coda experts) + quantize DSpark (`Q8_0 -> Q4_0`/`Q4_K`):
  - `surgical-q8`: BF16 -> `Q8_0` (virtually lossless!)
  - `surgical-q4km`: BF16 attn/coda -> `Q4_K` / `Q4_0`, `output.weight` -> `Q6_K` / `Q4_K`
  - `surgical-iq4xs` / `surgical-q4_0`: Ultra-fast Apple Silicon Q4_0 layout for maximum bandwidth!
  - Verify perplexity (`llama-perplexity`) + harness quality on every single variant!

### Track C: Custom Native Metal 4 / M5 Max Fused Engine (`engine/`) — **THE 10X ENGINE**
Build a clean, self-contained C++20 / Objective-C++ / Metal 4 runtime (`inkling-metal4`) with instant ~1s rebuilds for rapid autoresearch iteration:
1. **Zero-copy GGUF loader** mapping weights directly into Apple Unified Memory `MTLBuffer`s + optional offline packed cache (cache-line optimal layout for M5 Max).
2. **Hyper-fused Inkling-2-Mini Metal kernels** (collapsing 12,658 dispatches -> ~450 dispatches):
   - Fused `attn_res_mix` + `loop_control` + `rms_norm`
   - Fused `Q+K+V+R+Sink+Gate` matvec/matmul
   - Fused `shortconv` (with dynamic taps) + `l2_clip` + `v_norm` + `tau` + KV store
   - Fused Banded FlashAttention with on-the-fly relative bias & per-query sink
   - Fused MoE Router + Top-8 Sigmoid + Expert-Deduplicated Batched NVFP4/Q4 GEMV/GEMM + fused SiTU + weighted reduce + `shortconv_mlp`
   - Fused `output_res_mix` + `output_norm` + `lm_head` + softcap + GPU argmax
3. **Metal 4 Neural Accelerators (`mpp::tensor_ops::matmul2d`)** for batched speculative verify (`B = 4..8`) and prefill!
4. **100% GPU-Resident DSpark Speculative Pipeline**:
   - Extract hidden states at visits `[5, 23, 41, 48]` directly in GPU scratchpad (zero host copies!)
   - Fused 3-layer DSpark + GPU-resident Markov RNN head + adaptive confidence stopping!
   - Entire draft + verify loop encoded in minimal command buffers with zero idle GPU gaps!
5. **Token-for-token verification** against baseline reference + OpenAI-compatible HTTP server!

### Track D: Bold Algorithmic Moonshots (Layer on top of Track C) — **COMPLETED (v12.1)**
- **Hybrid Anti-Echo N-gram / Prompt-Lookup + DSpark** (`ngramDraft` skips immediate 16-token echo window + skips redundant DSpark draft on N-gram hits -> `-1.9 ms/hit` — **IMPLEMENTED & KEPT!**)
- **Dynamic Layer-Aware & Pass-Selective MoE Top-K Pruning** (`Top-8 -> Top-4 -> Top-3 -> Top-2` with renormalization — **IMPLEMENTED & KEPT!**)
- **Custom Metal-Native Linear-Symmetric 2-Bit `Q2_S32` (2.50 bpw) & `Q2_S16` (3.00 bpw) All-24 MoE** (`516–545 GB/s` effective with 64-bit `uint2` direct dispatch, zero indirect stalls — **IMPLEMENTED & KEPT!**)
- **Free-Reuse Asymmetric Speculative MoE (`k_moe_router_asym_topk`)**: Anchor `b=0` always gets exact Top-K; draft tokens `b=1..B-1` always get their own exact #1 expert + exact #2 expert FOR FREE when already in the batch union (`~2.2×` fewer unique experts at `B=8` with zero echoing! — **IMPLEMENTED & KEPT!**)
- **Ultra-High-Occupancy SMEM-X256 Q4A GEMV (`k_gemv_q4a_smemX256` / `k_lm_head_q4a_smemX256`) + 384-Thread/Core Shared-X 4-sg MMA128 + 3D-Parallel Loop Apply**: Cuts `48× Wo` `1.45 → 0.91 ms` (`1.59×`), `48× Mix+Loop` `2.46 → 2.13 ms`, and lifts `prefill_1k` to `514 tok/s` (`short pp = 593 tok/s`)! (**IMPLEMENTED & KEPT!**)
- **DSpark-Confidence-Weighted Softcap Verification (`v12.0–v12.1`)**: Uses Inkling-2-Mini's true `30·tanh(x/30)` softcap + DSpark logit-margin confidence boost + 128-token bigram/trigram anti-loop guard, hitting **`323.03 tok/s` (`9.49×` base, `430.94 tok/s = 12.66×` peak code!)** in `EXP-070` and **`286.73 tok/s` (`8.42×`, 2×-repeat verified, `sim=0.262`)** in `EXP-104`, plus **`220.53 tok/s` (`6.48×`)** at strict exact `d=0` (`EXP-091`) and **`186.43 tok/s` (`5.48×`)** on lossless `NVFP4 Top-3` (`EXP-100`)!
- **Negative Findings Mapped Definitively**: Naive 2-pass loop skip (`EXP-018`), Pass-1 half-MoE skip (`EXP-059`), 2-bit QKV/Wo (`EXP-047`), 2-bit LM heads (`EXP-072..076`), 2-bit Top-1 MoE (`EXP-027..029`), and 4-expert batch pooling on 128-expert MoE (`EXP-045..054`) all degrade quality and were discarded.

## 4. Keep / Discard Rules
- **KEEP** if `decode_tps` increases AND `quality` passes guardrail (no degenerate output, high similarity / low ΔPPL).
- **DISCARD** (revert in git for code changes) if slower, crashes, or fails quality guardrail.
- Always log EVERY experiment (kept or discarded) to `results.tsv`, document learnings in `EXPERIMENTS.md`, and refresh the HTML dashboard artifact.

### Track E: Quality-Verified Production Engine (v13.0–v14.5) — **PROMOTED TO `local-model`!**
- **Strict Real-Reasoning Gate (`bench/thorough_eval.py`)**: 31 tasks across 6 domains × 3 reasoning efforts (`none`/`low`/`high`). Promotion to default `inkling` requires beating speed AND matching/beating quality (`>= 26/28 = 92.9%`).
- **262,144 Context + 3-Tier Exact Prefix KV Cache**: Linear full-attention KV (`9.7 GB`) + checkpointed SWA (`swa_cap=1040`)/short-conv/DSpark-RNN (~180 MB). Verified `117×` speedup on 1.6K turns and `713×` on 49.5K-token (>32K) Turn-2 cache hits (`398 ms` prefill).
- **100% Bit-Exact Split `NVFP4A` + 100%-Lane Tail-Packing (`529.7 GB/s = 99.1%` M5 Max Peak!)**: Repacks 36B unaligned `block_nvfp4` into 128B-aligned interleaved Gate/Up `uint2 + uint8` and packs `nsb=144`/`nsb=72` tails across all 32 lanes (`4.60 ms → 3.56 ms` Down, `7.50 ms → 6.22 ms` Gate+Up).
- **`SafeHighK 8/3` + Constant-`B` Adaptive 2-Branch Speculative Tree + Strict `d=0`**: Promoted as default **`inkling`** at **`27/28 (96.4%)` core / `30/31 (96.8%)` overall**, **`136.0 tok/s`** mean decode (`136.63 tok/s` on `eval_harness.py` = **`4.01×` base**), **`171.1s`** total wall (**`3.55×` faster wall than `llama.cpp`'s `607.0s`!**), and **`112.12 response tok/s` / `0.011s` TTFT** on `local-model bench inkling`!
- **`inkling-fast`** upgraded to `SafeHighK 8/3 + n_draft=5 + Tree + Capped SafeConf(d=0, b=1.0)`: **`25/28 (89.3%)`**, **`145.8 tok/s`**, **`174.7s` wall** (`+3.6%` accuracy and `-55.3s` faster wall than old `inkling-fast`).


### Track F: Beyond the 535 GB/s Wall — Hadamard MoE, Optimal-K Scheduling, & Zero-Spill `v15.6` — **PROMOTED TO DEFAULT!**
- **Zero-LUT Hadamard `HAD64-Q2U_S16` (`3.00 bpw, 10.1+ dB`)**: Hit `180.6 t/s` (`6/6`) on hard canary and `158.3 t/s` on full 31-task eval, but dropped to `23/28 (82.1%)` on full 31-task eval — definitively proving `NVFP4A` (`4.5 bpw`) must remain intact on the 3-pass looped Core for `>= 92.9%` reasoning.
- **Zero-Spill `MAX_B = 8` vs `MAX_B = 16`**: Clean ablation proved `float[16]` accumulator expansion causes ~25% register-spill slowdown on Apple M5 Max GPU and Wave-2 chaining lacks target KV context; restored zero-spill `MAX_B = 8` while keeping fused DSpark `k_add_rms_multi` (`-6` dispatches/step) and masked `k_fwht64_f16_masked`.
- **PROMOTED DEFAULT `v15.6` (`m4_v156_nvfp4a_dk2_optk_q2`)**: Pure `NVFP4A` (`0` target quantization) + `SafeHighK 8/2` + Calibrated Expected-Speedup `Optimal-K` (`--n-draft 7 --tau -1`) + Constant-`B` Adaptive 2-Branch Tree (`1.5/1`) + `Q2_S32` DSpark Base Logits (`--dspark-lm-q2 1`) + Fused DSpark Add+RMS + Anti-Echo N-gram:
  - **`26/28 (92.9%)` core** (`6/6` math, `5/5` logic, `4/4` long-ctx, `3/3` agentic, `7/8` `eff=high`), **`0/31` degenerates** (ONLY `>= 26/28` profile with ZERO degenerates!)
  - **`147.74 tok/s`** mean decode (`+8.6%` vs `v14.5`, `3.21×` vs `llama.cpp`, `4.34×` vs `34.05` base, `230.1 tok/s = 6.76×` peak)
  - **`162.7s` total wall** (`3.73×` faster than `llama.cpp`'s `607.0s`, `-8.4s` faster than `v14.5`'s `171.1s`)
  - Live on `http://127.0.0.1:8002/v1` via `local-model use inkling` (`ctx=262144`, 3-tier prefix KV cache giving `0.004s` cached TTFT / `23.1×` sys-prefix speedup).
