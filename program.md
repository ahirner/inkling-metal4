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

### Track D: Bold Algorithmic Moonshots (Layer on top of Track C)
- **Hybrid N-gram / Prompt-Lookup + DSpark** (near-free 8–16 tok/step bursts on code/structured/repetitive reasoning!)
- **Dynamic Confidence-Adaptive Draft Length** (stop drafting when Markov top-1 prob < threshold, avoiding wasted MoE expert reads!)
- **Two-Stage / Shortlist LM Head** or **Fused Vocab-Tiled Argmax** (eliminate 201k logit writeback!)
- **Looped-Core Pass / Early-Exit Analysis** (measure exact speed vs quality frontier for 2-loop vs 3-loop, or 2-loop speculative self-drafting!)

## 4. Keep / Discard Rules
- **KEEP** if `decode_tps` increases AND `quality` passes guardrail (no degenerate output, high similarity / low ΔPPL).
- **DISCARD** (revert in git for code changes) if slower, crashes, or fails quality guardrail.
- Always log EVERY experiment (kept or discarded) to `results.tsv`, document learnings in `EXPERIMENTS.md`, and refresh the HTML dashboard artifact.
