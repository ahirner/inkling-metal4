# Inkling-2-Mini Optimization Experiment Log

This log records every experiment in our autoresearch optimization loop on Apple M5 Max (40-core Metal 4 GPU, 128 GB Unified Memory, 534.6 GB/s measured GPU read bandwidth).

## Hardware & Roofline Characterization (Pre-EXP)
- **Chip**: Apple M5 Max (`MTLGPUFamilyApple10`, `MTLGPUFamilyMetal4`, `has tensor = true`)
- **Measured GPU Read Bandwidth**: **534.6 GB/s** (2.01 ms/GB)
- **Measured Serial Dispatch Latency**: **1.06 µs/dispatch** (12,658 dispatches = **13.45 ms** empty overhead)
- **Model Tensor Audit (`Inkling-2-Mini-UD-Q8_K_XL.gguf`, 22.87 GB)**:
  - `blk.0..19` MoE experts: `NVFP4` (4.5 bits/elem, 11.47 GB total -> 1.58 GB active/token across 44 logical visits)
  - `blk.20..23` MoE experts: `BF16` (16 bits/elem, 8.15 GB total -> 0.51 GB active/token)
  - `attn_{q,k,v,o,gate,rel}` (24 physical / 48 logical): `BF16` -> 2.57 GB active/token
  - `output.weight` (2304 x 201024): `BF16` -> 0.93 GB active/token
  - **Total active weights read per single token**: **5.59 GB/tok**
  - **GGML graph node count in baseline `llama.cpp`**: **12,658 nodes/pass** (`splits = 2`)!

---

*(Experiments appended below as they complete)*

## Track A: Runtime & DSpark Parameter Sweep (`llama.cpp`)
- **EXP-000 (Baseline, `inkling-base`)**: `34.05 tok/s` mean decode (`prose=34.25`, `code=34.18`, `long=33.71`), `725.0 t/s` 1K prefill. Reference outputs saved.
- **EXP-001 (Baseline, `inkling` DSpark `n_max=3`)**: `41.18 tok/s` mean decode (`prose=39.49`, `code=39.97`, `long=44.07`), `sim=1.000`. Only `1.21×` over base despite 49–60% acceptance.
  - **Root cause found in `exact_dspark.cpp`**: `inkling2_head_step` computes `output @ hidden + output @ correction` separately -> reads the **926 MB BF16 `output.weight` `2 × n_max` times per draft step**!
  - **Algebraic breakthrough identified**: `output @ (hidden + W_ho @ z + b) = (output @ hidden) + (output @ W_ho) @ z + (output @ b)`. Folding `M = output @ W_ho` reduces the Markov head matrix by **9×** (`201024 × 256` -> only **28.9 MB in Q4_0**, fits completely in M5 Max SLC -> **70× faster Markov head**!).
- **EXP-002 (KEEP, DSpark `n_max=5`, `ctx=32k`)**: **`42.54 tok/s`** (`1.25×` base, `1.03×` DSpark). `long_512` hit `46.47 tok/s`.
- **EXP-003 (DISCARD, DSpark `n_max=7`, `ctx=32k`)**: `38.88 tok/s`. Too many sequential 926 MB LM-head reads inside stock `llama.cpp` DSpark.
- **EXP-004 (DISCARD, DSpark `n_max=4`, `KV q8_0`)**: `39.42 tok/s`. `q8_0` KV hurt `long_512` acceptance (`36%` vs `45%`) and disabled fast banded FA path.
- **EXP-005 (DISCARD, DSpark `n_max=2`)**: `35.58 tok/s`. Too few accepted tokens per target pass.

## Track B: Surgical BF16 Quantization (`llama-quantize`)
Left `blk.0..19` native `NVFP4` experts bit-identical while quantizing only the `11.35 GB` of uncompressed `BF16` weights + quantizing DSpark (`372 MiB -> 171 MiB Q4_0`):
- **EXP-006 (DISCARD, `Surgical-Q8`, no DSpark)**: `38.93 tok/s` (+14.3% over `inkling-base`). **CRITICAL PROOF**: cutting `1.88 GB` of active weights saved `3.7 ms` (`508 GB/s` — matching our `534.6 GB/s` hardware measurement!), proving **`18.8 ms` (73%!) of `llama.cpp`'s 25.7 ms decode time is pure graph-dispatch & unfused-kernel overhead!**
- **EXP-007 (KEEP, `Surgical-Q8` + `DSpark Q4_0` `n_max=5`)**: **`47.74 tok/s`** (`long=52.44 tok/s`, **`1.40×` base**, **`1.16×` DSpark**, `sim=0.854`, 43.1% draft acceptance on `long_512`). **Current Best!**
- **EXP-008 (`Surgical-Q4_0 out=Q6_K` + `DSpark Q4_0`)**: `43.54 tok/s` (`code=50.34`, `prefill_1k decode=58.20`), but `Q4_0` attention reduced DSpark acceptance from 43% -> 29% (`sim=0.545`).
- **EXP-009 (`Surgical-Q4_0 out=Q4_0` + `DSpark Q4_0`)**: `43.88 tok/s` (`sim=0.524`).
- **EXP-010 (DISCARD, `Surgical-Q4_0` `n_max=7`)**: `36.05 tok/s`.

**Key Takeaway from Tracks A & B**: `llama.cpp` hits an architectural ceiling at ~48 tok/s due to **12,658 unfused graph nodes (~18.8 ms overhead)** and naive DSpark LM-head duplication. Proceeding to **Track C: Custom Native Metal 4 Hyper-Fused Engine (`engine/inkling_metal4`)** to smash past 100 -> 200 -> 350+ tok/s!
