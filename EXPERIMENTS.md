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
