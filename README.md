# Inkling-2-Mini Metal 4 Engine (`inkling-metal4`)

A custom, zero-dependency C++20 / Objective-C++ / Apple Metal 4 inference engine built from scratch to push **Thinking Machines Lab's Inkling-2-Mini** (26.1B physical / 48 logical looped MoE layers + DSpark semi-autoregressive drafter) to the hardware memory-bandwidth roofline of **Apple Silicon (M5 Max)**.

Through **137 structured Autoresearch experiments** and **22 full 31-task multi-reasoning evaluations (682 runs)** — including direct apples-to-apples benchmarks against both `llama.cpp` and `internet-projects/inkling2-mlx` (`v0.2.8`) on the exact same M5 Max — `InklingMetal4 v17.0` achieves:

- **146.8–147.7 tok/s mean decode** (**221–230 tok/s peak** on structured code/JSON) — **4.31×–4.34×** faster than baseline `llama.cpp` (`34.05 tok/s`), **3.19×–3.21×** faster than `llama.cpp` + DSpark (`46.01 tok/s`), and **2.29×–2.30×** faster than `inkling2-mlx` 4-bit (`64.18 tok/s` plain / `63.56 tok/s` + DSpark)
- **2,486 tok/s cold prefill on live server** (**2,531 tok/s** CLI / **2,963 tok/s** peak chunk) via **Metal 4.0 Hardware Neural Accelerators (`mpp::tensor_ops::matmul2d`)** — a **10.1× cold-prefill speedup** over `v15.6` (`~247 tok/s`), beating `inkling2-mlx`'s `2,220 tok/s` by **+12%**, and cutting 47.6K-token cold prefill from `283.6s` → **`29.9s`** (`1,592 tok/s`)
- **4.15× faster end-to-end 31-task wall time** than `llama.cpp` (`146.2s` vs. `607.0s`) and **2.71× faster** than `inkling2-mlx` (`396.5s`)
- **92.9% core accuracy (26/28) with 0/31 degenerate outputs** — beating both `llama.cpp` (`24/28 = 85.7%`, `2` degens) and `inkling2-mlx` 4-bit (`25/28 = 89.3%`, `1` degen), hitting **6/6 Coding**, **6/6 Math**, **4/4 IFEval**, **4/4 Long-Context**, **3/3 Agentic Tool Calling**, **11/11 `low`-effort**, and **7/8 `high`-effort** (and `v14.5` option reaches **27/28 = 96.4%** at `136.0 tok/s` / `171.1s`)
- **529.7 GB/s achieved MoE bandwidth** — **99.1%** of Apple M5 Max's measured `534.6 GB/s` DRAM peak via 128B-aligned interleaved split `NVFP4A` and 100%-lane tail-packing
- **262,144-token context + 3-tier exact prefix KV cache** (`4.8 ms` cached TTFT on 1.1K prompts, `398 ms` on 49.5K long-context turns — **75×** faster even than our 29.9s NAX cold prefill)
- **Native zero-dependency Metal 4.0 NAX Vision (`mmproj`)** — encodes `640×640` images in **`20–21 ms`**, `1280×720` in **`56.9 ms`**, and unresized `2302×1091` charts (`6,496` patches) in **`333 ms`** with `0.0003` numerical parity vs. `llama.cpp`, full OpenAI `image_url` / `input_image` support, content-hashed multi-turn image KV caching, and **zero impact** on text prefill or decode
- **100% standalone, drop-in OpenAI-compatible server** — zero external dependencies (includes a built-in pure-Python GGUF byte-level BPE tokenizer with 100% bit-exact parity against `llama.cpp` at `1.18M tok/s`), supporting `/v1/chat/completions`, `/v1/responses` (Codex), streaming SSE, vision (`--mmproj`), `reasoning_effort` (`none`/`low`/`high`), and tool calling

> **Deep Dive:** Read the full engineering story, architecture diagrams, kernel roofline math, negative results, and fair Apple Silicon ecosystem comparison in **[`docs/TECHNICAL_WRITEUP.md`](docs/TECHNICAL_WRITEUP.md)**.

![Quality vs Speed Pareto Frontier on Apple M5 Max](docs/assets/01_pareto_frontier.png)

---

## Summary Results (Apple M5 Max, 40-Core Metal 4 GPU, 128 GB)

Evaluated apples-to-apples on the 31-task multi-reasoning benchmark ([`bench/thorough_eval.py`](bench/thorough_eval.py)) spanning Coding, Math, Logic, IFEval, Long-Context, and Agentic Tool Calling across `none`, `low`, and `high` reasoning efforts:

| Engine / Profile | Core Acc (28) | `eff=high` (8) | Degenerates | Mean Decode | Peak | 31-Task Wall | Wall Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` Base (`UD-Q8_K_XL`, no DSpark) | — | — | — | 34.05 tok/s | — | — | — |
| `llama.cpp` + DSpark `n=3` (`UD-Q8_K_XL`) | 24/28 (85.7%) | 5/8 | 2 | 46.01 tok/s | 58.8 | 607.0s | 1.00× |
| `MLX` Plain 4-bit (`inkling2-mlx v0.2.8`) | 25/28 (89.3%) | 5/8 | 1 | 64.18 tok/s | 65.0 | 399.1s | 1.52× |
| `MLX` 4-bit + DSpark (`block 4`, auto-off) | 25/28 (89.3%) | 5/8 | 1 | 63.56 tok/s | 84.7 | 396.5s | 1.53× |
| `InklingMetal4 v10.1` (`Q4A` + Top-8 + DSpark3) | 26/28 (92.9%) | 6/8 | 2 | 125.36 tok/s | 195.2 | 207.1s | 2.93× |
| `InklingMetal4 v14.5` (`NVFP4A` + `SafeHighK 8/3` + Tree) | **27/28 (96.4%)** | **7/8** | 1 | 135.98 tok/s | 242.8 | 171.1s | 3.55× |
| `InklingMetal4 v15.6` (`NVFP4A` + `8/2` + `Optimal-K` + `DS-Q2`) | 26/28 (92.9%) | 7/8 | 0 | 147.74 tok/s | 230.1 | 162.7s | 3.73× |
| **`InklingMetal4 v16.0` (+ Metal 4 NAX Cold Prefill `2,486 t/s`)** | **26/28 (92.9%)** | **7/8** | **0** | **146.82 tok/s** | **221.0** | **146.2s** | **4.15×** |
| `InklingMetal4 v15.6` (`Core-12 HAD64-Q2U_S16`, 3 bpw)* | 23/28 (82.1%) | 5/8 | 2 | 158.31 tok/s | 265.5 | 186.5s | 3.25× |
| `InklingMetal4 v12.1` (`All-24 Q2 + Asym1 + d=3.25`)* | 0/28 (0.0%) | 0/8 | 20 | 339.82 tok/s | 430.9 | 194.8s | *(collapsed)* |

*\*Included for scientific transparency: aggressive sub-4-bit MoE quantization or Top-1 draft routing pushes raw throughput up to 9.5–10× on short prompts but degrades multi-step reasoning — see [Section 5 of the Technical Write-Up](docs/TECHNICAL_WRITEUP.md#5-what-didnt-work--and-the-10x-mirage).*

### Industry-Standard Benchmark Sanity Check (`effort=low`, `max_tokens=2048`)

To verify that our optimizations do not degenerate on standard public benchmarks, we also ran [`bench/standard_evals.py`](bench/standard_evals.py) apples-to-apples against `llama.cpp` + DSpark (`UD-Q8_K_XL`) across **GSM8K**, **HumanEval (`pass@1`)**, and **MMLU-Pro (10-choice)** on the exact same M5 Max (`150` problems total per engine):

| Benchmark | `llama.cpp` + DSpark (`UD-Q8_K_XL`) | **`InklingMetal4 v15.6` (Default)** | Quality Delta | Decode Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **GSM8K** (`openai/gsm8k`, 50 test) | 49/50 (98.0%) · 44.6 t/s · 273.6s | **49/50 (98.0%) · 143.2 t/s · 107.2s** | **0.0% (tie)** | **3.21×** |
| **HumanEval** (`openai_humaneval`, 50 test) | 49/50 (98.0%) · 47.5 t/s · 489.9s | **48/50 (96.0%) · 154.7 t/s · 205.0s** | **-1 task** | **3.26×** |
| **MMLU-Pro** (`TIGER-Lab/MMLU-Pro`, 50 strided) | 34/50 (68.0%) · 38.3 t/s · 942.4s | **34/50 (68.0%) · 117.0 t/s · 368.1s** | **0.0% (tie)** | **3.05×** |
| **Total (150 tasks)** | **132/150 (88.0%) · 1,705.9s** | **131/150 (87.3%) · 680.3s** | **-0.7%** | **3.18× mean / 2.51× wall** |

*(On `effort=none`, `v15.6` also completed full canonical HumanEval-164 at `143/164 = 87.2% pass@1` at `181.4 tok/s`, and GSM8K-50 at `49/50 = 98.0%` at `167.9 tok/s`.)*

---

## Quick Start

### Requirements
- **Hardware:** Apple Silicon Mac (tested on **Apple M5 Max 128 GB**; Metal 4.0 Hardware Neural Accelerator kernels in `v16.0`/`v17.0` target M5-series / `MTLGPUFamilyApple10`, with ≥ 32 GB Unified Memory recommended for 32K+ context and ≥ 64 GB for 262K context)
- **Software:** macOS 26+ with Xcode Command Line Tools (`clang++`, Metal 4, `ImageIO`, `CoreGraphics`) and Python 3.10+ (standard library only for the server; `matplotlib` + `numpy` only if regenerating charts)
- **Models:** Inkling-2-Mini GGUF, DSpark draft GGUF, and optional `mmproj-F16.gguf` vision projector (e.g., from `unsloth/Inkling-2-Mini-GGUF`)

### 1. Build the Native Metal 4 Engine
```bash
make
```
This compiles:
- `build/inkling_metal4` — standalone CLI engine & GPU profiler
- `build/libinkling_metal4.dylib` — shared library loaded by the standalone HTTP server (zero external C/C++/Python dependencies; the server reads the GGUF tokenizer directly via `scripts/gguf_tokenizer.py`)

### 2. Prepare Surgically Quantized GGUFs (Optional, Recommended)
Leaving all 48 native `NVFP4` MoE expert tensors untouched while quantizing only the uncompressed `BF16` dense projections (`attn_*`, `loop_*`, `output.weight`) to `Q4_0` reduces target footprint from `22.87 GB` → `14.94 GB` with higher accuracy than baseline:
```bash
./scripts/quantize_models.sh \
  /path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf \
  /path/to/dspark-Inkling-2-Mini-Q8_0.gguf
```
*(The engine also loads original `UD-Q8_K_XL` / `BF16` GGUFs directly, though `Q4_0` unlocks the split-scale `Q4A` MMA kernels.)*

### 3. Run the CLI Benchmark & GPU Profiler
```bash
# Quick decode benchmark (v16.0 default configuration)
./build/inkling_metal4 models/inkling-surg-q4_0-outq4_0.gguf \
  --dspark models/dspark-surg-q4.gguf \
  --nvfp4a --moe-v12-mode 1 --moe-draft-k 2 \
  --n-draft 7 --adaptive-tau -1 \
  --tree-thresh 1.5 --tree-b-k 1 --dspark-lm-q2 --gen 256

# Per-stage Metal GPU kernel breakdown (B=1 and B=5)
./build/inkling_metal4 models/inkling-surg-q4_0-outq4_0.gguf \
  --dspark models/dspark-surg-q4.gguf --nvfp4a --n-draft 4 --profile
```

### 4. Start the OpenAI / Codex-Compatible Server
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

Query it with any OpenAI-compatible client:
```bash
curl http://127.0.0.1:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inkling-2-mini",
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "Write a Python RLE encoder in 10 lines."}]
  }'
```

### 5. Reproduce Benchmarks & Charts
```bash
# 4-prompt throughput harness
python3 bench/eval_harness.py --url http://127.0.0.1:8002/v1

# Full 31-task multi-reasoning quality + speed evaluation
python3 bench/thorough_eval.py --url http://127.0.0.1:8002/v1 --label my_run --out results/my_run.json

# Regenerate all 5 publication charts from checked-in results/
make charts
```

---

## Repository Structure

```text
.
├── Makefile                      # Builds standalone CLI, shared dylib, and charts
├── LICENSE                       # MIT License
├── README.md                     # Project overview & quick start
├── docs/
│   ├── TECHNICAL_WRITEUP.md      # Deep technical write-up with architecture diagrams & graphs
│   └── assets/                   # Publication-grade charts generated from results/
├── engine/
│   ├── inkling_metal4.mm         # C++20 / ObjC++ Metal 4 host runtime, scheduler, KV cache, C API
│   ├── gguf.hpp                  # Zero-copy GGUF v3 mmap loader
│   ├── kernels.metal             # Core Inkling-2-Mini kernels (AttnRes, ShortConv, Banded FA, MoE)
│   ├── dspark_kernels.metal      # GPU-resident 3-layer DSpark + 28.8 MB SLC Folded Markov head
│   ├── v8_kernels.metal          # Mega-fused QKV/Conv/QKVR + Split-GQA attention
│   ├── v9_kernels.metal          # Experimental 2-bit Q2_LM kernels
│   ├── v10_kernels.metal         # Coalesced K=128 Q4A MMA + GPU conv rollback + loop controllers
│   ├── v11_kernels.metal         # 4-sg MMA QKV + True-FP32 smemX256 Wo/LM + 3D-parallel loop apply
│   ├── v12_kernels.metal         # 128B-aligned split NVFP4A (529.7 GB/s) + SafeHighK + Tree compact
│   ├── v15_vq_kernels.metal      # Zero-LUT Hadamard 64-pt FWHT + HAD64-Q2U_S16/S32/S64 MoE kernels
│   ├── v15_vq_tables.metal       # Rademacher sign tables for 64-pt Hadamard rotation
│   ├── v15_fast_dense.metal      # Fused DSpark k_add_rms_multi + 2-tile 8×16 MMA experiments
│   ├── v16_prefill_kernels.metal # Metal 4.0 Neural Accelerator (mpp::tensor_ops::matmul2d) prefill & FlashAttn
│   └── v17_vision_kernels.metal  # Native Metal 4.0 NAX 23-layer ViT vision encoder (640x640 in 20ms)
├── scripts/
│   ├── metal4_server.py          # Zero-dep OpenAI Chat + Responses API server (SSE, vision, tool calls)
│   ├── gguf_tokenizer.py         # Standalone zero-dep GGUF byte-level BPE tokenizer (bit-exact vs llama.cpp)
│   ├── quantize_models.sh        # Reproducible surgical Q4_0 quantization recipe
│   ├── generate_charts.py        # Reproducible chart generator reading results/eval_v2_*.json
│   ├── run_thorough_suite.py     # Multi-profile 31-task evaluation runner
│   └── run_metal4_exp.py         # Autoresearch experiment harness & TSV logger
├── bench/
│   ├── eval_harness.py           # Immutable 4-prompt throughput & quality smoke harness
│   ├── thorough_eval.py          # 31-task multi-reasoning benchmark (6 domains × 3 efforts)
│   ├── standard_evals.py         # Public GSM8K, HumanEval (pass@1), and MMLU-Pro harness
│   └── baseline_reference.json   # Baseline outputs & reference metrics
├── results/                      # All 130+ checked-in JSON benchmark & 31-task eval logs
├── results.tsv                   # Append-only 137-experiment Autoresearch ledger
├── EXPERIMENTS.md                # Full narrative lab notebook (EXP-000 → EXP-136)
└── program.md                    # Autoresearch specification, roofline math, & tracks
```

---

## License

Released under the [MIT License](LICENSE). Model weights belong to their respective authors (Thinking Machines Lab / Unsloth).
