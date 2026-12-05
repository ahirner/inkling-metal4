#!/usr/bin/env bash
# Reproducible surgical quantization recipe for Inkling-2-Mini + DSpark on Apple Silicon.
#
# Leaves all 48 native NVFP4 MoE expert tensors untouched (repacked at runtime into
# 128B-aligned split NVFP4A on GPU) while quantizing only the uncompressed BF16 dense
# projections, loop controllers, and output head to Q4_0 (14.94 GB vs 22.87 GB).
# For DSpark, quantizes the 3 transformer layers to Q4_0 while preserving the rank-256
# Markov RNN head (markov_w1, joint_proj, dspark_hidden_out) in crisp BF16 (271 MB).
#
# Usage:
#   ./scripts/quantize_models.sh <path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf> <path/to/dspark-Inkling-2-Mini-Q8_0.gguf> [llama-quantize]

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <target_base.gguf> <dspark_base.gguf> [llama-quantize-bin]" >&2
  exit 1
fi

TARGET_IN="$1"
DSPARK_IN="$2"
QUANT_BIN="${3:-llama-quantize}"

mkdir -p models

echo "[1/2] Creating surgical Q4_0 target GGUF (native NVFP4 experts untouched)..."
"$QUANT_BIN" \
  --tensor-type "token_embd\.weight=q8_0" \
  --tensor-type "output\.weight=q4_0" \
  --tensor-type "attn_.*=q4_0" \
  --tensor-type "loop_.*=q4_0" \
  "$TARGET_IN" \
  models/inkling-surg-q4_0-outq4_0.gguf \
  Q4_0

echo "[2/2] Creating surgical Q4_0 DSpark GGUF (Markov RNN head preserved in BF16)..."
"$QUANT_BIN" \
  --tensor-type "dspark_hidden_out\.weight=bf16" \
  --tensor-type "joint_proj\.weight=bf16" \
  --tensor-type "markov_w1\.weight=bf16" \
  "$DSPARK_IN" \
  models/dspark-surg-q4.gguf \
  Q4_0

echo "Done! Generated:"
ls -lh models/inkling-surg-q4_0-outq4_0.gguf models/dspark-surg-q4.gguf
