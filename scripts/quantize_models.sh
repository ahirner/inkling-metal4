#!/usr/bin/env bash
# Reproducible surgical quantization recipe for Inkling-2-Mini + DSpark on Apple Silicon.
#
# Leaves the native NVFP4 MoE expert tensors untouched (repacked at runtime into 128B-aligned
# split NVFP4A on GPU) while quantizing the uncompressed BF16 dense projections, loop controllers
# and output head to Q4_0 (14.94 GB vs 22.87 GB).
# For DSpark, quantizes the 3 transformer layers to Q4_0 while preserving the rank-256
# Markov RNN head (markov_w1, joint_proj, dspark_hidden_out) in crisp BF16 (271 MB)
# and the 4x4 feature fusion in F32.
#
# The engine runs NVFP4 or BF16 experts only. Unsloth's UD-Q8_K_XL ships layers 20-23 as BF16
# experts; the expert pin below converts them with ggml's NVFP4 (no per-expert global scale).
# llama.cpp b12611+ keeps loop tensors unquantized for inkling2, so the loop override is a no-op
# there and the controllers stay BF16 (or F32, which the engine cannot run).
#
# Usage:
#   ./scripts/quantize_models.sh <path/to/Inkling-2-Mini-UD-Q8_K_XL.gguf> <path/to/dspark-Inkling-2-Mini-Q8_0_Old.gguf> [llama-quantize]
# The drafter must be Unsloth's original DSpark format (54 tensors, `dflash`).
# Env: OUT_DIR (default: models); ATTN_TYPE, LOOP_TYPE, OUTPUT_TYPE (default: q4_0 each; the engine also runs q8_0)

set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <target_base.gguf> <dspark_base.gguf> [llama-quantize-bin]" >&2
  exit 1
fi

TARGET_IN="$1"
DSPARK_IN="$2"
QUANT_BIN="${3:-llama-quantize}"
OUT_DIR="${OUT_DIR:-models}"
ATTN_TYPE="${ATTN_TYPE:-q4_0}"
LOOP_TYPE="${LOOP_TYPE:-q4_0}"
OUTPUT_TYPE="${OUTPUT_TYPE:-q4_0}"
TARGET_OUT="$OUT_DIR/inkling-surg-${ATTN_TYPE}-out${OUTPUT_TYPE}.gguf"

mkdir -p "$OUT_DIR"

echo "[1/2] Creating surgical target GGUF (native NVFP4 experts untouched; attention $ATTN_TYPE, loops $LOOP_TYPE, output $OUTPUT_TYPE)..."
"$QUANT_BIN" --allow-requantize \
  --tensor-type "ffn_(gate_up|down)_exps\.weight=nvfp4" \
  --tensor-type "token_embd\.weight=q8_0" \
  --tensor-type "^output\.weight=$OUTPUT_TYPE" \
  --tensor-type "attn_.*=$ATTN_TYPE" \
  --tensor-type "loop_.*_(down|gain|forget)\.weight=$LOOP_TYPE" \
  "$TARGET_IN" \
  "$TARGET_OUT" \
  Q4_0

echo "[2/2] Creating surgical Q4_0 DSpark GGUF (Markov RNN head preserved in BF16)..."
"$QUANT_BIN" --allow-requantize \
  --tensor-type "dspark_fuse\.weight=f32" \
  --tensor-type "dspark_hidden_out\.weight=bf16" \
  --tensor-type "joint_proj\.weight=bf16" \
  --tensor-type "markov_w1\.weight=bf16" \
  "$DSPARK_IN" \
  "$OUT_DIR/dspark-surg-q4.gguf" \
  Q4_0

echo "Done! Generated:"
ls -lh "$TARGET_OUT" "$OUT_DIR/dspark-surg-q4.gguf"
