#!/usr/bin/env bash
# Download the official SWEEP-Bench dataset from Hugging Face OR collect a fast local single-task dataset.
#
# Usage:
#   # Option A: Collect a quick local ConveyorHexSocket-v0 dataset (4 speeds x 20 eps, ~2 min on GPU)
#   MODE=collect bash scripts/download_dataset.sh
#
#   # Option B (Recommended for <=80 GB disk quotas): Download compact LeRobot v3.0 AV1 SWEEP-80 (8.6 GB)
#   MODE=hf_av1 bash scripts/download_dataset.sh
#
#   # Option C: Download the raw 180 GB SWEEP-Bench dataset from Hugging Face
#   MODE=hf bash scripts/download_dataset.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_BENCH_DIR="${SWEEP_BENCH_DIR:-$ROOT_DIR/third_party/SWEEP-Bench}"
MODE="${MODE:-collect}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/datasets}"
export PYTHONUNBUFFERED=1
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES=0
fi

mkdir -p "$DATA_DIR"

if [ "$MODE" = "hf_av1" ]; then
    HF_REPO_ID="${HF_REPO_ID:-thanhkt/sweep80_av1}"
    OUT_DIR="${OUT_DIR:-$DATA_DIR/sweep80_av1}"
    echo "==> Downloading compact AV1 dataset $HF_REPO_ID (8.6 GB, 80 tasks) into $OUT_DIR..."
    "$ROOT_DIR/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='$HF_REPO_ID',
    repo_type='dataset',
    local_dir='$OUT_DIR',
)
"
    echo "Done! Compact SWEEP-80 AV1 dataset downloaded to $OUT_DIR"
elif [ "$MODE" = "hf" ]; then
    HF_REPO_ID="${HF_REPO_ID:-Damin3927/SWEEP-Bench}"
    OUT_DIR="${OUT_DIR:-$DATA_DIR/SWEEP-Bench}"
    echo "==> Downloading $HF_REPO_ID from Hugging Face into $OUT_DIR..."
    "$ROOT_DIR/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='$HF_REPO_ID',
    repo_type='dataset',
    local_dir='$OUT_DIR',
)
"
    echo "Done! Dataset downloaded to $OUT_DIR"
elif [ "$MODE" = "collect" ]; then
    TASK="${TASK:-ConveyorHexSocket-v0}"
    STATIC_TASK="${STATIC_TASK:-StaticHexSocket-v0}"
    NUM_EPISODES="${NUM_EPISODES:-20}"
    SPEEDS="${SPEEDS:-0.10 0.25 0.40 static}"
    OUT_PREFIX="${OUT_PREFIX:-$DATA_DIR/hex}"

    echo "==> Collecting local SWEEP-Bench demonstrations ($TASK, $NUM_EPISODES eps/speed)..."
    cd "$SWEEP_BENCH_DIR"
    for sp in $SPEEDS; do
        if [ "$sp" = "static" ]; then
            extra=(--static --task "$STATIC_TASK")
        else
            extra=(--task "$TASK" --speed-range "$sp" "$sp")
        fi
        echo "  -> Collecting speed=$sp into ${OUT_PREFIX}_${sp}"
        CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" .venv/bin/python scripts/collect.py \
            "${extra[@]}" \
            --scene-style table \
            --background-pool none \
            --platform-style box \
            --randomize \
            --num-episodes "$NUM_EPISODES" \
            --seed 0 \
            --repo-id "local/hex_${sp}" \
            --root "${OUT_PREFIX}_${sp}" \
            --overwrite
    done
    echo "Done! Collected datasets at ${OUT_PREFIX}_{0.10,0.25,0.40,static}"
else
    echo "Unknown MODE=$MODE (expected 'collect' or 'hf')" >&2
    exit 1
fi
