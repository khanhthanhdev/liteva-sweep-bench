#!/usr/bin/env bash
# Launch LiteVA training on SWEEP-Bench.
#
# Usage:
#   # Quick single-task training (4-frame exterior history, recommended for conveyor speed)
#   VARIANT=hist4 \
#   DATA_ROOTS="data/hex_0.10 data/hex_0.25 data/hex_0.40 data/hex_static" \
#   OUTPUT_DIR="runs/liteva_hex_hist4" \
#   MAX_STEPS=20000 \
#   bash scripts/train.sh
#
#   # Full 80-task SWEEP-Bench training
#   VARIANT=hist4 \
#   DATA_ROOTS="data/SWEEP-Bench" \
#   OUTPUT_DIR="runs/liteva_full_hist4" \
#   MAX_STEPS=200000 \
#   bash scripts/train.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LITEVA_DIR="${LITEVA_DIR:-$ROOT_DIR/third_party/LiteVA}"
VARIANT="${VARIANT:-hist4}" # baseline | hist4 | speed | baseline_improved | hist4_improved | speed_improved
MOT_VARIANT="${MOT_VARIANT:-}" # optional override: base | improved
DATA_ROOTS="${DATA_ROOTS:-$ROOT_DIR/datasets/hex_0.10 $ROOT_DIR/datasets/hex_0.25 $ROOT_DIR/datasets/hex_0.40 $ROOT_DIR/datasets/hex_static}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/runs/liteva_${VARIANT}_seed${SEED:-42}}"
WEIGHTS_PATH="${WEIGHTS_PATH:-$LITEVA_DIR/pretrain/convnext-v2-atto}"

BATCH_SIZE="${BATCH_SIZE:-32}"
DEFAULT_WORKERS="${SLURM_CPUS_PER_TASK:-4}"
NUM_WORKERS="${NUM_WORKERS:-$DEFAULT_WORKERS}"
MAX_STEPS="${MAX_STEPS:-50000}"
export PYTHONUNBUFFERED=1
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-1000}"
LR_SCHEDULE="${LR_SCHEDULE:-constant}"
HEAD_LR="${HEAD_LR:-5e-5}"
BACKBONE_LR="${BACKBONE_LR:-1e-5}"
GRAD_CLIP_NORM="${GRAD_CLIP_NORM:-1.5}"
PRECISION="${PRECISION:-bf16}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10000}"
LOG_EVERY="${LOG_EVERY:-50}"
SEED="${SEED:-42}"
RANDOM_CROP="${RANDOM_CROP:-1}"

case "$VARIANT" in
    baseline)
        CONFIG="$ROOT_DIR/configs/liteva_sweep_baseline.yaml"
        EXTRA_ARGS=()
        ;;
    baseline_improved)
        CONFIG="$ROOT_DIR/configs/liteva_sweep_baseline_improved.yaml"
        EXTRA_ARGS=()
        ;;
    hist4)
        CONFIG="$ROOT_DIR/configs/liteva_sweep_hist4.yaml"
        EXTRA_ARGS=(--exterior-history "-3,-2,-1")
        ;;
    hist4_improved)
        CONFIG="$ROOT_DIR/configs/liteva_sweep_hist4_improved.yaml"
        EXTRA_ARGS=(--exterior-history "-3,-2,-1")
        ;;
    speed)
        CONFIG="$ROOT_DIR/configs/liteva_sweep_speed.yaml"
        EXTRA_ARGS=(--speed-conditioned)
        ;;
    speed_improved)
        CONFIG="$ROOT_DIR/configs/liteva_sweep_speed_improved.yaml"
        EXTRA_ARGS=(--speed-conditioned)
        ;;
    *)
        echo "Unknown VARIANT=$VARIANT (expected: baseline, hist4, speed, baseline_improved, hist4_improved, speed_improved)" >&2
        exit 1
        ;;
esac

if [ -n "$MOT_VARIANT" ]; then
    EXTRA_ARGS+=(--mot-variant "$MOT_VARIANT")
fi

if [ "$RANDOM_CROP" = "1" ]; then
    EXTRA_ARGS+=(--random-crop)
fi

if [ -n "${RESUME_FROM:-}" ]; then
    EXTRA_ARGS+=(--resume "$RESUME_FROM")
fi

# shellcheck disable=SC2206
DATA_ARR=($DATA_ROOTS)

echo "==> Training LiteVA ($VARIANT)"
echo "    Config:     $CONFIG"
echo "    Data:       ${DATA_ARR[*]}"
echo "    Output:     $OUTPUT_DIR"
echo "    Max steps:  $MAX_STEPS (batch=$BATCH_SIZE, precision=$PRECISION, seed=$SEED)"

exec "$ROOT_DIR/.venv/bin/liteva-sweep-train" \
    --config "$CONFIG" \
    --data "${DATA_ARR[@]}" \
    --output-dir "$OUTPUT_DIR" \
    --weights-path "$WEIGHTS_PATH" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --max-steps "$MAX_STEPS" \
    --warmup-steps "$WARMUP_STEPS" \
    --lr-warmup-steps "$LR_WARMUP_STEPS" \
    --lr-schedule "$LR_SCHEDULE" \
    --head-lr "$HEAD_LR" \
    --backbone-lr "$BACKBONE_LR" \
    --grad-clip-norm "$GRAD_CLIP_NORM" \
    --precision "$PRECISION" \
    --checkpoint-every "$CHECKPOINT_EVERY" \
    --log-every "$LOG_EVERY" \
    --seed "$SEED" \
    --tensorboard \
    --fused-optimizer \
    "${EXTRA_ARGS[@]}"
