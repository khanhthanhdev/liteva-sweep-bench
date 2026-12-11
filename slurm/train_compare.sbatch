#!/bin/bash
#SBATCH --job-name=liteva-compare
#SBATCH --qos=student
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A-%a.out

# Train Base LiteVA (array task 0) and Improved Prefix-MoT LiteVA (array task 1)
# in parallel with identical data, seed, and steps.
# Total resources if both run simultaneously: 2 GPUs, 8 CPUs, 48 GB RAM (exact VinUni CECS limit).
#
# Usage:
#   mkdir -p logs
#   sbatch slurm/train_compare.sbatch
#   sbatch --export=ALL,BASE_PRESET=hist4,MAX_STEPS=20000,SEED=42 slurm/train_compare.sbatch
set -euo pipefail

mkdir -p logs
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

BASE_PRESET="${BASE_PRESET:-hist4}" # baseline | hist4 | speed
SEED="${SEED:-42}"
MAX_STEPS="${MAX_STEPS:-20000}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5000}"
RUN_TAG="${RUN_TAG:-compare_${BASE_PRESET}_seed${SEED}}"

if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then
    VARIANT="${BASE_PRESET}"
    OUTPUT_DIR="runs/${RUN_TAG}_base"
else
    VARIANT="${BASE_PRESET}_improved"
    OUTPUT_DIR="runs/${RUN_TAG}_improved"
fi

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | ArrayTask: ${SLURM_ARRAY_TASK_ID:-0}"
echo "Training VARIANT=${VARIANT} -> ${OUTPUT_DIR}"
nvidia-smi -L

VARIANT="$VARIANT" \
SEED="$SEED" \
MAX_STEPS="$MAX_STEPS" \
CHECKPOINT_EVERY="$CHECKPOINT_EVERY" \
OUTPUT_DIR="$OUTPUT_DIR" \
bash scripts/train.sh
