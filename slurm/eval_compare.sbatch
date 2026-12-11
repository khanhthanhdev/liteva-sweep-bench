#!/bin/bash
#SBATCH --job-name=liteva-eval-cmp
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# Evaluate Base LiteVA vs Improved Prefix-MoT LiteVA on identical SWEEP-Bench episodes
# and print a side-by-side comparison table.
#
# Usage (pass run directories, which resolve via latest.json, or explicit step_*.pt files):
#   sbatch --export=ALL,BASE_CKPT=runs/compare_hist4_seed42_base,IMPROVED_CKPT=runs/compare_hist4_seed42_improved slurm/eval_compare.sbatch
set -euo pipefail

mkdir -p logs
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

BASE_CKPT="${BASE_CKPT:?Pass BASE_CKPT=runs/... (run dir or step_*.pt)}"
IMPROVED_CKPT="${IMPROVED_CKPT:?Pass IMPROVED_CKPT=runs/... (run dir or step_*.pt)}"
OUT_ROOT="${OUT_ROOT:-runs/eval_compare_${SLURM_JOB_ID:-local}}"
FAMILIES="${FAMILIES:-ConveyorHexSocket-v0 StaticHexSocket-v0}"
SPEEDS="${SPEEDS:-0.10,0.20,0.25,0.30,0.40}"
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
SPEED_TOKEN="${SPEED_TOKEN:-0}"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L

echo "==> [1/2] Evaluating Base LiteVA: $BASE_CKPT"
MODE=sweep \
CHECKPOINT="$BASE_CKPT" \
FAMILIES="$FAMILIES" \
SPEEDS="$SPEEDS" \
NUM_EPISODES="$NUM_EPISODES" \
SEED="$SEED" \
SPEED_TOKEN="$SPEED_TOKEN" \
OUT_DIR="${OUT_ROOT}/base" \
bash scripts/eval.sh

echo "==> [2/2] Evaluating Improved Prefix-MoT LiteVA: $IMPROVED_CKPT"
MODE=sweep \
CHECKPOINT="$IMPROVED_CKPT" \
FAMILIES="$FAMILIES" \
SPEEDS="$SPEEDS" \
NUM_EPISODES="$NUM_EPISODES" \
SEED="$SEED" \
SPEED_TOKEN="$SPEED_TOKEN" \
OUT_DIR="${OUT_ROOT}/improved" \
bash scripts/eval.sh

echo ""
echo "==> Side-by-Side Comparison (Base vs Improved Prefix-MoT)"
.venv/bin/python scripts/compare_eval.py \
    --base-dir "${OUT_ROOT}/base" \
    --improved-dir "${OUT_ROOT}/improved" \
    --out "${OUT_ROOT}/comparison.md"
