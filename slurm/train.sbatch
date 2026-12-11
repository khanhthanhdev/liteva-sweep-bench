#!/bin/bash
#SBATCH --job-name=liteva-train
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

# Train LiteVA on SWEEP-Bench via Slurm (VinUni CECS HPC compliant).
#
# Examples:
#   mkdir -p logs
#   sbatch slurm/train.sbatch
#   sbatch --export=ALL,VARIANT=hist4,MAX_STEPS=50000,OUTPUT_DIR=runs/liteva_hex_hist4 slurm/train.sbatch
#   sbatch --export=ALL,RESUME_FROM=runs/liteva_hex_hist4/latest.pt,MAX_STEPS=100000 slurm/train.sbatch
set -euo pipefail

mkdir -p logs
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L

VARIANT="${VARIANT:-hist4}"
MAX_STEPS="${MAX_STEPS:-20000}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5000}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/liteva_${VARIANT}_seed${SEED:-42}}"

VARIANT="$VARIANT" \
MAX_STEPS="$MAX_STEPS" \
CHECKPOINT_EVERY="$CHECKPOINT_EVERY" \
OUTPUT_DIR="$OUTPUT_DIR" \
bash scripts/train.sh
