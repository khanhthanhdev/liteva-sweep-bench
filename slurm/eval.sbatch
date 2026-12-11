#!/bin/bash
#SBATCH --job-name=liteva-eval
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# Evaluate a LiteVA checkpoint on SWEEP-Bench via Slurm (VinUni CECS HPC compliant).
# Policy server binds loopback-only (127.0.0.1) on a job-unique port.
#
# Examples:
#   mkdir -p logs
#   sbatch --export=ALL,CHECKPOINT=runs/liteva_hex_hist4/latest.pt,TASK=ConveyorHexSocket-v0,SPEED=0.25 slurm/eval.sbatch
#   sbatch --export=ALL,MODE=sweep,CHECKPOINT=runs/liteva_hex_hist4/latest.pt,FAMILIES="ConveyorHexSocket-v0 StaticHexSocket-v0",SPEEDS="0.10,0.25,0.40" slurm/eval.sbatch
set -euo pipefail

mkdir -p logs
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L

CHECKPOINT="${CHECKPOINT:?Pass CHECKPOINT=... via sbatch --export=ALL,CHECKPOINT=runs/.../latest.pt}"
HOST="127.0.0.1"
PORT="$((8000 + (${SLURM_JOB_ID:-0} % 1000)))"

CHECKPOINT="$CHECKPOINT" \
HOST="$HOST" \
PORT="$PORT" \
bash scripts/eval.sh
