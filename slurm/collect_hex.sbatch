#!/bin/bash
#SBATCH --job-name=liteva-collect
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

# Collect a local single-task SWEEP-Bench dataset (ConveyorHexSocket-v0 at 4 speeds)
# Compliant with VinUni CECS HPC limits (max 2 GPUs, 8 CPUs, 48 GB RAM, 24h student QOS).
set -euo pipefail

mkdir -p logs
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONUNBUFFERED=1

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPUs: ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi -L

MODE=collect bash scripts/download_dataset.sh
