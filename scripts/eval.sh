#!/usr/bin/env bash
# Start the LiteVA WebSocket server and run SWEEP-Bench evaluation (single task or full speed sweep).
#
# Usage:
#   # Single task at one speed:
#   CHECKPOINT=runs/liteva_hex_hist4/latest.pt \
#   TASK=ConveyorHexSocket-v0 SPEED=0.25 NUM_EPISODES=20 \
#   bash scripts/eval.sh
#
#   # Band sweep across speeds:
#   MODE=sweep CHECKPOINT=runs/liteva_hex_hist4/latest.pt \
#   FAMILIES="ConveyorHexSocket-v0 StaticHexSocket-v0" \
#   SPEEDS="0.10,0.20,0.25,0.30,0.40" \
#   NUM_EPISODES=20 OUT_DIR=runs/eval_hex_hist4 \
#   bash scripts/eval.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_BENCH_DIR="${SWEEP_BENCH_DIR:-$ROOT_DIR/third_party/SWEEP-Bench}"

CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT=/path/to/checkpoint.pt or run_dir}"
MODE="${MODE:-single}" # single | sweep
HOST="${HOST:-127.0.0.1}"
DEFAULT_PORT=$((8000 + (${SLURM_JOB_ID:-0} % 1000)))
PORT="${PORT:-$DEFAULT_PORT}"
PRECISION="${PRECISION:-bf16}"
export PYTHONUNBUFFERED=1

# Respect Slurm's CUDA_VISIBLE_DEVICES when running inside a Slurm job.
SERVER_GPU="${SERVER_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
EVAL_GPU="${EVAL_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"

TASK="${TASK:-ConveyorHexSocket-v0}"
SPEED="${SPEED:-0.25}"
NUM_EPISODES="${NUM_EPISODES:-20}"
SEED="${SEED:-1000}"
SPEED_TOKEN="${SPEED_TOKEN:-0}" # set to 1 for speed-conditioned checkpoints
OUT_DIR="${OUT_DIR:-$ROOT_DIR/runs/eval_out}"
SERVER_LOG="${SERVER_LOG:-$OUT_DIR/server.log}"

mkdir -p "$OUT_DIR"

echo "==> Starting LiteVA policy server on ws://${HOST}:${PORT} (GPU ${SERVER_GPU})..."
CUDA_VISIBLE_DEVICES="$SERVER_GPU" "$ROOT_DIR/.venv/bin/liteva-sweep-serve" \
    --checkpoint "$CHECKPOINT" \
    --host "$HOST" \
    --port "$PORT" \
    --precision "$PRECISION" \
    --seed "$SEED" \
    >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "==> Stopping LiteVA server (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "==> Waiting for server port ${PORT}..."
for _ in $(seq 1 60); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "LiteVA server exited early! Log:" >&2
        cat "$SERVER_LOG" >&2
        exit 1
    fi
    if "$ROOT_DIR/.venv/bin/python" -c "import socket; s=socket.create_connection(('$HOST', $PORT), 1); s.close()" 2>/dev/null; then
        echo "Server ready!"
        break
    fi
    sleep 1
done

EXTRA_EVAL=()
if [ "$SPEED_TOKEN" = "1" ]; then
    EXTRA_EVAL+=(--speed-token)
fi

cd "$SWEEP_BENCH_DIR"
if [ "$MODE" = "single" ]; then
    echo "==> Running single-task eval: $TASK @ ${SPEED} m/s ($NUM_EPISODES episodes)"
    CUDA_VISIBLE_DEVICES="$EVAL_GPU" .venv/bin/python scripts/eval.py \
        --task "$TASK" \
        --policy liteva \
        --host "$HOST" \
        --port "$PORT" \
        --randomize \
        --speed-range "$SPEED" "$SPEED" \
        --num-episodes "$NUM_EPISODES" \
        --seed "$SEED" \
        "${EXTRA_EVAL[@]}"
elif [ "$MODE" = "sweep" ]; then
    SPEEDS="${SPEEDS:-0.10,0.125,0.15,0.175,0.20,0.225,0.25,0.275,0.30,0.325,0.35,0.375,0.40}"
    if [ -n "${FAMILIES:-}" ]; then
        # shellcheck disable=SC2206
        FAM_ARR=($FAMILIES)
    else
        mapfile -t FAM_ARR < <(.venv/bin/python -c "from sweep_bench.tasks.naming import TASK_NAMING; print('\n'.join(TASK_NAMING))")
    fi
    echo "==> Running band sweep (${#FAM_ARR[@]} families x speeds=$SPEEDS, $NUM_EPISODES eps/cell)"
    CUDA_VISIBLE_DEVICES="$EVAL_GPU" .venv/bin/python scripts/eval_band_sweep.py \
        --policy liteva \
        --host "$HOST" \
        --port "$PORT" \
        --families "${FAM_ARR[@]}" \
        --speeds "$SPEEDS" \
        --episodes "$NUM_EPISODES" \
        --seed "$SEED" \
        --out "$OUT_DIR" \
        "${EXTRA_EVAL[@]}"
else
    echo "Unknown MODE=$MODE (expected: single, sweep)" >&2
    exit 1
fi
