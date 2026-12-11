# liteva-sweep-bench

End-to-end training, serving, and closed-loop evaluation of **[LiteVA](https://github.com/aitu-tech/LiteVA)** (9.54M ConvNeXt V2 Atto + Prefix-MoT + Flow Matching) on **[SWEEP-Bench](https://github.com/Damin3927/SWEEP-Bench)** (conveyor-belt manipulation at 0.10–0.40 m/s).

## What This Repo Provides

- **SWEEP-Bench Dataset & Normalizer (`src/liteva_sweep/`)**
  - Reads SWEEP-Bench LeRobot v2.1 parquet episodes (`droid_panda_v3` schema: `exterior_image_1_left` + `wrist_image_left`, 7-DOF Panda joints + 1-DOF gripper).
  - Supports single or multiple dataset roots, exact `bounds_99` normalization, causal proprioceptive history (`n_history=5`), multi-frame exterior visual history (`n_vision_history=4` with `image_mask` masking historical wrist views to match `OpenPiDroidPolicy`), and optional explicit `belt_speed` conditioning (`state_dim=9`).
- **Training & Serving CLIs**
  - `liteva-sweep-train`: trains LiteVA's `VisionActionPolicy` via `PolicyTrainer` (BF16, fused AdamW, backbone warmup freeze, TensorBoard, self-contained checkpoints).
  - `liteva-sweep-serve`: WebSocket policy server speaking SWEEP-Bench's `msgpack` protocol.
- **Idempotent SWEEP-Bench Client Patch (`scripts/patch_sweep_bench.py`)**
  - Installs `sweep_bench/policies/liteva.py` (`LiteVAPolicy`, subclassing `OpenPiDroidPolicy` with per-step `state_history` tracking) and registers `--policy liteva` in `sweep_bench/evaluation.py` and `scripts/eval.py`.
- **Three Ready-to-Run Config Presets (`configs/`)**
  - `liteva_sweep_baseline.yaml`: single-frame RGB (`n_vision_history=1`), 5-frame state history, 8-D state/action.
  - `liteva_sweep_hist4.yaml` **(recommended)**: 4-frame exterior visual history (`exterior_history: [-3, -2, -1]`) so the visual encoder + Prefix-MoT can perceive conveyor belt speed.
  - `liteva_sweep_speed.yaml`: 9-D state with explicit normalized `belt_speed` (`--speed-conditioned` / `--speed-token`).

---

## 1. Fresh Server Setup

Requirements: Linux with an NVIDIA GPU (CUDA 12.x), `git`, `curl`.

```bash
git clone https://github.com/khanhthanhdev/liteva-sweep-bench.git
cd liteva-sweep-bench

# Clones LiteVA + SWEEP-Bench into third_party/, creates .venv,
# downloads ConvNeXt V2 Atto weights, and patches SWEEP-Bench with --policy liteva.
bash scripts/setup_server.sh
```

> **Full 80-task benchmark with randomized rooms/objects:** run with `INSTALL_SIM_ASSETS=1 bash scripts/setup_server.sh` (downloads ~20 GB of ReplicaCAD, AI2THOR, RoboCasa, YCB, and GSO assets). For plain-table single-task runs (e.g. `ConveyorHexSocket-v0`), `INSTALL_SIM_ASSETS=0` (default) is sufficient.

> **Using existing local clones:** set `LITEVA_DIR=/path/to/LiteVA SWEEP_BENCH_DIR=/path/to/SWEEP-Bench bash scripts/setup_server.sh`.

---

## 2. Get a Dataset

### Option A: Fast Single-Task Smoke Dataset (2 minutes on 1 GPU)

Collects 20 episodes each at 0.10, 0.25, 0.40 m/s and static for `ConveyorHexSocket-v0`:

```bash
MODE=collect CUDA_VISIBLE_DEVICES=0 bash scripts/download_dataset.sh
```

### Option B: Official 80-Task SWEEP-Bench Dataset (Hugging Face)

Downloads [`Damin3927/SWEEP-Bench`](https://huggingface.co/datasets/Damin3927/SWEEP-Bench) into `data/SWEEP-Bench`:

```bash
MODE=hf bash scripts/download_dataset.sh
```

---

## 3. Train LiteVA

### Single-Task (`ConveyorHexSocket-v0`, 4-frame visual history)

```bash
CUDA_VISIBLE_DEVICES=0 \
VARIANT=hist4 \
DATA_ROOTS="data/hex_0.10 data/hex_0.25 data/hex_0.40 data/hex_static" \
OUTPUT_DIR="runs/liteva_hex_hist4" \
MAX_STEPS=20000 \
CHECKPOINT_EVERY=5000 \
bash scripts/train.sh
```

### Full 80-Task SWEEP-Bench

```bash
CUDA_VISIBLE_DEVICES=0 \
VARIANT=hist4 \
DATA_ROOTS="data/SWEEP-Bench" \
OUTPUT_DIR="runs/liteva_full_hist4_seed42" \
MAX_STEPS=200000 \
CHECKPOINT_EVERY=25000 \
SEED=42 \
bash scripts/train.sh
```

### Other Variants

- **Single-frame baseline:** `VARIANT=baseline bash scripts/train.sh`
- **Explicit belt-speed conditioning:** `VARIANT=speed bash scripts/train.sh`
- **Resume training:** `RESUME_FROM=runs/.../step_00050000.pt OUTPUT_DIR=runs/..._resumed bash scripts/train.sh`

Monitor training with TensorBoard:

```bash
.venv/bin/tensorboard --logdir runs/
```

---

## 4. Evaluate on SWEEP-Bench

`scripts/eval.sh` automatically launches `liteva-sweep-serve`, waits for the WebSocket port, runs SWEEP-Bench evaluation, and shuts down the server cleanly on exit.

### Single Task at One Speed

```bash
CHECKPOINT=runs/liteva_hex_hist4/latest.pt \
TASK=ConveyorHexSocket-v0 \
SPEED=0.25 \
NUM_EPISODES=20 \
SERVER_GPU=0 EVAL_GPU=0 \
bash scripts/eval.sh
```

### Speed Sweep Across Multiple Speeds / Tasks

```bash
MODE=sweep \
CHECKPOINT=runs/liteva_hex_hist4/latest.pt \
FAMILIES="ConveyorHexSocket-v0 StaticHexSocket-v0" \
SPEEDS="0.10,0.20,0.25,0.30,0.40" \
NUM_EPISODES=20 \
OUT_DIR=runs/eval_hex_hist4 \
bash scripts/eval.sh
```

> **Full 80-task × 13-speed sweep:** omit `FAMILIES` and `SPEEDS` to default to all 80 SWEEP-Bench tasks and all 13 speeds (`0.10..0.40` in steps of `0.025`).
> **Speed-conditioned checkpoints (`VARIANT=speed`):** add `SPEED_TOKEN=1` to `scripts/eval.sh`.

---

## Repository Layout

```text
configs/
  liteva_sweep_baseline.yaml    # 1-frame RGB, 5-frame state history, 8-D
  liteva_sweep_hist4.yaml       # 4-frame exterior history (recommended)
  liteva_sweep_speed.yaml       # 9-D state with explicit belt_speed
scripts/
  setup_server.sh               # one-command server bootstrap
  download_dataset.sh           # HF dataset download or local collection
  train.sh                      # training launcher
  eval.sh                       # server + SWEEP-Bench eval launcher
  patch_sweep_bench.py          # registers --policy liteva in SWEEP-Bench
src/liteva_sweep/
  normalizer.py                 # 8-D / 9-D bounds_99 & belt-speed normalizer
  dataset.py                    # SWEEP-Bench LeRobot v2.1 parquet loader
  train.py                      # CLI training entry point
  serve.py                      # SWEEP-Bench msgpack WebSocket server
  sweep_bench_patch/
    liteva_policy.py            # SWEEP-Bench client adapter (with state_history)
tests/
  test_liteva_sweep.py          # unit & integration tests
```

## Running Tests

```bash
.venv/bin/pytest -svv
```
