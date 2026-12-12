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
- **Three Ready-to-Run Config Presets (`configs/`) — Base & Improved Prefix-MoT**
  - `liteva_sweep_baseline.yaml` / `liteva_sweep_baseline_improved.yaml`: single-frame RGB (`n_vision_history=1`), 5-frame state history, 8-D state/action.
  - `liteva_sweep_hist4.yaml` / `liteva_sweep_hist4_improved.yaml` **(recommended)**: 4-frame exterior visual history (`exterior_history: [-3, -2, -1]`) so the visual encoder + Prefix-MoT can perceive conveyor belt speed.
  - `liteva_sweep_speed.yaml` / `liteva_sweep_speed_improved.yaml`: 9-D state with explicit normalized `belt_speed` (`--speed-conditioned` / `--speed-token`).

## Base vs. Improved Prefix-MoT (`feat/improved-prefix-mot`)

`ImprovedPrefixMoT` ([`src/liteva_sweep/models/improved_mot.py`](src/liteva_sweep/models/improved_mot.py)) is a drop-in, **parameter-matched (<1% param diff)** upgrade over vanilla LiteVA's `PrefixMoT`:

| Component | Base LiteVA (`PrefixMoT`) | Improved Prefix-MoT (`ImprovedPrefixMoT`) |
|---|---|---|
| Normalization | `LayerNorm` | **RMSNorm** (FP32 variance reduction) |
| Attention Stability | Unnormalized Q·K | **Per-head QK-Norm** before SDPA |
| Feedforward | 2-layer `GELU` (`768`) | **SwiGLU** (`512`, exact same param count) |
| Temporal Position | Learned additive before layer 0 only | **Time-Aligned Partial RoPE** (half dims unrotated for visual/spatial alignment, half rotated by physical timestep `-3..-1, 0, +1..+H`) |
| State Conditioning | 2 cached state tokens only | Cached state tokens **+ zero-init State-Fused adaLN-Zero** |

Every upgrade can be ablated individually via CLI flags (`--no-rmsnorm`, `--no-qk-norm`, `--no-swiglu`, `--no-time-rope`, `--no-state-adaln`) or YAML `mot_extras`. Checkpoints store `mot_variant` in metadata, so `liteva-sweep-serve` automatically loads whichever architecture was trained.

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

## Running on VinUni CECS HPC (Slurm)

On the VinUni CECS GPU Cluster (Server 1/2/3, including **Server 3: 4× RTX 5090**), follow the [cluster guide](https://vinuni-cecs.github.io/cecs-hpc-docs/using.html) and [rules/limits](https://vinuni-cecs.github.io/cecs-hpc-docs/rules.html):

- **Login shell has no GPU** (2 cores, 8 GB RAM): only run `git clone`, `bash scripts/setup_server.sh`, editing, and `sbatch` / `srun` submission on the login shell.
- **All GPU work goes through Slurm** (`--qos=student` max 24h, `--qos=interactive` max 4h; max **2 GPUs, 8 CPUs, 48 GB RAM** across all your jobs).
- **Loopback-only server**: `liteva-sweep-serve` defaults to `--host 127.0.0.1` (no public-facing service) and uses a job-unique port `8000 + (SLURM_JOB_ID % 1000)`.
- **Storage quota (80 GB soft / 100 GB hard; Server 3 `/tmp` is 10 GB soft / 20 GB hard)**:
  - Check usage anytime with `quota -s`.
  - Check `~/shared` before downloading large datasets; clean `uv cache clean` if caches grow.
  - Keep `INSTALL_SIM_ASSETS=0` unless you have space within your 80 GB soft quota (~20 GB needed for all rooms/meshes).

### Slurm Workflow (Copy-Paste)

```bash
cd ~/liteva-sweep-bench
mkdir -p logs

# 1. Collect single-task SWEEP-Bench demos on 1 GPU (1h, 4 CPUs, 16G RAM)
sbatch slurm/collect_hex.sbatch

# 2. Train LiteVA (4-frame exterior visual history, 1 GPU, 4 CPUs, 24G RAM, 12h)
sbatch --export=ALL,VARIANT=hist4,MAX_STEPS=20000,CHECKPOINT_EVERY=5000,OUTPUT_DIR=runs/liteva_hex_hist4 \
  slurm/train.sbatch

# (To resume a >24h run cleanly across Slurm jobs — pass run dir or step_*.pt:)
sbatch --export=ALL,VARIANT=hist4,RESUME_FROM=runs/liteva_hex_hist4,MAX_STEPS=50000,OUTPUT_DIR=runs/liteva_hex_hist4_p2 \
  slurm/train.sbatch

# 3. Evaluate on SWEEP-Bench (1 GPU, loopback server auto-started & stopped)
sbatch --export=ALL,CHECKPOINT=runs/liteva_hex_hist4,TASK=ConveyorHexSocket-v0,SPEED=0.25,NUM_EPISODES=20 \
  slurm/eval.sbatch

# --- OR: Head-to-Head Base vs. Improved Prefix-MoT Comparison ---
# Trains BOTH base (task 0) and improved (task 1) in parallel (2 GPUs total, within cluster limit):
sbatch --export=ALL,BASE_PRESET=hist4,MAX_STEPS=20000,SEED=42 slurm/train_compare.sbatch

# Evaluates BOTH checkpoints on identical SWEEP-Bench episodes and writes comparison.md:
sbatch --export=ALL,BASE_CKPT=runs/compare_hist4_seed42_base,IMPROVED_CKPT=runs/compare_hist4_seed42_improved \
  slurm/eval_compare.sbatch

# Monitor / cancel jobs:
squeue --me
tail -f logs/liteva-train-<jobid>.out
sacct -j <jobid>
scancel <jobid>
```

For quick interactive debugging (max 4 h; always `exit` when done):

```bash
srun --qos=interactive --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
```

---

## 2. Get a Dataset (Non-Slurm / Standalone GPU Server)

### Option A: Fast Single-Task Smoke Dataset (2 minutes on 1 GPU)

Collects 20 episodes each at 0.10, 0.25, 0.40 m/s and static for `ConveyorHexSocket-v0` into `datasets/hex_*`:

```bash
MODE=collect CUDA_VISIBLE_DEVICES=0 bash scripts/download_dataset.sh
```

### Option B (Recommended for <=80 GB Quotas): Compact 80-Task SWEEP-80 AV1 Dataset (8.6 GB)

Downloads [`thanhkt/sweep80_av1`](https://huggingface.co/datasets/thanhkt/sweep80_av1) (all 16,000 episodes / 80 tasks, 224×224 AV1 video, LeRobot v3.0) into `datasets/sweep80_av1`:

```bash
MODE=hf_av1 bash scripts/download_dataset.sh
```

### Option C: Raw 80-Task SWEEP-Bench Parquet Dataset (180 GB)

Downloads [`Damin3927/SWEEP-Bench`](https://huggingface.co/datasets/Damin3927/SWEEP-Bench) into `datasets/SWEEP-Bench` (requires >200 GB free disk):

```bash
MODE=hf bash scripts/download_dataset.sh
```

---

## 3. Train LiteVA (Standalone GPU Server)

### Single-Task (`ConveyorHexSocket-v0`, 4-frame visual history)

```bash
CUDA_VISIBLE_DEVICES=0 \
VARIANT=hist4 \
DATA_ROOTS="datasets/hex_0.10 datasets/hex_0.25 datasets/hex_0.40 datasets/hex_static" \
OUTPUT_DIR="runs/liteva_hex_hist4" \
MAX_STEPS=20000 \
CHECKPOINT_EVERY=5000 \
bash scripts/train.sh
```

### Full 80-Task SWEEP-Bench

```bash
CUDA_VISIBLE_DEVICES=0 \
VARIANT=hist4 \
DATA_ROOTS="datasets/SWEEP-Bench" \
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
CHECKPOINT=runs/liteva_hex_hist4 \
TASK=ConveyorHexSocket-v0 \
SPEED=0.25 \
NUM_EPISODES=20 \
SERVER_GPU=0 EVAL_GPU=0 \
bash scripts/eval.sh
```

### Speed Sweep Across Multiple Speeds / Tasks

```bash
MODE=sweep \
CHECKPOINT=runs/liteva_hex_hist4 \
FAMILIES="ConveyorHexSocket-v0 StaticHexSocket-v0" \
SPEEDS="0.10,0.20,0.25,0.30,0.40" \
NUM_EPISODES=20 \
OUT_DIR=runs/eval_hex_hist4 \
bash scripts/eval.sh
```

> **Platform & background matching:** `eval.sh` defaults to `PLATFORM_STYLE=box BACKGROUND_POOL=none` to match `collect_hex.sbatch` without needing the 20 GB room/table asset download. For full-asset evaluation, set `PLATFORM_STYLE=table BACKGROUND_POOL=passing`.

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
