#!/usr/bin/env bash
# Full server bootstrap for running LiteVA on SWEEP-Bench.
#
# Usage:
#   bash scripts/setup_server.sh
#
# Optional env vars:
#   LITEVA_DIR=/path/to/LiteVA            (default: ./third_party/LiteVA)
#   SWEEP_BENCH_DIR=/path/to/SWEEP-Bench  (default: ./third_party/SWEEP-Bench)
#   INSTALL_SIM_ASSETS=1                  (set to 1 to download ManiSkill/GSO/YCB/RoboCasa assets)
#   SKIP_SWEEP_VENV=0                     (set to 1 if SWEEP-Bench/.venv is already set up)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LITEVA_DIR="${LITEVA_DIR:-$ROOT_DIR/third_party/LiteVA}"
SWEEP_BENCH_DIR="${SWEEP_BENCH_DIR:-$ROOT_DIR/third_party/SWEEP-Bench}"
INSTALL_SIM_ASSETS="${INSTALL_SIM_ASSETS:-0}"
SKIP_SWEEP_VENV="${SKIP_SWEEP_VENV:-0}"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "==> [1/6] Checking uv..."
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    if command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
        python3 -m pip install --user uv || python3 -m pip install --user --break-system-packages uv
    elif curl -LsSf https://astral.sh/uv/install.sh | sh; then
        true
    else
        echo "Falling back to GitHub release binary for uv..."
        ARCH="$(uname -m)"
        mkdir -p "$HOME/.local/bin"
        curl -LsSf "https://github.com/astral-sh/uv/releases/latest/download/uv-${ARCH}-unknown-linux-gnu.tar.gz" \
            | tar -xz --strip-components=1 -C "$HOME/.local/bin"
    fi
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { echo "ERROR: Failed to install uv. Please install manually: pip install --user uv" >&2; exit 1; }

echo "==> [2/6] Cloning LiteVA and SWEEP-Bench (if needed)..."
mkdir -p "$ROOT_DIR/third_party"
if [ ! -d "$LITEVA_DIR/.git" ]; then
    git clone https://github.com/aitu-tech/LiteVA.git "$LITEVA_DIR"
else
    echo "LiteVA already present at $LITEVA_DIR"
fi

if [ ! -d "$SWEEP_BENCH_DIR/.git" ]; then
    git clone https://github.com/Damin3927/SWEEP-Bench.git "$SWEEP_BENCH_DIR"
else
    echo "SWEEP-Bench already present at $SWEEP_BENCH_DIR"
fi

echo "==> [3/6] Creating LiteVA + adapter Python environment (.venv)..."
cd "$ROOT_DIR"
if [ ! -d "$ROOT_DIR/.venv" ]; then
    uv venv --python 3.12 "$ROOT_DIR/.venv"
fi
uv pip install --python "$ROOT_DIR/.venv/bin/python" -e "$LITEVA_DIR[vision,dev]"
uv pip install --python "$ROOT_DIR/.venv/bin/python" -e "$ROOT_DIR[dev]"
uv pip install --python "$ROOT_DIR/.venv/bin/python" torchcodec || echo "Note: torchcodec unavailable; PyAV will be used for AV1 video decoding."

echo "==> [4/6] Downloading pretrained ConvNeXt V2 Atto backbone..."
PRETRAIN_DIR="$LITEVA_DIR/pretrain/convnext-v2-atto"
if [ ! -f "$PRETRAIN_DIR/config.json" ]; then
    "$ROOT_DIR/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='facebook/convnextv2-atto-1k-224',
    local_dir='$PRETRAIN_DIR',
)
"
else
    echo "ConvNeXt V2 Atto already downloaded at $PRETRAIN_DIR"
fi

echo "==> [5/6] Setting up SWEEP-Bench simulator environment & patching 'liteva' client..."
if [ "$SKIP_SWEEP_VENV" != "1" ]; then
    (cd "$SWEEP_BENCH_DIR" && uv sync --extra data)
fi
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/scripts/patch_sweep_bench.py" --sweep-bench-dir "$SWEEP_BENCH_DIR"

echo "==> [6/6] Optional simulator assets..."
if [ "$INSTALL_SIM_ASSETS" = "1" ]; then
    echo "Downloading SWEEP-Bench ManiSkill rooms, materials, and object meshes (this takes ~20 GB & several minutes)..."
    (
        cd "$SWEEP_BENCH_DIR"
        .venv/bin/python -m mani_skill.utils.download_asset -y ReplicaCAD
        .venv/bin/python -m mani_skill.utils.download_asset -y AI2THOR
        .venv/bin/python -m mani_skill.utils.download_asset -y RoboCasa
        .venv/bin/python -m mani_skill.utils.download_asset -y ycb
        .venv/bin/python scripts/fetch_table_materials.py
        .venv/bin/python scripts/import_objects.py --source gso --limit 1100 --merge
        .venv/bin/python scripts/import_objects.py --source ycb --limit 100 --merge
        .venv/bin/python scripts/import_polyhaven.py --merge
        .venv/bin/python scripts/import_robocasa.py --merge
        .venv/bin/python scripts/split_merged_sets.py --apply
        .venv/bin/python scripts/reclassify_roles.py --apply
        .venv/bin/python scripts/rehull_collisions.py --ids-file data/rehull_convex_hull_ids.txt --apply
        .venv/bin/python scripts/merge_mesh_manifests.py --check-only
    )
else
    echo "Skipped heavy ManiSkill assets (INSTALL_SIM_ASSETS=0)."
    echo "For plain-table single-task tasks (e.g. ConveyorHexSocket-v0), no extra rooms are needed."
    echo "For full 80-task randomized backgrounds, re-run with INSTALL_SIM_ASSETS=1."
fi

echo ""
echo "Setup complete!"
echo "  LiteVA env:      $ROOT_DIR/.venv"
echo "  LiteVA repo:     $LITEVA_DIR"
echo "  SWEEP-Bench:     $SWEEP_BENCH_DIR"
echo "  Backbone weights:$PRETRAIN_DIR"
