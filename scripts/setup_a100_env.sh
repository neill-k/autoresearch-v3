#!/bin/bash
# Setup conda environment for A100 validation on LSU QB4
# ======================================================
# Run this once on QB4 to create the autoresearch-a100 conda env.
#
# Usage:
#   bash scripts/setup_a100_env.sh
#
# Prerequisites:
#   - conda or miniconda installed
#   - CUDA module available (module load cuda)
#
# After setup, you also need the fineweb10B data:
#   See the DATA SETUP section at the bottom of this script.

set -euo pipefail

ENV_NAME="${CONDA_ENV:-autoresearch-a100}"
PYTHON_VERSION="3.12"

# PyTorch CUDA wheel index — adjust if QB4's CUDA driver is older
# cu126 = CUDA 12.6 (works with CUDA driver >= 12.6)
# cu124 = CUDA 12.4 (works with CUDA driver >= 12.4)
TORCH_INDEX="https://download.pytorch.org/whl/cu126"

echo "=== Setting up A100 validation environment ==="
echo "Env name:       $ENV_NAME"
echo "Python:         $PYTHON_VERSION"
echo "PyTorch index:  $TORCH_INDEX"
echo ""

# Load CUDA module if available
if command -v module &>/dev/null; then
    module load cuda 2>/dev/null || echo "WARN: could not load cuda module"
fi

# Create conda env
if conda info --envs | grep -q "^${ENV_NAME} "; then
    echo "Conda env '$ENV_NAME' already exists. Updating..."
else
    echo "Creating conda env '$ENV_NAME'..."
    conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"
fi

# Activate
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

echo "Python: $(which python) ($(python --version))"

# Install PyTorch with CUDA 12.6 wheels
echo ""
echo "=== Installing PyTorch 2.9.1 ==="
pip install torch==2.9.1 --index-url "$TORCH_INDEX"

# Install remaining dependencies
echo ""
echo "=== Installing project dependencies ==="
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Core deps (skip torch since we installed it above)
pip install \
    "numpy>=2.2.6" \
    "pyyaml>=6.0.2" \
    "tiktoken>=0.11.0" \
    "requests>=2.32.0"

# Optional deps — these may fail on A100 but are not needed for validation
echo ""
echo "=== Installing optional dependencies (failures are OK) ==="
pip install "kernels>=0.11.7" 2>/dev/null || echo "WARN: 'kernels' package failed to install (OK — not needed with SDPA backend)"
pip install "rustbpe>=0.1.0" 2>/dev/null || echo "WARN: 'rustbpe' failed to install"
pip install "wandb>=0.25.0" 2>/dev/null || echo "WARN: 'wandb' failed to install"

# Verify
echo ""
echo "=== Verification ==="
python -c "
import torch
print(f'PyTorch:      {torch.__version__}')
print(f'CUDA:         {torch.version.cuda}')
print(f'GPU count:    {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {props.name} ({props.total_mem // (1024**3)} GB, SM {props.major}.{props.minor})')
print(f'bfloat16:     {torch.cuda.is_bf16_supported()}')
print()
print('Environment ready.')
"

echo ""
echo "=== DONE ==="
echo ""
echo "Activate with:  conda activate $ENV_NAME"
echo ""
cat <<'DATAEOF'
=== DATA SETUP ===
The training script needs fineweb10B data at:
  $REPO_ROOT/speedrun/data/fineweb10B/fineweb_train_*.bin
  $REPO_ROOT/speedrun/data/fineweb10B/fineweb_val_*.bin

Option 1: Copy from your GB10 machine
  rsync -avP gb10:~/autoresearch-v3/speedrun/data/ $REPO_ROOT/speedrun/data/

Option 2: Download directly (if the data prep script exists)
  cd $REPO_ROOT/speedrun && python data/fineweb.py

Option 3: Symlink from a shared scratch location
  ln -sfn /work/$USER/fineweb10B $REPO_ROOT/speedrun/data/fineweb10B

Alternatively, set DATA_PATH to point to wherever the data lives:
  export DATA_PATH=/work/$USER/speedrun-data
  (data should be at $DATA_PATH/data/fineweb10B/)
DATAEOF
