#!/bin/bash
#SBATCH --job-name=a100-val
#SBATCH --partition=gpu2
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --output=/work/killgore/a100-val/slurm-%j.log
#SBATCH --error=/work/killgore/a100-val/slurm-%j.err
#
# A100 Validation Runner for Speedrun Candidates
# ================================================
# Discovers candidates in ready_for_h100_validation status from SQLite,
# runs each through a full training schedule on 2xA100, and prints a
# summary table at the end.
#
# Usage (submit to SLURM):
#   sbatch scripts/a100_validate.sh
#
# Usage (override candidates manually):
#   sbatch scripts/a100_validate.sh abc1234 def5678
#
# Usage (limit to N most recent candidates):
#   sbatch scripts/a100_validate.sh --limit 3
#
# Usage (include baseline run for comparison):
#   sbatch scripts/a100_validate.sh --with-baseline
#
# Environment variables you may want to override:
#   WORK_DIR          — base dir for logs, metrics, worktrees (default: /work/killgore/a100-val)
#   DATA_PATH         — where fineweb10B lives (default: $REPO_ROOT/speedrun)
#   CUDA_MODULE       — module name for CUDA (default: cuda)
#   CONDA_ENV         — conda env name (default: autoresearch-a100)
#   A100_VAL_COMPILE  — set to "eager" to disable torch.compile (default: enabled)

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-/work/killgore/a100-val}"
DATA_PATH="${DATA_PATH:-$REPO_ROOT/speedrun}"
CUDA_MODULE="${CUDA_MODULE:-cuda}"
CONDA_ENV="${CONDA_ENV:-autoresearch-a100}"
COMPILE_MODE="${A100_VAL_COMPILE:-}"  # empty = upstream default (compiled)
LOGS_DIR="$WORK_DIR/logs"
WORKTREES_DIR="$WORK_DIR/worktrees"
METRICS_DIR="$WORK_DIR/metrics"

mkdir -p "$LOGS_DIR" "$WORKTREES_DIR" "$METRICS_DIR"

# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------
echo "=== A100 Validation Runner ==="
echo "Job ID:    ${SLURM_JOB_ID:-local}"
echo "Node:      $(hostname)"
echo "Started:   $(date -Iseconds)"
echo "Repo root: $REPO_ROOT"
echo "Work dir:  $WORK_DIR"
echo "Data path: $DATA_PATH"
echo ""

# Load CUDA module (skip if not in a module environment, e.g. local testing)
if command -v module &>/dev/null; then
    module load "$CUDA_MODULE" 2>/dev/null || echo "WARN: could not load module $CUDA_MODULE"
fi

# Activate conda
if [ -n "${CONDA_EXE:-}" ]; then
    eval "$("$CONDA_EXE" shell.bash hook)"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
fi
conda activate "$CONDA_ENV" 2>/dev/null || {
    echo "ERROR: could not activate conda env '$CONDA_ENV'"
    echo "Run scripts/setup_a100_env.sh first."
    exit 1
}

echo "Python:    $(which python)"
echo "PyTorch:   $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA:      $(python -c 'import torch; print(torch.version.cuda)')"
echo "GPUs:      $(python -c 'import torch; print(torch.cuda.device_count())')"
echo ""

# ---------------------------------------------------------------------------
# Discover candidates
# ---------------------------------------------------------------------------
WITH_BASELINE=0
LIMIT=0
MANUAL_COMMITS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --with-baseline) WITH_BASELINE=1; shift ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --limit=*) LIMIT="${1#--limit=}"; shift ;;
        *) MANUAL_COMMITS+=("$1"); shift ;;
    esac
done

if [ ${#MANUAL_COMMITS[@]} -gt 0 ]; then
    CANDIDATES=("${MANUAL_COMMITS[@]}")
    echo "Using manually specified candidates: ${CANDIDATES[*]}"
else
    cd "$REPO_ROOT"
    QUERY_ARGS=(--root "$REPO_ROOT")
    if [ "$LIMIT" -gt 0 ]; then
        QUERY_ARGS+=(--limit "$LIMIT")
    fi
    mapfile -t CANDIDATES < <(python scripts/a100_query_ready.py "${QUERY_ARGS[@]}")
    if [ ${#CANDIDATES[@]} -eq 0 ]; then
        echo "No candidates in ready_for_h100_validation status."
        exit 0
    fi
    echo "Discovered ${#CANDIDATES[@]} candidate(s) from SQLite:"
    python scripts/a100_query_ready.py "${QUERY_ARGS[@]}" --detail
fi
echo ""

# Optionally prepend baseline
if [ "$WITH_BASELINE" -eq 1 ]; then
    BASELINE=$(python -c "
import sys; sys.path.insert(0, '$REPO_ROOT/scripts')
from speedrun_db import SpeedrunWorkspace, connect_workspace
ws = SpeedrunWorkspace.from_root('$REPO_ROOT')
with connect_workspace(ws) as c:
    print(c.execute('SELECT baseline_commit FROM speedrun_baseline_state WHERE id=1').fetchone()[0])
")
    echo "Including baseline run: $BASELINE"
    CANDIDATES=("$BASELINE" "${CANDIDATES[@]}")
fi

# ---------------------------------------------------------------------------
# Validation loop
# ---------------------------------------------------------------------------
TOTAL=${#CANDIDATES[@]}
declare -a RESULT_COMMITS RESULT_STATUSES RESULT_LOSSES RESULT_TIMES

run_candidate() {
    local COMMIT="$1"
    local INDEX="$2"
    local SHORT="${COMMIT:0:8}"
    local JOB_TAG="${SLURM_JOB_ID:-local}"
    local WORKTREE_DIR="$WORKTREES_DIR/${SHORT}"
    local METRICS_FILE="$METRICS_DIR/a100-val-${SHORT}-${JOB_TAG}.json"
    local RUN_LOG="$LOGS_DIR/a100-val-${SHORT}-${JOB_TAG}-train.log"

    echo "=========================================="
    echo "[$INDEX/$TOTAL] Validating: $COMMIT"
    echo "Started:    $(date -Iseconds)"
    echo "Worktree:   $WORKTREE_DIR"
    echo "Metrics:    $METRICS_FILE"
    echo "Train log:  $RUN_LOG"
    echo "=========================================="

    # Create isolated worktree
    cd "$REPO_ROOT"
    if [ -d "$WORKTREE_DIR" ]; then
        echo "Cleaning stale worktree at $WORKTREE_DIR"
        git worktree remove "$WORKTREE_DIR" --force 2>/dev/null || rm -rf "$WORKTREE_DIR"
    fi
    git worktree add "$WORKTREE_DIR" "$COMMIT" 2>&1 || {
        echo "SKIP: Could not create worktree for $COMMIT"
        RESULT_COMMITS+=("$COMMIT")
        RESULT_STATUSES+=("SKIP")
        RESULT_LOSSES+=("-")
        RESULT_TIMES+=("-")
        return
    }

    # Symlink data into worktree if DATA_PATH is the main repo's speedrun dir
    if [ ! -d "$WORKTREE_DIR/speedrun/data" ] && [ -d "$DATA_PATH/data" ]; then
        ln -sfn "$DATA_PATH/data" "$WORKTREE_DIR/speedrun/data"
    fi

    local START_SECONDS=$SECONDS
    local EXIT_CODE=0

    # Build env vars
    local -a ENV_VARS=(
        "DISABLE_FP8=1"
        "OPTISEARCH_LOCAL_ATTN_BACKEND=sdpa"
        "OPTISEARCH_LOCAL_KERNEL_MODE=eager"
        "OPTISEARCH_PROXY_LANE=a100_val"
        "OPTISEARCH_CANDIDATE_COMMIT=$COMMIT"
        "OPTISEARCH_METRICS_PATH=$METRICS_FILE"
        "DATA_PATH=$DATA_PATH"
        "HF_HUB_DISABLE_XET=1"
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    )
    if [ -n "$COMPILE_MODE" ]; then
        ENV_VARS+=("OPTISEARCH_LOCAL_COMPILE_MODE=$COMPILE_MODE")
    fi

    # Run torchrun
    (
        cd "$WORKTREE_DIR"
        env "${ENV_VARS[@]}" \
            torchrun --standalone --nproc_per_node=2 \
            speedrun/train_gpt.py 2>&1 | tee "$RUN_LOG"
    ) || EXIT_CODE=$?

    local ELAPSED=$(( SECONDS - START_SECONDS ))
    local ELAPSED_FMT="$(( ELAPSED / 3600 ))h$(( (ELAPSED % 3600) / 60 ))m"

    # Extract final val loss from metrics if available
    local VAL_LOSS="-"
    if [ -f "$METRICS_FILE" ]; then
        VAL_LOSS=$(python -c "
import json, sys
try:
    m = json.load(open('$METRICS_FILE'))
    events = m.get('events', [])
    vals = [e for e in events if e.get('kind') == 'validation']
    if vals:
        print(f\"{vals[-1]['val_loss']:.4f}\")
    else:
        print('-')
except Exception:
    print('-')
" 2>/dev/null || echo "-")
    fi

    # Record results
    RESULT_COMMITS+=("$COMMIT")
    if [ $EXIT_CODE -eq 0 ]; then
        RESULT_STATUSES+=("PASS")
    else
        RESULT_STATUSES+=("FAIL($EXIT_CODE)")
    fi
    RESULT_LOSSES+=("$VAL_LOSS")
    RESULT_TIMES+=("$ELAPSED_FMT")

    # Cleanup worktree
    cd "$REPO_ROOT"
    git worktree remove "$WORKTREE_DIR" --force 2>/dev/null || true

    echo ""
    echo "[$INDEX/$TOTAL] $COMMIT finished: exit=$EXIT_CODE val_loss=$VAL_LOSS time=$ELAPSED_FMT"
    echo ""
}

for i in "${!CANDIDATES[@]}"; do
    run_candidate "${CANDIDATES[$i]}" "$(( i + 1 ))"
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "=========================================="
echo "=== A100 VALIDATION SUMMARY ==="
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Finished: $(date -Iseconds)"
echo ""
printf "%-12s  %-8s  %-10s  %-8s\n" "COMMIT" "STATUS" "VAL_LOSS" "TIME"
printf "%-12s  %-8s  %-10s  %-8s\n" "------" "------" "--------" "----"
for i in "${!RESULT_COMMITS[@]}"; do
    printf "%-12s  %-8s  %-10s  %-8s\n" \
        "${RESULT_COMMITS[$i]:0:12}" \
        "${RESULT_STATUSES[$i]}" \
        "${RESULT_LOSSES[$i]}" \
        "${RESULT_TIMES[$i]}"
done
echo ""
echo "Metrics: $METRICS_DIR/"
echo "Logs:    $LOGS_DIR/"
