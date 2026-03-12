#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${1:-speedrun}"
DATA_PATH_VALUE="${DATA_PATH:-$ROOT/speedrun}"
POLL_SECONDS_VALUE="${POLL_SECONDS:-60}"
BATCH_SIZE_VALUE="${BATCH_SIZE:-6}"
MIN_QUEUE_VALUE="${MIN_QUEUE:-1}"
PLANNER_INTERVAL_VALUE="${PLANNER_INTERVAL_MINUTES:-30}"
BASELINE_REF_VALUE="${BASELINE_REF:-HEAD}"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session '$SESSION_NAME' already exists"
  exit 0
fi

tmux new-session -d -s "$SESSION_NAME" \
  "cd '$ROOT' && export DATA_PATH='$DATA_PATH_VALUE' POLL_SECONDS='$POLL_SECONDS_VALUE' BATCH_SIZE='$BATCH_SIZE_VALUE' MIN_QUEUE='$MIN_QUEUE_VALUE' PLANNER_INTERVAL_MINUTES='$PLANNER_INTERVAL_VALUE' BASELINE_REF='$BASELINE_REF_VALUE' && bash scripts/supervise_speedrun_executor.sh"

echo "started tmux session '$SESSION_NAME'"
echo "attach with: tmux attach -t $SESSION_NAME"
