#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLL_SECONDS=60
BATCH_SIZE=2
MIN_QUEUE=1
PLANNER_INTERVAL_MINUTES=30
PROPOSAL_FILE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --poll-seconds)
      POLL_SECONDS="$2"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --min-queue)
      MIN_QUEUE="$2"
      shift 2
      ;;
    --planner-interval-minutes)
      PLANNER_INTERVAL_MINUTES="$2"
      shift 2
      ;;
    --proposal-file)
      PROPOSAL_FILE="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

cd "$ROOT"

export POLL_SECONDS
export BATCH_SIZE
export MIN_QUEUE
export PLANNER_INTERVAL_MINUTES
export PROPOSAL_FILE

python scripts/init_speedrun_loop.py
exec scripts/supervise_executor_speedrun.sh
