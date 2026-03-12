#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLL_SECONDS="${POLL_SECONDS:-60}"
BATCH_SIZE="${BATCH_SIZE:-6}"
MIN_QUEUE="${MIN_QUEUE:-1}"
PLANNER_INTERVAL_MINUTES="${PLANNER_INTERVAL_MINUTES:-30}"
RESTART_DELAY_SECONDS="${RESTART_DELAY_SECONDS:-10}"
PROPOSAL_FILE="${PROPOSAL_FILE:-}"
SUPERVISOR_LOG="$ROOT/state/speedrun-executor.supervisor.log"
SERVICE_LOG="$ROOT/state/speedrun-executor.log"

mkdir -p "$ROOT/state"
cd "$ROOT"

runner=(uv run python)
"${runner[@]}" scripts/init_speedrun_loop.py >>"$SUPERVISOR_LOG" 2>&1 || true

while true; do
  printf '[%s] starting speedrun service (poll=%ss batch=%s min_queue=%s interval=%sm)\n' \
    "$(date -Is)" "$POLL_SECONDS" "$BATCH_SIZE" "$MIN_QUEUE" "$PLANNER_INTERVAL_MINUTES" >>"$SUPERVISOR_LOG"

  cmd=(
    "${runner[@]}"
    scripts/executor_speedrun.py
    --poll-seconds "$POLL_SECONDS"
    --batch-size "$BATCH_SIZE"
    --min-queue "$MIN_QUEUE"
    --planner-interval-minutes "$PLANNER_INTERVAL_MINUTES"
  )
  if [[ -n "$PROPOSAL_FILE" ]]; then
    cmd+=(--proposal-file "$PROPOSAL_FILE")
  fi

  set +e
  "${cmd[@]}" >>"$SERVICE_LOG" 2>&1
  exit_code=$?
  set -e

  printf '[%s] speedrun service exited with code %s; restarting in %ss\n' \
    "$(date -Is)" "$exit_code" "$RESTART_DELAY_SECONDS" >>"$SUPERVISOR_LOG"
  sleep "$RESTART_DELAY_SECONDS"
done
