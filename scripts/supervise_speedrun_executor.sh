#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLL_SECONDS="${POLL_SECONDS:-60}"
RESTART_DELAY_SECONDS="${RESTART_DELAY_SECONDS:-10}"
BATCH_SIZE="${BATCH_SIZE:-}"
MIN_QUEUE="${MIN_QUEUE:-}"
PLANNER_INTERVAL_MINUTES="${PLANNER_INTERVAL_MINUTES:-}"
PROPOSAL_FILE="${PROPOSAL_FILE:-}"
BASELINE_REF="${BASELINE_REF:-}"
SUPERVISOR_LOG="$ROOT/state/speedrun_executor.supervisor.log"
SERVICE_LOG="$ROOT/state/speedrun_executor.log"

mkdir -p "$ROOT/state"
cd "$ROOT"

runner=(uv run python)
init_cmd=("${runner[@]}" scripts/init_speedrun_loop.py)
if [[ -n "$BASELINE_REF" ]]; then
  init_cmd+=(--baseline-ref "$BASELINE_REF" --force)
fi
"${init_cmd[@]}" >>"$SUPERVISOR_LOG" 2>&1 || true

while true; do
  cmd=("${runner[@]}" scripts/executor_speedrun.py --poll-seconds "$POLL_SECONDS")
  if [[ -n "$BATCH_SIZE" ]]; then
    cmd+=(--batch-size "$BATCH_SIZE")
  fi
  if [[ -n "$MIN_QUEUE" ]]; then
    cmd+=(--min-queue "$MIN_QUEUE")
  fi
  if [[ -n "$PLANNER_INTERVAL_MINUTES" ]]; then
    cmd+=(--planner-interval-minutes "$PLANNER_INTERVAL_MINUTES")
  fi
  if [[ -n "$PROPOSAL_FILE" ]]; then
    cmd+=(--proposal-file "$PROPOSAL_FILE")
  fi

  printf '[%s] starting speedrun service (poll=%ss)\n' "$(date -Is)" "$POLL_SECONDS" >>"$SUPERVISOR_LOG"
  set +e
  "${cmd[@]}" >>"$SERVICE_LOG" 2>&1
  exit_code=$?
  set -e
  printf '[%s] speedrun service exited with code %s; restarting in %ss\n' \
    "$(date -Is)" "$exit_code" "$RESTART_DELAY_SECONDS" >>"$SUPERVISOR_LOG"
  sleep "$RESTART_DELAY_SECONDS"
done
