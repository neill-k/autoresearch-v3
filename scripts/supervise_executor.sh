#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLL_SECONDS="${POLL_SECONDS:-60}"
RESTART_DELAY_SECONDS="${RESTART_DELAY_SECONDS:-10}"
SUPERVISOR_LOG="$ROOT/state/executor.supervisor.log"
SERVICE_LOG="$ROOT/state/executor.log"
PLANNER_SUPERVISOR="$ROOT/scripts/supervise_planner.sh"

mkdir -p "$ROOT/state"
cd "$ROOT"

ensure_planner_supervisor() {
  if pgrep -f "$PLANNER_SUPERVISOR" >/dev/null 2>&1; then
    return
  fi

  planner_pid="$(setsid "$PLANNER_SUPERVISOR" </dev/null > /dev/null 2>&1 & printf '%s' "$!")"
  printf '[%s] started planner supervisor pid %s\n' "$(date -Is)" "$planner_pid" >>"$SUPERVISOR_LOG"
}

python scripts/init_loop.py >>"$SUPERVISOR_LOG" 2>&1 || true
ensure_planner_supervisor

while true; do
  ensure_planner_supervisor
  printf '[%s] starting executor (poll=%ss)\n' "$(date -Is)" "$POLL_SECONDS" >>"$SUPERVISOR_LOG"
  set +e
  python scripts/executor.py --poll-seconds "$POLL_SECONDS" >>"$SERVICE_LOG" 2>&1
  exit_code=$?
  set -e
  printf '[%s] executor exited with code %s; restarting in %ss\n' "$(date -Is)" "$exit_code" "$RESTART_DELAY_SECONDS" >>"$SUPERVISOR_LOG"
  sleep "$RESTART_DELAY_SECONDS"
done
