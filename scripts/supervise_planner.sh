#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset CLAUDECODE
BATCH_SIZE="${BATCH_SIZE:-6}"
MIN_QUEUE="${MIN_QUEUE:-6}"
PLANNER_INTERVAL_MINUTES="${PLANNER_INTERVAL_MINUTES:-30}"
RESTART_DELAY_SECONDS="${RESTART_DELAY_SECONDS:-10}"
IMMEDIATE_FIRST_RUN="${IMMEDIATE_FIRST_RUN:-1}"
export PLANNER_PROPOSAL_MODE="${PLANNER_PROPOSAL_MODE:-single}"
export COUNCIL_TIMEOUT_SECONDS="${COUNCIL_TIMEOUT_SECONDS:-5400}"
export AGENT_TIMEOUT_SECONDS="${AGENT_TIMEOUT_SECONDS:-5400}"
SUPERVISOR_LOG="$ROOT/state/planner.supervisor.log"
SERVICE_LOG="$ROOT/state/planner.cadence.log"

mkdir -p "$ROOT/state"
cd "$ROOT"

recover_abandoned_planner_runs() {
  if pgrep -f "python scripts/planner.py" >/dev/null 2>&1; then
    return
  fi

  recovered_runs="$(
    python3 - "$ROOT" <<'PY'
import json
import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1])
db_path = root / "state" / "autoresearch.db"
if not db_path.exists():
    raise SystemExit(0)

conn = sqlite3.connect(db_path)
rows = conn.execute("SELECT id FROM planner_runs WHERE status = 'running' ORDER BY id").fetchall()
if not rows:
    raise SystemExit(0)

run_ids = [row[0] for row in rows]
payload = json.dumps({"error": "planner supervisor restarted after abandoned run"})
conn.execute(
    "UPDATE planner_runs SET status = 'failed', response_json = ? WHERE status = 'running'",
    (payload,),
)
conn.commit()
print(" ".join(str(run_id) for run_id in run_ids))
PY
  )"

  if [[ -n "$recovered_runs" ]]; then
    printf '[%s] marked abandoned planner runs failed: %s\n' "$(date -Is)" "$recovered_runs" >>"$SUPERVISOR_LOG"
  fi
}

python scripts/init_loop.py >>"$SUPERVISOR_LOG" 2>&1 || true
recover_abandoned_planner_runs

first_run="$IMMEDIATE_FIRST_RUN"
while true; do
  if [[ "$first_run" != "1" ]]; then
    sleep "$((PLANNER_INTERVAL_MINUTES * 60))"
  fi
  first_run=0

  printf '[%s] starting planner (batch=%s min_queue=%s interval=%sm)\n' \
    "$(date -Is)" "$BATCH_SIZE" "$MIN_QUEUE" "$PLANNER_INTERVAL_MINUTES" >>"$SUPERVISOR_LOG"

  set +e
  python scripts/planner.py \
    --batch-size "$BATCH_SIZE" \
    --min-queue "$MIN_QUEUE" \
    --planner-interval-minutes "$PLANNER_INTERVAL_MINUTES" \
    --trigger-reason background-cadence >>"$SERVICE_LOG" 2>&1
  exit_code=$?
  set -e

  if [[ "$exit_code" -ne 0 ]]; then
    printf '[%s] planner exited with code %s; retrying in %ss\n' \
      "$(date -Is)" "$exit_code" "$RESTART_DELAY_SECONDS" >>"$SUPERVISOR_LOG"
    sleep "$RESTART_DELAY_SECONDS"
    first_run=1
  else
    printf '[%s] planner run completed\n' "$(date -Is)" >>"$SUPERVISOR_LOG"
  fi
done
