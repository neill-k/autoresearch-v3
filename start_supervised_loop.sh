#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/state"
cd "$ROOT"

executor_pid="$(setsid "$ROOT/scripts/supervise_executor.sh" </dev/null > /dev/null 2>&1 & printf '%s' "$!")"
planner_pid="$(setsid "$ROOT/scripts/supervise_planner.sh" </dev/null > /dev/null 2>&1 & printf '%s' "$!")"

printf 'executor supervisor pid: %s\n' "$executor_pid"
printf 'planner supervisor pid: %s\n' "$planner_pid"
