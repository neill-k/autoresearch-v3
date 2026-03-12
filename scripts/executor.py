from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from db import (
    RESULTS_TSV,
    ROOT,
    connect,
    get_baseline,
    get_user_config,
    immediate_transaction,
    init_db,
    run_with_lock_retry,
    set_baseline,
    utc_now,
)
from parse_run_log import parse_run_log_file

MAX_CRASH_RETRIES = 1
RUN_LOG_ACTIVE_GRACE_SECONDS = 90
RUNNING_EXPERIMENT_STALE_SECONDS = 900
RETRYABLE_CRASH_PATTERNS = (
    "syntaxerror",
    "indentationerror",
    "nameerror",
    "attributeerror",
    "keyerror",
    "indexerror",
    "typeerror",
    "valueerror",
    "assertionerror",
    "torchruntimeerror",
    "backendcompilerfailed",
    "subprocexception",
    "triton",
    "does not match the size",
    "size mismatch",
    "shape mismatch",
    "expected all tensors to be on the same device",
    "has no attribute",
    "not defined",
)
NONRETRYABLE_CRASH_PATTERNS = (
    "out of memory",
    "oom",
    "no space left on device",
    "killed",
)


def trigger_dashboard_sync(reason: str) -> None:
    subprocess.Popen(
        ["python", "scripts/dashboard_sync.py", "--reason", reason],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def claim_next_experiment(conn: sqlite3.Connection) -> sqlite3.Row | None:
    with immediate_transaction(conn):
        row = conn.execute(
            """
            SELECT * FROM experiments
            WHERE status = 'queued'
            ORDER BY id ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE experiments SET status = 'running', started_at = ? WHERE id = ?",
            (utc_now(), row["id"]),
        )
    return conn.execute("SELECT * FROM experiments WHERE id = ?", (row["id"],)).fetchone()


def append_results_row(commit_hash: str, val_bpb: float, num_steps: int | None, memory_gb: float, status: str, description: str) -> None:
    exists = RESULTS_TSV.exists()
    with RESULTS_TSV.open("a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["commit", "val_bpb", "num_steps", "memory_gb", "status", "description"],
            delimiter="\t",
        )
        if not exists or RESULTS_TSV.stat().st_size == 0:
            writer.writeheader()
        writer.writerow({
            "commit": commit_hash,
            "val_bpb": f"{val_bpb:.6f}",
            "num_steps": "" if num_steps is None else str(num_steps),
            "memory_gb": f"{memory_gb:.1f}",
            "status": status,
            "description": description,
        })


def remove_worktree(path_str: str | None) -> None:
    if not path_str:
        return
    worktree_path = Path(path_str)
    subprocess.run(["git", "worktree", "remove", "--force", str(worktree_path)], cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if worktree_path.exists():
        shutil.rmtree(worktree_path, ignore_errors=True)


def run_experiment(row: sqlite3.Row) -> tuple[dict, int]:
    worktree_path = Path(row["worktree_path"])
    run_log = worktree_path / "run.log"
    env = dict(os.environ)
    env["OPTISEARCH_EXPERIMENT_DESCRIPTION"] = row["description"]
    env["OPTISEARCH_EXPERIMENT_STATUS"] = ""
    with run_log.open("w") as f:
        proc = subprocess.run(
            ["uv", "run", "train.py"],
            cwd=worktree_path,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    summary = parse_run_log_file(run_log)
    return summary, proc.returncode


def run_log_path(row: sqlite3.Row) -> Path:
    if row["run_log_path"]:
        return Path(row["run_log_path"])
    return Path(row["worktree_path"]) / "run.log"


def started_seconds_ago(row: sqlite3.Row) -> float | None:
    started_at = row["started_at"]
    if not started_at:
        return None
    try:
        started = datetime.fromisoformat(started_at)
    except ValueError:
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - started).total_seconds())


def crash_reason(summary: dict, returncode: int) -> str:
    tail = str(summary.get("tail", "")).strip()
    if tail:
        last_line = tail.splitlines()[-1].strip()
        if last_line:
            return f"train.py crashed: {last_line}"
    return f"train.py crashed with returncode {returncode} or did not emit final summary"


def is_retryable_crash(summary: dict, returncode: int) -> bool:
    tail = str(summary.get("tail", "")).lower()
    if not tail:
        return returncode != 0
    if any(pattern in tail for pattern in NONRETRYABLE_CRASH_PATTERNS):
        return False
    if any(pattern in tail for pattern in RETRYABLE_CRASH_PATTERNS):
        return True
    return False


def record_outcome(conn: sqlite3.Connection, row: sqlite3.Row, summary: dict, returncode: int) -> str:
    baseline = get_baseline(conn)
    memory_gb = float(summary.get("peak_vram_mb", 0.0)) / 1024.0
    val_bpb = float(summary.get("val_bpb", 0.0)) if summary.get("status") == "ok" else 0.0
    num_steps = int(summary["num_steps"]) if summary.get("status") == "ok" and "num_steps" in summary else None

    decision = "crash"
    reason = crash_reason(summary, returncode)
    retry_count = int(row["retry_count"] or 0) if "retry_count" in row.keys() else 0
    should_append_results = False

    if summary.get("status") == "ok":
        threshold = row["baseline_val_bpb"]
        decision = "keep" if threshold is None or val_bpb < float(threshold) else "discard"
        reason = f"compared against plan baseline {threshold}"
    elif is_retryable_crash(summary, returncode) and retry_count < MAX_CRASH_RETRIES:
        decision = "retry"
        reason = f"retryable crash, requeueing attempt {retry_count + 1}/{MAX_CRASH_RETRIES}: {reason}"

    if decision == "retry":
        conn.execute(
            """
            UPDATE experiments
            SET status = 'queued', started_at = NULL, finished_at = NULL, run_log_path = ?, summary_json = ?,
                decision_reason = ?, retry_count = COALESCE(retry_count, 0) + 1
            WHERE id = ?
            """,
            (
                str(run_log_path(row)),
                json.dumps(summary, sort_keys=True),
                reason,
                row["id"],
            ),
        )
    else:
        conn.execute(
            """
            UPDATE experiments
            SET status = ?, finished_at = ?, local_val_bpb = ?, num_steps = ?, peak_memory_gb = ?,
                run_log_path = ?, summary_json = ?, decision_reason = ?,
                validation_status = CASE WHEN ? = 'keep' THEN 'eligible' ELSE validation_status END
            WHERE id = ?
            """,
            (
                decision,
                utc_now(),
                val_bpb if decision != "crash" else None,
                num_steps if decision != "crash" else None,
                memory_gb if decision != "crash" else None,
                str(run_log_path(row)),
                json.dumps(summary, sort_keys=True),
                reason,
                decision,
                row["id"],
            ),
        )
        should_append_results = True

    if decision == "keep":
        current_bpb = float(baseline["baseline_val_bpb"]) if baseline else None
        if current_bpb is None or val_bpb < current_bpb:
            set_baseline(conn, row["commit_hash"], val_bpb)
            subprocess.run(["git", "branch", "-f", "autoresearch/baseline", row["commit_hash"]], cwd=ROOT, check=False)

    conn.commit()

    if should_append_results:
        append_results_row(row["commit_hash"], val_bpb, num_steps, memory_gb, decision, row["description"])

    if decision != "retry":
        remove_worktree(row["worktree_path"])
    if decision == "keep":
        trigger_replan()
    trigger_dashboard_sync(f"experiment-{row['id']}-{decision}")

    print(
        json.dumps(
            {
                "experiment_id": row["id"],
                "returncode": returncode,
                "decision": decision,
                "val_bpb": val_bpb if decision != "crash" else None,
                "peak_memory_gb": memory_gb if decision != "crash" else None,
                "retry_count": retry_count + 1 if decision == "retry" else retry_count,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return decision


def record_outcome_with_retry(row: sqlite3.Row, summary: dict, returncode: int) -> str:
    def write_outcome() -> str:
        with connect() as conn:
            return record_outcome(conn, row, summary, returncode)

    return run_with_lock_retry(write_outcome)


def recover_orphaned_running_experiment(conn: sqlite3.Connection, poll_seconds: int) -> str | None:
    row = conn.execute(
        """
        SELECT *
        FROM experiments
        WHERE status = 'running'
        ORDER BY started_at ASC, id ASC
        LIMIT 1
        """
    ).fetchone()
    if row is None:
        return None

    log_path = run_log_path(row)
    if log_path.exists():
        age = time.time() - log_path.stat().st_mtime
        if age < RUN_LOG_ACTIVE_GRACE_SECONDS:
            return "wait"
        summary = parse_run_log_file(log_path)
        return record_outcome_with_retry(row, summary, returncode=-1)

    started_age = started_seconds_ago(row)
    if started_age is not None and started_age < max(RUNNING_EXPERIMENT_STALE_SECONDS, poll_seconds * 2):
        return "wait"

    summary = {"status": "crash", "tail": "executor recovered orphaned running experiment without a fresh run.log"}
    return record_outcome_with_retry(row, summary, returncode=-1)



def trigger_replan() -> None:
    config = get_user_config()
    batch_size = str(config.get("planner_batch_size", 3))
    min_queue = str(config.get("min_queued_experiments", 2))
    planner_interval = str(config.get("planner_interval_minutes", 30))
    subprocess.Popen(
        [
            "python",
            "scripts/planner.py",
            "--force",
            "--batch-size",
            batch_size,
            "--min-queue",
            min_queue,
            "--planner-interval-minutes",
            planner_interval,
            "--trigger-reason",
            "new-baseline",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()

    init_db()

    while True:
        with connect() as conn:
            recovery = recover_orphaned_running_experiment(conn, args.poll_seconds)
            if recovery == "wait":
                if args.once:
                    print("waiting on possibly active running experiment")
                    return
                time.sleep(min(args.poll_seconds, RUN_LOG_ACTIVE_GRACE_SECONDS))
                continue

            baseline = get_baseline(conn)
            row = claim_next_experiment(conn)
            if row is None:
                if args.once:
                    print("no queued experiments")
                    return
                time.sleep(args.poll_seconds)
                continue

        trigger_dashboard_sync(f"experiment-{row['id']}-running")
        summary, returncode = run_experiment(row)

        record_outcome_with_retry(row, summary, returncode)

        if args.once:
            return


if __name__ == "__main__":
    main()
