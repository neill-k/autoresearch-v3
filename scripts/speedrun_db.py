from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

try:
    from db import ROOT as DEFAULT_ROOT
except ModuleNotFoundError:  # pragma: no cover - import fallback for isolated tests
    DEFAULT_ROOT = Path(__file__).resolve().parent.parent

SQLITE_BUSY_TIMEOUT_MS = 30_000
SQLITE_LOCK_MAX_ATTEMPTS = 12
SQLITE_LOCK_BACKOFF_INITIAL_SECONDS = 0.25
SQLITE_LOCK_BACKOFF_MULTIPLIER = 2.0
SQLITE_LOCK_BACKOFF_MAX_SECONDS = 8.0
FINAL_SPEEDRUN_STATUSES = {
    "backlog",
    "crash",
    "crashed",
    "discard",
    "discarded",
    "ready_for_h100_validation",
    "rejected",
    "stale",
}

T = TypeVar("T")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class SpeedrunWorkspace:
    root: Path
    state_dir: Path
    db_path: Path
    worktrees_dir: Path
    prompts_dir: Path
    lanes_dir: Path
    runs_dir: Path
    config_path: Path
    notes_path: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> "SpeedrunWorkspace":
        repo_root = Path(root or DEFAULT_ROOT).resolve()
        state_dir = repo_root / "state"
        return cls(
            root=repo_root,
            state_dir=state_dir,
            db_path=state_dir / "autoresearch.db",
            worktrees_dir=repo_root / "worktrees",
            prompts_dir=repo_root / "prompts",
            lanes_dir=repo_root / "lanes",
            runs_dir=state_dir / "speedrun_runs",
            config_path=state_dir / "config.json",
            notes_path=state_dir / "notes.md",
        )

    def ensure_dirs(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)


def git_output(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


@contextmanager
def connect_workspace(workspace: SpeedrunWorkspace):
    workspace.ensure_dirs()
    conn = sqlite3.connect(workspace.db_path, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def is_locked_error(exc: sqlite3.OperationalError) -> bool:
    return "database is locked" in str(exc).lower()


def lock_backoff_seconds(attempt: int) -> float:
    return min(
        SQLITE_LOCK_BACKOFF_INITIAL_SECONDS * (SQLITE_LOCK_BACKOFF_MULTIPLIER ** attempt),
        SQLITE_LOCK_BACKOFF_MAX_SECONDS,
    )


def run_with_lock_retry(fn: Callable[[], T]) -> T:
    last_error: sqlite3.OperationalError | None = None
    for attempt in range(SQLITE_LOCK_MAX_ATTEMPTS):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if not is_locked_error(exc):
                raise
            last_error = exc
            if attempt == SQLITE_LOCK_MAX_ATTEMPTS - 1:
                raise
            time.sleep(lock_backoff_seconds(attempt))
    raise last_error or sqlite3.OperationalError("database is locked")


@contextmanager
def immediate_transaction(conn: sqlite3.Connection):
    run_with_lock_retry(lambda: conn.execute("BEGIN IMMEDIATE"))
    try:
        yield
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def speedrun_default_config() -> dict:
    lane_sequences = {
        "ml": ["gb10_smoke", "gb10_proxy_short", "gb10_proxy_long"],
        "hybrid": ["gb10_smoke", "gb10_proxy_short", "gb10_proxy_long"],
        "systems": ["gb10_smoke", "gb10_proxy_short"],
    }
    return {
        "speedrun": {
            "agent_backend": "codex",
            "agent_model": "gpt-5.4",
            "dashboard_root": "../autoresearch-v3-dashboard",
            "dashboard_sync_enabled": True,
            "planner_batch_size": 6,
            "min_queued_experiments": 1,
            "planner_interval_minutes": 30,
            "planner_timeout_seconds": 1800,
            "materialization_timeout_seconds": 900,
            "materialization_max_attempts": 2,
            "max_lane_attempts": 2,
            "running_run_stale_seconds": 900,
            "runner_script": "scripts/run_speedrun_lane.py",
            "runtime_regression_threshold_pct": 10.0,
            "systems_max_val_loss_delta": 0.02,
            "lane_sequences": lane_sequences,
            # Backward-compatible alias for callers written before the
            # lane_sequences rename landed.
            "candidate_lane_order": lane_sequences,
            "proposal_file": None,
        }
    }


def ensure_speedrun_config(workspace: SpeedrunWorkspace) -> None:
    defaults = speedrun_default_config()
    if not workspace.config_path.exists():
        workspace.config_path.write_text(json.dumps(defaults, indent=2, sort_keys=True) + "\n")
        return
    current = json.loads(workspace.config_path.read_text())
    merged = deep_merge(defaults, current)
    if merged != current:
        workspace.config_path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")


def get_speedrun_config(workspace: SpeedrunWorkspace) -> dict:
    ensure_speedrun_config(workspace)
    current = json.loads(workspace.config_path.read_text())
    config = deep_merge(speedrun_default_config(), current)["speedrun"]
    lane_sequences = dict(config.get("lane_sequences") or config.get("candidate_lane_order") or {})
    config["lane_sequences"] = lane_sequences
    config["candidate_lane_order"] = lane_sequences
    return config


def ensure_table_columns(conn: sqlite3.Connection, table_name: str, columns: dict[str, str]) -> None:
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
    for column_name, column_spec in columns.items():
        if column_name in existing:
            continue
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_spec}")


def init_speedrun_db(workspace: SpeedrunWorkspace) -> None:
    workspace.ensure_dirs()
    ensure_speedrun_config(workspace)
    with connect_workspace(workspace) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS speedrun_baseline_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                baseline_commit TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS speedrun_planner_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                baseline_commit TEXT NOT NULL,
                status TEXT NOT NULL,
                trigger_reason TEXT,
                summary TEXT,
                response_json TEXT
            );

            CREATE TABLE IF NOT EXISTS speedrun_experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                planner_run_id INTEGER REFERENCES speedrun_planner_runs(id),
                slug TEXT NOT NULL,
                description TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                candidate_class TEXT NOT NULL,
                expected_proxy_signature TEXT NOT NULL,
                priority TEXT NOT NULL,
                changed_surfaces_json TEXT NOT NULL,
                baseline_commit TEXT NOT NULL,
                branch_name TEXT,
                worktree_path TEXT,
                commit_hash TEXT,
                materialization_note TEXT,
                planner_notes TEXT,
                admissibility_status TEXT,
                admissibility_json TEXT,
                preflight_status TEXT,
                preflight_json TEXT,
                lane_sequence_json TEXT NOT NULL,
                current_lane TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                queued_at TEXT,
                started_at TEXT,
                finished_at TEXT,
                decision_reason TEXT,
                ready_summary_json TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS speedrun_baseline_runs (
                baseline_commit TEXT NOT NULL,
                lane_name TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                returncode INTEGER,
                metrics_path TEXT,
                log_path TEXT,
                worktree_path TEXT,
                summary_json TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                decision_reason TEXT,
                PRIMARY KEY (baseline_commit, lane_name)
            );

            CREATE TABLE IF NOT EXISTS speedrun_experiment_runs (
                experiment_id INTEGER NOT NULL REFERENCES speedrun_experiments(id),
                lane_name TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                returncode INTEGER,
                metrics_path TEXT,
                log_path TEXT,
                worktree_path TEXT,
                summary_json TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                decision_reason TEXT,
                PRIMARY KEY (experiment_id, lane_name)
            );

            CREATE INDEX IF NOT EXISTS idx_speedrun_experiments_status
            ON speedrun_experiments(status, created_at);

            CREATE INDEX IF NOT EXISTS idx_speedrun_baseline_runs_status
            ON speedrun_baseline_runs(status, created_at);

            CREATE INDEX IF NOT EXISTS idx_speedrun_experiment_runs_status
            ON speedrun_experiment_runs(status, created_at);
            """
        )
        baseline = conn.execute("SELECT * FROM speedrun_baseline_state WHERE id = 1").fetchone()
        if baseline is None:
            head_commit = git_output(workspace.root, "rev-parse", "--short", "HEAD")
            conn.execute(
                """
                INSERT INTO speedrun_baseline_state (id, baseline_commit, updated_at)
                VALUES (1, ?, ?)
                """,
                (head_commit, utc_now()),
            )
        ensure_table_columns(
            conn,
            "speedrun_baseline_runs",
            {
                "worktree_path": "TEXT",
                "summary_json": "TEXT",
                "attempt_count": "INTEGER NOT NULL DEFAULT 0",
                "decision_reason": "TEXT",
            },
        )
        ensure_table_columns(
            conn,
            "speedrun_experiment_runs",
            {
                "worktree_path": "TEXT",
                "summary_json": "TEXT",
                "attempt_count": "INTEGER NOT NULL DEFAULT 0",
                "decision_reason": "TEXT",
            },
        )
        conn.commit()


def get_speedrun_baseline(conn: sqlite3.Connection) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM speedrun_baseline_state WHERE id = 1").fetchone()
    if row is None:
        raise RuntimeError("speedrun_baseline_state is missing")
    return row


def set_speedrun_baseline(conn: sqlite3.Connection, commit_hash: str) -> None:
    conn.execute(
        """
        INSERT INTO speedrun_baseline_state (id, baseline_commit, updated_at)
        VALUES (1, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            baseline_commit = excluded.baseline_commit,
            updated_at = excluded.updated_at
        """,
        (commit_hash, utc_now()),
    )


def queued_speedrun_experiment_count(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM speedrun_experiments WHERE status IN ('queued', 'running')"
    ).fetchone()
    return int(row["n"])


def queued_speedrun_experiment_count_for_baseline(conn: sqlite3.Connection, baseline_commit: str) -> int:
    row = conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM speedrun_experiments
        WHERE baseline_commit = ? AND status IN ('queued', 'running')
        """,
        (baseline_commit,),
    ).fetchone()
    return int(row["n"])


def recent_speedrun_experiments(conn: sqlite3.Connection, limit: int = 8) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT id, description, candidate_class, status, baseline_commit, commit_hash, current_lane, decision_reason
        FROM speedrun_experiments
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def speedrun_status_counts(conn: sqlite3.Connection) -> sqlite3.Row:
    return conn.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) AS queued,
            SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
            SUM(CASE WHEN status = 'ready_for_h100_validation' THEN 1 ELSE 0 END) AS ready,
            SUM(CASE WHEN status IN ('discard', 'discarded') THEN 1 ELSE 0 END) AS discarded,
            SUM(CASE WHEN status IN ('crash', 'crashed') THEN 1 ELSE 0 END) AS crashes,
            SUM(CASE WHEN status = 'stale' THEN 1 ELSE 0 END) AS stale,
            SUM(CASE WHEN status = 'backlog' THEN 1 ELSE 0 END) AS backlog
        FROM speedrun_experiments
        """
    ).fetchone()


def lane_sequence_for_candidate_class(config: dict[str, Any], candidate_class: str) -> list[str]:
    lane_sequences = dict(speedrun_default_config()["speedrun"]["lane_sequences"])
    lane_sequences.update(config.get("lane_sequences") or config.get("candidate_lane_order") or {})
    sequence = lane_sequences.get(candidate_class)
    if not sequence:
        raise KeyError(f"unknown candidate class for lane sequence: {candidate_class}")
    return list(sequence)
