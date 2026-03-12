from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar


ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
DB_PATH = STATE_DIR / "autoresearch.db"
RESULTS_TSV = ROOT / "results.tsv"
WORKTREES_DIR = ROOT / "worktrees"
VALIDATION_OUTBOX_DIR = ROOT / "validation_outbox"
VALIDATION_INBOX_DIR = ROOT / "validation_inbox"
CONFIG_PATH = STATE_DIR / "config.json"
NOTES_PATH = STATE_DIR / "notes.md"
SQLITE_BUSY_TIMEOUT_MS = 30_000
SQLITE_LOCK_MAX_ATTEMPTS = 12
SQLITE_LOCK_BACKOFF_INITIAL_SECONDS = 0.25
SQLITE_LOCK_BACKOFF_MULTIPLIER = 2.0
SQLITE_LOCK_BACKOFF_MAX_SECONDS = 8.0

T = TypeVar("T")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_runtime_dirs() -> None:
    STATE_DIR.mkdir(exist_ok=True)
    WORKTREES_DIR.mkdir(exist_ok=True)
    VALIDATION_OUTBOX_DIR.mkdir(exist_ok=True)
    VALIDATION_INBOX_DIR.mkdir(exist_ok=True)


def connect() -> sqlite3.Connection:
    ensure_runtime_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    return conn


def init_db() -> None:
    ensure_runtime_dirs()
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS baseline_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                baseline_commit TEXT NOT NULL,
                baseline_val_bpb REAL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS planner_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                baseline_commit TEXT NOT NULL,
                status TEXT NOT NULL,
                trigger_reason TEXT,
                summary TEXT,
                response_json TEXT
            );

            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                planner_run_id INTEGER REFERENCES planner_runs(id),
                slug TEXT NOT NULL,
                description TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                expected_direction TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'medium',
                baseline_commit TEXT NOT NULL,
                baseline_val_bpb REAL,
                branch_name TEXT,
                worktree_path TEXT,
                commit_hash TEXT,
                materialization_note TEXT,
                planner_notes TEXT,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                queued_at TEXT,
                started_at TEXT,
                finished_at TEXT,
                local_val_bpb REAL,
                num_steps INTEGER,
                peak_memory_gb REAL,
                run_log_path TEXT,
                summary_json TEXT,
                decision_reason TEXT,
                validation_status TEXT NOT NULL DEFAULT 'unsubmitted'
            );

            CREATE TABLE IF NOT EXISTS validation_packages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL UNIQUE REFERENCES experiments(id),
                created_at TEXT NOT NULL,
                package_dir TEXT NOT NULL,
                tarball_path TEXT NOT NULL,
                sbatch_path TEXT NOT NULL,
                status TEXT NOT NULL,
                manifest_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS validation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                package_id INTEGER NOT NULL REFERENCES validation_packages(id),
                variant TEXT NOT NULL,
                seed INTEGER NOT NULL,
                status TEXT NOT NULL,
                val_bpb REAL,
                peak_memory_gb REAL,
                summary_json TEXT NOT NULL,
                imported_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_experiments_status_created
            ON experiments(status, created_at);

            CREATE INDEX IF NOT EXISTS idx_validation_packages_status
            ON validation_packages(status, created_at);
            """
        )
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(experiments)").fetchall()}
        if "num_steps" not in columns:
            conn.execute("ALTER TABLE experiments ADD COLUMN num_steps INTEGER")
        if "retry_count" not in columns:
            conn.execute("ALTER TABLE experiments ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0")


def ensure_results_header() -> None:
    if RESULTS_TSV.exists() and RESULTS_TSV.read_text().strip():
        return
    RESULTS_TSV.write_text("commit\tval_bpb\tnum_steps\tmemory_gb\tstatus\tdescription\n")


def load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def get_user_config() -> dict:
    return load_json(CONFIG_PATH, {})


def get_user_notes() -> str:
    if not NOTES_PATH.exists():
        return ""
    return NOTES_PATH.read_text().strip()


def get_baseline(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM baseline_state WHERE id = 1").fetchone()


def set_baseline(conn: sqlite3.Connection, commit_hash: str, val_bpb: float | None) -> None:
    now = utc_now()
    conn.execute(
        """
        INSERT INTO baseline_state (id, baseline_commit, baseline_val_bpb, updated_at)
        VALUES (1, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            baseline_commit = excluded.baseline_commit,
            baseline_val_bpb = excluded.baseline_val_bpb,
            updated_at = excluded.updated_at
        """,
        (commit_hash, val_bpb, now),
    )


def recent_experiments(conn: sqlite3.Connection, limit: int = 8) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT id, description, hypothesis, status, baseline_commit, commit_hash,
               local_val_bpb, peak_memory_gb, validation_status, decision_reason
        FROM experiments
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def recent_validation_summaries(conn: sqlite3.Connection, limit: int = 4) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT vp.id, vp.experiment_id, vp.status, vp.created_at,
               COUNT(vr.id) AS runs_imported
        FROM validation_packages vp
        LEFT JOIN validation_results vr ON vr.package_id = vp.id
        GROUP BY vp.id
        ORDER BY vp.id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def queued_experiment_count(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) AS n FROM experiments WHERE status = 'queued'").fetchone()
    return int(row["n"])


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
