from __future__ import annotations

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from db import ROOT, STATE_DIR


DEFAULT_DASHBOARD_ROOT = ROOT.parent / "autoresearch-v3-dashboard"
FALLBACK_DASHBOARD_ROOT = ROOT.parent / "autoresearch-v2-dashboard"
LOG_PATH = STATE_DIR / "dashboard_sync.log"
LOCK_PATH = STATE_DIR / "dashboard_sync.lock"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    with LOG_PATH.open("a") as f:
        f.write(f"[{utc_now()}] {message}\n")


@contextmanager
def advisory_lock(lock_path: Path):
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("w") as lock_file:
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def dashboard_root() -> Path:
    configured = os.environ.get("AUTORESEARCH_DASHBOARD_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    if DEFAULT_DASHBOARD_ROOT.exists():
        return DEFAULT_DASHBOARD_ROOT.resolve()
    return FALLBACK_DASHBOARD_ROOT.resolve()


def current_branch(repo_root: Path) -> str:
    result = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
    branch = result.stdout.strip()
    return branch or "main"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reason", default="state-change")
    args = parser.parse_args()

    target = dashboard_root()
    if not target.exists():
        log(f"skip dashboard sync ({args.reason}): missing dashboard repo at {target}")
        return 0

    if not (target / "package.json").exists():
        log(f"skip dashboard sync ({args.reason}): {target} does not look like the dashboard repo")
        return 0

    with advisory_lock(LOCK_PATH) as acquired:
        if not acquired:
            log(f"skip dashboard sync ({args.reason}): sync already in progress")
            return 0

        sync = run(["npm", "run", "sync:data", "--", str(ROOT)], cwd=target)
        if sync.returncode != 0:
            log(f"sync failed ({args.reason}): {sync.stderr.strip() or sync.stdout.strip()}")
            return sync.returncode

        tracked_paths = ["data/dashboard.json", "public/data/experiments"]
        status = run(["git", "status", "--porcelain", "--"] + tracked_paths, cwd=target)
        if status.returncode != 0:
            log(f"status failed ({args.reason}): {status.stderr.strip() or status.stdout.strip()}")
            return status.returncode
        if not status.stdout.strip():
            log(f"no dashboard changes to publish ({args.reason})")
            return 0

        add = run(["git", "add", "--"] + tracked_paths, cwd=target)
        if add.returncode != 0:
            log(f"git add failed ({args.reason}): {add.stderr.strip() or add.stdout.strip()}")
            return add.returncode

        commit_message = f"dashboard: sync snapshot ({args.reason})"
        commit = run(["git", "commit", "-m", commit_message], cwd=target)
        if commit.returncode != 0:
            output = commit.stderr.strip() or commit.stdout.strip()
            if "nothing to commit" in output.lower():
                log(f"no dashboard commit needed ({args.reason})")
                return 0
            log(f"git commit failed ({args.reason}): {output}")
            return commit.returncode

        branch = current_branch(target)
        push = run(["git", "push", "origin", branch], cwd=target)
        if push.returncode != 0:
            log(f"git push failed ({args.reason}): {push.stderr.strip() or push.stdout.strip()}")
            return push.returncode

        log(f"published dashboard snapshot ({args.reason})")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
