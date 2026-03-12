from __future__ import annotations

import json
import subprocess
from pathlib import Path

from db import CONFIG_PATH, NOTES_PATH, ROOT, connect, ensure_results_header, get_baseline, init_db, set_baseline


def git_output(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""

def maybe_init_git() -> None:
    if (ROOT / ".git").exists():
        return
    subprocess.run(["git", "init"], cwd=ROOT, check=True)
    subprocess.run(["git", "add", "."], cwd=ROOT, check=True)
    subprocess.run(["git", "commit", "-m", "Initial GB10-first v2 scaffold"], cwd=ROOT, check=True)


def main() -> None:
    init_db()
    ensure_results_header()
    maybe_init_git()
    head_commit = git_output("rev-parse", "--short", "HEAD")

    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps({
            "target_machine": "GB10",
            "search_scope": "optimizer-only",
            "agent_backend": "claude",
            "max_runtime_minutes": 5,
            "planner_batch_size": 3,
            "min_queued_experiments": 2,
            "planner_interval_minutes": 30,
            "validation_seeds": [42, 43, 44],
            "notes": "QB4 is reserved for scarce follow-up validation, not control-loop optimization."
        }, indent=2) + "\n")

    if not NOTES_PATH.exists():
        NOTES_PATH.write_text(
            "# Loop Notes\n\n"
            "- GB10 is the optimization target.\n"
            "- Keep prompts short; runtime state lives in SQLite.\n"
            "- Use cluster validation only for strong local candidates.\n"
        )

    with connect() as conn:
        if get_baseline(conn) is None:
            set_baseline(conn, head_commit, None)
            conn.commit()

    subprocess.run(["git", "branch", "-f", "autoresearch/baseline", head_commit], cwd=ROOT, check=False)
    print(f"Initialized loop state in {ROOT / 'state'}")
    print(f"Baseline commit: {head_commit or 'none'}")


if __name__ == "__main__":
    main()
