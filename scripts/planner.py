from __future__ import annotations

import argparse
import math
import json
import os
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

from agent_cli import planner_model, run_claude_json, run_council
from db import (
    ROOT,
    WORKTREES_DIR,
    connect,
    get_baseline,
    get_user_config,
    get_user_notes,
    init_db,
    queued_experiment_count,
    recent_experiments,
    recent_validation_summaries,
    utc_now,
)


PLANNER_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "experiments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "description": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "expected_direction": {"type": "string", "enum": ["better", "worse", "uncertain"]},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "edit_instructions": {"type": "string"}
                },
                "required": ["slug", "description", "hypothesis", "expected_direction", "priority", "edit_instructions"],
                "additionalProperties": False
            }
        }
    },
    "required": ["summary", "experiments"],
    "additionalProperties": False
}

MATERIALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "implementation_note": {"type": "string"},
        "changed_regions": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["implementation_note", "changed_regions"],
    "additionalProperties": False
}

MAX_MATERIALIZATION_ATTEMPTS = 3
MAX_RECENT_EXPERIMENTS = 4
MAX_VALIDATION_SUMMARIES = 2
MAX_NOTES_CHARS = 1800


def git_output(*args: str, cwd: Path = ROOT) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).rstrip()
    except Exception:
        return ""


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug[:40] or "experiment"


def _truncate_middle(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    marker = "\n\n...[snip]...\n\n"
    head = max(0, int(max_chars * 0.7) - len(marker) // 2)
    tail = max(0, max_chars - head - len(marker))
    return f"{text[:head].rstrip()}{marker}{text[-tail:].lstrip()}"


def build_planner_prompt(batch_size: int, baseline_commit: str, baseline_val_bpb: float | None, conn: sqlite3.Connection) -> str:
    prompt_template = (ROOT / "prompts" / "planner_batch.md").read_text().rstrip()
    notes = _truncate_middle(get_user_notes(), MAX_NOTES_CHARS)
    config = get_user_config()
    recent = recent_experiments(conn, limit=MAX_RECENT_EXPERIMENTS)
    validations = recent_validation_summaries(conn, limit=MAX_VALIDATION_SUMMARIES)
    counts = conn.execute(
        """
        SELECT
            SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) AS queued,
            SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
            SUM(CASE WHEN status = 'keep' THEN 1 ELSE 0 END) AS keeps,
            SUM(CASE WHEN status = 'discard' THEN 1 ELSE 0 END) AS discards,
            SUM(CASE WHEN status = 'stale' THEN 1 ELSE 0 END) AS stale,
            SUM(CASE WHEN status = 'backlog' THEN 1 ELSE 0 END) AS backlog
        FROM experiments
        """
    ).fetchone()
    lines = [prompt_template, "", f"batch_size: {batch_size}", ""]
    lines.append(f"Current UTC date: {utc_now()}")
    lines.append("")
    lines.append("Loop configuration:")
    lines.append(json.dumps(config, indent=2, sort_keys=True))
    lines.append("")
    lines.append("Current baseline:")
    lines.append(json.dumps({
        "baseline_commit": baseline_commit,
        "baseline_val_bpb": baseline_val_bpb,
    }, indent=2, sort_keys=True))
    lines.append("")
    if notes:
        lines.append("Research notes:")
        lines.append(notes)
        lines.append("")
    lines.append("Quick local snapshot:")
    lines.append(
        json.dumps(
            {
                "queued": counts["queued"] or 0,
                "running": counts["running"] or 0,
                "keeps": counts["keeps"] or 0,
                "discards": counts["discards"] or 0,
                "stale": counts["stale"] or 0,
                "backlog": counts["backlog"] or 0,
            },
            indent=2,
            sort_keys=True,
        )
    )
    lines.append("")
    lines.append("Recent local experiments (brief):")
    if recent:
        for row in recent:
            lines.append(
                f"- exp {row['id']} | {row['status']} | val_bpb={row['local_val_bpb']} | "
                f"validation={row['validation_status']} | {row['description']}"
            )
    else:
        lines.append("- none")
    lines.append("")
    lines.append("Recent validation packages:")
    if validations:
        for row in validations:
            lines.append(
                f"- package {row['id']} for exp {row['experiment_id']} | status={row['status']} | runs_imported={row['runs_imported']}"
            )
    else:
        lines.append("- none")
    lines.append("")
    lines.append("Inspect these local files and commands yourself before proposing experiments:")
    lines.append("- optimizer source: ./optimizer.py")
    lines.append(f"- baseline source snapshot: git show {baseline_commit}:optimizer.py")
    lines.append("- optimizer history: git log --oneline --decorate -n 30 -- optimizer.py")
    lines.append("- recent ledger: ./results.tsv")
    lines.append("- quick state summary: python scripts/morning_brief.py")
    lines.append("- SQLite deep dive: ./state/autoresearch.db")
    lines.append(
        "- example SQLite query: sqlite3 state/autoresearch.db \"select id,status,description,local_val_bpb,decision_reason from experiments order by id desc limit 20;\""
    )
    return "\n".join(lines) + "\n"


def proposal_mode() -> str:
    configured = os.getenv("PLANNER_PROPOSAL_MODE", "").strip().lower()
    if configured in {"single", "council"}:
        return configured
    return "single"


def _build_coordinator_context_digest(conn: sqlite3.Connection, baseline_commit: str,
                                      baseline_val_bpb: float | None) -> str:
    """Compact context digest for the coordinator — just the facts it needs to judge proposals."""
    lines = [
        "## Context digest",
        "",
        f"Baseline: commit {baseline_commit}, val_bpb={baseline_val_bpb}",
        "",
        "Key recent outcomes:",
    ]
    recent = recent_experiments(conn)
    if recent:
        for row in recent:
            lines.append(
                f"- exp {row['id']} | {row['status']} | val_bpb={row['local_val_bpb']} | {row['description']}"
            )
    else:
        lines.append("- none")
    lines.append("")
    backlog = conn.execute(
        """
        SELECT id, description, priority
        FROM experiments
        WHERE status = 'backlog'
        ORDER BY CASE priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, id ASC
        LIMIT 8
        """,
    ).fetchall()
    if backlog:
        lines.append("Backlog references:")
        for row in backlog:
            lines.append(f"- backlog {row['id']} | priority={row['priority']} | {row['description']}")
        lines.append("")
    return "\n".join(lines)


def build_coordinator_prompt(council_results: dict[str, dict | None], original_prompt: str,
                             batch_size: int, council_log_path: Path | None = None,
                             conn: sqlite3.Connection | None = None,
                             baseline_commit: str | None = None,
                             baseline_val_bpb: float | None = None) -> str:
    coordinator_template = (ROOT / "prompts" / "council_coordinator.md").read_text().rstrip()
    parts = [coordinator_template]
    # Compact context digest instead of the full original planner prompt.
    # The council already digested the full context (optimizer.py source, config, notes,
    # planner template). The coordinator only needs baseline facts and recent outcomes
    # to judge feasibility and avoid repeating failures.
    if conn is not None and baseline_commit is not None:
        parts.append(f"\n\n{_build_coordinator_context_digest(conn, baseline_commit, baseline_val_bpb)}")
    else:
        # Fallback: pass original prompt if DB context unavailable
        parts.append(f"\n\n## Original planner prompt (context):\n{original_prompt}")
    if council_log_path and council_log_path.exists():
        parts.append(f"\n\n## Full council deliberation transcript:\n{council_log_path.read_text()}")
    for model_name, response in council_results.items():
        if response:
            parts.append(f"\n\n## {model_name.upper()} final JSON proposal:\n{json.dumps(response, indent=2)}")
        else:
            parts.append(f"\n\n## {model_name.upper()}: FAILED (no response)")
    parts.append(f"\n\nSelect the best {batch_size} experiments from across all proposals.")
    return "\n".join(parts) + "\n"


def build_materialize_prompt(spec: dict, *, attempt: int, previous_error: str | None = None) -> str:
    prompt_template = (ROOT / "prompts" / "materialize_experiment.md").read_text().rstrip()
    retry_block = ""
    if attempt > 1:
        retry_block = (
            f"Materialization attempt: {attempt} of {MAX_MATERIALIZATION_ATTEMPTS}\n"
            "Previous attempt failed because no committed `optimizer.py` diff was detected.\n"
        )
        if previous_error:
            retry_block += f"Previous failure detail: {previous_error}\n"
        retry_block += (
            "Inspect the current `optimizer.py` in this worktree and make an actual edit that implements the spec.\n"
            "Do not return until `git diff -- optimizer.py` would be non-empty.\n\n"
        )
    return (
        f"{prompt_template}\n\n"
        f"{retry_block}"
        "Experiment spec:\n"
        f"{json.dumps(spec, indent=2, sort_keys=True)}\n\n"
        "Edit only optimizer.py in this worktree.\n"
    )


def ensure_clean_worktree(branch_name: str, worktree_path: Path, baseline_commit: str) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(worktree_path)], cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if worktree_path.exists():
        shutil.rmtree(worktree_path, ignore_errors=True)
    subprocess.run(["git", "branch", "-D", branch_name], cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "worktree", "add", "-b", branch_name, str(worktree_path), baseline_commit], cwd=ROOT, check=True)


def cleanup_worktree_branch(branch_name: str | None, worktree_path: Path | None) -> None:
    if worktree_path is not None:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_path)],
            cwd=ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if worktree_path.exists():
            shutil.rmtree(worktree_path, ignore_errors=True)
    if branch_name:
        subprocess.run(
            ["git", "branch", "-D", branch_name],
            cwd=ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def trigger_dashboard_sync(reason: str) -> None:
    subprocess.Popen(
        ["python", "scripts/dashboard_sync.py", "--reason", reason],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def restore_worktree_to_head(worktree_path: Path) -> None:
    subprocess.run(
        ["git", "restore", "--source", "HEAD", "--staged", "--worktree", "--", "."],
        cwd=worktree_path,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def restore_non_optimizer_changes(worktree_path: Path) -> None:
    changed = git_output("status", "--porcelain", cwd=worktree_path).splitlines()
    for line in changed:
        path = line[3:]
        if path != "optimizer.py":
            subprocess.run(["git", "restore", "--source", "HEAD", "--", path], cwd=worktree_path, check=True)


def optimizer_diff_exists(worktree_path: Path) -> bool:
    diff_exit = subprocess.run(["git", "diff", "--quiet", "--", "optimizer.py"], cwd=worktree_path, check=False)
    return diff_exit.returncode != 0


def materialize_experiment(spec: dict, worktree_path: Path) -> tuple[dict, int]:
    previous_error: str | None = None
    for attempt in range(1, MAX_MATERIALIZATION_ATTEMPTS + 1):
        restore_worktree_to_head(worktree_path)
        materialized = run_claude_json(
            build_materialize_prompt(spec, attempt=attempt, previous_error=previous_error),
            cwd=worktree_path,
            schema=MATERIALIZE_SCHEMA,
            model=planner_model(),
        )
        restore_non_optimizer_changes(worktree_path)
        if optimizer_diff_exists(worktree_path):
            return materialized, attempt
        previous_error = "materialization produced no optimizer.py diff"
    raise RuntimeError(
        f"materialization produced no optimizer.py diff after {MAX_MATERIALIZATION_ATTEMPTS} attempts"
    )


def commit_materialized_worktree(worktree_path: Path, description: str) -> str:
    restore_non_optimizer_changes(worktree_path)
    if not optimizer_diff_exists(worktree_path):
        raise RuntimeError("materialization produced no optimizer.py diff")
    subprocess.run(["git", "add", "optimizer.py"], cwd=worktree_path, check=True)
    subprocess.run(["git", "commit", "-m", f"experiment: {description}"], cwd=worktree_path, check=True)
    return git_output("rev-parse", "--short", "HEAD", cwd=worktree_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--min-queue", type=int, default=2)
    parser.add_argument("--planner-interval-minutes", type=float, default=30.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--trigger-reason", default="cron")
    args = parser.parse_args()

    init_db()
    with connect() as conn:
        baseline = get_baseline(conn)
        if baseline is None:
            raise SystemExit("baseline_state is missing; run scripts/init_loop.py first")
        config = get_user_config()
        queue_depth = queued_experiment_count(conn)
        running_row = conn.execute("SELECT COUNT(*) AS n FROM experiments WHERE status = 'running'").fetchone()
        in_flight = queue_depth + int(running_row["n"])
        minutes_per_run = float(config.get("max_runtime_minutes", 5))
        coverage_target = max(args.min_queue, math.ceil(args.planner_interval_minutes / minutes_per_run))
        if not args.force and in_flight >= coverage_target:
            print(
                f"queue coverage is sufficient: in_flight={in_flight}, "
                f"coverage_target={coverage_target}, interval_minutes={args.planner_interval_minutes}"
            )
            return

        prompt = build_planner_prompt(args.batch_size, baseline["baseline_commit"], baseline["baseline_val_bpb"], conn)
        now = utc_now()
        cursor = conn.execute(
            """
            INSERT INTO planner_runs (created_at, baseline_commit, status, trigger_reason)
            VALUES (?, ?, 'running', ?)
            """,
            (now, baseline["baseline_commit"], args.trigger_reason),
        )
        planner_run_id = int(cursor.lastrowid)
        conn.commit()

        response: dict | None = None
        branch_name: str | None = None
        worktree_path: Path | None = None
        failed_exp_id: int | None = None
        queued_count = 0
        materialization_failures: list[dict[str, object]] = []

        try:
            if proposal_mode() == "council":
                council_results, council_log_path = run_council(
                    prompt, cwd=ROOT, schema=PLANNER_SCHEMA, planner_run_id=planner_run_id,
                )
                coordinator_prompt = build_coordinator_prompt(
                    council_results, prompt, args.batch_size, council_log_path,
                    conn=conn,
                    baseline_commit=baseline["baseline_commit"],
                    baseline_val_bpb=baseline["baseline_val_bpb"],
                )
                response = run_claude_json(coordinator_prompt, cwd=ROOT, schema=PLANNER_SCHEMA, model=planner_model())
            else:
                response = run_claude_json(prompt, cwd=ROOT, schema=PLANNER_SCHEMA, model=planner_model())
            for spec in response["experiments"][: args.batch_size]:
                slug = slugify(spec["slug"])
                cursor = conn.execute(
                    """
                    INSERT INTO experiments (
                        planner_run_id, slug, description, hypothesis, expected_direction, priority,
                        baseline_commit, baseline_val_bpb, status, created_at, planner_notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?)
                    """,
                    (
                        planner_run_id,
                        slug,
                        spec["description"],
                        spec["hypothesis"],
                        spec["expected_direction"],
                        spec["priority"],
                        baseline["baseline_commit"],
                        baseline["baseline_val_bpb"],
                        now,
                        spec["edit_instructions"],
                    ),
                )
                exp_id = int(cursor.lastrowid)
                failed_exp_id = exp_id
                conn.commit()
                branch_name = f"autoresearch/exp-{exp_id:04d}-{slug}"
                worktree_path = WORKTREES_DIR / f"exp-{exp_id:04d}-{slug}"
                try:
                    ensure_clean_worktree(branch_name, worktree_path, baseline["baseline_commit"])
                    materialized, attempts = materialize_experiment(spec, worktree_path)
                    commit_hash = commit_materialized_worktree(worktree_path, spec["description"])
                    implementation_note = materialized["implementation_note"]
                    if attempts > 1:
                        implementation_note = f"{implementation_note} (materialized after {attempts} attempts)"
                    conn.execute(
                        """
                        UPDATE experiments
                        SET branch_name = ?, worktree_path = ?, commit_hash = ?, materialization_note = ?,
                            status = 'queued', queued_at = ?
                        WHERE id = ?
                        """,
                        (
                            branch_name,
                            str(worktree_path),
                            commit_hash,
                            implementation_note,
                            utc_now(),
                            exp_id,
                        ),
                    )
                    conn.commit()
                    queued_count += 1
                    print(f"queued experiment {exp_id}: {spec['description']} ({commit_hash})")
                    branch_name = None
                    worktree_path = None
                    failed_exp_id = None
                except Exception as exc:
                    cleanup_worktree_branch(branch_name, worktree_path)
                    failure_note = f"materialization failed on {utc_now()}: {exc}"
                    conn.execute(
                        """
                        UPDATE experiments
                        SET status = 'backlog',
                            finished_at = ?,
                            branch_name = NULL,
                            worktree_path = NULL,
                            commit_hash = NULL,
                            materialization_note = ?,
                            decision_reason = ?
                        WHERE id = ?
                        """,
                        (
                            utc_now(),
                            failure_note,
                            failure_note,
                            exp_id,
                        ),
                    )
                    conn.commit()
                    materialization_failures.append(
                        {
                            "experiment_id": exp_id,
                            "slug": slug,
                            "error": str(exc),
                        }
                    )
                    branch_name = None
                    worktree_path = None
                    failed_exp_id = None

            planner_status = "completed" if queued_count > 0 or not materialization_failures else "failed"
            summary = response["summary"]
            stored_response = dict(response)
            if materialization_failures:
                failure_count = len(materialization_failures)
                summary = (
                    f"{summary}\n\nMaterialization results: queued {queued_count} experiment(s), "
                    f"returned {failure_count} experiment(s) to backlog after retry exhaustion."
                )
                stored_response["materialization_failures"] = materialization_failures
            conn.execute(
                """
                UPDATE planner_runs
                SET status = ?, summary = ?, response_json = ?
                WHERE id = ?
                """,
                (
                    planner_status,
                    summary,
                    json.dumps(stored_response, sort_keys=True),
                    planner_run_id,
                ),
            )
            conn.commit()
            trigger_dashboard_sync(f"planner-run-{planner_run_id}-{planner_status}")
            if planner_status == "failed":
                raise RuntimeError("all planned experiments failed materialization after retry exhaustion")
        except Exception as exc:
            cleanup_worktree_branch(branch_name, worktree_path)
            if failed_exp_id is not None:
                failure_note = f"materialization failed on {utc_now()}: {exc}"
                conn.execute(
                    """
                    UPDATE experiments
                    SET status = 'backlog',
                        finished_at = ?,
                        branch_name = NULL,
                        worktree_path = NULL,
                        commit_hash = NULL,
                        materialization_note = ?,
                        decision_reason = ?
                    WHERE id = ?
                    """,
                    (
                        utc_now(),
                        failure_note,
                        failure_note,
                        failed_exp_id,
                    ),
                )
                conn.commit()
                failed_exp_id = None
            error_payload = {"error": str(exc)}
            if response is not None:
                error_payload["response"] = response
            conn.execute(
                """
                UPDATE planner_runs
                SET status = 'failed', response_json = ?
                WHERE id = ?
                """,
                (json.dumps(error_payload, sort_keys=True), planner_run_id),
            )
            conn.commit()
            trigger_dashboard_sync(f"planner-run-{planner_run_id}-failed")
            raise


if __name__ == "__main__":
    main()
