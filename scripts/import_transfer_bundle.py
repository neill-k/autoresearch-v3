from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

from db import ROOT, STATE_DIR, VALIDATION_OUTBOX_DIR, connect, ensure_results_header, get_baseline, init_db, set_baseline, utc_now


IMPORT_ARCHIVE_DIR = ROOT / "imports"


def git_output(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def import_results_into_db(conn, results_path: Path, local_baseline_commit: str, local_baseline_val: float, imported_head_commit: str) -> None:
    now = utc_now()
    with results_path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    for index, row in enumerate(rows, start=1):
        status = row["status"]
        original_commit = row["commit"]
        commit_hash = local_baseline_commit if original_commit == imported_head_commit else original_commit
        validation_status = "archived"
        if commit_hash == local_baseline_commit and status == "keep":
            validation_status = "eligible"
        conn.execute(
            """
            INSERT INTO experiments (
                slug, description, hypothesis, expected_direction, priority, baseline_commit, baseline_val_bpb,
                commit_hash, planner_notes, status, created_at, queued_at, started_at, finished_at,
                local_val_bpb, num_steps, peak_memory_gb, decision_reason, validation_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"imported-{index:04d}",
                row["description"],
                "imported-from-transfer-bundle",
                "better" if status == "keep" else "uncertain",
                "medium",
                local_baseline_commit,
                local_baseline_val,
                commit_hash,
                f"imported from transfer bundle; original_commit={original_commit}",
                status,
                now,
                now,
                now,
                now,
                float(row["val_bpb"]) if row["val_bpb"] else None,
                int(float(row["num_steps"])) if row.get("num_steps") else None,
                float(row["memory_gb"]) if row.get("memory_gb") else None,
                "imported historical result",
                validation_status,
            ),
        )


def import_backlog(conn, queued_path: Path, baseline_commit: str, baseline_val: float) -> None:
    items = json.loads(queued_path.read_text())
    validation_ranks = {}
    validation_candidates_path = queued_path.parent / "validation_candidates.json"
    if validation_candidates_path.exists():
        for item in json.loads(validation_candidates_path.read_text()):
            validation_ranks[item["task_id"]] = item

    now = utc_now()
    for item in items:
        candidate = validation_ranks.get(item["task_id"])
        note = item["rationale"]
        if candidate is not None:
            note += f" | validation_candidate_rank={candidate['priority']} | validation_rationale={candidate['rationale']}"
        conn.execute(
            """
            INSERT INTO experiments (
                slug, description, hypothesis, expected_direction, priority, baseline_commit, baseline_val_bpb,
                planner_notes, status, created_at, decision_reason, validation_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'backlog', ?, ?, 'unsubmitted')
            """,
            (
                f"backlog-{item['task_id']}",
                item["subject"],
                item["rationale"],
                "uncertain",
                item.get("priority", "medium"),
                baseline_commit,
                baseline_val,
                note,
                now,
                "imported queued experiment from transfer bundle",
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--source-repo", type=Path, default=None)
    args = parser.parse_args()

    bundle_dir = args.bundle_dir.resolve()
    if not bundle_dir.exists():
        raise SystemExit(f"bundle directory not found: {bundle_dir}")
    source_repo = args.source_repo.resolve() if args.source_repo else bundle_dir.parent

    optimizer_src = source_repo / "optimizer.py"
    if not optimizer_src.exists():
        raise SystemExit(f"missing optimizer.py in source repo: {optimizer_src}")

    archive_dir = IMPORT_ARCHIVE_DIR / f"{source_repo.name}-transfer"
    archive_dir.parent.mkdir(exist_ok=True)
    copy_tree(bundle_dir, archive_dir)

    copy_file(bundle_dir / "train.py", ROOT / "train.py")
    copy_file(optimizer_src, ROOT / "optimizer.py")
    copy_file(bundle_dir / "program.md", ROOT / "program.md")
    if (source_repo / "CLAUDE.md").exists():
        copy_file(source_repo / "CLAUDE.md", ROOT / "CLAUDE.md")
    copy_file(bundle_dir / "results.tsv", ROOT / "results.tsv")
    if (bundle_dir / "recent_logs").exists():
        copy_tree(bundle_dir / "recent_logs", STATE_DIR / "imported_logs" / source_repo.name)
    copy_file(bundle_dir / "summary.md", STATE_DIR / "import_summary.md")
    copy_file(bundle_dir / "import_notes.md", STATE_DIR / "notes.md")
    copy_file(bundle_dir / "state.json", STATE_DIR / "imported_state.json")
    copy_file(bundle_dir / "queued_experiments.json", STATE_DIR / "queued_experiments_import.json")
    copy_file(bundle_dir / "validation_candidates.json", STATE_DIR / "validation_candidates_import.json")

    seed_patch = """
EXPERIMENT_SEED = int(os.getenv("OPTISEARCH_SEED", "42"))
"""
    train_path = ROOT / "train.py"
    text = train_path.read_text()
    if 'EXPERIMENT_SEED = int(os.getenv("OPTISEARCH_SEED", "42"))' not in text:
        text = text.replace(
            'EXPERIMENT_STATUS = os.getenv("OPTISEARCH_EXPERIMENT_STATUS", "").strip().lower()\nwandb_run = None\n',
            'EXPERIMENT_STATUS = os.getenv("OPTISEARCH_EXPERIMENT_STATUS", "").strip().lower()\n'
            'EXPERIMENT_SEED = int(os.getenv("OPTISEARCH_SEED", "42"))\n'
            'wandb_run = None\n',
        )
        text = text.replace("torch.manual_seed(42)\ntorch.cuda.manual_seed(42)\n", "torch.manual_seed(EXPERIMENT_SEED)\ntorch.cuda.manual_seed(EXPERIMENT_SEED)\n")
        train_path.write_text(text)

    subprocess.run(["git", "add", "train.py", "optimizer.py", "program.md", "CLAUDE.md", "results.tsv", "README.md", "overnight.sh", "scripts", "prompts", ".gitignore"], cwd=ROOT, check=False)
    commit_msg = f"Import OptiSearch baseline {json.loads((bundle_dir / 'state.json').read_text())['head_commit']}"
    subprocess.run(["git", "commit", "-m", commit_msg], cwd=ROOT, check=True)
    local_baseline_commit = git_output("rev-parse", "--short", "HEAD")

    init_db()
    ensure_results_header()
    state = json.loads((bundle_dir / "state.json").read_text())
    current_best_val = float(state["current_best_val_bpb"])
    with connect() as conn:
        conn.execute("DELETE FROM validation_results")
        conn.execute("DELETE FROM validation_packages")
        conn.execute("DELETE FROM experiments")
        conn.execute("DELETE FROM planner_runs")
        set_baseline(conn, local_baseline_commit, current_best_val)
        import_results_into_db(conn, ROOT / "results.tsv", local_baseline_commit, current_best_val, state["head_commit"])
        import_backlog(conn, bundle_dir / "queued_experiments.json", local_baseline_commit, current_best_val)
        conn.commit()

    subprocess.run(["git", "branch", "-f", "autoresearch/baseline", local_baseline_commit], cwd=ROOT, check=False)
    print(
        json.dumps(
            {
                "imported_bundle": str(bundle_dir),
                "source_repo": str(source_repo),
                "local_baseline_commit": local_baseline_commit,
                "imported_best_commit": state["head_commit"],
                "current_best_val_bpb": current_best_val,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
