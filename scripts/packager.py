from __future__ import annotations

import argparse
import json
import subprocess
import tarfile

from db import ROOT, VALIDATION_OUTBOX_DIR, connect, init_db, utc_now


def git_show(commit_hash: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"{commit_hash}:{path}"], cwd=ROOT, text=True)


def sbatch_text(package_name: str, task_count: int) -> str:
    return f"""#!/bin/bash
#SBATCH -J {package_name}
#SBATCH -A loni_loniadmin1
#SBATCH -N 1
#SBATCH -p gpu2
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --array=0-{task_count - 1}

set -euo pipefail
PACKAGE_DIR="${{SLURM_SUBMIT_DIR}}/{package_name}"
cd "$PACKAGE_DIR"
srun python run_validation_task.py manifest.json "$SLURM_ARRAY_TASK_ID"
"""


def candidate_rows(
    conn,
    *,
    total_limit: int,
    keep_limit: int,
    near_miss_limit: int,
    near_miss_margin_bpb: float,
) -> list[tuple]:
    keep_rows = conn.execute(
        """
        SELECT e.*, 'keep' AS candidate_kind, 0.0 AS baseline_gap_bpb, 'local keep' AS selection_reason
        FROM experiments e
        LEFT JOIN validation_packages vp ON vp.experiment_id = e.id
        WHERE e.status = 'keep' AND e.validation_status = 'eligible' AND vp.id IS NULL
        ORDER BY e.id DESC
        LIMIT ?
        """,
        (keep_limit,),
    ).fetchall()

    remaining = max(0, total_limit - len(keep_rows))
    near_miss_rows = []
    if remaining > 0 and near_miss_limit > 0:
        near_miss_rows = conn.execute(
            """
            SELECT
                e.*,
                'near_miss' AS candidate_kind,
                (e.local_val_bpb - e.baseline_val_bpb) AS baseline_gap_bpb,
                'close local discard' AS selection_reason
            FROM experiments e
            LEFT JOIN validation_packages vp ON vp.experiment_id = e.id
            WHERE
                e.status = 'discard'
                AND e.local_val_bpb IS NOT NULL
                AND e.baseline_val_bpb IS NOT NULL
                AND e.validation_status IN ('unsubmitted', 'eligible')
                AND vp.id IS NULL
                AND e.local_val_bpb > e.baseline_val_bpb
                AND (e.local_val_bpb - e.baseline_val_bpb) <= ?
            ORDER BY
                (e.local_val_bpb - e.baseline_val_bpb) ASC,
                e.id DESC
            LIMIT ?
            """,
            (near_miss_margin_bpb, min(near_miss_limit, remaining)),
        ).fetchall()

    combined = list(keep_rows)
    seen_ids = {row["id"] for row in combined}
    for row in near_miss_rows:
        if row["id"] in seen_ids:
            continue
        combined.append(row)
        seen_ids.add(row["id"])
    return combined[:total_limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--keep-limit", type=int, default=3)
    parser.add_argument("--near-miss-limit", type=int, default=3)
    parser.add_argument("--near-miss-margin-bpb", type=float, default=0.0020)
    args = parser.parse_args()
    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]

    init_db()
    with connect() as conn:
        rows = candidate_rows(
            conn,
            total_limit=args.limit,
            keep_limit=args.keep_limit,
            near_miss_limit=args.near_miss_limit,
            near_miss_margin_bpb=args.near_miss_margin_bpb,
        )

        for row in rows:
            package_name = f"validation-exp-{row['id']:04d}"
            package_dir = VALIDATION_OUTBOX_DIR / package_name
            package_dir.mkdir(parents=True, exist_ok=True)

            (package_dir / "train.py").write_text(git_show(row["commit_hash"], "train.py"))
            (package_dir / "candidate_optimizer.py").write_text(git_show(row["commit_hash"], "optimizer.py"))
            (package_dir / "baseline_optimizer.py").write_text(git_show(row["baseline_commit"], "optimizer.py"))
            for name in ("prepare.py", "pyproject.toml", "uv.lock"):
                (package_dir / name).write_text(git_show(row["commit_hash"], name))
            (package_dir / "parse_run_log.py").write_text((ROOT / "scripts" / "parse_run_log.py").read_text())
            (package_dir / "run_validation_task.py").write_text((ROOT / "scripts" / "run_validation_task.py").read_text())

            tasks = []
            for variant, optimizer_file, commit_hash in (
                ("candidate", "candidate_optimizer.py", row["commit_hash"]),
                ("baseline", "baseline_optimizer.py", row["baseline_commit"]),
            ):
                for seed in seeds:
                    tasks.append({"variant": variant, "optimizer_file": optimizer_file, "seed": seed, "commit_hash": commit_hash})

            manifest = {
                "package_name": package_name,
                "experiment_id": row["id"],
                "description": row["description"],
                "hypothesis": row["hypothesis"],
                "candidate_kind": row["candidate_kind"],
                "selection_reason": row["selection_reason"],
                "candidate_commit": row["commit_hash"],
                "baseline_commit": row["baseline_commit"],
                "local_val_bpb": row["local_val_bpb"],
                "baseline_val_bpb": row["baseline_val_bpb"],
                "baseline_gap_bpb": row["baseline_gap_bpb"],
                "seeds": seeds,
                "tasks": tasks,
                "created_at": utc_now(),
            }
            manifest_json = json.dumps(manifest, indent=2, sort_keys=True)
            (package_dir / "manifest.json").write_text(manifest_json + "\n")
            sbatch_path = package_dir / "submit_validation.sbatch"
            sbatch_path.write_text(sbatch_text(package_name, len(tasks)))

            tarball_path = VALIDATION_OUTBOX_DIR / f"{package_name}.tar.gz"
            with tarfile.open(tarball_path, "w:gz") as tar:
                tar.add(package_dir, arcname=package_name)

            cursor = conn.execute(
                """
                INSERT INTO validation_packages (experiment_id, created_at, package_dir, tarball_path, sbatch_path, status, manifest_json)
                VALUES (?, ?, ?, ?, ?, 'ready', ?)
                """,
                (row["id"], utc_now(), str(package_dir), str(tarball_path), str(sbatch_path), manifest_json),
            )
            conn.execute("UPDATE experiments SET validation_status = 'packaged' WHERE id = ?", (row["id"],))
            conn.commit()
            print(
                f"packaged experiment {row['id']} ({row['candidate_kind']}, "
                f"gap={row['baseline_gap_bpb']}) -> package {cursor.lastrowid}"
            )


if __name__ == "__main__":
    main()
