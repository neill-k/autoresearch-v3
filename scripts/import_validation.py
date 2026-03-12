from __future__ import annotations

import argparse
import json
from pathlib import Path

from db import connect, init_db, utc_now


def iter_summary_files(package_dir: Path):
    results_dir = package_dir / "results"
    if not results_dir.exists():
        return
    for summary_path in sorted(results_dir.glob("*/summary.json")):
        yield summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package_dir", type=Path)
    args = parser.parse_args()

    package_dir = args.package_dir.resolve()
    manifest = json.loads((package_dir / "manifest.json").read_text())
    package_name = manifest["package_name"]

    init_db()
    with connect() as conn:
        package = conn.execute(
            "SELECT * FROM validation_packages WHERE package_dir = ? OR tarball_path LIKE ?",
            (str(package_dir), f"%{package_name}.tar.gz"),
        ).fetchone()
        if package is None:
            raise SystemExit(f"unknown validation package: {package_dir}")

        conn.execute("DELETE FROM validation_results WHERE package_id = ?", (package["id"],))

        candidate_vals = []
        baseline_vals = []
        total = 0
        crashes = 0

        for summary_path in iter_summary_files(package_dir):
            summary = json.loads(summary_path.read_text())
            total += 1
            if summary.get("status") != "ok":
                crashes += 1
            val_bpb = summary.get("val_bpb")
            if summary.get("variant") == "candidate" and summary.get("status") == "ok":
                candidate_vals.append(float(val_bpb))
            if summary.get("variant") == "baseline" and summary.get("status") == "ok":
                baseline_vals.append(float(val_bpb))
            conn.execute(
                """
                INSERT INTO validation_results (package_id, variant, seed, status, val_bpb, peak_memory_gb, summary_json, imported_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    package["id"],
                    summary["variant"],
                    int(summary["seed"]),
                    summary["status"],
                    float(val_bpb) if val_bpb is not None else None,
                    float(summary.get("peak_vram_mb", 0.0)) / 1024.0 if summary.get("status") == "ok" else None,
                    json.dumps(summary, sort_keys=True),
                    utc_now(),
                ),
            )

        status = "imported"
        if crashes:
            status = "validation_failed"
        elif candidate_vals and baseline_vals and sum(candidate_vals) / len(candidate_vals) < sum(baseline_vals) / len(baseline_vals):
            status = "validated"
        elif candidate_vals and baseline_vals:
            status = "validation_failed"

        conn.execute("UPDATE validation_packages SET status = ? WHERE id = ?", (status, package["id"]))
        conn.execute("UPDATE experiments SET validation_status = ? WHERE id = ?", (status, package["experiment_id"]))
        conn.commit()

        print(
            json.dumps(
                {
                    "package_id": package["id"],
                    "experiment_id": package["experiment_id"],
                    "status": status,
                    "runs_imported": total,
                    "candidate_mean_val_bpb": sum(candidate_vals) / len(candidate_vals) if candidate_vals else None,
                    "baseline_mean_val_bpb": sum(baseline_vals) / len(baseline_vals) if baseline_vals else None,
                    "crashes": crashes,
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
