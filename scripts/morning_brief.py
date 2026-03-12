from __future__ import annotations

from db import connect, get_baseline, init_db


def main() -> None:
    init_db()
    with connect() as conn:
        baseline = get_baseline(conn)
        recent = conn.execute(
            """
            SELECT id, description, status, local_val_bpb, peak_memory_gb, validation_status
            FROM experiments
            ORDER BY id DESC
            LIMIT 5
            """
        ).fetchall()
        packages = conn.execute(
            """
            SELECT vp.id, vp.status, e.id AS experiment_id, e.description
            FROM validation_packages vp
            JOIN experiments e ON e.id = vp.experiment_id
            ORDER BY vp.id DESC
            LIMIT 3
            """
        ).fetchall()
        counts = conn.execute(
            """
            SELECT
                SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END) AS queued,
                SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
                SUM(CASE WHEN status = 'keep' THEN 1 ELSE 0 END) AS keeps,
                SUM(CASE WHEN status = 'backlog' THEN 1 ELSE 0 END) AS backlog
            FROM experiments
            """
        ).fetchone()

    print("OptiSearch GB10 Brief")
    print("=====================")
    print(f"Baseline commit: {baseline['baseline_commit'] if baseline else None}")
    print(f"Baseline val_bpb: {baseline['baseline_val_bpb'] if baseline else None}")
    print(f"Queued experiments: {counts['queued'] or 0}")
    print(f"Running experiments: {counts['running'] or 0}")
    print(f"Local keeps: {counts['keeps'] or 0}")
    print(f"Backlog ideas: {counts['backlog'] or 0}")
    print("")
    print("Recent local experiments:")
    for row in recent:
        print(
            f"- exp {row['id']} | {row['status']} | val_bpb={row['local_val_bpb']} | "
            f"mem_gb={row['peak_memory_gb']} | validation={row['validation_status']} | {row['description']}"
        )
    if packages:
        print("")
        print("Validation packages:")
        for row in packages:
            print(f"- package {row['id']} | {row['status']} | exp {row['experiment_id']} | {row['description']}")


if __name__ == "__main__":
    main()
