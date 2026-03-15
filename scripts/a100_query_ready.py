#!/usr/bin/env python3
"""Print commit hashes of candidates ready for validation.

Used by a100_validate.sh to discover which candidates to run.
Prints one commit hash per line to stdout.  With --detail, prints
a tab-separated table with id, slug, candidate_class, and commit_hash.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from speedrun_db import SpeedrunWorkspace, connect_workspace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detail", action="store_true", help="print id/slug/class alongside commit"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="max candidates to return (0=all)"
    )
    parser.add_argument(
        "--root", type=str, default=None, help="repo root (default: auto-detect)"
    )
    args = parser.parse_args()

    ws = SpeedrunWorkspace.from_root(args.root)
    with connect_workspace(ws) as conn:
        rows = conn.execute(
            """
            SELECT id, slug, candidate_class, commit_hash
            FROM speedrun_experiments
            WHERE status = 'ready_for_h100_validation'
              AND commit_hash IS NOT NULL
            ORDER BY id DESC
            """
        ).fetchall()

    if args.limit > 0:
        rows = rows[: args.limit]

    if not rows:
        print("# no candidates in ready_for_h100_validation status", file=sys.stderr)
        sys.exit(0)

    if args.detail:
        print("id\tslug\tclass\tcommit")
        for r in rows:
            print(f"{r['id']}\t{r['slug']}\t{r['candidate_class']}\t{r['commit_hash']}")
    else:
        for r in rows:
            print(r["commit_hash"])


if __name__ == "__main__":
    main()
