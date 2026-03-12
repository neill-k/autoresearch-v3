from __future__ import annotations

import argparse
import json
import os
import subprocess

from db import ROOT
from speedrun_lane import build_torchrun_command, lane_overrides_to_env, load_lane


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", help="Lane name or path to a lane YAML file")
    parser.add_argument("--candidate-commit")
    parser.add_argument("--upstream-commit")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--metrics-path")
    parser.add_argument("--stream-dump-path")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    lane = load_lane(args.lane)
    command = build_torchrun_command(lane)
    env = lane_overrides_to_env(
        lane,
        candidate_commit=args.candidate_commit,
        upstream_commit=args.upstream_commit,
        seed=args.seed,
        metrics_path=args.metrics_path,
        stream_dump_path=args.stream_dump_path,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "command": command,
                    "env": env,
                    "lane": lane,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    completed = subprocess.run(command, cwd=ROOT, env={**os.environ, **env}, check=False)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
