from __future__ import annotations

import argparse
import importlib


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Queue new speedrun experiments against the authoritative speedrun baseline.",
    )
    parser.add_argument("--root", default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--min-queue", type=int, default=1)
    parser.add_argument("--planner-interval-minutes", type=float, default=30.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--trigger-reason", default="cron")
    parser.add_argument(
        "--proposal-file",
        default=None,
        help="Optional JSON proposal fixture for deterministic tests and offline runs.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        module = importlib.import_module("speedrun_loop")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scripts/speedrun_loop.py is not available yet. "
            "This wrapper is ready to call `planner_speedrun(args)` once that module lands."
        ) from exc

    planner_fn = getattr(module, "planner_speedrun", None)
    if planner_fn is None:
        raise SystemExit("speedrun_loop.planner_speedrun(args) is not defined yet.")

    result = planner_fn(args)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
