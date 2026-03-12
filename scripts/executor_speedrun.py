from __future__ import annotations

import argparse
import importlib


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the autonomous speedrun planner+executor service until idle or interrupted.",
    )
    parser.add_argument("--root", default=None)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--min-queue", type=int, default=None)
    parser.add_argument("--planner-interval-minutes", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--proposal-file", default=None)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process one planner+executor service tick and exit.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Optional safety bound for deterministic tests and scripted runs.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        module = importlib.import_module("speedrun_loop")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scripts/speedrun_loop.py is not available yet. "
            "This wrapper is ready to call `executor_speedrun(args)` once that module lands."
        ) from exc

    executor_fn = getattr(module, "executor_speedrun", None)
    if executor_fn is None:
        raise SystemExit("speedrun_loop.executor_speedrun(args) is not defined yet.")

    result = executor_fn(args)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
