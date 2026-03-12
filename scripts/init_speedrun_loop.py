from __future__ import annotations

import argparse
import importlib


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Initialize the autonomous speedrun control-plane state.",
    )
    parser.add_argument("--root", default=None)
    parser.add_argument(
        "--baseline-ref",
        default=None,
        help="Git ref to record as the authoritative speedrun baseline. Defaults to the current repo HEAD.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow the future speedrun loop module to overwrite or refresh existing speedrun state.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        module = importlib.import_module("speedrun_loop")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scripts/speedrun_loop.py is not available yet. "
            "This wrapper is ready to call `init_speedrun_loop(args)` once that module lands."
        ) from exc

    init_fn = getattr(module, "init_speedrun_loop", None)
    if init_fn is None:
        raise SystemExit("speedrun_loop.init_speedrun_loop(args) is not defined yet.")

    result = init_fn(args)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
