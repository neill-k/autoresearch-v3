from __future__ import annotations

import argparse
import json
from pathlib import Path


def lane_result(lane_name: str, *, is_baseline: bool) -> tuple[float, float]:
    if is_baseline:
        return {
            "gb10_smoke": (3.45, 400.0),
            "gb10_proxy_short": (3.40, 1200.0),
            "gb10_proxy_long": (3.35, 3600.0),
        }.get(lane_name, (3.50, 500.0))
    return {
        "gb10_smoke": (3.44, 360.0),
        "gb10_proxy_short": (3.30, 1100.0),
        "gb10_proxy_long": (3.20, 3400.0),
    }.get(lane_name, (3.40, 450.0))


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic fake speedrun lane runner for smoke/integration tests.")
    parser.add_argument("lane")
    parser.add_argument("--candidate-commit", required=True)
    parser.add_argument("--upstream-commit", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--metrics-path", required=True)
    parser.add_argument("--stream-dump-path")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    is_baseline = args.candidate_commit == args.upstream_commit
    val_loss, train_time_ms = lane_result(args.lane, is_baseline=is_baseline)
    payload = {
        "candidate_commit": args.candidate_commit,
        "checkpoint_count": 1,
        "completed_step": 1,
        "events": [
            {
                "checkpoint_index": 1,
                "event": "validation",
                "final_checkpoint": True,
                "peak_mem_mb": 1024,
                "step": 1,
                "step_avg_ms": train_time_ms,
                "train_steps": 1,
                "train_time_ms": train_time_ms,
                "val_loss": val_loss,
            }
        ],
        "last_step": 1,
        "last_train_time_ms": train_time_ms,
        "last_val_loss": val_loss,
        "peak_mem_mb": 1024,
        "proxy_lane": args.lane,
        "status": "completed",
        "stop_reason": None,
        "upstream_commit": args.upstream_commit,
    }

    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"lane": args.lane, "metrics_path": str(metrics_path), "target": "baseline" if is_baseline else "candidate"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
