from __future__ import annotations

import json
import re
import sys
from pathlib import Path


PATTERNS = {
    "val_bpb": re.compile(r"^val_bpb:\s+([0-9.]+)$", re.MULTILINE),
    "peak_vram_mb": re.compile(r"^peak_vram_mb:\s+([0-9.]+)$", re.MULTILINE),
    "num_steps": re.compile(r"^num_steps:\s+([0-9.]+)$", re.MULTILINE),
    "training_seconds": re.compile(r"^training_seconds:\s+([0-9.]+)$", re.MULTILINE),
}

def parse_run_log_file(path: Path) -> dict[str, float | str]:
    text = path.read_text() if path.exists() else ""
    summary: dict[str, float | str] = {"status": "crash"}

    try:
        for key, pattern in PATTERNS.items():
            match = pattern.search(text)
            if match:
                summary[key] = float(match.group(1))
        if "val_bpb" in summary:
            summary["status"] = "ok"
    except Exception:
        summary = {"status": "crash"}

    if summary["status"] == "crash":
        tail = "\n".join(text.splitlines()[-20:])
        summary["tail"] = tail

    return summary


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/parse_run_log.py <run.log>")

    path = Path(sys.argv[1])
    summary = parse_run_log_file(path)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
