from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from db import ROOT
from speedrun_lane import build_torchrun_command, lane_overrides_to_env, load_lane


@contextmanager
def temporary_worktree(ref: str):
    tempdir = tempfile.mkdtemp(prefix="autoresearch-stream-")
    try:
        subprocess.run(["git", "worktree", "add", "--detach", tempdir, ref], cwd=ROOT, check=True)
        yield Path(tempdir)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", tempdir], cwd=ROOT, check=False)


def prepare_stream_dump_data_path(worktree: Path) -> Path:
    data_root = worktree / "speedrun" / "data" / "fineweb10B"
    source_root = ROOT / "speedrun" / "data" / "fineweb10B"
    data_root.mkdir(parents=True, exist_ok=True)
    if source_root.exists() and not any(data_root.glob("*.bin")):
        for source_file in source_root.glob("*.bin"):
            shutil.copy2(source_file, data_root / source_file.name)
    train_shards = sorted(data_root.glob("fineweb_train_*.bin"))
    if len(train_shards) == 1:
        duplicate = data_root / "fineweb_train_999999.bin"
        if not duplicate.exists():
            shutil.copy2(train_shards[0], duplicate)
    return worktree / "speedrun"


def run_stream_dump(ref: str, lane_name: str, dump_path: Path, dump_batches: int, preview_tokens: int) -> dict:
    lane = load_lane(lane_name)
    with temporary_worktree(ref) as worktree:
        data_path = prepare_stream_dump_data_path(worktree)
        env = lane_overrides_to_env(
            lane,
            candidate_commit=ref,
            stream_dump_path=str(dump_path),
        )
        env["DATA_PATH"] = str(data_path)
        env["OPTISEARCH_STREAM_DUMP_BATCHES"] = str(dump_batches)
        env["OPTISEARCH_STREAM_DUMP_PREVIEW_TOKENS"] = str(preview_tokens)
        completed = subprocess.run(
            build_torchrun_command(lane),
            cwd=worktree,
            env={**os.environ, **env},
            check=False,
            text=True,
            capture_output=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"stream dump failed for {ref}\nstdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
            )
        return json.loads(dump_path.read_text())


def compare_payloads(baseline: dict, candidate: dict) -> list[str]:
    mismatches: list[str] = []
    split_names = sorted(set(baseline.get("splits", {})) | set(candidate.get("splits", {})))
    for split in split_names:
        baseline_batches = baseline.get("splits", {}).get(split, [])
        candidate_batches = candidate.get("splits", {}).get(split, [])
        if len(baseline_batches) != len(candidate_batches):
            mismatches.append(f"{split}: batch count mismatch ({len(baseline_batches)} != {len(candidate_batches)})")
            continue
        for batch_index, (base_batch, cand_batch) in enumerate(zip(baseline_batches, candidate_batches)):
            for key in ("inputs_sha256", "targets_sha256", "cum_seqlens_sha256", "bigram_inputs_sha256"):
                if base_batch.get(key) != cand_batch.get(key):
                    mismatches.append(f"{split} batch {batch_index}: {key} mismatch")
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--candidate-ref", required=True)
    parser.add_argument("--lane", default="gb10_smoke")
    parser.add_argument("--dump-batches", type=int, default=2)
    parser.add_argument("--preview-tokens", type=int, default=64)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="autoresearch-stream-dumps-") as tempdir:
        baseline_dump = Path(tempdir) / "baseline.json"
        candidate_dump = Path(tempdir) / "candidate.json"
        baseline_payload = run_stream_dump(
            args.baseline_ref,
            args.lane,
            baseline_dump,
            dump_batches=args.dump_batches,
            preview_tokens=args.preview_tokens,
        )
        candidate_payload = run_stream_dump(
            args.candidate_ref,
            args.lane,
            candidate_dump,
            dump_batches=args.dump_batches,
            preview_tokens=args.preview_tokens,
        )

    mismatches = compare_payloads(baseline_payload, candidate_payload)
    summary = {
        "baseline_ref": args.baseline_ref,
        "candidate_ref": args.candidate_ref,
        "lane": args.lane,
        "status": "pass" if not mismatches else "fail",
        "mismatches": mismatches,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
