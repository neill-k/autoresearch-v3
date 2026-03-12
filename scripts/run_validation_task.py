from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: python run_validation_task.py <manifest.json> <task_index>")

    manifest_path = Path(sys.argv[1]).resolve()
    task_index = int(sys.argv[2])
    package_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    task = manifest["tasks"][task_index]

    run_root = package_dir / "results" / f"{task['variant']}_seed_{task['seed']}"
    run_root.mkdir(parents=True, exist_ok=True)

    workspace = run_root / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir()

    for name in ("prepare.py", "pyproject.toml", "uv.lock"):
        shutil.copy2(package_dir / name, workspace / name)
    shutil.copy2(package_dir / "train.py", workspace / "train.py")
    shutil.copy2(package_dir / task["optimizer_file"], workspace / "optimizer.py")
    shutil.copy2(package_dir / "parse_run_log.py", workspace / "parse_run_log.py")

    env = dict(os.environ)
    env["OPTISEARCH_SEED"] = str(task["seed"])
    env["OPTISEARCH_EXPERIMENT_DESCRIPTION"] = f"{task['variant']} validation seed {task['seed']}"
    env["OPTISEARCH_EXPERIMENT_STATUS"] = ""

    run_log = run_root / "run.log"
    with run_log.open("w") as f:
        proc = subprocess.run(
            ["uv", "run", "train.py"],
            cwd=workspace,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    summary_text = subprocess.check_output(
        ["python", "parse_run_log.py", str(run_log)],
        cwd=workspace,
        text=True,
    )
    summary = json.loads(summary_text)
    summary["variant"] = task["variant"]
    summary["seed"] = task["seed"]
    summary["returncode"] = proc.returncode
    (run_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
