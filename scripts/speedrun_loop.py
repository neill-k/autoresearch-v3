from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from speedrun_artifacts import append_jsonl, contract_snapshot, write_json, write_text
from speedrun_db import (
    SpeedrunWorkspace,
    connect_workspace,
    get_speedrun_baseline,
    get_speedrun_config,
    git_output,
    immediate_transaction,
    init_speedrun_db,
    queued_speedrun_experiment_count,
    queued_speedrun_experiment_count_for_baseline,
    recent_speedrun_experiments,
    set_speedrun_baseline,
    utc_now,
)
from speedrun_metrics import inspect_metrics_file, metrics_are_successful
from speedrun_lane import build_torchrun_command, lane_overrides_to_env, load_lane

try:
    from agent_cli import planner_model, run_agent_json
except ModuleNotFoundError:  # pragma: no cover - unavailable in isolated tests
    planner_model = None
    run_agent_json = None


FINAL_EXPERIMENT_STATUSES = {"ready_for_h100_validation", "discarded", "crashed", "rejected", "stale", "backlog"}
RETRYABLE_LANE_FAILURE_PATTERNS = ("syntaxerror", "indentationerror", "nameerror", "valueerror", "assertionerror")

PLANNER_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "experiments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "description": {"type": "string"},
                    "hypothesis": {"type": "string"},
                    "candidate_class": {"type": "string", "enum": ["ml", "systems", "hybrid"]},
                    "expected_proxy_signature": {"type": "string", "enum": ["loss", "runtime", "both"]},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "changed_surfaces": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["optimizer", "schedule", "architecture", "kernels", "systems"]},
                    },
                    "target_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                    "code_anchors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    },
                    "edit_instructions": {"type": "string"},
                    "materialization_patch": {"type": ["string", "null"]},
                },
                "required": [
                    "slug",
                    "description",
                    "hypothesis",
                    "candidate_class",
                    "expected_proxy_signature",
                    "priority",
                    "changed_surfaces",
                    "target_files",
                    "code_anchors",
                    "edit_instructions",
                    "materialization_patch",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "experiments"],
    "additionalProperties": False,
}

MATERIALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["applied", "blocked"]},
        "implementation_note": {"type": "string"},
        "changed_files": {
            "type": "array",
            "items": {"type": "string"},
        },
        "blocked_reason": {"type": ["string", "null"]},
    },
    "required": ["status", "implementation_note", "changed_files", "blocked_reason"],
    "additionalProperties": False,
}


def guidance_contract_snapshot(workspace: SpeedrunWorkspace) -> dict[str, object]:
    return contract_snapshot(workspace.root)


def speedrun_agent_backend(workspace: SpeedrunWorkspace) -> str:
    return str(get_speedrun_config(workspace).get("agent_backend", "codex"))


def speedrun_agent_model(workspace: SpeedrunWorkspace) -> str | None:
    configured = get_speedrun_config(workspace).get("agent_model")
    if configured:
        return str(configured)
    if planner_model is not None:
        return planner_model()
    return None


def speedrun_agent_sandbox(workspace: SpeedrunWorkspace, default: str) -> str:
    backend = speedrun_agent_backend(workspace).strip().lower()
    if backend == "codex" and default == "workspace-write":
        return "danger-full-access"
    return default


def planner_timeout_seconds(workspace: SpeedrunWorkspace) -> int:
    return max(1, int(get_speedrun_config(workspace).get("planner_timeout_seconds", 1800)))


def materialization_timeout_seconds(workspace: SpeedrunWorkspace) -> int:
    return max(1, int(get_speedrun_config(workspace).get("materialization_timeout_seconds", 900)))


def materialization_max_attempts(workspace: SpeedrunWorkspace) -> int:
    return max(1, int(get_speedrun_config(workspace).get("materialization_max_attempts", 2)))


def dashboard_root(workspace: SpeedrunWorkspace) -> Path | None:
    configured = get_speedrun_config(workspace).get("dashboard_root")
    if not configured:
        return None
    raw = Path(str(configured)).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    return (workspace.root / raw).resolve()


def trigger_dashboard_sync(workspace: SpeedrunWorkspace, reason: str) -> None:
    config = get_speedrun_config(workspace)
    if not bool(config.get("dashboard_sync_enabled", True)):
        return
    env = os.environ.copy()
    target = dashboard_root(workspace)
    if target is not None:
        env["AUTORESEARCH_DASHBOARD_ROOT"] = str(target)
    subprocess.Popen(
        ["python", "scripts/dashboard_sync.py", "--reason", reason],
        cwd=workspace.root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def prompt_snapshot(workspace: SpeedrunWorkspace) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    for rel in ("prompts/planner_speedrun.md", "prompts/materialize_speedrun.md", "speedrun/region_manifest.json"):
        path = workspace.root / rel
        if not path.exists():
            continue
        text = path.read_text()
        files[rel] = {
            "bytes": len(text.encode("utf-8")),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    return {"files": files}


def planner_artifact_dir(workspace: SpeedrunWorkspace, planner_run_id: int) -> Path:
    path = workspace.runs_dir / f"planner-{planner_run_id:04d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def experiment_artifact_dir(workspace: SpeedrunWorkspace, experiment_id: int) -> Path:
    path = workspace.runs_dir / f"exp-{experiment_id:04d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_planner_trace(workspace: SpeedrunWorkspace, planner_run_id: int, event: str, **fields) -> None:
    append_jsonl(planner_artifact_dir(workspace, planner_run_id) / "trace.jsonl", {"event": event, "ts": utc_now(), **fields})


def append_experiment_trace(workspace: SpeedrunWorkspace, experiment_id: int, event: str, **fields) -> None:
    append_jsonl(experiment_artifact_dir(workspace, experiment_id) / "trace.jsonl", {"event": event, "ts": utc_now(), **fields})


def render_labnote(score: dict[str, object]) -> str:
    lane_lines = []
    for lane_name, payload in score.get("lane_runs", {}).items():
        lane_lines.append(f"- {lane_name}: status={payload.get('status')} reason={payload.get('decision_reason') or 'n/a'}")
    if not lane_lines:
        lane_lines.append("- none")
    return (
        f"# Experiment {score['experiment_id']:04d}: {score['slug']}\n\n"
        f"- status: {score['status']}\n"
        f"- description: {score['description']}\n"
        f"- hypothesis: {score['hypothesis']}\n"
        f"- candidate_class: {score['candidate_class']}\n"
        f"- expected_proxy_signature: {score['expected_proxy_signature']}\n"
        f"- baseline_commit: {score['baseline_commit']}\n"
        f"- candidate_commit: {score.get('candidate_commit') or 'pending'}\n"
        f"- lane_sequence: {', '.join(score['lane_sequence'])}\n"
        f"- decision_reason: {score.get('decision_reason') or 'pending'}\n\n"
        "## Lane Runs\n"
        + "\n".join(lane_lines)
        + "\n"
    )


def refresh_experiment_artifacts(conn, workspace: SpeedrunWorkspace, experiment_id: int) -> dict[str, object]:
    experiment = conn.execute("SELECT * FROM speedrun_experiments WHERE id = ?", (experiment_id,)).fetchone()
    if experiment is None:
        raise RuntimeError(f"unknown experiment id: {experiment_id}")
    lane_sequence = json.loads(experiment["lane_sequence_json"])
    candidate_runs = conn.execute(
        "SELECT * FROM speedrun_experiment_runs WHERE experiment_id = ? ORDER BY lane_name",
        (experiment_id,),
    ).fetchall()
    baseline_runs = conn.execute(
        "SELECT * FROM speedrun_baseline_runs WHERE baseline_commit = ? ORDER BY lane_name",
        (experiment["baseline_commit"],),
    ).fetchall()
    ready_summary = json.loads(experiment["ready_summary_json"]) if experiment["ready_summary_json"] else None
    lane_runs = {
        row["lane_name"]: {
            "status": row["status"],
            "attempt_count": row["attempt_count"],
            "decision_reason": row["decision_reason"],
            "finished_at": row["finished_at"],
            "log_path": row["log_path"],
            "metrics_path": row["metrics_path"],
            "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
        }
        for row in candidate_runs
    }
    baseline_payload = {
        row["lane_name"]: {
            "status": row["status"],
            "attempt_count": row["attempt_count"],
            "decision_reason": row["decision_reason"],
            "finished_at": row["finished_at"],
            "log_path": row["log_path"],
            "metrics_path": row["metrics_path"],
            "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
        }
        for row in baseline_runs
        if row["lane_name"] in lane_sequence
    }
    score = {
        "experiment_id": experiment_id,
        "planner_run_id": experiment["planner_run_id"],
        "slug": experiment["slug"],
        "description": experiment["description"],
        "hypothesis": experiment["hypothesis"],
        "candidate_class": experiment["candidate_class"],
        "expected_proxy_signature": experiment["expected_proxy_signature"],
        "priority": experiment["priority"],
        "changed_surfaces": json.loads(experiment["changed_surfaces_json"]),
        "lane_sequence": lane_sequence,
        "baseline_commit": experiment["baseline_commit"],
        "candidate_commit": experiment["commit_hash"],
        "branch_name": experiment["branch_name"],
        "status": experiment["status"],
        "current_lane": experiment["current_lane"],
        "decision_reason": experiment["decision_reason"],
        "admissibility_status": experiment["admissibility_status"],
        "preflight_status": experiment["preflight_status"],
        "ready_summary": ready_summary,
        "lane_runs": lane_runs,
        "baseline_runs": baseline_payload,
        "contract": guidance_contract_snapshot(workspace),
        "prompts": prompt_snapshot(workspace),
        "planner_backend": speedrun_agent_backend(workspace),
        "planner_model": speedrun_agent_model(workspace),
    }
    artifact_dir = experiment_artifact_dir(workspace, experiment_id)
    write_json(artifact_dir / "score.json", score)
    write_text(artifact_dir / "labnote.md", render_labnote(score))
    return score


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def slugify(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in value).strip("-")
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned[:40] or "speedrun-experiment"


def experiment_branch_name(experiment_id: int, slug: str) -> str:
    return f"speedrun/exp-{experiment_id:04d}-{slugify(slug)}"


def experiment_worktree_path(
    workspace: SpeedrunWorkspace,
    experiment_id: int,
    slug: str,
) -> Path:
    return workspace.worktrees_dir / f"speedrun-exp-{experiment_id:04d}-{slugify(slug)}"


def build_planner_prompt(workspace: SpeedrunWorkspace, *, batch_size: int, baseline_commit: str) -> str:
    template = (workspace.prompts_dir / "planner_speedrun.md").read_text().rstrip()
    with connect_workspace(workspace) as conn:
        recent = recent_speedrun_experiments(conn, limit=6)
        queue_depth = queued_speedrun_experiment_count(conn)
    lines = [template, "", f"batch_size: {batch_size}", f"baseline_commit: {baseline_commit}", f"queue_depth: {queue_depth}", ""]
    lines.append("Recent speedrun experiments:")
    if recent:
        for row in recent:
            lines.append(
                f"- exp {row['id']} | class={row['candidate_class']} | status={row['status']} | lane={row['current_lane']} | {row['description']}"
            )
    else:
        lines.append("- none")
    lines.append("")
    lines.append("Planner-visible speedrun files:")
    lines.append("- authoritative train script: speedrun/train_gpt.py")
    lines.append("- surface manifest: speedrun/region_manifest.json")
    lines.append("- lane configs: lanes/*.yaml")
    return "\n".join(lines) + "\n"


def build_materialize_prompt(
    workspace: SpeedrunWorkspace,
    spec: dict,
    *,
    attempt_index: int = 1,
    previous_response: dict | None = None,
) -> str:
    template = (workspace.prompts_dir / "materialize_speedrun.md").read_text().rstrip()
    prompt = (
        f"{template}\n\n"
        "Materialization requirements:\n"
        "- Inspect the worktree and make a concrete admissible edit under `speedrun/`.\n"
        "- Do not stop at a high-level plan; either apply a real edit or return `status: blocked` with a precise `blocked_reason`.\n"
        "- `changed_files` must list the `speedrun/` files you actually edited.\n"
        "- Treat `target_files` and `code_anchors` as the minimum grounding for this attempt.\n\n"
        f"Materialization attempt: {attempt_index}\n\n"
        f"Experiment spec:\n{json.dumps(spec, indent=2, sort_keys=True)}\n"
    )
    if previous_response is not None:
        prompt += (
            "\nPrevious materialization attempt produced no usable `speedrun/` diff.\n"
            "Either make the concrete edit now or explain exactly why it is blocked.\n\n"
            f"Previous response:\n{json.dumps(previous_response, indent=2, sort_keys=True)}\n"
        )
    return prompt


def proposal_file_from_config(workspace: SpeedrunWorkspace, explicit: str | Path | None) -> Path | None:
    if explicit:
        return Path(explicit).resolve()
    configured = get_speedrun_config(workspace).get("proposal_file")
    if configured:
        return (workspace.root / configured).resolve()
    return None


def load_proposals(workspace: SpeedrunWorkspace, *, batch_size: int, proposal_file: str | Path | None = None) -> dict:
    fixture_path = proposal_file_from_config(workspace, proposal_file)
    if fixture_path is not None:
        return json.loads(fixture_path.read_text())
    if run_agent_json is None:
        raise RuntimeError("agent_cli is unavailable and no speedrun proposal fixture was provided")
    with connect_workspace(workspace) as conn:
        baseline = get_speedrun_baseline(conn)
    prompt = build_planner_prompt(workspace, batch_size=batch_size, baseline_commit=baseline["baseline_commit"])
    return run_agent_json(
        prompt,
        cwd=workspace.root,
        schema=PLANNER_SCHEMA,
        backend=speedrun_agent_backend(workspace),
        model=speedrun_agent_model(workspace),
        sandbox=speedrun_agent_sandbox(workspace, "read-only"),
        timeout_seconds=planner_timeout_seconds(workspace),
    )


def lane_sequence_for_candidate_class(config: dict, candidate_class: str) -> list[str]:
    sequences = config.get("lane_sequences") or config.get("candidate_lane_order") or {}
    if candidate_class not in sequences:
        raise ValueError(f"unknown candidate_class: {candidate_class}")
    return list(sequences[candidate_class])


def resolve_git_ref(workspace: SpeedrunWorkspace, ref: str) -> str:
    return git_output(workspace.root, "rev-parse", "--short", ref)


def latest_planner_run(conn):
    return conn.execute("SELECT * FROM speedrun_planner_runs ORDER BY id DESC LIMIT 1").fetchone()


def planner_due(
    workspace: SpeedrunWorkspace,
    *,
    force: bool = False,
    min_queue: int | None = None,
    planner_interval_minutes: float | None = None,
) -> bool:
    if force:
        return True
    recover_abandoned_planner_runs(workspace)
    config = get_speedrun_config(workspace)
    min_queue_value = int(config.get("min_queued_experiments", 1) if min_queue is None else min_queue)
    interval_minutes = float(config.get("planner_interval_minutes", 30.0) if planner_interval_minutes is None else planner_interval_minutes)
    with connect_workspace(workspace) as conn:
        mark_stale_experiments(conn, workspace)
        baseline = get_speedrun_baseline(conn)
        if queued_speedrun_experiment_count_for_baseline(conn, baseline["baseline_commit"]) >= min_queue_value:
            return False
        last_run = latest_planner_run(conn)
        if last_run is not None and last_run["baseline_commit"] != baseline["baseline_commit"]:
            return True
    if last_run is None:
        return True
    created_at = parse_iso(last_run["created_at"])
    if created_at is None:
        return True
    elapsed_seconds = (datetime.now(timezone.utc) - created_at).total_seconds()
    return elapsed_seconds >= max(0.0, interval_minutes * 60.0)


def duplicate_experiment_exists(conn, *, baseline_commit: str, slug: str) -> bool:
    row = conn.execute(
        """
        SELECT 1
        FROM speedrun_experiments
        WHERE baseline_commit = ? AND slug = ? AND status != 'stale'
        LIMIT 1
        """,
        (baseline_commit, slug),
    ).fetchone()
    return row is not None


def sync_worktree_overlay(workspace: SpeedrunWorkspace, worktree_path: Path) -> None:
    overlay_paths = (
        "AGENTS.md",
        ".codex",
        "lanes",
        "prompts",
        "speedrun",
        "scripts/run_speedrun_lane.py",
        "scripts/speedrun_lane.py",
        "scripts/fake_speedrun_lane_runner.py",
    )
    for rel in overlay_paths:
        source = workspace.root / rel
        if not source.exists():
            continue
        target = worktree_path / rel
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            ignore = None
            if rel == "speedrun":
                ignore = shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    "*.pyo",
                    "fineweb10B",
                    "fineweb100B",
                    "finewebedu10B",
                )
            shutil.copytree(source, target, ignore=ignore)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def ensure_clean_worktree(workspace: SpeedrunWorkspace, branch_name: str, worktree_path: Path, baseline_commit: str) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(worktree_path)], cwd=workspace.root, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if worktree_path.exists():
        shutil.rmtree(worktree_path, ignore_errors=True)
    subprocess.run(["git", "branch", "-D", branch_name], cwd=workspace.root, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        ["git", "worktree", "add", "-b", branch_name, str(worktree_path), baseline_commit],
        cwd=workspace.root,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    sync_worktree_overlay(workspace, worktree_path)


def cleanup_worktree_branch(workspace: SpeedrunWorkspace, branch_name: str | None, worktree_path: Path | None) -> None:
    if worktree_path is not None:
        subprocess.run(["git", "worktree", "remove", "--force", str(worktree_path)], cwd=workspace.root, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if worktree_path.exists():
            shutil.rmtree(worktree_path, ignore_errors=True)
    if branch_name:
        subprocess.run(["git", "branch", "-D", branch_name], cwd=workspace.root, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def restore_non_speedrun_changes(worktree_path: Path) -> None:
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=worktree_path, text=True)
    for line in status.splitlines():
        path = line[3:]
        if not path.startswith("speedrun/"):
            subprocess.run(["git", "restore", "--source", "HEAD", "--", path], cwd=worktree_path, check=True)


def speedrun_diff_exists(worktree_path: Path) -> bool:
    diff = subprocess.run(["git", "diff", "--quiet", "--", "speedrun"], cwd=worktree_path, check=False)
    return diff.returncode != 0


def apply_materialization_patch(worktree_path: Path, patch_text: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as handle:
        handle.write(patch_text)
        patch_path = handle.name
    try:
        subprocess.run(["git", "apply", "--whitespace=nowarn", patch_path], cwd=worktree_path, check=True)
    finally:
        Path(patch_path).unlink(missing_ok=True)
    restore_non_speedrun_changes(worktree_path)
    if not speedrun_diff_exists(worktree_path):
        raise RuntimeError("materialization patch produced no speedrun diff")
    return "Applied proposal-provided materialization patch."


def materialize_experiment(
    workspace: SpeedrunWorkspace,
    spec: dict,
    worktree_path: Path,
    *,
    artifact_dir: Path | None = None,
) -> dict:
    if spec.get("materialization_patch"):
        note = apply_materialization_patch(worktree_path, spec["materialization_patch"])
        response = {
            "status": "applied",
            "implementation_note": note,
            "changed_files": sorted(
                subprocess.check_output(
                    ["git", "diff", "--name-only", "--", "speedrun"],
                    cwd=worktree_path,
                    text=True,
                ).splitlines()
            ),
            "blocked_reason": None,
        }
        if artifact_dir is not None:
            write_json(artifact_dir / "materialization-response-01.json", response)
        return response
    if run_agent_json is None:
        raise RuntimeError("No materialization patch provided and agent_cli is unavailable")
    previous_response = None
    failure_reasons: list[str] = []
    for attempt_index in range(1, materialization_max_attempts(workspace) + 1):
        response = run_agent_json(
            build_materialize_prompt(
                workspace,
                spec,
                attempt_index=attempt_index,
                previous_response=previous_response,
            ),
            cwd=worktree_path,
            schema=MATERIALIZE_SCHEMA,
            backend=speedrun_agent_backend(workspace),
            model=speedrun_agent_model(workspace),
            sandbox=speedrun_agent_sandbox(workspace, "workspace-write"),
            timeout_seconds=materialization_timeout_seconds(workspace),
        )
        if artifact_dir is not None:
            write_json(artifact_dir / f"materialization-response-{attempt_index:02d}.json", response)
        restore_non_speedrun_changes(worktree_path)
        if speedrun_diff_exists(worktree_path):
            return response
        changed_files = response.get("changed_files") or []
        blocked_reason = response.get("blocked_reason")
        if response.get("status") == "blocked":
            failure_reasons.append(blocked_reason or "agent reported blocked without a precise reason")
        elif changed_files:
            failure_reasons.append(
                "agent reported edited files but produced no surviving speedrun diff"
            )
        else:
            failure_reasons.append("agent returned no changed_files and produced no speedrun diff")
        previous_response = response
    joined = "; ".join(failure_reasons) if failure_reasons else "materialization produced no speedrun diff"
    raise RuntimeError(joined)


def commit_materialized_worktree(worktree_path: Path, description: str) -> str:
    restore_non_speedrun_changes(worktree_path)
    if not speedrun_diff_exists(worktree_path):
        raise RuntimeError("materialization produced no speedrun diff")
    subprocess.run(["git", "add", "speedrun"], cwd=worktree_path, check=True)
    subprocess.run(["git", "commit", "-m", f"speedrun experiment: {description}"], cwd=worktree_path, check=True, stdout=subprocess.DEVNULL)
    return git_output(worktree_path, "rev-parse", "--short", "HEAD")


def compile_signatures(source: str) -> list[str]:
    tree = ast.parse(source)
    signatures = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "torch" and func.attr == "compile":
            signatures.append(
                json.dumps(
                    {
                        "args": [ast.dump(arg, include_attributes=False) for arg in node.args],
                        "keywords": {kw.arg: ast.dump(kw.value, include_attributes=False) for kw in node.keywords if kw.arg},
                    },
                    sort_keys=True,
                )
            )
    return sorted(signatures)


def evaluate_admissibility(workspace: SpeedrunWorkspace, *, baseline_ref: str, candidate_ref: str, candidate_class: str) -> dict:
    changed_files = subprocess.check_output(
        ["git", "diff", "--name-only", baseline_ref, candidate_ref, "--", "speedrun"],
        cwd=workspace.root,
        text=True,
    ).splitlines()
    diff_text = subprocess.check_output(
        ["git", "diff", "--unified=0", baseline_ref, candidate_ref, "--", "speedrun"],
        cwd=workspace.root,
        text=True,
    )
    baseline_train = subprocess.check_output(
        ["git", "show", f"{baseline_ref}:speedrun/train_gpt.py"],
        cwd=workspace.root,
        text=True,
    )
    candidate_train = subprocess.check_output(
        ["git", "show", f"{candidate_ref}:speedrun/train_gpt.py"],
        cwd=workspace.root,
        text=True,
    )
    violations = []
    if any(path.startswith("speedrun/data/") for path in changed_files):
        violations.append("Explicit changes under speedrun/data/ are not admissible.")
    if any(fragment in path for fragment in ("tokenizer", "tiktoken") for path in changed_files):
        violations.append("Tokenizer-related file changes are not admissible.")
    if any(line.startswith("+") and "torch._inductor.config" in line for line in diff_text.splitlines() if not line.startswith("+++")):
        violations.append("Added torch._inductor.config changes are not admissible.")
    if compile_signatures(baseline_train) != compile_signatures(candidate_train):
        violations.append("torch.compile call signatures changed between baseline and candidate.")
    return {
        "baseline_ref": baseline_ref,
        "candidate_class": candidate_class,
        "candidate_ref": candidate_ref,
        "changed_files": changed_files,
        "status": "pass" if not violations else "fail",
        "violations": violations,
    }


def run_preflight_checks(workspace: SpeedrunWorkspace, experiment: dict, *, preflight_runner=None) -> dict:
    if preflight_runner is not None:
        return preflight_runner(workspace=workspace, experiment=experiment)
    if experiment["candidate_class"] != "systems":
        return {"status": "pass", "checks": []}
    checks = []
    changed_surfaces = set(json.loads(experiment["changed_surfaces_json"]))
    if "systems" in changed_surfaces:
        completed = subprocess.run(
            [
                "uv",
                "run",
                "python",
                "scripts/golden_stream_test.py",
                "--baseline-ref",
                experiment["baseline_commit"],
                "--candidate-ref",
                experiment["commit_hash"],
                "--dump-batches",
                "1",
            ],
            cwd=workspace.root,
            check=False,
            text=True,
            capture_output=True,
        )
        checks.append({"name": "golden_stream", "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr})
    if "kernels" in changed_surfaces:
        completed = subprocess.run(
            [
                "uv",
                "run",
                "python",
                "scripts/golden_numeric_test.py",
                "--baseline-ref",
                experiment["baseline_commit"],
                "--candidate-ref",
                experiment["commit_hash"],
            ],
            cwd=workspace.root,
            check=False,
            text=True,
            capture_output=True,
        )
        checks.append({"name": "golden_numeric", "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr})
    failed = [check for check in checks if check["returncode"] != 0]
    return {"status": "fail" if failed else "pass", "checks": checks}


def recover_abandoned_planner_runs(workspace: SpeedrunWorkspace) -> int:
    with connect_workspace(workspace) as conn:
        rows = conn.execute(
            "SELECT id FROM speedrun_planner_runs WHERE status = 'running' ORDER BY id"
        ).fetchall()
        if not rows:
            return 0
        conn.execute(
            """
            UPDATE speedrun_planner_runs
            SET status = 'failed', response_json = ?
            WHERE status = 'running'
            """,
            (json.dumps({"error": "planner service restarted after abandoned run"}, sort_keys=True),),
        )
        conn.commit()
        return len(rows)


def recover_abandoned_draft_experiments(workspace: SpeedrunWorkspace) -> int:
    cleanup_targets: list[tuple[str, Path]] = []
    recovered_at = utc_now()
    reason = "abandoned draft recovered after interrupted materialization"
    with connect_workspace(workspace) as conn:
        rows = conn.execute(
            """
            SELECT id, slug, branch_name, worktree_path
            FROM speedrun_experiments
            WHERE status = 'draft'
            ORDER BY id
            """
        ).fetchall()
        if not rows:
            return 0
        for row in rows:
            branch_name = row["branch_name"] or experiment_branch_name(row["id"], row["slug"])
            worktree_path = (
                Path(row["worktree_path"])
                if row["worktree_path"]
                else experiment_worktree_path(workspace, row["id"], row["slug"])
            )
            conn.execute(
                """
                UPDATE speedrun_experiments
                SET status = 'backlog', finished_at = ?, decision_reason = ?, current_lane = NULL
                WHERE id = ?
                """,
                (recovered_at, reason, row["id"]),
            )
            append_experiment_trace(
                workspace,
                row["id"],
                "draft-recovered",
                branch_name=branch_name,
                worktree_path=str(worktree_path),
                reason=reason,
            )
            refresh_experiment_artifacts(conn, workspace, row["id"])
            cleanup_targets.append((branch_name, worktree_path))
        conn.commit()
    for branch_name, worktree_path in cleanup_targets:
        cleanup_worktree_branch(workspace, branch_name, worktree_path)
    return len(cleanup_targets)


def plan_once(
    workspace: SpeedrunWorkspace,
    *,
    batch_size: int | None = None,
    proposal_file: str | Path | None = None,
    force: bool = False,
    min_queue: int | None = None,
    trigger_reason: str = "manual",
    preflight_runner=None,
) -> int:
    init_speedrun_db(workspace)
    recover_abandoned_planner_runs(workspace)
    recovered_drafts = recover_abandoned_draft_experiments(workspace)
    config = get_speedrun_config(workspace)
    if recovered_drafts:
        trigger_dashboard_sync(workspace, "speedrun-recovered-draft")
    desired_batch = batch_size or int(config.get("planner_batch_size", 2))
    with connect_workspace(workspace) as conn:
        mark_stale_experiments(conn, workspace)
        baseline = get_speedrun_baseline(conn)
        required_queue = int(config.get("min_queued_experiments", 1) if min_queue is None else min_queue)
        if not force and queued_speedrun_experiment_count_for_baseline(conn, baseline["baseline_commit"]) >= required_queue:
            return 0
        cursor = conn.execute(
            """
            INSERT INTO speedrun_planner_runs (created_at, baseline_commit, status, trigger_reason)
            VALUES (?, ?, 'running', ?)
            """,
            (utc_now(), baseline["baseline_commit"], trigger_reason),
        )
        planner_run_id = int(cursor.lastrowid)
        conn.commit()
    write_json(
        planner_artifact_dir(workspace, planner_run_id) / "request.json",
        {
            "baseline_commit": baseline["baseline_commit"],
            "batch_size": desired_batch,
            "contract": guidance_contract_snapshot(workspace),
            "planner_backend": speedrun_agent_backend(workspace),
            "planner_model": speedrun_agent_model(workspace),
            "prompt": build_planner_prompt(workspace, batch_size=desired_batch, baseline_commit=baseline["baseline_commit"]),
            "prompts": prompt_snapshot(workspace),
            "proposal_file": str(proposal_file_from_config(workspace, proposal_file)) if proposal_file_from_config(workspace, proposal_file) else None,
            "trigger_reason": trigger_reason,
        },
    )
    append_planner_trace(
        workspace,
        planner_run_id,
        "planner-start",
        baseline_commit=baseline["baseline_commit"],
        batch_size=desired_batch,
        trigger_reason=trigger_reason,
    )
    trigger_dashboard_sync(workspace, f"speedrun-planner-run-{planner_run_id}-running")

    try:
        response = load_proposals(workspace, batch_size=desired_batch, proposal_file=proposal_file)
        write_json(planner_artifact_dir(workspace, planner_run_id) / "response.json", response)
        append_planner_trace(
            workspace,
            planner_run_id,
            "planner-response",
            experiment_count=len(response.get("experiments", [])),
            summary=response.get("summary", ""),
        )
    except Exception as exc:
        with connect_workspace(workspace) as conn:
            conn.execute(
                """
                UPDATE speedrun_planner_runs
                SET status = 'failed', summary = ?, response_json = ?
                WHERE id = ?
                """,
                (
                    "proposal loading failed",
                    json.dumps({"error": str(exc)}, sort_keys=True),
                    planner_run_id,
                ),
            )
        write_json(
            planner_artifact_dir(workspace, planner_run_id) / "response.json",
            {"error": str(exc)},
        )
        append_planner_trace(workspace, planner_run_id, "planner-failed", error=str(exc))
        trigger_dashboard_sync(workspace, f"speedrun-planner-run-{planner_run_id}-failed")
        raise
    queued = 0
    failures = []

    for spec in response.get("experiments", [])[:desired_batch]:
        branch_name = None
        worktree_path = None
        slug = slugify(spec["slug"])
        with connect_workspace(workspace) as conn:
            if duplicate_experiment_exists(conn, baseline_commit=baseline["baseline_commit"], slug=slug):
                append_planner_trace(workspace, planner_run_id, "proposal-duplicate", slug=slug)
                continue
            lane_sequence = lane_sequence_for_candidate_class(config, spec["candidate_class"])
            cursor = conn.execute(
                """
                INSERT INTO speedrun_experiments (
                    planner_run_id, slug, description, hypothesis, candidate_class, expected_proxy_signature,
                    priority, changed_surfaces_json, baseline_commit, planner_notes, lane_sequence_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?)
                """,
                (
                    planner_run_id,
                    slug,
                    spec["description"],
                    spec["hypothesis"],
                    spec["candidate_class"],
                    spec["expected_proxy_signature"],
                    spec["priority"],
                    json.dumps(spec["changed_surfaces"], sort_keys=True),
                    baseline["baseline_commit"],
                    spec["edit_instructions"],
                    json.dumps(lane_sequence),
                    utc_now(),
                ),
            )
            experiment_id = int(cursor.lastrowid)
            conn.commit()
            write_json(
                experiment_artifact_dir(workspace, experiment_id) / "proposal.json",
                {
                    "baseline_commit": baseline["baseline_commit"],
                    "candidate_class": spec["candidate_class"],
                    "code_anchors": spec["code_anchors"],
                    "contract": guidance_contract_snapshot(workspace),
                    "expected_proxy_signature": spec["expected_proxy_signature"],
                    "experiment_id": experiment_id,
                    "lane_sequence": lane_sequence,
                    "planner_backend": speedrun_agent_backend(workspace),
                    "planner_model": speedrun_agent_model(workspace),
                    "planner_run_id": planner_run_id,
                    "prompts": prompt_snapshot(workspace),
                    "spec": spec,
                    "target_files": spec["target_files"],
                },
            )
            append_experiment_trace(
                workspace,
                experiment_id,
                "planned",
                baseline_commit=baseline["baseline_commit"],
                candidate_class=spec["candidate_class"],
                expected_proxy_signature=spec["expected_proxy_signature"],
                lane_sequence=lane_sequence,
                slug=slug,
            )
            refresh_experiment_artifacts(conn, workspace, experiment_id)

        branch_name = experiment_branch_name(experiment_id, spec["slug"])
        worktree_path = experiment_worktree_path(workspace, experiment_id, spec["slug"])
        try:
            with connect_workspace(workspace) as conn:
                conn.execute(
                    """
                    UPDATE speedrun_experiments
                    SET branch_name = ?, worktree_path = ?
                    WHERE id = ?
                    """,
                    (branch_name, str(worktree_path), experiment_id),
                )
                refresh_experiment_artifacts(conn, workspace, experiment_id)
                conn.commit()
            append_experiment_trace(workspace, experiment_id, "materialization-start", branch_name=branch_name)
            ensure_clean_worktree(workspace, branch_name, worktree_path, baseline["baseline_commit"])
            materialization = materialize_experiment(
                workspace,
                spec,
                worktree_path,
                artifact_dir=experiment_artifact_dir(workspace, experiment_id),
            )
            implementation_note = materialization["implementation_note"]
            commit_hash = commit_materialized_worktree(worktree_path, spec["description"])
            diff_text = subprocess.check_output(
                ["git", "diff", baseline["baseline_commit"], commit_hash, "--", "speedrun"],
                cwd=workspace.root,
                text=True,
            )
            write_text(experiment_artifact_dir(workspace, experiment_id) / "candidate.diff", diff_text)
            write_json(
                experiment_artifact_dir(workspace, experiment_id) / "materialization.json",
                {
                    "branch_name": branch_name,
                    "candidate_commit": commit_hash,
                    "changed_files": materialization.get("changed_files", []),
                    "implementation_note": implementation_note,
                    "materialization_status": materialization.get("status"),
                    "worktree_path": str(worktree_path),
                },
            )
            append_experiment_trace(
                workspace,
                experiment_id,
                "materialized",
                branch_name=branch_name,
                candidate_commit=commit_hash,
                implementation_note=implementation_note,
            )
            admissibility = evaluate_admissibility(
                workspace,
                baseline_ref=baseline["baseline_commit"],
                candidate_ref=commit_hash,
                candidate_class=spec["candidate_class"],
            )
            experiment_snapshot = {
                "baseline_commit": baseline["baseline_commit"],
                "candidate_class": spec["candidate_class"],
                "changed_surfaces_json": json.dumps(spec["changed_surfaces"]),
                "commit_hash": commit_hash,
            }
            preflight = run_preflight_checks(workspace, experiment_snapshot, preflight_runner=preflight_runner)
            write_json(experiment_artifact_dir(workspace, experiment_id) / "admissibility.json", admissibility)
            write_json(experiment_artifact_dir(workspace, experiment_id) / "preflight.json", preflight)
            append_experiment_trace(
                workspace,
                experiment_id,
                "checks-complete",
                admissibility_status=admissibility["status"],
                preflight_status=preflight["status"],
            )
            with connect_workspace(workspace) as conn:
                status = "queued"
                reason = None
                if admissibility["status"] != "pass":
                    status = "rejected"
                    reason = "; ".join(admissibility["violations"])
                elif preflight["status"] != "pass":
                    status = "rejected"
                    reason = "preflight checks failed"
                conn.execute(
                    """
                    UPDATE speedrun_experiments
                    SET branch_name = ?, worktree_path = ?, commit_hash = ?, materialization_note = ?,
                        admissibility_status = ?, admissibility_json = ?, preflight_status = ?, preflight_json = ?,
                        status = ?, queued_at = ?, decision_reason = ?
                    WHERE id = ?
                    """,
                    (
                        branch_name,
                        str(worktree_path),
                        commit_hash,
                        implementation_note,
                        admissibility["status"],
                        json.dumps(admissibility, sort_keys=True),
                        preflight["status"],
                        json.dumps(preflight, sort_keys=True),
                        status,
                        utc_now() if status == "queued" else None,
                        reason,
                        experiment_id,
                    ),
                )
                if status == "queued":
                    lane_sequence = json.loads(conn.execute("SELECT lane_sequence_json FROM speedrun_experiments WHERE id = ?", (experiment_id,)).fetchone()[0])
                    conn.execute(
                        """
                        INSERT INTO speedrun_experiment_runs (experiment_id, lane_name, status, created_at)
                        VALUES (?, ?, 'pending', ?)
                        """,
                        (experiment_id, lane_sequence[0], utc_now()),
                    )
                    queued += 1
                append_experiment_trace(
                    workspace,
                    experiment_id,
                    "status-updated",
                    decision_reason=reason,
                    status=status,
                )
                refresh_experiment_artifacts(conn, workspace, experiment_id)
                conn.commit()
        except Exception as exc:
            with connect_workspace(workspace) as conn:
                conn.execute(
                    """
                    UPDATE speedrun_experiments
                    SET status = 'backlog', finished_at = ?, decision_reason = ?
                    WHERE id = ?
                    """,
                    (utc_now(), str(exc), experiment_id),
                )
                append_experiment_trace(workspace, experiment_id, "materialization-failed", error=str(exc))
                refresh_experiment_artifacts(conn, workspace, experiment_id)
                conn.commit()
            failures.append({"experiment_id": experiment_id, "error": str(exc)})
            cleanup_worktree_branch(workspace, branch_name, worktree_path)

    planner_status = "completed" if queued or not failures else "failed"
    with connect_workspace(workspace) as conn:
        conn.execute(
            """
            UPDATE speedrun_planner_runs
            SET status = ?, summary = ?, response_json = ?
            WHERE id = ?
            """,
            (
                planner_status,
                response.get("summary", ""),
                json.dumps({**response, "failures": failures}, sort_keys=True),
                planner_run_id,
            ),
        )
        append_planner_trace(workspace, planner_run_id, "planner-finished", queued=queued, failure_count=len(failures))
        conn.commit()
    trigger_dashboard_sync(workspace, f"speedrun-planner-run-{planner_run_id}-{planner_status}")
    return queued


def mark_stale_experiments(conn, workspace: SpeedrunWorkspace | None = None) -> int:
    baseline = get_speedrun_baseline(conn)
    rows = conn.execute(
        """
        SELECT id FROM speedrun_experiments
        WHERE status IN ('queued', 'running') AND baseline_commit != ?
        """,
        (baseline["baseline_commit"],),
    ).fetchall()
    if not rows:
        return 0
    ids = [row["id"] for row in rows]
    conn.executemany(
        "UPDATE speedrun_experiments SET status = 'stale', finished_at = ?, decision_reason = 'baseline changed before H100 readiness' WHERE id = ?",
        [(utc_now(), exp_id) for exp_id in ids],
    )
    conn.executemany(
        "UPDATE speedrun_experiment_runs SET status = 'stale', decision_reason = 'baseline changed' WHERE experiment_id = ? AND status IN ('pending', 'running')",
        [(exp_id,) for exp_id in ids],
    )
    if workspace is not None:
        for exp_id in ids:
            append_experiment_trace(
                workspace,
                exp_id,
                "stale",
                decision_reason="baseline changed before H100 readiness",
                new_baseline_commit=baseline["baseline_commit"],
            )
            refresh_experiment_artifacts(conn, workspace, exp_id)
    return len(ids)


def candidate_metrics_path(workspace: SpeedrunWorkspace, experiment_id: int, lane_name: str) -> Path:
    return workspace.runs_dir / f"exp-{experiment_id:04d}-{lane_name}.json"


def candidate_log_path(workspace: SpeedrunWorkspace, experiment_id: int, lane_name: str) -> Path:
    return workspace.runs_dir / f"exp-{experiment_id:04d}-{lane_name}.log"


def baseline_metrics_path(workspace: SpeedrunWorkspace, baseline_commit: str, lane_name: str) -> Path:
    return workspace.runs_dir / f"baseline-{baseline_commit}-{lane_name}.json"


def baseline_log_path(workspace: SpeedrunWorkspace, baseline_commit: str, lane_name: str) -> Path:
    return workspace.runs_dir / f"baseline-{baseline_commit}-{lane_name}.log"


def baseline_worktree_path(workspace: SpeedrunWorkspace, baseline_commit: str, lane_name: str) -> Path:
    return workspace.worktrees_dir / f"baseline-{baseline_commit}-{lane_name}"


def ensure_baseline_run(conn, baseline_commit: str, lane_name: str) -> None:
    row = conn.execute(
        "SELECT * FROM speedrun_baseline_runs WHERE baseline_commit = ? AND lane_name = ?",
        (baseline_commit, lane_name),
    ).fetchone()
    if row is None:
        conn.execute(
            """
            INSERT INTO speedrun_baseline_runs (baseline_commit, lane_name, status, created_at)
            VALUES (?, ?, 'pending', ?)
            """,
            (baseline_commit, lane_name, utc_now()),
        )


def ensure_experiment_followup(conn, experiment_id: int) -> None:
    experiment = conn.execute("SELECT * FROM speedrun_experiments WHERE id = ?", (experiment_id,)).fetchone()
    if experiment is None or experiment["status"] in FINAL_EXPERIMENT_STATUSES:
        return
    lane_sequence = json.loads(experiment["lane_sequence_json"])
    for index, lane_name in enumerate(lane_sequence):
        run_row = conn.execute(
            "SELECT * FROM speedrun_experiment_runs WHERE experiment_id = ? AND lane_name = ?",
            (experiment_id, lane_name),
        ).fetchone()
        if run_row is not None and run_row["status"] == "passed":
            continue
        if run_row is not None and run_row["status"] in {"pending", "running"}:
            return
        if run_row is not None and run_row["status"] in {"crash", "failed", "stale"}:
            return
        if index > 0:
            baseline_run = conn.execute(
                "SELECT * FROM speedrun_baseline_runs WHERE baseline_commit = ? AND lane_name = ?",
                (experiment["baseline_commit"], lane_name),
            ).fetchone()
            if baseline_run is None:
                ensure_baseline_run(conn, experiment["baseline_commit"], lane_name)
                return
            if baseline_run["status"] in {"pending", "running"}:
                return
            if baseline_run["status"] != "passed":
                conn.execute(
                    "UPDATE speedrun_experiments SET status = 'crashed', finished_at = ?, decision_reason = ? WHERE id = ?",
                    (utc_now(), f"baseline run failed for {lane_name}", experiment_id),
                )
                return
        conn.execute(
            """
            INSERT INTO speedrun_experiment_runs (experiment_id, lane_name, status, created_at)
            VALUES (?, ?, 'pending', ?)
            """,
            (experiment_id, lane_name, utc_now()),
        )
        conn.execute(
            "UPDATE speedrun_experiments SET current_lane = ?, status = CASE WHEN status = 'draft' THEN 'queued' ELSE status END WHERE id = ?",
            (lane_name, experiment_id),
        )
        return

    ready_summary = build_ready_summary(conn, experiment_id)
    conn.execute(
        """
        UPDATE speedrun_experiments
        SET status = 'ready_for_h100_validation', finished_at = ?, current_lane = NULL, ready_summary_json = ?, decision_reason = ?
        WHERE id = ?
        """,
        (utc_now(), json.dumps(ready_summary, sort_keys=True), "passed configured GB10 promotion lanes", experiment_id),
    )


def build_ready_summary(conn, experiment_id: int) -> dict:
    experiment = conn.execute("SELECT * FROM speedrun_experiments WHERE id = ?", (experiment_id,)).fetchone()
    candidate_runs = conn.execute(
        "SELECT lane_name, summary_json FROM speedrun_experiment_runs WHERE experiment_id = ? ORDER BY lane_name",
        (experiment_id,),
    ).fetchall()
    baseline_runs = conn.execute(
        "SELECT lane_name, summary_json FROM speedrun_baseline_runs WHERE baseline_commit = ? ORDER BY lane_name",
        (experiment["baseline_commit"],),
    ).fetchall()
    return {
        "baseline_commit": experiment["baseline_commit"],
        "candidate_commit": experiment["commit_hash"],
        "candidate_runs": {row["lane_name"]: json.loads(row["summary_json"]) for row in candidate_runs if row["summary_json"]},
        "baseline_runs": {row["lane_name"]: json.loads(row["summary_json"]) for row in baseline_runs if row["summary_json"]},
    }


def claim_pending_baseline_run(conn, workspace: SpeedrunWorkspace):
    with immediate_transaction(conn):
        row = conn.execute(
            """
            SELECT * FROM speedrun_baseline_runs
            WHERE status = 'pending'
            ORDER BY created_at ASC, lane_name ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        metrics_path = baseline_metrics_path(workspace, row["baseline_commit"], row["lane_name"])
        log_path = baseline_log_path(workspace, row["baseline_commit"], row["lane_name"])
        worktree_path = baseline_worktree_path(workspace, row["baseline_commit"], row["lane_name"])
        conn.execute(
            """
            UPDATE speedrun_baseline_runs
            SET status = 'running', started_at = ?, metrics_path = ?, log_path = ?, worktree_path = ?, attempt_count = attempt_count + 1
            WHERE baseline_commit = ? AND lane_name = ?
            """,
            (utc_now(), str(metrics_path), str(log_path), str(worktree_path), row["baseline_commit"], row["lane_name"]),
        )
    return conn.execute(
        "SELECT * FROM speedrun_baseline_runs WHERE baseline_commit = ? AND lane_name = ?",
        (row["baseline_commit"], row["lane_name"]),
    ).fetchone()


def claim_pending_experiment_run(conn, workspace: SpeedrunWorkspace):
    with immediate_transaction(conn):
        row = conn.execute(
            """
            SELECT er.*, e.baseline_commit, e.commit_hash, e.worktree_path AS experiment_worktree_path, e.status AS experiment_status
            FROM speedrun_experiment_runs er
            JOIN speedrun_experiments e ON e.id = er.experiment_id
            WHERE er.status = 'pending' AND e.status IN ('queued', 'running')
            ORDER BY er.created_at ASC, er.experiment_id ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        metrics_path = candidate_metrics_path(workspace, row["experiment_id"], row["lane_name"])
        log_path = candidate_log_path(workspace, row["experiment_id"], row["lane_name"])
        conn.execute(
            """
            UPDATE speedrun_experiment_runs
            SET status = 'running', started_at = ?, metrics_path = ?, log_path = ?, attempt_count = attempt_count + 1
            WHERE experiment_id = ? AND lane_name = ?
            """,
            (utc_now(), str(metrics_path), str(log_path), row["experiment_id"], row["lane_name"]),
        )
        conn.execute(
            "UPDATE speedrun_experiments SET status = 'running', started_at = COALESCE(started_at, ?), current_lane = ? WHERE id = ?",
            (utc_now(), row["lane_name"], row["experiment_id"]),
        )
    return conn.execute(
        """
        SELECT er.*, e.baseline_commit, e.commit_hash, e.worktree_path AS experiment_worktree_path
        FROM speedrun_experiment_runs er
        JOIN speedrun_experiments e ON e.id = er.experiment_id
        WHERE er.experiment_id = ? AND er.lane_name = ?
        """,
        (row["experiment_id"], row["lane_name"]),
    ).fetchone()


def run_is_stale(started_at: str | None, stale_seconds: int) -> bool:
    started = parse_iso(started_at)
    if started is None:
        return False
    age = (datetime.now(timezone.utc) - started).total_seconds()
    return age >= stale_seconds


def default_lane_runner(**job):
    workspace: SpeedrunWorkspace = job["workspace"]
    config = get_speedrun_config(workspace)
    metrics_path = Path(job["metrics_path"])
    log_path = Path(job["log_path"])
    lane_name = job["lane_name"]
    target_commit = job["target_commit"]
    baseline_commit = job["baseline_commit"]
    worktree_path = Path(job["worktree_path"])
    runner_script = str(config.get("runner_script", "scripts/run_speedrun_lane.py"))
    use_direct_torchrun = runner_script == "scripts/run_speedrun_lane.py"
    if job["target_role"] == "baseline":
        ensure_clean_worktree(workspace, f"speedrun/baseline-{baseline_commit}-{lane_name}", worktree_path, target_commit)
    if use_direct_torchrun:
        lane = load_lane(lane_name)
        command = build_torchrun_command(lane)
        env = {
            **os.environ,
            **lane_overrides_to_env(
                lane,
                candidate_commit=target_commit,
                upstream_commit=baseline_commit,
                metrics_path=str(metrics_path),
            ),
        }
    else:
        runner_path = Path(runner_script)
        if not runner_path.is_absolute():
            runner_path = (workspace.root / runner_path).resolve()
        command = [
            "uv",
            "run",
            "python",
            str(runner_path),
            lane_name,
            "--candidate-commit",
            target_commit,
            "--upstream-commit",
            baseline_commit,
            "--metrics-path",
            str(metrics_path),
        ]
        env = dict(os.environ)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        proc = subprocess.run(command, cwd=worktree_path, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if not metrics_path.exists():
        summary = {"status": "missing_metrics", "last_val_loss": None}
    else:
        try:
            summary, _, errors = inspect_metrics_file(
                metrics_path,
                expected_lane=lane_name,
                expected_candidate_commit=target_commit,
                expected_upstream_commit=baseline_commit,
            )
            if errors:
                summary["decision_reason"] = "; ".join(errors)
        except Exception as exc:
            summary = {
                "status": f"metrics_invalid:{type(exc).__name__}",
                "last_val_loss": None,
                "decision_reason": str(exc),
            }
    return {"returncode": proc.returncode, "summary": summary}


def finalize_baseline_run(conn, row, *, summary: dict, returncode: int) -> None:
    status = "passed" if metrics_are_successful(summary) else "crash"
    conn.execute(
        """
        UPDATE speedrun_baseline_runs
        SET status = ?, finished_at = ?, returncode = ?, summary_json = ?, decision_reason = ?
        WHERE baseline_commit = ? AND lane_name = ?
        """,
        (
            status,
            utc_now(),
            returncode,
            json.dumps(summary, sort_keys=True),
            None if status == "passed" else "baseline lane run failed",
            row["baseline_commit"],
            row["lane_name"],
        ),
    )


def candidate_beats_baseline(experiment, candidate_summary: dict, baseline_summary: dict, config: dict) -> tuple[bool, str]:
    runtime_limit = 1.0 + float(config.get("runtime_regression_threshold_pct", 10.0)) / 100.0
    candidate_time = float(candidate_summary["last_train_time_ms"])
    baseline_time = float(baseline_summary["last_train_time_ms"])
    candidate_loss = float(candidate_summary["last_val_loss"])
    baseline_loss = float(baseline_summary["last_val_loss"])
    if candidate_time > baseline_time * runtime_limit:
        return False, "candidate regressed runtime beyond configured threshold"
    if experiment["candidate_class"] == "systems":
        max_delta = float(config.get("systems_max_val_loss_delta", 0.02))
        if candidate_loss - baseline_loss > max_delta:
            return False, "systems candidate regressed validation loss too far"
        if candidate_time >= baseline_time:
            return False, "systems candidate did not improve runtime"
        return True, "systems candidate improved runtime without catastrophic loss regression"
    if candidate_loss >= baseline_loss:
        return False, "candidate did not improve proxy validation loss"
    return True, "candidate improved proxy validation loss"


def finalize_experiment_run(conn, row, *, summary: dict, returncode: int, workspace: SpeedrunWorkspace, config: dict) -> None:
    technical_status = "passed" if metrics_are_successful(summary) else "crash"
    conn.execute(
        """
        UPDATE speedrun_experiment_runs
        SET status = ?, finished_at = ?, returncode = ?, summary_json = ?, decision_reason = ?
        WHERE experiment_id = ? AND lane_name = ?
        """,
        (
            technical_status,
            utc_now(),
            returncode,
            json.dumps(summary, sort_keys=True),
            None if technical_status == "passed" else "candidate lane run failed",
            row["experiment_id"],
            row["lane_name"],
        ),
    )
    append_experiment_trace(
        workspace,
        row["experiment_id"],
        "lane-finished",
        lane_name=row["lane_name"],
        returncode=returncode,
        summary=summary,
        technical_status=technical_status,
    )
    if technical_status != "passed":
        conn.execute(
            """
            UPDATE speedrun_experiments
            SET status = 'crashed', finished_at = ?, decision_reason = ?, current_lane = NULL
            WHERE id = ?
            """,
            (utc_now(), f"candidate lane {row['lane_name']} crashed", row["experiment_id"]),
        )
        refresh_experiment_artifacts(conn, workspace, row["experiment_id"])
        return

    experiment = conn.execute("SELECT * FROM speedrun_experiments WHERE id = ?", (row["experiment_id"],)).fetchone()
    lane_sequence = json.loads(experiment["lane_sequence_json"])
    lane_index = lane_sequence.index(row["lane_name"])
    if lane_index == 0:
        conn.execute("UPDATE speedrun_experiments SET status = 'queued' WHERE id = ?", (row["experiment_id"],))
        ensure_experiment_followup(conn, row["experiment_id"])
        refresh_experiment_artifacts(conn, workspace, row["experiment_id"])
        return

    baseline_run = conn.execute(
        "SELECT * FROM speedrun_baseline_runs WHERE baseline_commit = ? AND lane_name = ?",
        (experiment["baseline_commit"], row["lane_name"]),
    ).fetchone()
    if baseline_run is None or baseline_run["summary_json"] is None:
        conn.execute(
            """
            UPDATE speedrun_experiments
            SET status = 'crashed', finished_at = ?, decision_reason = ?, current_lane = NULL
            WHERE id = ?
            """,
            (utc_now(), f"missing baseline summary for {row['lane_name']}", row["experiment_id"]),
        )
        refresh_experiment_artifacts(conn, workspace, row["experiment_id"])
        return

    baseline_summary = json.loads(baseline_run["summary_json"])
    passed, reason = candidate_beats_baseline(experiment, summary, baseline_summary, config)
    append_experiment_trace(
        workspace,
        row["experiment_id"],
        "baseline-comparison",
        baseline_summary=baseline_summary,
        candidate_summary=summary,
        decision_reason=reason,
        lane_name=row["lane_name"],
        passed=passed,
    )
    if not passed:
        conn.execute(
            """
            UPDATE speedrun_experiments
            SET status = 'discarded', finished_at = ?, decision_reason = ?, current_lane = NULL
            WHERE id = ?
            """,
            (utc_now(), reason, row["experiment_id"]),
        )
        refresh_experiment_artifacts(conn, workspace, row["experiment_id"])
        return

    conn.execute(
        "UPDATE speedrun_experiments SET status = 'queued', decision_reason = ?, current_lane = NULL WHERE id = ?",
        (reason, row["experiment_id"]),
    )
    ensure_experiment_followup(conn, row["experiment_id"])
    refresh_experiment_artifacts(conn, workspace, row["experiment_id"])


def recover_running_baseline_run(conn, row, *, config: dict):
    metrics_path = row["metrics_path"]
    if metrics_path and Path(metrics_path).exists():
        try:
            summary, _, errors = inspect_metrics_file(
                metrics_path,
                expected_lane=row["lane_name"],
                expected_candidate_commit=row["baseline_commit"],
                expected_upstream_commit=row["baseline_commit"],
            )
        except Exception as exc:
            summary = {
                "status": f"metrics_invalid:{type(exc).__name__}",
                "last_val_loss": None,
                "decision_reason": str(exc),
            }
            finalize_baseline_run(conn, row, summary=summary, returncode=row["returncode"] or 1)
            return True
        if errors:
            finalize_baseline_run(conn, row, summary=summary, returncode=row["returncode"] or 1)
            return True
        if metrics_are_successful(summary):
            finalize_baseline_run(conn, row, summary=summary, returncode=row["returncode"] or 0)
            return True
    if run_is_stale(row["started_at"], int(config.get("running_run_stale_seconds", 900))):
        if int(row["attempt_count"]) >= int(config.get("max_lane_attempts", 2)):
            conn.execute(
                """
                UPDATE speedrun_baseline_runs
                SET status = 'crash', finished_at = ?, decision_reason = ?
                WHERE baseline_commit = ? AND lane_name = ?
                """,
                (utc_now(), "baseline lane run went stale and exhausted retries", row["baseline_commit"], row["lane_name"]),
            )
        else:
            conn.execute(
                """
                UPDATE speedrun_baseline_runs
                SET status = 'pending', started_at = NULL, decision_reason = ?
                WHERE baseline_commit = ? AND lane_name = ?
                """,
                ("baseline lane run went stale; requeued", row["baseline_commit"], row["lane_name"]),
            )
        return True
    return False


def recover_running_experiment_run(conn, row, *, workspace: SpeedrunWorkspace, config: dict):
    metrics_path = row["metrics_path"]
    if metrics_path and Path(metrics_path).exists():
        try:
            summary, _, errors = inspect_metrics_file(
                metrics_path,
                expected_lane=row["lane_name"],
                expected_candidate_commit=row["commit_hash"],
                expected_upstream_commit=row["baseline_commit"],
            )
        except Exception as exc:
            append_experiment_trace(
                workspace,
                row["experiment_id"],
                "metrics-invalid",
                error=str(exc),
                lane_name=row["lane_name"],
                metrics_path=metrics_path,
            )
            summary = {
                "status": f"metrics_invalid:{type(exc).__name__}",
                "last_val_loss": None,
                "decision_reason": str(exc),
            }
            finalize_experiment_run(conn, row, summary=summary, returncode=row["returncode"] or 1, workspace=workspace, config=config)
            return True
        if errors:
            append_experiment_trace(
                workspace,
                row["experiment_id"],
                "metrics-invalid",
                errors=errors,
                lane_name=row["lane_name"],
                metrics_path=metrics_path,
            )
            finalize_experiment_run(conn, row, summary=summary, returncode=row["returncode"] or 1, workspace=workspace, config=config)
            return True
        if metrics_are_successful(summary):
            finalize_experiment_run(conn, row, summary=summary, returncode=row["returncode"] or 0, workspace=workspace, config=config)
            return True
    if run_is_stale(row["started_at"], int(config.get("running_run_stale_seconds", 900))):
        if int(row["attempt_count"]) >= int(config.get("max_lane_attempts", 2)):
            conn.execute(
                """
                UPDATE speedrun_experiment_runs
                SET status = 'crash', finished_at = ?, decision_reason = ?
                WHERE experiment_id = ? AND lane_name = ?
                """,
                (utc_now(), "candidate lane run went stale and exhausted retries", row["experiment_id"], row["lane_name"]),
            )
            conn.execute(
                """
                UPDATE speedrun_experiments
                SET status = 'crashed', finished_at = ?, decision_reason = ?, current_lane = NULL
                WHERE id = ?
                """,
                (utc_now(), f"candidate lane {row['lane_name']} went stale and exhausted retries", row["experiment_id"]),
            )
        else:
            conn.execute(
                """
                UPDATE speedrun_experiment_runs
                SET status = 'pending', started_at = NULL, decision_reason = ?
                WHERE experiment_id = ? AND lane_name = ?
                """,
                ("candidate lane run went stale; requeued", row["experiment_id"], row["lane_name"]),
            )
            conn.execute("UPDATE speedrun_experiments SET status = 'queued' WHERE id = ?", (row["experiment_id"],))
        return True
    return False


def claim_next_job(conn, workspace: SpeedrunWorkspace):
    baseline_row = claim_pending_baseline_run(conn, workspace)
    if baseline_row is not None:
        return {
            "baseline_commit": baseline_row["baseline_commit"],
            "experiment_id": None,
            "lane_name": baseline_row["lane_name"],
            "log_path": baseline_row["log_path"],
            "metrics_path": baseline_row["metrics_path"],
            "target_commit": baseline_row["baseline_commit"],
            "target_role": "baseline",
            "worktree_path": baseline_row["worktree_path"],
            "row": baseline_row,
        }
    experiment_row = claim_pending_experiment_run(conn, workspace)
    if experiment_row is not None:
        return {
            "baseline_commit": experiment_row["baseline_commit"],
            "experiment_id": experiment_row["experiment_id"],
            "lane_name": experiment_row["lane_name"],
            "log_path": experiment_row["log_path"],
            "metrics_path": experiment_row["metrics_path"],
            "target_commit": experiment_row["commit_hash"],
            "target_role": "candidate",
            "worktree_path": experiment_row["experiment_worktree_path"],
            "row": experiment_row,
        }
    return None


def execute_once(workspace: SpeedrunWorkspace, *, lane_runner=None) -> str | None:
    init_speedrun_db(workspace)
    recover_abandoned_planner_runs(workspace)
    recovered_drafts = recover_abandoned_draft_experiments(workspace)
    config = get_speedrun_config(workspace)
    if recovered_drafts:
        trigger_dashboard_sync(workspace, "speedrun-recovered-draft")
        return "recovered-draft"
    runner = lane_runner or default_lane_runner
    with connect_workspace(workspace) as conn:
        if mark_stale_experiments(conn, workspace):
            conn.commit()
            trigger_dashboard_sync(workspace, "speedrun-stale")
            return "stale"
        for experiment in conn.execute("SELECT id FROM speedrun_experiments WHERE status IN ('queued', 'running')").fetchall():
            ensure_experiment_followup(conn, experiment["id"])
        running_experiment = conn.execute(
            """
            SELECT er.*, e.baseline_commit, e.commit_hash, e.worktree_path AS experiment_worktree_path
            FROM speedrun_experiment_runs er
            JOIN speedrun_experiments e ON e.id = er.experiment_id
            WHERE er.status = 'running'
            ORDER BY er.started_at ASC
            LIMIT 1
            """
        ).fetchone()
        if running_experiment is not None and recover_running_experiment_run(conn, running_experiment, workspace=workspace, config=config):
            conn.commit()
            trigger_dashboard_sync(
                workspace,
                f"speedrun-recovered-experiment-{running_experiment['experiment_id']}-{running_experiment['lane_name']}",
            )
            return "recovered-experiment"
        running_baseline = conn.execute(
            """
            SELECT * FROM speedrun_baseline_runs
            WHERE status = 'running'
            ORDER BY started_at ASC
            LIMIT 1
            """
        ).fetchone()
        if running_baseline is not None and recover_running_baseline_run(conn, running_baseline, config=config):
            conn.commit()
            trigger_dashboard_sync(
                workspace,
                f"speedrun-recovered-baseline-{running_baseline['baseline_commit']}-{running_baseline['lane_name']}",
            )
            return "recovered-baseline"
        job = claim_next_job(conn, workspace)
        if job is None:
            conn.commit()
            return None
        if job["target_role"] == "candidate":
            append_experiment_trace(
                workspace,
                job["experiment_id"],
                "lane-claimed",
                lane_name=job["lane_name"],
                metrics_path=job["metrics_path"],
                target_commit=job["target_commit"],
            )
            refresh_experiment_artifacts(conn, workspace, job["experiment_id"])
        conn.commit()
    if job["target_role"] == "candidate":
        trigger_dashboard_sync(
            workspace,
            f"speedrun-candidate-{job['experiment_id']}-{job['lane_name']}-running",
        )
    else:
        trigger_dashboard_sync(
            workspace,
            f"speedrun-baseline-{job['baseline_commit']}-{job['lane_name']}-running",
        )

    try:
        result = runner(workspace=workspace, **job)
    except Exception as exc:
        if job["target_role"] == "candidate":
            append_experiment_trace(
                workspace,
                job["experiment_id"],
                "runner-exception",
                error=str(exc),
                lane_name=job["lane_name"],
            )
        result = {
            "returncode": 1,
            "summary": {
                "completed_step": None,
                "last_step": None,
                "last_train_time_ms": None,
                "last_val_loss": None,
                "peak_mem_mb": None,
                "status": f"runner_exception:{type(exc).__name__}",
            },
        }
    summary = result["summary"]
    with connect_workspace(workspace) as conn:
        if job["target_role"] == "baseline":
            row = conn.execute(
                "SELECT * FROM speedrun_baseline_runs WHERE baseline_commit = ? AND lane_name = ?",
                (job["baseline_commit"], job["lane_name"]),
            ).fetchone()
            finalize_baseline_run(conn, row, summary=summary, returncode=result["returncode"])
            for experiment in conn.execute(
                """
                SELECT id FROM speedrun_experiments
                WHERE status IN ('queued', 'running') AND baseline_commit = ?
                """,
                (job["baseline_commit"],),
            ).fetchall():
                ensure_experiment_followup(conn, experiment["id"])
                refresh_experiment_artifacts(conn, workspace, experiment["id"])
        else:
            row = conn.execute(
                """
                SELECT er.*, e.baseline_commit, e.commit_hash, e.worktree_path AS experiment_worktree_path
                FROM speedrun_experiment_runs er
                JOIN speedrun_experiments e ON e.id = er.experiment_id
                WHERE er.experiment_id = ? AND er.lane_name = ?
                """,
                (job["experiment_id"], job["lane_name"]),
            ).fetchone()
            finalize_experiment_run(conn, row, summary=summary, returncode=result["returncode"], workspace=workspace, config=config)
        conn.commit()
    if job["target_role"] == "candidate":
        trigger_dashboard_sync(
            workspace,
            f"speedrun-candidate-{job['experiment_id']}-{job['lane_name']}-finished",
        )
    else:
        trigger_dashboard_sync(
            workspace,
            f"speedrun-baseline-{job['baseline_commit']}-{job['lane_name']}-finished",
        )
    return f"ran-{job['target_role']}-{job['lane_name']}"


def run_until_idle(workspace: SpeedrunWorkspace, *, lane_runner=None, max_iterations: int = 50) -> list[str]:
    actions: list[str] = []
    for _ in range(max_iterations):
        action = execute_once(workspace, lane_runner=lane_runner)
        if action is None:
            return actions
        actions.append(action)
    raise RuntimeError("run_until_idle exceeded max_iterations")


def service_once(
    workspace: SpeedrunWorkspace,
    *,
    batch_size: int | None = None,
    proposal_file: str | Path | None = None,
    force_plan: bool = False,
    min_queue: int | None = None,
    planner_interval_minutes: float | None = None,
    lane_runner=None,
    preflight_runner=None,
) -> str | None:
    planned = 0
    if planner_due(
        workspace,
        force=force_plan,
        min_queue=min_queue,
        planner_interval_minutes=planner_interval_minutes,
    ):
        planned = plan_once(
            workspace,
            batch_size=batch_size,
            proposal_file=proposal_file,
            force=force_plan,
            min_queue=min_queue,
            trigger_reason="service-loop",
            preflight_runner=preflight_runner,
        )
    action = execute_once(workspace, lane_runner=lane_runner)
    if action is not None and planned:
        return f"planned-{planned}+{action}"
    if action is not None:
        return action
    if planned:
        return f"planned-{planned}"
    return None


def run_service_loop(
    workspace: SpeedrunWorkspace,
    *,
    poll_seconds: int = 60,
    max_iterations: int | None = None,
    batch_size: int | None = None,
    proposal_file: str | Path | None = None,
    force_plan: bool = False,
    min_queue: int | None = None,
    planner_interval_minutes: float | None = None,
    lane_runner=None,
    preflight_runner=None,
    sleep_fn=time.sleep,
) -> list[str]:
    actions: list[str] = []
    iterations = 0
    while max_iterations is None or iterations < max_iterations:
        iterations += 1
        action = service_once(
            workspace,
            batch_size=batch_size,
            proposal_file=proposal_file,
            force_plan=force_plan,
            min_queue=min_queue,
            planner_interval_minutes=planner_interval_minutes,
            lane_runner=lane_runner,
            preflight_runner=preflight_runner,
        )
        if action is None:
            if max_iterations is not None:
                return actions
            sleep_fn(max(0, poll_seconds))
            continue
        actions.append(action)
    return actions


def init_speedrun_loop(args) -> int:
    workspace = SpeedrunWorkspace.from_root(getattr(args, "root", None))
    init_speedrun_db(workspace)
    recover_abandoned_planner_runs(workspace)
    baseline_ref = getattr(args, "baseline_ref", None) or "HEAD"
    baseline_commit = resolve_git_ref(workspace, baseline_ref)
    with connect_workspace(workspace) as conn:
        baseline = get_speedrun_baseline(conn)
        if getattr(args, "force", False) or baseline["baseline_commit"] != baseline_commit:
            set_speedrun_baseline(conn, baseline_commit)
            mark_stale_experiments(conn, workspace)
    return 0


def planner_speedrun(args) -> int:
    workspace = SpeedrunWorkspace.from_root(getattr(args, "root", None))
    if planner_due(
        workspace,
        force=getattr(args, "force", False),
        min_queue=getattr(args, "min_queue", None),
        planner_interval_minutes=getattr(args, "planner_interval_minutes", None),
    ):
        plan_once(
            workspace,
            batch_size=getattr(args, "batch_size", None),
            proposal_file=getattr(args, "proposal_file", None),
            force=getattr(args, "force", False),
            min_queue=getattr(args, "min_queue", None),
            trigger_reason=getattr(args, "trigger_reason", "manual"),
            preflight_runner=getattr(args, "preflight_runner", None),
        )
    return 0


def executor_speedrun(args) -> int:
    workspace = SpeedrunWorkspace.from_root(getattr(args, "root", None))
    options = {
        "batch_size": getattr(args, "batch_size", None),
        "proposal_file": getattr(args, "proposal_file", None),
        "force_plan": getattr(args, "force", False),
        "min_queue": getattr(args, "min_queue", None),
        "planner_interval_minutes": getattr(args, "planner_interval_minutes", None),
        "lane_runner": getattr(args, "lane_runner", None),
        "preflight_runner": getattr(args, "preflight_runner", None),
    }
    if getattr(args, "once", False):
        service_once(workspace, **options)
        return 0
    run_service_loop(
        workspace,
        poll_seconds=int(getattr(args, "poll_seconds", 60)),
        max_iterations=getattr(args, "max_iterations", None),
        sleep_fn=getattr(args, "sleep_fn", time.sleep),
        **options,
    )
    return 0
