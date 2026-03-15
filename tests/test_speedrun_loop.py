from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from speedrun_db import (
    SpeedrunWorkspace,
    connect_workspace,
    get_speedrun_baseline,
    get_speedrun_config,
    init_speedrun_db,
    set_speedrun_baseline,
    utc_now,
)
from speedrun_loop import (
    cleanup_worktree_branch,
    default_lane_runner,
    experiment_branch_name,
    experiment_worktree_path,
    execute_once,
    executor_speedrun,
    init_speedrun_loop,
    load_proposals,
    materialize_experiment,
    plan_once,
    planner_due,
    recover_abandoned_planner_runs,
    recover_abandoned_draft_experiments,
    run_preflight_checks,
    run_until_idle,
    ensure_clean_worktree,
    sync_worktree_overlay,
)


def make_metrics(
    path: Path,
    *,
    candidate_commit: str = "test",
    proxy_lane: str = "gb10_smoke",
    status: str = "completed",
    train_time_ms: float,
    upstream_commit: str = "test",
    val_loss: float,
) -> dict:
    payload = {
        "candidate_commit": candidate_commit,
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
        "proxy_lane": proxy_lane,
        "status": status,
        "stop_reason": None,
        "upstream_commit": upstream_commit,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


class SpeedrunLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="speedrun-loop-test-")
        self.root = Path(self.tempdir.name)
        (self.root / "speedrun").mkdir()
        (self.root / "state").mkdir()
        (self.root / "worktrees").mkdir()
        (self.root / "prompts").mkdir()
        (self.root / ".codex").mkdir()
        (self.root / ".gitignore").write_text("state/\nworktrees/\n")
        (self.root / "AGENTS.md").write_text(
            "# Objective\n"
            "Improve admissible speedrun candidates under speedrun/.\n"
        )
        (self.root / ".codex" / "config.toml").write_text(
            'model = "gpt-5.4"\n'
            'approval_policy = "on-request"\n'
            'sandbox_mode = "workspace-write"\n'
            'web_search = "cached"\n'
        )
        (self.root / "speedrun" / "train_gpt.py").write_text(
            "import torch\n"
            "def build(model):\n"
            "    return torch.compile(model, dynamic=False, fullgraph=True)\n"
        )
        (self.root / "speedrun" / "region_manifest.json").write_text(
            json.dumps(
                {
                    "surfaces": {
                        "schedule": {"files": ["speedrun/train_gpt.py"]},
                        "systems": {"files": ["speedrun/train_gpt.py"]},
                        "kernels": {"files": ["speedrun/train_gpt.py"]},
                    }
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        (self.root / "prompts" / "planner_speedrun.md").write_text("fixture planner prompt\n")
        (self.root / "prompts" / "materialize_speedrun.md").write_text("fixture materialize prompt\n")
        subprocess.run(["git", "init", "-b", "main"], cwd=self.root, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=self.root, check=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=self.root, check=True, stdout=subprocess.DEVNULL)
        self.workspace = SpeedrunWorkspace.from_root(self.root)
        init_speedrun_db(self.workspace)
        config = json.loads(self.workspace.config_path.read_text())
        config["speedrun"]["dashboard_sync_enabled"] = False
        self.workspace.config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        self.proposal_file = self.root / "proposal.json"
        self.proposal_file.write_text(
            json.dumps(
                {
                    "summary": "fixture proposal",
                    "experiments": [
                        {
                            "slug": "fixture-comment",
                            "description": "Add a harmless comment for pipeline testing",
                            "hypothesis": "Fixture candidate should move through local promotion",
                            "candidate_class": "ml",
                            "expected_proxy_signature": "loss",
                            "priority": "high",
                            "changed_surfaces": ["schedule"],
                            "target_files": ["speedrun/train_gpt.py"],
                            "code_anchors": ["def build(model):"],
                            "edit_instructions": "Apply the provided patch.",
                            "materialization_patch": (
                                "diff --git a/speedrun/train_gpt.py b/speedrun/train_gpt.py\n"
                                "index 8b23793..13af149 100644\n"
                                "--- a/speedrun/train_gpt.py\n"
                                "+++ b/speedrun/train_gpt.py\n"
                                "@@ -1,3 +1,4 @@\n"
                                " import torch\n"
                                "+# fixture candidate\n"
                                " def build(model):\n"
                                "     return torch.compile(model, dynamic=False, fullgraph=True)\n"
                            ),
                        }
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        (self.root / "speedrun" / "data").mkdir(exist_ok=True)
        (self.root / "speedrun" / "data" / "fineweb10B").mkdir(exist_ok=True)
        (self.root / "speedrun" / "data" / "fineweb10B" / "fineweb_train_000001.bin").write_bytes(b"fixture")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def fake_lane_runner(self, **job):
        metrics_path = Path(job["metrics_path"])
        lane = job["lane_name"]
        target_role = job["target_role"]
        if target_role == "baseline":
            val_loss, train_time_ms = {
                "gb10_proxy_short": (3.40, 1200.0),
                "gb10_proxy_long": (3.35, 3600.0),
            }.get(lane, (3.50, 400.0))
        else:
            val_loss, train_time_ms = {
                "gb10_smoke": (3.45, 350.0),
                "gb10_proxy_short": (3.30, 1100.0),
                "gb10_proxy_long": (3.20, 3400.0),
            }[lane]
        payload = make_metrics(
            metrics_path,
            candidate_commit=job["target_commit"],
            proxy_lane=lane,
            train_time_ms=train_time_ms,
            upstream_commit=job["baseline_commit"],
            val_loss=val_loss,
        )
        return {"returncode": 0, "summary": payload}

    def experiment_artifact_dir(self, experiment_id: int = 1) -> Path:
        return self.workspace.runs_dir / f"exp-{experiment_id:04d}"

    def test_plan_once_queues_speedrun_experiment(self) -> None:
        queued = plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        self.assertEqual(queued, 1)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            self.assertIsNotNone(experiment)
            self.assertEqual(experiment["status"], "queued")
            self.assertEqual(experiment["candidate_class"], "ml")
            self.assertTrue(experiment["commit_hash"])
            run_row = conn.execute("SELECT * FROM speedrun_experiment_runs").fetchone()
            self.assertEqual(run_row["lane_name"], "gb10_smoke")
            self.assertEqual(run_row["status"], "pending")

    def test_speedrun_default_config_uses_six_experiment_planner_batches(self) -> None:
        config = get_speedrun_config(self.workspace)
        self.assertEqual(config["planner_batch_size"], 6)
        self.assertEqual(config["planner_interval_minutes"], 30)

    def test_planner_due_ignores_cooldown_after_baseline_change(self) -> None:
        with connect_workspace(self.workspace) as conn:
            baseline = get_speedrun_baseline(conn)
            conn.execute(
                """
                INSERT INTO speedrun_planner_runs (created_at, baseline_commit, status, trigger_reason)
                VALUES (?, ?, 'completed', 'test')
                """,
                (utc_now(), baseline["baseline_commit"]),
            )
            set_speedrun_baseline(conn, "deadbee")
        self.assertTrue(planner_due(self.workspace))

    def test_sync_worktree_overlay_skips_cached_dataset_shards(self) -> None:
        target = self.root / "overlay-target"
        sync_worktree_overlay(self.workspace, target)
        self.assertTrue((target / "speedrun" / "train_gpt.py").exists())
        self.assertFalse((target / "speedrun" / "data" / "fineweb10B").exists())

    def test_load_proposals_passes_configured_planner_timeout(self) -> None:
        config = json.loads(self.workspace.config_path.read_text())
        config["speedrun"]["planner_timeout_seconds"] = 123
        self.workspace.config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

        import speedrun_loop

        captured: dict[str, object] = {}
        original_runner = speedrun_loop.run_agent_json
        speedrun_loop.run_agent_json = lambda prompt, **kwargs: captured.update(kwargs) or {
            "summary": "timeout fixture",
            "experiments": [],
        }
        try:
            response = load_proposals(self.workspace, batch_size=2)
        finally:
            speedrun_loop.run_agent_json = original_runner

        self.assertEqual(response["summary"], "timeout fixture")
        self.assertEqual(captured["timeout_seconds"], 123)
        self.assertEqual(captured["sandbox"], "read-only")

    def test_materialize_experiment_passes_configured_timeout(self) -> None:
        config = json.loads(self.workspace.config_path.read_text())
        config["speedrun"]["materialization_timeout_seconds"] = 321
        self.workspace.config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

        import speedrun_loop

        captured: dict[str, object] = {}
        original_runner = speedrun_loop.run_agent_json

        def fake_materializer(prompt, **kwargs):
            captured.update(kwargs)
            train_path = Path(kwargs["cwd"]) / "speedrun" / "train_gpt.py"
            train_path.write_text(train_path.read_text() + "# materialized by test\n")
            return {
                "blocked_reason": None,
                "changed_files": ["speedrun/train_gpt.py"],
                "implementation_note": "fixture materialized",
                "status": "applied",
            }

        speedrun_loop.run_agent_json = fake_materializer
        branch_name = "speedrun/test-materialization-timeout"
        worktree_path = self.workspace.worktrees_dir / "test-materialization-timeout"
        artifact_dir = self.workspace.runs_dir / "materialization-timeout"
        try:
            with connect_workspace(self.workspace) as conn:
                baseline_commit = get_speedrun_baseline(conn)["baseline_commit"]
            ensure_clean_worktree(self.workspace, branch_name, worktree_path, baseline_commit)
            response = materialize_experiment(
                self.workspace,
                {
                    "code_anchors": ["def build(model):"],
                    "description": "fixture materialization timeout",
                    "edit_instructions": "Edit speedrun/train_gpt.py",
                    "materialization_patch": None,
                    "target_files": ["speedrun/train_gpt.py"],
                },
                worktree_path,
                artifact_dir=artifact_dir,
            )
        finally:
            speedrun_loop.run_agent_json = original_runner
            cleanup_worktree_branch(self.workspace, branch_name, worktree_path)

        self.assertEqual(response["implementation_note"], "fixture materialized")
        self.assertEqual(captured["timeout_seconds"], 321)
        self.assertEqual(captured["sandbox"], "danger-full-access")
        self.assertTrue((artifact_dir / "materialization-response-01.json").exists())

    def test_materialize_experiment_retries_after_no_diff(self) -> None:
        import speedrun_loop

        calls = {"count": 0}
        original_runner = speedrun_loop.run_agent_json

        def fake_materializer(prompt, **kwargs):
            calls["count"] += 1
            if calls["count"] == 2:
                train_path = Path(kwargs["cwd"]) / "speedrun" / "train_gpt.py"
                train_path.write_text(train_path.read_text() + "# retry succeeded\n")
                return {
                    "blocked_reason": None,
                    "changed_files": ["speedrun/train_gpt.py"],
                    "implementation_note": "retry materialized",
                    "status": "applied",
                }
            return {
                "blocked_reason": "first attempt found no safe concrete edit",
                "changed_files": [],
                "implementation_note": "first attempt made no edit",
                "status": "blocked",
            }

        speedrun_loop.run_agent_json = fake_materializer
        branch_name = "speedrun/test-materialization-retry"
        worktree_path = self.workspace.worktrees_dir / "test-materialization-retry"
        artifact_dir = self.workspace.runs_dir / "materialization-retry"
        try:
            with connect_workspace(self.workspace) as conn:
                baseline_commit = get_speedrun_baseline(conn)["baseline_commit"]
            ensure_clean_worktree(self.workspace, branch_name, worktree_path, baseline_commit)
            response = materialize_experiment(
                self.workspace,
                {
                    "code_anchors": ["def build(model):"],
                    "description": "fixture materialization retry",
                    "edit_instructions": "Edit speedrun/train_gpt.py",
                    "materialization_patch": None,
                    "target_files": ["speedrun/train_gpt.py"],
                },
                worktree_path,
                artifact_dir=artifact_dir,
            )
        finally:
            speedrun_loop.run_agent_json = original_runner
            cleanup_worktree_branch(self.workspace, branch_name, worktree_path)

        self.assertEqual(calls["count"], 2)
        self.assertEqual(response["implementation_note"], "retry materialized")
        self.assertTrue((artifact_dir / "materialization-response-01.json").exists())
        self.assertTrue((artifact_dir / "materialization-response-02.json").exists())

    def test_materialize_experiment_reports_blocked_reason_when_no_diff_persists(self) -> None:
        import speedrun_loop

        original_runner = speedrun_loop.run_agent_json

        def fake_materializer(prompt, **kwargs):
            return {
                "blocked_reason": "could not identify an admissible edit under the requested anchors",
                "changed_files": [],
                "implementation_note": "no edit applied",
                "status": "blocked",
            }

        speedrun_loop.run_agent_json = fake_materializer
        branch_name = "speedrun/test-materialization-blocked"
        worktree_path = self.workspace.worktrees_dir / "test-materialization-blocked"
        artifact_dir = self.workspace.runs_dir / "materialization-blocked"
        try:
            with connect_workspace(self.workspace) as conn:
                baseline_commit = get_speedrun_baseline(conn)["baseline_commit"]
            ensure_clean_worktree(self.workspace, branch_name, worktree_path, baseline_commit)
            with self.assertRaisesRegex(RuntimeError, "could not identify an admissible edit"):
                materialize_experiment(
                    self.workspace,
                    {
                        "code_anchors": ["def build(model):"],
                        "description": "fixture blocked materialization",
                        "edit_instructions": "Edit speedrun/train_gpt.py",
                        "materialization_patch": None,
                        "target_files": ["speedrun/train_gpt.py"],
                    },
                    worktree_path,
                    artifact_dir=artifact_dir,
                )
        finally:
            speedrun_loop.run_agent_json = original_runner
            cleanup_worktree_branch(self.workspace, branch_name, worktree_path)

        self.assertTrue((artifact_dir / "materialization-response-01.json").exists())
        self.assertTrue((artifact_dir / "materialization-response-02.json").exists())

    def test_plan_once_triggers_dashboard_sync_at_start_and_finish(self) -> None:
        import speedrun_loop

        reasons: list[str] = []
        original_sync = speedrun_loop.trigger_dashboard_sync
        speedrun_loop.trigger_dashboard_sync = lambda workspace, reason: reasons.append(reason)
        try:
            queued = plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        finally:
            speedrun_loop.trigger_dashboard_sync = original_sync

        self.assertEqual(queued, 1)
        self.assertEqual(
            reasons,
            [
                "speedrun-planner-run-1-running",
                "speedrun-planner-run-1-completed",
            ],
        )

    def test_run_preflight_checks_uses_single_stream_dump_batch(self) -> None:
        import speedrun_loop

        captured: dict[str, object] = {}
        original_run = speedrun_loop.subprocess.run

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

        speedrun_loop.subprocess.run = fake_run
        try:
            result = run_preflight_checks(
                self.workspace,
                {
                    "baseline_commit": "base123",
                    "candidate_class": "systems",
                    "changed_surfaces_json": json.dumps(["systems"]),
                    "commit_hash": "cand123",
                },
            )
        finally:
            speedrun_loop.subprocess.run = original_run

        self.assertEqual(result["status"], "pass")
        cmd = captured["cmd"]
        self.assertIn("--dump-batches", cmd)
        dump_index = cmd.index("--dump-batches")
        self.assertEqual(cmd[dump_index + 1], "1")

    def test_default_lane_runner_launches_torchrun_with_current_lane_env(self) -> None:
        import speedrun_loop

        captured: dict[str, object] = {}
        original_run = speedrun_loop.subprocess.run

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["cwd"] = kwargs["cwd"]
            captured["env"] = kwargs["env"]
            return subprocess.CompletedProcess(cmd, 0, "", "")

        speedrun_loop.subprocess.run = fake_run
        lane_name = "gb10_smoke"
        metrics_path = self.workspace.runs_dir / "lane-metrics.json"
        log_path = self.workspace.runs_dir / "lane.log"
        try:
            result = default_lane_runner(
                workspace=self.workspace,
                baseline_commit="base123",
                lane_name=lane_name,
                log_path=str(log_path),
                metrics_path=str(metrics_path),
                target_commit="cand123",
                target_role="candidate",
                worktree_path=str(self.root),
            )
        finally:
            speedrun_loop.subprocess.run = original_run

        self.assertEqual(result["returncode"], 0)
        self.assertEqual(captured["cmd"][:2], ["torchrun", "--standalone"])
        self.assertEqual(captured["cwd"], self.root)
        self.assertEqual(captured["env"]["OPTISEARCH_CANDIDATE_COMMIT"], "cand123")
        self.assertEqual(captured["env"]["OPTISEARCH_UPSTREAM_COMMIT"], "base123")
        self.assertEqual(captured["env"]["OPTISEARCH_METRICS_PATH"], str(metrics_path))

    def test_execute_once_triggers_dashboard_sync_for_candidate_lane(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)

        import speedrun_loop

        reasons: list[str] = []
        original_sync = speedrun_loop.trigger_dashboard_sync
        speedrun_loop.trigger_dashboard_sync = lambda workspace, reason: reasons.append(reason)
        try:
            action = execute_once(self.workspace, lane_runner=self.fake_lane_runner)
        finally:
            speedrun_loop.trigger_dashboard_sync = original_sync

        self.assertEqual(action, "ran-candidate-gb10_smoke")
        self.assertEqual(
            reasons,
            [
                "speedrun-candidate-1-gb10_smoke-running",
                "speedrun-candidate-1-gb10_smoke-finished",
            ],
        )

    def test_pipeline_promotes_candidate_to_ready_for_h100_validation(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        actions = run_until_idle(self.workspace, lane_runner=self.fake_lane_runner, max_iterations=20)
        self.assertTrue(actions)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            self.assertEqual(experiment["status"], "ready_for_h100_validation")
            ready = json.loads(experiment["ready_summary_json"])
            self.assertIn("candidate_runs", ready)
            self.assertIn("baseline_runs", ready)
            baseline = get_speedrun_baseline(conn)
            self.assertEqual(experiment["baseline_commit"], baseline["baseline_commit"])

        artifact_dir = self.experiment_artifact_dir()
        self.assertTrue((artifact_dir / "proposal.json").exists())
        self.assertTrue((artifact_dir / "candidate.diff").exists())
        self.assertTrue((artifact_dir / "trace.jsonl").exists())
        self.assertTrue((artifact_dir / "score.json").exists())
        self.assertTrue((artifact_dir / "labnote.md").exists())

        score = json.loads((artifact_dir / "score.json").read_text())
        self.assertEqual(score["status"], "ready_for_h100_validation")
        self.assertEqual(score["candidate_class"], "ml")
        self.assertEqual(score["expected_proxy_signature"], "loss")
        self.assertEqual(score["lane_sequence"], ["gb10_smoke", "gb10_proxy_short", "gb10_proxy_long"])
        self.assertIn("contract", score)
        self.assertIn("AGENTS.md", score["contract"]["files"])
        self.assertIn(".codex/config.toml", score["contract"]["files"])
        self.assertIn("candidate_runs", score["ready_summary"])

    def test_executor_recovers_completed_running_lane_without_rerun(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            metrics_path = self.workspace.runs_dir / f"exp-{experiment['id']:04d}-gb10_smoke.json"
            make_metrics(
                metrics_path,
                candidate_commit=experiment["commit_hash"],
                proxy_lane="gb10_smoke",
                train_time_ms=350.0,
                upstream_commit=experiment["baseline_commit"],
                val_loss=3.45,
            )
            conn.execute(
                """
                UPDATE speedrun_experiment_runs
                SET status = 'running', metrics_path = ?, started_at = '2026-03-12T00:00:00+00:00'
                WHERE experiment_id = ? AND lane_name = 'gb10_smoke'
                """,
                (str(metrics_path), experiment["id"]),
            )
            conn.execute(
                "UPDATE speedrun_experiments SET status = 'running', started_at = '2026-03-12T00:00:00+00:00' WHERE id = ?",
                (experiment["id"],),
            )
            conn.commit()

        execute_once(
            self.workspace,
            lane_runner=lambda **_: self.fail("lane runner should not be called for recovery"),
        )

        with connect_workspace(self.workspace) as conn:
            run_row = conn.execute(
                "SELECT * FROM speedrun_experiment_runs WHERE lane_name = 'gb10_smoke'"
            ).fetchone()
            self.assertEqual(run_row["status"], "passed")

    def test_executor_marks_experiment_stale_after_baseline_change(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        with connect_workspace(self.workspace) as conn:
            old_head = conn.execute("SELECT baseline_commit FROM speedrun_baseline_state WHERE id = 1").fetchone()[0]
        (self.root / "speedrun" / "train_gpt.py").write_text(
            "import torch\n"
            "# new baseline\n"
            "def build(model):\n"
            "    return torch.compile(model, dynamic=False, fullgraph=True)\n"
        )
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "new baseline"], cwd=self.root, check=True, stdout=subprocess.DEVNULL)
        new_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=self.root, text=True).strip()
        self.assertNotEqual(old_head, new_head)
        with connect_workspace(self.workspace) as conn:
            conn.execute(
                "UPDATE speedrun_baseline_state SET baseline_commit = ?, updated_at = '2026-03-12T00:00:01+00:00' WHERE id = 1",
                (new_head,),
            )
            conn.commit()

        execute_once(self.workspace, lane_runner=self.fake_lane_runner)

        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            self.assertEqual(experiment["status"], "stale")

    def test_stale_running_lane_is_requeued_then_completed(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            conn.execute(
                """
                UPDATE speedrun_experiment_runs
                SET status = 'running', started_at = '2026-03-11T00:00:00+00:00'
                WHERE experiment_id = ? AND lane_name = 'gb10_smoke'
                """,
                (experiment["id"],),
            )
            conn.execute(
                "UPDATE speedrun_experiments SET status = 'running', started_at = '2026-03-11T00:00:00+00:00' WHERE id = ?",
                (experiment["id"],),
            )
            conn.commit()

        first = execute_once(self.workspace, lane_runner=self.fake_lane_runner)
        second = execute_once(self.workspace, lane_runner=self.fake_lane_runner)

        self.assertEqual(first, "recovered-experiment")
        self.assertEqual(second, "ran-candidate-gb10_smoke")
        with connect_workspace(self.workspace) as conn:
            run_row = conn.execute(
                "SELECT * FROM speedrun_experiment_runs WHERE experiment_id = 1 AND lane_name = 'gb10_smoke'"
            ).fetchone()
            self.assertEqual(run_row["status"], "passed")

    def test_stale_running_lane_exhausts_retries_and_crashes(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            conn.execute(
                """
                UPDATE speedrun_experiment_runs
                SET status = 'running', started_at = '2026-03-11T00:00:00+00:00', attempt_count = 2
                WHERE experiment_id = ? AND lane_name = 'gb10_smoke'
                """,
                (experiment["id"],),
            )
            conn.execute(
                "UPDATE speedrun_experiments SET status = 'running', started_at = '2026-03-11T00:00:00+00:00' WHERE id = ?",
                (experiment["id"],),
            )
            conn.commit()

        action = execute_once(self.workspace, lane_runner=self.fake_lane_runner)

        self.assertEqual(action, "recovered-experiment")
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            run_row = conn.execute(
                "SELECT * FROM speedrun_experiment_runs WHERE experiment_id = 1 AND lane_name = 'gb10_smoke'"
            ).fetchone()
            self.assertEqual(experiment["status"], "crashed")
            self.assertEqual(run_row["status"], "crash")

    def test_recover_abandoned_planner_runs_marks_failed(self) -> None:
        with connect_workspace(self.workspace) as conn:
            conn.execute(
                """
                INSERT INTO speedrun_planner_runs (created_at, baseline_commit, status, trigger_reason)
                VALUES ('2026-03-11T00:00:00+00:00', ?, 'running', 'background-cadence')
                """,
                (get_speedrun_baseline(conn)["baseline_commit"],),
            )
            conn.commit()

        recovered = recover_abandoned_planner_runs(self.workspace)

        self.assertEqual(recovered, 1)
        with connect_workspace(self.workspace) as conn:
            row = conn.execute("SELECT * FROM speedrun_planner_runs").fetchone()
            self.assertEqual(row["status"], "failed")
            payload = json.loads(row["response_json"])
            self.assertIn("abandoned", payload["error"])

    def test_execute_once_recovers_abandoned_draft_experiment(self) -> None:
        with connect_workspace(self.workspace) as conn:
            baseline_commit = get_speedrun_baseline(conn)["baseline_commit"]
            cursor = conn.execute(
                """
                INSERT INTO speedrun_experiments (
                    planner_run_id, slug, description, hypothesis, candidate_class, expected_proxy_signature,
                    priority, changed_surfaces_json, baseline_commit, planner_notes, lane_sequence_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?)
                """,
                (
                    None,
                    "abandoned-draft-fixture",
                    "fixture draft recovery",
                    "recover interrupted materialization work",
                    "systems",
                    "runtime",
                    "high",
                    json.dumps(["systems"]),
                    baseline_commit,
                    "recover abandoned drafts",
                    json.dumps(["gb10_smoke", "gb10_proxy_short"]),
                    utc_now(),
                ),
            )
            experiment_id = int(cursor.lastrowid)
            conn.commit()

        branch_name = experiment_branch_name(experiment_id, "abandoned-draft-fixture")
        worktree_path = experiment_worktree_path(
            self.workspace,
            experiment_id,
            "abandoned-draft-fixture",
        )
        ensure_clean_worktree(self.workspace, branch_name, worktree_path, baseline_commit)

        action = execute_once(
            self.workspace,
            lane_runner=lambda **_: self.fail("lane runner should not be called for draft recovery"),
        )

        self.assertEqual(action, "recovered-draft")
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute(
                "SELECT * FROM speedrun_experiments WHERE id = ?",
                (experiment_id,),
            ).fetchone()
            self.assertEqual(experiment["status"], "backlog")
            self.assertIn("abandoned draft", experiment["decision_reason"])

        self.assertFalse(worktree_path.exists())
        branches = subprocess.check_output(
            ["git", "branch", "--list", branch_name],
            cwd=self.root,
            text=True,
        ).strip()
        self.assertEqual(branches, "")

        recovered = recover_abandoned_draft_experiments(self.workspace)
        self.assertEqual(recovered, 0)
        trace_lines = (self.experiment_artifact_dir(experiment_id) / "trace.jsonl").read_text().splitlines()
        self.assertTrue(any("draft-recovered" in line for line in trace_lines))

    def test_init_speedrun_loop_force_sets_requested_baseline(self) -> None:
        with connect_workspace(self.workspace) as conn:
            old_head = get_speedrun_baseline(conn)["baseline_commit"]
        (self.root / "speedrun" / "train_gpt.py").write_text(
            "import torch\n"
            "# newer baseline\n"
            "def build(model):\n"
            "    return torch.compile(model, dynamic=False, fullgraph=True)\n"
        )
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-m", "advance head"], cwd=self.root, check=True, stdout=subprocess.DEVNULL)

        result = init_speedrun_loop(
            SimpleNamespace(
                root=str(self.root),
                baseline_ref=old_head,
                force=True,
            )
        )

        self.assertEqual(result, 0)
        with connect_workspace(self.workspace) as conn:
            baseline = get_speedrun_baseline(conn)
            self.assertEqual(baseline["baseline_commit"], old_head)

    def test_executor_service_autoplans_runs_to_ready_and_then_idles(self) -> None:
        config = json.loads(self.workspace.config_path.read_text())
        config["speedrun"]["proposal_file"] = "proposal.json"
        config["speedrun"]["planner_interval_minutes"] = 0
        self.workspace.config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

        import speedrun_loop

        original_runner = speedrun_loop.default_lane_runner
        speedrun_loop.default_lane_runner = self.fake_lane_runner
        try:
            result = executor_speedrun(
                SimpleNamespace(
                    root=str(self.root),
                    once=False,
                    poll_seconds=0,
                    max_iterations=20,
                )
            )
        finally:
            speedrun_loop.default_lane_runner = original_runner

        self.assertEqual(result, 0)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            self.assertIsNotNone(experiment)
            self.assertEqual(experiment["status"], "ready_for_h100_validation")

        idle = execute_once(self.workspace, lane_runner=self.fake_lane_runner)
        self.assertIsNone(idle)

    def test_corrupt_metrics_recovery_marks_candidate_crashed(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            metrics_path = self.workspace.runs_dir / f"exp-{experiment['id']:04d}-gb10_smoke.json"
            metrics_path.write_text("{not json\n")
            conn.execute(
                """
                UPDATE speedrun_experiment_runs
                SET status = 'running', metrics_path = ?, started_at = '2026-03-12T00:00:00+00:00'
                WHERE experiment_id = ? AND lane_name = 'gb10_smoke'
                """,
                (str(metrics_path), experiment["id"]),
            )
            conn.execute(
                "UPDATE speedrun_experiments SET status = 'running', started_at = '2026-03-12T00:00:00+00:00' WHERE id = ?",
                (experiment["id"],),
            )
            conn.commit()

        action = execute_once(
            self.workspace,
            lane_runner=lambda **_: self.fail("lane runner should not be called for corrupt metrics recovery"),
        )

        self.assertEqual(action, "recovered-experiment")
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            run_row = conn.execute(
                "SELECT * FROM speedrun_experiment_runs WHERE experiment_id = ? AND lane_name = 'gb10_smoke'",
                (experiment["id"],),
            ).fetchone()
            self.assertEqual(experiment["status"], "crashed")
            self.assertEqual(run_row["status"], "crash")

        score = json.loads((self.experiment_artifact_dir() / "score.json").read_text())
        self.assertEqual(score["status"], "crashed")
        trace_lines = (self.experiment_artifact_dir() / "trace.jsonl").read_text().splitlines()
        self.assertTrue(any("metrics-invalid" in line for line in trace_lines))

    def test_runner_exception_writes_failure_artifacts(self) -> None:
        plan_once(self.workspace, batch_size=1, proposal_file=self.proposal_file)

        action = execute_once(
            self.workspace,
            lane_runner=lambda **_: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        self.assertEqual(action, "ran-candidate-gb10_smoke")
        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            self.assertEqual(experiment["status"], "crashed")

        score = json.loads((self.experiment_artifact_dir() / "score.json").read_text())
        self.assertEqual(score["status"], "crashed")
        self.assertEqual(score["decision_reason"], "candidate lane gb10_smoke crashed")
        trace_lines = (self.experiment_artifact_dir() / "trace.jsonl").read_text().splitlines()
        self.assertTrue(any("runner-exception" in line for line in trace_lines))

    def test_executor_cli_with_fake_runner_reaches_ready(self) -> None:
        config = json.loads(self.workspace.config_path.read_text())
        config["speedrun"]["planner_interval_minutes"] = 0
        config["speedrun"]["proposal_file"] = "proposal.json"
        config["speedrun"]["runner_script"] = str(ROOT / "scripts" / "fake_speedrun_lane_runner.py")
        self.workspace.config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

        subprocess.run(
            ["uv", "run", "python", str(ROOT / "scripts" / "init_speedrun_loop.py"), "--root", str(self.root), "--force"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                str(ROOT / "scripts" / "executor_speedrun.py"),
                "--root",
                str(self.root),
                "--poll-seconds",
                "0",
                "--max-iterations",
                "20",
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )

        with connect_workspace(self.workspace) as conn:
            experiment = conn.execute("SELECT * FROM speedrun_experiments").fetchone()
            self.assertIsNotNone(experiment)
            self.assertEqual(experiment["status"], "ready_for_h100_validation")

        score = json.loads((self.experiment_artifact_dir() / "score.json").read_text())
        self.assertEqual(score["status"], "ready_for_h100_validation")


if __name__ == "__main__":
    unittest.main()
