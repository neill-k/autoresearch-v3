from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import agent_cli


class AgentCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="agent-cli-test-")
        self.root = Path(self.tempdir.name)
        self.root.mkdir(exist_ok=True)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_run_codex_json_disables_bwrap_and_skips_repo_check(self) -> None:
        captured: dict[str, object] = {}
        original_runner = agent_cli._run_with_hard_timeout

        def fake_runner(cmd, *, cwd, input=None, timeout):
            captured["cmd"] = cmd
            captured["cwd"] = cwd
            captured["input"] = input
            captured["timeout"] = timeout
            output_path = Path(cmd[cmd.index("-o") + 1])
            output_path.write_text(json.dumps({"status": "ok"}))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        agent_cli._run_with_hard_timeout = fake_runner
        try:
            response = agent_cli.run_codex_json(
                "Return JSON.",
                cwd=self.root,
                schema={"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]},
                model="gpt-5.4",
                sandbox="read-only",
                timeout_seconds=17,
            )
        finally:
            agent_cli._run_with_hard_timeout = original_runner

        self.assertEqual(response["status"], "ok")
        cmd = captured["cmd"]
        self.assertIn("--skip-git-repo-check", cmd)
        self.assertIn("--disable", cmd)
        disable_index = cmd.index("--disable")
        self.assertEqual(cmd[disable_index + 1], "use_linux_sandbox_bwrap")
        self.assertIn("--sandbox", cmd)
        sandbox_index = cmd.index("--sandbox")
        self.assertEqual(cmd[sandbox_index + 1], "read-only")
        self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", cmd)

    def test_run_codex_json_uses_bypass_for_danger_full_access(self) -> None:
        captured: dict[str, object] = {}
        original_runner = agent_cli._run_with_hard_timeout

        def fake_runner(cmd, *, cwd, input=None, timeout):
            captured["cmd"] = cmd
            output_path = Path(cmd[cmd.index("-o") + 1])
            output_path.write_text(json.dumps({"status": "ok"}))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        agent_cli._run_with_hard_timeout = fake_runner
        try:
            response = agent_cli.run_codex_json(
                "Return JSON.",
                cwd=self.root,
                schema={"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]},
                sandbox="danger-full-access",
                timeout_seconds=17,
            )
        finally:
            agent_cli._run_with_hard_timeout = original_runner

        self.assertEqual(response["status"], "ok")
        cmd = captured["cmd"]
        self.assertIn("--skip-git-repo-check", cmd)
        self.assertIn("--dangerously-bypass-approvals-and-sandbox", cmd)
        self.assertNotIn("--sandbox", cmd)


if __name__ == "__main__":
    unittest.main()
