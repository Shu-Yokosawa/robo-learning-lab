import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class HandoffTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def cli(self, *args, code=0):
        proc = subprocess.run(
            [sys.executable, "-I", ROOT / "tools/handoff.py", *args],
            cwd=self.work, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, code, proc.stderr or proc.stdout)
        if proc.stdout:
            return json.loads(proc.stdout)
        self.assertTrue(proc.stderr)
        return None

    def plan(self, code=0):
        return self.cli(
            "plan", "42", "--model", "planner", "--goal", "記録を再生",
            "--file", "lab.py", "--file", "test_lab.py", "--accept", "make check",
            "--input-tokens", "30", "--output-tokens", "0", code=code,
        )

    def record(self, *args, code=0):
        return self.cli(
            "record", "42", "--model", "worker", "--result", "make check", *args,
            code=code,
        )

    def test_handoff_and_model_totals(self):
        self.assertEqual(self.plan()["next"], "implement")
        first = self.record("--failure", "test_reset", "--input-tokens", "11")
        self.assertEqual(first["next"], "fix")
        saved = self.cli("show", "42")
        self.assertEqual(saved, first)
        self.assertEqual(saved["plan"]["goal"], "記録を再生")
        self.assertEqual(saved["plan"]["files"], ["lab.py", "test_lab.py"])
        self.assertEqual(saved["plan"]["accept"], "make check")
        self.assertEqual(saved["attempts"][0]["result"], "make check")
        final = self.record("--pass", "--input-tokens", "5", "--output-tokens", "9")
        self.assertEqual(final["next"], "done")
        self.assertEqual(final["usage"], {
            "planner": {"input_tokens": 30, "output_tokens": 0, "fixes": 0},
            "worker": {"input_tokens": 16, "output_tokens": None, "fixes": 1},
        })
        self.assertIsNone(self.record("--pass", code=1))

    def test_repeat_stops_until_replan_and_preserves_usage(self):
        self.plan()
        self.record("--failure", "reset")
        self.assertIsNone(self.plan(code=1))
        stopped = self.record("--failure", "reset", code=1)
        self.assertEqual(stopped["next"], "review")
        self.assertIsNone(self.record("--pass", code=1))
        self.assertEqual(self.cli("show", "42", code=1), stopped)
        new = self.plan()
        self.assertEqual(new["attempts"], [])
        self.assertEqual(new["usage"]["worker"]["fixes"], 1)
        self.assertEqual(new["usage"]["planner"]["input_tokens"], 60)
        self.assertEqual(self.record("--pass")["next"], "done")

    def test_two_fixes_maximum_even_for_distinct_failures(self):
        self.plan()
        self.record("--failure", "a")
        self.assertEqual(self.record("--failure", "b")["next"], "fix")
        stopped = self.record("--failure", "c", code=1)
        self.assertEqual(stopped["next"], "review")
        self.assertEqual(stopped["usage"]["worker"]["fixes"], 2)

    def test_isolation_and_invalid_records(self):
        self.assertIsNone(self.record("--pass", code=1))
        plan = self.plan()
        self.assertIsNone(self.cli("show", "43", code=1))
        self.assertIsNone(self.record("--pass", "--input-tokens", "-1", code=2))
        self.assertIsNone(self.record("--failure", " ", code=2))
        self.assertIsNone(self.record("--pass", "--failure", "a", code=2))
        self.assertEqual(self.cli("show", "42"), plan)

    def test_git_ignores_private_files_but_tracks_code(self):
        shutil.copyfile(ROOT / ".gitignore", self.work / ".gitignore")
        subprocess.run(["git", "init", "-q"], cwd=self.work, check=True)
        private = [
            ".venv/bin/python", ".env", ".env.local", "credentials.json",
            "secrets/token", "service-account.json", "model.safetensors",
            "demo.mp4", "outputs/trace.json", ".local/handoffs/42.jsonl",
            ".local/ledger.jsonl", "cost_ledger.csv",
        ]
        result = subprocess.run(
            ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--stdin"],
            input="\n".join(private + ["src/lab/ledger.py", "README.md", ".env.example"]),
            text=True, cwd=self.work, capture_output=True, check=True,
        )
        self.assertEqual(result.stdout.splitlines(), private)
