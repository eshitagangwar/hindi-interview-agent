import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def invoke(self, state, *args, check=True):
        process = subprocess.run([sys.executable, "-m", "hindi_agent", "--state-dir", str(state), *args],
                                 cwd=ROOT, text=True, capture_output=True)
        if check:
            self.assertEqual(process.returncode, 0, process.stderr)
            return json.loads(process.stdout)
        return process

    def test_normal_cli_entry_points_work_together(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state"
            self.invoke(state, "ingest", "data/synthetic_corpus.json", "--synthetic")
            prepared = self.invoke(state, "prepare", "--posting", "data/posting.json",
                                   "--as-of", "2026-08-01", "--count", "1")
            self.assertEqual(len(prepared["questions"]), 1)
            started = self.invoke(state, "start", "--plan", prepared["plan_id"])
            sid = started["session_id"]
            answered = self.invoke(state, "answer", sid, "--text", "150000", "--event-id", "one",
                                   "--revision", "0")
            self.assertEqual(answered["status"], "matched")
            result = self.invoke(state, "report", sid, "--output", str(Path(directory) / "export"))
            self.assertTrue(all(Path(file).is_file() for file in result["files"]))
            self.assertEqual(self.invoke(state, "next", sid)["status"], "complete")

    def test_user_can_stop_an_interactive_interview(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "state"
            self.invoke(state, "ingest", "data/synthetic_corpus.json", "--synthetic")
            prepared = self.invoke(state, "prepare", "--posting", "data/posting.json",
                                   "--as-of", "2026-08-01", "--count", "1")
            process = subprocess.run([sys.executable, "-m", "hindi_agent", "--state-dir", str(state),
                                      "interview", "--plan", prepared["plan_id"], "--output", directory + "/report"],
                                     input="/stop\n", text=True, capture_output=True, cwd=ROOT)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(Path(directory, "report", "report.json").read_text())
            self.assertEqual(report["end_reason"], "candidate_stopped")

    def test_missing_optional_dependencies_fail_clearly(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.invoke(directory, "--encoder", "e5", "review", check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("--threshold", result.stderr)


if __name__ == "__main__":
    unittest.main()
