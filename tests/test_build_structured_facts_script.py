import subprocess
import sys
import unittest
from pathlib import Path


class BuildStructuredFactsScriptTests(unittest.TestCase):
    def test_script_help_runs_when_invoked_by_path(self):
        root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [sys.executable, "scripts/build_structured_facts.py", "--help"],
            cwd=root,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Build AFAC2026 structured facts", result.stdout)


if __name__ == "__main__":
    unittest.main()
