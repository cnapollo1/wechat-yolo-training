import json, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "iterate.py"), *args],
            capture_output=True, text=True, cwd=str(ROOT))

    def test_status_json(self):
        r = self._run("status", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertIn("dataset", data)
        self.assertIn("rounds", data)

    def test_status_text(self):
        r = self._run("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.strip())

    def test_help(self):
        r = self._run("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("select", r.stdout)
        self.assertIn("tag-pool", r.stdout)

    def test_tag_pool_help(self):
        r = self._run("tag-pool", "--help")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--force", r.stdout)


if __name__ == "__main__":
    unittest.main()
