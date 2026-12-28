# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "compile_times.py"


class CompileTimes(unittest.TestCase):
    def test_each_mode_reports_a_first_and_a_later_call(self):
        done = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--backend", "eager", "--backward", "--seconds", "0.05",
             "--repeats", "1"], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual([(row["mode"], row["start"]) for row in rows], [
            ("plain", "empty cache"), ("scorer", "empty cache"), ("loss", "empty cache"), ("loss", "kept cache")])
        for row in rows:
            with self.subTest(mode=row["mode"], start=row["start"]):
                self.assertTrue(row["first_ms"] > 0 and row["later_ms"] > 0)
                self.assertEqual(row["value_difference"], 0)
                self.assertIs(row["same_gradient"], True)
                self.assertEqual(bool(row["compiled_graphs"]), row["mode"] == "loss")


if __name__ == "__main__":
    unittest.main()
