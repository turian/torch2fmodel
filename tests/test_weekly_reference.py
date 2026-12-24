"""Check that a failed weekly comparison is named correctly and leaks no input."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("weekly_reference", ROOT / "experiments/weekly/reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

SEED = 8123456789012345678
STAGE = "print('STAGE hunt: running', flush=True)\n"
CRASH = "class ProtocolError(RuntimeError): pass\n"
# Each stand-in driver leaks its seed, as a real traceback could.
CASES = {
    "numerical difference": (1, STAGE + "print('STAGE_DONE hunt cases=3 divergences=2')\nsys.exit(1)"),
    "timeout": (2, STAGE + "time.sleep(60)"),
    "setup failure": (2, "raise ValueError(sys.argv)"),
    "worker crash": (2, STAGE + CRASH + "raise ProtocolError(sys.argv)"),
    "driver killed by a signal": (2, STAGE + "os.kill(os.getpid(), 9)"),
    "failed control or incomplete coverage": (2, STAGE + "raise AssertionError(sys.argv)"),
    "driver error": (2, STAGE + "raise KeyError(str(sys.argv))"),
}


class WeeklyReference(unittest.TestCase):
    def run_driver(self, body):
        with tempfile.TemporaryDirectory() as tmp:
            driver = Path(tmp) / "driver.py"
            driver.write_text("import json, os, sys, time\nprint(sys.argv, flush=True)\n" + body)
            output = io.StringIO()
            with (mock.patch.object(reference, "DRIVER", driver), mock.patch.object(reference, "LIMIT", 3),
                  redirect_stdout(output), redirect_stderr(output)):
                code = 0
                try:
                    reference.campaign(Path(tmp), "hunt", SEED)
                except SystemExit as stopped:
                    code = stopped.code
        return code, output.getvalue()

    def test_names_each_failure(self):
        for kind, (expected, body) in CASES.items():
            with self.subTest(kind):
                code, output = self.run_driver(body)
                self.assertEqual(code, expected, output)
                self.assertIn(f"{kind} in ", output)
                self.assertNotIn("--output-json", output)

    def test_counts_only_reached_features(self):
        report = "json.dump({'hunt': %r}, open(sys.argv[-1], 'w'))"
        counts = {"executed_examples": 200, "active_adb_examples": 45, "active_mod_examples": 21}
        code, output = self.run_driver(report % counts)
        self.assertEqual(code, 0, output)
        # Long clips alone do not show that modulation averaging ran.
        code, output = self.run_driver(report % dict(counts, active_mod_examples=0, post_warmup_examples=68))
        self.assertEqual(code, 2, output)
        self.assertIn("incomplete coverage", output)

    def test_driver_still_prints_what_we_read(self):
        source = (ROOT / "experiments/octave-fuzz/fuzz_driver.py").read_text()
        for text in ('print("STAGE adversarial: ', '"STAGE_DONE hunt"', "divergences={"):
            self.assertIn(text, source)


if __name__ == "__main__":
    unittest.main()
