"""Check the timing receipt through the CLI with the installed scorer."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
import zipfile

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


class TimingReceipt(unittest.TestCase):
    def run_cli(self, directory, *args):
        env = dict(os.environ, PYTHONPATH=str(EXPERIMENTS / "first-slice"))
        return subprocess.run([sys.executable, str(EXPERIMENTS / "batch/timing.py"),
                               "--device", "cpu", "--sizes", "1", "--chunks", "16", "--repeats", "2", *args],
                              env=env, cwd=directory, capture_output=True, text=True)

    def test_warmed_measurements_and_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The installed-wheel CI job leaves the real archive in dist/.
            wheels = list((EXPERIMENTS.parent / "dist").glob("torch2fmodel-*.whl"))
            args = ["--wheel", str(wheels[0])] if len(wheels) == 1 else []
            result = self.run_cli(tmp, *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        header, *rows = [json.loads(line) for line in result.stdout.splitlines()]
        expected_wheel = hashlib.sha256(wheels[0].read_bytes()).hexdigest() if args else None
        self.assertEqual(header["wheel_sha256"], expected_wheel)
        self.assertEqual(header["host_exclusivity"], "unverified")
        self.assertFalse(header["synchronize_after_each"])
        self.assertEqual((header["warmups"], header["repeats"], header["cpu_threads"]), (1, 2, 1))
        # Independent hashes from WAV frames decoded with struct.iter_unpack.
        self.assertEqual(header["reference_sha256"], "7f9408a3b8edae4d0450102e4b72b8ca57324428de95c5734499976c66c9d2e9")
        self.assertEqual(header["test_sha256"], "9c6a1a6b9889d0e47dd165a0e090d39cc0847a4d84394cc95e5645a72c7ea860")
        self.assertEqual([(r["backward"], r["method"]) for r in rows],
                         [(b, m) for b in (False, True) for m in ("historical_cpu", "serial_batch1", "batch")])
        for row in rows:
            self.assertEqual(len(row["samples_seconds"]), 2)
            self.assertGreater(min(row["samples_seconds"]), 0)
            self.assertEqual(row["median_seconds"], statistics.median(row["samples_seconds"]))
            self.assertEqual(row["clips_per_second"], row["batch"] / row["median_seconds"])
            self.assertIsNone(row["peak_allocated_bytes"])

    def test_reject_mismatched_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "other.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("torch2fmodel/__init__.py", "different scorer")
            result = self.run_cli(tmp, "--wheel", str(wheel))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Wheel Python sources differ", result.stderr)
        self.assertEqual(result.stdout, "")
