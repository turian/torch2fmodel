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

import torch2fmodel

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
SCORER = Path(torch2fmodel.__file__).resolve().parent


class TimingReceipt(unittest.TestCase):
    def run_python(self, directory, *args):
        path = os.pathsep.join(str(EXPERIMENTS / name) for name in ("first-slice", "batch"))
        return subprocess.run([sys.executable, *args], env=dict(os.environ, PYTHONPATH=path),
                              cwd=directory, capture_output=True, text=True)

    def run_cli(self, directory, *args):
        return self.run_python(directory, str(EXPERIMENTS / "batch/timing.py"),
                               "--device", "cpu", "--sizes", "1", "--chunks", "16", "--repeats", "2", *args)

    def write_wheel(self, path, *, change=None):
        """Archive the imported scorer's modules, optionally changing one module's bytes."""
        sources = {p.relative_to(SCORER.parent).as_posix(): p.read_bytes() for p in SCORER.rglob("*.py")}
        if change:
            sources[change] += b"# changed\n"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in sources.items():
                archive.writestr(name, data)

    def test_warmed_measurements_and_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            # The installed-wheel CI job leaves the real archive in dist/. A scorer
            # installed from an archive must be checked against that archive.
            wheels = list((EXPERIMENTS.parent / "dist").glob("torch2fmodel-*.whl"))
            if "site-packages" in SCORER.parts:
                self.assertEqual(len(wheels), 1, f"Installed scorer at {SCORER} needs its release wheel in dist/")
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

    def test_reject_changed_module_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = Path(tmp) / "good.whl", Path(tmp) / "bad.whl"
            self.write_wheel(good)
            self.write_wheel(bad, change="torch2fmodel/score.py")
            with zipfile.ZipFile(good) as before, zipfile.ZipFile(bad) as after:
                self.assertEqual(before.namelist(), after.namelist())
            accepted = self.run_cli(tmp, "--wheel", str(good))
            rejected = self.run_cli(tmp, "--wheel", str(bad))
            digest = hashlib.sha256(good.read_bytes()).hexdigest()
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertEqual(json.loads(accepted.stdout.splitlines()[0])["wheel_sha256"], digest)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("Wheel Python sources differ", rejected.stderr)
        self.assertEqual(rejected.stdout, "")

    def test_four_argument_entry_point_without_a_wheel(self):
        program = "import torch, timing; timing.benchmark(torch.device('cpu'), [1], [16], 1)"
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_python(tmp, "-c", program)
        self.assertEqual(result.returncode, 0, result.stderr)
        header, *rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertIsNone(header["wheel_sha256"])
        self.assertEqual(len(rows), 6)

    def test_reject_mismatched_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "other.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("torch2fmodel/__init__.py", "different scorer")
            result = self.run_cli(tmp, "--wheel", str(wheel))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Wheel Python sources differ", result.stderr)
        self.assertEqual(result.stdout, "")
