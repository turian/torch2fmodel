"""A failing batch replay must not hide the frozen challenge's scalar observations."""
import subprocess
import sys
import unittest
from pathlib import Path

CHALLENGE = Path(__file__).resolve().parents[1] / "experiments/frozen-challenge"

# We drive the real main() with supplied observations. A child process keeps the
# experiment's generically named modules out of the test runner.
DRIVER = r"""
import json, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import native
import torch

fault = sys.argv[2]
names = [f"{case}-{role}.wav" for case in native.CASES for role in ("ref", "test")]


def verify_inputs(out):
    out.mkdir()
    for name in names:
        (out / name).write_bytes(b"")
    return {"wav_sha256": dict.fromkeys(names, "")}


def observe(case):
    retained = range(1, 2) if case == "E" else range(0, 1)
    rows = SimpleNamespace(plan=SimpleNamespace(bounds=[0, 1], retained=retained, warmup_frames=0))
    return rows, {}, {name: torch.tensor(50.) for name in ("AvgModDiff1", "ADB", "raw", "clipped")}


def batch_replay(*args):
    if fault == "setup":
        raise RuntimeError("injected setup failure")
    return None, None, SimpleNamespace(retained_mask=torch.ones(5, 1), plans=[
        SimpleNamespace(retained=range(1))] * 5), None


def compare_batch(case, *args):
    if fault == "batch" and case == "B":
        raise ValueError("B frame 7 Pc: injected")
    print("BATCH_COMPARED", case)


def compare_rows(rows, native_rows):
    if fault == "scalar" and native_rows == "C":
        raise ValueError("frame 9 Qc: injected")
    return {}


cases = iter(native.CASES)
baseline = dict(avg_mod_diff1=50., adb=50., raw=50., clipped=50.)
native.twof = SimpleNamespace(__file__="/installed/torch2fmodel/__init__.py")
native.check_pins = lambda: None
native.verify_inputs = verify_inputs
native.read_pcm = lambda *args: None
native.batch_replay = batch_replay
native.observe = lambda ref, test: observe(next(cases))
native.compare = lambda *args: 0.
native.original = lambda folder, case, saved: (case, baseline)
native.compare_rows = compare_rows
native.compare_batch = compare_batch
with tempfile.TemporaryDirectory() as out:
    folder = Path(out) / "frozen-challenge"
    folder.mkdir()
    (folder / "runs.json").write_text(json.dumps(
        {"provenance": {"wav_sha256": dict.fromkeys(names, "")}, "cases": dict.fromkeys(native.CASES, {})}))
    os.environ["DEVBOX_OUT_DIR"] = out
    sys.argv = ["native.py"]
    native.main()
"""


class FrozenChallengeDiagnostics(unittest.TestCase):
    def run_with(self, fault):
        result = subprocess.run([sys.executable, "-c", DRIVER, str(CHALLENGE), fault],
                                capture_output=True, text=True)
        lines = result.stdout.splitlines()
        observed = {marker: [line.split()[1] for line in lines if line.startswith(marker + " ")]
                    for marker in ("TORCH_CHALLENGE", "TORCH_CROSS_ENGINE", "BATCH_COMPARED")}
        return result, observed

    def test_clean_run_passes(self):
        result, observed = self.run_with("none")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(observed["BATCH_COMPARED"], list("ABCDE"))
        self.assertIn("FROZEN_BATCH_PASS ", result.stdout)

    def test_batch_setup_failure_keeps_scalar_observations(self):
        result, observed = self.run_with("setup")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(observed["TORCH_CHALLENGE"], list("ABCDE"), result.stderr)
        self.assertEqual(observed["TORCH_CROSS_ENGINE"], list("ABCDE"))
        self.assertIn("batch setup: RuntimeError: injected setup failure", result.stderr)
        self.assertNotIn("FROZEN_BATCH_PASS", result.stdout)

    def test_one_batch_mismatch_names_its_path_and_keeps_every_pair(self):
        result, observed = self.run_with("batch")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(observed["TORCH_CROSS_ENGINE"], list("ABCDE"), result.stderr)
        self.assertEqual(observed["BATCH_COMPARED"], list("ACDE"))
        self.assertIn("TORCH_CHALLENGE_MISMATCH B batch B frame 7 Pc: injected", result.stdout)
        self.assertNotIn("FROZEN_BATCH_PASS", result.stdout)

    def test_scalar_mismatch_names_its_path_and_still_compares_batch(self):
        result, observed = self.run_with("scalar")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(observed["BATCH_COMPARED"], list("ABCDE"), result.stderr)
        self.assertIn("TORCH_CHALLENGE_MISMATCH C scalar frame 9 Qc: injected", result.stdout)
        self.assertNotIn("FROZEN_BATCH_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
