"""CPU checks of the unpackaged GPU sweep observer. The CUDA path needs a device."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import torch

PATH = Path(__file__).resolve().parents[1] / "experiments/verification/observe_gpu_sweep.py"
SPEC = importlib.util.spec_from_file_location("_observe_gpu_sweep", PATH)
OBSERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OBSERVER)


class GpuSweepObserverTest(unittest.TestCase):
    def test_installed_files_must_equal_the_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory) / "site"
            (site / "torch2fmodel/__pycache__").mkdir(parents=True)
            (site / "torch2fmodel/__pycache__/score.pyc").write_bytes(b"cache")
            (site / "torch2fmodel/score.py").write_bytes(b"reviewed")
            wheel = Path(directory) / "product.whl"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("torch2fmodel/score.py", b"reviewed")
            self.assertEqual(len(OBSERVER.installed_wheel(wheel, site)), 64)
            (site / "torch2fmodel/score.py").write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "installed file differ"):
                OBSERVER.installed_wheel(wheel, site)
            (site / "torch2fmodel/score.py").write_bytes(b"reviewed")
            (site / "torch2fmodel/extra.so").write_bytes(b"kernel")
            with self.assertRaisesRegex(RuntimeError, "inventories differ"):
                OBSERVER.installed_wheel(wheel, site)

    def test_measurements_keep_each_case_in_its_own_row(self):
        generator = torch.Generator().manual_seed(1)
        waves = torch.rand((2, 3, OBSERVER.SAMPLES), generator=generator, dtype=torch.float32) - 0.5
        waves[1, 1] = waves[1, 0]
        record = OBSERVER.measure(waves)
        self.assertEqual(record["device"], "cpu")
        self.assertEqual(set(record), {"device", "single", "reversed_batch"})
        first, second = record["single"]
        self.assertEqual(set(first), {"raw", "clipped", "avg_mod_diff_1b", "adb_b", "active_frames", "slope"})
        self.assertGreater(second["raw"], first["raw"])
        self.assertNotEqual(first["slope"], 0.0)
        for row, reversed_row in zip(record["single"], record["reversed_batch"][::-1], strict=True):
            self.assertAlmostEqual(row["raw"], reversed_row["raw"], delta=4e-8)
            self.assertAlmostEqual(row["slope"], reversed_row["slope"], delta=1e-10 + 1e-6 * abs(row["slope"]))


if __name__ == "__main__":
    unittest.main()
