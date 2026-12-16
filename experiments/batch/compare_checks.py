"""Fast controls for the CPU comparison in its installed-wheel environment."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_cpu as cpu


class Controls(unittest.TestCase):
    def test_reject_unidentified_shared_and_mismatched_hosts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "allocation.json"
            for tenancy, model in [("", "chip"), ("shared", "chip"), ("single-tenant-physical", "other")]:
                path.write_text(json.dumps(dict(allocation_id="example", tenancy=tenancy, cpu=1, cpu_model=model)))
                with self.assertRaisesRegex(ValueError, "single-tenant"):
                    cpu.allocation(path, 1, "chip")

    def test_wrong_missing_and_unstable(self):
        lane = [("identity", None, None)]
        bits = cpu.check("torch2fmodel", lane, [100.0])
        for wrong in [[], [99.0], [float("nan")]]:
            with self.assertRaises(ValueError):
                cpu.check("torch2fmodel", lane, wrong)
        with self.assertRaisesRegex(ValueError, "Unstable"):
            cpu.stable(bits, [99.99999999999999])

    def test_rates_count_pairs_once(self):
        values = cpu.stats([1, 3] * 5, 8, 96000)
        self.assertEqual((values["median_seconds"], values["min_seconds"], values["max_seconds"]), (2, 1, 3))
        self.assertEqual((values["pairs_per_second"], values["audio_seconds_per_second"]), (4, 8))


if __name__ == "__main__":
    unittest.main()
