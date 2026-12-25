"""Fast controls for the CPU comparison in its installed-wheel environment."""

import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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

    def test_reject_records_that_are_not_objects_and_mistyped_fields(self):
        valid = dict(allocation_id="example", tenancy="single-tenant-physical", cpu=1, cpu_model="chip")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "allocation.json"
            for record in ([valid], "single-tenant-physical", 1, True, None):
                path.write_text(json.dumps(record))
                with self.subTest(record=record), self.assertRaisesRegex(ValueError, "JSON object"):
                    cpu.allocation(path, 1, "chip")
            for wrong in (dict(cpu=True), dict(cpu=2), dict(allocation_id=True), dict(allocation_id=" ")):
                path.write_text(json.dumps(valid | wrong))
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "single-tenant"):
                    cpu.allocation(path, 1, "chip")

    def test_valid_declaration_is_recorded_outside_ci_only(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ):
            path = Path(folder) / "allocation.json"
            path.write_text(json.dumps(dict(
                allocation_id="example", tenancy="single-tenant-physical", cpu=1, cpu_model="chip")))
            for key in ("CI", "GITHUB_ACTIONS"):
                os.environ.pop(key, None)
            self.assertEqual(cpu.allocation(path, 1, "chip"),
                             {"allocation_id": "example", "record_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            os.environ["CI"] = "true"
            with self.assertRaisesRegex(ValueError, "No timings in CI"):
                cpu.allocation(path, 1, "chip")

    def test_reject_an_unpinned_process(self):
        for cpus in (set(), {0, 1}):
            with patch.object(os, "sched_getaffinity", return_value=cpus), \
                    self.assertRaisesRegex(ValueError, "Pin the process to one logical CPU"):
                cpu.pinned_cpu()
        with patch.object(os, "sched_getaffinity", return_value={3}):
            self.assertEqual(cpu.pinned_cpu(), 3)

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
