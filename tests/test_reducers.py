"""Exercise the scalar reducers with supplied operands in historical frame order."""
import importlib.util
import json
import math
import sys
import unittest
from pathlib import Path

import torch

from torch2fmodel.reducers import adb_b, avg_mod_diff_1b
from torch2fmodel.detection import pool_detection


class SuppliedReducers(unittest.TestCase):
    def test_modulation_rejects_overflow_in_eligible_operands(self):
        maximum = sys.float_info.max
        for stage, modulation, weights in (
            ("product", [[maximum]], [[2]]),
            ("weighted sum", [[maximum, maximum]], [[1, 1]]),
            ("weight sum", [[0, 0]], [[maximum, maximum]]),
            ("stereo mean", [[maximum], [maximum]], [[1], [1]]),
        ):
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "float64 range"):
                avg_mod_diff_1b(torch.tensor(modulation, dtype=torch.float64),
                                torch.tensor(weights, dtype=torch.float64), warmup_frames=24)

    def test_modulation_preserves_eligibility_and_zero_weight(self):
        maximum = sys.float_info.max
        x = torch.tensor([[maximum, 3], [maximum, 5]], dtype=torch.float64)
        w = x.new_tensor([[2, 1], [2, 4]])
        # The excluded first column would overflow on multiplication.
        self.assertEqual(avg_mod_diff_1b(x, w, warmup_frames=23).item(), 4)
        w[1, 1] = 0
        self.assertTrue(avg_mod_diff_1b(x, w, warmup_frames=23).isnan().item())
        self.assertEqual(avg_mod_diff_1b(x, w, warmup_frames=0).item(), 0)

    def test_adb_threshold_and_exceptional_results(self):
        p = torch.tensor([math.nextafter(.5, 0.), .5, math.nextafter(.5, 1.)], dtype=torch.float64)
        q = p.new_tensor([10000., 100., 10.])
        self.assertEqual(adb_b(p, q).item(), 1)
        self.assertEqual(adb_b(p[:2], q[:2]).item(), 0)
        self.assertEqual(adb_b(p, q.new_zeros(3)).item(), -.5)

    def test_rounded_complement_before_detection(self):
        p = torch.zeros((2, 1, 109), dtype=torch.float64)
        q = torch.zeros_like(p)
        p[:, 0, 0] = .5
        p[:, 0, 1] = p.new_tensor([2.**-53, 2.**-52])
        q[:, 0, 1] = p.new_tensor([100, 10])
        pooled = pool_detection(p, q)
        self.assertEqual(pooled.pc.tolist(), [.5, math.nextafter(.5, 1.)])
        self.assertEqual(adb_b(pooled.pc, pooled.qc).item(), 1)

    def test_adb_requires_representable_detected_total_and_mean(self):
        p = torch.ones(2, dtype=torch.float64)
        q = torch.full_like(p, sys.float_info.max)
        with self.assertRaisesRegex(ValueError, "float64 range"):
            adb_b(p, q)
        # The two steps may sum to more than float64 can hold only when both
        # frames are detected. One selected maximum still has a finite log.
        self.assertAlmostEqual(adb_b(p.new_tensor([1, .5]), q).item(), math.log10(sys.float_info.max))
        with self.assertRaisesRegex(ValueError, "underflows"):
            adb_b(p, p.new_tensor([math.ulp(0.), 0.]))

    def test_modulation_delay_stops_at_zero_after_long_warmup(self):
        x = torch.tensor([[2, 6], [4, 12]], dtype=torch.float64)
        w = x.new_tensor([[1, 3], [3, 1]])
        for warmup in (24, 25, 10**6):
            with self.subTest(warmup=warmup):
                self.assertEqual(avg_mod_diff_1b(x, w, warmup_frames=warmup).item(), 5.5)


class MeasurementGate(unittest.TestCase):
    """The upstream measurement requires one published reading from both engines."""

    def test_wrong_profile_and_engine_disagreement_fail(self):
        folder = Path(__file__).resolve().parents[1] / "research/upstream-mov-reductions"
        spec = importlib.util.spec_from_file_location("upstream_measure", folder / "measure.py")
        measure = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(measure)
        fixtures = json.loads((folder / "fixtures.json").read_text())

        def rows(changes):
            return [dict(case=case, engine=engine,
                         observed=changes.get((case, engine), fixture["kabal"]))
                    for case, fixture in fixtures.items() for engine in measure.ENGINES]

        self.assertEqual(measure.disagreements(fixtures, rows({})), [])
        # Both engines taking the other reading on A3 agree, but fail the profile.
        other = fixtures["A3"]["all_valid"]
        found = measure.disagreements(fixtures, rows({("A3", e): other for e in measure.ENGINES}))
        self.assertEqual([message.split(":")[0] for message in found], ["A3 McGill", "A3 PyEvalAudio"])
        # Both values pass the profile budget, so only direct agreement can see this.
        found = measure.disagreements(fixtures, rows({("M2", "PyEvalAudio"): 5.5 + 1e-9}))
        self.assertEqual([message.split(":")[0] for message in found], ["M2"])


if __name__ == "__main__":
    unittest.main()
