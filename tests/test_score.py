"""Calibration and clamp conventions on supplied binary64 feature pairs."""
import math
import sys
import unittest

import torch

from torch2fmodel.score import score_from_features


class Calibration(unittest.TestCase):
    def test_raw_and_clipped_gradients_at_both_limits(self):
        # At modulation 100, these ADBB values place the rounded raw score
        # at zero and at both ends of the binary64 plateau around 100.
        zero = float.fromhex("0x1.a95b988812021p+1")
        hundred_left = float.fromhex("-0x1.71751e7fc64eap-2")
        hundred_right = float.fromhex("-0x1.71751e7fc64e1p-2")
        adb = torch.tensor([
            math.nextafter(zero, math.inf), zero, math.nextafter(zero, -math.inf),
            math.nextafter(hundred_right, math.inf), hundred_right, hundred_left,
            math.nextafter(hundred_left, -math.inf),
        ], dtype=torch.float64, requires_grad=True)
        result = score_from_features(torch.full_like(adb, 100.), adb)
        near_zero = math.ulp(86.3515)  # spacing before cancellation in the last addition
        low = math.nextafter(100., 0.)
        high = math.nextafter(100., math.inf)
        self.assertEqual(result.raw.tolist(), [-near_zero, 0., near_zero, low, 100., 100., high])
        self.assertEqual(result.clipped.tolist(), [0., 0., near_zero, low, 100., 100., 100.])
        raw_grad, = torch.autograd.grad(result.raw.sum(), adb, retain_graph=True)
        clipped_grad, = torch.autograd.grad(result.clipped.sum(), adb)
        self.assertEqual(raw_grad.tolist(), [-27.1451] * len(adb))
        # Clipping at a kink has no unique derivative. Exercise plain Torch
        # clamp in isolation, then check that the feature head uses its rule.
        endpoints = torch.tensor([0., 100.], dtype=torch.float64, requires_grad=True)
        endpoint_grad, = torch.autograd.grad(torch.clamp(endpoints, 0., 100.).sum(), endpoints)
        print(f"CLIP_ENDPOINTS Torch {torch.__version__} at [0, 100] "
              f"clamp={endpoint_grad.tolist()} ADBB={clipped_grad[[1, 4]].tolist()}", flush=True)
        self.assertTrue(torch.isfinite(endpoint_grad).all())
        measured_cpu = {
            "2.13.0+cpu": [1., 1.],
            "2.14.1+cpu": [0., 0.],
            "2.15.0+cpu": [0., 0.],
        }
        if torch.__version__ in measured_cpu:
            self.assertEqual(endpoint_grad.tolist(), measured_cpu[torch.__version__])
            evidence = "measured build, endpoint gradient checked against its recorded value"
        else:
            evidence = "UNMEASURED build, we only compare the feature head with this local clamp"
        print(f"CLIP_ENDPOINTS Torch {torch.__version__}: {evidence}", flush=True)
        lower, upper = (-27.1451 * endpoint_grad).tolist()
        self.assertEqual(clipped_grad.tolist(), [0., lower, -27.1451, -27.1451, upper, upper, 0.])

    def test_nonfinite_features_and_overflow_before_clipping(self):
        zero = torch.tensor(0., dtype=torch.float64)
        for value in (math.nan, math.inf, -math.inf):
            bad = zero.new_tensor(value)
            for pair in ((bad, zero), (zero, bad)):
                with self.subTest(value=value, pair=pair), self.assertRaisesRegex(ValueError, "finite"):
                    score_from_features(*pair)
        for adb in (sys.float_info.max, -sys.float_info.max):
            with self.subTest(adb=adb), self.assertRaisesRegex(ValueError, "overflow"):
                score_from_features(zero, zero.new_tensor(adb))
