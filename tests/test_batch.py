"""Point inputs to the batch reducer and short decoded-waveform contracts."""
import math
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import batch
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.score import score_from_features


class BatchReduction(unittest.TestCase):
    def test_detection_threshold_and_empty_branches(self):
        # These are supplied reducer operands. The exact neighbors of 0.5
        # need not be attainable by an actual decoded waveform.
        below = math.nextafter(0.5, 0.0)
        above = math.nextafter(0.5, 1.0)
        p = torch.tensor([[below, .5, above], [above, below, .5], [.5, above, below]], dtype=torch.float64)
        q = p.new_tensor([[42, 73, 19], [0, 42, 73], [93, 10, 55]])
        retained = torch.tensor([[True, True, False], [True, True, True], [True, True, True]])
        eligible = torch.zeros_like(retained)
        channel = p.new_ones((3, 1, 3))
        supplied = batch._BatchPrecursors((), retained, eligible, channel, channel, p, q)
        ref = torch.zeros((3, 1, 1), dtype=torch.int16)
        with patch.object(batch, "_batch_precursors", return_value=supplied):
            features = batch.features_batch(ref, ref)
        torch.testing.assert_close(features.adb_b, p.new_tensor([0, -0.5, 1]), rtol=0, atol=0)
        torch.testing.assert_close(features.avg_mod_diff_1b, p.new_zeros((3,)), rtol=0, atol=0)

    def test_adb_b_divides_the_detected_total_by_the_detected_count(self):
        # Two or three detected frames with unequal steps among four retained
        # ones. The undetected step is large enough to move either mean.
        p = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.float64)
        q = p.new_tensor([[30, 170, 9000, 0], [3, 7, 20, 9000]])
        retained = torch.ones_like(p, dtype=torch.bool)
        torch.testing.assert_close(batch._adb_b_batch(retained, p, q), p.new_tensor([2, 1]), rtol=0, atol=0)

    def test_short_active_lanes(self):
        for channels in (1, 2):
            with self.subTest(channels=channels):
                ref = torch.full((2, channels, 3), 201, dtype=torch.int16)
                for clip in ref:
                    plan = mcgill_read_plan(clip)
                    self.assertEqual((plan.bounds, len(plan.retained)), ((0, 2), 0))
                test = ref.clone()
                test[1].zero_()
                features = batch.features_batch(ref, test, chunk_frames=1)
                score = batch.score_batch(ref, test, chunk_frames=1)
                zero = torch.zeros(2, dtype=torch.float64)
                for value in features:
                    torch.testing.assert_close(value, zero, rtol=0, atol=0)
                torch.testing.assert_close(score, score_from_features(zero, zero), rtol=0, atol=0)

    def test_empty_layouts(self):
        # No rows, or rows with no samples. Every output keeps the batch axis,
        # and a gradient keeps the input shape.
        for shape in ((0, 1, 3000), (0, 2, 3000), (2, 1, 0), (2, 2, 0)):
            with self.subTest(shape=shape):
                ref = torch.zeros(shape, dtype=torch.int16)
                x = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
                zero = torch.zeros(shape[0], dtype=torch.float64)
                for value in batch.features_batch(ref, x):
                    torch.testing.assert_close(value, zero, rtol=0, atol=0)
                score = batch.score_batch(ref, x)
                torch.testing.assert_close(score, score_from_features(zero, zero), rtol=0, atol=0)
                gradient, = torch.autograd.grad(score.raw.sum(), x)
                self.assertEqual(gradient.shape, shape)
