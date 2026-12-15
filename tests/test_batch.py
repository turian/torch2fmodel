"""Point inputs to the batch reducer and short decoded-waveform contracts."""
import math
import unittest
from unittest.mock import patch

import torch

import torch2fmodel
from torch2fmodel import batch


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
            features = torch2fmodel.features_batch(ref, ref)
        torch.testing.assert_close(features.adb_b, p.new_tensor([0, -0.5, 1]), rtol=0, atol=0)
        torch.testing.assert_close(features.avg_mod_diff_1b, p.new_zeros((3,)), rtol=0, atol=0)

    def test_short_active_lanes(self):
        for channels in (1, 2):
            with self.subTest(channels=channels):
                ref = torch.full((2, channels, 3), 201, dtype=torch.int16)
                test = ref.clone()
                test[1].zero_()
                features = torch2fmodel.features_batch(ref, test, chunk_frames=1)
                score = torch2fmodel.score_batch(ref, test, chunk_frames=1)
                zero = torch.zeros(2, dtype=torch.float64)
                for value in features:
                    torch.testing.assert_close(value, zero, rtol=0, atol=0)
                torch.testing.assert_close(score, torch2fmodel.score_from_features(zero, zero), rtol=0, atol=0)
