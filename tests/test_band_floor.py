"""Value and derivative of critical-band power just below, at and just above its 1e-12 floor."""
import math
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import excitation

FLOOR = 1e-12
BINS = (28, 197, 500, 760)  # From low to high frequency. The table counts bin 197 in two bands.


def around_floor(k):
    """Return the ear gain of bin k and adjacent powers whose weighted values straddle the floor."""
    gain = excitation._excitation_constants("cpu").gain[k].item()
    at = next(p for p in (FLOOR / gain, math.nextafter(FLOOR / gain, 0), math.nextafter(FLOOR / gain, 1))
              if p * gain == FLOOR)
    below, above = at, at
    while below * gain >= FLOOR:
        below = math.nextafter(below, 0)
    while above * gain <= FLOOR:
        above = math.nextafter(above, 1)
    return gain, torch.tensor([below, at, above], dtype=torch.float64)


def band_power(k, band, values):
    power = torch.zeros((values.numel(), 1025), dtype=torch.float64)
    power[:, k] = values
    result = excitation.mcgill_excitation(power.requires_grad_())
    return power, result, result.band_power[:, band]


class BandFloor(unittest.TestCase):
    def check(self):
        table = excitation._excitation_constants("cpu")
        for k in BINS:
            # Bands that receive the whole bin. A fractional weight would move the floor crossing.
            bands = ((table.band_bins == k) & (table.band_weights == 1)).any(-1).nonzero().flatten().tolist()
            self.assertTrue(bands, k)
            gain, values = around_floor(k)
            for band in bands:
                with self.subTest(bin=k, band=band):
                    power, result, grouped = band_power(k, band, values)
                    self.assertEqual(grouped.tolist(), [FLOOR, FLOOR, values[2].item() * gain])
                    slopes, = torch.autograd.grad(grouped.sum(), power, retain_graph=True)
                    below, tie, over = slopes[:, k].tolist()
                    self.assertEqual([below, over], [0.0, gain])
                    # PyTorch gives the gain at the tie through 2.13 and 0 from 2.14. Either side is a valid choice.
                    self.assertIn(tie, (0.0, gain))
                    # The kink sits in the band power, so the spread pattern inherits the same choice.
                    spread, = torch.autograd.grad(result.unsmeared[:, band].sum(), power)
                    self.assertEqual(spread[0, k].item(), 0.0)
                    self.assertGreater(spread[2, k].item(), 0.0)
                    self.assertEqual(spread[1, k].item(), spread[2, k].item() if tie else 0.0)
                    # Differences that stay on one side recover each slope. A centered one gives neither.
                    at = values[1].item()
                    left, middle, right = band_power(k, band, values.new_tensor([0, at, 2 * at]))[2].tolist()
                    self.assertEqual((middle - left) / at, 0.0)
                    self.assertAlmostEqual((right - middle) / at / gain, 1.0, delta=1e-12)
                    self.assertAlmostEqual((right - left) / (2 * at) / gain, 0.5, delta=1e-12)

    def test_floor_value_and_one_sided_derivatives(self):
        self.check()

    def test_check_rejects_a_split_derivative_at_the_floor(self):
        # torch.maximum gives identical values and halves the derivative at the tie.
        def split(weighted, indices, weights):
            terms = weighted[..., indices] * weights
            total = terms.cumsum(dim=-1)[..., -1]
            return torch.maximum(total, total.new_tensor(FLOOR))

        with patch.object(excitation, "_apply_grouping", split), \
                self.assertRaisesRegex(AssertionError, "not found in"):
            BandFloor("check").check()


if __name__ == "__main__":
    unittest.main()
