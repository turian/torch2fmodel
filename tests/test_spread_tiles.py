"""The single-thread CPU spreading tiles must return the bits of the plain kernel."""
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import excitation as ex

from _bitwise import same_bits


def _pitch(*shape):
    generator = torch.Generator().manual_seed(17)
    return 10 ** (torch.rand(shape, generator=generator, dtype=torch.float64) * 16 - 11)


class SpreadTiles(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.center = ex._excitation_constants("cpu").center

    def both(self, pitch):
        with patch.object(ex, "_spread_tiled", wraps=ex._spread_tiled) as observed:
            tiled = ex._spread(pitch, self.center)
        self.assertEqual(observed.call_count, 1)
        with patch.object(ex, "_use_spread_tiles", return_value=False):
            return tiled, ex._spread(pitch, self.center)

    def test_tiles_keep_every_bit(self):
        for shape in ((16, 109), (17, 1, 109), (3, 16, 2, 109), (100, 109)):
            with self.subTest(shape=shape):
                self.assertTrue(same_bits(*self.both(_pitch(*shape))))

    def test_bit_comparison_detects_a_dropped_source_band(self):
        upper_transfer = ex._upper_transfer

        def planted(upper, tables):
            # Give target 50 the constant entry instead of its nearest upper source.
            transfer = upper_transfer(upper, tables)
            transfer[..., 49, 50] = tables.lower_transfer[49, 50]
            return transfer

        with patch.object(ex, "_upper_transfer", planted):
            self.assertFalse(same_bits(*self.both(_pitch(16, 109))))

    def test_other_calls_stay_on_the_plain_path(self):
        pitch = _pitch(16, 109)
        use = ex._use_spread_tiles
        self.assertTrue(use(pitch, self.center))
        self.assertFalse(use(pitch[:15], self.center))
        self.assertFalse(use(_pitch(16, 2, 109).transpose(0, 1), self.center))
        tracked = pitch.clone().requires_grad_()
        self.assertFalse(use(tracked, self.center))
        with torch.no_grad():
            self.assertTrue(use(tracked, self.center))
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(pitch, torch.ones_like(pitch))
            self.assertFalse(use(dual, self.center))
        torch.set_num_threads(2)
        self.assertFalse(use(pitch, self.center))


if __name__ == "__main__":
    unittest.main()
