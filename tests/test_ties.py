"""Rounding noise must not choose a subgradient, and ties must not change a score."""
import math
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import batch, detection, modulation, temporal

try:
    from test_stream_tiles import tile_scorer
except ModuleNotFoundError:
    from tests.test_stream_tiles import tile_scorer


def _random_positive(n, seed):
    generator = torch.Generator().manual_seed(seed)
    exponent = torch.randint(-1070, 1020, (n,), generator=generator)
    return torch.ldexp(1 + torch.rand(n, dtype=torch.float64, generator=generator), exponent)


def _neighbors(x, steps):
    for _ in range(steps):
        x = torch.nextafter(x, torch.full_like(x, math.inf))
    return x


def _pcm(*partials, samples=32768):
    time = torch.arange(samples, dtype=torch.float64) / 48000
    wave = sum(amplitude * torch.sin(2 * math.pi * hz * time) for hz, amplitude in partials)
    return (wave * 32768).round().to(torch.int16)[None, None]


def _tone_with_changed_start():
    # After its first frame the estimate equals the reference, so the modulation
    # patterns converge until only rounding separates them.
    reference = _pcm((1000, 0.3))
    estimate = reference.double()
    estimate[..., :1024] *= 0.5
    return reference, estimate


def _repeating_tone():
    # 750 Hz repeats in every frame, so each envelope and its smoothed copy converge.
    reference = _pcm((750, 0.3))
    return reference, reference.double() * 0.5


def _equal_channels():
    reference = _pcm((997.3, 0.2), (1411.7, 0.1), (3203.9, 0.05)).expand(1, 2, -1).clone()
    return reference, reference.double() * 0.8


SIGNALS = _tone_with_changed_start, _repeating_tone, _equal_channels


def _gradient_under_rounding(signal, seed, scorer=batch):
    """Differentiate the score after moving every power value by at most two rounding units."""
    power, calls, self_check = scorer._frame_power, [0], []

    def rounded(frame, window):
        calls[0] += 1
        value = power(frame, window)
        if seed is None:
            return value
        generator = torch.Generator().manual_seed(1000 * seed + calls[0])
        units = torch.randint(-2, 3, value.shape, generator=generator).double()
        moved = value * (1 + units * 2.0**-52)
        self_check.append(not torch.equal(moved, value))
        return moved

    reference, estimate = signal()
    estimate.requires_grad_()
    with patch.object(scorer, "_frame_power", rounded):
        score = scorer.score_batch(reference, estimate).raw
    if seed is not None and not all(self_check):
        raise AssertionError("The rounding noise did not reach the power values")
    gradient, = torch.autograd.grad(score.sum(), estimate)
    return score.detach(), gradient


def _failed(actual, expected):
    return ((actual - expected).abs() > 1e-10 + 1e-6 * expected.abs()).sum().item()


class TieTests(unittest.TestCase):
    def test_values_keep_every_bit(self):
        a = _random_positive(20000, 1)
        zero = torch.zeros(1, dtype=torch.float64)
        for b in (a, _random_positive(20000, 2), _neighbors(a, 1), _neighbors(a, 7), torch.zeros_like(a)):
            for x, y in ((a, b), (b, a), (zero, zero)):
                self.assertTrue(torch.equal(temporal._tied_maximum(x, y), torch.maximum(x, y)))
                self.assertTrue(torch.equal(temporal._tied_abs(x - y, torch.maximum(x, y)), (x - y).abs()))

    def test_derivatives_at_and_away_from_ties(self):
        one = torch.ones(3, dtype=torch.float64)
        a = torch.stack((one[0], _neighbors(one, 4)[0], one[0] + 2.0**-39)).requires_grad_()
        da, = torch.autograd.grad(temporal._tied_maximum(a, one).sum(), a)
        self.assertEqual(da.tolist(), [0.5, 0.5, 1.0])
        da, = torch.autograd.grad(temporal._tied_abs(a - one, one).sum(), a)
        self.assertEqual(da.tolist(), [0.0, 0.0, 1.0])
        tangent = torch.func.jvp(lambda x: temporal._tied_abs(x - one, one), (a.detach(),), (one,))[1]
        self.assertEqual(tangent.tolist(), [0.0, 0.0, 1.0])

    def test_a_small_difference_that_is_not_rounding_keeps_its_derivative(self):
        # Every scale follows the signal, so a quiet band is not mistaken for a tie.
        for level in (1.0, 1e-20, 1e-100):
            ref = torch.tensor([level, level], dtype=torch.float64)
            test = (ref * torch.tensor([1 + 1e-9, 1 + 2.0**-50], dtype=torch.float64)).requires_grad_()
            slope, = torch.autograd.grad(modulation._pattern_difference(test, ref, ref, ref).sum(), test)
            self.assertGreater(slope[0].item(), 0.4)
            self.assertEqual(slope[1].item(), 0.0)

    def test_probabilities_tie_within_a_fraction_of_one(self):
        # A probability is 1 minus a power, so its rounding error does not shrink with it.
        def shares(first, second):
            probability = torch.zeros(2, 109, dtype=torch.float64)
            probability[0, 0], probability[1, 0] = first, second
            probability.requires_grad_()
            pooled = detection.pool_detection(probability, torch.zeros_like(probability))
            return torch.autograd.grad(pooled.pc, probability)[0][:, 0].tolist()

        cut = 2.0**-40
        for base in (0.0, 1e-20, 2.0**-20, 0.5):
            with self.subTest(base):
                close, apart = shares(base + cut / 2, base), shares(base + 2 * cut, base)
                self.assertAlmostEqual(close[0], 0.5, delta=1e-9)
                self.assertAlmostEqual(close[1], 0.5, delta=1e-9)
                self.assertAlmostEqual(apart[0], 1.0, delta=1e-9)
                self.assertEqual(apart[1], 0.0)

    def test_rounding_does_not_change_the_gradient(self):
        for signal in SIGNALS:
            for scorer in (batch, tile_scorer()):
                with self.subTest(signal.__name__, scorer=scorer.__name__):
                    _, expected = _gradient_under_rounding(signal, None, scorer)
                    self.assertGreater(expected.abs().max().item(), 1e-5)
                    for seed in range(2):
                        moved = _gradient_under_rounding(signal, seed, scorer)[1]
                        self.assertEqual(_failed(moved, expected), 0)

    def test_the_rounding_check_sees_each_missing_rule(self):
        def native_abs(difference, scale):
            return difference.abs()

        def native_maximum(a, b, scale=None):
            return torch.maximum(a, b)

        def native_pattern(test, ref, *averages):
            return (test - ref).abs() / (1 + ref)

        tone, repeating, stereo = SIGNALS
        tiles = tile_scorer()
        for name, signal, scorer, module, attribute, native in (
            ("pattern difference", tone, batch, modulation, "_pattern_difference", native_pattern),
            ("envelope change", repeating, batch, modulation, "_tied_abs", native_abs),
            ("temporal maximum", repeating, batch, temporal, "_tied_maximum", native_maximum),
            ("envelope change in tiles", repeating, tiles, tiles, "_tied_abs", native_abs),
            ("temporal maximum in tiles", repeating, tiles, tiles, "_tied_maximum", native_maximum),
            ("channel maximum", stereo, batch, detection, "_tied_maximum", native_maximum),
        ):
            with self.subTest(name):
                score, _ = _gradient_under_rounding(signal, None, scorer)
                with patch.object(module, attribute, native):
                    old_score, expected = _gradient_under_rounding(signal, None, scorer)
                    self.assertTrue(torch.equal(old_score, score))
                    self.assertGreater(_failed(_gradient_under_rounding(signal, 0, scorer)[1], expected), 1000)

    def test_tied_levels_have_no_sign_and_no_effect(self):
        # Cover every level that 16-bit audio can reach, and each side of the tie.
        reference = torch.logspace(-12, 14, 109 * 400, dtype=torch.float64).view(400, 1, 109)
        for steps in (1, 4, 4000):
            for r, t in ((reference, _neighbors(reference, min(steps, 4)) if steps < 5
                          else reference * (1 + steps * 2.0**-52)),
                         (_neighbors(reference, min(steps, 4)), reference)):
                tied = detection._detection(r, t)
                with patch.object(detection, "_TIED", 0.0):
                    native = detection._detection(r, t)
                self.assertGreater(native.signed_db.count_nonzero().item(), 0)
                self.assertEqual(tied.signed_db.count_nonzero().item(), 0)
                for field in ("probability", "steps", "pc", "qc"):
                    self.assertTrue(torch.equal(getattr(tied, field), getattr(native, field)), field)
                    self.assertEqual(getattr(tied, field).count_nonzero().item(), 0)
        # A difference that arithmetic resolves keeps its sign.
        self.assertTrue((detection._detection(reference * (1 + 1e-9), reference).signed_db > 0).all())


if __name__ == "__main__":
    unittest.main()
