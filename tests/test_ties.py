"""Rounding noise must not choose a subgradient, and ties must not change a score."""
import math
import unittest
from unittest.mock import patch

import torch

from torch2fmodel import batch, detection, modulation, temporal


def _random_positive(n, seed):
    generator = torch.Generator().manual_seed(seed)
    exponent = torch.randint(-1070, 1020, (n,), generator=generator)
    return torch.ldexp(1 + torch.rand(n, dtype=torch.float64, generator=generator), exponent)


def _neighbors(x, steps):
    for _ in range(steps):
        x = torch.nextafter(x, torch.full_like(x, math.inf))
    return x


def _tone_with_changed_start():
    # After its first frame the estimate equals the reference, so the modulation
    # patterns converge until only rounding separates them.
    time = torch.arange(32768, dtype=torch.float64) / 48000
    reference = (0.3 * torch.sin(2 * math.pi * 1000 * time) * 32768).round().to(torch.int16)[None, None]
    estimate = reference.double()
    estimate[..., :1024] *= 0.5
    return reference, estimate


def _gradient_under_rounding(seed):
    """Differentiate the score after moving every power value by at most two rounding units."""
    power, calls, self_check = batch._frame_power, [0], []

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

    reference, estimate = _tone_with_changed_start()
    estimate.requires_grad_()
    with patch.object(batch, "_frame_power", rounded):
        score = batch.score_batch(reference, estimate).raw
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

    def test_rounding_does_not_change_the_gradient(self):
        _, expected = _gradient_under_rounding(None)
        self.assertGreater(expected.abs().max().item(), 1e-5)
        for seed in range(3):
            self.assertEqual(_failed(_gradient_under_rounding(seed)[1], expected), 0)

    def test_the_rounding_check_sees_each_missing_rule(self):
        score, _ = _gradient_under_rounding(None)
        native_abs = lambda difference, scale: difference.abs()  # noqa: E731
        for name, patches in (
            ("all", [patch.object(temporal, "_TIED", 0.0)]),
            ("absolute values", [patch.object(modulation, "_tied_abs", native_abs)]),
        ):
            with self.subTest(name), patches[0]:
                old_score, expected = _gradient_under_rounding(None)
                self.assertTrue(torch.equal(old_score, score))
                self.assertGreater(_failed(_gradient_under_rounding(0)[1], expected), 1000)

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
