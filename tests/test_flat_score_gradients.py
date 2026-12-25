"""Where the raw score does not depend on the prediction, its zero gradient is the true derivative.

Each case checks the constancy itself, on predictions far apart or on finite
perturbations, and only then the gradient. A nearby case with a nonzero
gradient shows that the check can fail.
"""

from __future__ import annotations

import unittest

import torch
import torch2fmodel as twof
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.score import score_from_features

SCORERS = (twof.two_f_model_details, two_f_model_details_straight_through)


def _zero():
    return torch.zeros((), dtype=torch.float64)


def _noise(samples, seed, scale=0.1):
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(samples, dtype=torch.float64, generator=generator).clamp(-4, 4)


def _raw(degraded, reference, scorer=twof.two_f_model_details):
    return scorer(reference=reference, degraded=degraded).raw


class NoRetainedReferenceFrames(unittest.TestCase):
    """With no retained frames both features are empty reductions, whatever the prediction is."""

    def test_the_score_is_one_constant_and_its_derivatives_are_zero(self):
        expected = score_from_features(_zero(), _zero()).raw
        references = {
            "silent": torch.zeros(4096, dtype=torch.float64),
            "below the boundary gate": torch.full((4096,), 1 / 32768, dtype=torch.float64),
            "shorter than one frame": _noise(1023, 1),
        }
        for name, reference in references.items():
            n = reference.numel()
            for degraded in (reference, _noise(n, 2, 0.25), torch.ones(n, dtype=torch.float64),
                             torch.zeros(n, dtype=torch.float64)):
                for scorer in SCORERS:
                    with self.subTest(reference=name, scorer=scorer.__name__):
                        x = degraded.clone().requires_grad_()
                        details = scorer(reference=reference, degraded=x)
                        self.assertEqual(details.active_frames.item(), 0)
                        self.assertEqual(details.raw.item(), expected.item())
                        self.assertEqual(details.clipped.item(), 100.0)
                        for value in (details.raw, details.clipped):
                            grad, = torch.autograd.grad(value, x, retain_graph=True)
                            self.assertEqual(grad.count_nonzero().item(), 0)

    def test_forward_and_second_order(self):
        reference = torch.zeros(32, dtype=torch.float64)
        degraded = _noise(32, 3)
        tangent = torch.func.jvp(lambda x: _raw(x, reference), (degraded,), (torch.ones(32, dtype=torch.float64),))[1]
        self.assertEqual(tangent.item(), 0.0)
        second = torch.func.hessian(_raw)(degraded, reference)
        self.assertEqual(second.count_nonzero().item(), 0)


class ShortClipWithoutDetection(unittest.TestCase):
    """Under 25,600 samples only ADBB can move the score, and it is flat unless a difference is detected."""

    def setUp(self):
        self.reference = _noise(8192, 4)

    def check_flat(self, degraded, adb):
        expected = score_from_features(_zero(), torch.tensor(adb, dtype=torch.float64))
        self.assertGreater(expected.raw.item(), 100)
        for scorer in SCORERS:
            with self.subTest(scorer=scorer.__name__):
                x = degraded.clone().requires_grad_()
                details = scorer(reference=self.reference, degraded=x)
                self.assertGreater(details.active_frames.item(), 0)
                self.assertEqual(details.avg_mod_diff_1b.item(), 0.0)
                self.assertEqual(details.adb_b.item(), adb)
                self.assertEqual(details.raw.item(), expected.raw.item())
                grad, = torch.autograd.grad(details.raw, x)
                self.assertEqual(grad.count_nonzero().item(), 0)
        # The value is flat, not only its reported derivative.
        for seed in range(5, 8):
            moved = degraded + _noise(8192, seed, 1e-7)
            self.assertEqual(_raw(moved, self.reference).item(), expected.raw.item())
        direction = torch.sign(_noise(8192, 8))
        first = torch.func.jvp(lambda x: _raw(x, self.reference), (degraded,), (direction,))[1]
        self.assertEqual(first.item(), 0.0)
        x = degraded.clone().requires_grad_()
        grad, = torch.autograd.grad(_raw(x, self.reference), x, create_graph=True)
        second, = torch.autograd.grad((grad * direction).sum(), x, materialize_grads=True)
        self.assertEqual(second.count_nonzero().item(), 0)

    def test_nothing_detected(self):
        self.check_flat(self.reference * (1 + 1e-4), 0.0)

    def test_detected_differences_all_under_one_db(self):
        self.check_flat(self.reference * 10 ** (-0.8 / 20), -0.5)

    def test_control_detected_differences_move_the_score(self):
        degraded = self.reference * 10 ** (-3 / 20)
        x = degraded.clone().requires_grad_()
        grad, = torch.autograd.grad(_raw(x, self.reference), x)
        analytic = (grad * degraded).sum().item()
        eps = 1e-6
        numeric = (_raw(degraded * (1 + eps), self.reference)
                   - _raw(degraded * (1 - eps), self.reference)).item() / (2 * eps)
        self.assertGreater(abs(analytic), 1)
        self.assertAlmostEqual(analytic, numeric, delta=1e-3 * abs(numeric))

    def test_one_more_sample_lets_the_modulation_term_move_the_score(self):
        reference = _noise(25600, 9)
        degraded = reference + _noise(25600, 10, 1e-6)
        for samples, moves in ((25599, False), (25600, True)):
            with self.subTest(samples=samples):
                x = degraded[:samples].clone().requires_grad_()
                details = twof.two_f_model_details(reference=reference[:samples], degraded=x)
                self.assertEqual(details.adb_b.item(), 0.0)
                grad, = torch.autograd.grad(details.raw, x)
                self.assertEqual(details.avg_mod_diff_1b.item() > 0, moves)
                self.assertEqual(grad.count_nonzero().item() > 0, moves)


if __name__ == "__main__":
    unittest.main()
