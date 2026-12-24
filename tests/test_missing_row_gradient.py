"""A row without retained frames scores NaN, so its derivatives must not read as zero."""

import unittest

import torch

import torch2fmodel as twof
from torch2fmodel.experimental import two_f_model_details_straight_through


def _score(degraded, reference, **kwargs):
    return twof.two_f_model_details(reference=reference, degraded=degraded, **kwargs).score_or_nan


def _pair():
    """One covered row and one silent-reference row, with a sample on the positive rail."""
    t = torch.arange(8192, dtype=torch.float32) / 48_000
    tone = 0.25 * torch.sin(2 * torch.pi * 1000 * t)
    noisy = tone + 0.05 * torch.sin(2 * torch.pi * 3100 * t)
    degraded = torch.stack([noisy, noisy])
    degraded[1, 0] = 1.0
    return torch.stack([tone, torch.zeros_like(tone)]), degraded


class MissingRowGradientTests(unittest.TestCase):
    def assert_bad_row(self, grad):
        self.assertTrue(grad[1].isnan().all())
        self.assertTrue(grad[0].isfinite().all())
        self.assertEqual(grad[0].count_nonzero().item(), 0)

    def test_reverse_mode_marks_only_the_row_that_the_loss_reads(self):
        reference, degraded = _pair()
        for scorer in (twof.two_f_model_details, two_f_model_details_straight_through):
            with self.subTest(scorer=scorer.__name__):
                x = degraded.clone().requires_grad_()
                details = scorer(reference=reference, degraded=x)
                score = details.score_or_nan
                self.assertEqual(score.isnan().tolist(), [False, True])
                bad, = torch.autograd.grad(score[1], x, retain_graph=True)
                self.assert_bad_row(bad)
                total, = torch.autograd.grad(score.sum(), x, retain_graph=True)
                self.assertTrue(total[1].isnan().all())
                # The control: a constant NaN fill, as the property used to be, reads as a zero gradient.
                filled = details.clipped.masked_fill(~details.has_active_reference, float("nan"))
                silent, = torch.autograd.grad(filled[1], x, retain_graph=True)
                self.assertTrue(filled[1].isnan())
                self.assertEqual(silent.count_nonzero().item(), 0)
                expected, = torch.autograd.grad(details.clipped[0], x, retain_graph=True)
                self.assertGreater(expected[0].abs().max().item(), 0)
                self.assertEqual(expected[1].count_nonzero().item(), 0)
                for loss in (score[0], score[details.has_active_reference].sum(), score.nanmean(),
                             torch.where(score.isnan(), 0.0, score).sum()):
                    kept, = torch.autograd.grad(loss, x, retain_graph=True)
                    torch.testing.assert_close(kept, expected, rtol=0, atol=0)

    def test_transforms_and_channels(self):
        reference, degraded = _pair()
        bad = torch.func.grad(lambda x: _score(x, reference)[1])(degraded)
        self.assert_bad_row(bad)
        jacobian = torch.func.jacrev(_score)(degraded, reference)
        self.assert_bad_row(jacobian[1])
        self.assertEqual(jacobian[0, 1].count_nonzero().item(), 0)
        tangent = torch.func.jvp(lambda x: _score(x, reference), (degraded,), (torch.ones_like(degraded),))[1]
        self.assertEqual(tangent.isnan().tolist(), [False, True])
        # Stereo lanes with the channel axis last but one of a moved layout.
        stereo = lambda x: x[:, None].expand(-1, 2, -1).movedim(1, 0)
        x = stereo(degraded).clone().requires_grad_()
        score = _score(x, stereo(reference), channel_dim=0)
        grad, = torch.autograd.grad(score[1], x)
        self.assert_bad_row(grad.movedim(0, 1))

    def test_higher_derivatives_are_nan(self):
        # Too short for a frame, so each row is missing and cheap to differentiate.
        reference = torch.zeros(2, 32, dtype=torch.float64)
        degraded = torch.full((2, 32), 0.25, dtype=torch.float64)
        x = degraded.clone().requires_grad_()
        value = _score(x, reference)[1]
        self.assertTrue(value.isnan())
        for order in range(1, 4):
            value, = torch.autograd.grad(value if order == 1 else value.sum(), x, create_graph=True)
            with self.subTest(order=order):
                self.assertTrue(value[1].isnan().all())
                self.assertEqual(value[0].count_nonzero().item(), 0)

        second = torch.func.hessian(lambda x: _score(x, reference)[1])(degraded)
        self.assertTrue(second[1, :, 1].isnan().all())
        self.assertEqual(second[0].count_nonzero().item(), 0)
        for outer in (torch.func.jacfwd, torch.func.jacrev):
            for inner in (torch.func.jacfwd, torch.func.jacrev):
                with self.subTest(outer=outer.__name__, inner=inner.__name__):
                    second = outer(inner(_score))(degraded, reference)
                    self.assertTrue(second[1, 1, :, 1].isnan().all())


if __name__ == "__main__":
    unittest.main()
