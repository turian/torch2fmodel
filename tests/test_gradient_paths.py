"""Gradient isolation and path equivalence across the scalar and batch scorers.

Catalog: https://github.com/turian/torch2fmodel/issues/323.
"""
import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, temporal, waveform
from torch2fmodel.read_plan import mcgill_read_plan

# 26 hops plus a partial one: frames 0-25 are retained for an active
# reference and frames 24 and 25 are eligible for AvgModDiff1B.
SAMPLES = 26 * 1024 + 317
# With identical branch decisions the two paths and every tiling differ only
# by rounding. The worst published difference on matching branches is
# 4.75e-20 at a gradient scale near 1e-4 (docs/performance.md), about 5e-16
# of the scale. Detaching the carried temporal state moves this fixture's
# gradient by about 3e-4 of the scale, so 1e-9 separates the two widely.
RELATIVE = 1e-9


def _fixture():
    g = torch.Generator().manual_seed(323)

    def noise(scale):
        return scale * torch.randn((2, SAMPLES), generator=g, dtype=torch.float64)

    active = noise(3000).round()
    short = active.clone()
    short[:, 12000:] = 0          # retained frames 0-10 only
    short[1] = 0                  # and a silent second channel
    silent = torch.zeros_like(active)
    late = active.clone()
    late[:, :15000] = 0           # preroll of 14 frames
    reference = torch.stack((active, short, silent, late)).short()
    test = reference.double() + torch.stack([noise(1500) for _ in range(4)])
    return reference, test.clamp(-32768, 32767)


def _scale(gradient):
    return gradient.abs().max().item()


def _detached_state(excitation, previous, retention):
    return temporal._temporal_spread(excitation, previous.detach(), retention)


class GradientPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.test = _fixture()
        cls.plans = [mcgill_read_plan(r) for r in cls.reference]
        cls.single = []
        for r, t in zip(cls.reference, cls.test):
            x = t[None].clone().requires_grad_()
            value = batch.score_batch(r[None], x).raw[0]
            cls.single.append((value.detach(), torch.autograd.grad(value, x)[0][0]))

    def test_fixture_reads_unequal_plans(self):
        self.assertEqual([(p.retained.start, p.retained.stop) for p in self.plans],
                         [(0, 26), (0, 11), (0, 0), (14, 26)])
        for i in (0, 1, 3):
            self.assertTrue(0 < self.single[i][0].item() < 100)
            self.assertGreater(_scale(self.single[i][1]), 0)

    def test_batch_jacobian_is_block_diagonal(self):
        x = self.test.clone().requires_grad_()
        with torch.autograd.set_detect_anomaly(True):
            raw = batch.score_batch(self.reference, x, chunk_frames=3).raw
            for i, (value, expected) in enumerate(self.single):
                with self.subTest(row=i):
                    gradient, = torch.autograd.grad(raw[i], x, retain_graph=True)
                    self.assertTrue(torch.isfinite(gradient).all())
                    others = torch.cat([gradient[j] for j in range(4) if j != i])
                    # Structural: distinct batch rows share no backward graph edges.
                    self.assertEqual(others.count_nonzero().item(), 0)
                    self.assertAlmostEqual(raw[i].item(), value.item(), delta=4e-8)
                    torch.testing.assert_close(gradient[i], expected, rtol=0,
                                               atol=RELATIVE * _scale(expected))
                    # Structural: samples past the last read and silent references are excluded from the graph.
                    stop = self.plans[i].retained.stop
                    last = (stop - 1) * 1024 + 2048 if stop else 0
                    self.assertEqual(gradient[i][:, last:].count_nonzero().item(), 0)
        self.assertEqual(self.single[2][1].count_nonzero().item(), 0)

    def test_cross_row_check_detects_a_leak(self):
        def leaky(excitation, previous, retention):
            # Couple each row's carried state to the batch mean.
            mixed = previous + 1e-6 * previous.mean(dim=0, keepdim=True)
            return temporal._temporal_spread(excitation, mixed, retention)

        x = self.test[:2].clone().requires_grad_()
        with patch.object(batch, "_temporal_spread", leaky):
            raw = batch.score_batch(self.reference[:2], x).raw
        gradient, = torch.autograd.grad(raw[1], x)
        self.assertGreater(gradient[0].count_nonzero().item(), 0)

    def test_chunk_frames_and_neighbours_preserve_gradients(self):
        # Each tiling once, with a different position, neighbour and length mix.
        # chunk_frames=64 exceeds the 26 frames; 1 and 2 split every boundary.
        for chunk, rows in ((1, (0, 1, 2, 3)), (2, (1,)), (16, (3, 2, 1, 0)), (64, (0, 0))):
            with self.subTest(chunk=chunk, rows=rows):
                x = self.test[list(rows)].clone().requires_grad_()
                raw = batch.score_batch(self.reference[list(rows)], x, chunk_frames=chunk).raw
                raw.sum().backward()
                for j, i in enumerate(rows):
                    value, expected = self.single[i]
                    self.assertAlmostEqual(raw[j].item(), value.item(), delta=4e-8)
                    torch.testing.assert_close(x.grad[j], expected, rtol=0,
                                               atol=RELATIVE * _scale(expected))

    def test_scalar_path_matches_batch_gradient(self):
        for i in (0, 1, 3):
            with self.subTest(row=i):
                value, expected = self.single[i]
                x = self.test[i].clone().requires_grad_()
                raw = waveform.score(self.reference[i], x).raw
                self.assertAlmostEqual(raw.item(), value.item(), delta=4e-8)
                gradient, = torch.autograd.grad(raw, x)
                torch.testing.assert_close(gradient, expected, rtol=0, atol=RELATIVE * _scale(expected))

    def test_path_comparison_detects_a_detached_carried_state(self):
        # Detaching the carried temporal state leaves each path's forward score
        # unchanged and must fail the gradient comparison in both paths.
        i = 0
        value, expected = self.single[i]
        scalar_value = waveform.score(self.reference[i], self.test[i]).raw
        x = self.test[i].clone().requires_grad_()
        with patch.object(waveform, "temporal_spread", _detached_state):
            raw = waveform.score(self.reference[i], x).raw
        scalar, = torch.autograd.grad(raw, x)
        xb = self.test[i:i + 1].clone().requires_grad_()
        with patch.object(batch, "_temporal_spread", _detached_state):
            raw_batch = batch.score_batch(self.reference[i:i + 1], xb).raw[0]
        tiled, = torch.autograd.grad(raw_batch, xb)
        # Structural: .detach() runs identical float64 forward operations on each path.
        self.assertEqual(raw.item(), scalar_value.item())
        self.assertEqual(raw_batch.item(), value.item())
        for gradient in (scalar, tiled[0]):
            self.assertGreater((gradient - expected).abs().max().item(), 1e3 * RELATIVE * _scale(expected))
            with self.assertRaises(AssertionError):
                torch.testing.assert_close(gradient, expected, rtol=0, atol=RELATIVE * _scale(expected))

    def test_normalized_layouts_and_precisions_share_one_gradient(self):
        target = self.reference[:2].double() / 32768
        preds = (self.test[:2] / 32768).float()
        expected = None
        for name, dtype, layout in (("float64", torch.float64, "BCT"), ("float32", torch.float32, "BCT"),
                                    ("float32 channel-first", torch.float32, "CBT")):
            with self.subTest(name):
                p = preds.to(dtype)
                t = target.to(dtype)
                if layout == "CBT":
                    p, t = p.transpose(0, 1).contiguous(), t.transpose(0, 1).contiguous()
                leaf = p.clone().requires_grad_()
                scores = twof.two_f_model(leaf, t, channel_dim=-2 if layout == "BCT" else 0)
                scores.sum().backward()
                gradient = leaf.grad if layout == "BCT" else leaf.grad.transpose(0, 1)
                self.assertEqual((leaf.grad.dtype, leaf.grad.shape, leaf.grad.device),
                                 (dtype, leaf.shape, leaf.device))
                self.assertEqual(scores.shape, (2,))
                if expected is None:
                    expected = (scores.detach(), gradient)
                    self.assertTrue(((scores > 0) & (scores < 100)).all())
                    self.assertGreater(_scale(gradient), 0)
                else:
                    # Structural: float32 inputs promote losslessly to identical
                    # float64 operands and CBT transposes to the same BCT layout
                    # and backward graph.
                    self.assertTrue(torch.equal(scores, expected[0]))
                    self.assertTrue(torch.equal(gradient, expected[1].to(dtype)))


if __name__ == "__main__":
    unittest.main()
