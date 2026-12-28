"""Short CPU probes for the normalized waveform scorer."""
import math
import unittest
from fractions import Fraction
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, reducers, score as score_mod, waveform


class NumericalEdges(unittest.TestCase):
    def test_float32_batch_boundary(self):
        # https://github.com/turian/torch2fmodel/issues/306
        # Two retained frames. Only the second contributes positive steps.
        pcm = torch.zeros(8193, dtype=torch.int16)
        pcm[:1025] = 12000 * (2 * ((torch.arange(1025) // 17) % 2) - 1)
        pcm[2200] = 201
        target = pcm.float() / 32768
        tuned = (target.double() * float.fromhex("0x1.f5ac24e108cd2p-1")).float()
        tuned[2048:3072] = 4000 * (2 * ((torch.arange(1024) // 3) % 2) - 1) / 32768
        tuned[1025] = float.fromhex("-0x1.77883p-20")
        tuned[1027] = float.fromhex("-0x1.e74648p-46")

        # Bracket the tuned input by one float32 step at a high-amplitude sample.
        low, high = tuned.clone(), tuned.clone()
        low[1024] = tuned[1024].nextafter(tuned.new_tensor(-1))
        high[1024] = tuned[1024].nextafter(tuned.new_tensor(1))
        signals = (low, tuned, high)
        scalar_rows = [waveform._precursors(pcm[None], y[None].double() * 32768) for y in signals]
        scalar = [waveform.features(pcm[None], y[None].double() * 32768).adb_b.item() for y in signals]
        scalar_scores = [waveform.score(pcm[None], y[None].double() * 32768).clipped.item() for y in signals]
        self.assertAlmostEqual(abs(scalar[0] - scalar[2]), math.log10(2), delta=1e-9)

        # Observe the probabilities in each public call. Recompute the strict
        # decision and ADBB with the scalar reducer on those same operands.
        precursors = batch._batch_precursors
        observed = []

        def record(*args, **kwargs):
            rows = precursors(*args, **kwargs)
            observed.append(rows)
            return rows

        diagnostic = []
        # First-frame probabilities of the two neighbouring controls, low then high.
        control_pc = tuple(scalar_rows[i].probability[0].item() for i in (0, 2))
        for chunk in (1, 16):
            for order in ((1,), (1, 1), (1, 0, 2), (2, 0, 1)):
                # A failure reports the chunk, row order and control probabilities.
                with self.subTest(chunk=chunk, order=order, control_first_pc=control_pc):
                    observed.clear()
                    preds = torch.stack([signals[i] for i in order])
                    with patch.object(batch, "_batch_precursors", record):
                        scores = twof.two_f_model(preds, target.expand_as(preds), chunk_frames=chunk)
                    self.assertEqual(scores.shape, (len(order),))
                    rows, = observed
                    for j, i in enumerate(order):
                        p, steps = rows.probability[j], rows.steps[j]
                        self.assertEqual(rows.retained_mask[j].tolist(), [True, True])
                        self.assertEqual(steps[0].item(), 0)
                        self.assertGreater(steps[1].item(), 0)
                        self.assertGreater(p[1].item(), 0.5)
                        self.assertTrue(torch.equal(p, scalar_rows[i].probability))
                        self.assertTrue(torch.equal(steps, scalar_rows[i].steps))
                        self.assertEqual((p > 0.5).tolist(), (scalar_rows[i].probability > 0.5).tolist())
                        adb = reducers.adb_b(p, steps)
                        expected = score_mod.score_from_features(torch.zeros_like(adb), adb).raw
                        self.assertTrue(0 < scores[j].item() < 100)
                        self.assertAlmostEqual(scores[j].item(), expected.item(), delta=4e-8)
                        self.assertAlmostEqual(adb.item(), scalar[i], delta=1e-9)
                        self.assertAlmostEqual(scores[j].item(), scalar_scores[i], delta=4e-8)
                        self.assertEqual(scores[j].item(), scalar_scores[i])
                        if i == 1:
                            # Fixed-order grouping and spreading reductions keep this
                            # witness on one consistent side of the strict Pc > 0.5
                            # threshold on tested CPUs; remaining CPU elementwise pow
                            # tail sensitivity in _spread is tracked in #306.
                            self.assertAlmostEqual(p[0].item(), 0.5, delta=1e-12)
                            diagnostic.append((chunk, len(order), j, p[0].item(), scores[j].item()))
        print("float32 boundary (chunk, batch, row, first Pc, score)", diagnostic)

    def test_quiet_prediction_gradient(self):
        # https://github.com/turian/torch2fmodel/issues/309
        rng = torch.Generator().manual_seed(249)
        shape = (1, 26 * 1024 + 317)
        pcm = torch.randint(500, 6001, shape, generator=rng)
        pcm *= 2 * torch.randint(2, shape, generator=rng) - 1
        target = (pcm // 8).double() / 32768
        tiny, active = 2**-40, 2**-16
        gains = target.new_tensor([0, tiny, active, active])
        preds = (gains[:, None] * target).requires_grad_()
        waveforms = torch.cat((preds[:3], preds[3:].detach()))
        precursors = batch._batch_precursors
        observed = []

        def record(*args, **kwargs):
            rows = precursors(*args, **kwargs)
            observed.append(rows)
            return rows

        def branches(rows, row):
            return (rows.retained_mask[row], rows.eligible_mask[row],
                    rows.probability[row] > 0.5, rows.steps[row] > 0)

        with patch.object(batch, "_batch_precursors", record):
            scores = twof.two_f_model(waveforms, target.expand_as(waveforms))
        center, = observed
        scores.sum().backward()
        self.assertTrue(((scores > 0) & (scores < 100)).all())
        self.assertTrue(torch.isfinite(preds.grad).all())
        self.assertEqual(scores[0].item(), scores[1].item())
        self.assertEqual(preds.grad[:2].count_nonzero().item(), 0)

        # Compare the active gain derivative with a centered difference.
        # The detached copy must give the same score and fail that comparison.
        h = 2**-33
        backward = (preds.grad[2] * target).sum().item()
        # Compare three step sizes, to tell roundoff from a wrong derivative. Each
        # endpoint must keep the frame masks and detection decisions of the center.
        slopes = {}
        for step in (h / 2, h, 2 * h):
            nearby = target.new_tensor([active - step, active + step])[:, None] * target
            observed.clear()
            with patch.object(batch, "_batch_precursors", record):
                left, right = twof.two_f_model(nearby, target.expand_as(nearby))
            ends, = observed
            for row in (0, 1):
                for name, end, middle in zip(("retained", "eligible", "detected", "positive steps"),
                                             branches(ends, row), branches(center, 2), strict=True):
                    self.assertTrue(torch.equal(end, middle), f"{name} mask changed at step {step}, end {row}")
            slopes[step] = ((right - left) / (2 * step)).item()
        slope = slopes[h]
        detached = (preds.grad[3] * target).sum().item()
        tolerance = 0.002 * abs(slope)
        self.assertEqual(scores[2].item(), scores[3].item())
        self.assertEqual(detached, 0)
        self.assertNotAlmostEqual(detached, slope, delta=tolerance)
        for step, value in slopes.items():
            self.assertAlmostEqual(backward, value, delta=tolerance, msg=f"step {step}; all slopes {slopes}")
        print("quiet scores, active backward, centered differences", scores.tolist(), backward, slopes)

    def test_huge_modulation_derivatives(self):
        # https://github.com/turian/torch2fmodel/issues/334
        # Beyond 2**64 the term equals 56.1345 / x**2 far below float64 rounding,
        # where x = -0.0282 * m - 0.8628. Its derivatives in m follow exactly.
        def expected(m, order):
            a, k = Fraction(-0.0282), Fraction(56.1345)
            x = a * Fraction(m) - Fraction(0.8628)
            return float(k * (-2 * a / x**3 if order == 1 else 6 * a * a / x**4))

        def term(m):
            return score_mod.score_from_features(m, torch.zeros_like(m)).raw

        values = [1e22, -1e40, 1e60, 1e77, 1e80, 1e100, -1e100, 1e105]
        m = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        first, = torch.autograd.grad(term(m).sum(), m, create_graph=True)
        second, = torch.autograd.grad(first.sum(), m)
        _, forward = torch.func.jvp(term, (m.detach(),), (torch.ones_like(m),))

        def reverse(m):
            return torch.func.grad(lambda x: term(x).sum())(m)

        def tangent(m):
            return torch.func.jvp(term, (m,), (torch.ones_like(m),))[1]

        point = m.detach()
        others = {
            "forward over reverse": torch.func.jvp(reverse, (point,), (torch.ones_like(m),))[1],
            "reverse over forward": torch.func.grad(lambda x: tangent(x).sum())(point),
            "forward over forward": torch.func.jvp(tangent, (point,), (torch.ones_like(m),))[1],
        }
        for got, order in ((first, 1), (forward, 1), (second, 2), *((value, 2) for value in others.values())):
            want = m.new_tensor([expected(v, order) for v in values])
            # Subnormal results keep only a few digits.
            torch.testing.assert_close(got.detach(), want, rtol=1e-12, atol=1e-322)
