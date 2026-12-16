"""Autograd and numerical-edge regressions across the individual scoring stages."""
import math
import sys
import unittest

import torch

from torch2fmodel import adb_b, avg_mod_diff_1b, score_from_features, temporal_spread
from torch2fmodel.modulation import ModulationState, mcgill_modulation
from torch2fmodel.power import mcgill_frame_power
from torch2fmodel.temporal import mcgill_retention


class ModulationAutogradEdges(unittest.TestCase):
    def test_zero_excitation_identical_streams_has_finite_zero_gradient(self):
        es = torch.zeros((2, 1, 109), dtype=torch.float64, requires_grad=True)
        with torch.autograd.detect_anomaly(True):
            frame = mcgill_modulation(es)
            loss = frame.modulation.sum() + frame.weight.sum() + frame.pattern.sum()
            loss.backward()
        self.assertEqual(frame.modulation.tolist(), [0.0])
        self.assertEqual(frame.weight.tolist(), [0.0])
        self.assertTrue((frame.pattern == 0).all())
        self.assertTrue((frame.state.compressed == 0).all())
        self.assertTrue(torch.isfinite(es.grad).all())
        self.assertEqual(es.grad.count_nonzero().item(), 0)

    def test_zero_excitation_asymmetric_streams_has_finite_gradient(self):
        base = torch.zeros((2, 1, 109), dtype=torch.float64)
        base[0] = 1.0
        es = base.clone().requires_grad_()
        with torch.autograd.detect_anomaly(True):
            frame = mcgill_modulation(es)
            frame.modulation.sum().backward()
        self.assertTrue(torch.isfinite(frame.modulation).all())
        self.assertTrue(torch.isfinite(es.grad).all())
        self.assertEqual(es.grad[1].count_nonzero().item(), 0)
        # Positive stream derivative matches centered finite difference.
        h = 1e-6
        direction = torch.zeros_like(base)
        direction[0, 0, 10] = 1.0
        with torch.no_grad():
            plus = mcgill_modulation(base + h * direction).modulation.sum().item()
            minus = mcgill_modulation(base - h * direction).modulation.sum().item()
        self.assertAlmostEqual(es.grad[0, 0, 10].item(), (plus - minus) / (2 * h), places=6)

        # Also check pattern and weight backward cleanly at es == 0.
        es2 = base.clone().requires_grad_()
        with torch.autograd.detect_anomaly(True):
            frame2 = mcgill_modulation(es2)
            (frame2.pattern.sum() + frame2.weight.sum()).backward()
        self.assertTrue(torch.isfinite(es2.grad).all())
        self.assertEqual(es2.grad[1].count_nonzero().item(), 0)

    def test_large_finite_modulation_state_overflow_raises(self):
        es = torch.ones((2, 1, 109), dtype=torch.float64)
        for value in (2e307, 1e308):
            big = torch.full_like(es, value)
            with self.subTest(case="all_large", value=value), self.assertRaisesRegex(ValueError, "float64"):
                mcgill_modulation(es, ModulationState(big, big, big))
        # average / 0.3 overflows to +inf even when average itself stays finite.
        zero = torch.zeros_like(es)
        one = torch.ones_like(es)
        huge_avg = torch.full_like(es, 1e308)
        with self.subTest(case="average_div_0p3"), self.assertRaisesRegex(ValueError, "float64"):
            mcgill_modulation(es, ModulationState(zero, one, huge_avg))
        # Pattern entries are finite, but summing 109 bands overflows modulation.
        huge_change = torch.zeros_like(es)
        huge_change[1] = 1e307
        with self.subTest(case="modulation_cumsum"), self.assertRaisesRegex(ValueError, "float64"):
            mcgill_modulation(zero, ModulationState(zero, huge_change, zero))


class ReducerAutogradEdges(unittest.TestCase):
    def test_avg_mod_diff_1b_cancellation_small_weights(self):
        m = torch.tensor([[1e150, 1e150 + 1e140]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1e-160, 1e-160]], dtype=torch.float64, requires_grad=True)
        out = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertEqual(out.item(), 1e150 + 0.5e140)
        out.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())
        torch.testing.assert_close(m.grad, torch.tensor([[0.5, 0.5]], dtype=torch.float64), rtol=1e-15, atol=0.0)
        # Use the exact float64 separation m[0, 1] - m[0, 0] (~1e140 up to ulp(1e150)).
        diff = (m[0, 1] - m[0, 0]).detach().item()
        expected_w_grad = torch.tensor([[-diff / 4e-160, diff / 4e-160]], dtype=torch.float64)
        torch.testing.assert_close(w.grad, expected_w_grad, rtol=1e-15, atol=0.0)

    def test_avg_mod_diff_1b_product_underflow(self):
        m = torch.tensor([[1e-100]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1e-250]], dtype=torch.float64, requires_grad=True)
        out = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertTrue(math.isclose(out.item(), 1e-100, rel_tol=1e-15, abs_tol=0.0))
        out.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertEqual(m.grad.tolist(), [[1.0]])
        self.assertEqual(w.grad.tolist(), [[0.0]])

    def test_avg_mod_diff_1b_subnormal_weight(self):
        m = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1e-315]], dtype=torch.float64, requires_grad=True)
        out = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertEqual(out.item(), 1.0)
        out.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertEqual(m.grad.tolist(), [[1.0]])
        self.assertEqual(w.grad.tolist(), [[0.0]])

    def test_avg_mod_diff_1b_mixed_channel_scales(self):
        # Channel 0 underflows unscaled m * w; channel 1 is normal.
        m = torch.tensor([[1e-100, 3e-100], [2.0, 4.0]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1e-250, 1e-250], [1.0, 3.0]], dtype=torch.float64, requires_grad=True)
        out = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertEqual(out.item(), (2e-100 + 3.5) / 2.0)
        out.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())
        torch.testing.assert_close(m.grad, torch.tensor([[0.25, 0.25], [0.125, 0.375]], dtype=torch.float64))
        torch.testing.assert_close(
            w.grad[0],
            torch.tensor([-2.5e149, 2.5e149], dtype=torch.float64),
            rtol=1e-12,
            atol=0.0,
        )
        torch.testing.assert_close(w.grad[1], torch.tensor([-0.1875, 0.0625], dtype=torch.float64))

        # A tiny subnormal term dominated by a normal term stays on the unscaled path.
        m_dom = torch.tensor([[1e-310, 1e300]], dtype=torch.float64)
        w_dom = torch.tensor([[0.5, 1e-315]], dtype=torch.float64)
        self.assertEqual(avg_mod_diff_1b(m_dom, w_dom, warmup_frames=24).item(), (1e300 * 1e-315) / 0.5)

        # A zero-weighted huge entry must not overflow into inf * 0 = NaN during rescaling.
        m_zero = torch.tensor([[1e-100, 1e308]], dtype=torch.float64, requires_grad=True)
        w_zero = torch.tensor([[1e-250, 0.0]], dtype=torch.float64, requires_grad=True)
        out_zero = avg_mod_diff_1b(m_zero, w_zero, warmup_frames=24)
        self.assertTrue(math.isclose(out_zero.item(), 1e-100, rel_tol=1e-15, abs_tol=0.0))
        out_zero.backward()
        self.assertEqual(m_zero.grad.tolist(), [[1.0, 0.0]])
        self.assertEqual(w_zero.grad[0, 0].item(), 0.0)

    def test_avg_mod_diff_1b_large_weights_square_overflow(self):
        m = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1e160, 1e160]], dtype=torch.float64, requires_grad=True)
        out = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertEqual(out.item(), 1.5)
        out.backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())
        torch.testing.assert_close(m.grad, torch.tensor([[0.5, 0.5]], dtype=torch.float64), rtol=1e-12, atol=0.0)
        torch.testing.assert_close(
            w.grad,
            torch.tensor([[-2.5e-161, 2.5e-161]], dtype=torch.float64),
            rtol=1e-12,
            atol=0.0,
        )

    def test_avg_mod_diff_1b_gradcheck_and_second_order(self):
        m = torch.tensor([[1.2, 3.4, 2.1, 0.7], [0.5, 4.2, 1.8, 2.9]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[0.8, 1.5, 2.3, 0.9], [1.1, 0.6, 1.9, 2.4]], dtype=torch.float64, requires_grad=True)
        # Forward must remain bit-exact with historical cumsum reduction on normal operands.
        expected = ((m * w).cumsum(1)[:, -1] / w.cumsum(1)[:, -1]).mean()
        actual = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertEqual(actual.item(), expected.item())
        gx, gw = torch.autograd.grad(actual, (m, w), create_graph=True)
        d_gx_dw, = torch.autograd.grad(gx[:, 0].sum(), w, retain_graph=True)
        d_gw_dm, = torch.autograd.grad(gw[:, 0].sum(), m)
        self.assertTrue(torch.isfinite(d_gx_dw).all() and d_gx_dw.abs().max().item() > 0)
        self.assertTrue(torch.isfinite(d_gw_dm).all() and d_gw_dm.abs().max().item() > 0)
        self.assertTrue(torch.autograd.gradcheck(lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24), (m, w)))
        self.assertTrue(torch.autograd.gradgradcheck(lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24), (m, w)))
        # Also exercise positive shift_w (amax(w) < 1) in second-order gradgradcheck.
        w_small = (w.detach() * 0.125).requires_grad_()
        self.assertTrue(torch.autograd.gradgradcheck(lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24), (m, w_small)))

    def test_adb_b_normal_small_total_has_finite_gradient(self):
        n = 100
        p = torch.ones(n, dtype=torch.float64)
        steps = torch.zeros(n, dtype=torch.float64)
        steps[0] = 3e-308
        steps.requires_grad_()
        out = adb_b(p, steps)
        self.assertTrue(torch.isfinite(out).item())
        self.assertAlmostEqual(out.item(), math.log10(3e-308) - math.log10(n), places=12)
        out.backward()
        expected_grad = 1.0 / (3e-308 * math.log(10.0))
        self.assertTrue(torch.isfinite(steps.grad).all())
        torch.testing.assert_close(
            steps.grad,
            torch.full_like(steps, expected_grad),
            rtol=1e-12,
            atol=0.0,
        )


class TemporalEdges(unittest.TestCase):
    def test_temporal_spread_zero_retention_uses_right_derivative(self):
        exc = torch.tensor([1.0, 5.0, 3.0], dtype=torch.float64, requires_grad=True)
        prev = torch.tensor([5.0, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
        ret = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
        out = temporal_spread(exc, prev, ret)
        self.assertEqual(out.pattern.tolist(), [1.0, 5.0, 3.0])
        self.assertEqual(out.filtered.tolist(), [1.0, 5.0, 3.0])
        out.pattern.sum().backward()
        self.assertEqual(ret.grad.tolist(), [4.0, 0.0, 0.0])
        self.assertEqual(exc.grad.tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(prev.grad.tolist(), [0.0, 0.0, 0.0])

        # Verify against one-sided right finite difference into the valid [0, 1) domain.
        h = 1e-8
        with torch.no_grad():
            right = temporal_spread(exc, prev, ret + h).pattern
            fd = (right - out.pattern) / h
        torch.testing.assert_close(ret.grad, fd, rtol=1e-6, atol=1e-9)

    def test_mcgill_retention_validates_inputs_and_tau(self):
        valid_center = torch.tensor([100.0, 1000.0], dtype=torch.float64)
        for bad_center in (0.0, -100.0, math.nan, math.inf, -math.inf):
            with self.subTest(bad_center=bad_center), self.assertRaises(ValueError):
                mcgill_retention(torch.tensor([bad_center], dtype=torch.float64), 0.030)
        for bad_tau in (0.0, -0.01, math.nan, math.inf, -math.inf):
            with self.subTest(bad_tau=bad_tau), self.assertRaises(ValueError):
                mcgill_retention(valid_center, bad_tau)
        for wrong_type_tau in (True, "0.030"):
            with self.subTest(wrong_type_tau=wrong_type_tau), self.assertRaises(TypeError):
                mcgill_retention(valid_center, wrong_type_tau)
        with self.subTest(wrong_dtype="float32"), self.assertRaises(TypeError):
            mcgill_retention(valid_center.float(), 0.030)
        # Positive center_hz and positive tau_100 < 0.008 can still yield tau <= 0.
        for center_val, tau_100 in ((50.0, 0.004), (25.0, 0.004)):
            c = torch.tensor([center_val], dtype=torch.float64, requires_grad=True)
            with self.subTest(center=center_val, tau_100=tau_100), self.assertRaises(ValueError):
                mcgill_retention(c, tau_100)
        # Very small center_hz overflows tau or saturates retention to 1.0.
        for tiny_center in (1e-308, 1e-20):
            with self.subTest(tiny_center=tiny_center), self.assertRaises(ValueError):
                mcgill_retention(torch.tensor([tiny_center], dtype=torch.float64), 0.050)
        # Valid boundary tau_100 == 0.008 remains accepted with finite values in [0, 1).
        c = valid_center.clone().requires_grad_()
        r = mcgill_retention(c, 0.008)
        self.assertTrue(((r >= 0) & (r < 1)).all())
        r.sum().backward()
        self.assertTrue(torch.isfinite(c.grad).all())


class FramePowerEdges(unittest.TestCase):
    def test_mcgill_frame_power_rejects_nonfinite_inputs(self):
        for idx, value in ((0, math.inf), (2047, math.inf), (500, -math.inf), (500, math.nan)):
            frame = torch.zeros(2048, dtype=torch.float64)
            frame[idx] = value
            with self.subTest(idx=idx, value=value), self.assertRaisesRegex(ValueError, "finite"):
                mcgill_frame_power(frame)

    def test_mcgill_frame_power_rejects_overflow(self):
        for value in (1e154, 1e308):
            frame = torch.full((2048,), value, dtype=torch.float64)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "float64"):
                mcgill_frame_power(frame)

    def test_mcgill_frame_power_valid_frame_gradient(self):
        frame = torch.linspace(-1000.0, 1000.0, 2048, dtype=torch.float64, requires_grad=True)
        power = mcgill_frame_power(frame)
        self.assertEqual(power.shape, (1025,))
        self.assertTrue(torch.isfinite(power).all())
        power.sum().backward()
        self.assertTrue(torch.isfinite(frame.grad).all())


class ScoreFromFeaturesEdges(unittest.TestCase):
    def test_score_from_features_rejects_modulation_square_overflow(self):
        zero = torch.tensor(0.0, dtype=torch.float64)
        for value in (5e155, -5e155, 1e160, sys.float_info.max):
            mod = torch.tensor(value, dtype=torch.float64, requires_grad=True)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "overflow"):
                score_from_features(mod, zero)

    def test_score_from_features_large_finite_below_overflow_has_finite_second_order_grad(self):
        zero = torch.tensor(0.0, dtype=torch.float64)
        for value in (1e70, 4.7e155):
            mod = torch.tensor(value, dtype=torch.float64, requires_grad=True)
            result = score_from_features(mod, zero)
            self.assertTrue(torch.isfinite(result.raw).item())
            g1, = torch.autograd.grad(result.raw, mod, create_graph=True)
            g2, = torch.autograd.grad(g1, mod)
            self.assertTrue(torch.isfinite(g1).item())
            self.assertTrue(torch.isfinite(g2).item())


if __name__ == "__main__":
    unittest.main()
