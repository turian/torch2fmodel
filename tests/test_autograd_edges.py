"""Autograd and numerical-edge regressions across the individual scoring stages."""
import math
import sys
import unittest

from unittest.mock import patch

import torch
from torch.autograd import forward_ad

from torch2fmodel import adb_b, avg_mod_diff_1b, score_from_features, temporal_spread
from torch2fmodel import detection as detection_mod
from torch2fmodel.detection import mcgill_detection, pool_detection
from torch2fmodel.modulation import ModulationState, _SafePow03, mcgill_modulation
from torch2fmodel.power import mcgill_frame_power
from torch2fmodel.reducers import _WeightedChannelMean, _scale_pow2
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

    def test_safe_pow03_preserves_forward_bits_and_ad_modes(self):
        # Forward must preserve es.pow(0.3) bit-for-bit on non-contiguous frame views
        # (matching batch.py's es.unbind(2) layout) while supporting all AD modes.
        g = torch.Generator().manual_seed(17)
        es_full = torch.rand((2, 4, 16, 2, 109), generator=g, dtype=torch.float64) * 1e4
        es_full[1] = es_full[0]
        instant = es_full[:, :, 0]
        self.assertFalse(instant.is_contiguous())
        out = _SafePow03.apply(instant)
        self.assertTrue(torch.equal(out, instant.pow(0.3)))
        self.assertTrue(torch.equal(out[0], out[1]))

        # Zero entries yield finite zero gradients in reverse, forward_ad, and torch.func.
        x = torch.tensor([0.0, 0.25, 4.0, 5e-324, 1e308], dtype=torch.float64)
        v = torch.tensor([1.0, -0.5, 2.0, 1.0, 1.0], dtype=torch.float64)
        gx_func = torch.func.grad(lambda z: _SafePow03.apply(z).sum())(x)
        self.assertTrue(torch.isfinite(gx_func).all())
        self.assertEqual(gx_func[0].item(), 0.0)
        primal, tangent = torch.func.jvp(_SafePow03.apply, (x,), (v,))
        self.assertTrue(torch.equal(primal, x.pow(0.3)))
        self.assertTrue(torch.isfinite(tangent).all())
        self.assertEqual(tangent[0].item(), 0.0)
        with forward_ad.dual_level():
            p_fad, t_fad = forward_ad.unpack_dual(_SafePow03.apply(forward_ad.make_dual(x, v)))
        self.assertTrue(torch.equal(p_fad, primal))
        self.assertTrue(torch.equal(t_fad, tangent))

        # Second-order checks on strictly positive operands.
        pos = torch.tensor([0.5, 1.7, 3.2], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(_SafePow03.apply, (pos,), check_forward_ad=True, check_backward_ad=True))
        self.assertTrue(torch.autograd.gradgradcheck(_SafePow03.apply, (pos,)))
        hess = torch.func.hessian(lambda z: _SafePow03.apply(z).sum())(pos.detach())
        hess_ref = torch.func.hessian(lambda z: z.pow(0.3).sum())(pos.detach())
        torch.testing.assert_close(hess, hess_ref, rtol=1e-13, atol=0.0)
        vm = torch.func.vmap(_SafePow03.apply)(torch.stack([pos.detach(), pos.detach() * 2]))
        torch.testing.assert_close(vm, torch.stack([pos.detach().pow(0.3), (pos.detach() * 2).pow(0.3)]), rtol=0, atol=0)

    def test_safe_pow03_small_normal_double_backward_and_hessian(self):
        # https://github.com/turian/torch2fmodel/issues/406
        # Planted-mistake negative control: differentiating 0.3 * out / safe_es via
        # DivBackward0 yields (+inf) - (+inf) = NaN at es = 1e-200 for both zero
        # and unit grad_out.
        x_ctrl = torch.tensor([1e-200], dtype=torch.float64, requires_grad=True)
        out_ctrl = x_ctrl.pow(0.3)
        g_zero_ctrl = torch.where(x_ctrl > 0, torch.zeros_like(out_ctrl) * (0.3 * out_ctrl / x_ctrl), 0.0)
        (h_zero_ctrl,) = torch.autograd.grad(g_zero_ctrl, (x_ctrl,), retain_graph=True)
        self.assertTrue(torch.isnan(h_zero_ctrl).all())
        g_one_ctrl = torch.where(x_ctrl > 0, torch.ones_like(out_ctrl) * (0.3 * out_ctrl / x_ctrl), 0.0)
        (h_one_ctrl,) = torch.autograd.grad(g_one_ctrl, (x_ctrl,))
        self.assertTrue(torch.isnan(h_one_ctrl).all())

        # Witness A: mcgill_modulation on identical small-positive streams has exact zero HVP.
        for val in (1e-200, 1e-300, 5e-324):
            with self.subTest(witness="A", es=val):
                es = torch.full((2, 1, 109), val, dtype=torch.float64, requires_grad=True)
                frame = mcgill_modulation(es)
                self.assertEqual(frame.modulation.item(), 0.0)
                (g,) = torch.autograd.grad(frame.modulation.sum(), (es,), create_graph=True)
                self.assertTrue(torch.isfinite(g).all() and g.abs().max().item() == 0.0)
                (h,) = torch.autograd.grad(g.sum(), (es,))
                self.assertTrue(torch.isfinite(h).all())
                self.assertEqual(h.abs().max().item(), 0.0)
                self.assertTrue(torch.equal(h, torch.zeros_like(h)))

        # Witness B: direct _SafePow03.apply at x = 1e-200, 1e-300, and 5e-324.
        for val in (1e-200, 1e-300):
            with self.subTest(witness="B", x=val):
                x = torch.tensor([val], dtype=torch.float64, requires_grad=True)
                y = _SafePow03.apply(x)
                self.assertTrue(torch.equal(y.detach(), x.detach().pow(0.3)))

                (gx0,) = torch.autograd.grad(y, (x,), grad_outputs=torch.zeros_like(y), create_graph=True)
                (hx0,) = torch.autograd.grad(gx0, (x,), retain_graph=True)
                self.assertEqual(gx0.item(), 0.0)
                self.assertEqual(hx0.item(), 0.0)
                self.assertEqual(hx0.item().hex(), "0x0.0p+0")

                (gx1,) = torch.autograd.grad(y, (x,), grad_outputs=torch.ones_like(y), create_graph=True)
                (hx1,) = torch.autograd.grad(gx1, (x,), retain_graph=True)
                self.assertTrue(torch.isfinite(gx1).all())
                self.assertEqual(hx1.item(), -math.inf)

                (gxm1,) = torch.autograd.grad(y, (x,), grad_outputs=-torch.ones_like(y), create_graph=True)
                (hxm1,) = torch.autograd.grad(gxm1, (x,))
                self.assertEqual(hxm1.item(), math.inf)

        # Scaled cotangent where true 2nd derivative is finite (-0.21 * 1e-100 * (1e-200)^(-1.7) = -2.1e239).
        x_sc = torch.tensor([1e-200], dtype=torch.float64, requires_grad=True)
        y_sc = _SafePow03.apply(x_sc)
        go_sc = torch.tensor([1e-100], dtype=torch.float64, requires_grad=True)
        (gx_sc,) = torch.autograd.grad(y_sc, (x_sc,), grad_outputs=go_sc, create_graph=True)
        hx_sc, hgo_sc = torch.autograd.grad(gx_sc, (x_sc, go_sc))
        self.assertTrue(torch.isfinite(hx_sc).all() and torch.isfinite(hgo_sc).all())
        torch.testing.assert_close(hx_sc, torch.tensor([-2.1e239], dtype=torch.float64), rtol=1e-12, atol=0.0)
        torch.testing.assert_close(hgo_sc, torch.tensor([3e139], dtype=torch.float64), rtol=1e-12, atol=0.0)

        # Forward-over-reverse (torch.func.hessian), reverse-over-forward, and forward-over-forward.
        x_f = torch.tensor([1e-200], dtype=torch.float64)
        hess_small = torch.func.hessian(lambda z: _SafePow03.apply(z).sum())(x_f)
        self.assertEqual(hess_small.item(), -math.inf)
        hess_zero_scale = torch.func.hessian(lambda z: (_SafePow03.apply(z) * 0.0).sum())(x_f)
        self.assertEqual(hess_zero_scale.item(), 0.0)
        # Reverse-over-forward (jacrev of jvp) at x = 1e-200 with zero and unit tangents.
        v_zero = torch.zeros_like(x_f)
        v_one = torch.ones_like(x_f)
        rof_zero = torch.func.jacrev(lambda z: torch.func.jvp(_SafePow03.apply, (z,), (v_zero,))[1])(x_f)
        rof_one = torch.func.jacrev(lambda z: torch.func.jvp(_SafePow03.apply, (z,), (v_one,))[1])(x_f)
        self.assertEqual(rof_zero.item(), 0.0)
        self.assertEqual(rof_one.item(), -math.inf)
        # Forward-over-forward (jvp of jvp) on normal positive inputs matches closed form.
        pos = torch.tensor([0.5, 1.7, 3.2], dtype=torch.float64)
        v1 = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64)
        v2 = torch.tensor([-0.5, 0.2, 0.8], dtype=torch.float64)
        _, fof = torch.func.jvp(lambda z: torch.func.jvp(_SafePow03.apply, (z,), (v1,))[1], (pos,), (v2,))
        expected_fof = -0.21 * pos.pow(-1.7) * v1 * v2
        torch.testing.assert_close(fof, expected_fof, rtol=1e-13, atol=0.0)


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
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24),
                (m, w),
                check_forward_ad=True,
                check_backward_ad=True,
            )
        )
        self.assertTrue(torch.autograd.gradgradcheck(lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24), (m, w)))
        # Also exercise positive shift_w (amax(w) < 1) in second-order gradgradcheck.
        w_small = (w.detach() * 0.125).requires_grad_()
        self.assertTrue(torch.autograd.gradgradcheck(lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24), (m, w_small)))

    def test_avg_mod_diff_1b_subnormal_weight_double_backward_schwarz_and_zero_hvp(self):
        # https://github.com/turian/torch2fmodel/issues/407
        # Planted-mistake negative control: scaling grad_w by 2^shift_w on the outside
        # overflows the double-backward cotangent to +inf when shift_w >= 1024, yielding NaN.
        m_ctrl = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        w_ctrl = torch.tensor([[1e-308, 1e-308]], dtype=torch.float64, requires_grad=True)
        shift_ctrl = torch.tensor([[1024]], dtype=torch.int32)
        w_s_ctrl = _scale_pow2(w_ctrl, shift_ctrl)
        w_tot_ctrl = w_s_ctrl.cumsum(-1)[..., -1:]
        means_ctrl = (m_ctrl * w_s_ctrl).cumsum(-1)[..., -1:] / w_tot_ctrl
        gw_ctrl = _scale_pow2((m_ctrl - means_ctrl) / w_tot_ctrl, shift_ctrl)
        (dgw_dm_ctrl,) = torch.autograd.grad(gw_ctrl[0, 0], (m_ctrl,))
        self.assertTrue(torch.isnan(dgw_dm_ctrl).any())

        # Witness A: finite mixed partials ±2.5e307 satisfy exact Schwarz symmetry.
        m = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1e-308, 1e-308]], dtype=torch.float64, requires_grad=True)
        out = avg_mod_diff_1b(m, w, warmup_frames=24)
        self.assertEqual(out.item().hex(), "0x1.8000000000000p+0")
        gm, gw = torch.autograd.grad(out, (m, w), create_graph=True)
        expected_mixed = torch.tensor([[2.5e307, -2.5e307]], dtype=torch.float64)
        (dgm_dw,) = torch.autograd.grad(gm[0, 0], (w,), retain_graph=True)
        (dgw_dm,) = torch.autograd.grad(gw[0, 0], (m,), retain_graph=True)
        (dgw_dw,) = torch.autograd.grad(gw[0, 0], (w,))
        self.assertTrue(torch.isfinite(dgm_dw).all())
        self.assertTrue(torch.isfinite(dgw_dm).all())
        self.assertTrue(torch.equal(dgm_dw, dgw_dm))
        torch.testing.assert_close(dgw_dm, expected_mixed, rtol=1e-14, atol=0.0)
        self.assertEqual(dgw_dw[0, 0].item(), math.inf)
        self.assertEqual(dgw_dw[0, 1].item(), 0.0)

        # torch.func.hessian (forward-over-reverse) agrees with reverse-over-reverse on Witness A.
        fn = lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24)
        (h_mm, h_mw), (h_wm, h_ww) = torch.func.hessian(fn, argnums=(0, 1))(m.detach(), w.detach())
        self.assertTrue(torch.equal(h_mm, torch.zeros_like(h_mm)))
        self.assertTrue(torch.isfinite(h_mw).all() and torch.isfinite(h_wm).all())
        self.assertTrue(torch.equal(h_mw.reshape(2, 2), h_wm.reshape(2, 2).T))
        torch.testing.assert_close(h_mw[0, 0, 0], expected_mixed[0], rtol=1e-14, atol=0.0)
        self.assertFalse(torch.isnan(h_ww).any())

        # Witness B: constant m with subnormal weights (2-frame, 3-frame, and min-subnormal) -> exact zero HVP.
        for frames, w_val in ((2, 1e-315), (3, 1e-315), (2, 5e-324)):
            with self.subTest(witness="B", frames=frames, w=w_val):
                mc = torch.full((1, frames), 2.5, dtype=torch.float64, requires_grad=True)
                wc = torch.full((1, frames), w_val, dtype=torch.float64, requires_grad=True)
                outc = avg_mod_diff_1b(mc, wc, warmup_frames=24)
                self.assertEqual(outc.item(), 2.5)
                gmc, gwc = torch.autograd.grad(outc, (mc, wc), create_graph=True)
                self.assertEqual(gwc.abs().max().item(), 0.0)
                hmc, hwc = torch.autograd.grad(gmc.sum() + gwc.sum(), (mc, wc))
                self.assertTrue(torch.isfinite(hmc).all() and torch.isfinite(hwc).all())
                self.assertTrue(torch.equal(hmc, torch.zeros_like(hmc)))
                self.assertTrue(torch.equal(hwc, torch.zeros_like(hwc)))
                self.assertEqual(hmc[0, 0].item().hex(), "0x0.0p+0")
                self.assertEqual(hwc[0, 0].item().hex(), "0x0.0p+0")

        # torch.func.hessian on Witness B is finite and identically zero on w-w and m-m blocks.
        mc_f = torch.tensor([[2.5, 2.5]], dtype=torch.float64)
        wc_f = torch.tensor([[1e-315, 1e-315]], dtype=torch.float64)
        (hb_mm, hb_mw), (hb_wm, hb_ww) = torch.func.hessian(fn, argnums=(0, 1))(mc_f, wc_f)
        self.assertTrue(torch.equal(hb_mm, torch.zeros_like(hb_mm)))
        self.assertTrue(torch.equal(hb_ww, torch.zeros_like(hb_ww)))
        self.assertFalse(torch.isnan(hb_mw).any() or torch.isnan(hb_wm).any())

        # Mixed zero/positive weight channel matches exact analytic 2nd partials.
        m_mix = torch.tensor([[1.0, 5.0]], dtype=torch.float64, requires_grad=True)
        w_mix = torch.tensor([[1e-100, 0.0]], dtype=torch.float64, requires_grad=True)
        gm_mix, gw_mix = torch.autograd.grad(fn(m_mix, w_mix), (m_mix, w_mix), create_graph=True)
        (dgw1_dm,) = torch.autograd.grad(gw_mix[0, 1], (m_mix,), retain_graph=True)
        (dgw1_dw,) = torch.autograd.grad(gw_mix[0, 1], (w_mix,))
        torch.testing.assert_close(dgw1_dm, torch.tensor([[-1e100, 1e100]], dtype=torch.float64), rtol=1e-14, atol=0.0)
        torch.testing.assert_close(dgw1_dw, torch.tensor([[-4e200, -8e200]], dtype=torch.float64), rtol=1e-14, atol=0.0)

    def test_avg_mod_diff_1b_func_and_forward_ad(self):
        m = torch.tensor([[1.2, 3.4, 2.1, 0.7], [0.5, 4.2, 1.8, 2.9]], dtype=torch.float64)
        w = torch.tensor([[0.8, 1.5, 2.3, 0.9], [1.1, 0.6, 1.9, 2.4]], dtype=torch.float64)
        vm = torch.tensor([[0.3, -0.7, 0.5, 1.1], [-0.4, 0.2, -0.9, 0.6]], dtype=torch.float64)
        vw = torch.tensor([[-0.2, 0.4, -0.1, 0.8], [0.5, -0.3, 0.7, -0.6]], dtype=torch.float64)
        fn = lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24)

        gm_rev, gw_rev = torch.func.grad(fn, argnums=(0, 1))(m, w)
        _, vjp_fn = torch.func.vjp(fn, m, w)
        gm_vjp, gw_vjp = vjp_fn(torch.tensor(1.0, dtype=torch.float64))
        torch.testing.assert_close(gm_rev, gm_vjp, rtol=0, atol=0)
        torch.testing.assert_close(gw_rev, gw_vjp, rtol=0, atol=0)

        primal_jvp, tangent_jvp = torch.func.jvp(fn, (m, w), (vm, vw))
        expected_tangent = (gm_rev * vm).sum() + (gw_rev * vw).sum()
        torch.testing.assert_close(primal_jvp, fn(m, w), rtol=0, atol=0)
        torch.testing.assert_close(tangent_jvp, expected_tangent, rtol=1e-13, atol=0.0)

        # forward_ad with both inputs dual, x-only dual (dw is None), and w-only dual (dx is None).
        with forward_ad.dual_level():
            dm = forward_ad.make_dual(m, vm)
            dw = forward_ad.make_dual(w, vw)
            _, t_both = forward_ad.unpack_dual(fn(dm, dw))
            _, t_m_only = forward_ad.unpack_dual(fn(dm, w))
            _, t_w_only = forward_ad.unpack_dual(fn(m, dw))
        torch.testing.assert_close(t_both, expected_tangent, rtol=1e-13, atol=0.0)
        torch.testing.assert_close(t_m_only, (gm_rev * vm).sum(), rtol=1e-13, atol=0.0)
        torch.testing.assert_close(t_w_only, (gw_rev * vw).sum(), rtol=1e-13, atol=0.0)

        # jacfwd/jacrev and Hessian agreement.
        jf = torch.func.jacfwd(fn, argnums=(0, 1))(m, w)
        jr = torch.func.jacrev(fn, argnums=(0, 1))(m, w)
        torch.testing.assert_close(jf[0], jr[0], rtol=1e-13, atol=0.0)
        torch.testing.assert_close(jf[1], jr[1], rtol=1e-13, atol=0.0)
        hess_w = torch.func.hessian(lambda y: fn(m, y))(w)
        hess_w_ref = torch.func.hessian(lambda y: ((m * y).sum(-1) / y.sum(-1)).mean())(w)
        torch.testing.assert_close(hess_w, hess_w_ref, rtol=1e-12, atol=1e-14)

        # Direct vmap over _WeightedChannelMean.
        mb = torch.stack([m, m * 1.5])
        wb = torch.stack([w, w * 0.5])
        vmapped = torch.func.vmap(lambda x, y: _WeightedChannelMean.apply(x, y).mean())(mb, wb)
        expected_vmap = torch.stack([fn(mb[0], wb[0]), fn(mb[1], wb[1])])
        torch.testing.assert_close(vmapped, expected_vmap, rtol=0, atol=0)

        # Forward-mode AD on extreme regimes and masked zero-weighted entries.
        m_zero = torch.tensor([[1e-100, 1e308]], dtype=torch.float64)
        w_zero = torch.tensor([[1e-250, 0.0]], dtype=torch.float64)
        _, t_zero = torch.func.jvp(
            fn,
            (m_zero, w_zero),
            (torch.tensor([[1.0, 1.0]], dtype=torch.float64), torch.tensor([[1e-250, 0.0]], dtype=torch.float64)),
        )
        self.assertTrue(torch.isfinite(t_zero).item())
        self.assertEqual(t_zero.item(), 1.0)

        m_sub = torch.tensor([[1.0]], dtype=torch.float64)
        w_sub = torch.tensor([[1e-315]], dtype=torch.float64)
        with forward_ad.dual_level():
            _, t_sub = forward_ad.unpack_dual(
                fn(
                    forward_ad.make_dual(m_sub, torch.ones_like(m_sub)),
                    forward_ad.make_dual(w_sub, torch.ones_like(w_sub)),
                )
            )
        self.assertTrue(torch.isfinite(t_sub).item())
        self.assertEqual(t_sub.item(), 1.0)

        m_uf = torch.tensor([[1e-100, 3e-100]], dtype=torch.float64)
        w_uf = torch.tensor([[1e-250, 1e-250]], dtype=torch.float64)
        _, t_uf = torch.func.jvp(
            fn,
            (m_uf, w_uf),
            (torch.tensor([[1.0, 0.0]], dtype=torch.float64), torch.tensor([[1e-250, 0.0]], dtype=torch.float64)),
        )
        self.assertTrue(torch.isfinite(t_uf).item())
        self.assertAlmostEqual(t_uf.item(), 0.5, places=15)

    def test_adb_b_normal_small_total_has_finite_gradient(self):
        n = 100
        p = torch.ones(n, dtype=torch.float64)
        steps = torch.zeros(n, dtype=torch.float64)
        steps[0] = 3e-308
        steps.requires_grad_()
        out = adb_b(p, steps)
        self.assertTrue(torch.isfinite(out).item())
        expected_value = torch.log10(torch.tensor(3e-308 / n, dtype=torch.float64))
        self.assertTrue(torch.equal(out.detach(), expected_value))
        out.backward()
        expected_grad = 1.0 / (3e-308 * math.log(10.0))
        self.assertTrue(torch.isfinite(steps.grad).all())
        torch.testing.assert_close(
            steps.grad,
            torch.full_like(steps, expected_grad),
            rtol=1e-12,
            atol=0.0,
        )
        # torch.func.grad, torch.func.jvp, and forward_ad agree on the small-total edge.
        base = steps.detach()
        g_func = torch.func.grad(lambda s: adb_b(p, s))(base)
        torch.testing.assert_close(g_func, torch.full_like(base, expected_grad), rtol=1e-12, atol=0.0)
        direction = torch.zeros_like(base)
        direction[0] = 1.0
        primal_jvp, tangent_jvp = torch.func.jvp(lambda s: adb_b(p, s), (base,), (direction,))
        self.assertTrue(torch.equal(primal_jvp, expected_value))
        self.assertTrue(torch.isfinite(tangent_jvp).item())
        self.assertTrue(math.isclose(tangent_jvp.item(), expected_grad, rel_tol=1e-12, abs_tol=0.0))
        with forward_ad.dual_level():
            primal_fad, tangent_fad = forward_ad.unpack_dual(adb_b(p, forward_ad.make_dual(base, direction)))
        self.assertTrue(torch.equal(primal_fad, expected_value))
        self.assertTrue(torch.isfinite(tangent_fad).item())
        self.assertTrue(math.isclose(tangent_fad.item(), expected_grad, rel_tol=1e-12, abs_tol=0.0))

    def test_adb_b_preserves_native_forward_bits(self):
        # Include pairs where total / count is near 1.0 (e.g. 101/100, 1001/1000) so
        # log10(total) - log10(count) suffers multi-ULP cancellation on every IEEE-754 libm.
        discriminating = 0
        for total, count in ((101.0, 100), (1001.0, 1000), (13.0, 2), (17.0, 2), (0.3, 2), (1.7, 2), (7.0, 3)):
            with self.subTest(total=total, count=count):
                p = torch.ones(count, dtype=torch.float64)
                steps = torch.zeros(count, dtype=torch.float64)
                steps[0] = total
                expected = torch.log10(torch.tensor(total / count, dtype=torch.float64))
                naive_sub = torch.log10(torch.tensor(total, dtype=torch.float64)) - math.log10(count)
                if not torch.equal(expected, naive_sub):
                    discriminating += 1
                if count >= 100:
                    self.assertFalse(torch.equal(expected, naive_sub))
                steps_grad = steps.clone().requires_grad_()
                actual = adb_b(p, steps_grad)
                self.assertTrue(torch.equal(actual.detach(), expected))
                actual.backward()
                expected_grad = 1.0 / (total * math.log(10.0))
                torch.testing.assert_close(
                    steps_grad.grad,
                    torch.full_like(steps, expected_grad),
                    rtol=1e-14,
                    atol=0.0,
                )
                direction = torch.arange(1, count + 1, dtype=torch.float64)
                with forward_ad.dual_level():
                    primal, tangent = forward_ad.unpack_dual(adb_b(p, forward_ad.make_dual(steps, direction)))
                self.assertTrue(torch.equal(primal, expected))
                self.assertAlmostEqual(
                    tangent.item(),
                    direction.sum().item() * expected_grad,
                    delta=1e-13 * max(abs(direction.sum().item() * expected_grad), 1.0),
                )
        self.assertGreaterEqual(discriminating, 2)
        p_ord = torch.ones(3, dtype=torch.float64)
        s_ord = torch.tensor([1.5, 2.5, 3.0], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradgradcheck(lambda s: adb_b(p_ord, s), (s_ord,)))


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

        # Forward-mode AD also returns the exact right derivative at retention == 0.
        with forward_ad.dual_level():
            ret_dual = forward_ad.make_dual(ret.detach(), torch.ones_like(ret))
            _, ret_tangent = forward_ad.unpack_dual(temporal_spread(exc.detach(), prev.detach(), ret_dual).pattern)
        self.assertEqual(ret_tangent.tolist(), [4.0, 0.0, 0.0])

    def test_temporal_spread_interior_tie_preserves_half_subgradient(self):
        # For 0 < retention < 1 where filtered == excitation, torch.maximum splits
        # the subgradient 0.5/0.5 between filtered and excitation, matching main bit for bit.
        exc = torch.tensor([2.0, 4.0, 0.0], dtype=torch.float64, requires_grad=True)
        prev = torch.tensor([2.0, 4.0, 0.0], dtype=torch.float64, requires_grad=True)
        ret = torch.tensor([0.5, 0.25, 0.8], dtype=torch.float64, requires_grad=True)
        out = temporal_spread(exc, prev, ret)
        self.assertEqual(out.pattern.tolist(), [2.0, 4.0, 0.0])
        out.pattern.sum().backward()
        self.assertEqual(exc.grad.tolist(), [0.75, 0.875, 0.6])
        self.assertEqual(prev.grad.tolist(), [0.25, 0.125, 0.4])
        self.assertEqual(ret.grad.tolist(), [0.0, 0.0, 0.0])

        # Verify bitwise agreement with torch.maximum(filtered, excitation).
        exc_ref = exc.detach().clone().requires_grad_()
        prev_ref = prev.detach().clone().requires_grad_()
        ret_ref = ret.detach().clone().requires_grad_()
        filt_ref = ret_ref * prev_ref + (1.0 - ret_ref) * exc_ref
        torch.maximum(filt_ref, exc_ref).sum().backward()
        self.assertTrue(torch.equal(exc.grad, exc_ref.grad))
        self.assertTrue(torch.equal(prev.grad, prev_ref.grad))
        self.assertTrue(torch.equal(ret.grad, ret_ref.grad))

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


class DetectionAutogradEdges(unittest.TestCase):
    def test_detection_negative_roundoff_guard_and_derivative_parity(self):
        # https://github.com/turian/torch2fmodel/issues/401
        # Planted-mistake negative control 1: -1 ULP raw probability (-2^-52)
        # triggers ValueError in pool_detection without the guard.
        tiny_neg = torch.full((1, 109), -math.ldexp(1.0, -52), dtype=torch.float64)
        zeros = torch.zeros((1, 109), dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "Band probabilities must be in"):
            pool_detection(tiny_neg, zeros)

        # Simulated +1 ULP upward roundoff in 0.5**x (matching Verrou random/upward)
        # is guarded to exact 0.0 when exponent_arg >= 0 and finite.
        real_cpu_pow = detection_mod._cpu_pow

        def perturbed_pow(base, exp):
            out = real_cpu_pow(base, exp)
            if not isinstance(base, torch.Tensor) and base == 0.5:
                return torch.where(exp == 0, torch.full_like(out, 1.0 + math.ldexp(1.0, -52)), out)
            return out

        ref = torch.full((1, 109), 100.0, dtype=torch.float64)
        with patch.object(detection_mod, "_cpu_pow", perturbed_pow):
            det = mcgill_detection(ref, ref)
        self.assertTrue(torch.equal(det.probability, zeros))
        self.assertEqual(det.pc.item(), 0.0)

        # Negative control 2: invalid negative exponent_arg must NOT be silently masked.
        def bad_neg_exponent_pow(base, exp):
            if not isinstance(base, torch.Tensor) and base == 0.5:
                return real_cpu_pow(base, exp)
            if isinstance(exp, torch.Tensor):
                return torch.full_like(base, -1.0)
            return real_cpu_pow(base, exp)

        with patch.object(detection_mod, "_cpu_pow", bad_neg_exponent_pow):
            with self.assertRaisesRegex(ValueError, "Band probabilities must be in"):
                mcgill_detection(ref, ref)

        # Negative control 3: a <= 0 clamp (e.g. torch.relu / strict > 0 backward mask,
        # as in newer PyTorch clamp_min) zeroes VJP/HVP where 1 - 0.5**x == 0.0, and
        # -expm1(-x * ln 2) breaks bit-exact McGill parity at tiny positive x, whereas
        # the strict raw_prob < 0 torch.where guard preserves exact forward, ln(2), and -(ln 2)^2.
        for x_val in (0.0, 2.0**-60, 2.0**-55, 2.0**-54):
            with self.subTest(x=x_val):
                x_base = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
                p_base = 1.0 - 0.5**x_base
                g1_base, = torch.autograd.grad(p_base, (x_base,), create_graph=True)
                g2_base, = torch.autograd.grad(g1_base, (x_base,))

                x_relu = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
                p_relu = torch.relu(1.0 - 0.5**x_relu)
                g1_relu, = torch.autograd.grad(p_relu, (x_relu,), create_graph=True)
                g2_relu, = torch.autograd.grad(g1_relu, (x_relu,))
                self.assertEqual(g1_relu.item(), 0.0)
                self.assertEqual(g2_relu.item(), 0.0)

                if x_val > 0.0:
                    p_expm1 = -torch.expm1(-x_base.detach() * math.log(2.0))
                    self.assertFalse(torch.equal(p_expm1, p_base.detach()))

                x_where = torch.tensor(x_val, dtype=torch.float64, requires_grad=True)
                raw = 1.0 - 0.5**x_where
                p_where = torch.where((raw < 0) & (x_where >= 0) & torch.isfinite(x_where), raw.new_zeros(()), raw)
                g1_where, = torch.autograd.grad(p_where, (x_where,), create_graph=True)
                g2_where, = torch.autograd.grad(g1_where, (x_where,))
                self.assertTrue(torch.equal(p_where.detach(), p_base.detach()))
                self.assertTrue(torch.equal(g1_where.detach(), g1_base.detach()))
                self.assertTrue(torch.equal(g2_where, g2_base))

        # End-to-end mcgill_detection forward, VJP, and HVP bit-parity across signed_db regimes.
        base_ref = torch.full((1, 109), 100.0, dtype=torch.float64)
        for delta_db in (0.0, 1e-8, 1e-5, 1e-3, 1e-2, 0.5, 2.0, 10.0, 50.0, -1e-5, -2.0):
            with self.subTest(delta_db=delta_db):
                tst = (base_ref * (10.0 ** (-delta_db / 10.0))).clone().requires_grad_()
                det = mcgill_detection(base_ref, tst)
                self.assertTrue(torch.isfinite(det.probability).all())
                self.assertTrue(((det.probability >= 0) & (det.probability <= 1)).all())
                (g1,) = torch.autograd.grad(det.probability.sum(), (tst,), create_graph=True)
                (g2,) = torch.autograd.grad(g1.sum(), (tst,))
                self.assertTrue(torch.isfinite(g1).all())
                self.assertTrue(torch.isfinite(g2).all())
                # Compare bit-exact against unguarded formula on RNE.
                tst_u = tst.detach().clone().requires_grad_()
                ref_db = 10 * torch.log10(base_ref)
                test_db = 10 * torch.log10(tst_u)
                signed_db = ref_db - test_db
                ref_louder = signed_db > 0
                level = torch.where(ref_louder, 0.3 * ref_db + 0.7 * test_db, test_db)
                pos = level > 0
                lx = torch.where(pos, level, 1.0)
                poly = 0.0550197 + lx * (-0.00102438 + lx * (5.05622e-6 + lx * 9.01033e-11))
                sens = torch.where(pos, 5.95072 * detection_mod._cpu_pow(6.39468 / lx, 1.71332) + (-0.198719) + lx * poly, 1e30)
                p_u = 1 - detection_mod._cpu_pow(0.5, detection_mod._cpu_pow(signed_db / sens, torch.where(ref_louder, 4, 6)))
                (g1_u,) = torch.autograd.grad(p_u.sum(), (tst_u,), create_graph=True)
                (g2_u,) = torch.autograd.grad(g1_u.sum(), (tst_u,))
                self.assertTrue(torch.equal(det.probability.detach(), p_u.detach()))
                self.assertTrue(torch.equal(g1.detach(), g1_u.detach()))
                self.assertTrue(torch.equal(g2, g2_u))


if __name__ == "__main__":
    unittest.main()
