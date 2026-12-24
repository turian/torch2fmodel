"""Autograd and numerical-edge regressions across the individual scoring stages."""
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import sys
import unittest

from unittest.mock import patch

import torch
from torch.autograd import forward_ad

from torch2fmodel.reducers import adb_b, avg_mod_diff_1b
from torch2fmodel.score import score_from_features
from torch2fmodel.temporal import temporal_spread
from torch2fmodel import batch as batch_mod
from torch2fmodel import detection as detection_mod
from torch2fmodel import modulation as modulation_mod
from torch2fmodel import reducers as reducers_mod
from torch2fmodel.detection import mcgill_detection, pool_detection
from torch2fmodel.modulation import ModulationState, _SafePow03, mcgill_modulation
from torch2fmodel.power import mcgill_frame_power
from torch2fmodel.reducers import (
    _SafeLog10Mean,
    _WeightedChannelMean,
    _WeightedChannelMeanBackward,
    _scale_pow2,
    _scale_pow2_safe,
    _scaled_log10_d1,
    _scaled_log10_d2,
)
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

    def test_functional_hvp_small_es_and_subnormal_weights_match_oracles(self):
        # Regression for _scale_pow2_safe derivative w.r.t. zero/saturated inputs
        # exercised by torch.autograd.functional.hvp's double-backward trick.
        def _old_clamped_scale_pow2_safe(x: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                _, ex = torch.frexp(x)
                eff = (ex + exp).clamp(-1100, 1100)
            x_u = _scale_pow2(x, -ex)
            return _scale_pow2(x_u, eff)

        def _pow03_d2_oracle(es_val: float, v_val: float) -> float:
            with localcontext() as ctx:
                ctx.prec = 80
                es_d = Decimal.from_float(es_val)
                v_d = Decimal.from_float(v_val)
                val = Decimal("-0.21") * v_d * (es_d ** Decimal("-1.7"))
            return float(val)

        def _rational_avg_mod_hvp(
            m_t: torch.Tensor, w_t: torch.Tensor, vm_t: torch.Tensor, vw_t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            channels, frames = m_t.shape
            inv_c = Fraction(1, channels)
            out_m = torch.empty_like(m_t)
            out_w = torch.empty_like(w_t)
            for c in range(channels):
                m_row = [Fraction.from_float(float(x)) for x in m_t[c]]
                w_row = [Fraction.from_float(float(x)) for x in w_t[c]]
                vm_row = [Fraction.from_float(float(x)) for x in vm_t[c]]
                vw_row = [Fraction.from_float(float(x)) for x in vw_t[c]]
                w_tot = sum(w_row, Fraction(0))
                mu = sum((m_row[j] * w_row[j] for j in range(frames)), Fraction(0)) / w_tot
                delta = [m_row[j] - mu for j in range(frames)]
                s_vm = sum((vm_row[j] * w_row[j] for j in range(frames)), Fraction(0)) / w_tot
                s_vw = sum(vw_row, Fraction(0))
                d_vw = sum((delta[j] * vw_row[j] for j in range(frames)), Fraction(0))
                for j in range(frames):
                    hm = inv_c * (vw_row[j] - (w_row[j] / w_tot) * s_vw) / w_tot
                    hw = inv_c * ((vm_row[j] - s_vm) / w_tot - (delta[j] * s_vw + d_vw) / (w_tot * w_tot))
                    out_m[c, j] = float(hm)
                    out_w[c, j] = float(hw)
            return out_m, out_w

        # Direct _scale_pow2_safe derivative at zero and saturated primal inputs.
        exp_big = torch.tensor([2050], dtype=torch.int32)
        v_tiny = torch.tensor([1e-310], dtype=torch.float64)
        expected_deriv = torch.tensor([math.ldexp(1e-310, 2050)], dtype=torch.float64)
        for x_val in (0.0, 1e300):
            x_s = torch.tensor([x_val], dtype=torch.float64, requires_grad=True)
            y_s = _scale_pow2_safe(x_s, exp_big)
            (g_s,) = torch.autograd.grad(y_s, (x_s,), grad_outputs=v_tiny)
            torch.testing.assert_close(g_s, expected_deriv, rtol=0.0, atol=0.0)

        # Witnesses 1-3: _SafePow03 functional.hvp at es=1e-200, 1e-250, 1e-300, 1e-308.
        pow03_fn = lambda z: _SafePow03.apply(z).sum()
        for es_val, v_val in ((1e-200, 1e-100), (1e-250, 1e-150), (1e-308, 1e-300)):
            with self.subTest(witness="pow03_finite", es=es_val, v=v_val):
                x = torch.tensor([es_val], dtype=torch.float64)
                v = torch.tensor([v_val], dtype=torch.float64)
                _, hvp = torch.autograd.functional.hvp(pow03_fn, x, v)
                oracle = _pow03_d2_oracle(es_val, v_val)
                self.assertTrue(torch.isfinite(hvp).all())
                torch.testing.assert_close(
                    hvp, torch.tensor([oracle], dtype=torch.float64), rtol=1e-12, atol=0.0
                )
        for es_val, v_val in ((1e-300, 1e-200), (1e-308, 1e-200)):
            with self.subTest(witness="pow03_overflow", es=es_val, v=v_val):
                x = torch.tensor([es_val], dtype=torch.float64)
                v = torch.tensor([v_val], dtype=torch.float64)
                _, hvp = torch.autograd.functional.hvp(pow03_fn, x, v)
                self.assertEqual(hvp.item(), -math.inf)

        # Witness 4: avg_mod_diff_1b at weights ~1e-308 (2x6) and subnormal ~1e-315 vs exact rational oracle.
        gen = torch.Generator().manual_seed(408)
        m_rand = 0.5 + 3.0 * torch.rand((2, 6), generator=gen, dtype=torch.float64)
        w_308 = (1.0 + 4.0 * torch.rand((2, 6), generator=gen, dtype=torch.float64)) * 1e-308
        vm_rand = torch.randn((2, 6), generator=gen, dtype=torch.float64)
        vw_308 = torch.randn((2, 6), generator=gen, dtype=torch.float64) * 1e-309
        avg_fn = lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24)
        _, (hvp_m, hvp_w) = torch.autograd.functional.hvp(avg_fn, (m_rand, w_308), (vm_rand, vw_308))
        ora_m, ora_w = _rational_avg_mod_hvp(m_rand, w_308, vm_rand, vw_308)
        torch.testing.assert_close(hvp_m, ora_m, rtol=1e-13, atol=0.0)
        torch.testing.assert_close(hvp_w, ora_w, rtol=1e-13, atol=0.0)

        m_sub = (0.5 + 3.0 * torch.rand((2, 6), generator=gen, dtype=torch.float64)) * 1e-10
        w_sub = (1.0 + 4.0 * torch.rand((2, 6), generator=gen, dtype=torch.float64)) * 1e-315
        vm_sub = torch.randn((2, 6), generator=gen, dtype=torch.float64) * 1e-15
        vw_sub = torch.randn((2, 6), generator=gen, dtype=torch.float64) * 1e-318
        _, (hvp_ms, hvp_ws) = torch.autograd.functional.hvp(avg_fn, (m_sub, w_sub), (vm_sub, vw_sub))
        ora_ms, ora_ws = _rational_avg_mod_hvp(m_sub, w_sub, vm_sub, vw_sub)
        torch.testing.assert_close(hvp_ms, ora_ms, rtol=1e-13, atol=0.0)
        torch.testing.assert_close(hvp_ws, ora_ws, rtol=1e-13, atol=0.0)

        # Constant m with subnormal weights has exact zero functional.hvp even for unit tangents.
        m_const = torch.full((1, 2), 2.5, dtype=torch.float64)
        w_const = torch.full((1, 2), 1e-315, dtype=torch.float64)
        _, (hc_m, hc_w) = torch.autograd.functional.hvp(
            avg_fn, (m_const, w_const), (torch.ones_like(m_const), torch.ones_like(w_const))
        )
        self.assertTrue(torch.equal(hc_m, torch.zeros_like(hc_m)))
        self.assertTrue(torch.equal(hc_w, torch.zeros_like(hc_w)))

        # Witness 5: mcgill_modulation with es in [1e-280, 1e-190] vs central-difference oracle.
        exps = torch.linspace(-280.0, -190.0, 2 * 1 * 109, dtype=torch.float64).reshape(2, 1, 109)
        es_mod = torch.pow(10.0, exps)
        v_mod = es_mod * (0.25 + 0.5 * torch.rand((2, 1, 109), generator=gen, dtype=torch.float64))
        mod_fn = lambda z: mcgill_modulation(z).modulation.sum()
        _, hvp_mod = torch.autograd.functional.hvp(mod_fn, es_mod, v_mod)
        h_step = 1e-6
        g_plus = torch.func.grad(mod_fn)(es_mod + h_step * v_mod)
        g_minus = torch.func.grad(mod_fn)(es_mod - h_step * v_mod)
        cd_mod = (g_plus - g_minus) / (2.0 * h_step)
        self.assertTrue(torch.isfinite(hvp_mod).all())
        torch.testing.assert_close(hvp_mod, cd_mod, rtol=1e-7, atol=0.0)

        # Identical small streams under functional.hvp return exact zero (no (+inf)*0=NaN).
        es_id = torch.full((2, 1, 109), 1e-200, dtype=torch.float64)
        _, hvp_id = torch.autograd.functional.hvp(mod_fn, es_id, torch.ones_like(es_id))
        self.assertTrue(torch.equal(hvp_id, torch.zeros_like(hvp_id)))

        # Planted negative control: reverting _scale_pow2_safe to the +/-1100 clamp
        # breaks functional.hvp across all five witness regimes (and reverting the
        # normalized VJP adjoint reproduces the avg_mod_diff_1b regression).
        def _direct_vjp(gg_x, gg_w, grad_out, x, w, shift_w, need_g, need_x, need_w):
            return reducers_mod._weighted_mean_bwd_vjp(
                grad_out, x, w, shift_w, gg_x, gg_w, need_g, need_x, need_w
            )

        with (
            patch.object(reducers_mod, "_scale_pow2_safe", _old_clamped_scale_pow2_safe),
            patch.object(modulation_mod, "_scale_pow2_safe", _old_clamped_scale_pow2_safe),
            patch.object(reducers_mod._WeightedChannelMeanVjp, "apply", staticmethod(_direct_vjp)),
        ):
            _, bad_200 = torch.autograd.functional.hvp(
                pow03_fn,
                torch.tensor([1e-200], dtype=torch.float64),
                torch.tensor([1e-100], dtype=torch.float64),
            )
            ora_200 = _pow03_d2_oracle(1e-200, 1e-100)
            self.assertGreater(abs(bad_200.item() - ora_200) / abs(ora_200), 0.99)

            _, bad_250 = torch.autograd.functional.hvp(
                pow03_fn,
                torch.tensor([1e-250], dtype=torch.float64),
                torch.tensor([1e-150], dtype=torch.float64),
            )
            ora_250 = _pow03_d2_oracle(1e-250, 1e-150)
            self.assertGreater(abs(bad_250.item() - ora_250) / abs(ora_250), 0.99)

            _, bad_300 = torch.autograd.functional.hvp(
                pow03_fn,
                torch.tensor([1e-300], dtype=torch.float64),
                torch.tensor([1e-200], dtype=torch.float64),
            )
            self.assertTrue(torch.isfinite(bad_300).all())

            _, (_, bad_w) = torch.autograd.functional.hvp(avg_fn, (m_rand, w_308), (vm_rand, vw_308))
            rel_err_w = ((bad_w - ora_w).abs() / ora_w.abs()).max().item()
            self.assertGreater(rel_err_w, 1e-3)

            _, bad_mod = torch.autograd.functional.hvp(mod_fn, es_mod, v_mod)
            rel_err_mod = ((bad_mod - cd_mod).abs() / cd_mod.abs()).max().item()
            self.assertGreater(rel_err_mod, 0.99)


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

        # When only w requires grad, _WeightedChannelMean.backward skips grad_x
        # while still supporting first-order, Hessian, vmap(hessian), and functional.hvp.
        m_no_grad = m.detach()
        w_only = w.detach().clone().requires_grad_()
        out_w = avg_mod_diff_1b(m_no_grad, w_only, warmup_frames=24)
        (gw_only,) = torch.autograd.grad(out_w, (w_only,), create_graph=True)
        torch.testing.assert_close(gw_only, gw.detach(), rtol=0.0, atol=0.0)
        h_ww_only = torch.func.hessian(lambda y: fn(m_no_grad, y))(w.detach())
        torch.testing.assert_close(h_ww_only, h_ww, rtol=0.0, atol=0.0)
        # Verify need_x=False returns None for grad_x directly.
        gx_skip, gw_skip = _WeightedChannelMeanBackward.apply(
            torch.ones((1,), dtype=torch.float64),
            m_no_grad,
            w.detach(),
            torch.tensor([[1024]], dtype=torch.int32),
            False,
        )
        self.assertIsNone(gx_skip)
        torch.testing.assert_close(gw_skip, gw.detach(), rtol=0.0, atol=0.0)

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

    def test_avg_mod_diff_1b_subnormal_constant_modulation_and_jvp_cancellation(self):
        # https://github.com/turian/torch2fmodel/issues/479
        # These witnesses exercise supplied-operand inputs to avg_mod_diff_1b directly
        # (distinct from waveform reachability through the full McGill front end).
        fn = lambda x, y: avg_mod_diff_1b(x, y, warmup_frames=24)
        ulp0 = math.ulp(0.0)

        def _rational_oracle(
            m_t: torch.Tensor,
            w_t: torch.Tensor,
            vm_t: torch.Tensor,
            vw_t: torch.Tensor,
        ) -> tuple[float, torch.Tensor, torch.Tensor, float, torch.Tensor, torch.Tensor]:
            channels, frames = m_t.shape
            inv_c = Fraction(1, channels)
            out_mu = Fraction(0)
            out_jvp = Fraction(0)
            gm = torch.empty_like(m_t)
            gw = torch.empty_like(w_t)
            hm = torch.empty_like(m_t)
            hw = torch.empty_like(w_t)

            def _to_f64(val: Fraction) -> float:
                try:
                    return float(val)
                except OverflowError:
                    return math.inf if val.numerator > 0 else -math.inf

            for c in range(channels):
                m_row = [Fraction.from_float(float(v)) for v in m_t[c]]
                w_row = [Fraction.from_float(float(v)) for v in w_t[c]]
                vm_row = [Fraction.from_float(float(v)) for v in vm_t[c]]
                vw_row = [Fraction.from_float(float(v)) for v in vw_t[c]]
                w_tot = sum(w_row, Fraction(0))
                mu = sum((m_row[j] * w_row[j] for j in range(frames)), Fraction(0)) / w_tot
                out_mu += inv_c * mu
                delta = [m_row[j] - mu for j in range(frames)]
                s_vm = sum((vm_row[j] * w_row[j] for j in range(frames)), Fraction(0)) / w_tot
                s_vw = sum(vw_row, Fraction(0))
                d_vw = sum((delta[j] * vw_row[j] for j in range(frames)), Fraction(0))
                out_jvp += inv_c * (s_vm + d_vw / w_tot)
                for j in range(frames):
                    gm[c, j] = _to_f64(inv_c * w_row[j] / w_tot)
                    gw[c, j] = _to_f64(inv_c * delta[j] / w_tot)
                    hm[c, j] = _to_f64(inv_c * (vw_row[j] - (w_row[j] / w_tot) * s_vw) / w_tot)
                    hw[c, j] = _to_f64(
                        inv_c * ((vm_row[j] - s_vm) / w_tot - (delta[j] * s_vw + d_vw) / (w_tot * w_tot))
                    )
            return _to_f64(out_mu), gm, gw, _to_f64(out_jvp), hm, hw

        # 1. Exact counterexample from #479 plus non-dyadic constant modulation across unequal subnormal weights.
        for x_val, mults in (
            (25.6, (3,)),
            (25.6, (1, 2)),
            (25.6, (5, 7)),
            (0.3, (3, 11)),
            (1.0 / 3.0, (3, 7, 11)),
            (0.1, (3,)),
            (1e100, (3, 11)),
        ):
            with self.subTest(case="constant_subnormal", x_val=x_val, mults=mults):
                m = torch.full((1, len(mults)), x_val, dtype=torch.float64, requires_grad=True)
                w = torch.tensor([[k * ulp0 for k in mults]], dtype=torch.float64, requires_grad=True)
                vm = torch.full_like(m.detach(), x_val)
                vw = torch.tensor([[float(k) for k in mults]], dtype=torch.float64)
                ora_mu, ora_gm, ora_gw, ora_jvp, ora_hm, ora_hw = _rational_oracle(m.detach(), w.detach(), vm, vw)

                val = fn(m, w)
                self.assertEqual(val.item(), ora_mu)
                gm, gw = torch.autograd.grad(val, (m, w), create_graph=True)
                self.assertTrue(torch.isfinite(gm).all())
                self.assertTrue(torch.isfinite(gw).all())
                torch.testing.assert_close(gm, ora_gm, rtol=1e-15, atol=0.0)
                self.assertTrue(torch.equal(gw, torch.zeros_like(gw)))
                self.assertTrue(torch.equal(ora_gw, torch.zeros_like(ora_gw)))

                # Double-backward on weight gradient and functional.hvp must remain exact zero.
                (dgw_dm, dgw_dw) = torch.autograd.grad((gw * vw).sum(), (m, w))
                self.assertTrue(torch.equal(dgw_dm, torch.zeros_like(dgw_dm)))
                self.assertTrue(torch.equal(dgw_dw, torch.zeros_like(dgw_dw)))

                primal_jvp, tangent_jvp = torch.func.jvp(fn, (m.detach(), w.detach()), (vm, vw))
                self.assertEqual(primal_jvp.item(), ora_mu)
                self.assertEqual(tangent_jvp.item(), ora_jvp)

                _, (hvp_m, hvp_w) = torch.autograd.functional.hvp(fn, (m.detach(), w.detach()), (vm, vw))
                self.assertTrue(torch.equal(hvp_m, ora_hm))
                self.assertTrue(torch.equal(hvp_w, ora_hw))
                self.assertTrue(torch.equal(hvp_m, torch.zeros_like(hvp_m)))
                self.assertTrue(torch.equal(hvp_w, torch.zeros_like(hvp_w)))

                # Non-proportional tangent vw = [1, 0, ...] still has zero w-w second derivative on constant m.
                vw_unit = torch.zeros_like(vw)
                vw_unit[0, 0] = 1.0
                _, t_w_only = torch.func.jvp(fn, (m.detach(), w.detach()), (torch.zeros_like(vm), vw_unit))
                self.assertEqual(t_w_only.item(), 0.0)
                _, (_, hw_only) = torch.autograd.functional.hvp(
                    fn, (m.detach(), w.detach()), (torch.zeros_like(vm), vw_unit)
                )
                self.assertTrue(torch.equal(hw_only, torch.zeros_like(hw_only)))

        # 2. Common-mode weight scaling (dw = c * w) has exact zero JVP and zero mixed HVP in m.
        m_cm = torch.tensor([[25.6, 0.3, 1.0 / 3.0]], dtype=torch.float64)
        w_cm = torch.tensor([[3 * ulp0, 7 * ulp0, 11 * ulp0]], dtype=torch.float64)
        for vw_cm in (
            torch.tensor([[3.0, 7.0, 11.0]], dtype=torch.float64),
            w_cm * (2.0 ** 500),
            w_cm.clone(),
        ):
            with self.subTest(case="common_mode_scaling", vw_max=vw_cm.max().item()):
                vm_zero = torch.zeros_like(m_cm)
                _, _, _, ora_jvp, ora_hm, ora_hw = _rational_oracle(m_cm, w_cm, vm_zero, vw_cm)
                _, tangent_cm = torch.func.jvp(fn, (m_cm, w_cm), (vm_zero, vw_cm))
                self.assertEqual(tangent_cm.item(), 0.0)
                self.assertEqual(ora_jvp, 0.0)
                _, (hm_cm, hw_cm) = torch.autograd.functional.hvp(fn, (m_cm, w_cm), (vm_zero, vw_cm))
                self.assertTrue(torch.equal(hm_cm, torch.zeros_like(hm_cm)))
                self.assertTrue(torch.equal(ora_hm, torch.zeros_like(ora_hm)))
                # Finite Euler-homogeneity checks when vw = w (hw = -grad_w) or overflow agreement.
                for j in range(m_cm.size(1)):
                    if math.isfinite(ora_hw[0, j].item()):
                        torch.testing.assert_close(hw_cm[0, j], ora_hw[0, j], rtol=1e-13, atol=0.0)
                    else:
                        self.assertEqual(hw_cm[0, j].item(), ora_hw[0, j].item())

        # 3. Opposing-term JVP cancellation witnesses (2-frame and 3-frame non-proportional) return 0.0, not NaN.
        for x_vals, w_vals, dw_vals in (
            ([0.0, 2.0], [1e-320, 1e-320], [1.0, 1.0]),
            ([0.0, 1.0, 2.0], [1e-320, 1e-320, 1e-320], [1.0, 0.0, 1.0]),
        ):
            with self.subTest(case="jvp_cancel", x_vals=x_vals):
                mx = torch.tensor([x_vals], dtype=torch.float64)
                wx = torch.tensor([w_vals], dtype=torch.float64)
                dwx = torch.tensor([dw_vals], dtype=torch.float64)
                _, t_cancel = torch.func.jvp(fn, (mx, wx), (torch.zeros_like(mx), dwx))
                self.assertTrue(torch.isfinite(t_cancel).item())
                self.assertEqual(t_cancel.item(), 0.0)
                with forward_ad.dual_level():
                    _, t_dual = forward_ad.unpack_dual(fn(mx, forward_ad.make_dual(wx, dwx)))
                self.assertTrue(torch.isfinite(t_dual).item())
                self.assertEqual(t_dual.item(), 0.0)

        # 4. Zero-weighted huge entry must not underflow active subnormal/tiny terms in VJP, JVP, or HVP.
        m_hz = torch.tensor([[1e-100, 2e-100, 1e308]], dtype=torch.float64, requires_grad=True)
        w_hz = torch.tensor([[1e-250, 1e-250, 0.0]], dtype=torch.float64, requires_grad=True)
        vm_hz = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
        vw_hz = torch.tensor([[1e-250, 0.0, 0.0]], dtype=torch.float64)
        ora_mu, ora_gm, ora_gw, ora_jvp, ora_hm, ora_hw = _rational_oracle(
            m_hz.detach(), w_hz.detach(), vm_hz, vw_hz
        )
        out_hz = fn(m_hz, w_hz)
        torch.testing.assert_close(out_hz, torch.tensor(ora_mu, dtype=torch.float64), rtol=1e-15, atol=0.0)
        gm_hz, gw_hz = torch.autograd.grad(out_hz, (m_hz, w_hz))
        torch.testing.assert_close(gm_hz, ora_gm, rtol=1e-15, atol=0.0)
        torch.testing.assert_close(gw_hz[:, :2], ora_gw[:, :2], rtol=1e-14, atol=0.0)
        self.assertEqual(gw_hz[0, 2].item(), math.inf)
        _, t_hz = torch.func.jvp(fn, (m_hz.detach(), w_hz.detach()), (vm_hz, vw_hz))
        torch.testing.assert_close(t_hz, torch.tensor(ora_jvp, dtype=torch.float64), rtol=1e-14, atol=0.0)
        _, (hm_hz, hw_hz) = torch.autograd.functional.hvp(fn, (m_hz.detach(), w_hz.detach()), (vm_hz, vw_hz))
        torch.testing.assert_close(hm_hz[:, :2], ora_hm[:, :2], rtol=1e-14, atol=0.0)
        torch.testing.assert_close(hw_hz[:, :2], ora_hw[:, :2], rtol=1e-14, atol=0.0)

        # 5. Bitwise Schwarz symmetry on ordinary unequal-weight inputs (both mixed and w-w blocks).
        for case_name, m_vals, w_vals in (
            ("unequal_2frame_mixed_diag", [[1.0, 2.0]], [[1.0, 2.0]]),
            ("unequal_3frame_ww_and_mixed", [[1.2, 3.4, 2.1]], [[0.8, 1.5, 2.3]]),
        ):
            with self.subTest(case=case_name):
                ms = torch.tensor(m_vals, dtype=torch.float64, requires_grad=True)
                ws = torch.tensor(w_vals, dtype=torch.float64, requires_grad=True)
                n = ms.size(1)
                (h_mm, h_mw), (h_wm, h_ww) = torch.func.hessian(fn, argnums=(0, 1))(ms.detach(), ws.detach())
                self.assertTrue(torch.equal(h_mm, torch.zeros_like(h_mm)))
                self.assertTrue(torch.equal(h_mw.reshape(n, n), h_wm.reshape(n, n).T))
                self.assertTrue(torch.equal(h_ww.reshape(n, n), h_ww.reshape(n, n).T))

                # Correctly paired reverse-over-reverse entries: H[x_i, w_j] == H[w_j, x_i] and H[w_i, w_j] == H[w_j, w_i].
                gm_s, gw_s = torch.autograd.grad(fn(ms, ws), (ms, ws), create_graph=True)
                rev_mw = torch.stack(
                    [torch.autograd.grad(gm_s[0, i], (ws,), retain_graph=True)[0][0] for i in range(n)]
                )
                rev_wm = torch.stack(
                    [torch.autograd.grad(gw_s[0, j], (ms,), retain_graph=True)[0][0] for j in range(n)]
                )
                rev_ww = torch.stack(
                    [torch.autograd.grad(gw_s[0, i], (ws,), retain_graph=True)[0][0] for i in range(n)]
                )
                self.assertTrue(torch.equal(rev_mw, rev_wm.T))
                self.assertTrue(torch.equal(rev_ww, rev_ww.T))
                self.assertTrue(torch.equal(rev_mw, h_mw.reshape(n, n)))
                self.assertTrue(torch.equal(rev_ww, h_ww.reshape(n, n)))

        # 6. Planted-mistake negative controls through the production avg_mod_diff_1b entry point:
        # reverting anchored residuals or post-sum JVP scaling reproduces -inf VJP and NaN JVP.
        def _naive_unshifted_delta(x, w, w_s, w_total_s):
            x_act = torch.where(w > 0, x, 0.0)
            amax_x = x_act.amax(dim=-1, keepdim=True)
            pos_x = amax_x > 0
            _, ex = torch.frexp(torch.where(pos_x, amax_x, 1.0))
            shift_x = torch.where(pos_x, -ex, 0)
            x_s = _scale_pow2(x_act, shift_x)
            naive_means = _scale_pow2((x_s * w_s).cumsum(-1)[..., -1:] / w_total_s, -shift_x)
            naive_means = torch.where(pos_x, naive_means, 0.0)
            return x - naive_means

        def _naive_presum_jvp_dw(x, w, shift_w, w_s, w_total_s, dw):
            means = (x * w_s).cumsum(-1)[..., -1:] / w_total_s
            _, eb = torch.frexp(dw)
            dw_unit = _scale_pow2(dw, -eb)
            naive_dw = _scale_pow2(((x - means) / w_total_s) * dw_unit, shift_w + eb).cumsum(-1)[..., -1:]
            return naive_dw, torch.zeros_like(shift_w)

        with patch.object(reducers_mod, "_weighted_mean_delta", _naive_unshifted_delta):
            m_ctrl = torch.tensor([[25.6]], dtype=torch.float64)
            w_ctrl = torch.tensor([[3 * ulp0]], dtype=torch.float64, requires_grad=True)
            (naive_grad_w,) = torch.autograd.grad(fn(m_ctrl, w_ctrl), (w_ctrl,))
            self.assertEqual(naive_grad_w.item(), -math.inf)

        with patch.object(reducers_mod, "_weighted_mean_jvp_dw", _naive_presum_jvp_dw):
            m_jvp_ctrl = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
            w_jvp_ctrl = torch.tensor([[1e-320, 1e-320]], dtype=torch.float64)
            dw_jvp_ctrl = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
            _, naive_jvp = torch.func.jvp(
                fn, (m_jvp_ctrl, w_jvp_ctrl), (torch.zeros_like(m_jvp_ctrl), dw_jvp_ctrl)
            )
            self.assertTrue(torch.isnan(naive_jvp).item())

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
        self.assertTrue(
            torch.autograd.gradgradcheck(
                lambda s: adb_b(p_ord, s),
                (s_ord,),
                check_fwd_over_rev=True,
                check_rev_over_rev=True,
            )
        )

    def test_adb_b_small_normal_hvp_and_subnormal_vjp_scalar_and_batch(self):
        # https://github.com/turian/torch2fmodel/issues/415
        def _log10_d1_oracle(g_val: float, t_val: float) -> float:
            with localcontext() as ctx:
                ctx.prec = 80
                ln10 = Decimal(10).ln()
                val = Decimal.from_float(g_val) / (Decimal.from_float(t_val) * ln10)
            return float(val)

        def _log10_d2_oracle(g_val: float, dt_val: float, t_val: float) -> float:
            with localcontext() as ctx:
                ctx.prec = 80
                ln10 = Decimal(10).ln()
                val = -(Decimal.from_float(g_val) * Decimal.from_float(dt_val)) / (
                    (Decimal.from_float(t_val) ** 2) * ln10
                )
            return float(val)

        # Planted-mistake negative control 1: pre-fix torch.log10(total) produces
        # NaN on orthogonal/zero/scaled-tangent HVP at steps=[1.0, 1e-200], loses
        # precision on subnormal 1st-order VJP (9.7e-10 rel err at 1e-315, 15.1%
        # at 5e-324), underflows to 0.0 at steps=[1e308] (100% error), and gives
        # NaN on subnormal zero-tangent HVP.
        def _old_adb_b(prob: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            det = st[prob > 0.5]
            tot = det.cumsum(0)[-1]
            mn = tot.detach() / det.numel()
            lt = torch.log10(tot)
            return torch.log10(mn) + (lt - lt.detach())

        p_a = torch.tensor([0.1, 0.9], dtype=torch.float64)
        s_a_ctrl = torch.tensor([1.0, 1e-200], dtype=torch.float64, requires_grad=True)
        (g_ctrl,) = torch.autograd.grad(_old_adb_b(p_a, s_a_ctrl), (s_a_ctrl,), create_graph=True)
        (h_orth_ctrl,) = torch.autograd.grad(
            (g_ctrl * torch.tensor([1.0, 0.0], dtype=torch.float64)).sum(), (s_a_ctrl,), retain_graph=True
        )
        (h_zero_ctrl,) = torch.autograd.grad((g_ctrl * torch.zeros_like(g_ctrl)).sum(), (s_a_ctrl,))
        self.assertTrue(torch.isnan(h_orth_ctrl[1]).item())
        self.assertTrue(torch.isnan(h_zero_ctrl[1]).item())

        p_b = torch.tensor([0.9], dtype=torch.float64)
        for bad_step, bad_go, min_rel in ((1e-315, 1e-20, 1e-10), (5e-324, 1e-20, 0.1), (1e308, 1e308, 0.99)):
            s_ctrl = torch.tensor([bad_step], dtype=torch.float64, requires_grad=True)
            (g_bad,) = torch.autograd.grad(
                _old_adb_b(p_b, s_ctrl), (s_ctrl,), grad_outputs=torch.tensor(bad_go, dtype=torch.float64)
            )
            ora_bad = _log10_d1_oracle(bad_go, bad_step)
            self.assertGreater(abs(g_bad.item() - ora_bad) / abs(ora_bad), min_rel)
        _, h_sub_ctrl = torch.autograd.functional.hvp(
            lambda s: _old_adb_b(p_b, s) * 1e-20,
            torch.tensor([1e-315], dtype=torch.float64),
            torch.tensor([0.0], dtype=torch.float64),
        )
        self.assertTrue(torch.isnan(h_sub_ctrl).all())

        # Case A (strictly normal float64): steps=[1.0, 1e-200], prob=[0.1, 0.9].
        s_a = torch.tensor([1.0, 1e-200], dtype=torch.float64, requires_grad=True)
        v_orth = torch.tensor([1.0, 0.0], dtype=torch.float64)
        v_zero = torch.zeros_like(s_a)
        v_unit_det = torch.tensor([0.0, 1.0], dtype=torch.float64)
        v_scaled = torch.tensor([0.0, 1e-300], dtype=torch.float64)

        val_a = adb_b(p_a, s_a)
        self.assertEqual(val_a.item(), -200.0)
        self.assertTrue(torch.equal(val_a.detach(), torch.log10(torch.tensor(1e-200, dtype=torch.float64))))
        (g_a,) = torch.autograd.grad(val_a, (s_a,), create_graph=True)
        expected_ga1 = _log10_d1_oracle(1.0, 1e-200)
        self.assertEqual(g_a[0].item(), 0.0)
        torch.testing.assert_close(g_a[1], torch.tensor(expected_ga1, dtype=torch.float64), rtol=1e-14, atol=0.0)

        # Orthogonal and zero tangents give exact +0.0 across all second-order AD modes.
        adb_a_fn = lambda s: adb_b(p_a, s)
        for v_name, v_vec in (("orth", v_orth), ("zero", v_zero)):
            with self.subTest(case="A_zero_tangent", tangent=v_name):
                (h_rev,) = torch.autograd.grad((g_a * v_vec).sum(), (s_a,), retain_graph=True)
                _, h_hvp = torch.autograd.functional.hvp(adb_a_fn, s_a.detach(), v_vec)
                _, h_vhp = torch.autograd.functional.vhp(adb_a_fn, s_a.detach(), v_vec)
                _, h_for = torch.func.jvp(torch.func.grad(adb_a_fn), (s_a.detach(),), (v_vec,))
                h_rof = torch.func.jacrev(lambda z: torch.func.jvp(adb_a_fn, (z,), (v_vec,))[1])(s_a.detach())
                for mode, got in (
                    ("rev", h_rev),
                    ("hvp", h_hvp),
                    ("vhp", h_vhp),
                    ("jvp_grad", h_for),
                    ("jacrev_jvp", h_rof),
                ):
                    with self.subTest(mode=mode):
                        self.assertTrue(torch.equal(got, v_zero))
                        self.assertEqual(got[1].item().hex(), "0x0.0p+0")

        # Exact threshold around 1 / sqrt(DBL_MAX * ln(10)) ~= 1.55e-154.
        p_1 = torch.tensor([0.9], dtype=torch.float64)
        for step_val in (1e-154, 1e-155):
            with self.subTest(case="threshold", step=step_val):
                st = torch.tensor([step_val], dtype=torch.float64)
                _, h_t = torch.autograd.functional.hvp(lambda s: adb_b(p_1, s), st, torch.zeros_like(st))
                self.assertEqual(h_t.item().hex(), "0x0.0p+0")

        # Non-zero scaled tangent: total=1e-200, dt=1e-300, grad_out=1e-100 -> exact finite -1/ln(10).
        adb_a_scaled = lambda s: adb_b(p_a, s) * 1e-100
        expected_d2_sc = torch.tensor([0.0, _log10_d2_oracle(1e-100, 1e-300, 1e-200)], dtype=torch.float64)
        s_a_sc = s_a.detach().clone().requires_grad_()
        (g_a_sc,) = torch.autograd.grad(adb_a_scaled(s_a_sc), (s_a_sc,), create_graph=True)
        (h_rev_sc,) = torch.autograd.grad(g_a_sc, (s_a_sc,), grad_outputs=v_scaled)
        _, h_hvp_sc = torch.autograd.functional.hvp(adb_a_scaled, s_a.detach(), v_scaled)
        _, h_vhp_sc = torch.autograd.functional.vhp(adb_a_scaled, s_a.detach(), v_scaled)
        _, h_for_sc = torch.func.jvp(torch.func.grad(adb_a_scaled), (s_a.detach(),), (v_scaled,))
        _, h_fof_sc = torch.func.jvp(
            lambda z: torch.func.jvp(adb_a_scaled, (z,), (v_scaled,))[1], (s_a.detach(),), (v_unit_det,)
        )
        for mode, got in (
            ("rev", h_rev_sc),
            ("hvp", h_hvp_sc),
            ("vhp", h_vhp_sc),
            ("jvp_grad", h_for_sc),
        ):
            with self.subTest(case="A_scaled", mode=mode):
                self.assertTrue(torch.isfinite(got).all())
                torch.testing.assert_close(got, expected_d2_sc, rtol=1e-14, atol=0.0)
        torch.testing.assert_close(h_fof_sc, expected_d2_sc[1], rtol=1e-14, atol=0.0)

        # Unit tangent on detected entry genuinely overflows to -inf, while zero upstream
        # weight returns exact +0.0 (no (+inf)*0=NaN in functional.hvp).
        _, h_ovf = torch.autograd.functional.hvp(adb_a_fn, s_a.detach(), v_unit_det)
        self.assertEqual(h_ovf[0].item(), 0.0)
        self.assertEqual(h_ovf[1].item(), -math.inf)
        hess_a = torch.func.hessian(adb_a_fn)(s_a.detach())
        hess_a_rr = torch.func.jacrev(torch.func.jacrev(adb_a_fn))(s_a.detach())
        expected_hess_a = torch.tensor([[0.0, 0.0], [0.0, -math.inf]], dtype=torch.float64)
        self.assertTrue(torch.equal(hess_a, expected_hess_a))
        self.assertTrue(torch.equal(hess_a_rr, expected_hess_a))

        adb_a_zero_go = lambda s: adb_b(p_a, s) * 0.0
        _, h_zero_go = torch.autograd.functional.hvp(adb_a_zero_go, s_a.detach(), v_unit_det)
        self.assertTrue(torch.equal(h_zero_go, v_zero))

        # Planted-mistake negative control 2: dropping _SafeLog10MeanVjp's custom transpose
        # breaks functional.hvp with zero grad_out at steps=[1.0, 1e-200] via (+inf)*0=NaN.
        def _direct_log10_vjp(gg_t, grad_out, total, need_g, need_t):
            dg = reducers_mod._scaled_log10_d1(gg_t, total) if need_g else None
            dt = reducers_mod._scaled_log10_d2(grad_out, gg_t, total) if need_t else None
            return dg, dt

        with patch.object(reducers_mod._SafeLog10MeanVjp, "apply", staticmethod(_direct_log10_vjp)):
            _, bad_zero_go = torch.autograd.functional.hvp(adb_a_zero_go, s_a.detach(), v_unit_det)
            self.assertTrue(torch.isnan(bad_zero_go[1]).item())

        # Nonlinear composition adb_b(p, s)**2 exercises differentiable upstream grad_out.
        sq_fn = lambda s: adb_b(p_a, s) ** 2
        _, h_sq_orth = torch.autograd.functional.hvp(sq_fn, s_a.detach(), v_orth)
        self.assertTrue(torch.equal(h_sq_orth, v_zero))
        _, h_sq_sc = torch.autograd.functional.hvp(sq_fn, s_a.detach(), v_scaled)
        with localcontext() as ctx:
            ctx.prec = 80
            t_d = Decimal.from_float(1e-200)
            dt_d = Decimal.from_float(1e-300)
            ln10 = Decimal(10).ln()
            sq_d2_oracle = float((Decimal(2) * (Decimal(1) - t_d.ln()) / ((t_d ** 2) * (ln10 ** 2))) * dt_d)
        torch.testing.assert_close(
            h_sq_sc, torch.tensor([0.0, sq_d2_oracle], dtype=torch.float64), rtol=1e-13, atol=0.0
        )

        # Case B (valid subnormal float64): steps=[1e-315] and min-subnormal [5e-324].
        for sub_val in (1e-315, 5e-324):
            with self.subTest(case="B_subnormal", step=sub_val):
                s_sub = torch.tensor([sub_val], dtype=torch.float64, requires_grad=True)
                val_sub = adb_b(p_b, s_sub)
                expected_fwd = torch.log10(torch.tensor(sub_val, dtype=torch.float64))
                self.assertTrue(torch.equal(val_sub.detach(), expected_fwd))

                (g_small,) = torch.autograd.grad(
                    val_sub, (s_sub,), grad_outputs=torch.tensor(1e-20, dtype=torch.float64), retain_graph=True
                )
                ora_d1 = _log10_d1_oracle(1e-20, sub_val)
                self.assertTrue(torch.isfinite(g_small).all())
                torch.testing.assert_close(
                    g_small, torch.tensor([ora_d1], dtype=torch.float64), rtol=1e-14, atol=0.0
                )

                (g_zero,) = torch.autograd.grad(
                    val_sub, (s_sub,), grad_outputs=torch.tensor(0.0, dtype=torch.float64), retain_graph=True
                )
                self.assertEqual(g_zero.item().hex(), "0x0.0p+0")

                (g_one,) = torch.autograd.grad(
                    val_sub, (s_sub,), grad_outputs=torch.tensor(1.0, dtype=torch.float64)
                )
                self.assertEqual(g_one.item(), math.inf)

                # Forward-mode AD agrees across tiny, zero, and unit tangents.
                adb_b_fn = lambda s: adb_b(p_b, s)
                _, t_small = torch.func.jvp(adb_b_fn, (s_sub.detach(),), (torch.tensor([1e-20], dtype=torch.float64),))
                _, t_zero = torch.func.jvp(adb_b_fn, (s_sub.detach(),), (torch.zeros_like(s_sub),))
                _, t_one = torch.func.jvp(adb_b_fn, (s_sub.detach(),), (torch.ones_like(s_sub),))
                torch.testing.assert_close(t_small, torch.tensor(ora_d1, dtype=torch.float64), rtol=1e-14, atol=0.0)
                self.assertEqual(t_zero.item().hex(), "0x0.0p+0")
                self.assertEqual(t_one.item(), math.inf)

                # Second-order HVP/VHP/jvp(grad) on subnormal steps: exact finite when scaled, exact 0 on zero tangent.
                sub_scaled_fn = lambda s: adb_b(p_b, s) * sub_val
                v_sub = torch.tensor([sub_val], dtype=torch.float64)
                ora_sub_d2 = torch.tensor([_log10_d2_oracle(sub_val, sub_val, sub_val)], dtype=torch.float64)
                _, h_sub_hvp = torch.autograd.functional.hvp(sub_scaled_fn, s_sub.detach(), v_sub)
                _, h_sub_vhp = torch.autograd.functional.vhp(sub_scaled_fn, s_sub.detach(), v_sub)
                _, h_sub_for = torch.func.jvp(torch.func.grad(sub_scaled_fn), (s_sub.detach(),), (v_sub,))
                _, h_sub_zero = torch.autograd.functional.hvp(adb_b_fn, s_sub.detach(), torch.zeros_like(s_sub))
                for got in (h_sub_hvp, h_sub_vhp, h_sub_for):
                    self.assertTrue(torch.isfinite(got).all())
                    torch.testing.assert_close(got, ora_sub_d2, rtol=1e-14, atol=0.0)
                self.assertEqual(h_sub_zero.item().hex(), "0x0.0p+0")

        # Large normal total where total * ln(10) overflows float64 stays finite when scaled.
        s_big = torch.tensor([1e308], dtype=torch.float64, requires_grad=True)
        (g_big,) = torch.autograd.grad(
            adb_b(p_b, s_big), (s_big,), grad_outputs=torch.tensor(1e308, dtype=torch.float64)
        )
        torch.testing.assert_close(
            g_big, torch.tensor([_log10_d1_oracle(1e308, 1e308)], dtype=torch.float64), rtol=1e-14, atol=0.0
        )

        # Batch _adb_b_batch mirrors scalar adb_b bit-for-bit on forward and across all AD modes.
        retained = torch.ones((5, 2), dtype=torch.bool)
        prob_batch = torch.tensor(
            [[0.1, 0.9], [0.9, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.1]], dtype=torch.float64
        )
        steps_batch = torch.tensor(
            [[1.0, 1e-200], [1e-315, 1.0], [1e-315, 1.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.float64
        )
        row_weights = torch.tensor([1e-100, 1e-20, 1e-315, 1.0, 1.0], dtype=torch.float64)
        batch_fn = lambda s: (batch_mod._adb_b_batch(retained, prob_batch, s) * row_weights).sum()

        fwd_batch = batch_mod._adb_b_batch(retained, prob_batch, steps_batch)
        for row in range(5):
            self.assertTrue(torch.equal(fwd_batch[row], adb_b(prob_batch[row], steps_batch[row])))

        g_batch = torch.func.grad(batch_fn)(steps_batch)
        expected_g_batch = torch.tensor(
            [
                [0.0, _log10_d1_oracle(1e-100, 1e-200)],
                [_log10_d1_oracle(1e-20, 1e-315), 0.0],
                [_log10_d1_oracle(1e-315, 1e-315), 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.isfinite(g_batch).all())
        torch.testing.assert_close(g_batch, expected_g_batch, rtol=1e-14, atol=0.0)

        v_batch_orth = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=torch.float64
        )
        v_batch_sc = torch.tensor(
            [[0.0, 1e-300], [0.0, 1.0], [1e-315, 0.0], [1.0, 1.0], [1.0, 1.0]], dtype=torch.float64
        )
        expected_h_batch_sc = torch.tensor(
            [
                [0.0, _log10_d2_oracle(1e-100, 1e-300, 1e-200)],
                [0.0, 0.0],
                [_log10_d2_oracle(1e-315, 1e-315, 1e-315), 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        _, hb_orth_hvp = torch.autograd.functional.hvp(batch_fn, steps_batch, v_batch_orth)
        _, hb_orth_vhp = torch.autograd.functional.vhp(batch_fn, steps_batch, v_batch_orth)
        _, hb_orth_for = torch.func.jvp(torch.func.grad(batch_fn), (steps_batch,), (v_batch_orth,))
        for got in (hb_orth_hvp, hb_orth_vhp, hb_orth_for):
            self.assertTrue(torch.equal(got, torch.zeros_like(steps_batch)))
        _, hb_sc_hvp = torch.autograd.functional.hvp(batch_fn, steps_batch, v_batch_sc)
        _, hb_sc_vhp = torch.autograd.functional.vhp(batch_fn, steps_batch, v_batch_sc)
        _, hb_sc_for = torch.func.jvp(torch.func.grad(batch_fn), (steps_batch,), (v_batch_sc,))
        for got in (hb_sc_hvp, hb_sc_vhp, hb_sc_for):
            self.assertTrue(torch.isfinite(got).all())
            torch.testing.assert_close(got, expected_h_batch_sc, rtol=1e-14, atol=0.0)
        hess_batch = torch.func.hessian(
            lambda s: (batch_mod._adb_b_batch(retained[:2], prob_batch[:2], s) * row_weights[:2]).sum()
        )(steps_batch[:2])
        self.assertFalse(torch.isnan(hess_batch).any())
        torch.testing.assert_close(
            hess_batch[0, 1, 0, 1],
            torch.tensor(_log10_d2_oracle(1e-100, 1.0, 1e-200), dtype=torch.float64),
            rtol=1e-14,
            atol=0.0,
        )
        self.assertEqual(hess_batch[0, 0, 0, 0].item(), 0.0)

        # vmap(hessian) on _SafeLog10Mean across normal, threshold, subnormal, and zero-scale regimes.
        t_vm = torch.tensor([[2.5], [1e-155], [1e-200], [1e-300], [1e-315], [1e-315]], dtype=torch.float64)
        scale_vm = torch.tensor([1.0, 1e-155, 1e-200, 1e-300, 5e-324, 0.0], dtype=torch.float64)
        vm_hess = torch.func.vmap(
            lambda t, sc: torch.func.hessian(lambda z: _SafeLog10Mean.apply(z, z.detach()).sum() * sc)(t)
        )(t_vm, scale_vm)
        expected_vm = torch.tensor(
            [
                [[_log10_d2_oracle(1.0, 1.0, 2.5)]],
                [[_log10_d2_oracle(1e-155, 1.0, 1e-155)]],
                [[_log10_d2_oracle(1e-200, 1.0, 1e-200)]],
                [[_log10_d2_oracle(1e-300, 1.0, 1e-300)]],
                [[_log10_d2_oracle(5e-324, 1.0, 1e-315)]],
                [[0.0]],
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.isfinite(vm_hess).all())
        torch.testing.assert_close(vm_hess, expected_vm, rtol=1e-14, atol=0.0)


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


class ScaledLog10Derivatives(unittest.TestCase):
    def test_ln10_literal_sets_the_first_derivative_bits(self):
        # One ulp below math.log(10). Torch 2.13's log10 backward used this
        # literal; 2.14.1 and 2.15 round as math.log(10) does, so we compare
        # with the explicit quotient rather than with torch.log10.
        literal = float.fromhex("0x1.26bb1bbb55515p+1")
        self.assertEqual(reducers_mod._LN10, literal)
        t = torch.linspace(0.01, 30, 2000, dtype=torch.float64)
        one = torch.ones_like(t)
        self.assertTrue(torch.equal(_scaled_log10_d1(one, t), one / (t * literal)))
        self.assertFalse(torch.equal(one / (t * math.log(10)), one / (t * literal)))

    def test_zero_second_derivative_is_positive_zero(self):
        zero, one = torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
        for a, b in ((zero, one), (one, zero)):
            value = _scaled_log10_d2(a, b, one)
            self.assertEqual(value.item(), 0.0)
            self.assertFalse(torch.signbit(value).item())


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

        # Negative control 2: grossly wrong negative raw_prob (beyond the bounded
        # 4-ULP roundoff guard) must NOT be masked even when exponent_arg >= 0.
        def grossly_wrong_pow(base, exp):
            out = real_cpu_pow(base, exp)
            if not isinstance(base, torch.Tensor) and base == 0.5:
                return torch.full_like(out, 1.0 + 1e-6)
            return out

        with patch.object(detection_mod, "_cpu_pow", grossly_wrong_pow):
            with self.assertRaisesRegex(ValueError, "Band probabilities must be in"):
                mcgill_detection(ref, ref)

        # Negative control 3: at tiny positive delta_db where 1 - 0.5**exponent_arg
        # rounds to exact 0.0 in float64, mcgill_detection preserves nonzero 1st-order
        # VJP and 2nd-order HVP bit-for-bit, whereas a <= 0 clamp (relu) zeroes both
        # and -expm1(-x * ln 2) breaks forward bit-parity.
        ref_tiny = torch.full((1, 109), 100.0, dtype=torch.float64)
        tst_tiny = (ref_tiny * (10.0 ** (-1e-4 / 10.0))).clone().requires_grad_()
        det_tiny = mcgill_detection(ref_tiny, tst_tiny)
        self.assertEqual(det_tiny.probability.abs().max().item(), 0.0)
        (g1_tiny,) = torch.autograd.grad(det_tiny.probability.sum(), (tst_tiny,), create_graph=True)
        (g2_tiny,) = torch.autograd.grad(g1_tiny.sum(), (tst_tiny,))
        self.assertGreater(g1_tiny.abs().max().item(), 0.0)
        self.assertGreater(g2_tiny.abs().max().item(), 0.0)

        tst_relu = tst_tiny.detach().clone().requires_grad_()
        det_relu = mcgill_detection(ref_tiny, tst_relu)
        p_relu = torch.relu(det_relu.probability)
        (g1_relu,) = torch.autograd.grad(p_relu.sum(), (tst_relu,), create_graph=True)
        (g2_relu,) = torch.autograd.grad(g1_relu.sum(), (tst_relu,))
        self.assertEqual(g1_relu.abs().max().item(), 0.0)
        self.assertEqual(g2_relu.abs().max().item(), 0.0)

        with torch.no_grad():
            exp_arg = detection_mod._cpu_pow(det_tiny.signed_db / det_tiny.sensitivity, 4)
            p_expm1 = -torch.expm1(-exp_arg * math.log(2.0))
        self.assertFalse(torch.equal(p_expm1, det_tiny.probability.detach()))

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
