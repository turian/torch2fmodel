"""Stage derivatives, forward and double backward, transforms and the gradient contract.

Catalog: https://github.com/turian/torch2fmodel/issues/323.
"""
import hashlib
import importlib
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.autograd import forward_ad

import torch2fmodel as twof
from torch2fmodel import batch, detection, excitation, modulation, power, reducers, temporal, waveform

score_module = importlib.import_module("torch2fmodel.score")
SAMPLES = 26 * 1024


def _pair(seed, channels=1):
    g = torch.Generator().manual_seed(seed)
    reference = (3000 * torch.randn((channels, SAMPLES), generator=g, dtype=torch.float64)).round()
    test = reference + 1500 * torch.randn((channels, SAMPLES), generator=g, dtype=torch.float64)
    direction = torch.randn((channels, SAMPLES), generator=g, dtype=torch.float64)
    return reference.short(), test.clamp(-32768, 32767), direction


def _raw(reference, test):
    return batch.score_batch(reference[None], test[None]).raw[0]


def _gradient(reference, test):
    x = test.clone().requires_grad_()
    return torch.autograd.grad(_raw(reference, x), x)[0]


def _detached_modulation(ref_es, test_es, ref_state, test_state, retention, noise):
    detached_test = modulation.ModulationState(*(field.detach() for field in test_state))
    return modulation._modulation_detached(ref_es, test_es, ref_state, detached_test, retention, noise)


def _detached_slope(pitch, center):
    # Freeze the level-dependent upper slope, as a careless rewrite might.
    upper = 10 ** ((-2.4 - 23 / center) / 4) * pitch.detach().pow(0.2 / 4)
    n = center.numel()
    bands = torch.arange(n, device=center.device)
    distance = bands.unsqueeze(0) - bands.unsqueeze(1)
    lower = 10 ** (-2.7 / 4)
    lower_sum = (1 - lower ** (1 + bands.to(center.dtype))) / (1 - lower)
    upper_sum = (1 - upper.pow(n - bands)) / (1 - upper)
    transfer = torch.where(distance > 0, upper.unsqueeze(-1).pow(distance.clamp_min(0)),
                           lower ** (-distance).clamp_min(0).to(center.dtype))
    normalized = pitch / (lower_sum + upper_sum - 1)
    return (normalized.unsqueeze(-1) * transfer).pow(0.4).cumsum(dim=-2)[..., -1, :].pow(1 / 0.4)


def _case_generator(label):
    # Seed each stage check from its own label so checks do not depend on test order.
    seed = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "little")
    return torch.Generator().manual_seed(seed)


def _directional(f, x, v, h):
    return (f(x + h * v) - f(x - h * v)) / (2 * h)


class StageDerivatives(unittest.TestCase):
    """Compare reverse mode, forward mode and central differences at generic points."""

    @classmethod
    def setUpClass(cls):
        g = torch.Generator().manual_seed(12)
        constants = excitation._excitation_constants("cpu")
        frames = 3000 * torch.randn((2, 1, 2048), generator=g, dtype=torch.float64)
        spectrum = power._frame_power(frames, power._calibrated_window("cpu"))
        stages = excitation._excitation(spectrum, constants)
        es = stages.unsmeared
        previous = es * (0.5 + torch.rand(es.shape, generator=g, dtype=torch.float64))
        state = modulation.ModulationState(previous.pow(0.3) * 1.1, previous * 0.01, previous.pow(0.3))
        ref_es, test_es = es.unbind(0)
        ref_state = modulation.ModulationState(*(field[0] for field in state))
        test_state = modulation.ModulationState(*(field[1] for field in state))
        t_retention = temporal.mcgill_retention(constants.center, 0.030)
        m_retention = temporal.mcgill_retention(constants.center, 0.050)
        noise = 100 * constants.internal_noise.pow(0.3)
        ehs = 10 ** (8 * torch.rand((3, 2, 109), generator=g, dtype=torch.float64))
        quieter = ehs * 10 ** (3.3 * (torch.rand((3, 2, 109), generator=g, dtype=torch.float64) - 0.5))
        # Small level differences keep Pc below one except where one band is
        # 60.5 dB quieter; there p is exactly 1 and (1 - p) puts a zero in cumprod.
        close = ehs * 10 ** (0.05 * (torch.rand((3, 2, 109), generator=g, dtype=torch.float64) - 0.5))
        ehs[0, :, 30] = 1e8
        close[0, :, 30] = quieter[0, :, 30] = 10 ** 1.95
        cls.cases = {
            "frame power": (lambda x: power._frame_power(x, power._calibrated_window("cpu")), frames),
            "excitation": (lambda x: excitation._excitation(x, constants).unsmeared, spectrum),
            "spreading": (lambda x: excitation._spread(x, constants.center), stages.pitch_pattern),
            "temporal input": (lambda x: temporal._temporal_spread(x, previous, t_retention).pattern, es),
            "temporal state": (lambda x: temporal._temporal_spread(es, x, t_retention).pattern, previous),
            "modulation": (lambda x: torch.cat(modulation._modulation(x, state, m_retention, noise)[:2]), es),
            "detection steps": (lambda x: detection._detection(ehs, x).steps, quieter),
            "detection probability": (lambda x: detection._detection(x, quieter).probability, ehs),
            "pooled Pc with a saturated band": (lambda x: detection._detection(ehs, x).pc, close),
            "AvgModDiff1B": (lambda x: reducers.avg_mod_diff_1b(x, x.flip(-1) + 1, warmup_frames=3),
                             30 * torch.rand((2, 40), generator=g, dtype=torch.float64)),
            "ADBB": (lambda x: reducers.adb_b(torch.linspace(0, 1, 40, dtype=torch.float64), x),
                     5 * torch.rand(40, generator=g, dtype=torch.float64)),
            "raw score": (lambda x: score_module.score_from_features(x, x / 20).raw,
                          40 * torch.rand(5, generator=g, dtype=torch.float64)),
            # Draw-sensitive: the first-order difference is 4.8e-9 at this
            # label's seed, but a rare other direction exceeds the 1e-6 tolerance
            # (3.1e-6 in one of 300 redraws; none, at most 5.1e-7, in another
            # 300). Check this before reading a failure after a label or seed
            # change as a regression.
            "modulation detached": (
                lambda x: modulation._modulation_detached(ref_es, x, ref_state, test_state, m_retention, noise)[0],
                test_es,
            ),
        }
        cls.saturated = detection._detection(ehs, close).probability[0, :, 30]
        cls.pc = detection._detection(ehs, close).pc

    def _check(self, f, x, label):
        # Scale each coordinate by its magnitude so one relative step suits
        # operands from 1e-3 to 1e8. Report forward/reverse agreement and the
        # better of two central differences, one step size apart (at h = 1e-7
        # error is dominated by roundoff). Normalize by |u| * |Jv| so nearly
        # orthogonal random projections cannot cancel.
        g = _case_generator(label)
        v = torch.randn(x.shape, generator=g, dtype=torch.float64) * x.abs().clamp_min(1e-3)
        u = torch.randn(f(x).shape, generator=g, dtype=torch.float64)
        _, vjp = torch.func.vjp(f, x)
        reverse = (vjp(u)[0] * v).sum()
        _, tangent = torch.func.jvp(f, (x,), (v,))
        forward = (u * tangent).sum()
        central = [(u * _directional(f, x, v, h)).sum() for h in (1e-6, 1e-7)]
        scale = max((torch.linalg.vector_norm(u) * torch.linalg.vector_norm(tangent)).item(), 1e-300)
        return (abs(forward - reverse).item() / scale,
                min(abs(c - reverse).item() for c in central) / scale)

    def _check_second_order(self, f, x, label):
        # Double backward gives u'Hv; difference the first-order VJP along v.
        g = _case_generator(label)
        v = torch.randn(x.shape, generator=g, dtype=torch.float64) * x.abs().clamp_min(1e-3)
        u = torch.randn(f(x).shape, generator=g, dtype=torch.float64)

        def first(y, create_graph=False):
            y = y if create_graph else y.clone().requires_grad_()
            return torch.autograd.grad((u * f(y)).sum(), y, create_graph=create_graph)[0]

        leaf = x.clone().requires_grad_()
        curvature = torch.autograd.grad((first(leaf, True) * v).sum(), leaf)[0]
        exact = (curvature * v).sum().item()
        central = min(abs((_directional(first, x, v, h) * v).sum().item() - exact)
                      for h in (1e-6, 1e-7))
        return curvature, central, exact

    def test_stage_jacobians_agree_in_three_modes(self):
        self.assertEqual(self.saturated.tolist(), [1.0, 1.0])
        self.assertEqual(self.pc[0].item(), 1.0)
        self.assertTrue((self.pc[1:] < 1).all())
        for name, (f, x) in self.cases.items():
            with self.subTest(name):
                modes, difference = self._check(f, x, f"first:{name}")
                self.assertLess(modes, 1e-12)
                self.assertLess(difference, 1e-6)

    def test_stage_check_detects_a_detached_term(self):
        constants = excitation._excitation_constants("cpu")
        _, x = self.cases["spreading"]
        original = excitation._spread(x, constants.center)
        # Structural: .detach() executes identical float64 forward operations.
        torch.testing.assert_close(_detached_slope(x, constants.center), original, rtol=0, atol=0)
        _, difference = self._check(lambda p: _detached_slope(p, constants.center), x, "first:spreading")
        # The 1e-3 margin, 1000 times the 1e-6 tolerance, holds at this label's
        # draw (7.1e-3) but not at every draw: two sets of 300 redrawn directions
        # had 47 and 36 below it. All stayed above 1e-6 (minimum 7.9e-6).
        self.assertGreater(difference, 1e-3)

    def test_second_order_stage_checks(self):
        for name in ("spreading", "modulation", "pooled Pc with a saturated band", "detection steps",
                     "modulation detached"):
            f, x = self.cases[name]
            with self.subTest(name):
                curvature, central, exact = self._check_second_order(f, x, f"second:{name}")
                self.assertTrue(torch.isfinite(curvature).all())
                self.assertLess(central, 1e-6 * abs(exact))

    def test_second_order_stage_check_detects_a_detached_term(self):
        constants = excitation._excitation_constants("cpu")
        _, x = self.cases["spreading"]
        curvature, central, exact = self._check_second_order(
            lambda p: _detached_slope(p, constants.center), x, "second:spreading",
        )
        self.assertTrue(torch.isfinite(curvature).all())
        self.assertGreater(central, 1e-3 * abs(exact))


class WholeCallDerivatives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.test, cls.direction = _pair(41)
        x = cls.test.clone().requires_grad_()
        raw = _raw(cls.reference, x)
        cls.raw = raw.item()
        cls.gradient, = torch.autograd.grad(raw, x, create_graph=True)
        cls.x = x

    def test_score_is_interior(self):
        self.assertTrue(0 < self.raw < 100)
        self.assertGreater(self.gradient.abs().max().item(), 0)

    def test_forward_mode_matches_reverse_mode(self):
        reverse = (self.gradient.detach() * self.direction).sum().item()
        for name, call in (("batch", _raw), ("scalar", lambda r, t: waveform.score(r, t).raw)):
            with self.subTest(name), forward_ad.dual_level():
                dual = forward_ad.make_dual(self.test.clone(), self.direction)
                tangent = forward_ad.unpack_dual(call(self.reference, dual)).tangent.item()
                self.assertAlmostEqual(tangent, reverse, delta=1e-10 * abs(reverse))
        # Control: a gradient with the modulation state detached misses the tangent.
        with patch.object(batch, "_modulation", _detached_modulation):
            wrong = (_gradient(self.reference, self.test) * self.direction).sum().item()
        self.assertGreater(abs(wrong - reverse), 1e-3 * abs(reverse))

    def test_saturated_cumprod_is_built_but_never_differentiated(self):
        # (1 - p) contains exact zeros, and Pc feeds only the strict
        # Pc > 0.5 comparison, so its cumprod backward must never run.
        calls, saturated = [], []

        def observed(reference, test, pool=detection._pool_detection):
            result = detection._detection(reference, test, pool)
            saturated.append((result.probability == 1).any().item())
            if result.pc.requires_grad:
                result.pc.register_hook(lambda grad: calls.append(grad))
            return result

        x = self.test.clone().requires_grad_()
        with patch.object(batch, "_detection", observed), torch.autograd.set_detect_anomaly(True):
            raw = _raw(self.reference, x)
            raw.backward()
        self.assertTrue(any(saturated))
        self.assertEqual(calls, [])
        # Structural: observing an unused tensor does not alter the backward graph.
        self.assertTrue(torch.equal(x.grad, self.gradient.detach()))
        # Control: the same hook fires when Pc itself is differentiated.
        # Single-zero-factor cumprod derivatives and finiteness are checked in
        # StageDerivatives under "pooled Pc with a saturated band".
        reference = torch.full((1, 109), 1e8, dtype=torch.float64)
        test = reference.clone().requires_grad_()
        result = observed(reference, test * torch.linspace(1, 1e-6, 109, dtype=torch.float64))
        result.pc.backward()
        self.assertEqual(len(calls), 1)

    def test_double_backward_matches_differenced_gradient(self):
        # Steps of 1e-3 and 1e-4 counts along this direction cross no branch
        # (we observed a stable difference from 1e-2 down to 1e-6). On other
        # inputs a truncation crossing breaks larger steps, so we keep them small.
        v = self.direction
        hessian_vector, = torch.autograd.grad((self.gradient * v).sum(), self.x, retain_graph=True)
        self.assertTrue(torch.isfinite(hessian_vector).all())
        curvature = (hessian_vector * v).sum().item()
        self.assertNotEqual(curvature, 0)
        for h in (1e-3, 1e-4):
            value = (_directional(lambda t: _gradient(self.reference, t), self.test, v, h) * v).sum().item()
            self.assertAlmostEqual(value, curvature, delta=1e-6 * abs(curvature))
        # Control: curvature from a graph without the carried modulation state.
        x = self.test.clone().requires_grad_()
        with patch.object(batch, "_modulation", _detached_modulation):
            wrong, = torch.autograd.grad(_raw(self.reference, x), x, create_graph=True)
        wrong = (torch.autograd.grad((wrong * v).sum(), x)[0] * v).sum().item()
        self.assertGreater(abs(wrong - curvature), 1e-3 * abs(curvature))


class GradientContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reference, test, _ = _pair(43, channels=2)
        cls.target = reference.double()[None] / 32768
        cls.preds = (test[None] / 32768).clamp(-1, 1)
        x = cls.preds.clone().requires_grad_()
        cls.scores = twof.two_f_model(x, cls.target, channel_dim=-2)
        cls.gradient, = torch.autograd.grad(cls.scores.sum(), x)

    def _call(self, preds, target=None):
        return twof.two_f_model(preds, self.target if target is None else target, channel_dim=-2)

    def test_score_is_interior(self):
        self.assertTrue(((self.scores > 0) & (self.scores < 100)).all())

    def test_target_receives_no_gradient(self):
        # The normalized target is fixed. Requesting its gradient raises
        # the standard unused-input error; allow_unused returns None.
        x = self.preds.clone().requires_grad_()
        target = self.target.clone().requires_grad_()
        value = self._call(x, target).sum()
        with self.assertRaisesRegex(RuntimeError, "not have been used in the graph"):
            torch.autograd.grad(value, target, retain_graph=True)
        self.assertIsNone(torch.autograd.grad(value, target, allow_unused=True, retain_graph=True)[0])
        value.backward()
        self.assertIsNone(target.grad)
        # Structural: identical float64 operands and backward graph (target is unused).
        self.assertTrue(torch.equal(x.grad, self.gradient))

    def test_leaf_accumulation_retain_graph_and_non_leaf(self):
        leaf = self.preds.clone().requires_grad_()
        value = self._call(leaf * 1).sum()
        value.backward(retain_graph=True)
        value.backward()
        # Structural: exact float64 accumulation (g + g == 2 * g; 2 * g + g == 3 * g).
        self.assertTrue(torch.equal(leaf.grad, 2 * self.gradient))
        with self.assertRaisesRegex(RuntimeError, "backward through the graph a second time"):
            value.backward()
        self._call(leaf).sum().backward()
        self.assertTrue(torch.equal(leaf.grad, 3 * self.gradient))

    def test_bitwise_repeatable_across_calls_and_threads(self):
        # OBSERVED: bitwise equality across CPU thread counts holds by observation
        # on the current kernels rather than structural guarantee (same-thread
        # repeats execute identical operands and graph). It once failed at eight
        # threads: https://github.com/turian/torch2fmodel/issues/373
        threads = torch.get_num_threads()
        try:
            for count in (1, 4, 8):
                torch.set_num_threads(count)
                for _ in range(2):
                    x = self.preds.clone().requires_grad_()
                    scores = self._call(x)
                    scores.sum().backward()
                    self.assertTrue(torch.equal(scores.detach(), self.scores))
                    self.assertTrue(torch.equal(x.grad, self.gradient), f"threads={count}")
        finally:
            torch.set_num_threads(threads)
        # Control: one ulp in one read sample changes the gradient bits.
        x = self.preds.clone()
        x[0, 0, 5000] = x[0, 0, 5000].nextafter(torch.tensor(1.0, dtype=torch.float64))
        x.requires_grad_()
        self._call(x).sum().backward()
        self.assertFalse(torch.equal(x.grad, self.gradient))

    def test_functional_transforms(self):
        # grad, vjp and jacrev agree with autograd; vmap is rejected by
        # torch2fmodel with its own RuntimeError pointing to batched entry points.
        # Structural: torch.func transforms run the same float64 operands and backward graph.
        loss = torch.func.grad(lambda p: self._call(p).sum())
        self.assertTrue(torch.equal(loss(self.preds), self.gradient))
        primal, vjp = torch.func.vjp(self._call, self.preds)
        self.assertTrue(torch.equal(primal, self.scores))
        self.assertTrue(torch.equal(vjp(torch.ones_like(primal))[0], self.gradient))
        jacobian = torch.func.jacrev(self._call)(self.preds)
        self.assertTrue(torch.equal(jacobian[0], self.gradient))
        vmap_error = r"torch\.func\.vmap.*two_f_model_details"
        with self.assertRaisesRegex(RuntimeError, vmap_error):
            torch.func.vmap(lambda p: twof.two_f_model(p, self.target[0], channel_dim=-2))(self.preds)
        with self.assertRaisesRegex(RuntimeError, vmap_error):
            torch.func.vmap(lambda t: twof.two_f_model(self.preds[0], t, channel_dim=-2))(self.target)
        with self.assertRaisesRegex(RuntimeError, vmap_error):
            torch.func.vmap(torch.func.grad(
                lambda p: twof.two_f_model(p, self.target[0], channel_dim=-2)))(self.preds)
        # One retained frame keeps the dense Hessian small.
        short_target, short_preds = self.target[0, 0, :1024], self.preds[0, 0, :1024]
        hessian = torch.func.hessian(lambda p: twof.two_f_model(p, short_target))(short_preds)
        self.assertTrue(torch.isfinite(hessian).all())
        self.assertGreater(hessian.abs().max().item(), 0)
        torch.testing.assert_close(hessian, hessian.T, rtol=0, atol=1e-9 * hessian.abs().max().item())

    @unittest.skipUnless(
        importlib.util.find_spec("torchmetrics") is not None,
        "requires torch2fmodel[metrics]",
    )
    def test_metric_value_graph_and_transforms(self):
        # The returned mean carries the batch gradient; update builds no graph.
        # Use two distinct rows so the mean and sum differ in both value and gradient.
        reference2, test2, _ = _pair(47, channels=2)
        target = torch.cat((self.target, reference2.double()[None] / 32768), dim=0)
        preds = torch.cat((self.preds, (test2[None] / 32768).clamp(-1, 1)), dim=0)
        ref_x = preds.clone().requires_grad_()
        scores = self._call(ref_x, target)
        self.assertEqual(scores.shape, (2,))
        sum_gradient, = torch.autograd.grad(scores.sum(), ref_x)

        metric = twof.TwoFModel(channel_dim=-2)
        x = preds.clone().requires_grad_()
        value = metric(x, target)
        self.assertIsNone(metric.update(x, target))
        self.assertFalse(metric.sum_score.requires_grad)
        value.backward()
        # Structural: dividing the two-row float64 sum by 2 shifts the exponent exactly.
        self.assertTrue(torch.equal(value.detach(), scores.mean()))
        self.assertFalse(torch.equal(value.detach(), scores.sum()))
        self.assertTrue(torch.equal(x.grad, sum_gradient / scores.numel()))
        self.assertFalse(torch.equal(x.grad, sum_gradient))
        # TwoFModel is stateful and is not a torch.func transform target;
        # callers use two_f_model (or score_batch) instead.
        before = (metric.sum_score.clone(), metric.total.clone(), metric.update_count)
        metric_func_error = r"Use functional two_f_model\(\) inside torch\.func transforms"
        with self.assertRaisesRegex(RuntimeError, metric_func_error):
            torch.func.grad(lambda p: metric(p, target))(preds)
        with self.assertRaisesRegex(RuntimeError, metric_func_error):
            torch.func.vmap(lambda p: metric(p, target[0]))(preds)
        self.assertTrue(
            torch.equal(metric.sum_score, before[0])
            and torch.equal(metric.total, before[1])
            and metric.update_count == before[2]
        )
        # Structural: functional grad of the same mean runs the same backward graph.
        functional_grad = torch.func.grad(lambda p: self._call(p, target).mean())(preds)
        self.assertTrue(torch.equal(functional_grad, x.grad))


if __name__ == "__main__":
    unittest.main()
