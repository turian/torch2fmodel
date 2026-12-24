"""Direction and liveness of waveform gradients on ordinary degradations.

Expected failures name the issue that tracks each defect. Each has a passing
control that shows the same assertion can hold.
"""
import math
import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, modulation

DECIBEL = 10 ** (1 / 20)


def _noise(samples, seed, scale=0.1):
    rng = torch.Generator().manual_seed(seed)
    return (torch.randn(samples, generator=rng, dtype=torch.float64) * scale).clamp(-1, 1)


def _gain_slope(preds, target, **kwargs):
    """Score and its derivative with respect to log gain, from autograd."""
    x = preds.clone().requires_grad_()
    score = twof.two_f_model(x, target, **kwargs)
    grad, = torch.autograd.grad(score, x)
    return score.item(), (grad * preds).sum().item(), grad


def _score(preds, target, **kwargs):
    with torch.no_grad():
        return twof.two_f_model(preds, target, **kwargs).item()


def _cosine(a, b):
    return ((a * b).sum() / (a.norm() * b.norm())).item()


def _straight_through_trunc():
    trunc = torch.trunc

    def straight_through(x):
        return x + (trunc(x) - x).detach()

    return patch.object(torch, "trunc", straight_through)


class LevelDirection(unittest.TestCase):
    # Fewer than 24 retained frames: no modulation frame, so ADBB alone moves the score.
    target = _noise(8192, 0)

    def _run_ascent(self):
        preds = (self.target * 10 ** (-6 / 20)).requires_grad_()
        optimizer = torch.optim.Adam([preds], lr=3e-5)
        scores, errors = [], []
        for _ in range(41):
            score = twof.two_f_model(preds, self.target)
            scores.append(score.item())
            errors.append((preds.detach() - self.target).norm().item())
            optimizer.zero_grad()
            (-score).backward()
            optimizer.step()
        return scores, errors

    def test_level_step_raises_score_while_local_slope_falls(self):
        # The forward score is a sawtooth in level: within a truncation cell it
        # falls as the level rises, and it jumps up when a band changes cell.
        # Autograd matches the local slope, so the expected failure below comes
        # from a negative true derivative, not from a wrong backward. A
        # straight-through estimator would change this last assertion.
        for decibels in (1, 3, 6, 12):
            preds = self.target * 10 ** (-decibels / 20)
            base = _score(preds, self.target)
            step = _score(preds * DECIBEL, self.target) - base
            eps = 1e-6
            local = (_score(preds * (1 + eps), self.target)
                     - _score(preds * (1 - eps), self.target)) / (2 * eps)
            print(f"-{decibels} dB: score {base:.4f}, +1 dB secant {step:.4f}, local slope {local:.5f}")
            self.assertGreater(step, 0.5)
            self.assertLess(local, -1)
            _, slope, _ = _gain_slope(preds, self.target)
            self.assertAlmostEqual(slope, local, delta=1e-6 * abs(local))

    @unittest.expectedFailure  # https://github.com/turian/torch2fmodel/issues/333
    def test_level_gradient_points_toward_reference(self):
        for decibels in (1, 3, 6, 12):
            _, slope, _ = _gain_slope(self.target * 10 ** (-decibels / 20), self.target)
            self.assertGreater(slope, 0, f"-{decibels} dB")

    def test_straight_through_trunc_restores_level_direction(self):
        # Control for the expected failure: the same assertion holds once the
        # truncation passes the level difference through to backward.
        preds = self.target * 10 ** (-6 / 20)
        score, product, _ = _gain_slope(preds, self.target)
        with _straight_through_trunc():
            same, slope, _ = _gain_slope(preds, self.target)
        self.assertEqual(same, score)
        self.assertLess(product, 0)
        self.assertGreater(slope, 0)

    @unittest.expectedFailure  # https://github.com/turian/torch2fmodel/issues/333
    def test_score_ascent_approaches_reference(self):
        scores, errors = self._run_ascent()
        print("ascent score", scores[0], scores[-1], "error", errors[0], errors[-1])
        self.assertGreater(scores[-1], scores[0])
        self.assertLess(errors[-1], errors[0])

    def test_straight_through_trunc_restores_score_ascent(self):
        # Control for the ascent expected failure: running the same ascent
        # under straight-through trunc keeps step-0 score unchanged while
        # raising the score and lowering the error to the reference.
        start = _score(self.target * 10 ** (-6 / 20), self.target)
        with _straight_through_trunc():
            scores, errors = self._run_ascent()
        print("straight-through ascent score", scores[0], scores[-1], "error", errors[0], errors[-1])
        self.assertEqual(scores[0], start)
        self.assertGreater(scores[-1], scores[0])
        self.assertLess(errors[-1], errors[0])


class DeadZones(unittest.TestCase):
    def test_clipped_plateau_and_raw_maximum_away_from_reference(self):
        # https://github.com/turian/torch2fmodel/issues/333
        n = 32768
        rng = torch.Generator().manual_seed(1)
        t = torch.arange(n, dtype=torch.float64) / 48000
        shaped = torch.nn.functional.avg_pool1d(
            torch.randn(1, n + 7, generator=rng, dtype=torch.float64), 8, 1)[0]
        target = shaped / shaped.abs().max() * 0.25 * (0.6 + 0.4 * torch.sin(8 * math.pi * t))
        target = (target * 32768).round() / 32768
        rms, peak = target.square().mean().sqrt(), target.abs().max()

        def raw(preds):
            pcm = (target * 32768).round().short()[None, None]
            counts = (preds * 32768)[None, None].requires_grad_()
            value = batch.score_batch(pcm, counts).raw[0]
            grad, = torch.autograd.grad(value, counts)
            return value.item(), grad

        identity, identity_grad = raw(target)
        self.assertEqual(identity_grad.count_nonzero().item(), 0)
        degraded = {
            "noise at 35 dB SNR": target + torch.randn(n, generator=rng, dtype=torch.float64)
            * rms * 10 ** (-35 / 20),
            "clipped at 70% of peak": target.clamp(-0.7 * peak, 0.7 * peak),
        }
        for name, preds in degraded.items():
            score, _, grad = _gain_slope(preds, target)
            value, raw_grad = raw(preds)
            print(f"{name}: clipped {score}, raw {value:.3f}, identity raw {identity:.3f}")
            self.assertEqual(score, 100)
            self.assertEqual(grad.count_nonzero().item(), 0)
            self.assertGreater(raw_grad.abs().max().item(), 0)
        # Detected frames whose level differences all truncate to zero take
        # McGill's ADBB = -0.5 branch, which scores above the reference itself.
        pcm = (target * 32768).round().short()[None, None]
        for preds in (target * 10 ** (-0.5 / 20), degraded["clipped at 70% of peak"]):
            value, _ = raw(preds)
            self.assertGreater(value, identity + 5)
            with torch.no_grad():
                self.assertEqual(batch.features_batch(pcm, (preds * 32768)[None, None]).adb_b.item(), -0.5)

    def test_positive_saturation_passes_its_zero_derivative(self):
        # The score is flat for a sample in (32767/32768, 1]:
        # https://github.com/turian/torch2fmodel/issues/554
        # clamp_max would make the derivative at exactly 32767/32768 depend on the Torch version.
        target = _noise(8192, 0)
        cap, h = 32767 / 32768, 1e-7
        others = torch.arange(8192) != 4000

        def sample(value):
            preds = target.clone()
            preds[4000], preds[4100] = value, -1.0
            return preds

        def derivatives(preds):
            """Score, gradient, second derivatives of samples 4000 and 4100, and the forward-mode checks."""
            score, _, grad = _gain_slope(preds, target)
            x = preds.clone().requires_grad_()
            first, = torch.autograd.grad(twof.two_f_model(x, target), x, create_graph=True)
            second = torch.stack([torch.autograd.grad(first[i], x, retain_graph=True)[0] for i in (4000, 4100)])
            unit = torch.zeros_like(preds)
            unit[4000] = 1.0
            _, tangent = torch.func.jvp(lambda v: twof.two_f_model(v, target), (preds,), (unit,))
            _, over = torch.func.jvp(torch.func.grad(lambda v: twof.two_f_model(v, target)), (preds,), (unit,))
            return score, grad, second, tangent.item(), over

        # Both range ends, 32767/32768 and -1, pass their one-sided inward derivative.
        cap_score, cap_grad, cap_second, *_ = derivatives(sample(cap))
        for index, inward in ((4000, -h), (4100, h)):
            moved = sample(cap)
            moved[index] += inward
            slope = (_score(moved, target) - cap_score) / inward
            self.assertGreater(slope * inward, 0)
            self.assertAlmostEqual(cap_grad[index].item(), slope, delta=1e-5 * abs(slope))

        for value in (math.nextafter(cap, 0), cap):
            with self.subTest(positive_sample=value):
                _, grad, second, tangent, over = derivatives(sample(value))
                torch.testing.assert_close(grad, cap_grad, rtol=1e-9, atol=1e-12)
                self.assertAlmostEqual(tangent, cap_grad[4000].item(), delta=1e-9 * abs(cap_grad[4000].item()))
                self.assertNotEqual(second[0, 4000].item(), 0)
                scale = second[0].abs().max().item()
                torch.testing.assert_close(second[0], cap_second[0], rtol=0, atol=1e-6 * scale)
                torch.testing.assert_close(over, second[0], rtol=0, atol=1e-6 * scale)

        for value, steps in ((math.nextafter(cap, 1), (h,)), (0.99999, (-h, h)), (1.0, (-h,))):
            with self.subTest(positive_sample=value):
                score, grad, second, tangent, over = derivatives(sample(value))
                # Projecting onto [-1, 32767/32768] therefore changes no score.
                self.assertEqual(score, cap_score)
                for step in steps:
                    self.assertEqual(_score(sample(value + step), target), score)
                self.assertEqual(grad[4000].item(), 0)
                self.assertTrue(torch.equal(grad[others], cap_grad[others]))
                self.assertEqual(tangent, 0)
                self.assertEqual(second[0].count_nonzero().item(), 0)
                self.assertEqual(over.count_nonzero().item(), 0)
                self.assertEqual(second[1, 4000].item(), 0)
                self.assertTrue(torch.equal(second[1, others], cap_second[1, others]))

        # The same rule holds for other dtypes and layouts.
        for name, shape, dtype, channel_dim in (("float32", (8192,), torch.float32, None),
                                                ("stereo", (2, 8192), torch.float64, 0),
                                                ("batch", (2, 8192), torch.float64, None)):
            with self.subTest(name):
                reference = _noise(shape, 1).to(dtype)
                at_cap = reference.clone()
                at_cap[..., 4000:4010] = cap
                full_scale = at_cap.clone()
                full_scale[..., 4000:4010] = 1
                grads = []
                for preds in (at_cap, full_scale):
                    x = preds.requires_grad_()
                    grads.append(torch.autograd.grad(twof.two_f_model(x, reference, channel_dim=channel_dim).sum(), x)[0])
                top = full_scale > cap
                self.assertTrue((grads[0][top] != 0).all())
                self.assertEqual(grads[1][top].count_nonzero().item(), 0)
                self.assertTrue(torch.equal(grads[1][~top], grads[0][~top]))


def _tie_aware_modulation(ref_es, test_es, ref_state, test_state, retention, noise_weight):
    # Variant of modulation._modulation_detached whose test-stream envelope abs
    # passes no gradient at a near tie. The forward value is unchanged.
    with torch.no_grad():
        ref_pattern, next_ref = modulation._modulation_stream(ref_es, ref_state, retention)
        ref_average = next_ref.average
        weight = (ref_average / (ref_average + noise_weight)).cumsum(-1)[..., -1]
    frames_per_second = 48000 / 1024
    update = 1 - retention
    compressed = test_es.pow(0.3)
    delta = compressed - test_state.compressed
    tie = delta.abs() <= 1e-9 * compressed
    difference = torch.where(tie, delta.abs().detach(), delta.abs())
    change = retention * test_state.change + (update * frames_per_second) * difference
    average = retention * test_state.average + update * compressed
    test_pattern = change / (1 + average / 0.3)
    next_test = modulation.ModulationState(compressed, change, average)
    diff = (test_pattern - ref_pattern).abs() / (1 + ref_pattern)
    value = (100 / 109) * diff.cumsum(-1)[..., -1]
    return value, weight, ref_pattern, test_pattern, next_ref, next_test


class HopPeriodic(unittest.TestCase):
    # 750 Hz repeats every 64 samples, so every 1,024-sample hop sees the same
    # frame. At this prediction every interior frame-to-frame change entering
    # the first abs in modulation._modulation is exactly zero: the point sits
    # on the kink of abs, which passes its zero subgradient. The 1e-12
    # perturbation makes those changes hundreds of times machine epsilon relative
    # to the compressed excitation, with signs that follow the perturbation.
    # Autograd is correct on each side; the gradient jumps across the kink.
    # Rounding decides nothing here, so the witness is deterministic.
    n = 32768
    t = torch.arange(n, dtype=torch.float64) / 48000

    def _gradients(self, hz):
        target = (0.3 * torch.sin(2 * math.pi * hz * self.t) * 32768).round() / 32768
        preds = target * 0.5
        rng = torch.Generator().manual_seed(3)
        nearby = preds * (1 + 1e-12 * torch.randn(self.n, generator=rng, dtype=torch.float64))
        return _gain_slope(preds, target)[2], _gain_slope(nearby, target)[2]

    # We accept this limit and keep PyTorch's gradient. See the linked measurements.
    @unittest.expectedFailure  # https://github.com/turian/torch2fmodel/issues/335
    def test_gradient_is_continuous_at_hop_periodic_prediction(self):
        here, nearby = self._gradients(750.0)
        print("hop-periodic gradient cosine", _cosine(here, nearby), here.norm().item(), nearby.norm().item())
        self.assertGreater(_cosine(here, nearby), 0.99)

    def test_controls_for_hop_periodic_kink(self):
        here, nearby = self._gradients(751.0)
        self.assertGreater(_cosine(here, nearby), 0.99)
        target = (0.3 * torch.sin(2 * math.pi * 750 * self.t) * 32768).round() / 32768
        product = _score(target * 0.5, target)
        with patch.object(batch, "_modulation", _tie_aware_modulation):
            self.assertEqual(_score(target * 0.5, target), product)
            here, nearby = self._gradients(750.0)
        self.assertGreater(_cosine(here, nearby), 0.99)


class ChannelTies(unittest.TestCase):
    def test_duplicated_stereo_splits_the_mono_gradient(self):
        target = _noise(8192, 0)
        preds = target * 0.5
        mono, _, mono_grad = _gain_slope(preds, target)
        pair, pair_target = preds.expand(2, -1), target.expand(2, -1)
        stereo, _, grad = _gain_slope(pair, pair_target, channel_dim=0)
        self.assertAlmostEqual(stereo, mono, delta=1e-9)
        torch.testing.assert_close(grad[0], grad[1], rtol=1e-9, atol=1e-12)
        torch.testing.assert_close(grad.sum(0), mono_grad, rtol=1e-9, atol=1e-12)
        # Neither one-sided derivative along a left-only gain equals the split.
        left = torch.zeros_like(pair)
        left[0] = preds
        split = (grad * left).sum().item()
        h = 1e-6
        up = (_score(pair + h * left, pair_target, channel_dim=0) - stereo) / h
        down = (stereo - _score(pair - h * left, pair_target, channel_dim=0)) / h
        print("left-only slope: autograd, up, down", split, up, down)
        self.assertAlmostEqual(up, 2 * split, delta=1e-3 * abs(split))
        self.assertAlmostEqual(down, 0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
