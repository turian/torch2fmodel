"""Check the straight-through surrogate gradient against the experiment that supports it.

https://github.com/turian/torch2fmodel/issues/550
"""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import inspect
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

import torch2fmodel as twof
from torch2fmodel import batch, experimental
from torch2fmodel.experimental import two_f_model_details_straight_through as surrogate

same_bits = runpy.run_path(str(Path(__file__).with_name("_bitwise.py")))["same_bits"]
released = twof.two_f_model_details

# 28 whole frames, so frames 24 to 27 count toward the modulation feature.
SAMPLES = 29 * 1024
# Rounding moves these gradients by far less than this share of their largest value.
# The surrogate moves them by more than 1% in norm.
RELATIVE = 1e-9


@contextlib.contextmanager
def experiment_truncation():
    """The surrogate exactly as the real-audio experiment defined it, in its descend.py."""
    original = torch.trunc

    def straight_through(v):
        return v + (original(v) - v).detach()

    torch.trunc = straight_through
    try:
        yield
    finally:
        torch.trunc = original


def experiment(**kwargs):
    with experiment_truncation():
        return released(**kwargs)


def _noise(shape, seed, scale=0.1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float64) * scale).clamp(-1, 1)


def _stereo_batch():
    """Four stereo pairs: active, short, silent and late, so rows leave and enter the batch."""
    target = _noise((4, 2, SAMPLES), 550)
    target[1, :, 12000:] = 0
    target[2] = 0
    target[3, :, :9000] = 0
    return target, (0.6 * target + _noise(target.shape, 551, 0.01)).clamp(-1, 1)


def _gradient(score, target, preds, **kwargs):
    x = preds.clone().requires_grad_()
    gradient, = torch.autograd.grad(score(reference=target, degraded=x, **kwargs).raw.sum(), x)
    return gradient


def _curvature(score, target, preds, direction, **kwargs):
    x = preds.clone().requires_grad_()
    slope, = torch.autograd.grad(score(reference=target, degraded=x, **kwargs).raw.sum(), x, create_graph=True)
    product, = torch.autograd.grad((slope * direction).sum(), x)
    return product


class StraightThrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.preds = _stereo_batch()

    def assertClose(self, actual, expected, relative=RELATIVE):
        torch.testing.assert_close(actual, expected, rtol=0, atol=relative * expected.abs().max().item())

    def assertFar(self, actual, expected):
        self.assertGreater((actual - expected).norm().item(), 0.01 * expected.norm().item())

    def test_it_is_named_as_a_surrogate_and_stays_out_of_the_stable_api(self):
        self.assertEqual(experimental.__all__, ["two_f_model_details_straight_through"])
        self.assertIn("surrogate gradient", surrogate.__doc__.splitlines()[0])
        self.assertNotIn(surrogate.__name__, dir(twof))
        stable = dict(inspect.signature(released).parameters)
        del stable["return_coverage"]
        self.assertEqual(dict(inspect.signature(surrogate).parameters), stable)

    def test_gradient_is_bitwise_the_one_in_the_experiment(self):
        # The experiment put 24,576 fixed samples before a 16,384-sample excerpt.
        context, target = _noise(24576, 1), _noise(16384, 2)
        kinds = {
            "attenuation": target * 10 ** (-6 / 20),
            "noise": (target + _noise(16384, 3, 0.01)).clamp(-1, 1),
            "clipping": target.clamp(-0.1, 0.1),
        }
        for kind, start in kinds.items():
            with self.subTest(kind):
                gradients = {}
                for score in (surrogate, experiment, released):
                    x = start.clone().requires_grad_()
                    details = score(reference=torch.cat((context, target)), degraded=torch.cat((context, x)))
                    self.assertGreater(details.avg_mod_diff_1b.item(), 0)
                    gradients[score], = torch.autograd.grad(details.raw, x)
                self.assertTrue(same_bits(gradients[surrogate], gradients[experiment]))
                if kind == "noise":
                    # Every band is within 1 dB, so there is nothing to pass through.
                    self.assertTrue(same_bits(gradients[surrogate], gradients[released]))
                else:
                    self.assertFar(gradients[surrogate], gradients[released])
        # Second derivatives, stereo and unequal rows too.
        args = self.target, self.preds
        self.assertTrue(same_bits(_gradient(surrogate, *args, channel_dim=1), _gradient(experiment, *args, channel_dim=1)))
        direction = _noise(self.preds.shape, 4)
        self.assertTrue(same_bits(_curvature(surrogate, *args, direction, channel_dim=1),
                                  _curvature(experiment, *args, direction, channel_dim=1)))

    def test_every_output_is_bitwise_the_released_one(self):
        for dtype in (torch.float32, torch.float64):
            for options in ({}, {"channel_dim": 1}, {"channel_dim": 1, "chunk_frames": 1}, {"chunk_frames": 64}):
                with self.subTest(dtype=dtype, **options):
                    pair = dict(reference=self.target.to(dtype), degraded=self.preds.to(dtype).requires_grad_())
                    for name, a, b in zip(twof.TwoFModelDetails._fields, surrogate(**pair, **options),
                                          released(**pair, **options), strict=True):
                        self.assertTrue(same_bits(a, b), name)

    def test_finite_differences_match_the_released_gradient_only(self):
        # Fewer than 24 frames, so only the truncated feature moves the score.
        target = _noise(8192, 0)
        preds, eps = target * 10 ** (-6 / 20), 1e-6
        cells, detect = [], batch._detection

        def record(*args, **kwargs):
            result = detect(*args, **kwargs)
            cells.append(result.trunc_db)
            return result

        with torch.no_grad(), patch.object(batch, "_detection", record):
            up, down = (released(reference=target, degraded=preds * (1 + e)).raw.item() for e in (eps, -eps))
        self.assertTrue(torch.equal(*cells), "the step must stay inside every truncation cell")
        slope = (up - down) / (2 * eps)
        true, trained = ((_gradient(f, target, preds) * preds).sum().item() for f in (released, surrogate))
        self.assertLess(slope, -1)
        self.assertAlmostEqual(true, slope, delta=1e-6 * abs(slope))
        self.assertGreater(trained, 1)

    def test_it_differentiates_the_score_with_truncation_errors_held_fixed(self):
        # This score has no truncation in its derivative, so finite differences can check
        # both orders without using the code under test.
        target, preds = _noise(SAMPLES, 5), _noise(SAMPLES, 6, 0.01) + 0.6 * _noise(SAMPLES, 5)
        errors, trunc = [], torch.trunc
        eps = 1e-8  # A larger step crosses a sign change in the modulation feature.
        options = dict(chunk_frames=64)

        def record(v):
            errors.append(trunc(v) - v)
            return trunc(v)

        with torch.no_grad(), patch.object(torch, "trunc", record):
            released(reference=target, degraded=preds, **options)
        error, = errors
        for direction in (preds, _noise(SAMPLES, 7)):
            with patch.object(torch, "trunc", lambda v: v + error):
                with torch.no_grad():
                    up, down = (released(reference=target, degraded=preds + e * direction, **options).raw.item()
                                for e in (eps, -eps))
                bend = (_gradient(released, target, preds + eps * direction, **options)
                        - _gradient(released, target, preds - eps * direction, **options)) / (2 * eps)
            first = (_gradient(surrogate, target, preds, **options) * direction).sum().item()
            self.assertAlmostEqual(first, (up - down) / (2 * eps), delta=1e-5 * abs(first))
            second = _curvature(surrogate, target, preds, direction, **options)
            self.assertClose(second, bend, 1e-4)
            self.assertFar(second, _curvature(released, target, preds, direction, **options))

    def test_batches_chunks_and_stereo_match_single_pairs(self):
        single = torch.stack([_gradient(surrogate, t, p, channel_dim=0) for t, p in zip(self.target, self.preds)])
        self.assertEqual(single[2].count_nonzero().item(), 0)
        for row in (0, 1, 3):
            self.assertFar(single[row], _gradient(released, self.target[row], self.preds[row], channel_dim=0))
        for chunk in (1, 2, 16, 64):
            with self.subTest(chunk=chunk):
                self.assertClose(_gradient(surrogate, self.target, self.preds, channel_dim=1, chunk_frames=chunk), single)
        mono = torch.stack([_gradient(surrogate, t, p) for t, p in zip(self.target[:, 1], self.preds[:, 1])])
        self.assertClose(_gradient(surrogate, self.target, self.preds)[:, 1], mono)

    def test_checkpoints_keep_the_surrogate_with_work_after_the_score(self):
        weight = torch.tensor([0.3, 0.7, 1.1, -0.4], dtype=torch.float64)

        def region(x, w):
            return (surrogate(reference=self.target, degraded=x, channel_dim=1).raw * w.exp()).sin() + w.square()

        def leaves():
            return self.preds.clone().requires_grad_(), weight.clone().requires_grad_()

        vectors = _noise((2, 4), 8, 1.0)
        inputs = leaves()
        plain = region(*inputs)
        expected = [torch.autograd.grad(plain, inputs, v, retain_graph=True) for v in vectors]
        self.assertFar(expected[0][0], torch.autograd.grad(
            (released(reference=self.target, degraded=inputs[0], channel_dim=1).raw * inputs[1].exp()).sin(),
            inputs[0], vectors[0])[0])

        inputs = leaves()
        checkpoint(region, *inputs, use_reentrant=True).backward(vectors[0])
        for x, value in zip(inputs, expected[0], strict=True):
            self.assertTrue(same_bits(x.grad, value))
        for early_stop in (True, False):
            for check in ("default", "none"):
                with self.subTest(early_stop=early_stop, determinism_check=check), set_checkpoint_early_stop(early_stop):
                    def run():
                        inputs = leaves()
                        return checkpoint(region, *inputs, use_reentrant=False, determinism_check=check), inputs

                    out, inputs = run()
                    for actual, value in zip(torch.autograd.grad(out, inputs, vectors[0]), expected[0], strict=True):
                        self.assertTrue(same_bits(actual, value))
                    # Here the recomputation runs under vmap.
                    out, inputs = run()
                    mapped = torch.func.vmap(lambda v: torch.autograd.grad(out, inputs, v))(vectors)
                    for actual, *rows in zip(mapped, *expected, strict=True):
                        self.assertClose(actual, torch.stack(rows))

        direction = _noise(self.preds.shape, 9)
        x = self.preds.clone().requires_grad_()
        out = checkpoint(lambda x: surrogate(reference=self.target, degraded=x, channel_dim=1).raw, x, use_reentrant=False)
        slope, = torch.autograd.grad(out.sum(), x, create_graph=True)
        product, = torch.autograd.grad((slope * direction).sum(), x)
        self.assertClose(product, _curvature(surrogate, self.target, self.preds, direction, channel_dim=1))

    def test_full_scale_samples_get_zero_gradient_unlike_in_the_experiment(self):
        # The experiment ran when samples above 32767/32768 took the slope at 32767/32768.
        cap = 32767 / 32768
        target = _noise(SAMPLES, 5, 0.3)
        preds = (2 * target).clamp(-1, 1)
        at_cap = preds.clamp(max=cap)
        top = preds > cap
        self.assertGreater(top.sum().item(), 100)
        for name, a, b in zip(twof.TwoFModelDetails._fields, surrogate(reference=target, degraded=preds),
                              surrogate(reference=target, degraded=at_cap), strict=True):
            self.assertTrue(same_bits(a, b), name)
        got, old_rule = _gradient(surrogate, target, preds), _gradient(experiment, target, at_cap)
        self.assertEqual(got[top].count_nonzero().item(), 0)
        self.assertTrue(same_bits(got[~top], old_rule[~top]))
        self.assertTrue((old_rule[top] != 0).any())
        self.assertFar(got, _gradient(released, target, preds))
        direction = _noise(SAMPLES, 6)
        curvature = _curvature(surrogate, target, preds, direction)
        self.assertEqual(curvature[top].count_nonzero().item(), 0)
        self.assertGreater(curvature[~top].count_nonzero().item(), 0)

    def test_torch_func_matches_backward_and_unsupported_vmap_raises(self):
        target, preds = self.target[0, 0], self.preds[0, 0]

        def raw(x):
            return surrogate(reference=target, degraded=x).raw

        self.assertTrue(same_bits(torch.func.grad(raw)(preds), _gradient(surrogate, target, preds)))
        with self.assertRaisesRegex(RuntimeError, "vmap"):
            torch.func.vmap(raw)(preds.expand(2, -1))
        # Below, vmap runs over a weight and the scorer sees one unbatched waveform.
        weights, x = torch.tensor([1.0, -2.0], dtype=torch.float64), preds.clone().requires_grad_()
        gradient = _gradient(surrogate, target, preds)
        mapped = torch.func.vmap(lambda w: torch.func.grad(lambda x: w * raw(x))(preds))(weights)
        self.assertClose(mapped, weights[:, None] * gradient)
        with torch.no_grad():
            self.assertTrue(same_bits(torch.func.vmap(lambda w: w * raw(x))(weights), weights * raw(x)))
        # x is differentiated outside vmap.
        want = weights.sum() * gradient
        self.assertClose(torch.autograd.grad(torch.func.vmap(lambda w: w * raw(x))(weights).sum(), x)[0], want)
        # PyTorch may refuse this with a checkpoint, but it must never return a wrong gradient.
        # Under python -O, Torch 2.8.0 skips its own assertion and raises TypeError.
        try:
            mapped = torch.func.vmap(
                lambda w: w * checkpoint(raw, x, use_reentrant=False, determinism_check="none"))(weights)
            got = torch.autograd.grad(mapped.sum(), x)[0]
        except (RuntimeError, AssertionError, TypeError):
            return
        self.assertClose(got, want)

    def test_a_released_call_during_a_surrogate_call_keeps_its_own_gradient(self):
        args = self.target[0], self.preds[0]
        want = {f: _gradient(f, *args, channel_dim=0) for f in (released, surrogate)}
        power, inner = batch._frame_power, []

        def interrupt(*a, **k):
            if not inner:
                inner.append(None)
                with ThreadPoolExecutor(1) as pool:
                    inner[0] = pool.submit(_gradient, other, *args, channel_dim=0).result()
            return power(*a, **k)

        for outer, other in ((surrogate, released), (released, surrogate)):
            inner.clear()
            with patch.object(batch, "_frame_power", interrupt):
                got = _gradient(outer, *args, channel_dim=0)
            self.assertClose(got, want[outer])
            self.assertClose(inner[0], want[other])

    def test_the_released_gradient_survives_a_failed_surrogate_call(self):
        args = self.target[0], self.preds[0]
        want = _gradient(released, *args, channel_dim=0)
        with patch.object(batch, "score_from_features", side_effect=KeyError("planted")), self.assertRaises(KeyError):
            _gradient(surrogate, *args, channel_dim=0)
        with self.assertRaises(ValueError):
            surrogate(reference=self.target, degraded=self.preds * 100)
        self.assertTrue(same_bits(_gradient(released, *args, channel_dim=0), want))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class StraightThroughCuda(unittest.TestCase):
    def test_values_match_released_and_gradient_matches_the_experiment(self):
        target, preds = (v.cuda() for v in _stereo_batch())
        for chunk in (1, 16):
            with self.subTest(chunk=chunk):
                options = dict(channel_dim=1, chunk_frames=chunk)
                for name, a, b in zip(twof.TwoFModelDetails._fields, surrogate(reference=target, degraded=preds, **options),
                                      released(reference=target, degraded=preds, **options), strict=True):
                    self.assertTrue(same_bits(a, b), name)
                got, want, true = (_gradient(f, target, preds, **options) for f in (surrogate, experiment, released))
                torch.testing.assert_close(got, want, rtol=0, atol=RELATIVE * want.abs().max().item())
                self.assertGreater((got - true).norm().item(), 0.01 * true.norm().item())


if __name__ == "__main__":
    unittest.main()
