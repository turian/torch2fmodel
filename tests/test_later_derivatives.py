"""Third derivatives, and second derivatives that go through a double backward."""
from fractions import Fraction
import math
import os
import subprocess
import sys
import unittest

import torch
from torch.autograd import forward_ad

from torch2fmodel import two_f_model_details
from torch2fmodel.detection import mcgill_detection, pool_detection
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.modulation import _SafePow03
from torch2fmodel.reducers import _SafeLog10Mean, _WeightedChannelMean, adb_b, avg_mod_diff_1b


def _noise(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


V = torch.tensor([1.0, -0.5, 0.7], dtype=torch.float64)


def _hvp(function, p, graph=False):
    p = p if graph else p.detach().requires_grad_()
    first, = torch.autograd.grad(function(p), p, create_graph=True)
    return torch.autograd.grad(first @ V, p, create_graph=graph)[0]


def _by_functional_jvp(function, p):
    # functional.jvp is itself a double backward, so this gradient differentiates through one.
    p = p.detach().requires_grad_()
    return torch.autograd.grad(torch.autograd.functional.jvp(function, p, V, create_graph=True)[1], p)[0]


class LaterDerivatives(unittest.TestCase):
    p = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)

    def check(self, function, third=True):
        def close(got, want):
            self.assertGreater(want.norm().item(), 1e-6)
            self.assertLess(((got - want).norm() / want.norm()).item(), 1e-6)

        # The ordinary second derivative agrees with differences of the first. Everything else follows from it.
        def gradient(p):
            p = p.detach().requires_grad_()
            return torch.autograd.grad(function(p), p)[0]

        second = _hvp(function, self.p)
        h = 1e-5
        if third:
            close(second, (gradient(self.p + h * V) - gradient(self.p - h * V)) / (2 * h))
        close(_by_functional_jvp(function, self.p), second)
        if third:
            u = V.flip(0)
            p = self.p.clone().requires_grad_()
            got = torch.autograd.grad(_hvp(function, p, graph=True) @ u, p)[0]
            steps = torch.eye(3, dtype=torch.float64) * h
            close(got, torch.stack([(_hvp(function, p + s) - _hvp(function, p - s)) @ u / (2 * h) for s in steps]))
            # The same through torch.func.
            nested = torch.func.grad(lambda p: torch.func.grad(lambda p: torch.func.grad(function)(p) @ V)(p) @ u)
            close(nested(self.p), got)

            def push(function, direction):
                return lambda p: torch.func.jvp(function, (p,), (direction,))[1]

            close(push(push(torch.func.grad(function), V), u)(self.p), got)
            close(push(push(push(function, V), u), V)(self.p), got @ V)

    def test_each_function(self):
        x, w, c = _noise((2, 6), 1).abs() + 0.3, _noise((2, 6), 2).abs() + 0.3, _noise((2, 6), 3)
        dx, dw = 0.2 * _noise((3, 2, 6), 4), 0.2 * _noise((3, 2, 6), 5)

        def move(base, directions, p):
            step = torch.einsum("i,ijk->jk", p, directions)
            return base + step + step.square() + step**3

        for name, function in (
            ("pow", lambda p: (_SafePow03.apply(move(x, dx, p)) * c).sum()),
            ("log10", lambda p: (_SafeLog10Mean.apply(t := move(x, dx, p), t.detach() / 7).square() * c).sum()),
            ("weighted mean", lambda p: _WeightedChannelMean.apply(move(x, dx, p), move(w, dw, p)).square() @ V[:2]),
            ("weighted mean, values only", lambda p: _WeightedChannelMean.apply(move(x, dx, p), w) @ V[:2]),
            ("weighted mean, weights only", lambda p: _WeightedChannelMean.apply(x, move(w, dw, p)).square() @ V[:2]),
            ("avg_mod_diff_1b", lambda p: avg_mod_diff_1b(move(x, dx, p), move(w, dw, p), warmup_frames=24)),
            ("adb_b", lambda p: adb_b(torch.ones_like(x[0]), move(x, dx, p)[0])),
        ):
            with self.subTest(function=name):
                self.check(function)

    def test_score(self):
        reference = (0.1 * _noise((1, 1, 27 * 1024), 4)).clamp(-1, 1)
        degraded = (0.6 * reference + 0.01 * _noise(reference.shape, 5)).clamp(-1, 1)
        directions = 0.01 * _noise((3, *reference.shape), 7)
        # Differences do not apply to the straight-through surrogate, so we check only its second derivative.
        for scorer, third in ((two_f_model_details, True), (two_f_model_details_straight_through, False)):
            for output in ("raw", "adb_b", "avg_mod_diff_1b"):
                with self.subTest(scorer=scorer.__name__, output=output):
                    self.check(lambda p: getattr(scorer(
                        reference=reference, degraded=degraded + torch.einsum("i,ibct->bct", p, directions),
                        channel_dim=1), output).sum(), third=third)

    def test_zero_factors_keep_their_derivatives(self):
        # A zero weight, and a loss at its exact minimum. The plain formulas are the reference.
        jacrev, jacfwd, hvp = torch.func.jacrev, torch.func.jacfwd, torch.autograd.functional.hvp
        x = _noise((1, 4), 1).abs() + 0.3
        w = torch.tensor([[0.7, 0.0, 1.2, 0.4]], dtype=torch.float64)

        def by_both(mean, a, b, c):
            return a(b(c(lambda t: mean(t[:1], t[1:]).square().sum())))(torch.cat((x, w)))

        for order in ((jacrev, jacrev, jacrev), (jacfwd, jacfwd, jacrev), (jacfwd, jacfwd, jacfwd)):
            with self.subTest(order=[f.__name__ for f in order]):
                got = by_both(_WeightedChannelMean.apply, *order)
                want = by_both(lambda x, w: (x * w).sum(-1) / w.sum(-1), jacrev, jacrev, jacrev)
                torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)

        def through_hvp(power):
            p = x[0].clone().requires_grad_()
            def loss(p):
                return (power(p) - x[0] ** 0.3).square().sum()

            product = hvp(loss, p, torch.ones_like(p), create_graph=True)[1]
            return torch.autograd.grad(product.sum(), p)[0]

        torch.testing.assert_close(through_hvp(_SafePow03.apply), through_hvp(lambda p: p**0.3), rtol=1e-10, atol=1e-10)

    def test_later_derivatives_by_weight_under_saved_tensor_hooks(self):
        # Checkpoints and save_on_cpu use such hooks. torch.func refuses to run under them.
        x, w, dw = _noise((2, 6), 1).abs() + 0.3, _noise((2, 6), 2).abs() + 0.3, 0.2 * _noise((3, 2, 6), 5)

        def loss_of(mean):
            return lambda p: mean(x, w + torch.einsum("i,ijk->jk", p + p**3, dw)).square().sum()

        ours, plain = loss_of(_WeightedChannelMean.apply), loss_of(lambda x, w: (x * w).sum(-1) / w.sum(-1))
        want_second = _hvp(plain, self.p)
        p = self.p.clone().requires_grad_()
        want_third = torch.autograd.grad(_hvp(plain, p, graph=True) @ V, p)[0]
        with torch.autograd.graph.save_on_cpu():
            second = torch.autograd.functional.hvp(ours, self.p, V)[1]
            third = torch.autograd.grad(_hvp(ours, p, graph=True) @ V, p)[0]
        torch.testing.assert_close(second, want_second, rtol=1e-10, atol=0)
        torch.testing.assert_close(third, want_third, rtol=1e-10, atol=0)

    def test_forward_mode_over_a_gradient_without_a_graph(self):
        # Neither gradient below keeps a reverse graph. Forward mode still needs the derivatives of its rules.
        x, w, c = _noise((2, 6), 1).abs() + 0.3, _noise((2, 6), 2).abs() + 0.3, _noise((2, 6), 3)
        dx, dw = 0.2 * _noise((2, 6), 4), 0.2 * _noise((2, 6), 5)

        def pow_by(power):
            return lambda t: (power(t) * c).sum()

        def log_by(log):
            return lambda t: (log(t).square() * c).sum()

        def mean_by(mean):
            return lambda t: mean(t * w, w + t).square().sum()

        for name, ours, plain in (
            ("pow", pow_by(_SafePow03.apply), pow_by(lambda t: t**0.3)),
            ("log10", log_by(lambda t: _SafeLog10Mean.apply(t, t.detach())), log_by(torch.log10)),
            ("weighted mean", mean_by(_WeightedChannelMean.apply), mean_by(lambda x, w: (x * w).sum(-1) / w.sum(-1))),
        ):
            def third(function):
                def second_product(s):
                    pull = torch.func.vjp(torch.func.grad(function), x + s * dx)[1]

                    def pull_back(q):
                        with torch.no_grad():
                            return pull(q * dw)[0]

                    one = torch.ones((), dtype=torch.float64)
                    return torch.func.jvp(pull_back, (0 * one,), (one,))[1]

                return torch.func.jvp(second_product, (torch.zeros((), dtype=torch.float64),),
                                      (torch.ones((), dtype=torch.float64),))[1]

            def batched_second(function):
                with forward_ad.dual_level():
                    t = forward_ad.make_dual(x.clone().requires_grad_(), dx)
                    rows, = torch.autograd.grad(function(t), t, V, is_grads_batched=True)
                    return forward_ad.unpack_dual(rows).tangent

            for check in (third, batched_second):
                with self.subTest(function=name, check=check.__name__):
                    if check is third and name != "pow":  # Our second backward has no forward rule. It must say so.
                        with self.assertRaises(NotImplementedError):
                            check(ours)
                        continue
                    torch.testing.assert_close(check(ours), check(plain), rtol=1e-9, atol=1e-12)

    def test_vmap_of_a_weight_and_reverse_over_forward(self):
        x, w = _noise((2, 6), 1).abs() + 0.3, _noise((2, 6), 2).abs() + 0.3
        x[1] = x[0].flip(0)
        dx, dw = _noise((3, 6), 4), _noise((3, 6), 5)

        def mean(p):
            return _WeightedChannelMean.apply(x + p @ dx, w + 0.3 * (p @ dw)).sum()

        want = torch.func.hessian(mean)(self.p)
        torch.testing.assert_close(torch.func.jacrev(torch.func.jacfwd(mean))(self.p), want, rtol=1e-9, atol=1e-12)
        p = self.p.clone().requires_grad_()
        batched = torch.func.vmap(lambda c: c * mean(p))(V)
        torch.testing.assert_close(torch.autograd.grad(batched.sum(), p)[0], V.sum() * torch.func.grad(mean)(self.p))

    def test_batched_gradient_inside_a_transform_raises(self):
        # This call used to run forever, so it needs its own process and a time limit.
        self.run_script("""
import torch
from torch2fmodel.reducers import adb_b
def rows(p):
    loss = adb_b(torch.ones(3, dtype=torch.float64), p)
    cotangents = torch.ones(2, dtype=torch.float64)
    return torch.autograd.grad(loss, p, cotangents, is_grads_batched=True, create_graph=True)[0]
try:
    torch.func.vjp(rows, torch.tensor([1.2, 0.7, 2.1], dtype=torch.float64))
except RuntimeError as error:
    assert "one at a time" in str(error), error
else:
    raise AssertionError("no error")
""", timeout=60)

    def run_script(self, script, timeout=None):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
        run = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False, timeout=timeout)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_first_call_in_a_process_inside_a_transform(self):
        # The first call builds the constant tables that later calls reuse.
        script = """
import torch
from torch2fmodel import two_f_model_details
reference = 0.1 * torch.randn(27 * 1024, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
def raw(p):
    return two_f_model_details(reference=reference, degraded=reference * (0.6 + 0.1 * p[0]) + 0.01 * p[1]).raw
p = torch.tensor([0.1, 0.2], dtype=torch.float64)
first = torch.func.hessian(raw)(p)
assert first.any()
assert torch.equal(torch.func.hessian(raw)(p), first)
torch.testing.assert_close(torch.func.jacrev(torch.func.jacfwd(raw))(p), first)
torch.func.grad(raw)(p)
"""
        self.run_script(script)

    def test_reverse_over_forward_on_either_side_of_the_reference(self):
        # The degraded signal is quieter in some bands, louder in others and equal in the rest.
        reference = 10.0 ** (2 + _noise((2, 1, 109), 9))
        directions = 0.1 * _noise((3, 2, 1, 109), 10)
        change = 0.3 * _noise(reference.shape, 11)
        change[..., :9] = directions[..., :9] = 0

        def probability(p):
            level = change + torch.einsum("i,ijkl->jkl", p, directions)
            return mcgill_detection(reference, reference * 10**level).probability.sum()

        want = torch.func.hessian(probability)(self.p)
        self.assertGreater(want.norm().item(), 1e-3)
        got = torch.func.jacrev(torch.func.jacfwd(probability))(self.p)
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)

    def test_pooled_probability_with_a_band_at_exactly_one(self):
        steps = torch.zeros((1, 109), dtype=torch.float64)
        for ones in ([3], [3, 7]):
            probability = torch.full((1, 109), 0.01, dtype=torch.float64)
            probability[0, ones] = 1

            def pc(p, probability=probability, ones=ones):
                moved = probability.clone()
                moved[0, ones] = p
                return pool_detection(moved, steps).pc

            # pc = 1 - (1 - p[0]) * ... * 0.99**(109 - len(ones)), at p = 1.
            rest = 0.99 ** (109 - len(ones))
            p = torch.ones(len(ones), dtype=torch.float64)
            gradient = torch.full_like(p, rest if len(ones) == 1 else 0)
            hessian = torch.zeros((2, 2), dtype=torch.float64)
            if len(ones) == 2:
                hessian[0, 1] = hessian[1, 0] = -rest
            hessian = hessian[: len(ones), : len(ones)]
            self.assertEqual(pc(p).item(), 1)
            for first in (torch.func.jacfwd, torch.func.jacrev):
                torch.testing.assert_close(first(pc)(p), gradient)
                for second in (torch.func.jacfwd, torch.func.jacrev):
                    with self.subTest(ones=ones, first=first.__name__, second=second.__name__):
                        torch.testing.assert_close(second(first(pc))(p), hessian)

    def test_detection_gradient_survives_until_its_probability_underflows(self):
        reference = torch.full((1, 1, 109), 1e6, dtype=torch.float64)
        test = (reference * 10**-0.38).requires_grad_()
        detection = mcgill_detection(reference, test)
        exponent = (10 * torch.log10(reference / test) / detection.sensitivity) ** 4
        self.assertTrue(((exponent > 900) & (exponent < 1050)).all(), exponent[0, 0, 0].item())
        self.assertTrue((torch.autograd.grad(detection.probability.sum(), test)[0] < 0).all())

    def test_detection_near_the_smallest_floats(self):
        def seconds(ref, test):
            x = [torch.full((1, 1, 109), v, dtype=torch.float64, requires_grad=True) for v in (ref, test)]
            first = torch.autograd.grad(mcgill_detection(*x).probability[0, 0, 0], x, create_graph=True)
            return [[g[0, 0, 0].item() for g in torch.autograd.grad(f[0, 0, 0], x, retain_graph=True)] for f in first]

        # Probability saturates at 1 here, so every derivative is 0.
        for ref in (1e-307, 1e-300, 1e-200):
            self.assertEqual(seconds(ref, 1e20), [[0, 0], [0, 0]])
        # With both levels below 0 dB the probability is c * abs(log(ref / test))**n, with n = 4 or 6.
        log2, log10 = torch.log(torch.tensor([2.0, 10.0], dtype=torch.float64)).tolist()
        for ref, test, n in ((1e-307, 1e-20, 6), (1e-300, 1e-150, 6), (1e-20, 1e-307, 4), (1e-160, 1e-161, 4)):
            c = log2 * (10 / log10 / 1e30) ** n
            ratio = abs(torch.tensor([ref, test], dtype=torch.float64).log().diff().item())
            want = -c * n * (n - 1) * ratio ** (n - 2) / ref / test
            (_, mixed), (swapped, _) = seconds(ref, test)
            with self.subTest(ref=ref, test=test):
                self.assertAlmostEqual(mixed / want, 1, delta=1e-10)
                self.assertAlmostEqual(swapped / want, 1, delta=1e-10)

    def test_detection_second_derivatives_are_not_nan_at_tiny_excitations(self):
        def probability(reference, test):
            return mcgill_detection(reference.expand(1, 109), test.expand(1, 109)).probability[0, 0]

        # Forward over forward also forms the second derivative of the decibels, 1 / excitation**2,
        # which float64 cannot hold below about 1e-154. The other orders never form it.
        reverse = [(outer, inner) for outer in (torch.func.jacfwd, torch.func.jacrev)
                   for inner in (torch.func.jacfwd, torch.func.jacrev)
                   if torch.func.jacrev in (outer, inner)]
        forward = [(torch.func.jacfwd, torch.func.jacfwd)]
        for tiny, orders in ((1e-150, reverse + forward), (1e-300, reverse), (2.3e-308, reverse)):
            for partner in (tiny, 1.04, 1e20, 1e300):
                values = [torch.tensor(v, dtype=torch.float64) for v in (tiny, partner)]
                for pair in (values, values[::-1]):
                    for outer, inner in orders:
                        hessian = outer(inner(probability, argnums=(0, 1)), argnums=(0, 1))(*pair)
                        with self.subTest(pair=pair, outer=outer.__name__, inner=inner.__name__):
                            self.assertFalse(torch.stack([x for row in hessian for x in row]).isnan().any())

    def test_detection_second_derivatives_at_tiny_excitations_are_exact(self):
        def probability(reference, test):
            return mcgill_detection(reference.expand(1, 109), test.expand(1, 109)).probability[0, 0]

        def double_backward(ref, test):
            x = [v.detach().requires_grad_() for v in (ref, test)]
            first = torch.autograd.grad(probability(*x), x, create_graph=True)
            return [torch.autograd.grad(g, x, retain_graph=True) for g in first]

        def of(outer, inner):
            return outer(inner(probability, argnums=(0, 1)), argnums=(0, 1))

        orders = (("double backward", double_backward),
                  ("reverse over reverse", of(torch.func.jacrev, torch.func.jacrev)),
                  ("forward over reverse", of(torch.func.jacfwd, torch.func.jacrev)),
                  ("reverse over forward", of(torch.func.jacrev, torch.func.jacfwd)))
        log2, log10 = math.log(2), math.log(10)
        # Both levels are below 0 dB, so the probability is c * log(ref / test)**n, with n = 4 or 6.
        for ref, test, n in ((1e-160, 1e-161, 4), (1e-200, 1e-201, 4), (1e-201, 1e-200, 6), (1e-20, 1e-161, 4),
                             (1e-161, 1e-20, 6), (2.3e-308, 1e-20, 6), (1e-20, 2.3e-308, 4)):
            c = log2 * (10 / log10 / 1e30) ** n
            ratio = math.log(ref) - math.log(test)
            common = c * n * ratio ** (n - 2)
            mixed = -common * (n - 1) / ref / test
            want = torch.tensor([[common * (n - 1 - ratio) / ref / ref, mixed],
                                 [mixed, common * (n - 1 + ratio) / test / test]], dtype=torch.float64)
            for name, order in orders:
                rows = order(*(torch.tensor(v, dtype=torch.float64) for v in (ref, test)))
                got = torch.stack([torch.stack(list(row)) for row in rows])
                with self.subTest(ref=ref, test=test, order=name):
                    torch.testing.assert_close(got, want, rtol=1e-9, atol=0)

    def test_detection_first_derivatives_keep_the_bits_of_log10(self):
        from torch2fmodel.reducers import _Log10

        x = 10.0 ** torch.linspace(-307.6, 308.2, 4001, dtype=torch.float64)
        x = torch.cat((x, torch.tensor([5e-324, 1e-310, 1.04, 1.7e308], dtype=torch.float64)))
        for cotangent in (1.0, -3.7e-5, 1e-30, 2.5e300):
            g = torch.full_like(x, cotangent)
            for name, derivative in (
                ("reverse", lambda f: torch.func.vjp(f, x)[1](g)[0]),
                ("forward", lambda f: torch.func.jvp(f, (x,), (g,))[1]),
            ):
                with self.subTest(cotangent=cotangent, mode=name):
                    self.assertTrue(torch.equal(derivative(_Log10.apply), derivative(torch.log10)))
                    self.assertTrue(torch.equal(_Log10.apply(x), torch.log10(x)))

    def test_weighted_mean_reverse_over_forward_at_distant_magnitudes(self):
        def rounded(value):
            try:
                return float(value)
            except OverflowError:
                return math.inf if value > 0 else -math.inf

        def exact(x, w):
            """The Hessian of sum(x * w) / sum(w) by (x, w), in rational arithmetic."""
            x, w = [Fraction(v) for v in x], [Fraction(v) for v in w]
            total = sum(w)
            mean = sum(a * b for a, b in zip(x, w)) / total
            n = len(x)
            xw = [[rounded((int(i == j) * total - w[i]) / total**2) for j in range(n)] for i in range(n)]
            ww = [[rounded(-(x[i] + x[j] - 2 * mean) / total**2) for j in range(n)] for i in range(n)]
            xx = torch.zeros((n, n), dtype=torch.float64)
            xw, ww = (torch.tensor(t, dtype=torch.float64) for t in (xw, ww))
            return ((xx, xw), (xw.T, ww))

        values, weights = (1.0, 0.7, 0.3), (0.5, 1.0, 0.25)
        for scale, weight_scale in ((1.0, 1.0), (1e240, 1e-91), (1e300, 1e-20), (1e-20, 1e-300), (1e-300, 1e300)):
            x = [scale * v for v in values]
            w = [weight_scale * v for v in weights]
            want = exact(x, w)
            got = torch.func.jacrev(torch.func.jacfwd(_WeightedChannelMean.apply, argnums=(0, 1)), argnums=(0, 1))(
                torch.tensor(x, dtype=torch.float64), torch.tensor(w, dtype=torch.float64))
            for i, row in enumerate(want):
                for j, block in enumerate(row):
                    with self.subTest(scale=scale, weight_scale=weight_scale, block=(i, j)):
                        torch.testing.assert_close(got[i][j], block, rtol=1e-9, atol=1e-300)


if __name__ == "__main__":
    unittest.main()
