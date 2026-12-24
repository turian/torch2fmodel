"""Forward mode inside forward mode: torch.func.jvp of jvp, and jacfwd of jacfwd."""
from contextlib import nullcontext
from functools import partial
from itertools import product
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch.func import jacfwd, jacrev, jvp

from torch2fmodel import reducers, two_f_model_details
from torch2fmodel.experimental import two_f_model_details_straight_through
from torch2fmodel.modulation import _SafePow03
from torch2fmodel.reducers import _SafeLog10Mean, _WeightedChannelMean


def _noise(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def _push(function, tangent):
    return lambda x: jvp(function, (x,), (tangent,))[1]


def _relative_error(got, want):
    return ((got - want).norm() / want.norm()).item()


def _score_of(scorer, output):
    """Return one score as a function of three coefficients that move the degraded signal."""
    reference = (0.1 * _noise((1, 1, 27 * 1024), 4)).clamp(-1, 1)
    degraded = (0.6 * reference + 0.01 * _noise(reference.shape, 5)).clamp(-1, 1)
    directions = 0.01 * _noise((3, *reference.shape), 7)

    def score(p):
        x = degraded + torch.einsum("i,ibct->bct", p, directions)
        return getattr(scorer(reference=reference, degraded=x, channel_dim=1), output).sum()

    # Tables first cached inside a transform break later transforms with an internal PyTorch error.
    score(torch.zeros(3, dtype=torch.float64))
    return score


class NestedForwardMode(unittest.TestCase):
    x = _noise(6, 1).abs() + 0.1
    w = _noise(6, 2).abs() * torch.tensor([1, 1, 0, 1, 1, 1], dtype=torch.float64)
    c = _noise(6, 3)
    p = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)

    def check_differences(self, function, x):
        """Compare each nested derivative with a centered difference of the one before it."""
        direction, h = torch.linspace(1, 2, x.numel(), dtype=x.dtype), 1e-5
        for order in (1, 2):
            derivative = _push(function, direction)
            want = (function(x + h * direction) - function(x - h * direction)) / (2 * h)
            with self.subTest(order=order):
                self.assertGreater(want.abs().item(), 1e-5)
                self.assertLess(_relative_error(derivative(x), want), 1e-6)
            function = derivative

    def check_reverse(self, function, x):
        want = jacrev(jacrev(function))(x)
        self.assertGreater(want.norm().item(), 1e-3)
        self.assertLess(_relative_error(jacfwd(jacfwd(function))(x), want), 1e-9)

    def test_each_function(self):
        for name, function in (
            ("pow", lambda x: _SafePow03.apply(x * x) @ self.c),
            ("log10", lambda x: _SafeLog10Mean.apply(x * x, x.detach() ** 2) @ self.c),
            ("weighted mean", lambda x: _WeightedChannelMean.apply(self.x * x.cos(), self.w * x * x)),
            ("weighted mean, values only", lambda x: _WeightedChannelMean.apply(x.cos(), self.w)),
            ("weighted mean, weights only", lambda x: _WeightedChannelMean.apply(self.x, self.w * x * x)),
        ):
            with self.subTest(function=name):
                self.check_differences(function, self.x)
                self.check_reverse(function, self.x)

    def test_zero_terms(self):
        # A zero weight, a value equal to the mean, or a zero tangent still has a derivative.
        def plain(x, w):
            return (x * w).sum() / w.sum()

        transforms = (jacfwd, jacfwd), (jacrev, jacfwd), (jacfwd, jacrev), (jacrev, jacrev)
        for (outer, inner), scale in product(transforms, (1.0, 2.0**-60)):
            for x, w in (
                ([1, 3], [0, 1]), ([1, 5, 2], [0, 1, 0]), ([2, 2, 2], [3, 1, 2]), ([1, 2, 3], [1, 5, 1]), ([4], [3]),
            ):
                x, w = torch.tensor([x, w], dtype=torch.float64)
                n = len(x)

                def separate(mean, both):
                    return mean(both[:n], scale * both[n:])

                def vanishing(mean, p):  # Some first derivatives are zero at p = 0, but no second ones.
                    curve = torch.stack([1 + p, *[1 + p * p] * (n - 1)])
                    return mean(x * curve.flip(0), scale * w * curve)

                for function, at in ((separate, torch.cat((x, w))), (vanishing, torch.zeros((), dtype=torch.float64))):
                    with self.subTest(outer=outer.__name__, inner=inner.__name__, scale=scale, x=x.tolist(),
                                      w=w.tolist(), function=function.__name__):
                        got = outer(inner(partial(function, _WeightedChannelMean.apply)))(at)
                        want = jacfwd(jacrev(partial(function, plain)))(at)
                        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)

    def test_score(self):
        for output in ("raw", "adb_b", "avg_mod_diff_1b"):
            with self.subTest(output=output):
                score = _score_of(two_f_model_details, output)
                self.check_reverse(score, self.p)
                self.check_differences(score, self.p)
            with self.subTest(output=output, scorer="straight-through"):
                self.check_reverse(_score_of(two_f_model_details_straight_through, output), self.p)

    def test_pytorch_still_needs_our_workaround(self):
        # If this fails, PyTorch keeps forward mode on inside a jvp: simplify _WeightedChannelMean.jvp.
        score = _score_of(two_f_model_details, "avg_mod_diff_1b")
        # We replace only our own reference: PyTorch may use the same switch for a fix.
        off = SimpleNamespace(
            _set_fwd_grad_enabled=lambda _: nullcontext(), unpack_dual=reducers.forward_ad.unpack_dual)
        with mock.patch.object(reducers, "forward_ad", off):
            self.assertGreater(_relative_error(jacfwd(jacfwd(score))(self.p), jacrev(jacrev(score))(self.p)), 0.1)


if __name__ == "__main__":
    unittest.main()
