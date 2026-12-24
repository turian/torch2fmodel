"""The band sums keep cumsum's bits and every derivative mode, and save less for backward."""
from contextlib import nullcontext
import unittest
from unittest import mock

import torch
from torch.func import hessian, jacfwd, jacrev

from _bitwise import same_bits
from test_memory_budget import CHANNEL_SECONDS, MIB, _measure_saved_storage, _stereo_fixture
import torch2fmodel as twof
from torch2fmodel import excitation
from torch2fmodel.excitation import _OrderedSum

# Saved-for-backward MiB per channel-second on the memory budget's stereo fixture.
# Keeping the cumsum views alive measures about 21.
MAX_MIB = 18.0


def _view_sum(x, dim):
    return x.cumsum(dim).select(dim, -1)


class _ViewSum:
    apply = staticmethod(_view_sum)


def _values(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return 1e3 * torch.rand(shape, generator=generator, dtype=torch.float64) + 1


class OrderedSum(unittest.TestCase):
    def test_values_and_derivatives_keep_cumsum_bits(self):
        x = _values((3, 4, 109, 109), 1)
        tangent = _values(x.shape, 2)
        # What _spread and _apply_grouping apply to their sums. The power's last bit
        # depends on the memory layout of the sum, and clamp_min is exact.
        for dim, after in ((-2, lambda y: y.pow(2.5)), (-1, lambda y: y.clamp_min(5e4).square())):
            def results(total):
                a = x.clone().requires_grad_()
                y = after(total(a, dim))
                (first,) = torch.autograd.grad(y, a, _values(y.shape, 3), create_graph=True)
                (second,) = torch.autograd.grad(first, a, tangent)
                _, pushed = torch.func.jvp(lambda v: after(total(v, dim)), (x,), (tangent,))
                return y, first, second, pushed

            for got, want in zip(results(_OrderedSum.apply), results(_view_sum), strict=True):
                with self.subTest(dim=dim):
                    self.assertTrue(same_bits(got, want))

    def test_transforms_and_legacy_vmap(self):
        x = _values((2, 3, 4), 4) / 1e3

        def function(total):
            return lambda v: total(v * v, -2).pow(2.5).sum(0)

        for name, transform in (
            ("jacrev", jacrev), ("jacfwd", jacfwd), ("hessian", hessian),
            ("forward over forward", lambda f: jacfwd(jacfwd(f))),
            ("vectorized", lambda f: lambda v: torch.autograd.functional.jacobian(f, v, vectorize=True)),
            ("batched double backward",
             lambda f: lambda v: torch.autograd.functional.hessian(
                 lambda u: f(u).sum(), v, vectorize=True)),
        ):
            with self.subTest(transform=name):
                want = transform(function(_view_sum))(x)
                self.assertGreater(want.abs().max().item(), 0)
                torch.testing.assert_close(transform(function(_OrderedSum.apply))(x), want, rtol=1e-14, atol=0)

    def test_saved_memory_and_score_bits(self):
        preds, target = _stereo_fixture()
        measured = {}
        for name, patched in (("ours", nullcontext()), ("views", mock.patch.object(excitation, "_OrderedSum", _ViewSum))):
            with patched:
                x = preds.clone().requires_grad_()
                saved, score = _measure_saved_storage(
                    lambda: twof.two_f_model(x, target, channel_dim=-2), exclude_tensors=(x, target))
                (grad,) = torch.autograd.grad(score.sum(), x)
                measured[name] = saved / MIB / CHANNEL_SECONDS, score.detach(), grad
        print("ORDERED_SUM_MIB", {name: round(value[0], 3) for name, value in measured.items()})
        self.assertLess(measured["ours"][0], MAX_MIB)
        self.assertGreater(measured["views"][0], MAX_MIB)
        self.assertTrue(same_bits(measured["ours"][1], measured["views"][1]))
        self.assertTrue(same_bits(measured["ours"][2], measured["views"][2]))


if __name__ == "__main__":
    unittest.main()
