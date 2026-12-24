"""Second derivatives through a batched first backward (legacy vmap)."""
import unittest

import torch

from torch2fmodel import two_f_model_details
from torch2fmodel.modulation import _SafePow03
from torch2fmodel.reducers import _SafeLog10Mean, _WeightedChannelMean


def _noise(shape, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def _double(function, inputs, cotangents, batched):
    """Return first derivatives per cotangent and the gradient of a scalar made from them."""
    inputs = tuple(x.detach().requires_grad_() for x in inputs)
    output = function(*inputs)
    if batched:
        first = torch.autograd.grad(output, inputs, cotangents, is_grads_batched=True, create_graph=True)
    else:
        rows = [torch.autograd.grad(output, inputs, c, create_graph=True) for c in cotangents]
        first = tuple(torch.stack(r) for r in zip(*rows))
    scalar = sum((g * _noise(g.shape, 9 + i)).sum() for i, g in enumerate(first))
    return first, torch.autograd.grad(scalar, inputs)


class BatchedSecondDerivative(unittest.TestCase):
    def check(self, function, inputs, cotangents):
        first, second = _double(function, inputs, cotangents, True)
        want_first, want_second = _double(function, inputs, cotangents, False)
        for got, want in zip(first + second, want_first + want_second, strict=True):
            self.assertTrue(want.any())
            torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9 * want.abs().max().item())

    def test_each_function(self):
        x = _noise((2, 40), 1).abs() + 0.1
        w = _noise((2, 40), 2).abs() + 0.1
        self.check(_SafePow03.apply, (x,), _noise((3, 2, 40), 3))
        self.check(lambda t: _SafeLog10Mean.apply(t, t.detach() / 7), (x[0],), _noise((3, 40), 3))
        self.check(_WeightedChannelMean.apply, (x, w), _noise((3, 2), 3))
        self.check(lambda v: _WeightedChannelMean.apply(x, v), (w,), _noise((3, 2), 3))

    def test_score(self):
        # 40 frames pass the 24-frame modulation delay, so both features contribute.
        reference = (0.1 * _noise((2, 1, 40 * 1024), 4)).clamp(-1, 1)
        degraded = (0.6 * reference + 0.01 * _noise(reference.shape, 5)).clamp(-1, 1)

        def raw(x):
            return two_f_model_details(reference=reference, degraded=x, channel_dim=1).raw

        self.check(raw, (degraded,), _noise((3, 2), 6))


if __name__ == "__main__":
    unittest.main()
