"""Supplied-operand tests for the weighted mean, on CPU and every visible GPU."""
import math
import unittest
from unittest.mock import patch

import torch
from torch2fmodel import reducers


def mean(m, w):
    return reducers._WeightedChannelMean.apply(m, w).mean()


def unaligned_projection(x, w, scaled, total):
    # Premature division rounds the anchored tangent before subtracting.
    delta = reducers._weighted_mean_delta(x, w, scaled, total)
    return torch.frexp(delta * total)


class WeightedDecisions(unittest.TestCase):
    def check_device(self, device):
        def row(data):
            return torch.tensor([data], dtype=torch.float64, device=device)

        for mult in ([3], [1, 2], [3, 7, 11]):
            m = row([25.6] * len(mult))
            w = row([k * math.ulp(0.0) for k in mult]).requires_grad_()
            y = mean(m, w)
            self.assertEqual(y.item(), 25.6)
            dw, = torch.autograd.grad(y, w)
            self.assertTrue(torch.equal(dw, torch.zeros_like(w)))
            _, hv = torch.autograd.functional.hvp(mean, (m, w), (m, row(mult)))
            for h in hv:
                self.assertTrue(torch.equal(h, torch.zeros_like(h)))
        for ms, tangent in (([0., 2.], [1., 1.]), ([0., 1., 2.], [1., 0., 1.])):
            m, w = row(ms), row([1e-320] * len(ms))
            _, jvp = torch.func.jvp(mean, (m, w), (torch.zeros_like(m), row(tangent)))
            self.assertEqual(jvp.item(), 0.)

        # Normal-range one-hot directions and a linear upstream cotangent
        # (dg is None) are the scope of this bitwise Schwarz comparison.
        for ms, ws in (([1., 2.], [1., 2.]), ([1.2, 3.4, 2.1], [.8, 1.5, 2.3]),
                       ([1., 2.], [1., 4.]), ([1.2, 3.4, 2.1], [1., 2., 7.])):
            m, w = row(ms), row(ws)
            def symmetric():
                (_, mw), (wm, ww) = torch.func.hessian(mean, argnums=(0, 1))(m, w)
                return torch.equal(mw, wm.permute(2, 3, 0, 1)) and torch.equal(ww, ww.permute(2, 3, 0, 1))
            self.assertTrue(symmetric())
            # In the last two cases subtracting 4/5 or 7/10 from 1
            # prematurely rounds the diagonal of only one mixed block.
            if ws[-1] not in (4., 7.):
                continue
            with patch.object(reducers, "_project_x_tangent", unaligned_projection):
                self.assertFalse(symmetric())
            self.assertTrue(symmetric())

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        for i in range(torch.cuda.device_count()):
            with self.subTest(device=i):
                self.check_device(f"cuda:{i}")
                print(f"WEIGHTED_DECISIONS_OK cuda:{i}", flush=True)


if __name__ == "__main__":
    unittest.main()
