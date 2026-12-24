"""backward() must not materialise a whole-signal gradient once per tile."""
import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import torch2fmodel


class _SliceGradients(TorchDispatchMode):
    """Count the elements of every gradient that a slice builds during backward."""

    elements = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket is torch.ops.aten.slice_backward:
            self.elements += out.numel()
        return out


class BackwardTileTests(unittest.TestCase):
    def test_slice_gradients_stay_within_one_signal(self):
        generator = torch.Generator().manual_seed(0)
        reference = torch.rand(2, 16 * 1024, generator=generator) - 0.5
        preds = (0.9 * reference).requires_grad_()
        score = torch2fmodel.two_f_model(preds, reference, chunk_frames=1).sum()
        with _SliceGradients() as seen:
            score.backward()
        self.assertGreater(preds.grad.abs().sum().item(), 0)
        # One copy of the 2,048-sample windows of two clips with 16 frames each.
        # Slicing per tile builds one such copy for every tile.
        self.assertLessEqual(seen.elements, 2 * 16 * 2048)


if __name__ == "__main__":
    unittest.main()
