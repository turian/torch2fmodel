"""Unusual tensor kinds at the two_f_model boundary: the score of a dense clone, or a clear error."""
import enum
import importlib.util
import os
import tempfile
import unittest
import warnings

import torch

import torch2fmodel as twof


def fixture():
    g = torch.Generator().manual_seed(306)
    pcm = torch.randint(-9000, 9001, (2, 2, 3 * 1024 + 300), generator=g)
    pcm[1, :, :1100] = 0
    target = pcm.double() / 32768
    preds = (target + 0.1 * torch.randn(target.shape, generator=g, dtype=torch.float64)).clamp(-1, 1)
    return preds, target


class TensorKinds(unittest.TestCase):
    def setUp(self):
        self.preds, self.target = fixture()
        self.expected = twof.two_f_model(self.preds, self.target, channel_dim=1).tolist()
        self.assertTrue(all(0 < x < 100 for x in self.expected))

    def check(self, preds, target, expected=None, **kwargs):
        """Score views and compare with dense clones; the inputs must not change."""
        kwargs.setdefault("channel_dim", 1)
        before = preds.detach().clone(), target.detach().clone()
        if expected is None:
            expected = twof.two_f_model(before[0].contiguous(), before[1].contiguous(), **kwargs).tolist()
        self.assertEqual(twof.two_f_model(preds, target, **kwargs).tolist(), expected)
        self.assertTrue(torch.equal(preds.detach(), before[0]) and torch.equal(target.detach(), before[1]))

    def test_views_aliases_and_storage(self):
        # B1, B2, B5.
        p, t = self.preds, self.target
        self.check(p.flip(-1).flip(-1), t.flip(-1).flip(-1), self.expected)
        self.check(p.transpose(0, 1).contiguous().transpose(0, 1), t, self.expected)
        self.check(p.transpose(0, 1), t.transpose(0, 1), channel_dim=0)
        self.check(torch.stack([p, -p], -1)[..., 0], t, self.expected)
        self.check(p[:, :, :1].expand_as(p), t[:, :, :1].expand_as(t))
        self.check(p.flip(-1), t.flip(-1))
        overlap = torch.as_strided(p[0, 0], (3, 2, 2560), (200, 512, 1))  # overlapping windows
        self.check(overlap, torch.as_strided(t[0, 0], (3, 2, 2560), (200, 512, 1)))
        self.check(t, t)  # the same object on both sides
        self.check(t[0, :, 100:], t[0, :, :-100], channel_dim=0)  # partial overlap
        shared = p.clone().share_memory_(), t.clone().share_memory_()
        self.check(*shared, self.expected)
        with tempfile.TemporaryDirectory() as work:
            path = os.path.join(work, "preds.f64")
            with open(path, "wb") as out:
                out.write(bytes(p.contiguous().untyped_storage()))
            for shared in (False, True):
                mapped = torch.from_file(path, shared=shared, size=p.numel(), dtype=torch.float64)
                self.check(mapped.view_as(p), t, self.expected)
        if importlib.util.find_spec("numpy") is not None:
            import numpy
            array = p.numpy().copy()
            array.flags.writeable = False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # non-writable array
                read_only = torch.from_numpy(array)
            self.check(read_only, t, self.expected)

    def test_wrappers_and_autograd_roles(self):
        # B3 (Parameter, subclass, conj and neg views) and B4.
        p, t = self.preds, self.target

        class Waveform(torch.Tensor):
            pass

        self.check(torch.nn.Parameter(p.clone()), t, self.expected)
        self.check(p.as_subclass(Waveform), t.as_subclass(Waveform), self.expected)
        self.check(p.conj(), t.conj(), self.expected)
        if hasattr(p, "_neg_view"):
            self.check((-p)._neg_view(), t, self.expected)
        target = t.clone().requires_grad_()
        leaf = p.clone().requires_grad_()
        for preds in (leaf, leaf * 1):
            scores = twof.two_f_model(preds, target, channel_dim=1)
            self.assertEqual(scores.tolist(), self.expected)
            scores.sum().backward()
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(leaf.grad).all() and leaf.grad.count_nonzero() > 0)

    def test_rejected_kinds(self):
        # B3, B4 and B7: clear TypeError or ValueError at validation.
        p, t = self.preds[0, 0], self.target[0, 0]
        for dtype in (torch.int16, torch.int32, torch.bool, torch.float16, torch.bfloat16,
                      torch.complex64, torch.complex128):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(TypeError, "float64 waveform"):
                twof.two_f_model(p.to(dtype), t.to(dtype))
        quantized = torch.quantize_per_tensor(p.float(), 2 ** -15, 0, torch.qint32)
        with self.assertRaisesRegex(TypeError, "float64 waveform"):
            twof.two_f_model(quantized, t)
        for fs in (torch.tensor(48000), 48000.0):
            with self.subTest(fs=fs), self.assertRaisesRegex(TypeError, "fs"):
                twof.two_f_model(p, t, fs=fs)
        rate = enum.IntEnum("Rate", {"STUDIO": 48000}).STUDIO
        self.assertEqual(twof.two_f_model(p, t, fs=rate).item(), twof.two_f_model(p, t).item())

    def test_sparse_and_nested_layouts(self):
        # B3. Before the layout check these raised NotImplementedError or
        # "Internal error ... Please file an issue" from inside the range check.
        p, t = self.preds[0], self.target[0]
        kinds = {
            "sparse_coo": (p.to_sparse(), t.to_sparse()),
            "sparse_csr": (p.to_sparse_csr(), t.to_sparse_csr()),
            "nested": (torch.nested.nested_tensor([p[0], p[1, :3000]]),
                       torch.nested.nested_tensor([t[0], t[1, :3000]])),
            "jagged": (torch.nested.nested_tensor([p[0], p[1, :3000]], layout=torch.jagged),
                       torch.nested.nested_tensor([t[0], t[1, :3000]], layout=torch.jagged)),
        }
        for name, (preds, target) in kinds.items():
            for pair in ((preds, t), (p, target), (preds, target)):
                with self.subTest(kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    twof.two_f_model(*pair)
