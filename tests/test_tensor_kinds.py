"""Unusual tensor kinds at the two_f_model boundary: the score of a dense clone, or a clear error."""
import enum
import importlib.util
import os
import tempfile
import unittest
import warnings

import torch

import torch2fmodel as twof
from torch2fmodel import batch, frames, read_plan, reducers, score as score_mod, temporal, waveform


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

    def assertView(self, view, base):
        # Guard against a case silently becoming a dense copy.
        self.assertFalse(view.is_contiguous())
        self.assertEqual(view.untyped_storage().data_ptr(), base.untyped_storage().data_ptr())
        return view

    def test_views_aliases_and_storage(self):
        # Non-contiguous views, aliased storage and memory-mapped tensors. PyTorch has no
        # negative-stride view; torch.flip copies.
        p, t = self.preds, self.target
        columns = p.transpose(0, 1).contiguous()
        self.check(self.assertView(columns.transpose(0, 1), columns), t, self.expected)
        self.check(self.assertView(p.transpose(0, 1), p), self.assertView(t.transpose(0, 1), t),
                   channel_dim=0)
        interleaved = torch.stack([p, -p], -1)
        self.check(self.assertView(interleaved[..., 0], interleaved), t, self.expected)
        padded = torch.zeros(*p.shape[:-1], 2 * p.size(-1) + 7, dtype=p.dtype)
        padded[..., 7::2] = p
        self.check(self.assertView(padded[..., 7::2], padded), t, self.expected)  # offset, stride 2
        self.check(self.assertView(p[:, :, :1].expand_as(p), p), t[:, :, :1].expand_as(t))
        overlap = self.assertView(torch.as_strided(p[0, 0], (3, 2, 2560), (200, 512, 1)), p)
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

    def test_read_only_numpy(self):
        # Read-only NumPy buffer. NumPy is not installed in the waveform CI jobs, so this is
        # UNMEASURED there.
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("NumPy is not installed")
        array = self.preds.numpy().copy()
        array.flags.writeable = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # non-writable array
            read_only = torch.from_numpy(array)
        self.check(read_only, self.target, self.expected)

    def test_wrappers_and_autograd_roles(self):
        # Parameter, tensor subclass, negative-bit views and autograd roles. A conjugate-bit
        # view needs a complex tensor, which validation rejects; conj() of a real
        # tensor returns the tensor itself, so we do not count it.
        p, t = self.preds, self.target

        class Waveform(torch.Tensor):
            pass

        self.check(torch.nn.Parameter(p.clone()), t, self.expected)
        self.check(p.as_subclass(Waveform), t.as_subclass(Waveform), self.expected)
        if hasattr(p, "_neg_view"):
            negative = (-p)._neg_view()
            self.assertTrue(negative.is_neg())
            self.check(negative, t, self.expected)
        target = t.clone().requires_grad_()
        leaf = p.clone().requires_grad_()
        for preds in (leaf, leaf * 1):
            scores = twof.two_f_model(preds, target, channel_dim=1)
            self.assertEqual(scores.tolist(), self.expected)
            scores.sum().backward()
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(leaf.grad).all() and leaf.grad.count_nonzero() > 0)

    def test_rejected_kinds(self):
        # Unsupported dtypes, quantized tensors and invalid scalar arguments: clear TypeError or
        # ValueError at validation.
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
        # Non-dense layouts. Before the layout check these raised NotImplementedError or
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
        # Scalar arguments are checked before the tensors, as fs already was, so
        # an invalid chunk_frames wins over an invalid layout.
        with self.assertRaisesRegex(ValueError, "chunk_frames"):
            twof.two_f_model(*kinds["sparse_coo"], chunk_frames=0)

    def test_pcm_and_stage_sparse_and_nested_layouts(self):
        # Every public PCM and stage entry point must reject sparse and nested
        # layouts with our TypeError before indexing or range checks run.
        ref2 = (self.target[0] * 32768).round().clamp(-32768, 32767).short()
        test2_f64 = (self.preds[0] * 32768).clamp(-32768, 32767)
        test2_i16 = test2_f64.round().short()
        silent2 = torch.zeros_like(ref2)
        ref3 = (self.target * 32768).round().clamp(-32768, 32767).short()
        test3_f64 = (self.preds * 32768).clamp(-32768, 32767)
        test3_i16 = test3_f64.round().short()

        def variants_2d(x):
            return {
                "sparse_coo": x.to_sparse(),
                "sparse_csr": x.to_sparse_csr(),
                "nested": torch.nested.nested_tensor([x[0], x[1, :3000]]),
                "jagged": torch.nested.nested_tensor([x[0], x[1, :3000]], layout=torch.jagged),
            }

        def variants_3d(x):
            return {
                "sparse_coo": x.to_sparse(),
                "sparse_csr": x[:1].expand_as(x).contiguous().to_sparse_csr(),
                "nested": torch.nested.nested_tensor([x[0], x[1, :, :3000]]),
                "jagged": torch.nested.nested_tensor([x[0], x[1, :, :3000]], layout=torch.jagged),
            }

        plan = read_plan.mcgill_read_plan(ref2)
        for name, bad_ref in variants_2d(ref2).items():
            for fn in (frames.mcgill_frames, read_plan.mcgill_read_plan):
                with self.subTest(entry=fn.__name__, kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    fn(bad_ref)
        for dtype_name, dense_test in (("int16", test2_i16), ("float64", test2_f64)):
            bad_refs = variants_2d(ref2)
            bad_tests = variants_2d(dense_test)
            for name in bad_refs:
                with self.subTest(entry="reads", dtype=dtype_name, kind=name), \
                        self.assertRaisesRegex(TypeError, "dense"):
                    next(plan.reads(bad_tests[name]))
                for fn in (waveform.features, waveform.score):
                    for pos, pair in (
                        ("reference", (bad_refs[name], dense_test)),
                        ("test", (ref2, bad_tests[name])),
                        ("test_on_silent_ref", (silent2, bad_tests[name])),
                        ("both", (bad_refs[name], bad_tests[name])),
                    ):
                        with self.subTest(entry=fn.__name__, dtype=dtype_name, kind=name, pos=pos), \
                                self.assertRaisesRegex(TypeError, "dense"):
                            fn(*pair)

        for dtype_name, dense_test in (("int16", test3_i16), ("float64", test3_f64)):
            bad_refs = variants_3d(ref3)
            bad_tests = variants_3d(dense_test)
            for name in bad_refs:
                for fn in (batch.features_batch, batch.score_batch):
                    for pos, pair in (
                        ("reference", (bad_refs[name], dense_test)),
                        ("test", (ref3, bad_tests[name])),
                        ("both", (bad_refs[name], bad_tests[name])),
                    ):
                        with self.subTest(entry=fn.__name__, dtype=dtype_name, kind=name, pos=pos), \
                                self.assertRaisesRegex(TypeError, "dense"):
                            fn(*pair)

        # Remaining public and internal tensor entry points.
        for name, bad in variants_3d(self.preds).items():
            with self.subTest(entry="two_f_model_details", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                twof.two_f_model_details(reference=self.target, degraded=bad, channel_dim=1)
            with self.subTest(entry="two_f_model_details_ref", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                twof.two_f_model_details(reference=bad, degraded=self.preds, channel_dim=1)
        if importlib.util.find_spec("torchmetrics") is not None:
            metric = twof.TwoFModel(channel_dim=1)
            for name, bad in variants_3d(self.preds).items():
                with self.subTest(entry="TwoFModel", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    metric(bad, self.target)
        mod = torch.ones((2, 4), dtype=torch.float64)
        prob = torch.full((4,), 0.25, dtype=torch.float64)
        steps = torch.ones((4,), dtype=torch.float64)
        feat = torch.ones((2, 2), dtype=torch.float64)
        es = torch.ones((2, 109), dtype=torch.float64)
        ret = torch.full((109,), 0.5, dtype=torch.float64)
        bad_2d = {
            "sparse_coo": mod.to_sparse(),
            "sparse_csr": mod.to_sparse_csr(),
            "nested": torch.nested.nested_tensor([mod[0], mod[1, :2]]),
            "jagged": torch.nested.nested_tensor([mod[0], mod[1, :2]], layout=torch.jagged),
        }
        bad_1d_sparse = prob.to_sparse()
        for name, bad in bad_2d.items():
            for pair in ((bad, mod), (mod, bad)):
                with self.subTest(entry="avg_mod_diff_1b", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    reducers.avg_mod_diff_1b(*pair, warmup_frames=0)
            for pair in ((bad, feat), (feat, bad)):
                with self.subTest(entry="score_from_features", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    score_mod.score_from_features(*pair)
            for pair in ((bad, steps), (prob, bad)):
                with self.subTest(entry="adb_b", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    reducers.adb_b(*pair)
            for args in ((bad, es, ret), (es, bad, ret), (es, es, bad)):
                with self.subTest(entry="temporal_spread", kind=name), self.assertRaisesRegex(TypeError, "dense"):
                    temporal.temporal_spread(*args)
        for pair in ((bad_1d_sparse, steps), (prob, bad_1d_sparse)):
            with self.subTest(entry="adb_b", kind="1d_sparse_coo"), self.assertRaisesRegex(TypeError, "dense"):
                reducers.adb_b(*pair)
        for pair in ((bad_1d_sparse, prob), (prob, bad_1d_sparse)):
            with self.subTest(entry="score_from_features", kind="1d_sparse_coo"), \
                    self.assertRaisesRegex(TypeError, "dense"):
                score_mod.score_from_features(*pair)
