"""TDD regression tests for framing, memory/autograd detachment, validation, checkpointing, and batch reducer stability."""

import importlib.util
import math
import unittest
from unittest.mock import patch

import torch
import torch.utils.checkpoint as ckpt

import torch2fmodel as twof
from torch2fmodel import batch, reducers, waveform
from torch2fmodel.read_plan import mcgill_read_plan

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


def _active_stereo_pair(samples: int = 16384):
    i = torch.arange(samples)
    ref = torch.stack([
        6000 * (2 * ((i // 37) % 2) - 1),
        4500 * (2 * ((i // 53) % 2) - 1),
    ]).short()
    ref[:, :1504] = 0
    test = ref.double()
    test[0, :1024] = 22000 * (2 * ((i[:1024] // 7) % 2) - 1)
    return ref, test


class EmptyRetainedFraming(unittest.TestCase):
    def test_late_click_empty_retained_skips_preroll_reads_and_work(self):
        ref = torch.zeros((1, 480_000), dtype=torch.int16)
        ref[0, 479_500] = 201
        plan = mcgill_read_plan(ref)
        self.assertEqual(len(plan.retained), 0)
        self.assertGreater(plan.retained.stop, 0)
        # McGillReadPlan.reads preserves historical preroll reads up to retained.stop,
        # while waveform/batch scorers short-circuit empty retained ranges with zero FFTs.
        short_empty = torch.zeros((1, 2500), dtype=torch.int16)
        short_empty[0, 2300] = 400
        short_rows = list(mcgill_read_plan(short_empty).reads(short_empty))
        self.assertEqual([r.retained_relative for r in short_rows], [-2, -1])

        with patch.object(waveform, "mcgill_frame_power", wraps=waveform.mcgill_frame_power) as spy:
            scalar_score = waveform.score(ref, ref)
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(scalar_score.clipped.item(), 100.0)

        test_grad = ref[None].double().requires_grad_()
        with patch.object(batch, "_frame_power", wraps=batch._frame_power) as spy:
            rows = batch._batch_precursors(ref[None], test_grad)
            batch_score = batch.score_batch(ref[None], test_grad)
        self.assertEqual(spy.call_count, 0)
        self.assertEqual(rows.retained_mask.shape, (1, 0))
        self.assertEqual(batch_score.clipped.item(), 100.0)
        grad, = torch.autograd.grad(batch_score.raw.sum(), test_grad)
        torch.testing.assert_close(grad, torch.zeros_like(test_grad), rtol=0, atol=0)

    def test_mixed_batch_only_evaluates_active_stop(self):
        short_active = torch.zeros((1, 480_000), dtype=torch.int16)
        short_active[0, :4096] = 6000
        late_empty = torch.zeros((1, 480_000), dtype=torch.int16)
        late_empty[0, 479_500] = 201
        early_empty = torch.zeros((1, 480_000), dtype=torch.int16)
        early_empty[0, 2300] = 201

        active_plan = mcgill_read_plan(short_active)
        self.assertEqual(active_plan.retained, range(0, 4))
        self.assertEqual(len(mcgill_read_plan(late_empty).retained), 0)
        self.assertEqual(len(mcgill_read_plan(early_empty).retained), 0)

        refs = torch.stack([short_active, late_empty, early_empty])
        tests = refs.double()
        tests[0, 0, :4096] = 1000.0
        rows = batch._batch_precursors(refs, tests)
        self.assertEqual(rows.retained_mask.shape, (3, 4))
        self.assertEqual(rows.retained_mask[0].tolist(), [True, True, True, True])
        self.assertFalse(rows.retained_mask[1].any().item())
        self.assertFalse(rows.retained_mask[2].any().item())

        scores = batch.score_batch(refs, tests)
        expected0 = waveform.score(short_active, tests[0])
        torch.testing.assert_close(scores.raw[0], expected0.raw, rtol=0, atol=4e-8)
        self.assertEqual(scores.clipped[1].item(), 100.0)
        self.assertEqual(scores.clipped[2].item(), 100.0)


class MemoryAndReferenceAutograd(unittest.TestCase):
    def test_batch_slices_to_needed_before_float64_cast(self):
        ref = torch.zeros((1, 1, 200_000), dtype=torch.int16)
        ref[0, 0, :4096] = 4000
        test_i16 = ref.clone()
        needed = (4 - 1) * 1024 + 2048  # 5120 samples, not 200_000

        seen_nbytes = []
        orig_power = batch._frame_power

        def spy_power(samples, window):
            seen_nbytes.append(samples.untyped_storage().nbytes())
            return orig_power(samples, window)

        with patch.object(batch, "_frame_power", spy_power):
            batch.score_batch(ref, test_i16)
        self.assertTrue(seen_nbytes)
        # Single-stream storage must reflect `needed` (5120), not 200_000.
        self.assertLessEqual(max(seen_nbytes), needed * 8)

        # Verify trailing-silence gradient matches truncated input.
        test_f64 = ref.double()
        test_f64[0, 0, :4096] = 1500.0
        full_test = test_f64.clone().requires_grad_()
        short_test = test_f64[..., :needed].clone().requires_grad_()
        full_score = batch.score_batch(ref, full_test).raw.sum()
        short_score = batch.score_batch(ref[..., :needed], short_test).raw.sum()
        full_grad, = torch.autograd.grad(full_score, full_test)
        short_grad, = torch.autograd.grad(short_score, short_test)
        torch.testing.assert_close(full_score, short_score, rtol=0, atol=0)
        torch.testing.assert_close(full_grad[..., :needed], short_grad, rtol=0, atol=0)
        self.assertEqual(full_grad[..., needed:].count_nonzero().item(), 0)

    def test_reference_detached_from_autograd_in_batch_and_scalar(self):
        ref, test = _active_stereo_pair(32768)
        g = torch.Generator().manual_seed(341)
        test = (test + 250.0 * torch.randn(test.shape, generator=g, dtype=torch.float64)).clamp(-32768, 32767)

        # Batch path: rows.weights must not require grad when test requires grad.
        refs = ref.expand(2, -1, -1).contiguous()
        tests_nograd = torch.stack([ref.double(), test.clone()])
        tests_grad = tests_nograd.clone().requires_grad_()

        with torch.no_grad():
            expected_rows = batch._batch_precursors(refs, tests_nograd, chunk_frames=7)
            expected_score = batch.score_batch(refs, tests_nograd, chunk_frames=7)

        rows = batch._batch_precursors(refs, tests_grad, chunk_frames=7)
        self.assertFalse(rows.weights.requires_grad)
        self.assertTrue(rows.modulation.requires_grad)
        self.assertTrue(rows.steps.requires_grad)
        self.assertTrue(torch.equal(rows.weights, expected_rows.weights))
        self.assertTrue(torch.equal(rows.modulation.detach(), expected_rows.modulation))
        self.assertTrue(torch.equal(rows.probability.detach(), expected_rows.probability))
        self.assertTrue(torch.equal(rows.steps.detach(), expected_rows.steps))

        actual_score = batch.score_batch(refs, tests_grad, chunk_frames=7)
        self.assertTrue(torch.equal(actual_score.raw.detach(), expected_score.raw))
        self.assertTrue(torch.equal(actual_score.clipped.detach(), expected_score.clipped))
        batch_grad, = torch.autograd.grad(actual_score.raw[1], tests_grad)
        self.assertTrue(torch.isfinite(batch_grad).all())
        self.assertEqual(batch_grad[0].count_nonzero().item(), 0)
        self.assertGreater(batch_grad[1, 0, :1024].abs().max().item(), 0)

        # Verify saved autograd activations contain only test stream (no 6D [2, B, frame, C, 109, 109] tensors).
        saved_shapes = []
        tests_hook = tests_nograd.clone().requires_grad_()
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (saved_shapes.append(tuple(t.shape)), t)[1],
            lambda t: t,
        ):
            batch.score_batch(refs, tests_hook, chunk_frames=7).raw.sum().backward()
        self.assertTrue(saved_shapes)
        self.assertLessEqual(max(len(sh) for sh in saved_shapes), 5)

        # Scalar path: rows.weights must not require grad and scalar/batch grads agree.
        scalar_test = test.clone().requires_grad_()
        scalar_rows = waveform._precursors(ref, scalar_test)
        self.assertFalse(scalar_rows.weights.requires_grad)
        self.assertTrue(scalar_rows.modulation.requires_grad)
        scalar_score = waveform.score(ref, scalar_test)
        scalar_grad, = torch.autograd.grad(scalar_score.raw, scalar_test)
        self.assertTrue(torch.isfinite(scalar_grad).all())
        torch.testing.assert_close(scalar_score.raw, actual_score.raw[1], rtol=0, atol=4e-8)
        torch.testing.assert_close(batch_grad[1], scalar_grad, rtol=0,
                                   atol=1e-9 * scalar_grad.abs().max().item())


class BatchReducerStability(unittest.TestCase):
    @staticmethod
    def _run_supplied(mod, weights, prob, steps, retained=None, eligible=None):
        b, _, t = mod.shape
        if retained is None:
            retained = torch.ones((b, t), dtype=torch.bool)
        if eligible is None:
            eligible = torch.ones((b, t), dtype=torch.bool)
        supplied = batch._BatchPrecursors((), retained, eligible, mod, weights, prob, steps)
        ref = torch.zeros((b, 1, 1), dtype=torch.int16)
        with patch.object(batch, "_batch_precursors", return_value=supplied):
            return batch.features_batch(ref, ref)

    def test_adb_normal_tiny_steps_finite_gradient(self):
        n = 100
        p = torch.ones((1, n), dtype=torch.float64)
        q = torch.zeros((1, n), dtype=torch.float64)
        q[0, 0] = 3e-308
        q.requires_grad_()
        ones = torch.ones((1, 1, n), dtype=torch.float64)
        feat = self._run_supplied(ones, ones, p, q)
        self.assertTrue(torch.isfinite(feat.adb_b).all())
        expected_adb = reducers.adb_b(p[0], q[0].detach())
        self.assertTrue(torch.equal(feat.adb_b[0].detach(), expected_adb))
        feat.adb_b.sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        expected_grad = 1.0 / (3e-308 * math.log(10.0))
        self.assertAlmostEqual(q.grad[0, 0].item() / expected_grad, 1.0, places=12)

        # Ordinary detected steps must match scalar reducers.adb_b bit-for-bit.
        p_ord = torch.ones((1, 7), dtype=torch.float64)
        q_ord = torch.tensor([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        ones_ord = torch.ones((1, 1, 7), dtype=torch.float64)
        feat_ord = self._run_supplied(ones_ord, ones_ord, p_ord, q_ord)
        self.assertTrue(torch.equal(feat_ord.adb_b[0], reducers.adb_b(p_ord[0], q_ord[0])))

    def test_adb_subnormal_mean_underflow_rejected(self):
        p = torch.ones((1, 2), dtype=torch.float64)
        q = torch.tensor([[math.ulp(0.0), 0.0]], dtype=torch.float64)
        ones = torch.ones((1, 1, 2), dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "underflows"):
            self._run_supplied(ones, ones, p, q)

    def test_modulation_extreme_weight_scaling_gradients(self):
        # Case 1: huge m, tiny w -> finite w.grad matching exact float64 derivative (~[-2.5e299, +2.5e299])
        m = torch.tensor([[[1e150, 1e150 + 1e140]]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[[1e-160, 1e-160]]], dtype=torch.float64, requires_grad=True)
        zeros = torch.zeros((1, 2), dtype=torch.float64)
        feat = self._run_supplied(m, w, zeros, zeros)
        self.assertTrue(torch.isfinite(feat.avg_mod_diff_1b).all())
        feat.avg_mod_diff_1b.sum().backward()
        self.assertTrue(torch.isfinite(m.grad).all())
        self.assertTrue(torch.isfinite(w.grad).all())
        expected_step = ((1e150 + 1e140) - 1e150) / (4 * 1e-160)
        torch.testing.assert_close(w.grad, torch.tensor([[[-expected_step, expected_step]]], dtype=torch.float64),
                                   rtol=1e-12, atol=0)

        # Case 2: small m, tiny w -> m*w would underflow without scaling
        m2 = torch.tensor([[[1e-100]]], dtype=torch.float64, requires_grad=True)
        w2 = torch.tensor([[[1e-250]]], dtype=torch.float64, requires_grad=True)
        z1 = torch.zeros((1, 1), dtype=torch.float64)
        feat2 = self._run_supplied(m2, w2, z1, z1)
        torch.testing.assert_close(feat2.avg_mod_diff_1b, torch.tensor([1e-100], dtype=torch.float64),
                                   rtol=1e-12, atol=0)
        feat2.avg_mod_diff_1b.sum().backward()
        torch.testing.assert_close(m2.grad, torch.tensor([[[1.0]]], dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(w2.grad, torch.tensor([[[0.0]]], dtype=torch.float64), rtol=0, atol=0)

        # Case 3: subnormal w = 1e-315 (both single-frame and multi-frame)
        m3s = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
        w3s = torch.tensor([[[1e-315]]], dtype=torch.float64, requires_grad=True)
        feat3s = self._run_supplied(m3s, w3s, z1, z1)
        torch.testing.assert_close(feat3s.avg_mod_diff_1b, torch.tensor([1.0], dtype=torch.float64),
                                   rtol=1e-12, atol=0)
        feat3s.avg_mod_diff_1b.sum().backward()
        torch.testing.assert_close(m3s.grad, torch.tensor([[[1.0]]], dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(w3s.grad, torch.tensor([[[0.0]]], dtype=torch.float64), rtol=0, atol=0)

        m3 = torch.tensor([[[1.0, 1.0]]], dtype=torch.float64, requires_grad=True)
        w3 = torch.tensor([[[1e-315, 1e-315]]], dtype=torch.float64, requires_grad=True)
        feat3 = self._run_supplied(m3, w3, zeros, zeros)
        torch.testing.assert_close(feat3.avg_mod_diff_1b, torch.tensor([1.0], dtype=torch.float64),
                                   rtol=1e-12, atol=0)
        feat3.avg_mod_diff_1b.sum().backward()
        torch.testing.assert_close(m3.grad, torch.tensor([[[0.5, 0.5]]], dtype=torch.float64),
                                   rtol=1e-12, atol=0)
        torch.testing.assert_close(w3.grad, torch.tensor([[[0.0, 0.0]]], dtype=torch.float64),
                                   rtol=0, atol=0)

        # Non-dyadic constant modulation with subnormal weights must not overflow w.grad to -inf.
        # https://github.com/turian/torch2fmodel/issues/479
        ulp0 = math.ulp(0.0)
        m4 = torch.tensor([[[25.6]]], dtype=torch.float64, requires_grad=True)
        w4 = torch.tensor([[[3 * ulp0]]], dtype=torch.float64, requires_grad=True)
        feat4 = self._run_supplied(m4, w4, z1, z1)
        self.assertEqual(feat4.avg_mod_diff_1b.item(), 25.6)
        feat4.avg_mod_diff_1b.sum().backward()
        torch.testing.assert_close(m4.grad, torch.tensor([[[1.0]]], dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(w4.grad, torch.tensor([[[0.0]]], dtype=torch.float64), rtol=0, atol=0)

        m4b = torch.tensor([[[25.6, 25.6]]], dtype=torch.float64, requires_grad=True)
        w4b = torch.tensor([[[ulp0, 2 * ulp0]]], dtype=torch.float64, requires_grad=True)
        feat4b = self._run_supplied(m4b, w4b, zeros, zeros)
        self.assertEqual(feat4b.avg_mod_diff_1b.item(), 25.6)
        feat4b.avg_mod_diff_1b.sum().backward()
        torch.testing.assert_close(m4b.grad, torch.tensor([[[1.0 / 3.0, 2.0 / 3.0]]], dtype=torch.float64),
                                   rtol=1e-15, atol=0)
        torch.testing.assert_close(w4b.grad, torch.tensor([[[0.0, 0.0]]], dtype=torch.float64), rtol=0, atol=0)


@unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
class MetricCheckpointing(unittest.TestCase):
    def test_checkpoint_does_not_double_count(self):
        i = torch.arange(8192)
        tgt = ((6000 * (2 * ((i // 37) % 2) - 1)).float() / 32768)[None]

        ref_m = twof.TwoFModel()
        y_ref = (tgt * 0.5).detach().requires_grad_()
        ref_loss = ref_m(y_ref, tgt).square()
        ref_loss.backward()
        expected_total = ref_m.sum_score.clone()
        expected_count = ref_m.total.clone()
        expected_compute = ref_m.compute().clone()
        expected_grad = y_ref.grad.clone()
        self.assertEqual(expected_count.item(), 1)
        self.assertEqual(ref_m.update_count, 1)
        self.assertGreater(expected_grad.abs().max().item(), 0)

        for use_reentrant in (True, False):
            with self.subTest(use_reentrant=use_reentrant):
                m = twof.TwoFModel()
                y = (tgt * 0.5).detach().requires_grad_()
                loss = ckpt.checkpoint(lambda a: m(a, tgt).square(), y, use_reentrant=use_reentrant)
                loss.backward()
                self.assertEqual(m.update_count, 1)
                self.assertTrue(torch.equal(m.total, expected_count))
                self.assertTrue(torch.equal(m.sum_score, expected_total))
                self.assertTrue(torch.equal(m.compute(), expected_compute))
                self.assertTrue(torch.equal(y.grad, expected_grad))

        # Negative control: a second plain forward call increments total from 1 to 2.
        ref_m(y_ref.detach(), tgt)
        self.assertEqual(ref_m.update_count, 2)
        self.assertEqual(ref_m.total.item(), 2)
        self.assertTrue(torch.equal(ref_m.sum_score, expected_total + expected_total))


class EagerValidationAndAutocast(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torch2fmodel[metrics]")
    def test_metric_init_eagerly_validates_chunk_frames_and_channel_dim(self):
        for bad_chunk in (0, -1, True, False, 1.5, None, "16"):
            with self.subTest(chunk_frames=bad_chunk), self.assertRaises(ValueError):
                twof.TwoFModel(chunk_frames=bad_chunk)
        for bad_dim in (-1, True, False, "bad", 1.5):
            with self.subTest(channel_dim=bad_dim), self.assertRaises(ValueError):
                twof.TwoFModel(channel_dim=bad_dim)
        # Valid options still construct.
        self.assertEqual(twof.TwoFModel(channel_dim=None, chunk_frames=1).chunk_frames, 1)
        self.assertEqual(twof.TwoFModel(channel_dim=-2, chunk_frames=8).channel_dim, -2)
        self.assertEqual(twof.TwoFModel(channel_dim=0).channel_dim, 0)

    def test_two_f_model_validates_chunk_frames_before_float64_copy(self):
        x = torch.zeros((2, 16), dtype=torch.float32)
        with patch("torch2fmodel.functional.score_batch") as spy_batch:
            for bad_chunk in (0, -1, True, 1.5, None):
                with self.subTest(chunk_frames=bad_chunk), self.assertRaises(ValueError):
                    twof.two_f_model(x, x, chunk_frames=bad_chunk)
        spy_batch.assert_not_called()

    def test_rejects_sparse_and_nested_tensors(self):
        dense_f = torch.zeros((1, 4096), dtype=torch.float64)
        dense_i = torch.zeros((1, 4096), dtype=torch.int16)
        sparse_f = dense_f.to_sparse()
        sparse_csr_f = dense_f.to_sparse_csr()
        sparse_i = dense_i.to_sparse()
        nested_f = torch.nested.nested_tensor([torch.zeros(16, dtype=torch.float64)], dtype=torch.float64)
        jagged_f = torch.nested.nested_tensor([torch.zeros(16, dtype=torch.float64)],
                                              dtype=torch.float64, layout=torch.jagged)
        nested_i = torch.nested.nested_tensor([torch.zeros(16, dtype=torch.int16)], dtype=torch.int16)

        for bad_f in (sparse_f, sparse_csr_f, nested_f, jagged_f):
            with self.subTest(api="two_f_model", layout=bad_f.layout, nested=bad_f.is_nested):
                with self.assertRaisesRegex(TypeError, "dense"):
                    twof.two_f_model(bad_f, dense_f)
                with self.assertRaisesRegex(TypeError, "dense"):
                    twof.two_f_model(dense_f, bad_f)

        for bad_i in (sparse_i, nested_i):
            with self.subTest(api="read_plan", layout=bad_i.layout, nested=bad_i.is_nested):
                with self.assertRaisesRegex(TypeError, "dense"):
                    mcgill_read_plan(bad_i)

        plan = mcgill_read_plan(dense_i)
        for bad in (sparse_i, sparse_f, sparse_csr_f, nested_i, nested_f, jagged_f):
            with self.subTest(api="reads", layout=bad.layout, nested=bad.is_nested):
                with self.assertRaisesRegex(TypeError, "dense"):
                    plan.reads(bad)

        for bad in (sparse_f, sparse_csr_f, nested_f, jagged_f):
            with self.subTest(api="score", layout=bad.layout, nested=bad.is_nested):
                with self.assertRaisesRegex(TypeError, "dense"):
                    waveform.score(dense_i, bad)

        dense_b_i = dense_i[None]
        dense_b_f = dense_f[None]
        sparse_b_i = dense_b_i.to_sparse()
        sparse_b_f = dense_b_f.to_sparse()
        for ref_arg, test_arg in (
            (sparse_b_i, dense_b_f),
            (dense_b_i, sparse_b_f),
            (nested_i, dense_b_f),
            (dense_b_i, nested_f),
        ):
            with self.subTest(api="score_batch", ref_sparse=ref_arg.is_sparse, test_sparse=test_arg.is_sparse):
                with self.assertRaisesRegex(TypeError, "dense"):
                    batch.score_batch(ref_arg, test_arg)

    def test_autocast_disabled_inside_two_f_model(self):
        i = torch.arange(8192)
        tgt = ((6000 * (2 * ((i // 37) % 2) - 1)).float() / 32768)[None]
        y_base = (tgt * 0.5).clone().requires_grad_()
        base_score = twof.two_f_model(y_base, tgt)
        base_grad, = torch.autograd.grad(base_score.sum(), y_base)

        seen_autocast = []
        orig_score_batch = batch.score_batch

        def spy_score_batch(*args, **kwargs):
            seen_autocast.append(torch.is_autocast_enabled("cpu"))
            return orig_score_batch(*args, **kwargs)

        y_ac = (tgt * 0.5).clone().requires_grad_()
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            self.assertTrue(torch.is_autocast_enabled("cpu"))
            with patch("torch2fmodel.functional.score_batch", spy_score_batch):
                ac_score = twof.two_f_model(y_ac, tgt)
            ac_grad, = torch.autograd.grad(ac_score.sum(), y_ac)

        self.assertEqual(seen_autocast, [False])
        torch.testing.assert_close(ac_score, base_score, rtol=0, atol=0)
        torch.testing.assert_close(ac_grad, base_grad, rtol=0, atol=0)

    def test_sample_rate_strict_int_in_read_plan_and_batch(self):
        ref = torch.zeros((1, 4096), dtype=torch.int16)
        for bad_type in (48000.0, 48000 + 0j, True, False, "48000"):
            with self.subTest(sample_rate=bad_type):
                with self.assertRaises(TypeError):
                    mcgill_read_plan(ref, sample_rate=bad_type)
                with self.assertRaises(TypeError):
                    waveform.score(ref, ref, sample_rate=bad_type)
                with self.assertRaises(TypeError):
                    batch.score_batch(ref[None], ref[None], sample_rate=bad_type)
                with self.assertRaises(TypeError):
                    batch.features_batch(ref[None], ref[None], sample_rate=bad_type)
        with self.assertRaises(ValueError):
            mcgill_read_plan(ref, sample_rate=44100)
        with self.assertRaises(ValueError):
            batch.score_batch(ref[None], ref[None], sample_rate=44100)

    def test_read_plan_reads_validates_eagerly_and_checks_float64_bounds(self):
        active = torch.full((1, 4096), 201, dtype=torch.int16)
        empty_ref = torch.zeros((1, 4096), dtype=torch.int16)

        for ref in (active, empty_ref):
            plan = mcgill_read_plan(ref)
            # Must raise on call WITHOUT calling next() or list()!
            with self.assertRaises(TypeError):
                plan.reads(ref.float())
            with self.assertRaises(TypeError):
                plan.reads("not-a-tensor")
            with self.assertRaises(ValueError):
                plan.reads(ref[:, :-1])
            for invalid in (float("nan"), float("inf"), float("-inf"), -32768.01, 32767.01):
                bad = ref.double()
                bad[0, -1] = invalid
                with self.subTest(empty=not plan.retained, invalid=invalid):
                    with self.assertRaises(ValueError):
                        plan.reads(bad)


if __name__ == "__main__":
    unittest.main()
