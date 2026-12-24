"""Active-lane chunking for mixed-activity batches: FFT counts, saved storage, parity and AD."""
import importlib.util
import unittest
from unittest.mock import patch
import weakref

import torch
from torch.autograd import forward_ad

import torch2fmodel as twof
from torch2fmodel.batch import features_batch, score_batch
from torch2fmodel.read_plan import mcgill_read_plan
from torch2fmodel.score import score_from_features


def _mixed_waveforms(stops, *, channels=1):
    """Build deterministic waveforms whose reference frames stop at the requested hops."""
    length = max(max(stops), 1) * 1024
    t = torch.arange(length)
    wave = 200 * (2 * ((t // 24) % 2) - 1)
    detail = 2 * ((t // 13) % 2) - 1
    refs, tests = [], []
    for i, n in enumerate(stops):
        r = ((wave + 8 * detail) * (t < n * 1024)).short()
        p = (wave + (16 + i) * detail).double()
        if channels == 2:
            r = torch.stack((r, r.roll(7)))
            p = torch.stack((p, p.roll(7) + detail))
        else:
            r = r[None]
            p = p[None]
        refs.append(r)
        tests.append(p)
    ref = torch.stack(refs)
    test = torch.stack(tests)
    planned = [(p.retained.start, p.retained.stop) for p in (mcgill_read_plan(r) for r in ref)]
    expected = [(0, n) for n in stops]
    if planned != expected:
        raise AssertionError(f"Expected frame spans {expected}, got {planned}")
    return ref, test


def _count_fft_windows(fn):
    windows = 0
    rfft = torch.fft.rfft

    def observe(x, *args, **kwargs):
        nonlocal windows
        result = rfft(x, *args, **kwargs)
        if x.shape[-1] != 2048 or kwargs.get("dim") != -1 or result.shape[-1] != 1025:
            raise AssertionError(f"Unexpected FFT shape {x.shape} -> {result.shape}")
        windows += x.numel() // 2048
        return result

    with torch.no_grad(), patch.object(torch.fft, "rfft", observe):
        value = fn()
    return windows, value


def _saved_backward_bytes(fn):
    # Count on one thread. CPU powers are padded to the thread count, which would
    # otherwise inflate these small tiles and make the byte totals depend on the host.
    threads = torch.get_num_threads()
    live = weakref.WeakValueDictionary()

    def pack(x):
        saved = x.detach()
        live[id(saved)] = saved
        return saved

    torch.set_num_threads(1)
    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            out = fn()
    finally:
        torch.set_num_threads(threads)
    stores = (x.untyped_storage() for x in live.values())
    saved_bytes = sum({s.data_ptr(): s.nbytes() for s in stores}.values())
    return saved_bytes, out


class MixedActivityBatch(unittest.TestCase):
    def test_mixed_batch_reduces_fft_windows_and_backward_storage(self):
        # Same 1 : 1/4 : 0 : 0 occupancy ratio as issue 307 (128, 32, 0, 0 at chunk 16),
        # scaled down to (16, 4, 0, 0) at chunk 4 for fast unit tests.
        ref, test = _mixed_waveforms((16, 4, 0, 0))
        full_ref, full_test = _mixed_waveforms((16, 16, 16, 16))
        chunk = 4

        batch_windows, batch_scores = _count_fft_windows(
            lambda: score_batch(ref, test, chunk_frames=chunk)
        )
        grouped_windows, grouped_scores = _count_fft_windows(
            lambda: tuple(
                torch.cat(field)
                for field in zip(
                    *(score_batch(r, t, chunk_frames=chunk)
                      for r, t in zip(ref.split((1, 1, 2)), test.split((1, 1, 2)), strict=True)),
                    strict=True,
                )
            )
        )
        full_windows, _ = _count_fft_windows(
            lambda: score_batch(full_ref, full_test, chunk_frames=chunk)
        )

        # 2 streams * (16 + 4) = 40 windows instead of 2 * 4 * 16 = 128.
        self.assertEqual(full_windows, 128)
        self.assertEqual(grouped_windows, 40)
        self.assertEqual(batch_windows, 40)
        torch.testing.assert_close(batch_scores.raw, grouped_scores[0], rtol=0, atol=4e-8)
        torch.testing.assert_close(batch_scores.clipped, grouped_scores[1], rtol=0, atol=4e-8)

        # Saved backward tensor storage must drop alongside FFT work (~3x vs full batch).
        x_batch = test.clone().requires_grad_()
        batch_bytes, graph_batch = _saved_backward_bytes(
            lambda: score_batch(ref, x_batch, chunk_frames=chunk)
        )
        x_full = full_test.clone().requires_grad_()
        full_bytes, _ = _saved_backward_bytes(
            lambda: score_batch(full_ref, x_full, chunk_frames=chunk)
        )
        grouped_inputs = [t.clone().requires_grad_() for t in test.split((1, 1, 2))]
        grouped_bytes, _ = _saved_backward_bytes(
            lambda: [score_batch(r, t, chunk_frames=chunk)
                     for r, t in zip(ref.split((1, 1, 2)), grouped_inputs, strict=True)]
        )
        self.assertLess(batch_bytes, full_bytes * 0.45)
        self.assertLess(batch_bytes, grouped_bytes * 1.15)

        # Verify gradients match solo runs with zero cross-lane leakage.
        for i in range(4):
            grad, = torch.autograd.grad(graph_batch.raw[i], x_batch, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            others = torch.cat([grad[j] for j in range(4) if j != i])
            self.assertEqual(others.count_nonzero().item(), 0)
            solo_x = test[i:i + 1].clone().requires_grad_()
            solo_raw = score_batch(ref[i:i + 1], solo_x, chunk_frames=chunk).raw[0]
            solo_grad, = torch.autograd.grad(solo_raw, solo_x)
            torch.testing.assert_close(grad[i], solo_grad[0], rtol=1e-9, atol=1e-12)
            if i >= 2:
                self.assertEqual(grad[i].count_nonzero().item(), 0)
            else:
                self.assertGreater(grad[i].abs().max().item(), 0)

    def test_shuffled_noncontiguous_lanes_preroll_and_empty_retained(self):
        # Stereo fixture crossing the 24-frame modulation delay with five distinct plans:
        # silent (0, 0), short (0, 6), late-onset with preroll (10, 28),
        # impulse-only empty retained (2, 2), and medium (0, 14).
        g = torch.Generator().manual_seed(307)
        samples = 28 * 1024
        base = (3000 * torch.randn((2, samples), generator=g, dtype=torch.float64)).round().short()
        silent = torch.zeros_like(base)
        short = base.clone()
        short[:, 6 * 1024:] = 0
        late = base.clone()
        late[:, :10 * 1024 + 600] = 0
        impulse = torch.zeros_like(base)
        impulse[0, 3000] = 201  # retained = range(2, 2): empty retained with stop=2
        medium = base.clone()
        medium[:, 14 * 1024:] = 0

        ref = torch.stack((silent, short, late, impulse, medium))
        noise = 1200 * torch.randn(ref.shape, generator=g, dtype=torch.float64)
        test = (ref.double() + noise).clamp(-32768, 32767)

        plans = [mcgill_read_plan(r) for r in ref]
        self.assertEqual([(p.retained.start, p.retained.stop) for p in plans],
                         [(0, 0), (0, 6), (10, 28), (2, 2), (0, 14)])
        self.assertFalse(plans[0].retained)
        self.assertFalse(plans[3].retained)

        solo = []
        for i in range(5):
            x = test[i:i + 1].clone().requires_grad_()
            feat = features_batch(ref[i:i + 1], x, chunk_frames=4)
            sc = score_from_features(*feat)
            grad, = torch.autograd.grad(sc.raw[0], x)
            solo.append((feat.avg_mod_diff_1b[0].detach(), feat.adb_b[0].detach(),
                         sc.raw[0].detach(), sc.clipped[0].detach(), grad[0]))
        for i in (1, 2, 4):
            self.assertTrue(0 < solo[i][3].item() < 100)
            self.assertGreater(solo[i][4].abs().max().item(), 0)
        for i in (0, 3):
            self.assertEqual(solo[i][4].count_nonzero().item(), 0)

        for order, chunk, strided in (
            ((0, 1, 2, 3, 4), 4, False),
            ((4, 3, 2, 1, 0), 8, False),
            ((1, 3, 4, 0, 2), 6, True),
        ):
            with self.subTest(order=order, chunk=chunk, strided=strided):
                idx = list(order)
                r = ref[idx]
                t = test[idx]
                if strided:
                    r = torch.stack((r, r), -1)[..., 0]
                    t = torch.stack((t, t), -1)[..., 0]
                    self.assertFalse(r.is_contiguous())
                    self.assertFalse(t.is_contiguous())

                ordered_plans = [plans[j] for j in order]
                stop = max(p.retained.stop for p in ordered_plans if p.retained)
                expected_windows = sum(
                    2 * sum(1 for p in ordered_plans if p.retained and p.retained.stop > s)
                    * min(chunk, stop - s)
                    * 2  # stereo channels
                    for s in range(0, stop, chunk)
                )
                windows, features = _count_fft_windows(
                    lambda r=r, t=t, chunk=chunk: features_batch(r, t, chunk_frames=chunk)
                )
                self.assertEqual(windows, expected_windows)

                leaf = t.clone().requires_grad_()
                scores = score_batch(r, leaf, chunk_frames=chunk)
                for pos, orig in enumerate(order):
                    exp_mod, exp_adb, exp_raw, exp_clip, exp_grad = solo[orig]
                    torch.testing.assert_close(features.avg_mod_diff_1b[pos], exp_mod, rtol=0, atol=1e-8)
                    torch.testing.assert_close(features.adb_b[pos], exp_adb, rtol=0, atol=1e-9)
                    torch.testing.assert_close(scores.raw[pos].detach(), exp_raw, rtol=0, atol=4e-8)
                    torch.testing.assert_close(scores.clipped[pos].detach(), exp_clip, rtol=0, atol=4e-8)
                    grad, = torch.autograd.grad(scores.raw[pos], leaf, retain_graph=True)
                    others = torch.cat([grad[k] for k in range(len(order)) if k != pos])
                    self.assertEqual(others.count_nonzero().item(), 0)
                    scale = max(exp_grad.abs().max().item(), 1.0)
                    torch.testing.assert_close(grad[pos], exp_grad, rtol=0, atol=1e-9 * scale)

    def test_all_empty_retained_with_nonzero_stop_runs_zero_ffts(self):
        # An impulse at sample 3000 yields retained = range(2, 2): empty, yet stop == 2.
        ref = torch.zeros((3, 1, 5 * 1024), dtype=torch.int16)
        ref[0, 0, 3000] = 201
        ref[2, 0, 2000] = 201
        test = torch.full(ref.shape, 500.0, dtype=torch.float64)
        self.assertEqual([(p.retained.start, p.retained.stop)
                          for p in (mcgill_read_plan(r) for r in ref)],
                         [(2, 2), (0, 0), (1, 1)])
        windows, scores = _count_fft_windows(lambda: score_batch(ref, test, chunk_frames=4))
        self.assertEqual(windows, 0)
        self.assertEqual(scores.clipped.tolist(), [100.0, 100.0, 100.0])

        leaf = test.clone().requires_grad_()
        raw = score_batch(ref, leaf, chunk_frames=4).raw
        for i in range(3):
            grad, = torch.autograd.grad(raw[i], leaf, retain_graph=True)
            self.assertEqual(grad.count_nonzero().item(), 0)

    def test_forward_ad_double_backward_func_and_inference_mode(self):
        ref, test = _mixed_waveforms((12, 4, 0))
        g = torch.Generator().manual_seed(17)
        direction = torch.randn(test.shape, generator=g, dtype=torch.float64)
        chunk = 4

        leaf = test.clone().requires_grad_()
        raw = score_batch(ref, leaf, chunk_frames=chunk).raw
        grad, = torch.autograd.grad(raw.sum(), leaf, create_graph=True)
        hvp, = torch.autograd.grad((grad * direction).sum(), leaf)
        self.assertTrue(torch.isfinite(hvp).all())
        self.assertEqual(grad[2].count_nonzero().item(), 0)
        self.assertEqual(hvp[2].count_nonzero().item(), 0)
        self.assertGreater(hvp[0].abs().max().item(), 0)
        self.assertGreater(hvp[1].abs().max().item(), 0)

        with forward_ad.dual_level():
            dual = forward_ad.make_dual(test.clone(), direction)
            tangent = forward_ad.unpack_dual(score_batch(ref, dual, chunk_frames=chunk).raw).tangent
            self.assertEqual(tangent[2].item(), 0.0)
            torch.testing.assert_close(tangent.sum(), (grad.detach() * direction).sum(), rtol=1e-9, atol=1e-12)

        func_grad = torch.func.grad(lambda p: score_batch(ref, p, chunk_frames=chunk).raw.sum())(test)
        torch.testing.assert_close(func_grad, grad.detach(), rtol=0, atol=1e-12)

        with torch.inference_mode():
            inf_scores = score_batch(ref, test, chunk_frames=chunk)
        torch.testing.assert_close(inf_scores.raw, raw.detach(), rtol=0, atol=0)

        int_test = test.round().short()
        int_scores = score_batch(ref, int_test, chunk_frames=chunk)
        int_solo = torch.cat([score_batch(r[None], t[None], chunk_frames=chunk).raw
                              for r, t in zip(ref, int_test, strict=True)])
        torch.testing.assert_close(int_scores.raw, int_solo, rtol=0, atol=4e-8)

    def test_two_f_model_and_metric_mixed_activity_parity(self):
        ref, test = _mixed_waveforms((16, 4, 0, 0))
        target = ref.double() / 32768
        preds = test / 32768
        chunk = 4

        windows, scores = _count_fft_windows(
            lambda: twof.two_f_model(preds, target, channel_dim=1, chunk_frames=chunk)
        )
        self.assertEqual(windows, 40)
        grouped = torch.cat([
            twof.two_f_model(p, t, channel_dim=1, chunk_frames=chunk)
            for p, t in zip(preds.split((1, 1, 2)), target.split((1, 1, 2)), strict=True)
        ])
        torch.testing.assert_close(scores, grouped, rtol=0, atol=4e-8)

        if importlib.util.find_spec("torchmetrics") is not None:
            metric = twof.TwoFModel(channel_dim=1, chunk_frames=chunk)
            leaf = preds.clone().requires_grad_()
            mean = metric(leaf, target)
            torch.testing.assert_close(mean.detach(), scores.mean(), rtol=0, atol=0)
            mean.backward()
            self.assertEqual(leaf.grad[2:].count_nonzero().item(), 0)
            self.assertGreater(leaf.grad[0].abs().max().item(), 0)
            self.assertGreater(leaf.grad[1].abs().max().item(), 0)

    def test_issue_306_near_threshold_witness_in_mixed_batch(self):
        # https://github.com/turian/torch2fmodel/issues/306 and #307:
        # Batching the near-threshold witness with a silent-reference lane drops
        # the silent lane before spectral work, so the active lane reproduces its
        # batch-of-one score and gradient without silent-lane interference.
        pcm = torch.zeros(8193, dtype=torch.int16)
        pcm[:1025] = 12000 * (2 * ((torch.arange(1025) // 17) % 2) - 1)
        pcm[2200] = 201
        target = pcm.float() / 32768
        tuned = (target.double() * float.fromhex("0x1.f5ac24e108cd2p-1")).float()
        tuned[2048:3072] = 4000 * (2 * ((torch.arange(1024) // 3) % 2) - 1) / 32768
        tuned[1025] = float.fromhex("-0x1.77883p-20")
        tuned[1027] = float.fromhex("-0x1.e74648p-46")
        silent_target = torch.zeros_like(target)
        silent_pred = tuned.clone()

        precursors = twof.batch._batch_precursors
        observed = []

        def record(*args, **kwargs):
            rows = precursors(*args, **kwargs)
            observed.append(rows)
            return rows

        for chunk in (1, 16):
            solo_leaf = tuned[None].clone().requires_grad_()
            with patch.object(twof.batch, "_batch_precursors", record):
                solo_score = twof.two_f_model(solo_leaf, target[None], chunk_frames=chunk)
            solo_rows, = observed
            observed.clear()
            self.assertAlmostEqual(solo_rows.probability[0, 0].item(), 0.5, delta=1e-12)
            solo_grad, = torch.autograd.grad(solo_score[0], solo_leaf)

            for order in ((0, 1), (1, 0)):
                with self.subTest(chunk=chunk, order=order):
                    preds = torch.stack((tuned, silent_pred))[list(order)]
                    targets = torch.stack((target, silent_target))[list(order)]
                    active_pos = order.index(0)
                    silent_pos = order.index(1)

                    windows, scores = _count_fft_windows(
                        lambda preds=preds, targets=targets, chunk=chunk: twof.two_f_model(
                            preds, targets, chunk_frames=chunk
                        )
                    )
                    # Only the single active witness lane runs (2 streams * 1 lane * 2 frames).
                    self.assertEqual(windows, 4)
                    torch.testing.assert_close(scores[active_pos], solo_score[0].detach(), rtol=0, atol=0)
                    self.assertEqual(scores[silent_pos].item(), 100.0)

                    leaf = preds.clone().requires_grad_()
                    with patch.object(twof.batch, "_batch_precursors", record):
                        mixed = twof.two_f_model(leaf, targets, chunk_frames=chunk)
                    rows, = observed
                    observed.clear()
                    self.assertEqual(rows.retained_mask[active_pos].tolist(), [True, True])
                    self.assertEqual(rows.retained_mask[silent_pos].tolist(), [False, False])
                    torch.testing.assert_close(
                        rows.probability[active_pos], solo_rows.probability[0], rtol=0, atol=0
                    )
                    grad_active, = torch.autograd.grad(mixed[active_pos], leaf, retain_graph=True)
                    torch.testing.assert_close(grad_active[active_pos], solo_grad[0], rtol=0, atol=0)
                    self.assertEqual(grad_active[silent_pos].count_nonzero().item(), 0)
                    grad_silent, = torch.autograd.grad(mixed[silent_pos], leaf)
                    self.assertEqual(grad_silent.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
