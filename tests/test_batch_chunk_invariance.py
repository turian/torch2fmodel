"""Fixed-order reduction checks for critical-band excitation and 2f scoring.

Part of https://github.com/turian/torch2fmodel/issues/306.

Scope and remaining limitations:
- `_apply_grouping` replaces dense BLAS `weighted @ overlap` with a compact
  gather plus ascending `cumsum`, matching McGill `PQgroupCB` ascending bin
  summation order and eliminating shape-, row-order-, and thread-dependent
  grouping drift on CPU.
- `_spread` replaces `.sum(dim=-2)` with ascending `.cumsum(dim=-2)[..., -1, :]`,
  locking source-band summation order (McGill `PQspreadCB` uses a recursion
  rather than an ascending sum).
- Remaining mechanism: PyTorch CPU elementwise `pow(0.4)` and `pow(2.5)` inside
  `_spread` use a vectorized body plus a scalar tail that can differ by 1 ULP
  depending on tensor length and thread partitioning (observed on Linux x86-64
  AVX512 in 2-4 excitation cells at bands 103, 104, and 108 on seed-2 rows 4
  and 5 in batches of >= 5 spectra). A witness tuned to `Pc = 0.5` through upper
  bands can therefore still split across batch size, `chunk_frames`, or threads.
"""
import math
import unittest

import torch

from _bitwise import same_bits
import torch2fmodel as twof
from torch2fmodel import batch, detection, excitation, waveform
from torch2fmodel._basic_bands import BANDS_HZ


def _issue_306_witness():
    """Return the pinned float32 witness from issue #306 (pcm16, target, tuned)."""
    pcm = torch.zeros(8193, dtype=torch.int16)
    pcm[:1025] = 12000 * (2 * ((torch.arange(1025) // 17) % 2) - 1)
    pcm[2200] = 201
    target = pcm.float() / 32768
    tuned = (target.double() * float.fromhex("0x1.f5ac24e108cd2p-1")).float()
    tuned[2048:3072] = 4000 * (2 * ((torch.arange(1024) // 3) % 2) - 1) / 32768
    tuned[1025] = float.fromhex("-0x1.77883p-20")
    tuned[1027] = float.fromhex("-0x1.e74648p-46")
    return pcm, target, tuned


def _bracket_first_frame_pc(pcm, base_test):
    """Bisect sample 1024 in float64 to bracket the strict Pc > 0.5 boundary within 1e-13."""
    def first_pc(sample_value):
        cand = base_test.clone()
        cand[0, 1024] = sample_value
        return waveform._precursors(pcm, cand).probability[0].item()

    center = base_test[0, 1024].item()
    # Expand symmetrically until one endpoint is <= 0.5 and the other is > 0.5.
    step = 1e-3
    lo_val, hi_val = center - step, center + step
    lo_pc, hi_pc = first_pc(lo_val), first_pc(hi_val)
    while (lo_pc > 0.5) == (hi_pc > 0.5):
        step *= 2
        lo_val, hi_val = center - step, center + step
        lo_pc, hi_pc = first_pc(lo_val), first_pc(hi_val)
        if step > 1000:
            raise AssertionError("Failed to bracket Pc = 0.5 around the witness")

    if lo_pc > 0.5:
        lo_val, hi_val = hi_val, lo_val
        lo_pc, hi_pc = hi_pc, lo_pc

    for _ in range(52):
        mid = 0.5 * (lo_val + hi_val)
        if mid == lo_val or mid == hi_val:
            break
        mid_pc = first_pc(mid)
        if mid_pc > 0.5:
            hi_val, hi_pc = mid, mid_pc
        else:
            lo_val, lo_pc = mid, mid_pc
        if (0.5 - lo_pc) <= 1e-13 and (hi_pc - 0.5) <= 1e-13:
            break

    below, above = base_test.clone(), base_test.clone()
    below[0, 1024] = lo_val
    above[0, 1024] = hi_val
    return below, lo_pc, above, hi_pc


class ExcitationInvariance(unittest.TestCase):
    def test_grouping_matches_ascending_bin_sum_and_is_shape_invariant(self):
        """Check that `_apply_grouping` matches McGill ascending bin order and is shape-invariant.

        On CPU, grouped `band_power` is bitwise invariant across batch shapes,
        ranks, and row positions. On this fixture (seed 306), `unsmeared` also
        matches bitwise; see the module docstring regarding remaining CPU `pow`
        tail sensitivity in `_spread` on other seeds and shapes.
        """
        g = torch.Generator().manual_seed(306)
        power = torch.rand((6, 1025), generator=g, dtype=torch.float64) * 1e6
        hz = torch.arange(1025, dtype=torch.float64) * (48000 / 2048)
        low, _, high = hz.new_tensor(BANDS_HZ).unbind(dim=-1)
        overlap = excitation._overlap_weights(hz, low, high)

        # Independent sequential left-to-right bin sum for spectrum 0.
        constants = excitation._excitation_constants(torch.device("cpu"))
        weighted0 = power[0] * constants.gain
        expected = torch.empty(109, dtype=torch.float64)
        for band in range(109):
            acc = 0.0
            for k in range(1025):
                w = overlap[k, band].item()
                if w > 0.0:
                    acc += weighted0[k].item() * w
            expected[band] = max(acc, 1e-12)

        single = excitation.mcgill_excitation(power[0])

        # Same spectrum at different batch sizes, ranks, and row positions must match bitwise.
        for label, batch_power, index in (
            ("M=2 row 0", power[:2], (0,)),
            ("M=2 row 1", power[:2].flip(0), (1,)),
            ("M=6 row 3", torch.cat([power[1:4], power[:1], power[4:]]), (3,)),
            ("4D [2,3,1,1025] row (1,2,0)", power.flip(0).reshape(2, 3, 1, 1025), (1, 2, 0)),
        ):
            with self.subTest(label):
                out = excitation.mcgill_excitation(batch_power)
                self.assertTrue(same_bits(out.band_power[index], single.band_power))
                self.assertTrue(same_bits(out.unsmeared[index], single.unsmeared))

        # Grouping matches exact left-to-right McGill bin accumulation.
        self.assertTrue(same_bits(single.band_power, expected))
        # Negative control: reversing bin summation order changes rounded band powers.
        reversed_bins = constants.band_bins.flip(-1)
        reversed_weights = constants.band_weights.flip(-1)
        reversed_grouped = excitation._apply_grouping(weighted0, reversed_bins, reversed_weights)
        self.assertFalse(same_bits(reversed_grouped, expected))

        # Compact table preserves every nonzero overlap weight with no loss.
        self.assertEqual(tuple(constants.band_bins.shape), (109, 27))
        self.assertEqual(tuple(constants.band_weights.shape), (109, 27))
        self.assertEqual(int((constants.band_weights > 0).sum().item()), 875)
        reconstructed = torch.zeros_like(overlap.T)
        reconstructed.scatter_add_(-1, constants.band_bins, constants.band_weights)
        self.assertTrue(same_bits(reconstructed, overlap.T))

        # Degenerate zero-overlap table returns the exact 1e-12 floor without error.
        empty_bins, empty_weights = excitation._grouping_table(torch.zeros((1025, 3), dtype=torch.float64))
        self.assertEqual(tuple(empty_weights.shape), (3, 0))
        floored = excitation._apply_grouping(weighted0, empty_bins, empty_weights)
        self.assertTrue(same_bits(floored, torch.full((3,), 1e-12, dtype=torch.float64)))

    def test_spread_matches_ascending_source_band_sum_and_is_shape_invariant(self):
        """Check that `_spread` uses ascending source-band reduction order.

        The expected tensor reuses `_spread`'s power-law formula, so this test
        verifies only the ascending source-band reduction order (McGill
        `PQspreadCB` uses a recursion rather than an ascending sum). Shape
        invariance here is observed on seed 307; PyTorch CPU elementwise
        `pow(0.4)`/`pow(2.5)` vectorized-body vs. scalar-tail 1-ULP differences
        remain possible on other seeds, batch sizes (e.g., >= 5), or thread counts.
        """
        g = torch.Generator().manual_seed(307)
        pitch = torch.rand((5, 109), generator=g, dtype=torch.float64) * 1e6 + 1.0
        constants = excitation._excitation_constants(torch.device("cpu"))
        center = constants.center

        # Independent sequential source-band sum for row 0.
        n = center.numel()
        bands = torch.arange(n)
        distance = bands.unsqueeze(0) - bands.unsqueeze(1)
        lower = 10 ** (-2.7 / 4)
        upper = 10 ** ((-2.4 - 23 / center) / 4) * pitch[0].pow(0.2 / 4)
        lower_sum = (1 - lower ** (1 + bands.to(torch.float64))) / (1 - lower)
        upper_sum = (1 - upper.pow(n - bands)) / (1 - upper)
        normalized = pitch[0] / (lower_sum + upper_sum - 1)
        transfer = torch.where(distance > 0,
                               upper.unsqueeze(-1).pow(distance.clamp_min(0)),
                               lower ** (-distance).clamp_min(0).to(torch.float64))
        terms = (normalized.unsqueeze(-1) * transfer).pow(0.4)
        acc = torch.zeros(109, dtype=torch.float64)
        for src in range(109):
            acc = acc + terms[src]
        expected = acc.pow(1 / 0.4)

        single = excitation._spread(pitch[0], center)
        self.assertTrue(same_bits(single, expected))
        # Negative control: reversing source-band summation order changes rounded excitation.
        reversed_spread = terms.flip(-2).cumsum(dim=-2)[-1, :].pow(1 / 0.4)
        self.assertFalse(same_bits(reversed_spread, expected))
        for label, batch_pitch, index in (
            ("M=2 row 1", pitch[:2].flip(0), (1,)),
            ("M=5 row 0", pitch, (0,)),
            ("3D [2,2,109] row (1,1)", pitch[:4].flip(0).reshape(2, 2, 109), (1, 1)),
        ):
            with self.subTest(label):
                self.assertTrue(same_bits(excitation._spread(batch_pitch, center)[index], single))


class ThresholdGradients(unittest.TestCase):
    """Gradients at the detector's boundaries (https://github.com/turian/torch2fmodel/issues/323)."""

    def test_adbb_gradient_of_the_only_frame_at_the_detection_threshold(self):
        # A tone added to the reference decides frame 0. No other frame is detected, so
        # ADBB and its gradient are exactly zero below Pc = 0.5 and come from frame 0 above.
        t = torch.arange(2048, dtype=torch.float64) / 48000
        tone = 60 * torch.sin(2 * math.pi * 9000 * t)
        pcm = (3000 * torch.sin(2 * math.pi * 300 * t) + tone).round().short()[None]

        def preds(gain):
            return pcm.double() + gain * tone

        low, high = 0.0, 1.0
        for _ in range(50):
            mid = (low + high) / 2
            if waveform._precursors(pcm, preds(mid)).probability[0] > 0.5:
                high = mid
            else:
                low = mid

        paths = {
            "scalar": lambda x: waveform.features(pcm, x).adb_b,
            "batch": lambda x: batch.features_batch(pcm[None], x[None]).adb_b[0],
        }
        for gain, detected in ((low, False), (high, True)):
            rows = waveform._precursors(pcm, preds(gain))
            self.assertAlmostEqual(rows.probability[0].item(), 0.5, delta=1e-9)
            self.assertEqual((rows.probability > 0.5).nonzero().flatten().tolist(), [0] if detected else [])
            self.assertGreater(rows.steps[0].item(), 0)
            for name, adbb in paths.items():
                with self.subTest(path=name, detected=detected):
                    x = preds(gain).requires_grad_()
                    value = adbb(x)
                    grad, = torch.autograd.grad(value, x)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertEqual(value.item() > 0, detected)
                    self.assertEqual(bool(grad.any()), detected)

    def test_gradients_beside_the_truncation_and_sign_boundaries(self):
        # Level differences at and beside 0 dB (the sign) and 1 dB (the truncation).
        # Steps are zero below a whole decibel, so only beyond it do they move with test.
        for level in (1e2, 1e4, 1e6, 1e8):
            reference = torch.full((1, 109), level, dtype=torch.float64)
            for decibels in (-1 - 1e-9, -1 + 1e-9, -1e-9, 0.0, 1e-9, 1 - 1e-9, 1 + 1e-9):
                with self.subTest(level=level, decibels=decibels):
                    test = (reference * 10 ** (-decibels / 10)).requires_grad_()
                    result = detection.mcgill_detection(reference, test)
                    self.assertEqual(result.trunc_db[0, 0].item(), math.trunc(decibels))
                    pc, = torch.autograd.grad(result.pc, test, retain_graph=True)
                    qc, = torch.autograd.grad(result.qc, test)
                    self.assertTrue(torch.isfinite(pc).all() and torch.isfinite(qc).all())
                    self.assertEqual(bool(qc.any()), abs(decibels) > 1)


class BatchChunkInvariance(unittest.TestCase):
    def test_issue_306_witness_is_invariant_across_scalar_batch_order_and_chunk(self):
        """Check that the pinned #306 witness agrees across scalar/batch/order/chunk on CPU.

        Fixed-order grouping and spreading reductions place all tested CPU
        arrangements on the same side of `Pc > 0.5` for this witness. The exact
        `Pc[0]` value still varies across CPU platforms (e.g., 0.5000000000000036
        or 0.5000000000000083 on Linux x86-64 CI vs. 0.5000000000000125 on macOS
        arm64) and is not an established McGill v1r0 reference value.
        """
        pcm, target, tuned = _issue_306_witness()
        neighbor = (target.double() * 0.7).float()
        neighbor[2048:3072] = -tuned[2048:3072]
        low, high = tuned.clone(), tuned.clone()
        low[1024] = tuned[1024].nextafter(tuned.new_tensor(-1))
        high[1024] = tuned[1024].nextafter(tuned.new_tensor(1))

        scalar_rows = waveform._precursors(pcm[None], tuned[None].double() * 32768)
        scalar_feat = waveform.features(pcm[None], tuned[None].double() * 32768)
        scalar_score = waveform.score(pcm[None], tuned[None].double() * 32768)

        self.assertEqual(list(scalar_rows.plan.retained), [0, 1])
        self.assertAlmostEqual(scalar_rows.probability[0].item(), 0.5, delta=1e-12)
        self.assertEqual(scalar_rows.steps[0].item(), 0.0)
        self.assertGreater(scalar_rows.steps[1].item(), 0.0)
        self.assertTrue(0 < scalar_score.clipped.item() < 100)

        cases = (
            ("singleton", [tuned], 0),
            ("duplicate", [tuned, tuned], 0),
            ("duplicate row 1", [tuned, tuned], 1),
            ("mixed [y, z]", [tuned, neighbor], 0),
            ("mixed [z, y]", [neighbor, tuned], 1),
            ("bracket [y, low, high]", [tuned, low, high], 0),
            ("bracket [high, low, y]", [high, low, tuned], 2),
        )
        for chunk in (1, 16):
            for label, items, pos in cases:
                with self.subTest(chunk=chunk, case=label):
                    preds = torch.stack(items)
                    ref = pcm[None, None].expand(len(items), 1, -1)
                    tst = preds[:, None].double() * 32768
                    rows = batch._batch_precursors(ref, tst, chunk_frames=chunk)
                    feat = batch.features_batch(ref, tst, chunk_frames=chunk)
                    score = batch.score_batch(ref, tst, chunk_frames=chunk)
                    norm = twof.two_f_model(preds, target.expand_as(preds), chunk_frames=chunk)

                    self.assertEqual(rows.retained_mask[pos].tolist(), [True, True])
                    self.assertTrue(same_bits(rows.probability[pos], scalar_rows.probability))
                    self.assertTrue(same_bits(rows.steps[pos], scalar_rows.steps))
                    self.assertEqual((rows.probability[pos] > 0.5).tolist(),
                                     (scalar_rows.probability > 0.5).tolist())
                    self.assertEqual(feat.adb_b[pos].item(), scalar_feat.adb_b.item())
                    self.assertEqual(score.raw[pos].item(), scalar_score.raw.item())
                    self.assertAlmostEqual(score.raw[pos].item(), scalar_score.raw.item(), delta=4e-8)
                    self.assertEqual(norm[pos].item(), scalar_score.clipped.item())

    def test_tight_bracket_preserves_strict_threshold_and_batch_invariance(self):
        """Bracket `Pc = 0.5` on the current CPU and verify consistent decisions across arrangements."""
        pcm, target, tuned = _issue_306_witness()
        base_test = tuned[None].double() * 32768
        below, lo_pc, above, hi_pc = _bracket_first_frame_pc(pcm[None], base_test)

        # Verify both sides sit within 1e-13 of 0.5 and straddle the strict > 0.5 threshold.
        self.assertLessEqual(lo_pc, 0.5)
        self.assertGreater(hi_pc, 0.5)
        self.assertLessEqual(0.5 - lo_pc, 1e-13)
        self.assertLessEqual(hi_pc - 0.5, 1e-13)

        scalar_below = waveform.score(pcm[None], below)
        scalar_above = waveform.score(pcm[None], above)
        feat_below = waveform.features(pcm[None], below)
        feat_above = waveform.features(pcm[None], above)
        # Strict threshold: crossing 0.5 halves mean steps, shifting ADBB by log10(2).
        self.assertAlmostEqual(feat_below.adb_b.item() - feat_above.adb_b.item(), math.log10(2), delta=1e-9)
        self.assertAlmostEqual(scalar_above.raw.item() - scalar_below.raw.item(),
                               27.1451 * math.log10(2), delta=1e-7)

        neighbor = base_test * 0.7
        for chunk in (1, 16):
            for order_name, tensors, expected_indices in (
                ("singleton below", [below], [(0, scalar_below, feat_below, False)]),
                ("singleton above", [above], [(0, scalar_above, feat_above, True)]),
                ("dup below", [below, below], [(0, scalar_below, feat_below, False),
                                               (1, scalar_below, feat_below, False)]),
                ("dup above", [above, above], [(0, scalar_above, feat_above, True),
                                               (1, scalar_above, feat_above, True)]),
                ("mixed [below, above]", [below, above], [(0, scalar_below, feat_below, False),
                                                          (1, scalar_above, feat_above, True)]),
                ("mixed [above, neighbor, below]", [above, neighbor, below],
                 [(0, scalar_above, feat_above, True), (2, scalar_below, feat_below, False)]),
            ):
                with self.subTest(chunk=chunk, order=order_name):
                    ref = pcm[None, None].expand(len(tensors), 1, -1)
                    tst = torch.stack(tensors)
                    rows = batch._batch_precursors(ref, tst, chunk_frames=chunk)
                    feat = batch.features_batch(ref, tst, chunk_frames=chunk)
                    score = batch.score_batch(ref, tst, chunk_frames=chunk)
                    for pos, exp_score, exp_feat, exp_detected in expected_indices:
                        self.assertEqual((rows.probability[pos, 0] > 0.5).item(), exp_detected)
                        self.assertEqual(feat.adb_b[pos].item(), exp_feat.adb_b.item())
                        self.assertEqual(score.raw[pos].item(), exp_score.raw.item())
                        self.assertAlmostEqual(score.raw[pos].item(), exp_score.raw.item(), delta=4e-8)

    def test_gradients_are_invariant_across_scalar_batch_order_and_chunk(self):
        g = torch.Generator().manual_seed(308)
        ref = torch.randint(-9000, 9001, (2, 1, 6144), generator=g, dtype=torch.int16)
        tst = (ref.double() + 900 * torch.randn(ref.shape, generator=g, dtype=torch.float64)).clamp(-32768, 32767)

        scalar_grads = []
        scalar_raws = []
        for i in range(2):
            x = tst[i].clone().requires_grad_()
            raw = waveform.score(ref[i], x).raw
            scalar_raws.append(raw.item())
            scalar_grads.append(torch.autograd.grad(raw, x)[0])

        for chunk in (1, 16):
            for order in ((0,), (1,), (0, 1), (1, 0), (0, 0)):
                with self.subTest(chunk=chunk, order=order):
                    idx = list(order)
                    x = tst[idx].clone().requires_grad_()
                    raw = batch.score_batch(ref[idx], x, chunk_frames=chunk).raw
                    raw.sum().backward()
                    for pos, orig in enumerate(order):
                        self.assertEqual(raw[pos].item(), scalar_raws[orig])
                        torch.testing.assert_close(x.grad[pos], scalar_grads[orig], rtol=1e-12, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
