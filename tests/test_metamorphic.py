"""Layout, channel and chunking relations that should leave each example's score unchanged."""
import unittest
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import batch
from torch2fmodel.functional import two_f_model

# The installed scalar and batch paths already agree within 4e-8 points
# (test_api.py). Ordinary generated inputs agreed within 7.11e-15 across batch
# shapes in turian/torch2fmodel#306, so this bound is loose for them. A tuned
# input near the strict detection threshold can move by several points; the
# fixture below asserts that its decisions are far from that threshold.
ATOL = 4e-8
T = 8192


def stereo_batch(dtype=torch.float64):
    """Four stereo examples at distinct error levels, with unequal channels."""
    g = torch.Generator().manual_seed(306)
    t = torch.arange(T, dtype=torch.float64) / 48000
    freqs = 200 + 3000 * torch.rand(4, 2, 3, 1, generator=g, dtype=torch.float64)
    target = 0.15 * torch.sin(2 * torch.pi * freqs * t).sum(-2)
    target = target + 0.05 * torch.randn(target.shape, generator=g, dtype=torch.float64)
    error = torch.tensor([0.002, 0.03, 0.1, 0.2], dtype=torch.float64)[:, None, None]
    preds = target + error * torch.randn(target.shape, generator=g, dtype=torch.float64)
    return preds.clamp(-1, 1).to(dtype), target.clamp(-1, 1).to(dtype)


def precursors(preds, target):
    """Per-frame pooled detection and modulation for [B, C, T] inputs, as two_f_model converts them."""
    reference = (target.double() * 32768).round().clamp_max(32767).short()
    return batch._batch_precursors(reference, (preds.double() * 32768).clamp_max(32767))


def margin(preds, target):
    """Smallest distance of a retained pooled detection probability from 0.5."""
    rows = precursors(preds, target)
    return (rows.probability - 0.5).abs()[rows.retained_mask].min().item()


class Metamorphic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for dtype in (torch.float64, torch.float32):
            preds, target = stereo_batch(dtype)
            scores = two_f_model(preds, target, channel_dim=1)
            cls.cases[dtype] = preds, target, scores

    def same(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=ATOL)

    def test_fixture_is_ordinary(self):
        for preds, target, scores in self.cases.values():
            self.assertGreater(margin(preds, target), 1e-6)
            self.assertEqual(scores.shape, (4,))
            self.assertTrue(((scores > 20) & (scores < 100)).sum() >= 3, scores)

    def test_batch_permutation_and_leading_axes(self):
        for dtype, (preds, target, scores) in self.cases.items():
            with self.subTest(dtype=dtype):
                for perm in ([3, 1, 0, 2], [1, 0, 3, 2], [0, 1, 2, 3]):
                    self.same(two_f_model(preds[perm], target[perm], channel_dim=1), scores[perm])
                folded = two_f_model(preds.reshape(2, 2, 2, T), target.reshape(2, 2, 2, T), channel_dim=2)
                self.assertEqual(folded.shape, (2, 2))
                self.same(folded.reshape(-1), scores)
                for i in range(4):
                    self.same(two_f_model(preds[i], target[i], channel_dim=0), scores[i])

    def test_every_legal_channel_position(self):
        preds, target, scores = self.cases[torch.float64]
        folded = scores.reshape(2, 2)
        p4, t4 = preds.reshape(2, 2, 2, T), target.reshape(2, 2, 2, T)
        for position in (0, 1, 2):
            for channel_dim in (position, position - 4):
                with self.subTest(channel_dim=channel_dim):
                    p, t = p4.movedim(2, position), t4.movedim(2, position)
                    self.same(two_f_model(p, t, channel_dim=channel_dim), folded)
                    metric = twof.TwoFModel(channel_dim=channel_dim)
                    self.same(metric(p, t), folded.mean())
        for channel_dim in (3, -1, 4, -5):
            with self.subTest(channel_dim=channel_dim), self.assertRaises(ValueError):
                two_f_model(p4, t4, channel_dim=channel_dim)
        with self.assertRaises(ValueError):  # Three channels.
            two_f_model(p4[:, :, :1].expand(-1, -1, 3, -1), t4[:, :, :1].expand(-1, -1, 3, -1),
                        channel_dim=2)

    def test_mono_layouts_and_duplicated_stereo(self):
        for dtype, (preds, target, _) in self.cases.items():
            with self.subTest(dtype=dtype):
                p, t = preds[:, 0], target[:, 0]
                mono = two_f_model(p, t)
                self.same(two_f_model(p[:, None], t[:, None], channel_dim=1), mono)
                self.same(two_f_model(p[:, None], t[:, None], channel_dim=-2), mono)
                self.same(two_f_model(p[None], t[None], channel_dim=0), mono)
                self.same(two_f_model(p[0], t[0]), mono[0])
                twin = p[:, None].expand(-1, 2, -1), t[:, None].expand(-1, 2, -1)
                self.same(two_f_model(*twin, channel_dim=1), mono)
                # Scores alone can hide a changed probability that stays on one side of 0.5.
                single, double = precursors(p[:, None], t[:, None]), precursors(*twin)
                torch.testing.assert_close(double.probability, single.probability, rtol=0, atol=1e-12)
                torch.testing.assert_close(double.steps, single.steps, rtol=0, atol=1e-9)

    def test_channel_exchange(self):
        for dtype, (preds, target, scores) in self.cases.items():
            with self.subTest(dtype=dtype):
                self.same(two_f_model(preds.flip(1), target.flip(1), channel_dim=1), scores)
                # Control: exchanging the prediction's channels alone is a real change.
                one_side = two_f_model(preds.flip(1), target, channel_dim=1)
                self.assertGreater((one_side - scores).abs().max().item(), 1)

    def test_chunk_frames_does_not_change_scores(self):
        for dtype, (preds, target, scores) in self.cases.items():
            frames = T // 1024
            for chunk in (1, 3, 16, frames + 5, 2 ** 40):
                with self.subTest(dtype=dtype, chunk=chunk):
                    self.same(two_f_model(preds, target, channel_dim=1, chunk_frames=chunk), scores)
                    metric = twof.TwoFModel(channel_dim=1, chunk_frames=chunk)
                    self.same(metric(preds, target), scores.mean())

    def test_invalid_chunk_frames_rejected_before_analysis(self):
        preds, target, _ = self.cases[torch.float32]
        def unexpected(*args, **kwargs):
            raise AssertionError("analysis started before chunk_frames was checked")

        for chunk in (0, -1, 1.5, 16.0, True, "16", None):
            with self.subTest(chunk=chunk):
                with patch.object(batch, "mcgill_read_plan", unexpected), self.assertRaises(ValueError):
                    two_f_model(preds, target, channel_dim=1, chunk_frames=chunk)
                with self.assertRaises(ValueError):
                    twof.TwoFModel(channel_dim=1, chunk_frames=chunk)


if __name__ == "__main__":
    unittest.main()
