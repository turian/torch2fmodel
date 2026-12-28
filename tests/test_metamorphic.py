"""Layout, channel and chunking relations that should leave each example's score unchanged."""
import importlib.util
import unittest
from typing import NamedTuple
from unittest.mock import patch

import torch
import torch2fmodel as twof
from torch2fmodel import batch, functional
from torch2fmodel.functional import two_f_model

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None

# The installed scalar and batch paths already agree within 4e-8 points
# (test_api.py). Ordinary generated inputs agreed within 7.11e-15 across batch
# shapes in https://github.com/turian/torch2fmodel/issues/306, so this bound is
# loose for them. A tuned input near a discrete detection boundary (Pc > 0.5,
# trunc(signed_db) or signed_db > 0) can move by several points; the margin
# guard below asserts that both stereo and mono fixtures stay far from all
# three boundaries. The smallest headroom measured on Linux x86-64 and macOS was 3.5
# times MIN_DECISION_MARGIN (signed_db 3.46e-6 from zero).
ATOL = 4e-8
MIN_DECISION_MARGIN = 1e-6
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


class DecisionMargins(NamedTuple):
    probability: float
    trunc_db: float
    signed_db_zero: float


def decision_margins(preds, target) -> DecisionMargins:
    """Smallest margins on retained frames for Pc > 0.5, trunc(signed_db) and signed_db > 0."""
    if preds.ndim == 1:
        preds, target = preds[None, None], target[None, None]
    elif preds.ndim == 2:
        preds, target = preds.unsqueeze(-2), target.unsqueeze(-2)
    signed, probability = [], []
    original = batch._detection
    # One row at a time: in a batch, the scorer drops finished rows before detection.
    for row_preds, row_target in zip(preds, target, strict=True):
        chunks = []

        def capture(reference, test, *args, **kwargs):
            result = original(reference, test, *args, **kwargs)
            chunks.append(result.signed_db)
            return result

        with patch.object(batch, "_detection", capture):
            rows = precursors(row_preds[None], row_target[None])
        if chunks:
            signed.append(torch.cat(chunks, dim=1)[rows.retained_mask])
            probability.append(rows.probability[rows.retained_mask])
    signed_db = torch.cat(signed) if signed else torch.empty(0, dtype=torch.float64)
    if not signed_db.numel():
        raise AssertionError("Fixture has no retained frames")
    if not torch.isfinite(signed_db).all():
        raise AssertionError("Non-finite signed_db in fixture")
    magnitude = signed_db.abs()
    return DecisionMargins(
        probability=(torch.cat(probability) - 0.5).abs().min().item(),
        trunc_db=(magnitude - magnitude.round().clamp_min(1)).abs().min().item(),
        signed_db_zero=magnitude.min().item(),
    )


def assert_decision_margins(case, preds, target, *, min_margin=MIN_DECISION_MARGIN):
    """Assert that retained Pc > 0.5, trunc(signed_db) and signed_db > 0 stay away from boundaries."""
    margins = decision_margins(preds, target)
    for name, value in margins._asdict().items():
        case.assertGreater(value, min_margin, f"{name} margin {value!r} <= {min_margin!r}")
    return margins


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
        for dtype, (preds, target, scores) in self.cases.items():
            with self.subTest(dtype=dtype, layout="stereo"):
                assert_decision_margins(self, preds, target)
            with self.subTest(dtype=dtype, layout="mono"):
                assert_decision_margins(self, preds[:, 0], target[:, 0])
            self.assertEqual(scores.shape, (4,))
            self.assertTrue(((scores > 20) & (scores < 100)).sum() >= 3, scores)

    def test_margins_allow_a_row_that_ends_early(self):
        preds, target, _ = self.cases[torch.float64]
        preds, target = (torch.cat((x[:2],) * 3, -1) for x in (preds, target))  # 24 frames, two chunks
        preds[1, :, T // 2:], target[1, :, T // 2:] = 0, 0
        rows = [decision_margins(preds[i:i + 1], target[i:i + 1]) for i in range(2)]
        self.assertEqual(decision_margins(preds, target), DecisionMargins(*map(min, zip(*rows))))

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
                    if HAS_TORCHMETRICS:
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
                    if HAS_TORCHMETRICS:
                        metric = twof.TwoFModel(channel_dim=1, chunk_frames=chunk)
                        self.same(metric(preds, target), scores.mean())

    def test_invalid_chunk_frames_rejected_before_analysis(self):
        preds, target, _ = self.cases[torch.float32]
        def unexpected(*args, **kwargs):
            raise AssertionError("scoring started before chunk_frames was checked")

        for chunk in (0, -1, 1.5, 16.0, True, "16", None):
            with self.subTest(chunk=chunk):
                with patch.object(functional, "score_batch", unexpected), \
                        self.assertRaisesRegex(ValueError, "chunk_frames"):
                    two_f_model(preds, target, channel_dim=1, chunk_frames=chunk)
                # Non-tensor inputs raise TypeError if input checks or conversion run first.
                with self.assertRaisesRegex(ValueError, "chunk_frames"):
                    two_f_model(None, None, chunk_frames=chunk)
                if HAS_TORCHMETRICS:
                    with self.assertRaisesRegex(ValueError, "chunk_frames"):
                        twof.TwoFModel(channel_dim=1, chunk_frames=chunk)


if __name__ == "__main__":
    unittest.main()
