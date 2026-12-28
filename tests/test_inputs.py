"""Exercise the installed normalized API and the standalone batch example."""

from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import math
from pathlib import Path
import runpy
import unittest

import torch
import torch2fmodel as twof
from torch2fmodel.batch import score_batch
from torch2fmodel.read_plan import mcgill_read_plan

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None


example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/score_batch.py"))


class NormalizedInputs(unittest.TestCase):
    def test_rate_checked_at_entry(self):
        x = torch.full((1, 4096), 0.125)
        self.assertEqual(twof.two_f_model(x, x, fs=48000).item(), 100)
        if HAS_TORCHMETRICS:
            self.assertEqual(twof.TwoFModel(fs=48000)(x, x).item(), 100)
        for rate, error in ((44100, ValueError), (48000.0, TypeError),
                            (True, TypeError), ("48000", TypeError)):
            with self.subTest(fs=rate):
                with self.assertRaisesRegex(error, "fs"):
                    twof.two_f_model(x, x, fs=rate)
                if HAS_TORCHMETRICS:
                    with self.assertRaisesRegex(error, "fs"):
                        twof.TwoFModel(fs=rate)
        with self.assertRaisesRegex(ValueError, "fs"):
            twof.two_f_model(None, None, fs=44100)

    def test_paired_conversion(self):
        prepare = example["prepare"]
        target = torch.zeros(1, 2, 441)
        target[0, 0, 147] = 0.25
        target[0, 1, 294] = -0.5
        preds, ref = prepare(-target, target, 44100)
        self.assertEqual(ref.shape, (1, 2, 480))
        self.assertEqual(ref.abs().argmax(-1).tolist(), [[160, 320]])
        torch.testing.assert_close(preds, -ref, atol=0, rtol=0)
        self.assertEqual(ref[0, 0, 160].item(), 0.25)
        self.assertEqual(ref[0, 1, 320].item(), -0.5)
        same_preds, same_ref = prepare(preds, ref, 48000)
        self.assertIs(same_preds, preds)
        self.assertIs(same_ref, ref)

        with self.assertRaises(ValueError):
            prepare(target, target[..., :-1], 44100)
        with self.assertRaisesRegex(ValueError, "finite"):
            prepare(target, target * math.nan, 44100)
        # A full-scale step overshoots after interpolation.
        step = torch.ones_like(target)
        step[..., :100] = 0
        with self.assertRaisesRegex(ValueError, "Resampled"):
            prepare(step, target, 44100)

    def test_reference_eligibility_and_historical_scores(self):
        # Silence twice, a half-count tie and its neighbor, then an active identity.
        counts = torch.tensor([0, 0, 40.5, math.nextafter(40.5, math.inf), 4096],
                              dtype=torch.float64)
        target = (counts[:, None, None] / 32768).expand(-1, 1, 5120)
        # The 40.5-count cases use the square wave from the quiet-input study.
        wave = 10000 * ((torch.arange(5120) // 24) % 2 * 2 - 1)
        preds = (wave.double() / 32768).repeat(5, 1, 1)
        preds[0] = 0
        preds[-1] = target[-1]
        reference = torch.tensor([0, 0, 40, 41, 4096], dtype=torch.int16)
        reference = reference[:, None, None].expand_as(target)
        pcm = score_batch(reference, preds * 32768)
        normalized = twof.two_f_model(preds, target, channel_dim=-2)
        torch.testing.assert_close(normalized, pcm.clipped, rtol=0, atol=0)
        self.assertEqual(normalized[:3].tolist(), [100, 100, 100])
        for raw in pcm.raw[:3]:
            self.assertAlmostEqual(raw.item(), 118.5308928246, places=9)
        self.assertAlmostEqual(normalized[3].item(), 14.92754, places=4)
        self.assertEqual(normalized[4].item(), 100)

        output = StringIO()
        with redirect_stdout(output):
            example["report"](preds, target)
        self.assertIn("Retained frames [0, 0, 0, 5, 5]", output.getvalue())
        self.assertIn(f"Output peaks [0.0, {10000 / 32768},", output.getvalue())
        expected = (100 + normalized[3].item()) / 2
        self.assertIn(f"Eligible 2/5   Mean {expected}", output.getvalue())

    def test_example_and_missing_samples(self):
        empty = torch.empty(1, 1, 0)
        with self.assertRaises(ValueError):
            example["prepare"](empty, empty, 48000)
        with self.assertRaises(ValueError):
            twof.two_f_model(empty, empty, channel_dim=-2)
        impulse = torch.zeros(1, 4800, dtype=torch.int16)
        impulse[0, 256] = 201
        plan = mcgill_read_plan(impulse)
        self.assertEqual(plan.bounds, (252, 260))
        self.assertFalse(plan.retained)

        output = StringIO()
        with redirect_stdout(output):
            example["main"]()
        self.assertIn("Retained frames [93, 93, 0, 0, 0, 0]", output.getvalue())
        self.assertIn("Eligible 2/6", output.getvalue())
        self.assertIn("Eligible 0/4   Mean None", output.getvalue())
