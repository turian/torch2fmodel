"""Characterize errors that the scorer cannot see, or counts less: out-of-band tones, polarity, hop phase
and the first half second.

These pin values measured on torch2fmodel for the historical model. McGill gives
the same scores on PCM16 copies (experiments/blind-spots). The model analyzes
109 bands from 80 Hz to 18 kHz on a 1,024-sample hop. These make no claim about audibility or intended quality
behavior; see https://github.com/turian/torch2fmodel/issues/325.
"""
import math
from pathlib import Path
import runpy
import unittest

import torch
import torch2fmodel as twof
from torch2fmodel.batch import score_batch
from torch2fmodel.functional import two_f_model

try:
    from test_metamorphic import assert_decision_margins
except ModuleNotFoundError:
    from tests.test_metamorphic import assert_decision_margins

replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "experiments/blind-spots/replay.py"))
T = 48000  # One second engages the 24-frame modulation delay.
IDENTITY_RAW = 118.53089282462454  # Raw score with both features exactly zero.


def reference():
    g = torch.Generator().manual_seed(7)
    t = torch.arange(T, dtype=torch.float64) / 48000
    f = 150 * 2 ** (5 * torch.rand(4, generator=g, dtype=torch.float64))
    phase = 2 * math.pi * torch.rand(4, 1, generator=g, dtype=torch.float64)
    envelope = 1 + 0.5 * torch.sin(2 * math.pi * 4 * t)
    x = 0.12 * envelope * torch.sin(2 * math.pi * f[:, None] * t + phase).sum(0)
    x = x + 0.02 * torch.randn(T, generator=g, dtype=torch.float64)
    return x, torch.randn(T, generator=g, dtype=torch.float64)


def tone(hz, level):
    t = torch.arange(T, dtype=torch.float64) / 48000
    ramp = torch.ones(T, dtype=torch.float64)
    n = 4096
    w = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(n, dtype=torch.float64) / n)
    ramp[:n], ramp[-n:] = w, w.flip(0)
    return level * ramp * (torch.cos(0 * t) if hz == 0 else torch.sin(2 * math.pi * hz * t))


def raw(preds, target):
    counts = (target * 32768).round().clamp_max(32767).short()[:, None]
    return score_batch(counts, (preds * 32768).clamp_max(32767)[:, None]).raw


class BandLimits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, noise = reference()
        cls.y = cls.x + 0.03 * noise

    def test_out_of_band_error_louder_than_the_reference_scores_100(self):
        x = self.x
        cases = {"DC": tone(0, 0.1), "20 kHz": tone(20000, 0.3), "23.5 kHz": tone(23500, 0.3),
                 "4 kHz": tone(4000, 0.3)}
        preds = torch.stack([x + error for error in cases.values()])
        self.assertLessEqual(preds.abs().max().item(), 1)
        target = x.expand_as(preds)
        ratio = (preds - target).square().mean(-1) / x.square().mean()
        scores, raws = two_f_model(preds, target), raw(preds, target)
        for i, name in enumerate(cases):
            with self.subTest(error=name, ratio_db=10 * math.log10(ratio[i])):
                if name == "4 kHz":
                    # Control: the same in-band error is heavily penalized.
                    self.assertLess(scores[i].item(), 40)
                    continue
                self.assertEqual(scores[i].item(), 100)
                # Far from the clipping edge: both features stay near zero.
                self.assertGreater(raws[i].item(), IDENTITY_RAW - 0.1)
        self.assertGreater(ratio[1:3].min().item(), 1)  # Tones carry more power than x.

    def test_prediction_polarity_is_invisible(self):
        x, y = self.x, self.y
        self.assertEqual(two_f_model(-x, x).item(), 100)
        noisy = two_f_model(y, x)
        self.assertLess(noisy.item(), 60)
        for preds, target in ((-y, x), (-y, -x)):
            torch.testing.assert_close(two_f_model(preds, target), noisy, rtol=0, atol=0)

    def test_stereo_single_channel_polarity_reversal_scores_100_despite_mono_cancellation(self):
        # Single-channel stereo polarity inversion ([x, -x] vs [x, x]) cancels
        # identically to silence under mono downmix while scoring a perfect 100.0
        # on active stereo frames. See https://github.com/turian/torch2fmodel/issues/483.
        x = self.x
        target = torch.stack([x, x])
        preds = torch.stack([x, -x])

        # Exact mono-downmix cancellation on the prediction vs active reference.
        mono_pred = preds.mean(0)
        mono_target = target.mean(0)
        torch.testing.assert_close(mono_pred, torch.zeros_like(x), rtol=0, atol=0)
        self.assertGreater(mono_target.square().mean().item(), 0.01)

        # Joint stereo 2f-model scores 100.0 with active frames (not silent-ref ceiling).
        score = two_f_model(preds, target, channel_dim=-2)
        self.assertEqual(score.item(), 100.0)
        details = twof.two_f_model_details(reference=target, degraded=preds, channel_dim=-2)
        identical = twof.two_f_model_details(reference=target, degraded=target, channel_dim=-2)
        self.assertTrue(details.has_active_reference.item())
        self.assertGreater(details.active_frames.item(), 24)
        self.assertEqual(details.clipped.item(), 100.0)
        torch.testing.assert_close(details.raw, identical.raw, rtol=0, atol=0)
        torch.testing.assert_close(details.avg_mod_diff_1b, identical.avg_mod_diff_1b, rtol=0, atol=0)
        torch.testing.assert_close(details.adb_b, identical.adb_b, rtol=0, atol=0)

        # Control: evaluating the mono downmix immediately exposes the cancellation.
        downmix_score = two_f_model(mono_pred, mono_target).item()
        self.assertLess(downmix_score, 20.0)

    def test_hop_phase_moves_the_score(self):
        # The same audio, delayed by k < 1024 shared zeros, spans different frames.
        x, y = self.x, self.y
        offsets = (0, 1, 2, 3, 5, 8, 16, 64, 128, 256, 384, 512, 640, 768, 896, 1023)
        pad = torch.nn.functional.pad
        preds = torch.stack([pad(y, (k, 1023 - k)) for k in offsets])
        target = torch.stack([pad(x, (k, 1023 - k)) for k in offsets])
        assert_decision_margins(self, preds, target)
        scores = two_f_model(preds, target)
        torch.testing.assert_close(scores[0], two_f_model(y, x), rtol=0, atol=4e-8)
        self.assertGreater((scores.max() - scores.min()).item(), 0.25)

    def test_the_first_half_second_moves_only_one_feature(self):
        # AvgModDiff1B skips 24 frames, so it misses a flaw in 0.05-0.45 s and counts the same flaw in
        # 0.55-0.95 s. ADBB sees both. A lead-in of 24 silent frames uses up the skip and evens them out.
        rows = replay["half_second_pairs"](self.x)
        found = {}
        for name, preds, target, _ in rows:
            found[name] = twof.two_f_model_details(reference=target, degraded=preds)
        early = [name for name in found if name.startswith("early")]
        self.assertEqual(len(early), 6)
        for name in early:
            first, last = found[name], found[name.replace("early", "late")]
            with self.subTest(name):
                self.assertLess((first.adb_b - last.adb_b).abs().item(), 0.2)
                self.assertGreater(last.avg_mod_diff_1b.item(), 10)
                ratio = (first.avg_mod_diff_1b / last.avg_mod_diff_1b).item()
                if "lead-in" in name:
                    self.assertTrue(0.8 < ratio < 1.25, ratio)
                    self.assertLess((first.raw - last.raw).abs().item(), 5)
                else:
                    self.assertLess(ratio, 0.005)  # Smoothing carries a trace into frame 24.
                    self.assertGreater((first.raw - last.raw).item(), 10)

    def test_noise_before_the_reference_and_quiet_audio_score_100(self):
        # Neither shows in the coverage fields or in require_score(). Each has a control that scores far lower.
        noise = torch.rand(T, generator=torch.Generator().manual_seed(3), dtype=torch.float64) - 0.5
        target = torch.nn.functional.pad(self.x, (T, 0))
        for stop, low, high in ((T // 2, 100, 100), (T, 0, 50)):
            preds = target.clone()
            preds[:stop] += noise[:stop]
            details, coverage = twof.two_f_model_details(reference=target, degraded=preds, return_coverage=True)
            self.assertTrue(low <= details.require_score().item() <= high, details.clipped)
            self.assertEqual(coverage.unexamined_prediction_energy.item(), 0)
        noise = torch.randn(T, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        noise *= 0.1 * self.x.square().mean().sqrt() / noise.square().mean().sqrt()
        for level, low, high in ((-63, 100, 100), (-15, 0, 60)):
            gain = 10 ** (level / 20) / self.x.square().mean().sqrt()
            details = twof.two_f_model_details(reference=self.x * gain, degraded=(self.x + noise) * gain)
            self.assertTrue(low <= details.require_score().item() <= high, details.clipped)

    def test_a_wrong_100_can_have_a_high_signal_to_noise_ratio(self):
        # So the ratio does not show every quiet clip or every early noise. A higher level does show the quiet clip.
        tone = torch.sin(2 * math.pi * 1000 * torch.arange(T, dtype=torch.float64) / 48000)
        tone /= tone.square().mean().sqrt()
        noise = torch.randn(T, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
        noise *= 10 ** (-30 / 20) / noise.square().mean().sqrt()
        for level, low, high in ((-51, 100, 100), (-15, 0, 20)):
            gain = 10 ** (level / 20)
            score = two_f_model((tone + noise) * gain, tone * gain).item()
            self.assertTrue(low <= score <= high, score)
        target = torch.nn.functional.pad(self.x, (T, 0))
        preds = target.clone()
        preds[:T // 2] += 1e-3 * noise[:T // 2] / noise.square().mean().sqrt()
        ratio = 10 * math.log10(target.square().sum() / (preds - target).square().sum())
        self.assertGreater(ratio, 45)
        self.assertEqual(two_f_model(preds, target).item(), 100)


if __name__ == "__main__":
    unittest.main()
