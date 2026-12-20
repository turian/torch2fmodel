"""Coverage and full-clip scoring through the installed, normalized interfaces."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import torch
import torch2fmodel as twof
from torch2fmodel.experimental import compare_profiles, full_clip_details


class QuietReferences(unittest.TestCase):
    @torch.no_grad()
    def test_quiet_bands_alone_and_permuted(self):
        t = torch.arange(48_000, dtype=torch.float64) / 48_000
        for hz in (1000, 15000):
            tone = torch.sin(2 * math.pi * hz * t).float()
            quiet = 1e-6 * tone
            loud = quiet + 0.5 * tone
            for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
                with self.subTest(hz=hz, device=device):
                    ref = torch.stack([quiet, quiet, loud, loud]).to(device)
                    deg = torch.stack([quiet, loud, quiet, loud]).to(device)
                    order = [2, 0, 3, 1]
                    batch = dict(reference=ref[order], degraded=deg[order], fs=48_000)
                    report = compare_profiles(**batch)
                    old, full = report.historical, report.full_clip
                    self.assertEqual(report.historical_profile, "mcgill_v1r0_audiolabs2020")
                    self.assertEqual(old.active_frames.tolist(), [46, 0, 46, 0])
                    self.assertEqual(report.coverage.last_examined_sample.tolist(), [47999, -1, 47999, -1])
                    self.assertEqual(old.clipped[1:].tolist(), [100., 100., 100.])
                    residual = (deg[order].double() - ref[order].double()).square().mean(-1)
                    torch.testing.assert_close(report.residual_mse, residual)
                    self.assertEqual(full.profile, "full_clip_audiolabs2020")
                    self.assertEqual(full.retained_frames.tolist(), [46] * 4)
                    self.assertLess(full.clipped[3].item(), full.clipped[1].item())
                    self.assertEqual(full.clipped[2].item(), 100.)
                    for i, j in enumerate(order):
                        pair = dict(reference=ref[j], degraded=deg[j], fs=48_000)
                        whole = full_clip_details(**pair)
                        for values, value in zip(full[:-1], whole[:-1], strict=True):
                            torch.testing.assert_close(values[i], value, rtol=0, atol=1e-10)
                        if j >= 2:
                            torch.testing.assert_close(whole.raw, old.raw[i], rtol=0, atol=1e-10)

    def test_full_clip_matches_independent_mcgill_features(self):
        # McGill v1r0 in Octave, DataBounds=0 and Starts corrected to StartS.
        # https://github.com/turian/verify2fmodel/issues/412
        i = torch.arange(48_000)
        wave = ((i // 24) % 2 * 2 - 1).double() * 0.25
        noise = ((i // 10) % 2 * 2 - 1).double() * 0.125
        zero = torch.zeros_like(wave)
        before = wave * (i >= 24576)
        after = wave * (i < 24576)
        tiny = zero.clone()
        tiny[12345] = 1 / 32768
        ref = torch.stack([zero, zero, wave, wave, before, after, zero, wave])
        deg = torch.stack([zero, wave, zero, wave, before + noise * (i < 16384),
                           after + noise * (i >= 27648), tiny, wave + noise])
        result = full_clip_details(reference=ref, degraded=deg)
        self.assertEqual(result.retained_frames.tolist(), [46] * 8)
        for values, expected, tolerance in (
            (result.avg_mod_diff_1b, [0, 6.308120470355074, 1.595289895072692, 0,
                                      0.0013939202352183698, 61.43596402843757,
                                      3.8965687489046765e-10, 0.373154852917781], 1e-8),
            (result.adb_b, [0, 3.750791714105021, 3.380867593179867, 0,
                            3.4183430903302106, 3.4929226404667277, 0, 2.7901987265344395], 1e-9),
            (result.raw, [118.53089282462454, 11.484321108960913, 25.351696021201604,
                          118.53089282462454, 25.73837654779804, -1.2075446506435128,
                          118.53089282427477, 42.45715093422976], 4e-8),
        ):
            torch.testing.assert_close(values, values.new_tensor(expected), rtol=0, atol=tolerance)
        torch.testing.assert_close(result.clipped, result.raw.clamp(0, 100), rtol=0, atol=0)
        old = twof.two_f_model_details(reference=ref, degraded=deg)
        self.assertEqual(old.active_frames.tolist(), [0, 0, 46, 46, 23, 24, 0, 46])
        self.assertEqual(old.clipped[[1, 4, 5, 6]].tolist(), [100.] * 4)
        # A zero-frame fallback alone would still miss both edge additions.
        self.assertTrue((result.clipped[[4, 5]] < old.clipped[[4, 5]]).all())

    def test_comparison_preserves_joint_channels_and_original_samples(self):
        ref = torch.zeros(2, 2, 3, 4096)
        pred = ref.clone()
        pred[0, 1] = 1e-6
        report = compare_profiles(reference=ref, degraded=pred.requires_grad_(), channel_dim=1)
        self.assertEqual(report.residual_mse.shape, (2, 3))
        torch.testing.assert_close(report.residual_mse, pred.double().square().mean((1, 3)),
                                   rtol=1e-12, atol=0)
        self.assertGreater(report.residual_mse[0, 0].item(), 0.)
        self.assertFalse(report.full_clip.raw.requires_grad)
        self.assertFalse(report.residual_mse.requires_grad)
        self.assertFalse(report.historical.has_active_reference.any())

    def test_full_clip_minimum_and_channel_shape(self):
        x = torch.zeros(2, 3, 2, 2048)
        with self.assertRaisesRegex(ValueError, "1024"):
            full_clip_details(reference=x[..., :1023], degraded=x[..., :1023])
        for length, count in ((1024, 1), (2047, 1), (2048, 2)):
            wave = x[..., :length]
            result = full_clip_details(reference=wave, degraded=wave, channel_dim=-2, chunk_frames=1)
            self.assertEqual(result.raw.shape, (2, 3))
            self.assertEqual(result.retained_frames.tolist(), [[count] * 3] * 2)
            self.assertEqual(result.clipped.tolist(), [[100.] * 3] * 2)
        with self.assertRaises(TypeError):
            full_clip_details(x, x)
        with self.assertRaisesRegex(ValueError, "48000"):
            full_clip_details(reference=x, degraded=x, fs=44100)
        with self.assertRaisesRegex(ValueError, "finite"):
            full_clip_details(reference=x, degraded=x + float("nan"))

    def test_installed_wav_comparison(self):
        script = Path(__file__).resolve().parents[1] / "examples" / "compare_2f.py"
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("reference.wav", "degraded.wav")]
            for path, sample in zip(paths, (0, 8192), strict=True):
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, 48_000, 48_000, "NONE", "NONE"))
                    period = b"".join(x.to_bytes(2, "little", signed=True) * 24
                                      for x in (-sample, sample))
                    out.writeframes(period * 1000)
            result = subprocess.run([sys.executable, "-I", str(script), *map(str, paths)],
                                    text=True, capture_output=True, check=True, cwd=tmp)
        report = json.loads(result.stdout)
        self.assertFalse(report["historical"]["has_active_reference"])
        self.assertEqual(report["historical"]["clipped"], 100.)
        self.assertEqual(report["full_clip"]["retained_frames"], 46)
        self.assertAlmostEqual(report["full_clip"]["clipped"], 11.48432110896, places=7)
        self.assertEqual(report["residual_mse"], 0.0625)
        self.assertIn("No historical frames", result.stderr)
