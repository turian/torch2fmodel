"""Public entry points with synthetic, offline PCM inputs."""
import array
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import torch
import torch2fmodel as twof


class PublicScorer(unittest.TestCase):
    def test_scalar_features_batch_and_gradient(self):
        i = torch.arange(65536)
        def pulse(period, amplitude):
            return amplitude * (2 * ((i // period) % 2) - 1)
        ref = torch.stack([pulse(37, 6000), pulse(53, 4500)]).short()
        ref[:, :1504] = 0
        test = ref.double()
        test[0, :1024] = pulse(7, 22000)[:1024]
        original = ref.clone(), test.clone()
        test.requires_grad_()
        value = twof.score(ref, test)
        self.assertAlmostEqual(value.clipped.item(), 57.233, places=3)
        value.raw.backward()
        self.assertTrue(torch.isfinite(test.grad).all())
        self.assertGreater(test.grad[0, :1024].abs().max().item(), 0)
        with torch.no_grad():
            movs = twof.features(ref, test)
            torch.testing.assert_close(twof.score_from_features(*movs), value)
            refs = ref.expand(2, -1, -1)
            tests = torch.stack([ref.double(), test])
            scores = twof.score_batch(refs, tests)
            features = twof.features_batch(refs, tests, chunk_frames=7)
            self.assertEqual(scores.clipped[0].item(), 100)
            torch.testing.assert_close(scores.raw[1], value.raw, rtol=0, atol=4e-8)
            torch.testing.assert_close(features.avg_mod_diff_1b[1], movs.avg_mod_diff_1b, rtol=0, atol=1e-8)
            torch.testing.assert_close(features.adb_b[1], movs.adb_b, rtol=0, atol=1e-9)
        self.assertTrue(torch.equal(ref, original[0]) and torch.equal(test, original[1]))

    def test_empty_analysis_and_unread_input_validation(self):
        ref = torch.zeros((1, 4096), dtype=torch.int16)
        test = torch.full_like(ref, 32767, dtype=torch.float64)
        test[0, 0] = -32768
        test[0, 1] = 0.125
        self.assertFalse(twof.mcgill_read_plan(ref).retained)
        self.assertEqual(twof.score(ref, test).clipped.item(), 100)
        with self.assertRaises(TypeError):
            twof.score(ref, test.float())
        with self.assertRaises(ValueError):
            twof.score(ref, test[:, :-1])
        for invalid in (float("nan"), float("inf"), -32768.01, 32767.01):
            test[0, -1] = invalid
            with self.assertRaises(ValueError):
                twof.score(ref, test)
            with self.assertRaises(ValueError):
                twof.score_batch(ref[None], test[None])

    def test_wav_example(self):
        example = Path(__file__).resolve().parents[1] / "examples/score_wav.py"
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "example.wav"
            for amplitude in (1000, 0):
                samples = array.array("h", [amplitude] * 32768)
                if sys.byteorder != "little":
                    samples.byteswap()
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, 48000, len(samples), "NONE", "NONE"))
                    out.writeframes(samples.tobytes())
                result = subprocess.run([sys.executable, "-I", str(example), path, path],
                                        cwd=work, capture_output=True, text=True, check=True)
                self.assertIn("Clipped 100.000", result.stdout)
                self.assertIn(f"Retained frames {32 if amplitude else 0} ", result.stdout)
                self.assertEqual("no retained frames" in result.stderr, amplitude == 0)
