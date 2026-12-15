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
        # A short active reference, silence, and an active identity can all
        # report 100. Inspect the frame plan and both unrounded features.
        short = torch.tensor([[201]], dtype=torch.int16)
        for reference, estimate in ((ref, test), (short, short), (ref[:, :0], test[:, :0])):
            with self.subTest(samples=reference.size(-1)):
                self.assertFalse(twof.mcgill_read_plan(reference).retained)
                features = twof.features(reference, estimate)
                self.assertEqual(features._fields, ("avg_mod_diff_1b", "adb_b"))
                zero = torch.zeros((), dtype=torch.float64)
                for field in features:
                    torch.testing.assert_close(field, zero, atol=0, rtol=0)
                score = twof.score(reference, estimate)
                self.assertEqual(score._fields, ("raw", "clipped"))
                raw, clipped = score
                self.assertAlmostEqual(raw.item(), 118.530892825, places=8)
                self.assertEqual(clipped.item(), 100)
        active = torch.full_like(ref, 201)
        self.assertGreater(len(twof.mcgill_read_plan(active).retained), 0)
        self.assertEqual(twof.score(active, active).clipped.item(), 100)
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

    def test_pcm_input_contract(self):
        ref = torch.zeros((1, 4096), dtype=torch.int16)
        test = ref.double()
        for scorer in (twof.score, twof.features):
            for reference, estimate in ((ref[0], test[0]), (ref, test.expand(2, -1))):
                with self.subTest(call=scorer.__name__, shape=estimate.shape), self.assertRaises(ValueError):
                    scorer(reference, estimate)
            with self.assertRaises(ValueError):
                scorer(ref, test, sample_rate=44100)
        for chunk in (0, -1, 1.5, True):
            with self.subTest(chunk=chunk), self.assertRaises(ValueError):
                twof.score_batch(ref[None], test[None], chunk_frames=chunk)

    def test_empty_pcm_batch(self):
        ref = torch.empty((0, 2, 1024), dtype=torch.int16)
        test = ref.double()
        for pair in (twof.features_batch(ref, test), twof.score_batch(ref, test)):
            for field in pair:
                self.assertEqual(field.shape, (0,))
                self.assertEqual(field.dtype, torch.float64)
                self.assertEqual(field.device, test.device)

    def test_quiet_float_estimate_uses_count_units(self):
        # Use a loud reference so the selector actually reads the one-count estimate.
        sign = (2 * ((torch.arange(32768) // 37) % 2) - 1)[None].short()
        ref = 6000 * sign
        quiet = twof.features(ref, sign)
        float_counts = twof.features(ref, sign.double())
        torch.testing.assert_close(float_counts, quiet, rtol=0, atol=0)
        full_scale = torch.where(sign > 0, 32767, -32768).short()
        loud = twof.features(ref, full_scale)
        self.assertNotEqual(loud.adb_b.item(), quiet.adb_b.item())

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
