"""Totality, identity, PCM boundaries and gradients of two_f_model on seeded valid families."""
import math
import unittest

import torch

import torch2fmodel as twof
from torch2fmodel import batch, detection, frames, waveform

N = 5 * 1024 + 77


def pcm_exact(x):
    return (x * 32768).round().clamp(-32768, 32767) / 32768


def families():
    """Seeded targets on the PCM16 grid, named by the hypothesis they exercise."""
    g = torch.Generator().manual_seed(322)
    i = torch.arange(N, dtype=torch.float64)
    ones = torch.ones(N, dtype=torch.float64)

    def tone(hz, amplitude=0.5):
        return amplitude * torch.sin(2 * math.pi * hz * i / 48000)

    pink = torch.fft.irfft(torch.fft.rfft(torch.randn(N, generator=g, dtype=torch.float64))
                           / torch.arange(1, N // 2 + 2).sqrt(), n=N)
    sparse = torch.zeros(N, dtype=torch.float64)
    sparse[torch.randint(0, N, (9,), generator=g)] = 0.7
    one_window = torch.zeros(N, dtype=torch.float64)
    one_window[3071] = 201 / 32768  # active five-sample run crossing hop 3072 retains frame 2
    return {
        "dc+1": ones, "dc-1": -ones, "dc-quiet": ones * 41 / 32768,
        "sub-80Hz": tone(20, 0.9), "23kHz": tone(23000, 0.9),
        "nyquist-square": torch.where(i % 2 == 0, 1.0, -1.0),
        "white": (torch.randn(N, generator=g, dtype=torch.float64) * 0.2).clamp(-1, 1),
        "pink": 0.5 * pink / pink.abs().max(),
        "impulses": sparse, "one-window": one_window,
        "chirp": 0.5 * torch.sin(2 * math.pi * (20 * i + 19980 / (2 * N) * i * i) / 48000),
        "am-18kHz": tone(18000) * (1 + torch.sin(2 * math.pi * 4 * i / 48000)) / 2,
        "clipped": tone(440, 3.0).clamp(-1, 1),
    }


class Totality(unittest.TestCase):
    def test_families_identity_range_and_gradients(self):
        # Diverse signal families, identity score, range and finite gradients: four predictions per seeded target in one batch.
        g = torch.Generator().manual_seed(7)
        names, rows, targets = [], [], []
        for name, target in families().items():
            target = pcm_exact(target)
            noisy = (target + 0.02 * torch.randn(N, generator=g, dtype=torch.float64)).clamp(-1, 1)
            for kind, pred in (("identity", target), ("silent", 0 * target),
                               ("noisy", noisy), ("half", target / 2)):
                names.append((name, kind))
                rows.append(pred)
                targets.append(target)
        preds = torch.stack(rows).requires_grad_()
        scores = twof.two_f_model(preds, torch.stack(targets))
        scores.sum().backward()
        for (name, kind), value, grad in zip(names, scores.tolist(), preds.grad):
            with self.subTest(family=name, prediction=kind):
                self.assertTrue(0 <= value <= 100)
                self.assertTrue(torch.isfinite(grad).all())
                if kind == "identity":
                    self.assertEqual(value, 100)
        interior = scores[(scores > 0) & (scores < 100)]
        print("family score range", scores.min().item(), scores.max().item(), interior.numel())
        self.assertGreater(interior.numel(), 20)
        self.assertGreater(preds.grad.abs().amax(-1).count_nonzero().item(), 20)

    def test_silence_negative_zero_and_subnormal_samples(self):
        # Silence on either side or in one channel, signed zeros and subnormals.
        target = pcm_exact(families()["white"])
        silent = torch.zeros_like(target)
        stereo = torch.stack([target, silent])
        self.assertEqual(twof.two_f_model(silent, silent).item(), 100)
        self.assertEqual(twof.two_f_model(target, silent).item(), 100)  # documented: no frames
        self.assertTrue(0 < twof.two_f_model(silent, target).item() < 100)
        self.assertEqual(twof.two_f_model(stereo, stereo, channel_dim=0).item(), 100)
        self.assertTrue(0 < twof.two_f_model(stereo.flip(0), stereo, channel_dim=0).item() < 100)
        for dtype in (torch.float32, torch.float64):
            tiny = torch.finfo(dtype).smallest_normal / 2 ** 10
            for odd in (-silent, torch.full_like(silent, tiny), torch.full_like(silent, -tiny)):
                with self.subTest(dtype=dtype, value=odd[0].item()):
                    odd = odd.to(dtype)
                    self.assertEqual(twof.two_f_model(odd, silent.to(dtype)).item(), 100)
                    self.assertEqual(twof.two_f_model(odd, target.to(dtype)).item(),
                                     twof.two_f_model(silent.to(dtype), target.to(dtype)).item())

    def test_pcm_boundaries_and_precision(self):
        # Saturation, adjacent floats, half-count targets and float32 against float64.
        target = pcm_exact(families()["chirp"])
        score = lambda p, t=target: twof.two_f_model(p, t).item()
        full = torch.ones_like(target)
        top = score(full * 32767 / 32768)
        for value in (1.0, math.nextafter(1.0, 0.0), 1 - 2 ** -24):
            self.assertEqual(score(full * value), top)
        self.assertEqual(score((full * math.nextafter(1.0, 0.0)).float()), top)
        self.assertTrue(0 <= score(-full) <= 100)
        # A clipped prediction sits at both endpoints; only +1 saturates.
        clipped = pcm_exact(families()["clipped"])
        reference = (target * 32768).short()[None, None]
        expected = batch.score_batch(reference, (clipped * 32768).clamp_max(32767)[None, None]).clipped
        self.assertEqual(score(clipped), expected.item())
        self.assertTrue(0 < expected.item() < 100)
        # Half counts round to even, and 32767.5 rounds to 32768 before saturating.
        counts = (target * 32768).tolist()
        counts[100:104] = [32767.5, -32767.5, 0.5, -0.5]
        halves = torch.tensor(counts, dtype=torch.float64)
        halves[200:] += 0.5 * torch.sign(halves[200:])
        reference = torch.tensor([min(round(c), 32767) for c in halves.tolist()], dtype=torch.int16)
        pred = pcm_exact(families()["pink"])
        expected = batch.score_batch(reference[None, None], pred[None, None] * 32768).clipped
        self.assertEqual(twof.two_f_model(pred, halves / 32768).item(), expected.item())
        self.assertTrue(0 < expected.item() < 100)
        # Float32 and float64 predictions with the same values give the same score.
        noisy = (target + 1e-3 * torch.sin(torch.arange(N, dtype=torch.float64))).float()
        self.assertEqual(score(noisy), score(noisy.double()))
        self.assertEqual(twof.two_f_model(noisy, target.float()).item(), score(noisy.double()))
        lsb = target.clone()
        lsb[2500] += 1 / 32768
        self.assertTrue(0 <= score(lsb) <= 100)
        # One impulse at positions across a hop of the second frame. Its nine
        # active samples retain a frame only when they reach a multiple of 1,024.
        positions = [1019, 1020, 1023, 1024, 1028, 1029, *range(1061, 2048, 37), 2042, 2043, 2047]
        impulses = torch.zeros(len(positions), N, dtype=torch.float64)
        impulses[torch.arange(len(positions)), positions] = 0.5
        values = twof.two_f_model(impulses, target.expand_as(impulses))
        self.assertTrue(((values >= 0) & (values <= 100)).all())
        values = twof.two_f_model(target.expand_as(impulses), impulses).tolist()
        retains = [(p + 5) // 1024 > (p - 4) // 1024 for p in positions]
        self.assertEqual(sum(retains), 6)
        for p, value, kept in zip(positions, values, retains):
            with self.subTest(position=p):
                self.assertEqual(value == 100, not kept)

    def test_post_validation_raises_are_unreachable(self):
        # Post-validation raises and endpoint invariants. Each candidate is valid input. We observe the operands that
        # guard the remaining raises rather than only the final score.
        fam = families()
        g = torch.Generator().manual_seed(11)
        long = torch.zeros(5 * 48000, dtype=torch.float64)
        burst = (torch.randn(2048, generator=g, dtype=torch.float64) * 0.1).clamp(-1, 1)
        long[:2048], long[-2048:] = burst, burst
        dc_quiet_long = torch.full((26 * 1024,), 41 / 32768, dtype=torch.float64)
        cases = {k: pcm_exact(fam[k]) for k in ("dc+1", "dc-quiet", "sub-80Hz", "23kHz", "one-window")}
        cases["dc-quiet-eligible"] = pcm_exact(dc_quiet_long)
        cases["bursts-5s-apart"] = pcm_exact(long)
        checked_weights = set()
        for name, target in cases.items():
            for kind, pred in (("silent", 0 * target), ("noisy", (target + 0.01 * torch.sin(
                    torch.arange(target.numel(), dtype=torch.float64))).clamp(-1, 1))):
                with self.subTest(case=name, prediction=kind):
                    value = twof.two_f_model(pred, target)
                    self.assertTrue(math.isfinite(value.item()))
                    reference = (target * 32768).round().clamp_max(32767).short()[None, None]
                    rows = batch._batch_precursors(reference, (pred[None, None] * 32768).clamp_max(32767))
                    if name == "one-window":
                        self.assertEqual(list(rows.plans[0].retained), [2])
                    eligible = rows.eligible_mask[:, None, :].expand_as(rows.weights)
                    # Zero total eligible weight would give the historical NaN.
                    # Internal noise keeps every frame's weight above one.
                    if eligible.any():
                        checked_weights.add(name)
                        self.assertGreater(rows.weights[eligible].min().item(), 1)
                    self.assertTrue((torch.isfinite(rows.steps) & (rows.steps >= 0)).all())
                    features = waveform.features(reference[0], (pred[None] * 32768).clamp_max(32767))
                    self.assertTrue(all(torch.isfinite(f) for f in features))
        # Back the weight bound with at least two distinct families that retain eligible frames.
        self.assertGreaterEqual(len(checked_weights), 2)
        # Detection sensitivity stays positive on a grid from -60 to 400 dB. Below
        # 0 dB the code uses the constant 1e30, and above the minimum near 98.7 dB
        # the closed form increases (reasoning, not tested beyond the grid). So
        # detected steps are finite and nonnegative and ADBB stays finite.
        level = torch.linspace(-60, 400, 46001, dtype=torch.float64)
        ehs = (10 ** (level / 10))[:, None, None].expand(-1, 1, 109)
        sensitivity = detection._detection(ehs, ehs).sensitivity
        self.assertGreater(sensitivity.min().item(), 0.17)

    def test_mcgill_endpoints_on_tail_lengths(self):
        # Guard against "inconsistent McGill sample endpoints". The forward and reverse
        # scans tile the signal differently; short tail blocks use shorter
        # windows. A lone 201-count sample at p is active in every five-sample
        # window that contains it, so low = max(0, p - 4) and high = min(p + 4, L - 1).
        g = torch.Generator().manual_seed(92)
        for length in (*range(1, 9), *range(2043, 2054), *range(4086, 4098)):
            positions = {0, length - 1, *torch.randint(0, length, (6,), generator=g).tolist()}
            for p in sorted(positions):
                for channel in (0, 1):
                    ref = torch.zeros((2, length), dtype=torch.int16)
                    ref[channel, p] = 201
                    low = 0 if length < 5 else max(0, min(p - 4, length - 5))
                    high = length - 1 if length < 5 else min(p + 4, length - 1)
                    with self.subTest(length=length, position=p, channel=channel):
                        self.assertEqual(frames.mcgill_frames(ref).bounds, (low, high))
