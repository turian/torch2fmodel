"""Differential checks of the scalar, batch and normalized scoring paths on short inputs."""
import unittest
from unittest.mock import patch

import torch

import torch2fmodel as twof
from torch2fmodel import batch, waveform

# The documented absolute budget for scalar and batch raw scores on the same profile.
RAW_BUDGET = 4e-8
CORNERS = (5, 1024, 2044, 2048, 3072, 4088, 4096)


def lengths():
    dense = {n + d for n in CORNERS for d in range(-2, 3)}
    return sorted(dense | {1, 2, 3, 333, 777, 1500, 2600, 3500, 4200})


def planted(n, channels, seed):
    """Seeded PCM16 reference with per-channel onsets and endings, and a noisy estimate."""
    g = torch.Generator().manual_seed(seed)
    amplitude = int(torch.randint(300, 20000, (), generator=g))
    reference = torch.randint(-amplitude, amplitude + 1, (channels, n), generator=g)
    for c in range(channels):
        onset = int(torch.randint(0, max(1, n // 2), (), generator=g))
        end = int(torch.randint(onset, n + 1, (), generator=g))
        reference[c, :onset] = 0
        reference[c, end:] = 0
    if channels == 2 and seed % 3 == 0:
        reference[seed % 2] = 0  # One silent channel exercises the stereo onset rule.
    reference = reference.short()
    noise = torch.randn((channels, n), generator=g, dtype=torch.float64) * (0.2 * amplitude)
    return reference, (reference.double() + noise).clamp(-32768, 32767)


def compare(reference, estimate):
    """Return a list of disagreements between the three public paths."""
    plan = twof.mcgill_read_plan(reference)
    scalar = twof.score(reference, estimate)
    scalar_frames = waveform._precursors(reference, estimate).steps.numel()
    rows = batch._batch_precursors(reference[None], estimate[None])
    pcm = twof.score_batch(reference[None], estimate[None])
    # Powers of two scale exactly, so the normalized call sees the same operands.
    preds, target = estimate / 32768, reference.double() / 32768
    if reference.size(0) == 1:
        normalized = twof.two_f_model(preds[0], target[0])
    else:
        normalized = twof.two_f_model(preds, target, channel_dim=0)
    problems = []
    frames = len(plan.retained)
    if scalar_frames != frames or int(rows.retained_mask.sum()) != frames:
        problems.append(("frames", frames, scalar_frames, int(rows.retained_mask.sum())))
    if abs(scalar.raw.item() - pcm.raw.item()) > RAW_BUDGET:
        # Exclude the documented strict-threshold mechanism of issue 306.
        near = (rows.probability - 0.5).abs().min().item() if rows.probability.numel() else 1
        if near > 1e-9:
            problems.append(("raw", scalar.raw.item(), pcm.raw.item(), near))
    if normalized.shape != () or normalized.item() != pcm.clipped.item():
        problems.append(("normalized", normalized.tolist(), pcm.clipped.item()))
    return problems, frames, pcm.clipped.item()


class PathAgreement(unittest.TestCase):
    def test_scalar_batch_and_normalized_agree_on_every_short_length(self):
        retained, interior = 0, 0
        for n in lengths():
            for channels in (1, 2):
                with self.subTest(samples=n, channels=channels):
                    problems, frames, clipped = compare(*planted(n, channels, 7919 * n + channels))
                    self.assertEqual(problems, [])
                    retained += frames > 0
                    interior += 0 < clipped < 100
        # The sweep must actually compare retained frames and interior scores.
        print("retained, interior", retained, interior)
        self.assertGreater(retained, 40)
        self.assertGreater(interior, 20)

    def test_comparison_detects_a_dropped_frame(self):
        # Negative control: if the batch path drops its last retained frame,
        # the frame comparison must fail on some multi-frame case.
        original = batch.mcgill_read_plan

        def shortened(clip):
            plan = original(clip)
            stop = max(plan.retained.start, plan.retained.stop - 1)
            return plan._replace(retained=range(plan.retained.start, stop))

        caught = []
        with patch.object(batch, "mcgill_read_plan", shortened):
            for n in (3072, 4096, 4200):
                problems, frames, _ = compare(*planted(n, 2, 11 * n))
                if frames:
                    caught.append(problems[0][0])
        self.assertIn("frames", caught)
