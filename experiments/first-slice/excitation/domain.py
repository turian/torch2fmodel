"""Smoke the direct tensor stage boundaries on the CPU reference backend."""
import unittest

import torch

from torch2fmodel.excitation import mcgill_excitation
from torch2fmodel.power import mcgill_frame_power
from torch2fmodel.score import score_from_features
from torch2fmodel.temporal import temporal_spread


def check_stage_domains():
    check = unittest.TestCase()
    empty = torch.empty(0, dtype=torch.float64)
    quiet = torch.zeros(1, dtype=torch.float64)
    largest = torch.finfo(torch.float64).max

    peak = torch.full((2048,), -32768.0, dtype=torch.float64)
    full_scale = mcgill_frame_power(peak)
    check.assertLess(full_scale.sum().item(), 2**35)
    check.assertTrue(torch.isfinite(mcgill_excitation(full_scale).unsmeared).all().item())

    # Two independently admitted spectra at the limit exercise the batch axis.
    power = torch.zeros((2, 1025), dtype=torch.float64)
    power[:, 140:142] = 2**34
    check.assertTrue(torch.isfinite(mcgill_excitation(power).unsmeared).all().item())
    power[0, 140] += 1
    with check.assertRaisesRegex(ValueError, "per spectrum"):
        mcgill_excitation(power)
    power[0, 140] = largest
    with check.assertRaisesRegex(ValueError, "per spectrum"):
        mcgill_excitation(power)
    power[0, 141] = largest
    with check.assertRaisesRegex(ValueError, "per spectrum"):
        mcgill_excitation(power)

    for invalid in (float("nan"), float("inf"), -float("inf")):
        bad = torch.full_like(quiet, invalid)
        for pair in ((bad, quiet), (quiet, bad)):
            with check.assertRaisesRegex(ValueError, "finite"):
                score_from_features(*pair)
        for args in ((bad, quiet, quiet), (quiet, bad, quiet), (quiet, quiet, bad)):
            with check.assertRaises(ValueError):
                temporal_spread(*args)
    check.assertEqual(score_from_features(empty, empty).raw.shape, empty.shape)
    check.assertGreater(score_from_features(quiet, quiet - 0.5).raw.item(),
                        score_from_features(quiet, quiet).raw.item())
    with check.assertRaisesRegex(ValueError, "overflow"):
        score_from_features(quiet, torch.full_like(quiet, -largest))

    for args in ((quiet - 1, quiet, quiet), (quiet, quiet - 1, quiet),
                 (quiet, quiet, quiet - 0.4), (quiet, quiet, quiet + 1),
                 (quiet, quiet, quiet + 1.3)):
        with check.assertRaises(ValueError):
            temporal_spread(*args)
    check.assertEqual(temporal_spread(quiet + 3, quiet + 5, quiet).filtered.item(), 3)
    return {"full_scale_power_sum": full_scale.sum().item(), "accepted_power_limit": 2**35}
