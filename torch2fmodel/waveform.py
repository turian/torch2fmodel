"""Historical McGill Basic waveform features and April 2020 AudioLabs 2f score."""
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ
from .detection import mcgill_detection
from .excitation import mcgill_excitation
from .modulation import mcgill_modulation
from .power import mcgill_frame_power
from .read_plan import McGillReadPlan, mcgill_read_plan
from .reducers import adb_b, avg_mod_diff_1b
from .score import FeatureScore, score_from_features
from .temporal import mcgill_retention, temporal_spread


class WaveformFeatures(NamedTuple):
    avg_mod_diff_1b: torch.Tensor
    adb_b: torch.Tensor


class _Precursors(NamedTuple):
    plan: McGillReadPlan
    modulation: torch.Tensor
    weights: torch.Tensor
    probability: torch.Tensor
    steps: torch.Tensor


def _precursors(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000) -> _Precursors:
    plan = mcgill_read_plan(reference, sample_rate=sample_rate)
    if (not isinstance(test, torch.Tensor) or test.layout != torch.strided or test.is_nested
            or test.dtype not in (torch.int16, torch.float64)):
        raise TypeError("Expected dense test samples as int16 or float64 PCM-count amplitudes")
    if test.device.type != "cpu" or test.shape != reference.shape:
        raise ValueError("Test waveform must have the same CPU channel and sample layout as reference")
    if test.dtype == torch.float64 and not ((test >= -32768) & (test <= 32767)).all():
        raise ValueError("Test samples must be finite and in the PCM-count range [-32768, 32767]")

    center = torch.tensor(BANDS_HZ, dtype=torch.float64, device=reference.device)[:, 1]
    retention = mcgill_retention(center, 0.030)
    filtered = center.new_zeros((2, reference.size(0), center.numel()))
    modulation_state = None
    modulation, weights, probability, steps = [], [], [], []

    for ref_frame, test_frame in zip(plan.reads(reference), plan.reads(test), strict=True):
        samples = torch.stack((ref_frame.samples, test_frame.samples)).to(torch.float64)
        power = mcgill_frame_power(samples)
        excitation = mcgill_excitation(power).unsmeared
        temporal = temporal_spread(excitation, filtered, retention)
        filtered = temporal.filtered
        mod = mcgill_modulation(excitation, modulation_state)
        modulation_state = mod.state
        if ref_frame.retained_relative >= 0:
            detection = mcgill_detection(temporal.pattern[0], temporal.pattern[1])
            modulation.append(mod.modulation)
            weights.append(mod.weight)
            probability.append(detection.pc)
            steps.append(detection.qc)

    if not modulation:
        empty = test[:, :0].to(torch.float64)
        return _Precursors(plan, empty, empty, empty[0], empty[0])
    return _Precursors(plan, torch.stack(modulation, -1), torch.stack(weights, -1),
                       torch.stack(probability), torch.stack(steps))


def features(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000) -> WaveformFeatures:
    """Compute scalar AvgModDiff1B and ADBB on one aligned, decoded 48 kHz pair.

    Supply CPU tensors shaped [channels, samples] with one or two channels.
    The reference is signed PCM16 and determines the reads for both streams.
    The test can also be float64 in PCM-count units within [-32768, 32767],
    preserving continuous amplitude and autograd. Each empty reduction gives
    zero. Eligible modulation rows with zero total weight give historical NaN.
    """
    rows = _precursors(reference, test, sample_rate=sample_rate)
    modulation = avg_mod_diff_1b(rows.modulation, rows.weights, warmup_frames=rows.plan.warmup_frames)
    return WaveformFeatures(modulation, adb_b(rows.probability, rows.steps))


def score(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000) -> FeatureScore:
    """Return raw and [0, 100]-clipped 2f scores under the waveform features contract.

    The calibration accepts finite features. Inspect features() directly for
    an exceptional historical reduction that yields a nonfinite feature.
    """
    return score_from_features(*features(reference, test, sample_rate=sample_rate))
