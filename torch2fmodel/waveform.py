"""Historical McGill Basic waveform features and April 2020 AudioLabs 2f score."""
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ
from .detection import mcgill_detection
from .excitation import _internal_noise, mcgill_excitation
from .modulation import ModulationState, _modulation_detached, mcgill_modulation
from .power import mcgill_frame_power
from .read_plan import McGillReadPlan, mcgill_read_plan
from .reducers import _check_supported_device, _reject_vmap, adb_b, avg_mod_diff_1b
from .score import FeatureScore, _compiler_disable, score_from_features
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
    _reject_vmap(reference, test)
    plan = mcgill_read_plan(reference, sample_rate=sample_rate)
    if not isinstance(test, torch.Tensor) or test.layout != torch.strided or test.is_nested:
        raise TypeError("Expected dense test samples as int16 or float64 PCM-count amplitudes")
    if test.device.type != "cpu":
        _check_supported_device(test.device, cpu_only=True)
    if test.dtype not in (torch.int16, torch.float64):
        raise TypeError("Expected dense test samples as int16 or float64 PCM-count amplitudes")
    if test.shape != reference.shape:
        raise ValueError("Test waveform must have the same CPU channel and sample layout as reference")
    if test.dtype == torch.float64 and not ((test >= -32768) & (test <= 32767)).all():
        raise ValueError("Test samples must be finite and in the PCM-count range [-32768, 32767]")

    with torch.amp.autocast(device_type="cpu", enabled=False):
        if not plan.retained:
            empty = test[:, :0].to(torch.float64)
            return _Precursors(plan, empty, empty, empty[0], empty[0])

        center = torch.tensor(BANDS_HZ, dtype=torch.float64, device=reference.device)[:, 1]
        retention = mcgill_retention(center, 0.030)
        with torch.no_grad():
            mod_retention = mcgill_retention(center, 0.050)
            noise_weight = 100 * _internal_noise(center).pow(0.3)
            ref_filtered = center.new_zeros((reference.size(0), center.numel()))
            ref_mod_state = ModulationState(ref_filtered, ref_filtered, ref_filtered)
        test_filtered = center.new_zeros((reference.size(0), center.numel()))
        test_mod_state = ModulationState(test_filtered, test_filtered, test_filtered)
        modulation, weights, probability, steps = [], [], [], []

        for ref_frame, test_frame in zip(plan.reads(reference), plan.reads(test), strict=True):
            with torch.no_grad():
                ref_es = mcgill_excitation(mcgill_frame_power(ref_frame.samples.to(torch.float64))).unsmeared
                ref_temporal = temporal_spread(ref_es, ref_filtered, retention)
                ref_filtered = ref_temporal.filtered
            test_es = mcgill_excitation(mcgill_frame_power(test_frame.samples.to(torch.float64))).unsmeared
            test_temporal = temporal_spread(test_es, test_filtered, retention)
            test_filtered = test_temporal.filtered
            mod_val, wt_val, _, _, ref_mod_state, test_mod_state = _modulation_detached(
                ref_es, test_es, ref_mod_state, test_mod_state, mod_retention, noise_weight,
            )
            if ref_frame.retained_relative >= 0:
                detection = mcgill_detection(ref_temporal.pattern, test_temporal.pattern)
                modulation.append(mod_val)
                weights.append(wt_val)
                probability.append(detection.pc)
                steps.append(detection.qc)

        if not modulation:
            empty = test[:, :0].to(torch.float64)
            return _Precursors(plan, empty, empty, empty[0], empty[0])
        return _Precursors(plan, torch.stack(modulation, -1), torch.stack(weights, -1),
                           torch.stack(probability), torch.stack(steps))


@_compiler_disable
def features(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000) -> WaveformFeatures:
    """Compute scalar AvgModDiff1B and ADBB on one aligned, decoded 48 kHz pair.

    Supply CPU tensors shaped [channels, samples] with one or two channels.
    The reference is signed PCM16 and determines the reads for both streams.
    The test can also be float64 in PCM-count units within [-32768, 32767],
    preserving continuous amplitude and autograd. Each empty reduction gives
    zero. Eligible modulation rows with zero total weight give historical NaN.
    Under torch.compile, scoring executes eagerly across a clean graph break.
    """
    rows = _precursors(reference, test, sample_rate=sample_rate)
    with torch.amp.autocast(device_type="cpu", enabled=False):
        modulation = avg_mod_diff_1b(rows.modulation, rows.weights, warmup_frames=rows.plan.warmup_frames)
        return WaveformFeatures(modulation, adb_b(rows.probability, rows.steps))


@_compiler_disable
def score(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000) -> FeatureScore:
    """Return raw and [0, 100]-clipped 2f scores under the waveform features contract.

    The calibration accepts finite features. Inspect features() directly for
    an exceptional historical reduction that yields a nonfinite feature.
    Under torch.compile, scoring executes eagerly across a clean graph break.
    """
    return score_from_features(*features(reference, test, sample_rate=sample_rate))
