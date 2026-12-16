"""Fixed-length batches for the historical 48 kHz McGill waveform scorer."""
from typing import NamedTuple

import torch
from torch.nn.functional import pad

from .detection import _detection
from .excitation import _excitation, _excitation_constants
from .modulation import ModulationState, _modulation
from .power import _calibrated_window, _frame_power
from .read_plan import McGillReadPlan, _check_sample_rate, mcgill_read_plan
from .reducers import MODULATION_DELAY_FRAMES
from .score import FeatureScore, score_from_features
from .temporal import _temporal_spread, mcgill_retention
from .waveform import WaveformFeatures, _modulation_detached


class _BatchPrecursors(NamedTuple):
    plans: tuple[McGillReadPlan, ...]
    retained_mask: torch.Tensor
    eligible_mask: torch.Tensor
    modulation: torch.Tensor
    weights: torch.Tensor
    probability: torch.Tensor
    steps: torch.Tensor


def _check_chunk_frames(chunk_frames) -> None:
    if type(chunk_frames) is not int or chunk_frames < 1:
        raise ValueError("chunk_frames must be a positive integer")


def _batch_precursors(reference, test, *, sample_rate=48000, chunk_frames=16):
    _check_sample_rate(sample_rate)
    if not isinstance(reference, torch.Tensor) or reference.dtype != torch.int16:
        raise TypeError("Batch reference requires decoded int16 PCM")
    if not isinstance(test, torch.Tensor) or test.dtype not in (torch.int16, torch.float64):
        raise TypeError("Batch test requires int16 or float64 PCM-count amplitudes")
    if (reference.layout != torch.strided or reference.is_nested
            or test.layout != torch.strided or test.is_nested):
        raise ValueError("Batch waveforms must be dense strided tensors")
    if reference.ndim != 3 or reference.size(1) not in (1, 2) or reference.shape != test.shape:
        raise ValueError("Expected matching [batch, channels, samples] with one or two channels")
    if reference.device != test.device or reference.device.type not in ("cpu", "cuda"):
        raise ValueError("Batch reference and test must share a CPU or CUDA device")
    _check_chunk_frames(chunk_frames)
    if test.dtype == torch.float64 and not ((test >= -32768) & (test <= 32767)).all():
        raise ValueError("Test samples must be finite and in the PCM-count range [-32768, 32767]")

    device = test.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        # One whole-batch transfer preserves the checked integer selector and avoids
        # synchronization at every search block on CUDA.
        plans = tuple(mcgill_read_plan(clip) for clip in reference.cpu())
        stop = max((p.retained.stop for p in plans if p.retained), default=0)
        frame = torch.arange(stop, device=device)
        starts = torch.tensor([p.retained.start for p in plans], dtype=torch.long, device=device)
        stops = torch.tensor([p.retained.stop for p in plans], dtype=torch.long, device=device)
        retained = (starts[:, None] <= frame) & (frame < stops[:, None])
        eligible = retained & (frame >= MODULATION_DELAY_FRAMES)
        if stop == 0:
            empty = test[..., :0].to(torch.float64)
            return _BatchPrecursors(plans, retained, eligible, empty, empty, empty[:, 0], empty[:, 0])

        # Use the original file origin for all streams, slicing before float64
        # promotion so trailing silence past the last active frame is not copied.
        needed = (stop - 1) * 1024 + 2048
        ref_slice = reference[..., :needed]
        tst_slice = test[..., :needed]
        pad_right = max(0, needed - ref_slice.size(-1))
        batch, channels, _ = reference.shape
        constants = _excitation_constants(device)
        window = _calibrated_window(device)
        temporal_retention = mcgill_retention(constants.center, 0.030)
        modulation_retention = mcgill_retention(constants.center, 0.050)
        noise_weight = 100 * constants.internal_noise.pow(0.3)
        modulation, weights, probability, steps = [], [], [], []

        if torch.is_grad_enabled() and test.requires_grad:
            with torch.no_grad():
                ref_f64 = ref_slice.to(torch.float64)
                if pad_right:
                    ref_f64 = pad(ref_f64, (0, pad_right))
                ref_windows = ref_f64.unfold(-1, 2048, 1024).transpose(1, 2)
                ref_filtered = ref_f64.new_zeros((batch, channels, 109))
                ref_state = ModulationState(ref_filtered, ref_filtered, ref_filtered)
            tst_f64 = tst_slice.to(torch.float64)
            if pad_right:
                tst_f64 = pad(tst_f64, (0, pad_right))
            tst_windows = tst_f64.unfold(-1, 2048, 1024).transpose(1, 2)
            tst_filtered = tst_f64.new_zeros((batch, channels, 109))
            tst_state = ModulationState(tst_filtered, tst_filtered, tst_filtered)
            for start in range(0, stop, chunk_frames):
                end = min(start + chunk_frames, stop)
                with torch.no_grad():
                    ref_es = _excitation(_frame_power(ref_windows[:, start:end], window), constants).unsmeared
                tst_es = _excitation(_frame_power(tst_windows[:, start:end], window), constants).unsmeared
                ref_patterns, tst_patterns = [], []
                for ref_instant, tst_instant in zip(ref_es.unbind(1), tst_es.unbind(1), strict=True):
                    with torch.no_grad():
                        ref_temporal = _temporal_spread(ref_instant, ref_filtered, temporal_retention)
                        ref_filtered = ref_temporal.filtered
                        ref_patterns.append(ref_temporal.pattern)
                    tst_temporal = _temporal_spread(tst_instant, tst_filtered, temporal_retention)
                    tst_filtered = tst_temporal.filtered
                    tst_patterns.append(tst_temporal.pattern)
                    mod_val, wt_val, _, _, ref_state, tst_state = _modulation_detached(
                        ref_instant, tst_instant, ref_state, tst_state, modulation_retention, noise_weight,
                    )
                    modulation.append(mod_val)
                    weights.append(wt_val)
                det = _detection(torch.stack(ref_patterns, dim=1), torch.stack(tst_patterns, dim=1))
                probability.append(det.pc)
                steps.append(det.qc)
        else:
            signals = torch.stack((ref_slice, tst_slice)).to(torch.float64)
            if pad_right:
                signals = pad(signals, (0, pad_right))
            windows = signals.unfold(-1, 2048, 1024).transpose(2, 3)  # [stream, batch, frame, channel, sample]
            filtered = signals.new_zeros((2, batch, channels, 109))
            state = ModulationState(filtered, filtered, filtered)
            for start in range(0, stop, chunk_frames):
                samples = windows[:, :, start:min(start + chunk_frames, stop)]
                es = _excitation(_frame_power(samples, window), constants).unsmeared
                patterns = []
                for instant in es.unbind(2):
                    temporal = _temporal_spread(instant, filtered, temporal_retention)
                    filtered = temporal.filtered
                    patterns.append(temporal.pattern)
                    mod = _modulation(instant, state, modulation_retention, noise_weight)
                    state = mod.state
                    modulation.append(mod.modulation)
                    weights.append(mod.weight)
                ref, tst = torch.stack(patterns, dim=2).unbind(0)
                det = _detection(ref, tst)
                probability.append(det.pc)
                steps.append(det.qc)

        return _BatchPrecursors(plans, retained, eligible, torch.stack(modulation, -1),
                                torch.stack(weights, -1), torch.cat(probability, -1), torch.cat(steps, -1))


def features_batch(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000,
                   chunk_frames: int = 16) -> WaveformFeatures:
    """Return one pair of McGill features per row of aligned [B,C,T] CPU or CUDA waveforms.

    Use int16 reference samples and int16 or float64 test samples in PCM counts,
    at 48 kHz with one or two channels. chunk_frames bounds the spectral forward
    work per tile. Gradients through earlier chunks and frames are retained.
    At ties, rounding in different kernels can select different subgradients.
    """
    rows = _batch_precursors(reference, test, sample_rate=sample_rate, chunk_frames=chunk_frames)
    with torch.amp.autocast(device_type=rows.steps.device.type, enabled=False):
        if rows.steps.size(-1) == 0:
            zero = rows.steps.sum(-1)
            return WaveformFeatures(zero, zero)

        eligible = rows.eligible_mask[:, None, :]
        m_elig = torch.where(eligible, rows.modulation, 0.0)
        w_elig = torch.where(eligible, rows.weights, 0.0)
        w_max = w_elig.detach().amax(dim=-1, keepdim=True)
        _, exp = torch.frexp(w_max)
        shift = -exp
        half = torch.div(shift, 2, rounding_mode="trunc")
        one = torch.ones_like(w_max)
        w_scaled = (w_elig * torch.ldexp(one, half)) * torch.ldexp(one, shift - half)
        weighted = (m_elig * w_scaled).cumsum(-1)[..., -1]
        weights = w_scaled.cumsum(-1)[..., -1]
        any_eligible = rows.eligible_mask.any(-1, keepdim=True)
        denom = torch.where(any_eligible, weights, 1.0)
        raw_mean = weighted / denom
        q0 = raw_mean.detach()
        finite_q = torch.isfinite(q0)
        safe_q0 = torch.where(finite_q, q0, 0.0)
        safe_denom = torch.where(finite_q & (denom.detach() > 0), denom.detach(), 1.0)
        centered = torch.where(eligible & finite_q[..., None], (m_elig - safe_q0[..., None]) * w_scaled, 0.0)
        diff_term = centered.cumsum(-1)[..., -1] / safe_denom
        channel_means = torch.where(finite_q, safe_q0 + (diff_term - diff_term.detach()), raw_mean)
        modulation = channel_means.mean(-1)

        detected = rows.retained_mask & (rows.probability > 0.5)
        count = detected.sum(-1)
        total = torch.where(detected, rows.steps, 0.0).cumsum(-1)[..., -1]
        if not torch.isfinite(total).all():
            raise ValueError("Accumulated detected steps exceed the float64 range")
        positive = total > 0
        safe_count = count.clamp_min(1)
        if (positive & ((total / safe_count) == 0)).any():
            raise ValueError("Positive mean of detected steps underflows float64")
        # Supply a valid logarithm operand on the two exceptional ADB branches,
        # and subtract log10(count) separately so Log10Backward does not overflow.
        ordinary = torch.log10(torch.where(positive, total, 1.0)) - torch.log10(safe_count.to(total.dtype))
        adb = torch.where(positive, ordinary, torch.where(count > 0, -0.5, 0.0).to(total))
        return WaveformFeatures(modulation, adb)


def score_batch(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000,
                chunk_frames: int = 16) -> FeatureScore:
    """Score each pair of aligned [B,C,T] CPU or CUDA waveforms in PCM-count units."""
    return score_from_features(*features_batch(reference, test, sample_rate=sample_rate,
                                               chunk_frames=chunk_frames))
