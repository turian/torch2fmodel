"""Fixed-length batches for the historical 48 kHz McGill waveform scorer."""
from typing import NamedTuple

import torch
from torch.nn.functional import pad

from .detection import _detection
from .excitation import _excitation, _excitation_constants
from .modulation import ModulationState, _modulation
from .power import _calibrated_window, _frame_power
from .read_plan import McGillReadPlan, mcgill_read_plan
from .reducers import MODULATION_DELAY_FRAMES
from .score import FeatureScore, score_from_features
from .temporal import _temporal_spread, mcgill_retention
from .waveform import WaveformFeatures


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
    if sample_rate != 48000:
        raise ValueError("The McGill waveform scorer requires 48 kHz")
    if (not isinstance(reference, torch.Tensor) or reference.layout != torch.strided
            or reference.is_nested or reference.dtype != torch.int16):
        raise TypeError("Batch reference requires dense decoded int16 PCM")
    if (not isinstance(test, torch.Tensor) or test.layout != torch.strided or test.is_nested
            or test.dtype not in (torch.int16, torch.float64)):
        raise TypeError("Batch test requires dense int16 or float64 PCM-count amplitudes")
    if reference.ndim != 3 or reference.size(1) not in (1, 2) or reference.shape != test.shape:
        raise ValueError("Expected matching [batch, channels, samples] with one or two channels")
    if reference.device != test.device or reference.device.type not in ("cpu", "cuda"):
        raise ValueError("Batch reference and test must share a CPU or CUDA device")
    _check_chunk_frames(chunk_frames)
    if test.dtype == torch.float64 and not ((test >= -32768) & (test <= 32767)).all():
        raise ValueError("Test samples must be finite and in the PCM-count range [-32768, 32767]")

    # One whole-batch transfer preserves the checked integer selector and avoids
    # synchronization at every search block on CUDA.
    plans = tuple(mcgill_read_plan(clip) for clip in reference.cpu())
    active = [i for i, p in enumerate(plans) if p.retained]
    stop = max((plans[i].retained.stop for i in active), default=0)
    device = test.device
    frame = torch.arange(stop, device=device)
    starts = torch.tensor([p.retained.start for p in plans], dtype=torch.long, device=device)
    stops = torch.tensor([p.retained.stop for p in plans], dtype=torch.long, device=device)
    retained = (starts[:, None] <= frame) & (frame < stops[:, None])
    eligible = retained & (frame >= MODULATION_DELAY_FRAMES)
    if stop == 0:
        empty = test[..., :0].to(torch.float64)
        return _BatchPrecursors(plans, retained, eligible, empty, empty, empty[:, 0], empty[:, 0])

    # Use the original file origin for active streams and drop completed lanes at
    # chunk boundaries so inactive work is neither transformed nor saved.
    batch, channels, _ = reference.shape
    full = len(active) == batch
    active_index = None if full else torch.tensor(active, dtype=torch.long, device=device)
    if full:
        signals = torch.stack((reference, test)).to(torch.float64)
    else:
        signals = torch.stack((reference.index_select(0, active_index),
                               test.index_select(0, active_index))).to(torch.float64)
    needed = (stop - 1) * 1024 + 2048
    if needed > signals.size(-1):
        signals = pad(signals, (0, needed - signals.size(-1)))
    windows = signals.unfold(-1, 2048, 1024).transpose(2, 3)  # [stream, active, frame, channel, sample]
    constants = _excitation_constants(device)
    window = _calibrated_window(device)
    temporal_retention = mcgill_retention(constants.center, 0.030)
    modulation_retention = mcgill_retention(constants.center, 0.050)
    noise_weight = 100 * constants.internal_noise.pow(0.3)
    filtered = signals.new_zeros((2, len(active), channels, 109))
    state = ModulationState(filtered, filtered, filtered)
    local = list(range(len(active)))
    local_index = None
    modulation, weights, probability, steps = [], [], [], []
    for start in range(0, stop, chunk_frames):
        keep = [k for k, i in enumerate(active) if plans[i].retained.stop > start]
        if len(keep) < len(active):
            keep_index = torch.tensor(keep, dtype=torch.long, device=device)
            active = [active[k] for k in keep]
            local = [local[k] for k in keep]
            full = False
            filtered = filtered.index_select(1, keep_index)
            state = ModulationState(*(field.index_select(1, keep_index) for field in state))
            active_index = torch.tensor(active, dtype=torch.long, device=device)
            local_index = torch.tensor(local, dtype=torch.long, device=device)
        end = min(start + chunk_frames, max(plans[i].retained.stop for i in active))
        samples = windows[:, :, start:end]
        if local_index is not None:
            samples = samples.index_select(1, local_index)
        es = _excitation(_frame_power(samples, window), constants).unsmeared
        patterns, chunk_mod, chunk_weight = [], [], []
        for instant in es.unbind(2):
            temporal = _temporal_spread(instant, filtered, temporal_retention)
            filtered = temporal.filtered
            patterns.append(temporal.pattern)
            mod = _modulation(instant, state, modulation_retention, noise_weight)
            state = mod.state
            chunk_mod.append(mod.modulation)
            chunk_weight.append(mod.weight)
        ref, tst = torch.stack(patterns, dim=2).unbind(0)
        det = _detection(ref, tst)
        mod_tile = torch.stack(chunk_mod, -1)
        weight_tile = torch.stack(chunk_weight, -1)
        pc_tile, qc_tile = det.pc, det.qc
        if not full:
            width = end - start
            mod_tile = mod_tile.new_zeros((batch, channels, width)).index_copy(0, active_index, mod_tile)
            weight_tile = weight_tile.new_zeros((batch, channels, width)).index_copy(0, active_index, weight_tile)
            pc_tile = pc_tile.new_zeros((batch, width)).index_copy(0, active_index, pc_tile)
            qc_tile = qc_tile.new_zeros((batch, width)).index_copy(0, active_index, qc_tile)
        modulation.append(mod_tile)
        weights.append(weight_tile)
        probability.append(pc_tile)
        steps.append(qc_tile)

    return _BatchPrecursors(plans, retained, eligible, torch.cat(modulation, -1),
                            torch.cat(weights, -1), torch.cat(probability, -1), torch.cat(steps, -1))


def features_batch(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000,
                   chunk_frames: int = 16) -> WaveformFeatures:
    """Return one pair of McGill features per row of aligned [B,C,T] CPU or CUDA waveforms.

    Use int16 reference samples and int16 or float64 test samples in PCM counts,
    at 48 kHz with one or two channels. chunk_frames bounds the spectral forward
    work per tile. Gradients through earlier chunks and frames are retained.
    At ties, rounding in different kernels can select different subgradients.
    """
    rows = _batch_precursors(reference, test, sample_rate=sample_rate, chunk_frames=chunk_frames)
    if rows.steps.size(-1) == 0:
        zero = rows.steps.sum(-1)
        return WaveformFeatures(zero, zero)

    eligible = rows.eligible_mask[:, None, :]
    weighted = torch.where(eligible, rows.modulation * rows.weights, 0).cumsum(-1)[..., -1]
    weights = torch.where(eligible, rows.weights, 0).cumsum(-1)[..., -1]
    any_eligible = rows.eligible_mask.any(-1, keepdim=True)
    modulation = (weighted / torch.where(any_eligible, weights, 1)).mean(-1)
    detected = rows.retained_mask & (rows.probability > 0.5)
    count = detected.sum(-1)
    total = torch.where(detected, rows.steps, 0).cumsum(-1)[..., -1]
    # Supply a valid logarithm operand on the two exceptional ADB branches.
    positive = total > 0
    ordinary = torch.log10(torch.where(positive, total, 1) / count.clamp_min(1))
    adb = torch.where(positive, ordinary, torch.where(count > 0, -0.5, 0.0).to(total))
    return WaveformFeatures(modulation, adb)


def score_batch(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000,
                chunk_frames: int = 16) -> FeatureScore:
    """Score each pair of aligned [B,C,T] CPU or CUDA waveforms in PCM-count units."""
    return score_from_features(*features_batch(reference, test, sample_rate=sample_rate,
                                               chunk_frames=chunk_frames))
