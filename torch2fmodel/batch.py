"""Fixed-length batches for the historical 48 kHz McGill waveform scorer."""
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.nn.functional import pad

from .detection import _detection
from .excitation import _excitation, _excitation_constants
from .modulation import ModulationState, _SafePow03, _modulation_detached as _modulation, _pattern_difference
from .power import _calibrated_window, _frame_power
from .read_plan import McGillReadPlan, _check_sample_rate, mcgill_read_plan
from .reducers import (
    MODULATION_DELAY_FRAMES,
    _CudaTableCache,
    _SafeLog10Mean,
    _WeightedChannelMean,
    _building_table,
    _exit_inference,
    _check_supported_device,
    _cuda_device_guard,
    _normalize_device,
    _outside_functionalize,
    _reject_vmap,
    _uncached_under_transforms,
)
from .score import FeatureScore, _compiler_disable, score_from_features
from .temporal import _basic_retention, _temporal_spread, _tied_abs, _tied_maximum, mcgill_retention
from .waveform import WaveformFeatures


@_uncached_under_transforms
@lru_cache(maxsize=1)
def _noise_weight_cpu() -> torch.Tensor:
    with _exit_inference(), _building_table():
        return 100 * _excitation_constants("cpu").internal_noise.pow(0.3)


_noise_weight_cuda = _CudaTableCache(_noise_weight_cpu, maxsize=16)


def _noise_weight(device) -> torch.Tensor:
    target = _normalize_device(device)
    if target.type == "cpu":
        return _noise_weight_cpu()
    if target.type == "cuda":
        return _noise_weight_cuda(target)
    return _noise_weight_cpu().to(device=target)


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


_FRAME_STAGES = _temporal_spread, _modulation


def _advance_stream(es, filtered, state, temporal_retention, modulation_retention):
    """Advance one stream over [clip, frame, channel, band] excitation on CUDA.

    Each frame of _temporal_spread and _modulation_stream launches about twenty
    small kernels. Only three recurrences need the previous frame's result, so
    we step those together and evaluate the other elementwise work once per
    tile. Every element goes through the same operations in the same order.
    """
    update = 1 - modulation_retention
    compressed = _SafePow03.apply(es)
    previous = torch.cat((state.compressed[:, None], compressed[:, :-1]), dim=1)
    difference = _tied_abs(compressed - previous, torch.maximum(compressed, previous))
    inputs = torch.stack(((1.0 - temporal_retention) * es, (update * (48000 / 1024)) * difference,
                          update * compressed), dim=2)
    retention = torch.stack((temporal_retention, modulation_retention, modulation_retention))[:, None]
    carry = torch.stack((filtered, state.change, state.average), dim=1)
    carries = []
    for step in inputs.unbind(1):
        carry = retention * carry + step
        carries.append(carry)
    spread, change, average = torch.stack(carries, dim=1).unbind(2)
    # Basic retention is positive in every band, so _temporal_spread takes its maximum.
    pattern = _tied_maximum(spread, es)
    return (pattern, change / (1 + average / 0.3), average, spread[:, -1],
            ModulationState(compressed[:, -1], change[:, -1], average[:, -1]))


def _sum_bands(values):
    """Sum the bands of [clip, frame, channel, band] values into [clip, channel, frame].

    One cumsum per frame keeps the shape that _modulation uses. A single cumsum
    over the tile gave stereo CUDA scores that differed in their last bits.
    """
    frames = values.transpose(0, 1).contiguous().unbind(0)
    return torch.stack([frame.cumsum(-1)[..., -1] for frame in frames], -1)


def _batch_precursors(reference, test, *, sample_rate=48000, chunk_frames=16, straight_through=False):
    _check_sample_rate(sample_rate)
    _reject_vmap(reference, test)
    if not isinstance(reference, torch.Tensor) or reference.layout != torch.strided or reference.is_nested:
        raise TypeError("Batch reference requires dense decoded int16 PCM")
    if not isinstance(test, torch.Tensor) or test.layout != torch.strided or test.is_nested:
        raise TypeError("Batch test requires dense int16 or float64 PCM-count amplitudes")
    _check_supported_device(reference.device)
    _check_supported_device(test.device)
    if reference.dtype != torch.int16:
        raise TypeError("Batch reference requires dense decoded int16 PCM")
    if test.dtype not in (torch.int16, torch.float64):
        raise TypeError("Batch test requires dense int16 or float64 PCM-count amplitudes")
    if reference.ndim != 3 or reference.size(1) not in (1, 2) or reference.shape != test.shape:
        raise ValueError("Expected matching [batch, channels, samples] with one or two channels")
    if reference.device != test.device:
        raise ValueError("Batch reference and test must share a CPU or CUDA device")
    _check_chunk_frames(chunk_frames)
    device = test.device
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        if test.dtype == torch.float64 and not ((test >= -32768) & (test <= 32767)).all():
            raise ValueError("Test samples must be finite and in the PCM-count range [-32768, 32767]")
        # One whole-batch transfer preserves the checked integer selector and avoids
        # synchronization at every search block on CUDA.
        plans = tuple(mcgill_read_plan(clip) for clip in reference.cpu())
        active = [i for i, p in enumerate(plans) if p.retained]
        stop = max((plans[i].retained.stop for i in active), default=0)
        frame = torch.arange(stop, device=device)
        starts = torch.tensor([p.retained.start for p in plans], dtype=torch.long, device=device)
        stops = torch.tensor([p.retained.stop for p in plans], dtype=torch.long, device=device)
        retained = (starts[:, None] <= frame) & (frame < stops[:, None])
        eligible = retained & (frame >= MODULATION_DELAY_FRAMES)
        if stop == 0:
            empty = test[..., :0].to(torch.float64)
            return _BatchPrecursors(plans, retained, eligible, empty, empty, empty[:, 0], empty[:, 0])

        # Use the original file origin for active streams, slicing before float64
        # promotion and dropping completed lanes at chunk boundaries so inactive
        # work is neither transformed nor saved.
        needed = (stop - 1) * 1024 + 2048
        ref_slice = reference[..., :needed]
        tst_slice = test[..., :needed]
        pad_right = max(0, needed - ref_slice.size(-1))
        batch, channels, _ = reference.shape
        full = len(active) == batch
        active_index = None if full else torch.tensor(active, dtype=torch.long, device=device)
        constants = _excitation_constants(device)
        window = _calibrated_window(device)
        temporal_retention = _basic_retention(0.030, device)
        modulation_retention = _basic_retention(0.050, device)
        noise_weight = _noise_weight(device)

        with torch.no_grad():
            ref_active = ref_slice if full else ref_slice.index_select(0, active_index)
            ref_f64 = ref_active.to(torch.float64)
            if pad_right:
                ref_f64 = pad(ref_f64, (0, pad_right))
            ref_windows = ref_f64.unfold(-1, 2048, 1024).transpose(1, 2)  # [active, frame, channel, sample]
            ref_filtered = ref_f64.new_zeros((len(active), channels, 109))
            ref_state = ModulationState(ref_filtered, ref_filtered, ref_filtered)
        tst_active = tst_slice if full else tst_slice.index_select(0, active_index)
        tst_f64 = tst_active.to(torch.float64)
        if pad_right:
            tst_f64 = pad(tst_f64, (0, pad_right))
        tst_windows = tst_f64.unfold(-1, 2048, 1024).transpose(1, 2)  # [active, frame, channel, sample]
        tst_filtered = tst_f64.new_zeros((len(active), channels, 109))
        tst_state = ModulationState(tst_filtered, tst_filtered, tst_filtered)

        # Split once. Slicing each tile separately would make backward() build a
        # gradient of the whole signal for every tile, which is quadratic in duration.
        tst_tiles = tst_windows.split(min(chunk_frames, stop), dim=1)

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
                with torch.no_grad():
                    ref_filtered = ref_filtered.index_select(0, keep_index)
                    ref_state = ModulationState(*(field.index_select(0, keep_index) for field in ref_state))
                tst_filtered = tst_filtered.index_select(0, keep_index)
                tst_state = ModulationState(*(field.index_select(0, keep_index) for field in tst_state))
                active_index = torch.tensor(active, dtype=torch.long, device=device)
                local_index = torch.tensor(local, dtype=torch.long, device=device)
            end = min(start + chunk_frames, max(plans[i].retained.stop for i in active))
            with torch.no_grad():
                ref_samples = ref_windows[:, start:end]
                if local_index is not None:
                    ref_samples = ref_samples.index_select(0, local_index)
                ref_es = _excitation(_frame_power(ref_samples, window), constants).unsmeared
            tst_samples = tst_tiles[start // chunk_frames]
            if local_index is not None:
                tst_samples = tst_samples.index_select(0, local_index)
            tst_es = _excitation(_frame_power(tst_samples, window), constants).unsmeared
            # Tools replace these stages to observe or alter each frame, so then call them per frame.
            if device.type == "cuda" and (_temporal_spread, _modulation) == _FRAME_STAGES:
                with torch.no_grad():
                    ref_pattern, ref_change, average, ref_filtered, ref_state = _advance_stream(
                        ref_es, ref_filtered, ref_state, temporal_retention, modulation_retention)
                    weight_tile = _sum_bands(average / (average + noise_weight))
                tst_pattern, tst_change, tst_average, tst_filtered, tst_state = _advance_stream(
                    tst_es, tst_filtered, tst_state, temporal_retention, modulation_retention)
                patterns = ref_pattern, tst_pattern
                mod_tile = (100 / 109) * _sum_bands(
                    _pattern_difference(tst_change, ref_change, tst_average, average))
            else:
                ref_patterns, tst_patterns, chunk_mod, chunk_weight = [], [], [], []
                for ref_instant, tst_instant in zip(ref_es.unbind(1), tst_es.unbind(1), strict=True):
                    with torch.no_grad():
                        ref_temporal = _temporal_spread(ref_instant, ref_filtered, temporal_retention)
                        ref_filtered = ref_temporal.filtered
                        ref_patterns.append(ref_temporal.pattern)
                    tst_temporal = _temporal_spread(tst_instant, tst_filtered, temporal_retention)
                    tst_filtered = tst_temporal.filtered
                    tst_patterns.append(tst_temporal.pattern)
                    mod_val, wt_val, _, _, ref_state, tst_state = _modulation(
                        ref_instant, tst_instant, ref_state, tst_state, modulation_retention, noise_weight,
                    )
                    chunk_mod.append(mod_val)
                    chunk_weight.append(wt_val)
                patterns = torch.stack(ref_patterns, dim=1), torch.stack(tst_patterns, dim=1)
                mod_tile = torch.stack(chunk_mod, -1)
                weight_tile = torch.stack(chunk_weight, -1)
            det = _detection(*patterns, straight_through=True) if straight_through else _detection(*patterns)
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


def _adb_b_batch(
    retained_mask: torch.Tensor, probability: torch.Tensor, steps: torch.Tensor
) -> torch.Tensor:
    with _cuda_device_guard(steps.device):
        detected = retained_mask & (probability > 0.5)
        count = detected.sum(-1)
        total = torch.where(detected, steps, 0.0).cumsum(-1)[..., -1]
        if not torch.isfinite(total).all():
            raise ValueError("Accumulated detected steps exceed the float64 range")
        positive = total > 0
        safe_count = count.clamp_min(1)
        safe_total = torch.where(positive, total, 1.0)
        mean = safe_total.detach() / safe_count
        if (positive & (mean == 0)).any():
            raise ValueError("Positive mean of detected steps underflows float64")
        # Preserve bit-exact log10(total / count) forward values while scaling 1st
        # and 2nd derivatives in total so small normal and subnormal totals avoid
        # total^2 underflow and 0 * inf = NaN.
        ordinary = _SafeLog10Mean.apply(safe_total, mean)
        return torch.where(positive, ordinary, torch.where(count > 0, -0.5, 0.0).to(total))


def _features_from_precursors(rows: _BatchPrecursors) -> WaveformFeatures:
    device = rows.steps.device
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        if rows.steps.size(-1) == 0:
            zero = rows.steps.sum(-1)
            return WaveformFeatures(zero, zero)

        eligible = rows.eligible_mask[:, None, :]
        m_elig = torch.where(eligible, rows.modulation, 0.0)
        w_elig = torch.where(eligible, rows.weights, 0.0)
        any_eligible = rows.eligible_mask.any(-1, keepdim=True)
        safe_w = torch.where(any_eligible[..., None], w_elig, 1.0)
        channel_means = _WeightedChannelMean.apply(m_elig, safe_w)
        modulation = channel_means.mean(-1)

        adb = _adb_b_batch(rows.retained_mask, rows.probability, rows.steps)
        return WaveformFeatures(modulation, adb)


def _score_details_batch(
    reference: torch.Tensor,
    test: torch.Tensor,
    *,
    sample_rate: int = 48000,
    chunk_frames: int = 16,
    straight_through: bool = False,
) -> tuple[FeatureScore, WaveformFeatures, _BatchPrecursors]:
    rows = _batch_precursors(reference, test, sample_rate=sample_rate, chunk_frames=chunk_frames,
                             straight_through=straight_through)
    device = rows.steps.device
    with _cuda_device_guard(device), torch.amp.autocast(device_type=device.type, enabled=False):
        feats = _features_from_precursors(rows)
        scores = score_from_features(*feats)
        return scores, feats, rows


@_compiler_disable
@_outside_functionalize
def features_batch(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000,
                   chunk_frames: int = 16) -> WaveformFeatures:
    """Return one pair of McGill features per row of aligned [B,C,T] CPU or CUDA waveforms.

    Use int16 reference samples and int16 or float64 test samples in PCM counts,
    at 48 kHz with one or two channels. chunk_frames bounds the spectral forward
    work per tile. Gradients through earlier chunks and frames are retained.
    The weighted mean assumes waveform-derived finite nonnegative weights
    with positive totals on eligible rows, finite modulation products and
    finite float64 cumulative sums of weights and products. Supplying private
    precursors such as modulation 1e10 and weight 1e300 exceeds this domain.
    Two values within 2**-40 of each other count as tied. An absolute value
    then has a zero derivative and a maximum gives each side half, so rounding
    does not choose a side. Differences near that size can still give two
    devices different gradients.
    Under torch.compile, scoring executes eagerly across a clean graph break.
    """
    rows = _batch_precursors(reference, test, sample_rate=sample_rate, chunk_frames=chunk_frames)
    return _features_from_precursors(rows)


@_compiler_disable
@_outside_functionalize
def score_batch(reference: torch.Tensor, test: torch.Tensor, *, sample_rate: int = 48000,
                chunk_frames: int = 16) -> FeatureScore:
    """Score each pair of aligned [B,C,T] CPU or CUDA waveforms in PCM-count units."""
    return score_from_features(*features_batch(reference, test, sample_rate=sample_rate,
                                               chunk_frames=chunk_frames))
