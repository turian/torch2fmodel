"""Critical-band processing for the 48 kHz McGill Basic FFT ear model."""
from typing import NamedTuple

import torch
from torch.nn.functional import pad

from ._basic_bands import BANDS_HZ


class Excitation(NamedTuple):
    weighted_power: torch.Tensor
    band_power: torch.Tensor
    pitch_pattern: torch.Tensor
    unsmeared: torch.Tensor


# PyTorch CPU pow (ATen v2.13.0 and v2.15.0) dispatches full SIMD steps via
# vectorized_loop (aten/src/ATen/native/cpu/Loops.h, stepping by 2 * Vec::size():
# 8 float64 lanes on AVX2, 16 on AVX-512) to SLEEF and each OpenMP worker's
# trailing remainder to scalar libm via basic_loop, which can differ by 1 ULP.
# invoke_parallel (aten/src/ATen/ParallelOpenMP.h) with GRAIN_SIZE = 32,768
# (aten/src/ATen/Parallel.h) assigns w = min(threads, divup(n, GRAIN_SIZE))
# workers of chunk = divup(n, w). Padding contiguous heads to a multiple of
# 16 * w preserves full OpenMP parallelism with zero intermediate scalar tails
# while evaluating the exact final n % 16 elements once so results match
# single-thread execution bit-for-bit in forward, backward, and double backward.
_ATEN_GRAIN_SIZE = 32768
_ATEN_VEC_STEP = 16
_NONCONTIG_ROW_BUDGET = 16384


def _aligned_parallel_len(length: int, threads: int) -> int:
    w_min = min(threads, (length + _ATEN_GRAIN_SIZE - 1) // _ATEN_GRAIN_SIZE)
    for w in range(w_min, threads + 1):
        lo = length if w <= 1 else max(length, (w - 1) * _ATEN_GRAIN_SIZE + 1)
        step = _ATEN_VEC_STEP * w
        padded = ((lo + step - 1) // step) * step
        if w == threads or padded <= w * _ATEN_GRAIN_SIZE:
            return padded
    raise AssertionError(f"Unreachable: length={length}, threads={threads}")


def _aligned_parallel_rows(rows: int, row_size: int, threads: int) -> int:
    w_min = min(threads, (rows * row_size + _ATEN_GRAIN_SIZE - 1) // _ATEN_GRAIN_SIZE)
    for w in range(w_min, threads + 1):
        min_elems = (w - 1) * _ATEN_GRAIN_SIZE + 1 if w > 1 else 1
        lo = max(rows, (min_elems + row_size - 1) // row_size)
        padded_rows = ((lo + w - 1) // w) * w
        if w == threads or padded_rows * row_size <= w * _ATEN_GRAIN_SIZE:
            return padded_rows
    raise AssertionError(f"Unreachable: rows={rows}, row_size={row_size}, threads={threads}")


def _split_noncontig_pow(base, exponent) -> torch.Tensor:
    if isinstance(base, torch.Tensor):
        if isinstance(exponent, torch.Tensor):
            if base.numel() <= _NONCONTIG_ROW_BUDGET or base.ndim <= 1:
                return base.pow(exponent)
            row_numel = base.numel() // base.size(0)
            if row_numel <= _NONCONTIG_ROW_BUDGET:
                rows = max(1, _NONCONTIG_ROW_BUDGET // row_numel)
                return torch.cat(
                    [b.pow(e) for b, e in zip(base.split(rows, dim=0), exponent.split(rows, dim=0), strict=True)],
                    dim=0,
                )
            return torch.stack(
                [_split_noncontig_pow(b, e) for b, e in zip(base.unbind(0), exponent.unbind(0), strict=True)],
                dim=0,
            )
        if base.numel() <= _NONCONTIG_ROW_BUDGET or base.ndim <= 1:
            return base.pow(exponent)
        row_numel = base.numel() // base.size(0)
        if row_numel <= _NONCONTIG_ROW_BUDGET:
            rows = max(1, _NONCONTIG_ROW_BUDGET // row_numel)
            return torch.cat([chunk.pow(exponent) for chunk in base.split(rows, dim=0)], dim=0)
        return torch.stack([_split_noncontig_pow(sub, exponent) for sub in base.unbind(0)], dim=0)
    if exponent.numel() <= _NONCONTIG_ROW_BUDGET or exponent.ndim <= 1:
        return base ** exponent
    row_numel = exponent.numel() // exponent.size(0)
    if row_numel <= _NONCONTIG_ROW_BUDGET:
        rows = max(1, _NONCONTIG_ROW_BUDGET // row_numel)
        return torch.cat([base ** chunk for chunk in exponent.split(rows, dim=0)], dim=0)
    return torch.stack([_split_noncontig_pow(base, sub) for sub in exponent.unbind(0)], dim=0)


def _cpu_pow(base, exponent) -> torch.Tensor:
    if isinstance(base, torch.Tensor):
        if isinstance(exponent, torch.Tensor):
            if exponent.shape != base.shape:
                raise ValueError(f"Expected matching tensor shapes for _cpu_pow, got {base.shape} and {exponent.shape}")
            threads = torch.get_num_threads()
            if base.device.type != "cpu" or threads <= 1 or base.numel() <= _ATEN_GRAIN_SIZE:
                return base.pow(exponent)
            if not (base.is_contiguous() and exponent.is_contiguous()):
                return _split_noncontig_pow(base, exponent)
            n = base.numel()
            rem = n % _ATEN_VEC_STEP
            head_n = n - rem
            padded_n = _aligned_parallel_len(head_n, threads)
            if rem == 0 and padded_n == n:
                return base.pow(exponent)
            flat_b = base.reshape(-1)
            flat_e = exponent.reshape(-1)
            head_b = flat_b[:head_n]
            head_e = flat_e[:head_n]
            pad_len = padded_n - head_n
            if pad_len:
                head_b = pad(head_b, (0, pad_len), value=1.0)
                head_e = pad(head_e, (0, pad_len), value=1)
            head_out = head_b.pow(head_e)[:head_n]
            if rem == 0:
                return head_out.reshape(base.shape)
            tail_out = flat_b[head_n:].clone().pow(flat_e[head_n:].clone())
            return torch.cat((head_out, tail_out)).reshape(base.shape)

        if isinstance(exponent, bool) or not isinstance(exponent, (int, float)):
            raise TypeError(f"Expected scalar or same-shape tensor exponent, got {type(exponent).__name__}")
        threads = torch.get_num_threads()
        if base.device.type != "cpu" or threads <= 1 or base.numel() <= _ATEN_GRAIN_SIZE:
            return base.pow(exponent)
        if not base.is_contiguous():
            return _split_noncontig_pow(base, exponent)
        n = base.numel()
        rem = n % _ATEN_VEC_STEP
        head_n = n - rem
        padded_n = _aligned_parallel_len(head_n, threads)
        if rem == 0 and padded_n == n:
            return base.pow(exponent)
        flat = base.reshape(-1)
        head = flat[:head_n]
        pad_len = padded_n - head_n
        if pad_len:
            head = pad(head, (0, pad_len), value=1.0)
        head_out = head.pow(exponent)[:head_n]
        if rem == 0:
            return head_out.reshape(base.shape)
        tail_out = flat[head_n:].clone().pow(exponent)
        return torch.cat((head_out, tail_out)).reshape(base.shape)

    if isinstance(base, bool) or not isinstance(base, (int, float)) or not isinstance(exponent, torch.Tensor):
        raise TypeError("Expected scalar base with tensor exponent")
    threads = torch.get_num_threads()
    if exponent.device.type != "cpu" or threads <= 1 or exponent.numel() <= _ATEN_GRAIN_SIZE:
        return base ** exponent
    if not exponent.is_contiguous():
        return _split_noncontig_pow(base, exponent)
    n = exponent.numel()
    rem = n % _ATEN_VEC_STEP
    head_n = n - rem
    padded_n = _aligned_parallel_len(head_n, threads)
    if rem == 0 and padded_n == n:
        return base ** exponent
    flat = exponent.reshape(-1)
    head = flat[:head_n]
    pad_len = padded_n - head_n
    if pad_len:
        head = pad(head, (0, pad_len), value=1.0)
    head_out = (base ** head)[:head_n]
    if rem == 0:
        return head_out.reshape(exponent.shape)
    tail_out = base ** flat[head_n:].clone()
    return torch.cat((head_out, tail_out)).reshape(exponent.shape)


def _cpu_row_pow(base: torch.Tensor, exponent: torch.Tensor, *, unsqueeze_last: bool = False) -> torch.Tensor:
    """Align leading rows of broadcast row-wise pow so OpenMP workers never split a band row."""
    threads = torch.get_num_threads()
    row_size = exponent.numel()
    if base.device.type != "cpu" or threads <= 1 or base.numel() == 0:
        return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)
    rows = base.numel() // base.size(-1)
    if rows * row_size <= _ATEN_GRAIN_SIZE:
        return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)
    padded_rows = _aligned_parallel_rows(rows, row_size, threads)
    if padded_rows == rows:
        return (base.unsqueeze(-1) if unsqueeze_last else base).pow(exponent)
    padded = pad(base.reshape(rows, base.size(-1)), (0, 0, 0, padded_rows - rows), value=1.0)
    out = (padded.unsqueeze(-1) if unsqueeze_last else padded).pow(exponent)[:rows]
    out_shape = (*base.shape, exponent.size(-1)) if unsqueeze_last else base.shape
    return out.reshape(out_shape)


def _spread(pitch, center):
    # Each matrix entry transfers a source band's power to a target band.
    # The target index is the last dimension, the source index the penultimate.
    n = center.numel()
    bands = torch.arange(n, device=center.device)
    distance = bands.unsqueeze(0) - bands.unsqueeze(1)
    lower = 10 ** (-2.7 / 4)
    upper = 10 ** ((-2.4 - 23 / center) / 4) * _cpu_pow(pitch, 0.2 / 4)

    lower_sum = (1 - lower ** (1 + bands.to(center.dtype))) / (1 - lower)
    upper_sum = (1 - _cpu_row_pow(upper, n - bands)) / (1 - upper)
    normalized = pitch / (lower_sum + upper_sum - 1)
    transfer = torch.where(distance > 0,
                           _cpu_row_pow(upper, distance.clamp_min(0), unsqueeze_last=True),
                           lower ** (-distance).clamp_min(0).to(center.dtype))
    # Sum source bands in ascending order so reduction does not vary with batch shape.
    spread = _cpu_pow(normalized.unsqueeze(-1) * transfer, 0.4).cumsum(dim=-2)[..., -1, :]
    return _cpu_pow(spread, 1 / 0.4)


def _overlap_weights(hz, low, high):
    # Partial edge bins contribute by the fraction of their width in the band.
    bin_width = 48000 / 2048
    overlap = (torch.minimum(high[:, None], hz + bin_width / 2)
               - torch.maximum(low[:, None], hz - bin_width / 2)).clamp_min(0)
    return (overlap / bin_width).T


def _grouping_table(overlap):
    # Pack each band's contiguous nonzero bins in ascending frequency order.
    # Zero-weight trailing slots preserve exact left-to-right summation across
    # batch sizes, chunk sizes, row orders and BLAS implementations.
    by_band = overlap.T
    positive = by_band > 0
    counts = positive.sum(dim=-1)
    width = int(counts.max().item()) if counts.numel() else 0
    if width == 0:
        empty = by_band.new_empty((by_band.size(0), 0))
        return empty.to(torch.long), empty
    first = positive.to(torch.int64).argmax(dim=-1)
    offsets = torch.arange(width, dtype=torch.long, device=overlap.device)
    indices = (first[:, None] + offsets).clamp_max(overlap.size(0) - 1)
    weights = torch.where(offsets < counts[:, None], by_band.gather(-1, indices), 0.0)
    return indices, weights


def _group_power(weighted, hz, low, high):
    return _apply_grouping(weighted, *_grouping_table(_overlap_weights(hz, low, high)))


def _apply_grouping(weighted, indices, weights):
    if weights.size(-1) == 0:
        return weighted.new_full((*weighted.shape[:-1], weights.size(0)), 1e-12)
    gathered = weighted.gather(-1, indices.reshape(-1).expand(*weighted.shape[:-1], -1))
    terms = gathered.unflatten(-1, weights.shape) * weights
    return terms.cumsum(dim=-1)[..., -1].clamp_min(1e-12)


def _internal_noise(center):
    return 10 ** (0.1456 * (center / 1000).pow(-0.8))


def mcgill_excitation(power: torch.Tensor) -> Excitation:
    """Process calibrated CPU float64 power, one nonnegative spectrum per row.

    Leading dimensions enumerate independent frames or channels. The final
    axis is the 1,025 one-sided bins of a 2,048-point transform at 48 kHz.
    The sum of the one-sided powers in each spectrum must be at most 2**35.
    This budget admits calibrated PCM16 frames and bounds the geometric
    spreading coefficient below one (see the excitation experiment README).
    """
    if not isinstance(power, torch.Tensor) or power.dtype != torch.float64:
        raise TypeError("Excitation requires float64 calibrated spectral power")
    if power.device.type != "cpu" or power.ndim == 0 or power.shape[-1] != 1025:
        raise ValueError("Expected CPU spectra ending in 1025 bins")
    if not torch.isfinite(power).all() or (power < 0).any():
        raise ValueError("Power must be finite and nonnegative")
    if (power.sum(dim=-1) > 2**35).any():
        raise ValueError("Total calibrated power per spectrum must be at most 2**35")

    return _excitation(power, _excitation_constants(power.device))


class _ExcitationConstants(NamedTuple):
    center: torch.Tensor
    gain: torch.Tensor
    band_bins: torch.Tensor
    band_weights: torch.Tensor
    internal_noise: torch.Tensor
    normalization: torch.Tensor


def _excitation_constants(device):
    hz = torch.arange(1025, dtype=torch.float64, device=device) * (48000 / 2048)
    khz = hz / 1000
    gain_db = -2.184 * khz.pow(-0.8) + 6.5 * torch.exp(-0.6 * (khz - 3.3).square()) - 0.001 * khz.pow(3.6)
    low, center, high = hz.new_tensor(BANDS_HZ).unbind(dim=-1)
    band_bins, band_weights = _grouping_table(_overlap_weights(hz, low, high))
    return _ExcitationConstants(center, 10 ** (gain_db / 10), band_bins, band_weights,
                                _internal_noise(center), _spread(torch.ones_like(center), center))


def _excitation(power, constants):
    weighted = power * constants.gain
    grouped = _apply_grouping(weighted, constants.band_bins, constants.band_weights)
    pitch = grouped + constants.internal_noise
    unsmeared = _spread(pitch, constants.center) / constants.normalization
    return Excitation(weighted, grouped, pitch, unsmeared)
