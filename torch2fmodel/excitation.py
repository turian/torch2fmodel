"""Critical-band processing for the 48 kHz McGill Basic FFT ear model."""
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ


class Excitation(NamedTuple):
    weighted_power: torch.Tensor
    band_power: torch.Tensor
    pitch_pattern: torch.Tensor
    unsmeared: torch.Tensor


# PyTorch CPU pow dispatches full SIMD vectors to SLEEF and each OpenMP thread's
# trailing remainder (len % Vec::size) to scalar libm, which can differ by 1 ULP.
# Chunking large CPU inputs at 16,384 (< ATen GRAIN_SIZE = 32,768 and divisible
# by AVX2/AVX-512 vector widths) keeps every full chunk single-threaded and
# tail-free, matching single-thread execution bit-for-bit across thread counts
# in both forward and backward passes.
_CPU_POW_CHUNK = 16384


def _cpu_pow(base, exponent) -> torch.Tensor:
    if isinstance(base, torch.Tensor):
        if base.device.type != "cpu" or base.numel() <= _CPU_POW_CHUNK:
            return base.pow(exponent)
        return torch.cat([
            chunk.pow(exponent) for chunk in base.reshape(-1).split(_CPU_POW_CHUNK)
        ]).reshape(base.shape)
    if exponent.device.type != "cpu" or exponent.numel() <= _CPU_POW_CHUNK:
        return base ** exponent
    return torch.cat([
        base ** chunk for chunk in exponent.reshape(-1).split(_CPU_POW_CHUNK)
    ]).reshape(exponent.shape)


def _spread(pitch, center):
    # Each matrix entry transfers a source band's power to a target band.
    # The target index is the last dimension, the source index the penultimate.
    n = center.numel()
    bands = torch.arange(n, device=center.device)
    distance = bands.unsqueeze(0) - bands.unsqueeze(1)
    lower = 10 ** (-2.7 / 4)
    upper = 10 ** ((-2.4 - 23 / center) / 4) * _cpu_pow(pitch, 0.2 / 4)

    lower_sum = (1 - lower ** (1 + bands.to(center.dtype))) / (1 - lower)
    upper_sum = (1 - upper.pow(n - bands)) / (1 - upper)
    normalized = pitch / (lower_sum + upper_sum - 1)
    transfer = torch.where(distance > 0,
                           upper.unsqueeze(-1).pow(distance.clamp_min(0)),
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
