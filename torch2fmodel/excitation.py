"""Critical-band processing for the 48 kHz McGill Basic FFT ear model."""
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ


class Excitation(NamedTuple):
    weighted_power: torch.Tensor
    band_power: torch.Tensor
    pitch_pattern: torch.Tensor
    unsmeared: torch.Tensor


def _spread(pitch, center):
    # Each matrix entry transfers a source band's power to a target band.
    # The target index is the last dimension, the source index the penultimate.
    n = center.numel()
    bands = torch.arange(n, device=center.device)
    distance = bands.unsqueeze(0) - bands.unsqueeze(1)
    lower = 10 ** (-2.7 / 4)
    upper = 10 ** ((-2.4 - 23 / center) / 4) * pitch.pow(0.2 / 4)

    lower_sum = (1 - lower ** (1 + bands.to(center.dtype))) / (1 - lower)
    upper_sum = (1 - upper.pow(n - bands)) / (1 - upper)
    normalized = pitch / (lower_sum + upper_sum - 1)
    transfer = torch.where(distance > 0,
                           upper.unsqueeze(-1).pow(distance.clamp_min(0)),
                           lower ** (-distance).clamp_min(0).to(center.dtype))
    return (normalized.unsqueeze(-1) * transfer).pow(0.4).sum(dim=-2).pow(1 / 0.4)


def _overlap_weights(hz, low, high):
    # Partial edge bins contribute by the fraction of their width in the band.
    bin_width = 48000 / 2048
    overlap = (torch.minimum(high[:, None], hz + bin_width / 2)
               - torch.maximum(low[:, None], hz - bin_width / 2)).clamp_min(0)
    return (overlap / bin_width).T


def _group_power(weighted, hz, low, high):
    return _apply_grouping(weighted, _overlap_weights(hz, low, high))


def _apply_grouping(weighted, overlap):
    return (weighted @ overlap).clamp_min(1e-12)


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
    overlap: torch.Tensor
    internal_noise: torch.Tensor
    normalization: torch.Tensor


def _excitation_constants(device):
    hz = torch.arange(1025, dtype=torch.float64, device=device) * (48000 / 2048)
    khz = hz / 1000
    gain_db = -2.184 * khz.pow(-0.8) + 6.5 * torch.exp(-0.6 * (khz - 3.3).square()) - 0.001 * khz.pow(3.6)
    low, center, high = hz.new_tensor(BANDS_HZ).unbind(dim=-1)
    return _ExcitationConstants(center, 10 ** (gain_db / 10), _overlap_weights(hz, low, high),
                                _internal_noise(center), _spread(torch.ones_like(center), center))


def _excitation(power, constants):
    weighted = power * constants.gain
    grouped = _apply_grouping(weighted, constants.overlap)
    pitch = grouped + constants.internal_noise
    unsmeared = _spread(pitch, constants.center) / constants.normalization
    return Excitation(weighted, grouped, pitch, unsmeared)
