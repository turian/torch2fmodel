"""Temporal spreading for one McGill Basic FFT ear-model frame."""
import math
from typing import NamedTuple

import torch


class TemporalSpread(NamedTuple):
    pattern: torch.Tensor
    filtered: torch.Tensor


def mcgill_retention(center_hz: torch.Tensor, tau_100: float) -> torch.Tensor:
    """Retention per Basic band for a time constant of tau_100 seconds at 100 Hz.

    Raises TypeError if center_hz is not a float64 tensor or tau_100 is not a
    non-boolean real number. Raises ValueError if center_hz is not on CPU or
    CUDA, if center_hz, tau_100, or the derived band time constant tau is not
    finite and positive, or if any resulting retention leaves [0, 1).
    """
    if not isinstance(center_hz, torch.Tensor) or center_hz.dtype != torch.float64:
        raise TypeError("center_hz must be a float64 tensor")
    if center_hz.device.type not in ("cpu", "cuda"):
        raise ValueError("center_hz must be on CPU or CUDA")
    if not (torch.isfinite(center_hz) & (center_hz > 0)).all():
        raise ValueError("center_hz must be finite and positive")
    if isinstance(tau_100, bool) or not isinstance(tau_100, (int, float)):
        raise TypeError("tau_100 must be a real number")
    if not math.isfinite(tau_100) or tau_100 <= 0:
        raise ValueError("tau_100 must be finite and positive")
    tau = 0.008 + (100 / center_hz) * (tau_100 - 0.008)
    if not (torch.isfinite(tau) & (tau > 0)).all():
        raise ValueError("Band time constant tau must be finite and positive")
    retention = torch.exp(-1 / ((48000 / 1024) * tau))
    if not ((retention >= 0) & (retention < 1)).all():
        raise ValueError("Retention must be in [0, 1)")
    return retention


def temporal_spread(excitation: torch.Tensor, previous: torch.Tensor,
                    retention: torch.Tensor) -> TemporalSpread:
    """Update Ef and emit Ehs from supplied unsmeared excitation Es.

    Excitation and previous state have matching shapes ending in frequency
    bands. Retention supplies the original per-band coefficient a. For a
    sequence, initialize previous to zero and feed each filtered output back.
    Excitation and state must be finite and nonnegative and retention in [0,1).
    """
    for value in (excitation, previous, retention):
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.is_nested or value.dtype != torch.float64):
            raise TypeError("Temporal spreading requires dense float64 tensors")
        if value.device.type != "cpu":
            raise ValueError("Temporal spreading requires CPU tensors")
    if (excitation.ndim == 0 or previous.shape != excitation.shape
            or retention.shape != excitation.shape[-1:]):
        raise ValueError("Use matching excitation/state shapes and one retention per band")
    for value in (excitation, previous):
        if not (torch.isfinite(value) & (value >= 0)).all():
            raise ValueError("Excitation and previous state must be finite and nonnegative")
    if not ((retention >= 0) & (retention < 1)).all():
        raise ValueError("Retention must be in [0, 1)")
    return _temporal_spread(excitation, previous, retention)


def _temporal_spread(excitation, previous, retention):
    filtered = retention * previous + (1.0 - retention) * excitation
    zero_ret_pattern = torch.where(previous > excitation, filtered, excitation)
    pattern = torch.where(retention == 0, zero_ret_pattern, torch.maximum(filtered, excitation))
    return TemporalSpread(pattern, filtered)
