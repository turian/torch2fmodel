"""Temporal spreading for one McGill Basic FFT ear-model frame."""
from typing import NamedTuple

import torch


class TemporalSpread(NamedTuple):
    pattern: torch.Tensor
    filtered: torch.Tensor


def temporal_spread(excitation: torch.Tensor, previous: torch.Tensor,
                    retention: torch.Tensor) -> TemporalSpread:
    """Update Ef and emit Ehs from supplied unsmeared excitation Es.

    Excitation and previous state have matching shapes ending in frequency
    bands. Retention supplies the original per-band coefficient a. For a
    sequence, initialize previous to zero and feed each filtered output back.
    """
    for value in (excitation, previous, retention):
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float64:
            raise TypeError("Temporal spreading requires float64 tensors")
        if value.device.type != "cpu":
            raise ValueError("Temporal spreading requires CPU tensors")
    if (excitation.ndim == 0 or previous.shape != excitation.shape
            or retention.shape != excitation.shape[-1:]):
        raise ValueError("Use matching excitation/state shapes and one retention per band")
    filtered = retention * previous + (1.0 - retention) * excitation
    return TemporalSpread(torch.maximum(filtered, excitation), filtered)
