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
    Excitation and state must be finite and nonnegative and retention in [0,1).
    """
    for value in (excitation, previous, retention):
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float64:
            raise TypeError("Temporal spreading requires float64 tensors")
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
    filtered = retention * previous + (1.0 - retention) * excitation
    return TemporalSpread(torch.maximum(filtered, excitation), filtered)
