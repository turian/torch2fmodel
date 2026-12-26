"""Temporal spreading for one McGill Basic FFT ear-model frame."""
from functools import lru_cache
import math
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ
from .reducers import _building_table, _exit_inference, _CudaTableCache, _cuda_device_guard, _is_functorch_wrapped, _normalize_device, _uncached_under_transforms


# We treat two values as tied when they differ by less than this fraction of their size.
# Rounding alone then decides which is larger, so CPUs and GPUs can disagree about it.
_TIED = 2.0 ** -40


def _tied_abs(difference: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return difference.abs(), with a zero derivative where the two terms are tied."""
    magnitude = difference.abs()
    return torch.where(magnitude > _TIED * scale, magnitude, magnitude.detach())


def _tied_maximum(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Return torch.maximum(a, b) for a, b >= 0, with half the derivative each where they are tied.

    PyTorch does the same where they are equal. Values are tied within a fraction of scale,
    or of the maximum by default. The maximum of two nonnegative values is at most twice
    their mean, so subtracting the mean and adding it again returns the exact maximum.
    """
    larger = torch.maximum(a, b)
    scale = larger if scale is None else scale
    mean = 0.5 * a + 0.5 * b
    return torch.where((a - b).abs() > _TIED * scale, larger, mean + (larger - mean).detach())


class TemporalSpread(NamedTuple):
    pattern: torch.Tensor
    filtered: torch.Tensor


def _mcgill_retention_eval(center_hz: torch.Tensor, tau_100: float) -> torch.Tensor:
    tau = 0.008 + (100 / center_hz) * (tau_100 - 0.008)
    if not (torch.isfinite(tau) & (tau > 0)).all():
        raise ValueError("Band time constant tau must be finite and positive")
    retention = torch.exp(-1 / ((48000 / 1024) * tau))
    if not ((retention >= 0) & (retention < 1)).all():
        raise ValueError("Retention must be in [0, 1)")
    return retention


@_uncached_under_transforms
@lru_cache(maxsize=8)
def _basic_retention_cpu(tau_100: float) -> torch.Tensor:
    with _exit_inference(), _building_table():
        center = torch.tensor(BANDS_HZ, dtype=torch.float64, device="cpu")[:, 1]
        return _mcgill_retention_eval(center, tau_100)


_basic_retention_cuda = _CudaTableCache(_basic_retention_cpu, maxsize=32)


def _basic_retention(tau_100: float, device) -> torch.Tensor:
    target = _normalize_device(device)
    key = float(tau_100)
    if target.type == "cpu":
        return _basic_retention_cpu(key)
    if target.type == "cuda":
        return _basic_retention_cuda(key, target)
    return _basic_retention_cpu(key).to(device=target)


def mcgill_retention(center_hz: torch.Tensor, tau_100: float) -> torch.Tensor:
    """Retention per Basic band for a time constant of tau_100 seconds at 100 Hz.

    Raises TypeError if center_hz is not a float64 tensor or tau_100 is not a
    non-boolean real number. Raises ValueError if center_hz is not on CPU or
    CUDA, if center_hz, tau_100, or the derived band time constant tau is not
    finite and positive, or if any resulting retention leaves [0, 1).

    A CUDA center_hz that carries no derivative (no requires_grad, forward-mode
    tangent or torch.func wrapper) is evaluated on the CPU and the result is
    copied back to its device. Both transfers synchronize with the GPU.
    """
    if not isinstance(center_hz, torch.Tensor) or center_hz.dtype != torch.float64:
        raise TypeError("center_hz must be a float64 tensor")
    if center_hz.device.type not in ("cpu", "cuda"):
        raise ValueError("center_hz must be on CPU or CUDA")
    if isinstance(tau_100, bool) or not isinstance(tau_100, (int, float)):
        raise TypeError("tau_100 must be a real number")
    if not math.isfinite(tau_100) or tau_100 <= 0:
        raise ValueError("tau_100 must be finite and positive")
    with _cuda_device_guard(center_hz.device):
        if not (torch.isfinite(center_hz) & (center_hz > 0)).all():
            raise ValueError("center_hz must be finite and positive")
        if (
            center_hz.device.type == "cuda"
            and not center_hz.requires_grad
            and torch.autograd.forward_ad.unpack_dual(center_hz).tangent is None
            and not _is_functorch_wrapped(center_hz)
        ):
            with torch.amp.autocast(device_type="cpu", enabled=False):
                retention = _mcgill_retention_eval(center_hz.detach().cpu(), tau_100)
            return retention.to(device=center_hz.device)
        return _mcgill_retention_eval(center_hz, tau_100)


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
    pattern = torch.where(retention == 0, zero_ret_pattern, _tied_maximum(filtered, excitation))
    return TemporalSpread(pattern, filtered)
