"""Temporal spreading for one McGill Basic FFT ear-model frame."""
from contextlib import nullcontext
from functools import lru_cache
import math
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ


class TemporalSpread(NamedTuple):
    pattern: torch.Tensor
    filtered: torch.Tensor


def _normalize_device(device) -> torch.device:
    target = torch.get_default_device() if device is None else torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    if target.type == "cpu" and target.index is not None:
        return torch.device("cpu")
    return target


def _mcgill_retention_eval(center_hz: torch.Tensor, tau_100: float) -> torch.Tensor:
    tau = 0.008 + (100 / center_hz) * (tau_100 - 0.008)
    if not (torch.isfinite(tau) & (tau > 0)).all():
        raise ValueError("Band time constant tau must be finite and positive")
    retention = torch.exp(-1 / ((48000 / 1024) * tau))
    if not ((retention >= 0) & (retention < 1)).all():
        raise ValueError("Retention must be in [0, 1)")
    return retention


@lru_cache(maxsize=8)
def _basic_retention_cpu(tau_100: float) -> torch.Tensor:
    exit_inference = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with exit_inference, torch.no_grad(), torch.amp.autocast(device_type="cpu", enabled=False):
        center = torch.tensor(BANDS_HZ, dtype=torch.float64, device="cpu")[:, 1]
        return _mcgill_retention_eval(center, tau_100)


@lru_cache(maxsize=32)
def _basic_retention_cuda(tau_100: float, device: torch.device) -> torch.Tensor:
    exit_inference = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with exit_inference, torch.no_grad(), torch.cuda.device(device):
        stream = torch.cuda.default_stream(device)
        with torch.cuda.stream(stream):
            retention = _basic_retention_cpu(tau_100).to(device=device)
        stream.synchronize()
        return retention


def _basic_retention(tau_100: float, device) -> torch.Tensor:
    target = _normalize_device(device)
    key = float(tau_100)
    if target.type == "cpu":
        return _basic_retention_cpu(key)
    if target.type == "cuda":
        with torch.cuda.device(target):
            if not torch.cuda.is_current_stream_capturing():
                return _basic_retention_cuda(key, target)
            return _basic_retention_cpu(key).to(device=target)
    return _basic_retention_cpu(key).to(device=target)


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
    if (
        center_hz.device.type == "cuda"
        and not center_hz.requires_grad
        and torch.autograd.forward_ad.unpack_dual(center_hz).tangent is None
        and not torch._C._functorch.is_functorch_wrapped_tensor(center_hz)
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
    pattern = torch.where(retention == 0, zero_ret_pattern, torch.maximum(filtered, excitation))
    return TemporalSpread(pattern, filtered)
