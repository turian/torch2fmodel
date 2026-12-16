"""Stateful McGill Basic modulation on one 48 kHz frame of unsmeared excitation."""
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ._basic_bands import BANDS_HZ
from .excitation import _internal_noise
from .temporal import mcgill_retention


class ModulationState(NamedTuple):
    compressed: torch.Tensor  # Previous Es^0.3 (Ese)
    change: torch.Tensor      # Smoothed magnitude of the change per second (DE)
    average: torch.Tensor     # Smoothed Es^0.3 (Eavg)


class ModulationFrame(NamedTuple):
    modulation: torch.Tensor  # Mt1B, one value per audio channel
    weight: torch.Tensor      # Wt, one value per audio channel
    pattern: torch.Tensor     # M, one value per stream, channel and band
    state: ModulationState


def _check_field(value: torch.Tensor, shape: torch.Size) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float64:
        raise TypeError("Modulation requires float64 tensors")
    if value.device.type != "cpu" or value.shape != shape:
        raise ValueError("Modulation fields must share the input's CPU shape")
    if not (torch.isfinite(value) & (value >= 0)).all():
        raise ValueError("Modulation fields must be finite and nonnegative")


def mcgill_modulation(es: torch.Tensor, previous: ModulationState | None = None) -> ModulationFrame:
    """Advance both streams on one frame, including preroll.

    es is unsmeared excitation of shape [reference/test, channel, 109 bands],
    in CPU float64 with one or two channels. Omit previous on the first
    processed frame. Carry the returned state on successive calls. Stack each
    retained frame's modulation and weight along the last axis for
    avg_mod_diff_1b; that reducer applies the 24-frame averaging delay.

    Raises TypeError if es or any previous ModulationState field is not a
    float64 tensor or if previous is neither None nor a ModulationState.
    Raises ValueError on mismatched shape or device, negative or non-finite
    inputs, or intermediates (including state.average / 0.3) that overflow
    float64.
    """
    if not isinstance(es, torch.Tensor):
        raise TypeError("es must be a tensor")
    if es.ndim != 3 or es.shape[0] != 2 or es.shape[1] not in (1, 2) or es.shape[2] != 109:
        raise ValueError("Expected [reference/test, one or two channels, 109 bands]")
    _check_field(es, es.shape)
    if previous is None:
        zero = torch.zeros_like(es)
        previous = ModulationState(zero, zero, zero)
    else:
        if not isinstance(previous, ModulationState):
            raise TypeError("previous must be a ModulationState from the same stream layout")
        for field in previous:
            _check_field(field, es.shape)

    center = es.new_tensor(BANDS_HZ)[:, 1]
    retention = mcgill_retention(center, 0.050)
    frame = _modulation(es, previous, retention, 100 * _internal_noise(center).pow(0.3))
    with torch.no_grad():
        finite = (
            torch.isfinite(frame.modulation).all()
            and torch.isfinite(frame.weight).all()
            and torch.isfinite(frame.pattern).all()
            and torch.isfinite(frame.state.compressed).all()
            and torch.isfinite(frame.state.change).all()
            and torch.isfinite(frame.state.average).all()
            and torch.isfinite(frame.state.average / 0.3).all()
        )
    if not finite:
        raise ValueError("Modulation intermediates exceed the float64 range")
    return frame


def _modulation(es, previous, retention, noise_weight):
    frames_per_second = 48000 / 1024
    update = 1 - retention
    positive = es > 0
    safe_es = torch.where(positive, es, 1.0)
    # Pad the trailing band axis to a 16-double multiple inside a wider
    # non-contiguous stride so every [stream, batch, channel] row executes
    # pure SIMD pow(0.3) with no scalar tail and cannot coalesce across
    # stream, batch, channel, or thread boundaries.
    bands = safe_es.size(-1)
    aligned = ((bands + 15) // 16) * 16
    row_aligned_es = F.pad(safe_es, (0, aligned - bands + 16), value=1.0)[..., :aligned]
    compressed = torch.where(positive, row_aligned_es.pow(0.3)[..., :bands], 0.0)
    difference = (compressed - previous.compressed).abs()
    change = retention * previous.change + (update * frames_per_second) * difference
    average = retention * previous.average + update * compressed
    pattern = change / (1 + average / 0.3)

    ref, test = pattern.unbind(0)
    diff = (test - ref).abs() / (1 + ref)
    modulation = (100 / 109) * diff.cumsum(-1)[..., -1]
    ref_average = average[0]
    relative_level = ref_average / (ref_average + noise_weight)
    weight = relative_level.cumsum(-1)[..., -1]
    return ModulationFrame(modulation, weight, pattern, ModulationState(compressed, change, average))
