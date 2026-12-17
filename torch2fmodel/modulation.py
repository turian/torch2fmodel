"""Stateful McGill Basic modulation on one 48 kHz frame of unsmeared excitation."""
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ
from .excitation import _cpu_pow, _internal_noise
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


class _SafePow03(torch.autograd.Function):
    """Evaluate es.pow(0.3) with its original layout while returning zero gradient at es == 0."""

    generate_vmap_rule = True

    @staticmethod
    def forward(es: torch.Tensor) -> torch.Tensor:
        return _cpu_pow(es, 0.3)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (es,) = inputs
        ctx.save_for_backward(es, output)
        ctx.save_for_forward(es, output)

    @staticmethod
    def jvp(ctx, des):
        es, out = ctx.saved_for_forward
        if des is None:
            return torch.zeros_like(out)
        positive = es > 0
        safe_es = torch.where(positive, es, 1.0)
        return torch.where(positive, (0.3 * out / safe_es) * des, 0.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        es, out = ctx.saved_tensors
        positive = es > 0
        safe_es = torch.where(positive, es, 1.0)
        return torch.where(positive, grad_out * (0.3 * out / safe_es), 0.0)


def _modulation_stream(es: torch.Tensor, previous: ModulationState,
                       retention: torch.Tensor) -> tuple[torch.Tensor, ModulationState]:
    frames_per_second = 48000 / 1024
    update = 1 - retention
    compressed = _SafePow03.apply(es)
    difference = (compressed - previous.compressed).abs()
    change = retention * previous.change + (update * frames_per_second) * difference
    average = retention * previous.average + update * compressed
    pattern = change / (1 + average / 0.3)
    return pattern, ModulationState(compressed, change, average)


def _modulation_detached(ref_es: torch.Tensor, test_es: torch.Tensor,
                         ref_state: ModulationState, test_state: ModulationState,
                         retention: torch.Tensor, noise_weight: torch.Tensor):
    with torch.no_grad():
        ref_pattern, next_ref = _modulation_stream(ref_es, ref_state, retention)
        ref_average = next_ref.average
        relative_level = ref_average / (ref_average + noise_weight)
        weight = relative_level.cumsum(-1)[..., -1]
    test_pattern, next_test = _modulation_stream(test_es, test_state, retention)
    diff = (test_pattern - ref_pattern).abs() / (1 + ref_pattern)
    modulation = (100 / 109) * diff.cumsum(-1)[..., -1]
    return modulation, weight, ref_pattern, test_pattern, next_ref, next_test


def _modulation(es, previous, retention, noise_weight):
    pattern, state = _modulation_stream(es, previous, retention)
    ref, test = pattern.unbind(0)
    diff = (test - ref).abs() / (1 + ref)
    modulation = (100 / 109) * diff.cumsum(-1)[..., -1]
    ref_average = state.average[0]
    relative_level = ref_average / (ref_average + noise_weight)
    weight = relative_level.cumsum(-1)[..., -1]
    return ModulationFrame(modulation, weight, pattern, state)
