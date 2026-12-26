"""Stateful McGill Basic modulation on one 48 kHz frame of unsmeared excitation."""
from typing import NamedTuple

import torch

from ._basic_bands import BANDS_HZ
from ._compile import _compiler_disable
from .excitation import _cpu_pow, _internal_noise
from .reducers import (
    _apply,
    _cuda_device_guard,
    _keep_outer_forward_mode,
    _primals,
    _scale_pow2,
    _scale_pow2_safe,
)
from .temporal import _tied_abs, mcgill_retention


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


def _safe_pow03_d2_term(
    a: torch.Tensor, b: torch.Tensor, es: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Evaluate -0.21 * a * b * es^(-1.7) on es > 0 without intermediate overflow/underflow."""
    positive = es > 0
    safe_es = torch.where(positive, es, 1.0)
    d1 = 0.3 * out / safe_es
    with torch.no_grad():
        _, ea = torch.frexp(a)
        _, eb = torch.frexp(b)
        _, ed1 = torch.frexp(d1)
        _, ees = torch.frexp(safe_es)
    a_u = _scale_pow2(a, -ea)
    b_u = _scale_pow2(b, -eb)
    d1_u = _scale_pow2(d1, -ed1)
    es_u = _scale_pow2(safe_es, -ees)
    mantissa = (-0.7) * (a_u * b_u) * (d1_u / es_u)
    exponent = ea + eb + ed1 - ees
    term = _scale_pow2_safe(mantissa, exponent)
    # Normalize -0.0 from zero a or b to +0.0 while preserving signed inf and nan,
    # and short-circuit when both factors are zero and the scale would overflow, so that
    # functional.hvp avoids (+inf)*0=NaN. Otherwise a zero product keeps its derivatives.
    return torch.where(positive & ((a != 0) | (b != 0) | (exponent < 1000)), term + 0.0, 0.0)


def _with_graph(es: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Return out = es^0.3 unchanged, but differentiable by es."""
    fresh = _apply(_SafePow03, es)
    return out + (fresh - fresh.detach())


class _SafePow03Backward(torch.autograd.Function):
    """Differentiable first derivative of _SafePow03: scale * (0.3 * es^(-0.7)) on es > 0.

    We pass out detached and return no gradient for it. Each rule below reattaches it to es.
    """

    @staticmethod
    def forward(scale: torch.Tensor, es: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        with _cuda_device_guard(es.device):
            positive = es > 0
            safe_es = torch.where(positive, es, 1.0)
            return torch.where(positive, scale * (0.3 * out / safe_es), 0.0)

    @staticmethod
    def setup_context(ctx, inputs, output):
        scale, es, out = inputs
        ctx.save_for_backward(scale, es, out)
        ctx.save_for_forward(scale, es, out)

    @staticmethod
    def vmap(info, in_dims, scale, es, out):
        def _align(t, d):
            return t.unsqueeze(0) if d is None else t.movedim(d, 0)

        s, e, o = torch.broadcast_tensors(
            _align(scale, in_dims[0]),
            _align(es, in_dims[1]),
            _align(out, in_dims[2]),
        )
        return _SafePow03Backward.apply(s, e, o), 0

    @staticmethod
    def jvp(ctx, dscale, des, dout):
        scale, es, out = ctx.saved_for_forward
        with _cuda_device_guard(es.device), _keep_outer_forward_mode():
            scale, es, out = _primals(scale, es, out)
            out = _with_graph(es, out)
            positive = es > 0
            safe_es = torch.where(positive, es, 1.0)
            tangent = None
            if dscale is not None:
                tangent = torch.where(positive, dscale * (0.3 * out / safe_es), 0.0)
            if des is not None:
                es_term = _safe_pow03_d2_term(scale, des, es, out)
                tangent = es_term if tangent is None else tangent + es_term
            return torch.zeros_like(out) if tangent is None else tangent

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad_out: torch.Tensor):
        scale, es, out = ctx.saved_tensors
        with _cuda_device_guard(es.device):
            out = _with_graph(es, out)
            positive = es > 0
            safe_es = torch.where(positive, es, 1.0)
            grad_scale = (
                torch.where(positive, grad_out * (0.3 * out / safe_es), 0.0)
                if ctx.needs_input_grad[0]
                else None
            )
            grad_es = (
                _safe_pow03_d2_term(scale, grad_out, es, out)
                if ctx.needs_input_grad[1]
                else None
            )
            return grad_scale, grad_es, None


class _SafePow03(torch.autograd.Function):
    """Evaluate es.pow(0.3) with its original layout while returning zero gradient at es == 0."""

    generate_vmap_rule = True

    @staticmethod
    def forward(es: torch.Tensor) -> torch.Tensor:
        with _cuda_device_guard(es.device):
            return _cpu_pow(es, 0.3)

    @staticmethod
    def setup_context(ctx, inputs, output):
        (es,) = inputs
        ctx.save_for_backward(es, output)
        ctx.save_for_forward(es, output)

    @staticmethod
    def jvp(ctx, des):
        es, out = ctx.saved_for_forward
        with _cuda_device_guard(es.device):
            if des is None:
                return torch.zeros_like(out)
            return _apply(_SafePow03Backward, des, es, out.detach())

    @staticmethod
    @_compiler_disable
    def backward(ctx, grad_out: torch.Tensor):
        es, out = ctx.saved_tensors
        with _cuda_device_guard(es.device):
            return _apply(_SafePow03Backward, grad_out, es, out.detach())


def _pattern_difference(test: torch.Tensor, ref: torch.Tensor, test_average: torch.Tensor,
                        ref_average: torch.Tensor) -> torch.Tensor:
    # A pattern is a change per second over 1 + average / 0.3. Rounding moves that change by a
    # fraction of the average times the frame rate, even where the pattern is almost zero.
    average = torch.maximum(test_average.detach(), ref_average.detach())
    return _tied_abs(test - ref, (48000 / 1024) * average / (1 + average / 0.3)) / (1 + ref)


def _modulation_stream(es: torch.Tensor, previous: ModulationState,
                       retention: torch.Tensor) -> tuple[torch.Tensor, ModulationState]:
    frames_per_second = 48000 / 1024
    update = 1 - retention
    compressed = _SafePow03.apply(es)
    difference = _tied_abs(compressed - previous.compressed, torch.maximum(compressed, previous.compressed))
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
    diff = _pattern_difference(test_pattern, ref_pattern, next_test.average, next_ref.average)
    modulation = (100 / 109) * diff.cumsum(-1)[..., -1]
    return modulation, weight, ref_pattern, test_pattern, next_ref, next_test


def _modulation(es, previous, retention, noise_weight):
    pattern, state = _modulation_stream(es, previous, retention)
    ref, test = pattern.unbind(0)
    diff = _pattern_difference(test, ref, state.average[1], state.average[0])
    modulation = (100 / 109) * diff.cumsum(-1)[..., -1]
    ref_average = state.average[0]
    relative_level = ref_average / (ref_average + noise_weight)
    weight = relative_level.cumsum(-1)[..., -1]
    return ModulationFrame(modulation, weight, pattern, state)
