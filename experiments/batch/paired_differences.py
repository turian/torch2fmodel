"""Experimental first derivatives on lane zero. Run only inside a single-threaded probe."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch2fmodel import batch, excitation, power, temporal, waveform

from diagnose_tied_gradients import AbsoluteWithSign


def power_difference(x, y, delta, exponent):
    """Evaluate x**p - y**p given a separately computed x - y.

    We only use log1p when the base ratio lies in [1/2, 2]. Beyond that
    interval direct subtraction avoids log1p near -1. Lower triangular
    transfer entries can be zero and have zero power difference.
    """
    nearby = (y > 0) & (x <= 2 * y) & (y <= 2 * x)
    rel = torch.where(nearby, delta / torch.where(nearby, y, 1.), 0.)
    old = y.pow(exponent)
    return torch.where(nearby, old * torch.expm1(exponent * torch.log1p(rel)),
                       x.pow(exponent) - old)


def same_power(a, b):
    """Equality in real arithmetic for a symmetric Hann window and real samples."""
    rev = a.flip(-1)
    return ((a == b).all(-1) | (a == -b).all(-1) |
            (rev == b).all(-1) | (rev == -b).all(-1))


def grouped(power_bins, constants):
    """Apply the linear part of Basic grouping before its 1e-12 floor."""
    indices = constants.band_bins
    weighted = power_bins * constants.gain
    gathered = weighted.index_select(-1, indices.flatten()).unflatten(-1, indices.shape)
    return (gathered * constants.band_weights).cumsum(-1)[..., -1]


def pitch_pair(a, b, constants):
    window = power._calibrated_window(a.device)
    # |Fa|² − |Fb|² = Re(F(a+b) conj(F(a-b))).
    plus = torch.fft.rfft((a + b) * window)
    minus = torch.fft.rfft((a - b) * window)
    delta = grouped((plus * minus.conj()).real, constants)
    x = grouped(power._frame_power(a, window), constants)
    y = grouped(power._frame_power(b, window), constants)
    above = (x >= 1e-12) & (y >= 1e-12)
    x, y = x.clamp_min(1e-12), y.clamp_min(1e-12)
    return x + constants.internal_noise, y + constants.internal_noise, torch.where(above, delta, x - y)


def spread_difference(x, y, delta, constants):
    """Propagate paired differences through the two geometric spreading slopes."""
    upper = excitation._basic_upper_base(x.device)
    tables = excitation._spread_lower(x.size(-1), x.device)
    n = tables.remaining
    ux, uy = upper * x.pow(.05), upper * y.pow(.05)
    du = upper * power_difference(x, y, delta, .05)
    hx = (1 - ux.pow(n)) / (1 - ux)
    hy = (1 - uy.pow(n)) / (1 - uy)
    # For a ratio f/g, Δ(f/g) = (Δf − (f_old/g_old) Δg) / g_new.
    dh = (hy * du - power_difference(ux, uy, du, n)) / (1 - ux)
    sx, sy = tables.lower_sum + hx - 1, tables.lower_sum + hy - 1
    nx, ny = x / sx, y / sy
    dn = (delta - ny * dh) / sx

    d = tables.pos_distance
    tx = torch.where(tables.pos_mask, ux[..., None].pow(d), tables.lower_transfer)
    ty = torch.where(tables.pos_mask, uy[..., None].pow(d), tables.lower_transfer)
    dt = torch.where(tables.pos_mask, power_difference(ux[..., None], uy[..., None], du[..., None], d), 0.)
    qx, qy = nx[..., None] * tx, ny[..., None] * ty
    dq = dn[..., None] * tx + ny[..., None] * dt
    ax = qx.pow(.4).cumsum(-2)[..., -1, :]
    ay = qy.pow(.4).cumsum(-2)[..., -1, :]
    da = power_difference(qx, qy, dq, .4).cumsum(-2)[..., -1, :]
    return power_difference(ax, ay, da, 2.5) / constants.normalization


def windows(samples, first, count):
    start, length = 1024 * first, 1024 * (count + 1)
    tile = samples[0, :, start:start + length].detach().double()
    if tile.size(-1) < length:
        tile = torch.nn.functional.pad(tile, (0, length - tile.size(-1)))
    return tile.unfold(-1, 2048, 1024).transpose(0, 1)


def excitation_differences(reference, test):
    """Yield at most two adjacent pairs per tile, including the overlap across tiles."""
    constants = excitation._excitation_constants(test.device)
    frames = (test.size(-1) + 1023) // 1024
    for i in range(1, frames, 2):
        count = min(2, frames - i) + 1
        ref = windows(reference, i - 1, count)
        samples = windows(test, i - 1, count)
        a, b = samples[1:], samples[:-1]
        delta = spread_difference(*pitch_pair(a, b, constants), constants)
        reverse_ref = same_power(ref[1:], ref[:-1])
        reverse_test = same_power(a, b)
        delta = torch.where(reverse_test[..., None], 0., delta)
        yield from zip(delta.unbind(), reverse_ref.unbind(), reverse_test.unbind(), strict=True)


class Decisions:
    """Track lane zero from physical frame zero, including all preroll."""

    def __init__(self, reference, test, batched, skip):
        self.deltas = excitation_differences(reference, test)
        self.batched = batched
        self.skip = skip
        self.frame = 0
        self.gap = self.change = self.average = 0.

    def lane(self, x):
        return x[0] if self.batched else x

    def replace(self, original, chosen):
        if not self.batched:
            return chosen
        return torch.cat((chosen[None], original[1:]), dim=0)

    def advance(self, original, es, previous, retention):
        """Select the temporal maximum using its signed gap before rounding."""
        result = original(es, previous, retention)
        if not torch.is_grad_enabled():
            return result
        x = self.lane(es)
        if self.frame:
            self.delta, self.reverse_ref, self.reverse_test = next(self.deltas)
        else:
            self.delta = x.detach()
        self.gap = retention * (self.gap - self.delta)
        if self.skip == "temporal":
            return result
        native = self.lane(result.pattern)
        chosen = torch.where(self.gap < 0, x, torch.where(self.gap > 0, self.lane(result.filtered), native))
        # Keep the historical forward bits and route only the derivative.
        value = native.detach() + (chosen - chosen.detach())
        return temporal.TemporalSpread(self.replace(result.pattern, value), result.filtered)

    @torch.no_grad()
    def modulation_sign(self, ref_state, test_state, retention, forward):
        _, _, pattern, _, ref, test = forward
        r, t = self.lane(ref.compressed), self.lane(test.compressed)
        dr = torch.abs(r - self.lane(ref_state.compressed))
        dt = torch.abs(t - self.lane(test_state.compressed))
        if self.frame:
            dr = torch.where(self.reverse_ref[:, None], 0., dr)
            dt = torch.where(self.reverse_test[:, None], 0., dt)
        self.change = retention * self.change + (1 - retention) * (48000 / 1024) * (dt - dr)
        self.average = retention * self.average + (1 - retention) * (t - r)
        a, b, c = map(self.lane, (ref.average, test.average, ref.change))
        residual = .3 * (self.change * (.3 + a) - c * self.average) / ((.3 + a) * (.3 + b))
        # Compare after one rounding at the reference pattern's resolution.
        base = self.lane(pattern)
        return ((base + residual) - base).sign()

    def modulation(self, original, *args):
        with torch.no_grad():
            sign = self.modulation_sign(*args[2:5], original(*args))
        sites = []
        native_abs = torch.Tensor.abs

        def absolute(x):
            site = ("reference", "envelope", "modulation")[len(sites)]
            sites.append(site)
            if (site == "reference") == torch.is_grad_enabled() or self.lane(x).shape != sign.shape:
                raise ValueError("Modulation absolute-value site changed")
            if site == "reference" or site == self.skip:
                return native_abs(x)
            slope = self.delta.sign() if site == "envelope" else sign
            return AbsoluteWithSign.apply(x, self.replace(x.detach().sign(), slope))

        with patch.object(torch.Tensor, "abs", absolute):
            out = original(*args)
        if len(sites) != 3:
            raise ValueError("Modulation absolute-value call sequence changed")
        self.frame += 1
        return out


@contextmanager
def adjusted(reference, test, *, batched, skip=None):
    """Temporary local intervention on the active, longest first lane. No global installation."""
    if skip not in (None, "temporal", "envelope", "modulation"):
        raise ValueError("Unknown intervention")
    choices = Decisions(reference, test, batched, skip)
    time_provider = batch if batched else temporal
    mod_provider = batch if batched else waveform
    mod_name = "_modulation" if batched else "_modulation_detached"
    advance = time_provider._temporal_spread
    modulation = getattr(mod_provider, mod_name)
    with patch.object(time_provider, "_temporal_spread", lambda *x: choices.advance(advance, *x)), \
         patch.object(mod_provider, mod_name, lambda *x: choices.modulation(modulation, *x)):
        yield choices
