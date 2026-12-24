"""Bound the binary64 error of the quantities behind each |.| and max, from operation counts.

Two compared values can only be ordered wrongly if their exact and computed
gaps together are no larger than the sum of their errors. We propagate absolute
worst-case errors through the stages. No bound is fitted to an observed gap.
"""

import torch

import hp
from torch2fmodel.excitation import _excitation_constants
from torch2fmodel.power import _calibrated_window
from torch2fmodel.temporal import _basic_retention

U = 2.0**-53
# Higham, Accuracy and Stability of Numerical Algorithms, Theorem 24.2: a radix-2 FFT of length n has
# relative 2-norm error at most log2(n) * (mu + gamma_4 * (sqrt(2) + mu)), with twiddle error mu = U.
# One more U covers the window product. We apply this bound to Torch's FFT library as well.
FFT = 11 * (1 + 4 * 2**0.5) * U + U
# Spreading, in units of U, per term: S 60, division 1, u**d at 4 per factor and 1 for pow 433, product 1,
# and the rounded exponent 0.05 at d <= 108 and log pitch <= 24, 82. Then power 0.4 with its rounded exponent, 35.
# Next 108 additions, power 2.5, and the division by the normalization.
SPREAD = (2.5 * (0.4 * (60 + 1 + 433 + 1 + 82) + 35 + 108) + 2) * U


def table(values):
    return torch.tensor([float(v) for v in values], dtype=torch.float64)


def off(used, exact):
    """Absolute error of the package's rounded constants."""
    return torch.tensor([abs(float(hp.M(a) - b)) for a, b in zip(used.tolist(), exact)], dtype=torch.float64)


constants = _excitation_constants("cpu")
WINDOW, WINDOW_OFF = table(hp.WINDOW), off(_calibrated_window("cpu"), hp.WINDOW).norm()
GROUP, GROUP_OFF = torch.zeros(2, 109, 1025, dtype=torch.float64)
for band, row in enumerate(hp.GROUPS):
    used = torch.zeros(1025, dtype=torch.float64).index_add(0, constants.band_bins[band], constants.band_weights[band])
    for k, weight in row:
        GROUP[band, k] = float(weight * hp.GAIN[k])
        GROUP_OFF[band, k] = abs(float(hp.M(used[k].item()) * hp.M(constants.gain[k].item()) - weight * hp.GAIN[k]))
NOISE, NOISE_OFF = table(hp.NOISE), off(constants.internal_noise, hp.NOISE)
NORM = table(hp.NORM)
NORM_OFF = off(constants.normalization, hp.NORM) / NORM
UPPER, LOWER_SUM = table(hp.UB), table(hp.LOWS)
DISTANCE = torch.arange(109)[None] - torch.arange(109)[:, None]  # [source, target]
LEFT = 109 - torch.arange(109)


def excitation_error(x, stop):
    """Return the excitation of [channel, sample] audio and its error bound, as [channel, frame, band]."""
    frames = torch.nn.functional.pad(x, (0, 4096)).unfold(-1, 2048, 1024)[:, :stop]
    spectrum = torch.fft.rfft(frames * WINDOW)
    size = spectrum.abs()
    # Each bin's error is at most the 2-norm error over all bins. The full spectrum has sqrt(2048) times the norm.
    wrong = 2048**0.5 * FFT * (frames * WINDOW).norm(dim=-1, keepdim=True)
    wrong = wrong + WINDOW_OFF * frames.norm(dim=-1, keepdim=True)
    power = size.square()
    power_off = 2 * size * wrong + wrong.square() + 3 * U * power
    steps = constants.band_weights.size(1) + 2
    group = power @ GROUP.T
    group_off = power_off @ GROUP.T + power @ GROUP_OFF.T + steps * U * group
    pitch = group.clamp_min(1e-12) + NOISE
    relative = (group_off + NOISE_OFF) / pitch + 2 * U
    slope = UPPER * pitch**0.05
    share = pitch / (LOWER_SUM + (1 - slope**LEFT) / (1 - slope) - 1)
    fall = torch.where(DISTANCE > 0, slope[..., None] ** DISTANCE.clamp_min(0), 10 ** (0.675 * DISTANCE.clamp_max(0)))
    terms = (share[..., None] * fall) ** 0.4
    total = terms.sum(-2)
    # A term moves by at most 0.4 * (1 + 0.05 d) per unit relative change of its source, and the sum has power 2.5.
    moved = (terms * relative[..., None] * (1 + 0.05 * DISTANCE.clamp_min(0))).sum(-2) / total
    es = total**2.5 / NORM
    return es, es * (moved + SPREAD + NORM_OFF)


def stream_error(x, stop):
    """Bound the errors of compressed excitation, modulation pattern, and filtered and instantaneous excitation."""
    es, es_off = excitation_error(x, stop)
    c = es**0.3
    c_off = c * (0.3 * es_off / es + 2 * U + 1.2e-17 * es.log().abs())
    slow, fast = table(hp.RM), table(hp.RT)
    slow_off, fast_off = off(_basic_retention(0.050, "cpu"), hp.RM), off(_basic_retention(0.030, "cpu"), hp.RT)
    zero = torch.zeros_like(c[:, 0])
    last = last_off = change = change_off = average = average_off = filtered = filtered_off = zero
    out = {"change": [], "pattern": [], "carry": []}
    for i in range(stop):
        gap = (c[:, i] - last).abs()
        next_change = slow * change + (1 - slow) * 46.875 * gap
        change_off = (
            slow * change_off
            + (1 - slow) * 46.875 * (c_off[:, i] + last_off)
            + slow_off * (change + 46.875 * gap)
            + 6 * U * next_change
        )
        next_average = slow * average + (1 - slow) * c[:, i]
        average_off = (
            slow * average_off + (1 - slow) * c_off[:, i] + slow_off * (average + c[:, i]) + 4 * U * next_average
        )
        size = 1 + next_average / 0.3
        pattern = next_change / size
        next_filtered = fast * filtered + (1 - fast) * es[:, i]
        filtered_off = (
            fast * filtered_off + (1 - fast) * es_off[:, i] + fast_off * (filtered + es[:, i]) + 4 * U * next_filtered
        )
        out["change"].append(c_off[:, i] + last_off + U * gap)
        out["pattern"].append(change_off / size + pattern / size * average_off / 0.3 + 4 * U * pattern)
        out["carry"].append(filtered_off + es_off[:, i])
        last, last_off, change, average, filtered = c[:, i], c_off[:, i], next_change, next_average, next_filtered
    return {k: torch.stack(v, 1) for k, v in out.items()}


def dot_error(samples):
    """Bound the error of a computed grad . v, relative to the sum of its absolute terms.

    Each of the n products rounds once and passes through at most n - 1 additions. Two more
    roundings cover the exact slope. Errors in the gradient itself get no allowance.
    """
    return (samples + 2) * U


def limits(ref, test, stop):
    """Return the largest wrongly ordered gap for each comparison, as [channel, frame, band]."""
    test_off, ref_off = stream_error(test, stop), stream_error(ref.double(), stop)
    return {**test_off, "pattern": test_off["pattern"] + ref_off["pattern"]}
