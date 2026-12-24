"""Compare the frequency-spreading port with four native frame/signal spectra."""

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest.mock import patch
import wave

import torch

from torch2fmodel import excitation
from torch2fmodel.excitation import mcgill_excitation
from torch2fmodel.power import mcgill_frame_power
from torch2fmodel.temporal import temporal_spread
from excitation.grouping import replay_grouping
from temporal.fixture import write_signal
from temporal.replay import load_trace

HERE = Path(__file__).resolve().parent


def read_probe(rows):
    starts = (0, 1024)
    widths = (1025, 1025, 1025, 109, 109, 109)
    keys = [(i, s, k) for i in starts for s in range(2) for k in range(1, 7)]
    if [tuple(map(int, row[:3])) for row in rows] != keys:
        raise ValueError("Expected six uniquely ordered stages on four native spectra")
    tensors = []
    for k, width in enumerate(widths):
        values = [[float(x) for x in row[3:]] for row in rows[k::6]]
        tensors.append(torch.tensor(values, dtype=torch.float64).reshape(2, 2, width))
    return tensors


def read_frames():
    with TemporaryDirectory() as folder:
        frames = []
        for signal in (False, True):
            path = Path(folder) / "signal.wav"
            write_signal(path, signal)
            with wave.open(str(path), "rb") as wav:
                left = [l for l, _ in struct.iter_unpack("<hh", wav.readframes(3072))]
            frames.append([left[:2048], left[1024:]])
    return torch.tensor(frames, dtype=torch.float64).transpose(0, 1)


def compare(actual, expected, limit):
    error = (actual - expected).abs()
    if actual.shape != expected.shape or not torch.isfinite(error).all() or not (error <= limit).all():
        raise ValueError(f"Native mismatch, max error {error.max().item()}, "
                         f"max excess {(error - limit).max().item()}")
    usage = torch.where(limit == 0, 0, error / limit)
    return dict(values=expected.numel(), max_abs=error.max().item(), budget_fraction=usage.max().item())


def gradient_and_floor():
    bins = torch.linspace(0, 1, 1025, dtype=torch.float64)
    power = (1 + 3 * bins).requires_grad_()
    direction = 0.25 + bins.square()
    weights = torch.linspace(0.5, 1.5, 109, dtype=torch.float64)
    output = mcgill_excitation(power)
    assert (output.band_power > 1e-12).all()
    grad, = torch.autograd.grad(output.unsmeared @ weights, power)
    analytic = (grad @ direction).item()
    h = 1e-5
    sides = mcgill_excitation(torch.stack((power.detach() + h * direction,
                                           power.detach() - h * direction))).unsmeared
    finite = ((sides[0] - sides[1]) @ weights / (2 * h)).item()
    assert analytic > 0 and finite > 0 and abs(analytic - finite) <= 1e-6 * analytic
    quiet = mcgill_excitation(torch.zeros_like(power))
    assert (quiet.band_power == 1e-12).all()
    return dict(autograd=analytic, centered=finite)


def captured_power_gradient():
    """Check the derivative through the level-dependent upward slope at the captured spectra."""
    power = mcgill_frame_power(read_frames()).requires_grad_()
    bins = torch.linspace(0, 1, 1025, dtype=torch.float64)
    # A component of the direction is its bin's power times 0.25 to 1.25, and h
    # multiplies the whole direction, so each bin moves by that fraction of h.
    direction = power.detach() * (0.25 + bins.square())
    weights = torch.linspace(0.5, 1.5, 109, dtype=torch.float64)
    h = 1e-5
    finite = ((mcgill_excitation(power.detach() + h * direction).unsmeared
               - mcgill_excitation(power.detach() - h * direction).unsmeared) @ weights).sum().item() / (2 * h)

    def derivative():
        value = (mcgill_excitation(power).unsmeared @ weights).sum()
        grad, = torch.autograd.grad(value, power)
        return value.item(), (grad * direction).sum().item()

    value, analytic = derivative()
    assert finite != 0 and abs(analytic - finite) <= 1e-6 * abs(finite)
    original = excitation._cpu_pow

    def detached_slope(base, exponent):
        result = original(base, exponent)
        return result.detach() if exponent == 0.2 / 4 else result

    with patch.object(excitation, "_cpu_pow", detached_slope):
        detached_value, detached = derivative()
    assert detached_value == value and abs(detached - finite) > 1e-4 * abs(finite)
    return dict(autograd=analytic, centered=finite, detached_slope=detached)


def single_bins(rows):
    bins = (-1, 197, 198)
    if [(label, int(b), int(k)) for label, b, k, *_ in rows] != [
        ("single", b, k) for b in bins for k in range(1, 5)
    ]:
        raise ValueError("Missing or misordered single-bin witnesses")
    power = torch.zeros((3, 1025), dtype=torch.float64)
    power[1, 197] = power[2, 198] = 1024
    actual = mcgill_excitation(power)
    results = {}
    for k, (name, tol) in enumerate(zip(actual._fields, (2e-13, 5e-13, 5e-13, 2e-11), strict=True)):
        ref = torch.tensor([[float(x) for x in row[3:]] for row in rows[k::4]], dtype=torch.float64)
        results[name] = compare(getattr(actual, name), ref, tol * ref.abs())
    assert (actual.band_power[0] == 1e-12).all() and (actual.pitch_pattern[0] > 1e-12).all()

    # Put the published upper edge of band 70 into the table that the scorer
    # builds, and require the same witnesses to reject that band alone.
    edited = [list(row) for row in excitation.BANDS_HZ]
    edited[70][2] = 4616.482
    with (patch.object(excitation, "BANDS_HZ", edited),
          patch.object(excitation, "_excitation_constants_cpu", excitation._excitation_constants_cpu.__wrapped__)):
        wrong = mcgill_excitation(power).band_power
    native = torch.tensor([[float(x) for x in row[3:]] for row in rows[1::4]], dtype=torch.float64)
    assert ((wrong - native).abs() > 5e-13 * native).nonzero().tolist() == [[1, 70], [2, 70]]
    results['native_band_70'] = native[1:, 70].tolist()
    results['published_edge_control'] = wrong[1:, 70].tolist()
    return results


def replay(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    power, gain, weighted, grouped, pitch, excitation = read_probe([
        r for r in rows if r[0] not in ("single", "basis")
    ])
    grouping = replay_grouping([r for r in rows if r[0] == "basis"])
    synthetic = single_bins([r for r in rows if r[0] == "single"])
    a, old_es, previous, filtered, patterns = load_trace(HERE.parent / "temporal/mcgill-v1r0.tsv")
    assert torch.equal(excitation, old_es)
    result = {"single_bins_and_silence": synthetic, "grouping_basis": grouping}
    direct = mcgill_excitation(power)
    frames = read_frames()
    pcm_power = mcgill_frame_power(frames)
    amp_limit = 16 * 11 * torch.finfo(frames.dtype).eps * 0.01 * frames.abs().sum(dim=-1, keepdim=True)
    power_limit = amp_limit * (2 * power.sqrt() + amp_limit)
    result["pcm_fft_power"] = compare(pcm_power, power, power_limit)
    observed_gain = mcgill_excitation(torch.ones_like(power[0, 0])).weighted_power
    result["outer_middle_ear_gain"] = compare(observed_gain.expand_as(gain), gain, 2e-13 * gain)
    via_fft = mcgill_excitation(pcm_power)
    weighted_limit = gain * power_limit
    for stage, ref, frac in zip(direct._fields, (weighted, grouped, pitch, excitation),
                                (2e-13, 5e-13, 5e-13, 2e-11), strict=True):
        result["native_power_" + stage] = compare(getattr(direct, stage), ref, frac * ref.abs())
        limit = weighted_limit + frac * ref.abs() if stage == "weighted_power" else 1e-8 + 1e-9 * ref.abs()
        result["pcm_" + stage] = compare(getattr(via_fft, stage), ref, limit)

    state = torch.zeros_like(previous[0])
    for i in range(2):
        result[f"state_in_{i}"] = compare(state, previous[i], 1e-8 + 1e-9 * previous[i].abs())
        out = temporal_spread(via_fft.unsmeared[i], state, a[i, 0])
        result[f"state_out_{i}"] = compare(out.filtered, filtered[i], 1e-8 + 1e-9 * filtered[i].abs())
        result[f"pattern_{i}"] = compare(out.pattern, patterns[i], 1e-8 + 1e-9 * patterns[i].abs())
        state = out.filtered
    shifted = mcgill_excitation(power.roll(1, dims=-1)).unsmeared
    broken = ((shifted - excitation).abs() > 2e-11 * excitation.abs()).sum().item()
    assert broken > 0
    result['permuted_power_rejected_bands'] = broken
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    checks = replay(parser.parse_args().native)
    print("::notice title=McGill excitation parity::" + json.dumps(checks, allow_nan=False))
