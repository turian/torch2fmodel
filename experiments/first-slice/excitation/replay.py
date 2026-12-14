"""Compare the frequency-spreading port with four native frame/signal spectra."""
import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import wave

import torch

from twof.excitation import mcgill_excitation
from twof.power import mcgill_frame_power
from twof.temporal import temporal_spread
from temporal.fixture import write_signal
from temporal.replay import load_trace

HERE = Path(__file__).resolve().parent


def read_probe(path):
    starts = (0, 1024)
    widths = (1025, 1025, 1025, 109, 109, 109)
    rows = [line.split() for line in path.read_text().splitlines()]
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


def replay(path):
    power, gain, weighted, grouped, pitch, excitation = read_probe(path)
    a, old_es, previous, filtered, patterns = load_trace(HERE.parent / "temporal/mcgill-v1r0.tsv")
    assert torch.equal(excitation, old_es)
    result = {}
    direct = mcgill_excitation(power)
    frames = read_frames()
    via_fft = mcgill_excitation(mcgill_frame_power(frames))
    amp_limit = 16 * 11 * torch.finfo(frames.dtype).eps * 0.01 * frames.abs().sum(dim=-1, keepdim=True)
    weighted_limit = gain * amp_limit * (2 * power.sqrt() + amp_limit)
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
