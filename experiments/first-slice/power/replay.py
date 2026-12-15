"""Replay the original 1,025 bins and exercise the float64 waveform derivative."""

if not __debug__:
    raise RuntimeError("Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE.")

import hashlib
import json
from pathlib import Path
import struct

import torch

from torch2fmodel.power import mcgill_frame_power

HERE = Path(__file__).resolve().parent
N = 2048


def test_frame():
    samples = torch.arange(N)
    left = torch.where((samples // 37) % 2 == 1, 6000, -6000)
    disturbance = torch.where((samples // 7) % 2 == 1, 22000, -22000)
    return torch.where(samples < 1024, disturbance, torch.where(samples >= 1504, left, 0)).double()


def replay_power():
    x = test_frame().requires_grad_()
    input_hash = hashlib.sha256(struct.pack("<2048h", *x.detach().to(torch.int16).tolist())).hexdigest()
    assert input_hash == "3d067bd7cc8e2679683721383422180c5155a7f00e3babd19728a30d43fd4e48"
    expected = torch.tensor(struct.unpack("<1025d", (HERE / "mcgill-test-left-0.f64le").read_bytes()),
                            dtype=torch.float64)
    actual = mcgill_frame_power(x)
    # A preregistered amplitude budget, converted to power units per bin.
    # 0.01 bounds the gain, and a Hann coefficient is at most one.
    amp_error = 16 * 11 * torch.finfo(x.dtype).eps * 0.01 * x.detach().abs().sum()
    limit = amp_error * (2 * expected.sqrt() + amp_error)
    difference = (actual.detach() - expected).abs()
    assert torch.all(difference <= limit), f"Worst fraction of tolerance: {(difference / limit).max()}"

    # At an interior unit impulse the power is positive and flat in frequency.
    controls = torch.zeros((5, N), dtype=x.dtype)
    controls[0, 0] = controls[1, -1] = controls[2, 1024] = 1
    controls[3] = 17
    controls[4, ::2], controls[4, 1::2] = 17, -17
    edge0, edge1, impulse, dc, alternating = mcgill_frame_power(controls)
    assert edge0.count_nonzero() == edge1.count_nonzero() == 0
    assert impulse.min() > 0 and torch.equal(impulse, impulse[0].expand_as(impulse))
    assert dc.argmax() == 0 and alternating.argmax() == 1024
    torch.testing.assert_close(dc[0], alternating[-1], rtol=1e-14, atol=0)
    # Moving the frame one sample is a wrong alignment for this frozen trace.
    assert torch.any((mcgill_frame_power(x.detach().roll(1)) - expected).abs() > limit)

    weights = torch.linspace(0.5, 1.5, 1025, dtype=x.dtype)
    direction = 0.5 * x.detach() + 0.125 * x.detach().roll(1)
    h = 1 / 256
    gradient, = torch.autograd.grad(actual @ weights, x)
    analytic = (gradient @ direction).item()
    sides = mcgill_frame_power(torch.stack([x.detach() + h * direction, x.detach() - h * direction]))
    finite = ((sides[0] @ weights - sides[1] @ weights) / (2 * h)).item()
    assert abs(analytic) > 1 and abs(finite - analytic) <= 2e-10 * abs(analytic)
    assert gradient[0] == 0 and gradient[-1] == 0
    return {
        "bins": expected.numel(),
        "max_abs_power_error": difference.max().item(),
        "max_fraction_of_tolerance": (difference / limit).max().item(),
        "input_sha256": input_hash,
        "autograd": analytic,
        "directional_difference": finite,
    }


if __name__ == "__main__":
    print(json.dumps(replay_power(), allow_nan=False))
